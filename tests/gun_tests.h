// What the camera holds (the gun, further off than the nearest distance) told from the scene by the game's motion
// vectors: the mask's step, run on D3D12 WARP.
namespace gun_tests
{
static constexpr int W = 128, H = 64;
struct Run
{
	ComPtr<ID3D12CommandQueue> queue;
	ComPtr<ID3D12Fence> fence;
	ComPtr<ID3D12DescriptorHeap> views;
	ComPtr<ID3D12Resource> upload, readback;
	uint8_t *map = nullptr;
	uint64_t tick = 0;
	static constexpr size_t PICTURE = 512 * H;

	Run()
	{
		const D3D12_COMMAND_QUEUE_DESC q = {};
		assert(SUCCEEDED(g_device->CreateCommandQueue(&q, IID_PPV_ARGS(&queue))));
		assert(SUCCEEDED(g_device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence))));
		D3D12_DESCRIPTOR_HEAP_DESC heap = {D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 7, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE};
		assert(SUCCEEDED(g_device->CreateDescriptorHeap(&heap, IID_PPV_ARGS(&views))));
		for (const bool up : {true, false})
		{
			D3D12_HEAP_PROPERTIES props = {};
			props.Type = up ? D3D12_HEAP_TYPE_UPLOAD : D3D12_HEAP_TYPE_READBACK;
			D3D12_RESOURCE_DESC desc = {};
			desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
			desc.Width = 3 * PICTURE;
			desc.Height = desc.DepthOrArraySize = desc.MipLevels = desc.SampleDesc.Count = 1;
			desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
			assert(SUCCEEDED(g_device->CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc,
				up ? D3D12_RESOURCE_STATE_GENERIC_READ : D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(up ? &upload : &readback))));
		}
		assert(SUCCEEDED(upload->Map(0, nullptr, reinterpret_cast<void **>(&map))));
	}
	// The mask of one frame: a row of its pixels, 1 where they are left out of the warp.
	std::array<bool, W> operator()(const Frame &frame, const std::array<float, W> &metres, const std::array<float, W> &moved, bool with_motion = true,
		float nearest = .75f, float reach = 2.5f, float behind = 0, int wider = 0)
	{
		using DirectX::PackedVector::XMConvertFloatToHalf;
		for (int y = 0; y < H; y++)
			for (int x = 0; x < W; x++)
			{
				reinterpret_cast<float *>(map + y * 512)[x] = frame.view_to_clip[10] + frame.view_to_clip[14] / metres[x];
				uint16_t *const by = reinterpret_cast<uint16_t *>(map + PICTURE + y * 512) + x * 2;
				by[0] = XMConvertFloatToHalf(moved[x]);
				by[1] = 0;
			}
		ComPtr<ID3D12CommandAllocator> alloc;
		ComPtr<ID3D12GraphicsCommandList> list;
		assert(SUCCEEDED(g_device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&alloc))));
		assert(SUCCEEDED(g_device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, alloc.Get(), nullptr, IID_PPV_ARGS(&list))));
		ComPtr<ID3D12Resource> in[2];
		D3D12_TEXTURE_COPY_LOCATION tex = {}, buf = {};
		buf.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
		buf.pResource = upload.Get();
		for (int i = 0; i < 2; i++)
		{
			const DXGI_FORMAT format = i == 0 ? DXGI_FORMAT_R32_FLOAT : DXGI_FORMAT_R16G16_FLOAT;
			in[i] = texture(format, W, H, D3D12_RESOURCE_FLAG_NONE);
			auto barrier = transition(in[i].Get(), REST, D3D12_RESOURCE_STATE_COPY_DEST);
			list->ResourceBarrier(1, &barrier);
			tex.pResource = in[i].Get();
			buf.PlacedFootprint = {i * PICTURE, {format, W, H, 1, 512}};
			list->CopyTextureRegion(&tex, 0, 0, 0, &buf, nullptr);
			barrier = transition(in[i].Get(), D3D12_RESOURCE_STATE_COPY_DEST, REST);
			list->ResourceBarrier(1, &barrier);
		}
		assert(work_out_mask(list.Get(), views.Get(), 0, frame, in[0].Get(), with_motion ? in[1].Get() : nullptr, nearest, reach, behind, wider));
		auto barrier = transition(g_mask.Get(), REST, D3D12_RESOURCE_STATE_COPY_SOURCE);
		list->ResourceBarrier(1, &barrier);
		tex.pResource = g_mask.Get();
		buf.pResource = readback.Get();
		buf.PlacedFootprint = {0, {DXGI_FORMAT_R8_UNORM, W, H, 1, 256}};
		list->CopyTextureRegion(&buf, 0, 0, 0, &tex, nullptr);
		barrier = transition(g_mask.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, REST);
		list->ResourceBarrier(1, &barrier);
		assert(SUCCEEDED(list->Close()));
		ID3D12CommandList *lists[] = {list.Get()};
		queue->ExecuteCommandLists(1, lists);
		assert(SUCCEEDED(queue->Signal(fence.Get(), ++tick)));
		assert(SUCCEEDED(fence->SetEventOnCompletion(tick, nullptr)));
		assert(SUCCEEDED(g_device->GetDeviceRemovedReason()));
		uint8_t *got = nullptr;
		assert(SUCCEEDED(readback->Map(0, nullptr, reinterpret_cast<void **>(&got))));
		std::array<bool, W> held = {};
		for (int x = 0; x < W; x++)
			held[x] = got[256 * (H / 2) + x] != 0;
		readback->Unmap(0, nullptr);
		return held;
	}
};

static void test_mask()
{
	Run run;
	// A camera as Cyberpunk's (near 2 cm, far 16 km, the depth the other way round), twice as wide as high.
	const float n = .02f, f = 16000.f, a = -n / (f - n), b = n * f / (f - n);
	const float lens[16] = {1,0,0,0, 0,2,0,0, 0,0,a,1, 0,0,b,0};
	const Axes level{{1,0,0},{0,0,1},{0,1,0}};
	uint32_t index = 100;
	// A frame whose camera has turned (radians, to the right) and stepped (metres, to the right) since the one before.
	const auto next = [&](double turn, double step) {
		Frame frame;
		frame.index = index++;
		memcpy(frame.view_to_clip, lens, sizeof(lens));
		frame.depth_size[0] = W; frame.depth_size[1] = H;
		frame.has_motion = true;
		frame.motion_scale[0] = 1.f / W; frame.motion_scale[1] = 1.f / H; // (the vectors in pixels)
		float now[16], was[16], both[32];
		const double back[3] = {-step, 0, 0};
		world_to_view(turned(level, -turn, 0), now);
		world_to_view_at(level, back, was);
		Latewarp::buildMatrixBuffer(both, now, lens, was, lens);
		memcpy(frame.clip_to_before, both, sizeof(frame.clip_to_before));
		return frame;
	};
	// Where a pixel in the middle row of the picture was in the frame before, if it stands in the world.
	const auto scene = [&](const Frame &frame, int x, double metres) {
		const float *const m = frame.clip_to_before;
		const double p[4] = {(x + .5) / W * 2 - 1, 1 - (H / 2 + .5) / H * 2, a + b / metres, 1};
		const auto to = [&](int k) { return p[0] * m[k] + p[1] * m[4 + k] + p[2] * m[8 + k] + p[3] * m[12 + k]; };
		return static_cast<float>((to(0) / to(3) - p[0]) * W / 2);
	};
	// From the left: the hands (0.4 m), the barrel (1.2 m), a wall as near as the barrel, a car's dashboard (it goes with
	// the car, so its vectors have the turn alone in them), and the street.
	enum { HANDS = 16, BARREL = 40, WALL = 72, CAR = 96 };
	std::array<float, W> metres;
	for (int x = 0; x < W; x++)
		metres[x] = x < HANDS ? .4f : x < CAR ? 1.2f : x < 112 ? 1.f : 30.f;
	const auto vectors = [&](const Frame &frame) {
		std::array<float, W> moved;
		for (int x = 0; x < W; x++)
			moved[x] = x < BARREL ? 0.f : x < WALL || x >= 112 ? scene(frame, x, metres[x]) : scene(frame, x, 1e9);
		return moved;
	};
	const auto expect = [&](const std::array<bool, W> &held, int to, const char *what) {
		for (int x = 0; x < W; x++)
			if (held[x] != (x < to))
			{
				fprintf(stderr, "FAIL gun, %s: pixel %d (%.1f m) is %s\n", what, x, metres[x], held[x] ? "held" : "warped");
				assert(false);
			}
	};
	// The first picture, the view still: only what is nearest is known to be held.
	Frame frame = next(0, 0);
	expect(run(frame, metres, vectors(frame)), HANDS, "still at first");
	// The view turns, either way, standing and walking: the barrel is held and the wall as near is not. The same again for
	// a second picture of the frame.
	for (const double turn : {.12, -.12, .3})
		for (const double step : {0., .04})
		{
			frame = next(turn, step);
			expect(run(frame, metres, vectors(frame)), BARREL, "turning");
			expect(run(frame, metres, vectors(frame)), BARREL, "turning, its second picture");
		}
	// The view stops: the barrel is still known, also after frames that were not warped.
	for (int i = 0; i < 4; i++)
	{
		frame = next(0, 0);
		expect(run(frame, metres, vectors(frame)), BARREL, "stopped");
	}
	index += 50;
	frame = next(0, 0);
	expect(run(frame, metres, vectors(frame)), BARREL, "stopped for long");
	// The barrel moves aside with the view still (4 pixels to the right): it is known by where it was.
	frame = next(0, 0);
	auto shifted = metres;
	auto moved = vectors(frame);
	for (int x = HANDS + 4; x < BARREL + 4; x++)
		moved[x] = -4;
	for (int x = HANDS; x < HANDS + 4; x++)
		shifted[x] = 30;
	auto held = run(frame, shifted, moved);
	for (int x = 0; x < W; x++)
		assert(held[x] == (x < HANDS || (x >= HANDS + 4 && x < BARREL + 4)));
	// It is put away before a wall as far off: after two frames of turning that is known not to be held.
	auto wall = [&](const Frame &of) {
		auto all = vectors(of);
		for (int x = HANDS; x < BARREL + 4; x++)
			all[x] = scene(of, x, metres[x]);
		return all;
	};
	for (int i = 0; i < 2; i++)
	{
		frame = next(.12, 0);
		held = run(frame, metres, wall(frame));
	}
	expect(held, HANDS, "put away");
	// Without motion vectors, or with the reach switched off: as near as the nearest distance and no more.
	frame = next(.12, 0);
	expect(run(frame, metres, vectors(frame), false), HANDS, "no motion vectors");
	frame = next(.12, 0);
	expect(run(frame, metres, vectors(frame), true, .75f, 0), HANDS, "no reach");
	frame = next(.12, 0);
	frame.has_motion = false;
	expect(run(frame, metres, vectors(frame)), HANDS, "vectors without the camera");
	// Wider than the gun, by the pixels asked for.
	frame = next(0, 0);
	expect(run(frame, metres, vectors(frame), true, .75f, 0, 0, 3), HANDS + 3, "wider");
	// The gun has swayed 12 pixels to the right in a turn: halfway between the frames it was 6 to the left, and what it
	// has moved on to since is scene there. (And once more for the frame's own picture.)
	frame = next(.12, 0);
	moved = vectors(frame);
	auto swayed = metres;
	for (int x = 0; x < W; x++)
	{
		const bool gun = x >= 40 && x < 60;
		swayed[x] = gun ? .4f : 30.f;
		moved[x] = gun ? -12.f : scene(frame, x, 30);
	}
	for (const int wider : {0, 2})
	{
		held = run(frame, swayed, moved, true, .75f, 2.5f, .5f, wider);
		for (int x = 0; x < W; x++)
			assert(held[x] == (x >= 34 - wider && x < 54 + wider));
		held = run(frame, swayed, moved, true, .75f, 2.5f, 0, wider);
		for (int x = 0; x < W; x++)
			assert(held[x] == (x >= 40 - wider && x < 60 + wider));
	}
	puts("PASS D3D12 the gun's mask as wide as asked for, and where the gun is in a generated picture");
	puts("PASS D3D12 a gun's long barrel told from a wall as near, standing, walking, stopped, moved and put away");
}
}

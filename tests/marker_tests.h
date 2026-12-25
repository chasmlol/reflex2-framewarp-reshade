// The HUD's markers: how one is read from the game's objects (laid out here as the game lays them out), what the card
// is told of it, and the step that moves it, run on D3D12 WARP.
namespace marker_tests
{
using namespace markers;
template<typename T> static void put(uint8_t *object, size_t offset, T value) { memcpy(object+offset,&value,sizeof(value)); }
static const int held = 1, gone = 0;
static uint8_t image[64], canvas[64];
struct Widget
{
	uint8_t bytes[0x240]{};
	Children children{};
	std::vector<Arranged> all;
	Widget(uint8_t *type)
	{
		put(bytes,0x30,type);
		put(bytes,0x1F0,1.f);
		put(bytes,0x1F8,true);
		put(bytes,0x1FD,uint8_t(1));
	}
	void add(Widget &child, float x, float y, float w, float h)
	{
		Arranged one{};
		one.widget = child.bytes; one.held = &held;
		one.size[0] = w; one.size[1] = h; one.x = x; one.y = y; one.scale[0] = one.scale[1] = 1;
		all.push_back(one);
		children = {all.data(),unsigned(all.size()),unsigned(all.size())};
		put<const Children *>(bytes,0x1D0,&children);
		put(child.bytes,0x168,bytes);
		put(child.bytes,0x170,&held);
	}
};
static void fake_world(uint8_t *, float *out) { out[0] = 1; out[1] = 20; out[2] = 3; }
static void fake_project(float *out, const float *size, const float *, uint8_t *, bool) { out[0] = size[0]/2+.25f; out[1] = size[1]/2; }

static void test_read()
{
	put(image,0x18,name_of("inkImageWidget"));
	put(canvas,0x18,name_of("inkCanvasWidget"));
	assert(name_of("inkImageWidget") != name_of("inkTextWidget") && name_of("") == 0xCBF29CE484222325ull);
	project = fake_project;
	void *table[0x140/8]{};
	table[0x138/8] = reinterpret_cast<void *>(fake_world);
	Widget screen(canvas), root(canvas), inner(canvas), icon(image), text(image), hidden(image);
	// The layout is of the frame before: the marker stood somewhere else on the canvas then.
	screen.add(root,500,700,100,80);
	root.add(inner,510,710,80,60);
	root.add(hidden,0,0,900,900);
	put(hidden.bytes,0x1F8,false);
	inner.add(icon,520,700,60,40);
	inner.add(text,510,750,80,30);
	uint8_t marker[0x2C0]{}, view[0x80]{};
	put(marker,0,table);
	put(marker,0x40,root.bytes);
	put(marker,0x48,&held);
	put(marker,0xE3,true);
	put(view,0x50,1920.f); put(view,0x54,1080.f);
	// Asked for at 1920.5, 1080 of the canvas; put at a whole unit, by its middle.
	put(marker,0x78,1920.5f); put(marker,0x7C,1080.f);
	put(root.bytes,0x98,1921.f); put(root.bytes,0x9C,1080.f);
	put(root.bytes,0xA8,.5f); put(root.bytes,0xAC,.5f);
	ready.store(true);
	Mark mark{};
	assert(read(marker,view,mark) && mark.count == 2 && mark.world.y == 20 && mark.id == uintptr_t(marker));
	// The icon: 20 right of the root's corner, which is half its size from 1921, 1080. Ten more around it, halved.
	assert(mark.boxes[0].left == (1921-50+20-10)/2.f && mark.boxes[0].right == (1921-50+20+60+10)/2.f);
	assert(mark.boxes[0].top == (1080-40+0-10)/2.f && mark.boxes[1].bottom == (1080-40+50+30+10)/2.f);
	assert(mark.at[0] == 960.5f && mark.at[1] == 540);
	put(marker,0x2A0,true);
	assert(!read(marker,view,mark));
	put(marker,0x2A0,false);
	put(root.bytes,0x1F8,false);
	assert(!read(marker,view,mark));
	put(root.bytes,0x1F8,true);
	put(marker,0x48,&gone);
	assert(!read(marker,view,mark));
	put(marker,0x48,&held);
	// In a widget of the game's around it, which is what is placed.
	Widget around(canvas);
	screen.add(around,480,690,140,100);
	around.add(root,500,700,100,80);
	put(marker,0x190,true);
	put(marker,0x170,around.bytes);
	put(marker,0x178,&held);
	put(around.bytes,0x98,1900.f); put(around.bytes,0x9C,1000.f);
	assert(read(marker,view,mark) && mark.boxes[0].left == 960.25f+(1900-1920.5f+40-10)/2);
	// Something else than was expected there: passed over, and if it goes on not looked at again.
	put(marker,0x40,reinterpret_cast<uint8_t *>(16));
	assert(!read(marker,view,mark) && ready.load());
	for (int i = 0; i < 100; i++) assert(!read(marker,view,mark));
	assert(!ready.load());

	latest.clear();
	assert(!handed());
	Mark one{}; one.id = 1;
	Mark two{}; two.id = 2;
	note(one); note(two); note(one);
	const auto first = handed();
	assert(first && first->size() == 2);
	note(one);
	assert(handed()->size() == 2); // One hand-over late is still there.
	note(one);
	assert(handed()->size() == 1 && first->size() == 2);
	forget(1);
	assert(!handed());
	puts("PASS markers read from the game's widgets, and kept with the camera they were placed for");
}

static void test_step()
{
	static constexpr int W = 128, H = 64;
	ComPtr<ID3D12CommandQueue> queue;
	const D3D12_COMMAND_QUEUE_DESC q = {};
	assert(SUCCEEDED(g_device->CreateCommandQueue(&q, IID_PPV_ARGS(&queue))));
	ComPtr<ID3D12Fence> fence;
	assert(SUCCEEDED(g_device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence))));
	D3D12_DESCRIPTOR_HEAP_DESC heap = {D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 4, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE};
	ComPtr<ID3D12DescriptorHeap> views;
	assert(SUCCEEDED(g_device->CreateDescriptorHeap(&heap, IID_PPV_ARGS(&views))));
	const auto buffer = [](bool upload) {
		D3D12_HEAP_PROPERTIES props = {};
		props.Type = upload ? D3D12_HEAP_TYPE_UPLOAD : D3D12_HEAP_TYPE_READBACK;
		D3D12_RESOURCE_DESC desc = {};
		desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
		desc.Width = 1 << 18;
		desc.Height = desc.DepthOrArraySize = desc.MipLevels = desc.SampleDesc.Count = 1;
		desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
		ComPtr<ID3D12Resource> made;
		assert(SUCCEEDED(g_device->CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc,
			upload ? D3D12_RESOURCE_STATE_GENERIC_READ : D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&made))));
		return made;
	};
	auto upload = buffer(true), readback = buffer(false);
	uint8_t *map = nullptr;
	assert(SUCCEEDED(upload->Map(0, nullptr, reinterpret_cast<void **>(&map))));
	const auto gray = [](unsigned value, unsigned alpha) { return value * 0x10101u + (alpha << 24); };
	static constexpr size_t PICTURE = 512 * H;
	// The warped picture: 100, brighter to the right. The frame under the HUD: 50 all over.
	// The HUD: a part of the screen's at 8..15, and a marker at 40..47, both solid and 8 rows high from 16.
	for (int y = 0; y < H; y++)
		for (int x = 0; x < W; x++)
		{
			const bool row = y >= 16 && y < 24, hud = row && x >= 8 && x < 16, marker = row && x >= 40 && x < 48;
			reinterpret_cast<uint32_t *>(map + 0 * PICTURE + y * 512)[x] = gray(100 + x / 8, 255);
			reinterpret_cast<uint32_t *>(map + 1 * PICTURE + y * 512)[x] = hud ? gray(200, 255) : marker ? gray(230 + (x - 40), 255) : gray(50, 0);
			reinterpret_cast<uint32_t *>(map + 2 * PICTURE + y * 512)[x] = gray(50, 255);
		}
	const float lens[16] = {1,0,0,0, 0,2,0,0, 0,0,0,1, 0,0,.1f,0};
	const Axes ahead{{1,0,0},{0,0,1},{0,1,0}};
	const double origin[3] = {};
	// Its place, 20 metres on, was seen at 44, 20 (a camera twice as wide as high: 64 pixels are as far aside as it is away).
	Mark mark{};
	mark.id = 7; mark.count = 2;
	mark.world = {(44/64.-1)*20,20,(1-20/32.)*10};
	mark.screen[0] = W; mark.screen[1] = H;
	mark.at[0] = 44; mark.at[1] = 20;
	mark.boxes[0] = {38,14,50,26};
	mark.boxes[1] = {42,14,50,28}; // (over the first: laid once)
	const auto run = [&](const Axes &aimed, const Mark &told_mark, const Marks *before, double part, int moved, bool seen) {
		float rendered[16], target[16];
		world_to_view(ahead, rendered);
		world_to_view(aimed, target);
		Latewarp::buildMatrixBuffer(reinterpret_cast<float *>(map + 3 * PICTURE), target, lens, rendered, lens);
		tell({told_mark}, before, part, ahead, origin, lens, float(W), float(H), *reinterpret_cast<Told *>(map + 3 * PICTURE + 256));
		ComPtr<ID3D12CommandAllocator> alloc;
		ComPtr<ID3D12GraphicsCommandList> list;
		assert(SUCCEEDED(g_device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&alloc))));
		assert(SUCCEEDED(g_device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, alloc.Get(), nullptr, IID_PPV_ARGS(&list))));
		ComPtr<ID3D12Resource> in[3], out = texture(DXGI_FORMAT_R8G8B8A8_UNORM, W, H, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
		D3D12_TEXTURE_COPY_LOCATION tex = {}, buf = {};
		buf.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
		buf.pResource = upload.Get();
		for (int i = 0; i < 3; i++)
		{
			in[i] = texture(DXGI_FORMAT_R8G8B8A8_UNORM, W, H, D3D12_RESOURCE_FLAG_NONE);
			auto barrier = transition(in[i].Get(), REST, D3D12_RESOURCE_STATE_COPY_DEST);
			list->ResourceBarrier(1, &barrier);
			tex.pResource = in[i].Get();
			buf.PlacedFootprint = {i * PICTURE, {DXGI_FORMAT_R8G8B8A8_UNORM, W, H, 1, 512}};
			list->CopyTextureRegion(&tex, 0, 0, 0, &buf, nullptr);
			barrier = transition(in[i].Get(), D3D12_RESOURCE_STATE_COPY_DEST, REST);
			list->ResourceBarrier(1, &barrier);
		}
		const auto at = upload->GetGPUVirtualAddress() + 3 * PICTURE;
		three_into_one(list.Get(), views.Get(), 0, g_marks_signature.Get(), g_marks_pipeline.Get(), in[0].Get(), in[1].Get(), in[2].Get(), out.Get(), W, H, at, at + 256);
		auto barrier = transition(out.Get(), REST, D3D12_RESOURCE_STATE_COPY_SOURCE);
		list->ResourceBarrier(1, &barrier);
		tex.pResource = out.Get();
		buf.pResource = readback.Get();
		buf.PlacedFootprint.Offset = 0;
		list->CopyTextureRegion(&buf, 0, 0, 0, &tex, nullptr);
		assert(SUCCEEDED(list->Close()));
		ID3D12CommandList *lists[] = {list.Get()};
		queue->ExecuteCommandLists(1, lists);
		static uint64_t tick = 0;
		assert(SUCCEEDED(queue->Signal(fence.Get(), ++tick)));
		assert(SUCCEEDED(fence->SetEventOnCompletion(tick, nullptr)));
		assert(SUCCEEDED(g_device->GetDeviceRemovedReason()));
		uint8_t *got = nullptr;
		assert(SUCCEEDED(readback->Map(0, nullptr, reinterpret_cast<void **>(&got))));
		for (int y = 0; y < H; y++)
			for (int x = 0; x < W; x++)
			{
				const int from = x - moved;
				const bool row = y >= 16 && y < 24;
				const unsigned expected = seen && row && from >= 40 && from < 48 ? 230 + (from - 40) : row && x >= 8 && x < 16 ? 200 : 100 + x / 8;
				const uint32_t pixel = reinterpret_cast<const uint32_t *>(got + y * 512)[x];
				if (pixel != gray(expected, 255))
				{
					printf("FAIL marker moved %d: %d,%d is %08X, not %08X\n", moved, x, y, pixel, gray(expected, 255));
					assert(false);
				}
			}
		readback->Unmap(0, nullptr);
	};
	// Not turned: the HUD as the game drew it.
	run(ahead, mark, nullptr, 1, 0, true);
	// The view turned to the right by so much that what was 20 pixels left of the middle is 32.
	const double turn = std::atan(32 / 64.) - std::atan(20 / 64.);
	Mark level = mark;
	level.world.z = 0; // (at the height of the eye, where a turn moves it sideways alone)
	level.at[1] = 32;
	run(turned(ahead, -turn, 0), level, nullptr, 1, -12, true);
	// To the left, over the part of the HUD that stays, and then out of the picture; and turned right round.
	run(turned(ahead, -(std::atan(52 / 64.) - std::atan(20 / 64.)), 0), level, nullptr, 1, -32, true);
	run(turned(ahead, -1.2, 0), level, nullptr, 1, 0, false);
	run(turned(ahead, 3, 0), level, nullptr, 1, 0, false);
	// A picture halfway between two frames, of a place that moved 8 pixels to the right: 4 back.
	Mark was = level;
	was.world.x -= 8 / 64. * 20;
	const Marks before{was};
	run(ahead, level, &before, .5, -4, true);
	// (Another marker's place is not this one's.)
	was.id = 8;
	const Marks other{was};
	run(ahead, level, &other, .5, 0, true);
	puts("PASS D3D12 markers moved with the scene, the rest of the HUD left");
}
}

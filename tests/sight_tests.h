// What glows on the gun: drawn into a picture of its own on the game's list, the game's tone curve measured from its
// frames, and the glow laid on a finished picture. On D3D12 WARP, with the debug layer.
namespace sight_tests
{
static constexpr uint32_t W = 256, H = 128;
// A tone curve unlike the usual one the measure falls back on: half as bright, and a colour cast.
static float shows(float light, int c)
{
	const float l = light * (c == 0 ? 0.6f : c == 1 ? 0.5f : 0.4f);
	return std::min(std::pow(l / (l + 0.6f) * 1.25f, 0.8f), 1.f);
}
static void test_sight()
{
	using namespace DirectX::PackedVector;
	ComPtr<ID3D12InfoQueue> messages;
	g_device->QueryInterface(IID_PPV_ARGS(&messages));
	ComPtr<ID3D12CommandQueue> queue;
	const D3D12_COMMAND_QUEUE_DESC q = {};
	assert(SUCCEEDED(g_device->CreateCommandQueue(&q, IID_PPV_ARGS(&queue))));
	ComPtr<ID3D12Fence> fence;
	assert(SUCCEEDED(g_device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence))));
	const auto buffer = [](D3D12_HEAP_TYPE type, uint64_t size) {
		D3D12_HEAP_PROPERTIES props = {};
		props.Type = type;
		D3D12_RESOURCE_DESC desc = {};
		desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
		desc.Width = size;
		desc.Height = desc.DepthOrArraySize = desc.MipLevels = desc.SampleDesc.Count = 1;
		desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
		ComPtr<ID3D12Resource> made;
		assert(SUCCEEDED(g_device->CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc,
			type == D3D12_HEAP_TYPE_UPLOAD ? D3D12_RESOURCE_STATE_GENERIC_READ : D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&made))));
		return made;
	};
	static constexpr uint64_t LIGHT = W * 8 * H, SHOWN = W * 4 * H;
	auto upload = buffer(D3D12_HEAP_TYPE_UPLOAD, LIGHT + SHOWN + 2048), readback = buffer(D3D12_HEAP_TYPE_READBACK, SHOWN);
	uint8_t *map = nullptr;
	assert(SUCCEEDED(upload->Map(0, nullptr, reinterpret_cast<void **>(&map))));
	// The frame's light, dark to bright from the left, and the finished frame.
	const auto light_at = [](uint32_t x) { return std::exp2(x / float(W) * 9.f - 7.f); };
	for (uint32_t y = 0; y < H; y++)
		for (uint32_t x = 0; x < W; x++)
			for (int c = 0; c < 4; c++)
			{
				reinterpret_cast<uint16_t *>(map + y * W * 8)[x * 4 + c] = XMConvertFloatToHalf(c == 3 ? 1.f : light_at(x));
				map[LIGHT + (y * W + x) * 4 + c] = c == 3 ? 255 : static_cast<uint8_t>(std::lround(shows(light_at(x), c) * 255));
			}
	const uint32_t indices[] = {0, 1, 2};
	memcpy(map + LIGHT + SHOWN, indices, sizeof(indices));
	const float told[4] = {.8f, .4f, .1f, .5f}; // (what glows, and how much of what is behind it it hides)
	const float distance = 0.5f;
	const auto tex = [](DXGI_FORMAT format, D3D12_RESOURCE_FLAGS flags) { return texture(format, W, H, flags); };
	auto upscaled = tex(DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET), finished = tex(DXGI_FORMAT_R8G8B8A8_TYPELESS, D3D12_RESOURCE_FLAG_NONE),
		picture = tex(DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE), out = tex(DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS),
		depth = tex(DXGI_FORMAT_D32_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL);
	// The game's side: its target and depth, and a pipeline that blends as its sights do.
	ComPtr<ID3D12DescriptorHeap> targets, depths, views;
	D3D12_DESCRIPTOR_HEAP_DESC heap = {D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 1};
	assert(SUCCEEDED(g_device->CreateDescriptorHeap(&heap, IID_PPV_ARGS(&targets))));
	heap.Type = D3D12_DESCRIPTOR_HEAP_TYPE_DSV;
	assert(SUCCEEDED(g_device->CreateDescriptorHeap(&heap, IID_PPV_ARGS(&depths))));
	heap = {D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 4, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE};
	assert(SUCCEEDED(g_device->CreateDescriptorHeap(&heap, IID_PPV_ARGS(&views))));
	const auto target = targets->GetCPUDescriptorHandleForHeapStart(), far_off = depths->GetCPUDescriptorHandleForHeapStart();
	g_device->CreateRenderTargetView(upscaled.Get(), nullptr, target);
	g_device->CreateDepthStencilView(depth.Get(), nullptr, far_off);
	const char source[] = "cbuffer c : register(b0) { float4 glow; float z; }; float4 vs(uint i : SV_VertexID) : SV_Position { return float4(float2(i & 1, i >> 1) * 4.0 - 1.0, z, 1.0); } "
		"float4 ps() : SV_Target { return glow; }";
	ComPtr<ID3DBlob> vs, ps, blob;
	assert(SUCCEEDED(D3DCompile(source, sizeof(source) - 1, nullptr, nullptr, nullptr, "vs", "vs_5_0", 0, 0, &vs, nullptr)));
	assert(SUCCEEDED(D3DCompile(source, sizeof(source) - 1, nullptr, nullptr, nullptr, "ps", "ps_5_0", 0, 0, &ps, nullptr)));
	D3D12_ROOT_PARAMETER numbers = {};
	numbers.ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
	numbers.Constants.Num32BitValues = 5;
	const D3D12_ROOT_SIGNATURE_DESC rooted = {1, &numbers};
	ComPtr<ID3D12RootSignature> root;
	assert(SUCCEEDED(D3D12SerializeRootSignature(&rooted, D3D_ROOT_SIGNATURE_VERSION_1, &blob, nullptr)));
	assert(SUCCEEDED(g_device->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&root))));
	D3D12_GRAPHICS_PIPELINE_STATE_DESC state = {};
	state.pRootSignature = root.Get();
	state.VS = {vs->GetBufferPointer(), vs->GetBufferSize()};
	state.PS = {ps->GetBufferPointer(), ps->GetBufferSize()};
	state.BlendState.RenderTarget[0] = {TRUE, FALSE, D3D12_BLEND_ONE, D3D12_BLEND_INV_SRC_ALPHA, D3D12_BLEND_OP_ADD, D3D12_BLEND_ONE, D3D12_BLEND_ONE, D3D12_BLEND_OP_ADD, D3D12_LOGIC_OP_NOOP, 15};
	state.SampleMask = ~0u;
	state.RasterizerState = {D3D12_FILL_MODE_SOLID, D3D12_CULL_MODE_NONE};
	state.DepthStencilState.DepthEnable = TRUE;
	state.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_GREATER_EQUAL;
	state.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
	state.NumRenderTargets = 1;
	state.RTVFormats[0] = DXGI_FORMAT_R16G16B16A16_FLOAT;
	state.DSVFormat = DXGI_FORMAT_D32_FLOAT;
	state.SampleDesc.Count = 1;
	ComPtr<ID3D12PipelineState> pipeline;
	assert(SUCCEEDED(g_device->CreateGraphicsPipelineState(&state, IID_PPV_ARGS(&pipeline))));

	uint64_t tick = 0;
	// One frame of the game's: the sight (if there is one) covers the pixels from 64 to 192, and is hidden behind
	// something of the gun's below the middle. Then the glow is laid on the finished frame, and read back.
	const auto frame = [&](bool with_sight, bool first) {
		ComPtr<ID3D12CommandAllocator> alloc;
		ComPtr<ID3D12GraphicsCommandList> list;
		assert(SUCCEEDED(g_device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&alloc))));
		assert(SUCCEEDED(g_device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, alloc.Get(), nullptr, IID_PPV_ARGS(&list))));
		const auto move = [&](ID3D12Resource *one, D3D12_RESOURCE_STATES a, D3D12_RESOURCE_STATES b) {
			const auto barrier = transition(one, a, b);
			list->ResourceBarrier(1, &barrier);
		};
		D3D12_TEXTURE_COPY_LOCATION to = {}, from = {};
		from.pResource = upload.Get();
		from.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
		for (ID3D12Resource *one : {upscaled.Get(), finished.Get(), picture.Get()})
		{
			const bool wide = one == upscaled.Get();
			to.pResource = one;
			from.PlacedFootprint = {wide ? 0 : LIGHT, {one->GetDesc().Format, W, H, 1, wide ? W * 8 : W * 4}};
			move(one, REST, D3D12_RESOURCE_STATE_COPY_DEST);
			list->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
			move(one, D3D12_RESOURCE_STATE_COPY_DEST, REST);
		}
		if (first)
			move(depth.Get(), REST, D3D12_RESOURCE_STATE_DEPTH_WRITE);
		move(upscaled.Get(), REST, D3D12_RESOURCE_STATE_RENDER_TARGET);
		const D3D12_RECT below = {0, H / 2, W, H};
		list->ClearDepthStencilView(far_off, D3D12_CLEAR_FLAG_DEPTH, 0, 0, 0, nullptr);
		list->ClearDepthStencilView(far_off, D3D12_CLEAR_FLAG_DEPTH, 1, 0, 1, &below);
		list->SetGraphicsRootSignature(root.Get());
		list->SetPipelineState(pipeline.Get());
		list->SetGraphicsRoot32BitConstants(0, 4, told, 0);
		list->SetGraphicsRoot32BitConstants(0, 1, &distance, 4);
		const D3D12_VIEWPORT port = {0, 0, float(W), float(H), .9f, 1.f};
		const D3D12_RECT part = {64, 0, 192, H};
		list->RSSetViewports(1, &port);
		list->RSSetScissorRects(1, &part);
		list->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
		const D3D12_INDEX_BUFFER_VIEW index = {upload->GetGPUVirtualAddress() + LIGHT + SHOWN, sizeof(indices), DXGI_FORMAT_R32_UINT};
		list->IASetIndexBuffer(&index);
		list->OMSetRenderTargets(1, &target, FALSE, &far_off);
		if (with_sight)
			sights::redraw(list.Get(), target, far_off, 3, 1, 0, 0, 0);
		// (The game's own target is bound again: a draw of nothing into it is one the debug layer checks.)
		const float none[4] = {};
		list->SetGraphicsRoot32BitConstants(0, 4, none, 0);
		list->DrawIndexedInstanced(3, 1, 0, 0, 0);
		move(upscaled.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, REST);
		EnterCriticalSection(&g_lock);
		g_ui.tagged++;
		sights::g_live = 16;
		sights::light(list.Get(), upscaled.Get(), REST);
		sights::handed(list.Get(), finished.Get(), REST, true);
		ID3D12Resource *const glow = sights::copy_with(g_ui.tagged);
		LeaveCriticalSection(&g_lock);
		const sights::Curve curve = sights::curve();
		memcpy(map + LIGHT + SHOWN + 256, &curve, sizeof(curve));
		if (glow != nullptr)
		{
			const auto at = upload->GetGPUVirtualAddress() + LIGHT + SHOWN;
			three_into_one(list.Get(), views.Get(), 0, g_marks_signature.Get(), g_sight_pipeline.Get(), picture.Get(), glow, glow, out.Get(), W, H, at, at + 256);
			move(out.Get(), REST, D3D12_RESOURCE_STATE_COPY_SOURCE);
			to.pResource = readback.Get();
			to.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
			to.PlacedFootprint = {0, {DXGI_FORMAT_R8G8B8A8_UNORM, W, H, 1, W * 4}};
			from = {out.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
			list->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
			move(out.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, REST);
		}
		assert(SUCCEEDED(list->Close()));
		ID3D12CommandList *lists[] = {list.Get()};
		queue->ExecuteCommandLists(1, lists);
		assert(SUCCEEDED(queue->Signal(fence.Get(), ++tick)));
		assert(SUCCEEDED(fence->SetEventOnCompletion(tick, nullptr)));
		assert(SUCCEEDED(g_device->GetDeviceRemovedReason()));
		return glow != nullptr;
	};
	const auto check = [&](bool with_sight) {
		uint8_t *got = nullptr;
		assert(SUCCEEDED(readback->Map(0, nullptr, reinterpret_cast<void **>(&got))));
		int most = 0;
		for (uint32_t y = 0; y < H; y++)
			for (uint32_t x = 0; x < W; x++)
				for (int c = 0; c < 3; c++)
				{
					const bool glows = with_sight && x >= 64 && x < 192 && y < H / 2;
					const int is = got[(y * W + x) * 4 + c], was = map[LIGHT + (y * W + x) * 4 + c];
					const int expected = glows ? static_cast<int>(std::lround(shows(light_at(x) * (1 - told[3]) + told[c], c) * 255)) : was;
					most = std::max(most, std::abs(is - expected));
					if (std::abs(is - expected) > (glows ? 6 : 0))
					{
						fprintf(stderr, "FAIL sight: %u,%u colour %d is %d, not %d\n", x, y, c, is, expected);
						assert(false);
					}
				}
		readback->Unmap(0, nullptr);
		return most;
	};
	if (messages != nullptr)
		messages->ClearStoredMessages();
	// Nothing is taken from the game before its curve is known.
	int before = 0;
	while (!frame(false, before == 0))
	{
		assert(!sights::g_taken || before > 6);
		assert(++before < 16);
	}
	assert(sights::g_taken);
	assert(frame(true, false));
	const int off = check(true);
	// The next frame has none of the last one's.
	assert(frame(false, false));
	check(false);
	assert(frame(true, false));
	check(true);
	sights::g_live = 0;
	if (messages != nullptr)
		for (UINT64 i = 0; i < messages->GetNumStoredMessages(); i++)
		{
			SIZE_T size = 0;
			messages->GetMessage(i, nullptr, &size);
			std::vector<uint8_t> room(size);
			auto *const one = reinterpret_cast<D3D12_MESSAGE *>(room.data());
			messages->GetMessage(i, one, &size);
			if (one->Severity <= D3D12_MESSAGE_SEVERITY_ERROR)
			{
				fprintf(stderr, "FAIL sight, D3D12: %s\n", one->pDescription);
				assert(false);
			}
		}
	printf("PASS D3D12 a sight's glow drawn apart, the tone curve measured in %d frames and the glow laid on, at most %d/255 off%s\n", before + 1, off,
		messages != nullptr ? "; no complaint from the debug layer" : " (no debug layer here)");
}
}

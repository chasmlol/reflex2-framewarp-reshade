// --- What glows on the gun, laid on last (Cyberpunk 2077) -----------------------
//
// A holographic sight's ring, dot and numbers belong to the gun and are to stay with it, but the frame's depth knows
// nothing of them: they are drawn after DLSS, into the upscaled frame, over whatever is behind them. The warp and
// frame generation take them for the scene and drag them along. The game draws all that is held in a share of the
// depth's range of its own (the viewport's depth from 0.9 to 1; the world's from 0), so these draws can be told.
//
// While the HUD is laid on last (see there), each of them is drawn into a picture of the add-on's own instead of the
// game's: with the game's own shaders and depth, on the game's own list. The frame then has none of it, and it is laid
// on each picture after the warp, before the HUD.
//
// The game's frame still goes through its tone curve after these draws, and the picture that is shown has been through
// it. So the curve is measured: a few small patches of the upscaled frame are compared with the same patches of the
// finished frame, and what glows is laid on the light the shown colour stands for.
namespace sights
{
static constexpr uint32_t KNOTS = 33, PATCH = 16, PATCHES = 64, PITCH = 256, SLOTS = 8;
static constexpr uint64_t HALF = static_cast<uint64_t>(PITCH) * PATCH * PATCHES;
// The curve: how bright (0 to 1) a light of 2 to the power of (knot / 2 - 10) is shown, each colour.
struct Curve
{
	float at[KNOTS][4] = {};
};
class Measure
{
	// For each colour and knot, of the pixels nearest to it: how many, and the sums of their light (in knots) and of how they are shown.
	double count[3][KNOTS] = {}, light[3][KNOTS] = {}, sum[3][KNOTS] = {};
	int taken = 0;
	// (Of the game's curve, as it was measured on a sunny day: the shape beyond what the patches show.)
	static float usual(double x)
	{
		static const float of[] = {.05f, .055f, .06f, .065f, .075f, .086f, .1f, .125f, .155f, .2f, .27f, .36f, .47f, .57f, .69f, .79f, .865f, .905f, .955f, .985f, 1.f};
		const double at = std::clamp((x + 7.5) * 2, 0.0, 20.0);
		const int k = std::min(static_cast<int>(at), 19);
		return static_cast<float>(of[k] + (of[k + 1] - of[k]) * (at - k));
	}
	// How far along the usual curve something shown so bright is.
	static double along(float shown)
	{
		double low = -7.5, high = 2.5;
		for (int i = 0; i < 20; i++)
			(usual((low + high) / 2) < shown ? low : high) = (low + high) / 2;
		return (low + high) / 2;
	}
public:
	// Pixels of the frame before the curve (four half floats each) and after it (four bytes each).
	void take(const uint8_t *lit, const uint8_t *shown)
	{
		for (auto *const all : {count, light, sum})
			for (int c = 0; c < 3; c++)
				for (double &one : all[c]) one *= 0.9;
		for (uint32_t patch = 0; patch < PATCHES; patch++)
			for (uint32_t y = 0; y < PATCH; y++)
			{
				const size_t row = (static_cast<size_t>(patch) * PATCH + y) * PITCH;
				for (uint32_t x = 0; x < PATCH; x++)
					for (int c = 0; c < 3; c++)
					{
						uint16_t half;
						memcpy(&half, lit + row + x * 8 + c * 2, 2);
						const float l = DirectX::PackedVector::XMConvertHalfToFloat(half);
						if (!(l > 0.0009765625f) || !std::isfinite(l))
							continue;
						const double at = std::min((std::log2(l) + 10.0) * 2, KNOTS - 1.0);
						const int k = static_cast<int>(std::lround(at));
						count[c][k] += 1;
						light[c][k] += at;
						sum[c][k] += shown[row + x * 4 + c] / 255.0;
					}
			}
		taken = std::min(taken + 1, 1000);
	}
	bool curve(Curve &out) const
	{
		if (taken < 3)
			return false;
		for (int c = 0; c < 3; c++)
		{
			// (Where the pixels of each knot are on average, and how bright they are shown: no less than what is darker.)
			double x[KNOTS], y[KNOTS];
			int points = 0;
			for (uint32_t k = 0; k < KNOTS; k++)
				if (count[c][k] >= 24)
				{
					x[points] = light[c][k] / count[c][k];
					y[points] = std::max(sum[c][k] / count[c][k], points != 0 ? y[points - 1] : 0.0);
					points++;
				}
			if (points < 5)
				return false;
			const double before = along(static_cast<float>(y[0])), after = along(static_cast<float>(y[points - 1]));
			int to = 1;
			for (uint32_t k = 0; k < KNOTS; k++)
			{
				if (k <= x[0])
					out.at[k][c] = std::min(usual(before + (k - x[0]) / 2), static_cast<float>(y[0]));
				else if (k >= x[points - 1])
					out.at[k][c] = std::max(usual(after + (k - x[points - 1]) / 2), static_cast<float>(y[points - 1]));
				else
				{
					while (x[to] < k)
						to++;
					out.at[k][c] = static_cast<float>(y[to - 1] + (y[to] - y[to - 1]) * (k - x[to - 1]) / (x[to] - x[to - 1]));
				}
			}
		}
		return true;
	}
};

// The menu's switch.
static std::atomic<bool> wanted{true};
// The upscaled frame (what DLSS writes): the game's texture.
static std::atomic<uint64_t> g_target{0};
// For how many more frames it is looked after, from the last such draw on; and whether the draws are taken.
static std::atomic<int> g_live{0};
static std::atomic<bool> g_taken{false};
static std::atomic<uint64_t> g_drawn{0}, g_left{0};
// (Under this: the picture the draws go to, the patches, the curve.)
static std::mutex g_held;
static ComPtr<ID3D12Resource> g_picture, g_light, g_read[SLOTS];
static ComPtr<ID3D12DescriptorHeap> g_views;
static uint64_t g_like[2] = {}, g_reads = 0;
static bool g_read_has[SLOTS] = {};
static uint32_t g_idle = 0;
static Measure g_measure;
static Curve g_curve;
static bool g_has_curve = false;
// Its copy for each frame, and which of the HUD's copies it goes with. (Under the add-on's lock.)
static Layer g_copies;
static uint64_t g_copied_with = 0;

// What this thread has bound on the list it is recording.
struct Bound
{
	const void *list = nullptr;
	reshade::api::resource_view target = {}, depth = {};
	// (What the views were of when they were bound: a view's place can be given to another later on.)
	uint64_t target_of = 0, depth_of = 0;
	uint32_t targets = 0;
	float nearest = 0;
	bool pass = false;
};
static thread_local Bound t_bound;
static Bound &bound(reshade::api::command_list *list)
{
	if (t_bound.list != list)
	{
		t_bound = Bound();
		t_bound.list = list;
	}
	return t_bound;
}
static void on_targets(reshade::api::command_list *list, uint32_t count, const reshade::api::resource_view *targets, reshade::api::resource_view depth)
{
	Bound &now = bound(list);
	now.targets = count;
	now.target = count != 0 ? targets[0] : reshade::api::resource_view{0};
	now.depth = depth;
	now.target_of = now.depth_of = 0;
	// (Asked only while a sight is about: it is asked of every bind on every list.)
	if (count != 1 || g_live.load(std::memory_order_relaxed) <= 0)
		return;
	now.target_of = now.target.handle != 0 ? list->get_device()->get_resource_from_view(now.target).handle : 0;
	if (now.target_of == g_target.load(std::memory_order_relaxed) && depth.handle != 0)
		now.depth_of = list->get_device()->get_resource_from_view(depth).handle;
}
static void on_viewports(reshade::api::command_list *list, uint32_t first, uint32_t count, const reshade::api::viewport *viewports)
{
	if (first == 0 && count != 0)
		bound(list).nearest = viewports[0].min_depth;
}
static bool on_pass(reshade::api::command_list *list, uint32_t, const reshade::api::render_pass_render_target_desc *, const reshade::api::render_pass_depth_stencil_desc *,
	reshade::api::render_pass_flags)
{
	bound(list).pass = true;
	return false;
}
static bool on_pass_end(reshade::api::command_list *list)
{
	bound(list).pass = false;
	return false;
}
static void on_reset(reshade::api::command_list *)
{
	t_bound = Bound();
}
// The draw, into the picture of ours; and the game's target bound again.
static void redraw(ID3D12GraphicsCommandList *list, D3D12_CPU_DESCRIPTOR_HANDLE target, D3D12_CPU_DESCRIPTOR_HANDLE depth, uint32_t indices, uint32_t instances, uint32_t first, int32_t vertex,
	uint32_t instance)
{
	const D3D12_CPU_DESCRIPTOR_HANDLE ours = g_views->GetCPUDescriptorHandleForHeapStart();
	D3D12_RESOURCE_BARRIER barrier = transition(g_picture.Get(), REST, D3D12_RESOURCE_STATE_RENDER_TARGET);
	list->ResourceBarrier(1, &barrier);
	list->OMSetRenderTargets(1, &ours, FALSE, &depth);
	list->DrawIndexedInstanced(indices, instances, first, vertex, instance);
	list->OMSetRenderTargets(1, &target, FALSE, &depth);
	std::swap(barrier.Transition.StateBefore, barrier.Transition.StateAfter);
	list->ResourceBarrier(1, &barrier);
}
static bool on_draw(reshade::api::command_list *list, uint32_t indices, uint32_t instances, uint32_t first, int32_t vertex, uint32_t instance)
{
	const Bound &now = t_bound;
	if (now.nearest < 0.5f || now.list != list || now.targets != 1 || now.pass || now.target.handle == 0 || !wanted.load(std::memory_order_relaxed))
		return false;
	const uint64_t target = g_target.load(std::memory_order_relaxed);
	if (target == 0 || list->get_device()->get_resource_from_view(now.target).handle != target)
		return false;
	g_live.store(16, std::memory_order_relaxed);
	const D3D12_RESOURCE_DESC desc = reinterpret_cast<ID3D12Resource *>(target)->GetDesc();
	const bool same = now.target_of == target && now.depth.handle != 0 && now.depth_of != 0 && list->get_device()->get_resource_from_view(now.depth).handle == now.depth_of;
	std::lock_guard<std::mutex> hold(g_held);
	if (!same || !g_taken.load(std::memory_order_relaxed) || !g_bare_wanted.load(std::memory_order_relaxed) || g_picture == nullptr || desc.Width != g_like[0] || desc.Height != g_like[1])
	{
		g_left.fetch_add(1, std::memory_order_relaxed);
		return false;
	}
	redraw(reinterpret_cast<ID3D12GraphicsCommandList *>(list->get_native()), {static_cast<SIZE_T>(now.target.handle)}, {static_cast<SIZE_T>(now.depth.handle)}, indices, instances, first, vertex,
		instance);
	g_drawn.fetch_add(1, std::memory_order_relaxed);
	return true;
}

// The patches of `picture` (in the state `state`), one below the other from `offset` in `into`.
static void patches(ID3D12GraphicsCommandList *list, ID3D12Resource *picture, uint32_t state, ID3D12Resource *into, uint64_t offset)
{
	const D3D12_RESOURCE_DESC desc = picture->GetDesc();
	const bool as_it_is = (state & D3D12_RESOURCE_STATE_COPY_SOURCE) != 0;
	D3D12_RESOURCE_BARRIER barrier = transition(picture, static_cast<D3D12_RESOURCE_STATES>(state), D3D12_RESOURCE_STATE_COPY_SOURCE);
	if (!as_it_is)
		list->ResourceBarrier(1, &barrier);
	D3D12_TEXTURE_COPY_LOCATION from = {}, to = {};
	from.pResource = picture;
	from.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
	to.pResource = into;
	to.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
	for (uint32_t i = 0; i < PATCHES; i++)
	{
		const uint32_t x = static_cast<uint32_t>((desc.Width - PATCH) * (i % 8 * 2 + 1) / 16), y = (desc.Height - PATCH) * (i / 8 * 2 + 1) / 16;
		const D3D12_BOX box = {x, y, 0, x + PATCH, y + PATCH, 1};
		to.PlacedFootprint = {offset + static_cast<uint64_t>(i) * PITCH * PATCH, {desc.Format, PATCH, PATCH, 1, PITCH}};
		list->CopyTextureRegion(&to, 0, 0, 0, &from, &box);
	}
	std::swap(barrier.Transition.StateBefore, barrier.Transition.StateAfter);
	if (!as_it_is)
		list->ResourceBarrier(1, &barrier);
}
static void light(ID3D12GraphicsCommandList *list, ID3D12Resource *upscaled, uint32_t state)
{
	std::lock_guard<std::mutex> hold(g_held);
	if (g_light == nullptr)
		return;
	patches(list, upscaled, state, g_light.Get(), 0);
	const D3D12_RESOURCE_BARRIER done = transition(g_light.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON);
	list->ResourceBarrier(1, &done);
}
// The upscaled frame has been drawn into and is about to be read: its patches, on the list that says so.
static void on_barrier(reshade::api::command_list *list, uint32_t count, const reshade::api::resource *resources, const reshade::api::resource_usage *before,
	const reshade::api::resource_usage *after)
{
	if (g_live.load(std::memory_order_relaxed) <= 0)
		return;
	for (uint32_t i = 0; i < count; i++)
	{
		const uint32_t is = static_cast<uint32_t>(after[i]), readable = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_COPY_SOURCE;
		if (resources[i].handle != g_target.load(std::memory_order_relaxed) || before[i] != reshade::api::resource_usage::render_target || is == 0 || (is & ~readable) != 0)
			continue;
		light(reinterpret_cast<ID3D12GraphicsCommandList *>(list->get_native()), reinterpret_cast<ID3D12Resource *>(resources[i].handle), is);
	}
}

static bool make(const D3D12_RESOURCE_DESC &like)
{
	if (g_picture != nullptr && like.Width == g_like[0] && like.Height == g_like[1])
		return true;
	if (g_picture != nullptr)
		g_retired.emplace_back(g_presents.load() + 600, std::move(g_picture));
	g_taken.store(false, std::memory_order_relaxed);
	D3D12_HEAP_PROPERTIES heap = {};
	heap.Type = D3D12_HEAP_TYPE_DEFAULT;
	D3D12_RESOURCE_DESC buffer = {};
	buffer.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
	buffer.Height = buffer.DepthOrArraySize = buffer.MipLevels = buffer.SampleDesc.Count = 1;
	buffer.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
	if (g_light == nullptr)
	{
		buffer.Width = HALF;
		if (FAILED(g_device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &buffer, D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&g_light))))
			return false;
	}
	heap.Type = D3D12_HEAP_TYPE_READBACK;
	buffer.Width = HALF * 2;
	for (ComPtr<ID3D12Resource> &one : g_read)
		if (one == nullptr && FAILED(g_device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &buffer, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&one))))
			return false;
	const D3D12_DESCRIPTOR_HEAP_DESC views = {D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 1, D3D12_DESCRIPTOR_HEAP_FLAG_NONE, 0};
	if (g_views == nullptr && FAILED(g_device->CreateDescriptorHeap(&views, IID_PPV_ARGS(&g_views))))
		return false;
	g_picture = texture(DXGI_FORMAT_R16G16B16A16_FLOAT, like.Width, like.Height, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
	if (g_picture == nullptr)
		return false;
	g_device->CreateRenderTargetView(g_picture.Get(), nullptr, g_views->GetCPUDescriptorHandleForHeapStart());
	g_like[0] = like.Width;
	g_like[1] = like.Height;
	return true;
}
static void clear(ID3D12GraphicsCommandList *list)
{
	const float none[4] = {};
	D3D12_RESOURCE_BARRIER barrier = transition(g_picture.Get(), REST, D3D12_RESOURCE_STATE_RENDER_TARGET);
	list->ResourceBarrier(1, &barrier);
	list->ClearRenderTargetView(g_views->GetCPUDescriptorHandleForHeapStart(), none, 0, nullptr);
	std::swap(barrier.Transition.StateBefore, barrier.Transition.StateAfter);
	list->ResourceBarrier(1, &barrier);
}
// The game hands over the finished frame without its HUD, on `list`: what was drawn into the picture for it is kept
// (the card is past those draws there, whichever thread recorded them when), and the picture is made empty for the
// next. `shown_bare`: the HUD is laid on this frame last. (Under the add-on's lock.)
static void handed(ID3D12GraphicsCommandList *list, ID3D12Resource *scene, uint32_t state, bool shown_bare)
{
	const int live = g_live.load(std::memory_order_relaxed);
	if (live <= 0)
	{
		// (Not aimed for a good while: the pictures' memory is given back.)
		if (g_idle <= 3600 && ++g_idle == 3600)
		{
			std::lock_guard<std::mutex> hold(g_held);
			for (ComPtr<ID3D12Resource> *old : {std::addressof(g_picture), std::addressof(g_copies.copy), std::addressof(g_copies.spare[0]), std::addressof(g_copies.spare[1])})
				if (*old != nullptr)
					g_retired.emplace_back(g_presents.load() + 600, std::move(*old));
		}
		return;
	}
	g_idle = 0;
	const D3D12_RESOURCE_DESC desc = scene->GetDesc();
	std::lock_guard<std::mutex> hold(g_held);
	if (g_device == nullptr || list->GetType() != D3D12_COMMAND_LIST_TYPE_DIRECT || desc.SampleDesc.Count != 1 || readable(desc.Format) != DXGI_FORMAT_R8G8B8A8_UNORM || !make(desc))
	{
		g_taken.store(false, std::memory_order_relaxed);
		return;
	}
	g_live.store(live - 1, std::memory_order_relaxed);
	// The patches of six frames ago (the card is done with them).
	const uint64_t slot = g_reads % SLOTS, old = (g_reads + SLOTS - 6) % SLOTS;
	if (g_reads >= 6 && g_read_has[old])
	{
		uint8_t *map = nullptr;
		if (SUCCEEDED(g_read[old]->Map(0, nullptr, reinterpret_cast<void **>(&map))))
		{
			g_measure.take(map, map + HALF);
			const D3D12_RANGE none = {};
			g_read[old]->Unmap(0, &none);
			g_has_curve = g_measure.curve(g_curve) || g_has_curve;
		}
		g_read_has[old] = false;
	}
	const D3D12_RESOURCE_BARRIER done = transition(g_light.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON);
	list->CopyBufferRegion(g_read[slot].Get(), 0, g_light.Get(), 0, HALF);
	list->ResourceBarrier(1, &done);
	patches(list, scene, state, g_read[slot].Get(), HALF);
	g_read_has[slot] = true;
	g_reads++;
	if (g_taken.load(std::memory_order_relaxed) && shown_bare && copy_layer(g_copies, g_picture.Get(), REST, list))
		g_copied_with = g_ui.tagged;
	clear(list);
	// (Taken from the next frame on; for the last frames of the count nothing was drawn.)
	g_taken.store(g_has_curve && live > 1, std::memory_order_relaxed);
}
// The copy that goes with the HUD's of the count `tagged`, if there is one. (Under the add-on's lock.)
static ID3D12Resource *copy_with(uint64_t tagged)
{
	return g_copied_with == tagged && tagged != 0 ? g_copies.copy.Get() : nullptr;
}
static Curve curve()
{
	std::lock_guard<std::mutex> hold(g_held);
	return g_curve;
}
static void install()
{
	using reshade::addon_event;
	reshade::register_event<addon_event::bind_render_targets_and_depth_stencil>(on_targets);
	reshade::register_event<addon_event::bind_viewports>(on_viewports);
	reshade::register_event<addon_event::begin_render_pass>(on_pass);
	reshade::register_event<addon_event::end_render_pass>(on_pass_end);
	reshade::register_event<addon_event::reset_command_list>(on_reset);
	reshade::register_event<addon_event::draw_indexed>(on_draw);
	reshade::register_event<addon_event::barrier>(on_barrier);
}
}

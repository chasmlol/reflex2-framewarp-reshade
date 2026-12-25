#pragma once
// Cyberpunk 2077 PC 2.51 only. The HUD's markers that belong to a place in the world: the quest's, a vehicle's, loot's.
// The game puts each over its place as its own camera sees it. The rest of the HUD belongs to the screen and is left
// out of the warp, but these have to go with the scene. After the game has placed one, note where it was drawn, what
// it covers and which place in the world it is for (see MARKS_SOURCE for what is done with it).
// Nothing of the game's is changed. Its objects are read inside its own callback and never kept.
static bool divert(uint8_t *, size_t, void *, void **);
namespace markers
{
struct Box
{
	float left, top, right, bottom;
};
struct Mark
{
	uintptr_t id; // tells the same marker in the frame before
	uint64_t turn; // the hand-over it was last placed before
	Vec3 world;
	float screen[2]; // the size of the picture the numbers below are counted in
	float at[2]; // where its place in the world was seen
	unsigned count;
	Box boxes[6]; // its icon, its texts
};
using Marks = std::vector<Mark>;

static std::atomic<bool> ready{false}, wanted{true};
static std::atomic<unsigned> placed{0}, clamped{0}, unread{0}, moved{0}, faults{0};

constexpr uint64_t name_of(const char *text)
{
	uint64_t hash = 0xCBF29CE484222325ull;
	for (; *text; text++) hash = (hash ^ static_cast<uint8_t>(*text)) * 0x100000001B3ull;
	return hash;
}
template<typename T> static T peek(const uint8_t *object, size_t offset)
{
	T value;
	memcpy(&value,object+offset,sizeof(value));
	return value;
}
// A weak reference: the object, while something still holds it.
static uint8_t *alive(const uint8_t *object, size_t offset)
{
	const auto count = peek<const int *>(object,offset+8);
	return count && *count ? peek<uint8_t *>(object,offset) : nullptr;
}

// Where the layout put a widget on the HUD's canvas (the game keeps it with the widget's parent).
struct Arranged
{
	uint8_t *widget;
	const int *held;
	float size[2], turn[5], x, y, scale[2], more[8];
};
static_assert(sizeof(Arranged) == 96 && offsetof(Arranged,x) == 0x2C);
struct Children
{
	const Arranged *all;
	unsigned room, count;
};
static const Arranged *arranged(const uint8_t *widget)
{
	const uint8_t *parent = alive(widget,0x168);
	const auto of = parent ? peek<const Children *>(parent,0x1D0) : nullptr;
	for (unsigned i = 0; of && i < of->count; i++)
		if (of->all[i].widget == widget) return &of->all[i];
	return nullptr;
}
static bool drawn(uint8_t *widget)
{
	auto type = peek<const uint8_t *>(widget,0x30);
	if (!type) type = (*reinterpret_cast<const uint8_t *(***)(void *)>(widget))[0](widget);
	switch (type ? peek<uint64_t>(type,0x18) : 0)
	{
	case name_of("inkImageWidget"):
	case name_of("inkTextWidget"):
	case name_of("inkRectangleWidget"):
	case name_of("inkCircleWidget"):
	case name_of("inkShapeWidget"):
	case name_of("inkBorderWidget"):
	case name_of("inkVideoWidget"):
	case name_of("inkGradientWidget"):
	case name_of("inkQuadShapeWidget"):
	case name_of("inkVectorGraphicWidget"):
		return true;
	}
	return false;
}
// What is drawn of a marker, from the corner of the widget it is placed by, in the canvas's units.
static void gather(const uint8_t *widget, const Arranged &from, Mark &mark, unsigned depth)
{
	const auto of = peek<const Children *>(widget,0x1D0);
	for (unsigned i = 0; of && depth < 12 && i < std::min(of->count,64u); i++)
	{
		const Arranged &one = of->all[i];
		if (!one.held || !*one.held || !peek<bool>(one.widget,0x1F8) || !(peek<float>(one.widget,0x1F0) > .01f)) continue;
		if (!drawn(one.widget))
		{
			gather(one.widget,from,mark,depth+1);
			continue;
		}
		const float left = one.x-from.x, top = one.y-from.y;
		const Box box{left,top,left+one.size[0]*one.scale[0],top+one.size[1]*one.scale[1]};
		if (!(box.right-box.left > 1 && box.bottom-box.top > 1 && box.right-box.left < 1000 && box.bottom-box.top < 1000)) continue;
		if (mark.count < std::size(mark.boxes))
			mark.boxes[mark.count++] = box;
		else
		{
			Box &last = mark.boxes[mark.count-1];
			last = {std::min(last.left,box.left),std::min(last.top,box.top),std::max(last.right,box.right),std::max(last.bottom,box.bottom)};
		}
	}
}

// f(marker, the view it is placed in). The view: the camera, where it stands and looks, and at + 0x50 the picture's size.
using Place = void(uint8_t *,uint8_t *);
using Project = void(float *,const float *,const float *,uint8_t *,bool);
static Place *place;
static Project *project;
static constexpr float MARGIN = 10; // the soft edge around what is drawn, in the canvas's units

static bool read(uint8_t *marker, uint8_t *view, Mark &mark)
{
	__try
	{
		// (Held at the screen's edge, pointing to a place out of sight: that belongs to the screen. So does one the
		// game does not move.)
		uint8_t *const root = alive(marker,0x40);
		if (!root || !peek<bool>(root,0x1F8) || !(peek<uint8_t>(root,0x1FD) & 1) || !peek<bool>(marker,0xE3)) return false;
		if (peek<bool>(marker,0x2A0))
		{
			clamped.fetch_add(1,std::memory_order_relaxed);
			return false;
		}
		float world[4] = {};
		(*reinterpret_cast<void (***)(uint8_t *,float *)>(marker))[0x138/8](marker,world);
		memcpy(mark.screen,view+0x50,sizeof(mark.screen));
		project(mark.at,mark.screen,world,view,false);
		mark.id = uintptr_t(marker);
		mark.world = vec(world);
		mark.count = 0;
		// (One the game groups with others stands in a widget made around it, which is what is placed.)
		uint8_t *const own = peek<bool>(marker,0x190) ? alive(marker,0x170) : root;
		const Arranged *const stood = own ? arranged(own) : nullptr;
		if (!stood) return unread.fetch_add(1,std::memory_order_relaxed), false;
		gather(own,*stood,mark,0);
		// From the canvas's units (3840 by 2160 fitted around the picture) to the picture's.
		const float unit = std::max(3840/mark.screen[0],2160/mark.screen[1]);
		for (int axis = 0; axis < 2; axis++)
		{
			const float asked = peek<float>(marker,0x78+4*axis), margin = peek<float>(own,0x98+4*axis),
				corner = margin-peek<float>(own,0xA8+4*axis)*stood->size[axis]-asked;
			for (unsigned i = 0; i < mark.count; i++)
			{
				float *const edge = &mark.boxes[i].left+axis;
				edge[0] = mark.at[axis]+(edge[0]+corner-MARGIN)/unit;
				edge[2] = mark.at[axis]+(edge[2]+corner+MARGIN)/unit;
			}
		}
		// (The game puts it on a whole unit: that much beside its place.)
		for (int axis = 0; axis < 2; axis++)
			if (const float off = peek<float>(own,0x98+4*axis)-peek<float>(marker,0x78+4*axis); std::fabs(off) <= .5f)
				mark.at[axis] += off/unit;
		if (!mark.count) return unread.fetch_add(1,std::memory_order_relaxed), false;
		return std::isfinite(mark.at[0]) && std::isfinite(mark.at[1]) && mark.screen[0] > 0 && mark.screen[1] > 0;
	}
	__except (EXCEPTION_EXECUTE_HANDLER)
	{
		// (Now and then its layout may be at work on the same widgets. If it goes on, the game is not as it was when
		// this was written: its markers are left alone from here on.)
		if (faults.fetch_add(1) == 100) ready.store(false);
		return false;
	}
}

static std::mutex lock;
static Marks latest;
static uint64_t turns = 0;
static void note(Mark mark)
{
	placed.fetch_add(1,std::memory_order_relaxed);
	std::lock_guard<std::mutex> hold(lock);
	mark.turn = turns;
	for (Mark &one : latest)
		if (one.id == mark.id)
		{
			one = mark;
			return;
		}
	latest.push_back(mark);
}
static void forget(uintptr_t id)
{
	std::lock_guard<std::mutex> hold(lock);
	std::erase_if(latest,[&](const Mark &one) { return one.id == id; });
}
static void on_place(uint8_t *marker, uint8_t *view)
{
	place(marker,view);
	if (!ready.load(std::memory_order_relaxed)) return;
	Mark mark = {};
	const bool scene = read(marker,view,mark);
	if (g_trace)
	{
		float eye[8] = {};
		memcpy(eye,view+0x10,sizeof(eye));
		row("mark,%llx,%d,%d,%d,%u,%.3f,%.3f,%.3f,%.2f,%.2f,%.1f,%.1f,%.1f,%.1f,%.3f,%.3f,%.3f,%.6f,%.6f,%.6f",static_cast<unsigned long long>(uintptr_t(marker)),
			scene,peek<bool>(marker,0x2A0),peek<bool>(marker,0x190),mark.count,mark.world.x,mark.world.y,mark.world.z,mark.at[0],mark.at[1],
			mark.boxes[0].left,mark.boxes[0].top,mark.boxes[0].right,mark.boxes[0].bottom,eye[0],eye[1],eye[2],eye[4],eye[5],eye[6]);
	}
	if (scene) note(mark);
	else forget(uintptr_t(marker));
}
// The markers as they are drawn in the frame whose camera is being handed over. One the game no longer places is gone.
static std::shared_ptr<const Marks> handed()
{
	std::lock_guard<std::mutex> hold(lock);
	std::erase_if(latest,[](const Mark &one) { return one.turn+1 < turns; });
	turns++;
	return latest.empty() ? nullptr : std::make_shared<const Marks>(latest);
}
static void report()
{
	if (!ready.load() && !placed.load()) return;
	say("Frame Warp markers: %u placed by the game, %u held at the screen's edge, %u not made out; %u moved with the scene",
		placed.exchange(0),clamped.exchange(0),unread.exchange(0),moved.exchange(0));
}

// How the card is told of them (the second buffer of MARKS_SOURCE).
static constexpr unsigned MOST = 64;
struct Told
{
	float size[2];
	unsigned count, unused;
	float boxes[MOST][4], clips[MOST][4], at[MOST][4];
};
// The markers drawn in one frame's HUD, for a picture taken by a camera that looks along `axes` from `pos`. The
// picture is `part` of the way from the frame before the HUD's to the HUD's own: so far have their places moved.
static void tell(const Marks &marks, const Marks *before, double part, const Axes &axes, const double pos[3], const float view_to_clip[16],
	float width, float height, Told &told)
{
	told = {};
	told.size[0] = width;
	told.size[1] = height;
	unsigned number = 0;
	for (const Mark &mark : marks)
	{
		if (told.count+mark.count > MOST) break;
		Vec3 place_now = mark.world;
		if (before && part < 1)
			for (const Mark &was : *before)
				if (was.id == mark.id && views::norm(views::sub(mark.world,was.world)) < 5)
					place_now = views::add(views::mul(was.world,1-part),views::mul(mark.world,part));
		const Vec3 off = views::sub(place_now,{pos[0],pos[1],pos[2]});
		const double seen[4] = {dot(off,axes.right),dot(off,axes.up),dot(off,axes.fwd),1};
		const float by[2] = {width/mark.screen[0],height/mark.screen[1]};
		number++;
		for (unsigned i = 0; i < mark.count; i++, told.count++)
		{
			const Box &box = mark.boxes[i];
			const float edges[4] = {std::floor(box.left*by[0]),std::floor(box.top*by[1]),std::ceil(box.right*by[0]),std::ceil(box.bottom*by[1])};
			memcpy(told.boxes[told.count],edges,sizeof(edges));
			for (int k = 0; k < 4; k++)
				for (int j = 0; j < 4; j++) told.clips[told.count][k] += static_cast<float>(seen[j]*view_to_clip[4*j+k]);
			told.at[told.count][0] = mark.at[0]*by[0];
			told.at[told.count][1] = mark.at[1]*by[1];
			told.at[told.count][2] = static_cast<float>(number);
		}
	}
	moved.fetch_add(number,std::memory_order_relaxed);
}

static void install()
{
	if (!views::tracking.load()) return; // (The same build is needed: it was checked there.)
	const auto base = reinterpret_cast<uint8_t *>(GetModuleHandleW(nullptr));
	const uint8_t start[] = {0x40,0x55,0x57,0x41,0x57,0x48,0x8D,0xAC,0x24,0x60,0xFE,0xFF,0xFF,0x48,0x81,0xEC,0xA0,0x02,0x00,0x00},
		sight[] = {0x4C,0x8B,0xDC,0x49,0x89,0x5B,0x20,0x55,0x56,0x57,0x48,0x81,0xEC,0xE0,0x00,0x00,0x00};
	project = reinterpret_cast<Project *>(base+0x32e5ee0);
	if (memcmp(base+0x309e590,start,sizeof(start)) || memcmp(base+0x32e5ee0,sight,sizeof(sight)) ||
		!divert(base+0x309e590,sizeof(start),reinterpret_cast<void *>(on_place),reinterpret_cast<void **>(&place)))
	{
		say("Frame Warp: the HUD's markers are not known for this build. They stay where the game draws them.");
		return;
	}
	ready.store(true);
	say("Frame Warp: the HUD's markers go with the scene (2.51)");
}
}

#include <cassert>
#include <cstdio>
#include <filesystem>
static int test_movement = -1;
static bool test_get_movement(bool &value)
{
	if (test_movement == -1) return false;
	value = test_movement != 0;
	return true;
}
static int saved_timing = -1;
static bool test_get_timing(int &value)
{
	if (saved_timing == -1) return false;
	value = saved_timing;
	return true;
}
#include "test_addon.cpp"
#include "hud.h"
#include "base_cap_tests.h"
#include "spaced_2x_tests.h"
using namespace views;
static uintptr_t passthrough(uint8_t *,uint8_t *out){return uintptr_t(out);}
static void *copy_camera(void *frame,void *cam)
{
	memcpy(static_cast<uint8_t *>(frame)+0x330,cam,32);
	return frame;
}
static void xyz(uint8_t *p, float x,float y,float z)
{
	float three[]={x,y,z};
	memcpy(p,three,12);
}
int main(int argc, char **argv)
{
	assert(!g_move.load());
	for (int saved : {-1, 1, -1, 1, 0})
	{
		test_movement = saved;
		load_movement();
		assert(g_move.load() == (saved == 1));
	}
	assert(strstr(DESCRIPTION, "DLSS FRAME GENERATION IS ON IN CYBERPUNK"));
	assert(g_fg_test.load() == 0);
	puts("PASS Movement defaults off, honours saved choices and resets on missing key; in-game Frame Generation reminder");
	InitializeCriticalSection(&g_lock);
	QueryPerformanceFrequency(&g_frequency);
	QueryPerformanceCounter(&g_started);
	g_started.QuadPart-=g_frequency.QuadPart;
	cap_tests::run();
	test_spaced_2x();
	test_turn_latency();
	if (argc == 2 && strcmp(argv[1], "--bench") == 0)
		cap_tests::bench();
	g_set_frame_camera=copy_camera;
	// The test build redirects beside() into its own fresh settings directory.
	const auto distance_file = beside(VIEWMODEL_FILE);
	assert(!std::filesystem::exists(distance_file) && g_gun_metres.load() == .75f);
	load_viewmodel_distance(true);
	load_viewmodel_distance();
	assert(g_gun_metres.load() == .75f && !std::filesystem::exists(distance_file));
	const auto set_distance = [&](const char *value, float expected) {
		FILE *file = _wfopen(distance_file.c_str(), L"wb");
		assert(file);
		fputs(value, file);
		fclose(file);
		load_viewmodel_distance(true);
		assert(g_gun_metres.load() == expected);
		load_viewmodel_distance();
		assert(g_gun_metres.load() == expected);
	};
	set_distance("0", 0.f);
	set_distance("1.25\n", 1.25f);
	set_distance("invalid", 0.f);
	set_distance("-1", 0.f);
	set_distance("100", 0.f);
	set_distance("0.53", .53f);
	FILE *locked_file = _wfsopen(distance_file.c_str(), L"rb", _SH_DENYRW);
	assert(locked_file);
	load_viewmodel_distance();
	assert(g_gun_metres.load() == .53f);
	fclose(locked_file);
	assert(std::filesystem::remove(distance_file));
	load_viewmodel_distance();
	assert(g_gun_metres.load() == .75f);
	puts("PASS first-person viewmodel default, custom distance, opt-out, invalid, locked and removed overrides");
	assert(!std::filesystem::exists(beside(AHEAD_FILE)));
	assert(g_ahead_share.load()==.70f);
	for (auto path : {L"framewarp-ahead-driving.txt", L"framewarp-ahead-third.txt"})
	{
		auto file = _wfopen(beside(path).c_str(),L"wb");
		assert(file); fputs("1.00",file); fclose(file);
	}
	load_ahead();
	assert(g_ahead_share.load()==.70f);
	set_ahead(.53f,false);
	load_ahead();
	assert(g_ahead_share.load()==.53f);
	set_ahead(.53f);
	g_ahead_share.store(0);
	load_ahead();
	assert(g_ahead_share.load()==.53f);
	set_ahead(2.2f);
	assert(g_ahead_share.load()==2.f);
	set_ahead(-.2f);
	load_ahead();
	assert(g_ahead_share.load()==0);
	set_ahead(.70f);
	active=Drive;
	step_ahead(.1f);
	active=Foot;
	load_ahead();
	assert(g_ahead_share.load()==.80f);
	active=First;
	step_ahead(-.1f);
	assert(g_ahead_share.load()==.70f);
	puts("PASS shared default, ignored legacy files, reload, drag, bounds, zero and cross-camera hotkeys");
	const Axes a{{1,0,0},{0,0,1},{0,1,0}};
	const Pose vehicle{Drive,7,{.53,-4.3,1.1},true};
	const Pose walk{Foot,3,{-.27,-2.3,.35},true};
	Matcher m;
	auto choose=[&](Pose p){m.record({p,{},a,50});return m.select(a,{},51);};
	assert(choose(walk).pause());
	assert(choose(walk).valid);
	assert(m.select(a,{},52).pause());
	assert(choose(walk).pause());
	assert(choose(walk).valid);
	m.record({vehicle,{},a,50});
	assert(choose(walk).mode==Hold);
	assert(choose({First,1}).mode==First);
	assert(choose(vehicle).pause());
	assert(choose(vehicle).valid);
	m.record({vehicle,{},a,1});
	assert(m.select(a,{},150000).pause());
	m.record({vehicle,{0.1,0,0},a,150001});
	assert(m.select(a,{},150002).pause());
	m.record({vehicle,{},turned(a,.01,0),150003});
	assert(m.select(a,{},150004).pause());
	assert(interpolate(walk,vehicle,.5).pause());
	assert(!compatible(vehicle,Pose{Drive,2,{},true}));
	puts("PASS mode changes, missing poses, conflicting matches and cuts");
	double peak=0;
	unsigned n=0;
	for (auto p:{vehicle,walk}) for(int mult=1;mult<=6;mult++) for(int k=1;k<=mult;k++)
	for(int j=-30;j<=30;j++)
	{
		const auto from=turned(a,.17*j,.011*j),to=turned(from,-.008*j,.003*j);
		const auto intermediate=partway(from,to,double(k)/mult);
		const auto sample=interpolate(p,p,double(k)/mult);
		int32_t eye[3]={100000,-230000,17000};
		auto pos=position((uint8_t*)eye);
		auto anchor=sub(pos,world(from,p.arm));
		assert(translate(sample,from,intermediate,eye));
		auto drawn=position((uint8_t*)eye);
		double moved[3]{};
		displacement(sample,intermediate,to,moved);
		const auto aimed=add(drawn,{moved[0],moved[1],moved[2]});
		const auto err=norm(sub(local(to,sub(aimed,anchor)),p.arm));
		assert(err<.000007);
		peak=std::max(peak,err);
		n++;
	}
	printf("PASS %u pose cases, 1x-6x, max %.6f mm simulation error\n",n,peak*1000);
	int32_t outside[3]={INT32_MAX,0,0};
	assert(!translate(vehicle,a,turned(a,.4,0),outside));
	assert(outside[0]==INT32_MAX && outside[1]==0);
	uint8_t obj[0x800]{},cam[0x100]{},frame[0x800]{},args[0x100]{},matrix[64]{};
	float identity=1;
	memcpy(cam+28,&identity,4);
	foot_matrix=vehicle_solve=passthrough;
	for(auto &fn:original) fn=passthrough;
	tracking=true;
	g_reach_us=20000;
	g_axis[0].trust=TRUST_MOST;
	g_axis[0].known=true;
	g_axis[0].per_count=.001;
	g_arrived_count=1;
	g_arrived[1].sum_x=10;
	xyz(obj+0x3a0,1,0,0);xyz(obj+0x3b0,0,1,0);xyz(obj+0x3c0,0,0,1);
	xyz(obj+0x3d0,.1f,-3,1.25f);xyz(matrix+48,.1f,0,1.25f);
	xyz(args+48,0,5,0);float radius=5;memcpy(obj+0x4d4,&radius,4);
	for(float selected : {.7f,1.2f})
    for(auto mode:{First,Foot,Drive,First})
	{
		if (mode==First && g_ahead_share.load()!=selected) set_ahead(selected);
		load_ahead();
		assert(g_ahead_share.load()==selected);
		for(int pass=0;pass<2;pass++)
		{
			if(mode==Foot)read_matrix(obj,matrix);
			if(mode==Drive)read_vehicle(obj,args);
			if(mode==Foot)read_pose<Foot>(obj+0x120,cam);
			if(mode==Drive)read_pose<Drive>(obj+0x120,cam);
			if(mode==First)read_pose<First>(obj+0x120,cam);
			g_able_us=now_us();
			g_arrived[1].us=now_us()+100;
			g_arrived[0].us=g_arrived[1].us-5000;
			on_set_frame_camera(frame,cam);
		}
		const auto &h=g_handed[(g_handed_count-1)%16];
		const auto expected=.001*(10+40*g_ahead_share.load());
		assert(h.profile.mode==mode && !h.profile.pause());
		assert(fabs(h.lead[0]-expected)<1e-7);
		assert(!position(cam).x);
		if(mode==First)assert(h.pos[0]==0 && h.pos[1]==0 && h.pos[2]==0);
		else assert(fabs(h.pos[0]-sin(expected)*(mode==Foot?3:5))<.000005);
		printf("PASS %s actual render callback share %.2f yaw %.6f eye X %.6f\n",names[mode],g_ahead_share.load(),h.lead[0],h.pos[0]);
	}
	// The look code says how far the mouse turned the view. Behind a car the camera turns 0.6 of that.
	set_ahead(.7f);
	g_look_hooked=true;
	for(auto mode:{First,Foot,Drive,First})
	{
		for(int pass=0;pass<2;pass++)
		{
			if(mode==Foot)read_matrix(obj,matrix);
			if(mode==Drive)read_vehicle(obj,args);
			if(mode==Foot)read_pose<Foot>(obj+0x120,cam);
			if(mode==Drive)read_pose<Drive>(obj+0x120,cam);
			if(mode==First)read_pose<First>(obj+0x120,cam);
			{
				std::lock_guard<std::mutex> hold(g_looked_lock);
				g_looked.calls=1;
				g_looked.turns=true;
				for(int i=0;i<2;i++)
				{
					g_looked.rate_known[i]=true;
					g_looked.rate[i]=.001;
					g_stick_pending[i]=.01;
					g_stick_speed[i]=0;
				}
			}
			g_able_us=now_us();
			g_arrived[1].us=now_us()+100;
			g_arrived[0].us=g_arrived[1].us-5000;
			on_set_frame_camera(frame,cam);
		}
		const double gain=mode==Drive?.6:1.0;
		const auto &h=g_handed[(g_handed_count-1)%16];
		assert(fabs(g_axis[0].per_count-.001*gain)<1e-9 && fabs(g_axis[1].per_count-.001*gain)<1e-9);
		assert(fabs(h.lead[0]-.001*gain*(10+40*.7))<1e-7);
		const auto &now_at=g_stick[(g_stick_count+31)%32],&then_at=g_stick[(g_stick_count+30)%32];
		assert(fabs(now_at.sum[0]-then_at.sum[0]-.01*gain)<1e-9);
	}
	g_look_hooked=false;
	g_looked={};
	for(auto &axis:g_axis) { axis.known=true; axis.per_count=.001; axis.trust=TRUST_MOST; }
	puts("PASS mouse and stick turn the driving camera by 0.6 of the look code's turn, the others by all of it");
	set_ahead(0.f);
	for(int i=0;i<3;i++)
	{
		read_vehicle(obj,args);
		read_pose<Drive>(obj+0x120,cam);
		on_set_frame_camera(frame,cam);
	}
	assert(active==Drive && g_ahead_share.load()==0 && !memcmp(frame+0x330,cam,32));
	radius=4.5f;
	memcpy(obj+0x4d4,&radius,4);
	read_vehicle(obj,args);
	read_pose<Drive>(obj+0x120,cam);
	on_set_frame_camera(frame,cam);
	assert(!usable && active==Drive);
	puts("PASS zero lead, rejected vehicle radius, shared off setting");
	Own own;
	float result[32]{};
	own.map=result; own.again=true; own.extra=true; own.axes=a; own.rendered=a;
	own.view_to_clip[0]=own.view_to_clip[5]=own.view_to_clip[10]=own.view_to_clip[15]=1;
	own.turn[0]=.2;own.profile=vehicle;
	assert(aim_again(own,now_us()));
	const double pivot[]={-vehicle.arm.x,-vehicle.arm.z,-vehicle.arm.y,1};
	for(int i=0;i<4;i++){
		double out=0;
		for(int j=0;j<4;j++) out+=pivot[j]*result[4*j+i];
		assert(fabs(out-pivot[i])<.00001);
	}
	puts("PASS late matrix update preserves off-centre anchor");
	test_hud();
}

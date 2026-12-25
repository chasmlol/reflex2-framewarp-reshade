// Clean fast turns: how far a turn is let move the picture.
namespace clean_tests
{
static constexpr double DEG = 3.14159265358979 / 180;
static void test_limit()
{
	const double most = DEG;
	for (const double lead : {0., 4*DEG, -4*DEG})
	{
		double last = held_turn(-20*DEG,lead,most);
		for (double by = -20*DEG; by <= 20*DEG; by += .001*DEG)
		{
			const double held = held_turn(by,lead,most);
			assert(held >= last-1e-12 && held-last < .0011*DEG); // Never backwards, never a jump.
			assert(std::fabs(held) <= std::fabs(by)+1e-12);
			assert(std::fabs(held) <= most+(by*lead < 0 ? std::fabs(lead) : 0)+1e-12);
			last = held;
		}
		// The mouse stopped: all the frame was drawn ahead by is taken back.
		assert(held_turn(-lead,lead,most) == -lead);
		assert(held_turn(.4*DEG,lead,most) == .4*DEG);
	}
	puts("PASS clean turns: a turn is held smoothly, a stop is not held at all");
}
static void test_aim()
{
	const Axes ahead{{1,0,0},{0,0,1},{0,1,0}};
	const auto moved = [&](const Axes &to, int axis) { return axis ? pitch_of(to.fwd)-pitch_of(ahead.fwd) : wrapped(heading_of(to.fwd)-heading_of(ahead.fwd)); };
	Own own;
	own.clean = DEG; own.axes = own.rendered = ahead;
	for (const double x : {-10.,-2.,-.5,0.,.5,2.,10.})
		for (const double y : {-6.,-1.,0.,.5,6.})
		{
			const Axes shown = clean_aim(own,turned(ahead,x*DEG,y*DEG));
			assert(std::fabs(moved(shown,0)-held_turn(x*DEG,0,DEG)) < 1e-9 && std::fabs(moved(shown,1)-held_turn(y*DEG,0,DEG)) < 1e-9);
		}
	// A stop with the frame drawn 5 degrees too far: back at once.
	own.lead[0] = -5*DEG;
	assert(std::fabs(moved(clean_aim(own,turned(ahead,5*DEG,0)),0)-5*DEG) < 1e-9);
	own.clean = 0; own.lead[0] = 0;
	assert(std::fabs(moved(clean_aim(own,turned(ahead,8*DEG,0)),0)-8*DEG) < 1e-9);
	puts("PASS clean turns: the camera shown is held both ways, let go on a stop, and as asked when off");
}
}

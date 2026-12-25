// Frame Warp: a ReShade add-on that warps each frame of a game that uses
// NVIDIA Streamline (DLSS) with NVIDIA's own Reflex 2 Frame Warp runtime
// (nvngx_latewarp.dll), right before the frame is presented.
//
// What it takes from the game, without changing any of it:
//   - the camera each frame was drawn with (slSetConstants),
//   - the frame's depth (the buffer tagged as depth, copied on the game's own
//     command list when the game evaluates DLSS),
//   - which frame is being presented (the PCL markers),
//   - the mouse as the game reads it (GetRawInputData).
// The game does not tell Streamline the next frame's camera before a frame is
// presented, so where the camera looks at the present is worked out from the
// mouse: the turn a mouse count makes is measured from the game's own cameras
// all the time, and a frame is only warped while those measurements predict
// the game's next camera (the game is in first person and the mouse turns it).
//
// The warp turns the picture and, with "Movement in the warp" ticked in the
// menu, moves it to where the newest camera the game has made stands (the
// way NVIDIA's plugin does it: the game's next camera, nothing guessed ahead;
// only in a game whose hand-over of the camera is known). A pixel the warp
// cannot fill is NVIDIA's to fill. There is no guard band.
//
// The add-on's own features include:
//
// Base FPS cap (off unless ticked): pace the game's frame starts, after
// Reflex has had its turn. Never sleep in the warp or a generated present.
//
// Drawing ahead (shared by all cameras, default 0.70, adjusted with Page Up / Page Down; kept in
// framewarp-ahead.txt next to the add-on; only in a game whose hand-over of
// the camera is known: Cyberpunk 2077): the one thing that is changed in the
// game. The camera the game hands to its renderer is turned on to where the
// mouse is foretold to point when the card runs the warp of the frame: by the
// reports that have come and the game has not read, and by the mouse's speed
// over the last few milliseconds for the time until then. The game's own
// camera (where it aims and shoots) is not touched. The warp then has only
// the rest to make up.
//
// Input delay (the menu's slider; 0, off, unless set): the warp is aimed where
// the mouse pointed so many milliseconds ago and not where it points now, for
// a smaller warp and a later turn. See g_input_delay_ms.
//
// Extra frames (the menu's slider; 0, off, unless set): the game's newest
// finished frame is warped again to where the mouse points by then and shown
// on a window of the add-on's own over the game's, a number of times before
// the game's next frame. NVIDIA's Frame Warp in THE FINALS warps each frame
// once. See "Frames of the add-on's own, between the game's" below.
//
// Holding the game's frames back while those extra frames are shown: see
// g_layer_test.
//
// Frame generation under the warp (the menu's box; off unless ticked): the
// game's DLSS Frame Generation is let run, and every picture it shows is
// warped, the ones it made too. NVIDIA says Frame Warp is not compatible with
// Frame Generation; this is an experiment. Generating the frames is NVIDIA's
// (the game's own nvngx_dlssg.dll); which camera a made picture is warped
// from, how its aim is spaced, and its picture without the HUD are the
// add-on's. No extra frames while it runs. See g_fg_test.
//
// A look at the warp itself (the menu's Advanced part; nothing of it is kept
// from one run to the next): one frame frozen and warped at every present, a
// wider camera for the warp alone, and black where NVIDIA's runtime had
// nothing to warp. See "A look at the warp itself" below. And a record of the
// mouse and the frames, which changes nothing: see rec.
//
// F10 switches the warp on and off (a high beep: on, a low one: off).

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#define ImTextureID ImU64
#include <imgui.h>
#include <reshade.hpp>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <intrin.h>
#include <d3dcompiler.h>
#include <share.h>
#include <tlhelp32.h>
#include <xinput.h>
#include <wrl/client.h>
#include <DirectXPackedVector.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "latewarp.h"
#include "base_cap.h"
#include "pc_latency.h"
#include "spaced_2x.h"
#pragma comment(lib, "gdi32.lib")

using Microsoft::WRL::ComPtr;

// --- Streamline's structures, as its headers (2.x) lay them out ------------

namespace sl
{
	struct BaseStructure
	{
		BaseStructure *next;
		GUID type;
		size_t version;
	};

	struct FrameToken
	{
		virtual operator uint32_t() const = 0;
	};

	struct ViewportHandle
	{
		BaseStructure base;
		uint32_t value;
	};

	struct Resource
	{
		BaseStructure base;
		char type;
		void *native;
		void *memory;
		void *view;
		uint32_t state;
		uint32_t width;
		uint32_t height;
		uint32_t native_format;
		uint32_t mip_levels;
		uint32_t array_layers;
		uint64_t gpu_virtual_address;
		uint32_t flags;
		uint32_t usage;
		uint16_t internal_flags;
		uint16_t reserved;
	};

	struct Extent
	{
		uint32_t top, left, width, height;
	};

	struct ResourceTag
	{
		BaseStructure base;
		Resource *resource;
		uint32_t type;
		uint32_t lifecycle;
		Extent extent;
	};

	struct Constants
	{
		BaseStructure base;
		float camera_view_to_clip[16];
		float clip_to_camera_view[16];
		float clip_to_lens_clip[16];
		float clip_to_prev_clip[16];
		float prev_clip_to_clip[16];
		float jitter_offset[2];
		float mvec_scale[2];
		float camera_pinhole_offset[2];
		float camera_pos[3];
		float camera_up[3];
		float camera_right[3];
		float camera_fwd[3];
		float camera_near;
		float camera_far;
		float camera_fov;
		float camera_aspect_ratio;
		float motion_vectors_invalid_value;
		uint8_t depth_inverted;
		uint8_t camera_motion_included;
		uint8_t motion_vectors_3d;
		uint8_t reset;
		uint8_t orthographic_projection;
		uint8_t motion_vectors_dilated;
		uint8_t motion_vectors_jittered;
		float min_relative_linear_depth_object_separation;
	};

	const uint32_t FEATURE_DLSS = 0, FEATURE_DLSS_RR = 1001;
	const uint32_t BUFFER_DEPTH = 0, BUFFER_MOTION = 1, BUFFER_HUDLESS = 2, BUFFER_OUTPUT = 4, BUFFER_UI = 23;
	const uint32_t VALID_UNTIL_PRESENT = 1;
	const uint32_t FEATURE_DLSS_G = 1000, FEATURE_REFLEX = 3;
	const uint32_t MARKER_SIMULATION_START = 0, MARKER_PRESENT_START = 4;
}

static_assert(sizeof(sl::BaseStructure) == 32, "sl::BaseStructure");
static_assert(offsetof(sl::Constants, camera_pos) == 32 + 5 * 64 + 24, "sl::Constants");
static_assert(offsetof(sl::Constants, depth_inverted) == 32 + 5 * 64 + 24 + 48 + 20, "sl::Constants");
static_assert(offsetof(sl::ResourceTag, type) == 40, "sl::ResourceTag");
static_assert(offsetof(sl::Resource, state) == 64, "sl::Resource");

// --- Time, log, trace ---------------------------------------------------------

static HMODULE g_module = nullptr;
static LARGE_INTEGER g_frequency, g_started;
static CRITICAL_SECTION g_trace_lock;
static FILE *g_trace = nullptr;

static uint64_t now_us()
{
	LARGE_INTEGER now;
	QueryPerformanceCounter(&now);
	return static_cast<uint64_t>((now.QuadPart - g_started.QuadPart) * 1000000 / g_frequency.QuadPart);
}

static void say(const char *format, ...)
{
	char text[1400];
	va_list args;
	va_start(args, format);
	_vsnprintf_s(text, sizeof(text), _TRUNCATE, format, args);
	va_end(args);
	reshade::log::message(reshade::log::level::info, text);
}

void logf(const char *format, ...)
{
	char text[1024];
	va_list args;
	va_start(args, format);
	_vsnprintf_s(text, sizeof(text), _TRUNCATE, format, args);
	va_end(args);
	reshade::log::message(reshade::log::level::info, text);
}

// A line of the trace (only written when a file framewarp-trace.on lies
// next to the add-on): microseconds, then what the event says.
static void row(const char *format, ...)
{
	if (g_trace == nullptr)
		return;
	char line[768];
	int head = _snprintf_s(line, sizeof(line), _TRUNCATE, "%llu,", now_us());
	va_list args;
	va_start(args, format);
	int body = _vsnprintf_s(line + head, sizeof(line) - head - 2, _TRUNCATE, format, args);
	va_end(args);
	if (body < 0)
		body = static_cast<int>(strlen(line + head));
	line[head + body] = '\n';
	EnterCriticalSection(&g_trace_lock);
	fwrite(line, 1, head + body + 1, g_trace);
	LeaveCriticalSection(&g_trace_lock);
}

static std::wstring beside(const wchar_t *name)
{
	wchar_t path[MAX_PATH] = L"";
	GetModuleFileNameW(g_module, path, MAX_PATH);
	wchar_t *slash = wcsrchr(path, L'\\');
	if (slash != nullptr)
		slash[name[0] != 0 ? 1 : 0] = 0;
	return std::wstring(path) + name;
}

// --- The mouse, as the game reads it ----------------------------------------

static std::atomic<int64_t> g_mouse_x{0}, g_mouse_y{0};

// --- The mouse, as it arrives -------------------------------------------------
//
// With Reflex on, the game reads the mouse once a frame, right before it
// simulates: between then and the present it has read nothing new, though
// the reports are waiting in its queue. (A reader in another process does not
// do: Windows hands a background reader the mouse late and in lumps.)
//
// So the mouse's raw input is made to arrive at a window of the add-on's, on
// a thread of its own, which has each report the moment it comes. Each report
// is kept, and passed on to the game's window as the message the game would
// have had, with a made-up handle in place of the system's; when the game
// asks for that handle's data (GetRawInputData), it is given the kept report.
// The game reads the same reports in the same order as before, and the add-on
// knows exactly which of them the game has read.

struct Arrived
{
	RAWINPUTHEADER header;
	RAWMOUSE mouse;
	// The counts of every report up to and including this one.
	int64_t sum_x, sum_y;
	// When it came.
	uint64_t us;
};
static const uint64_t ARRIVED = 16384;
static Arrived g_arrived[ARRIVED];
// Input delay (the add-on's own, from the menu): the warp is aimed where the mouse pointed this many milliseconds
// ago and not where it points now. A smaller warp for a later turn. 0: off.
static std::atomic<int> g_input_delay_ms{0};
static const int INPUT_DELAY_MOST = 50;
// The newest report (they are numbered from 1), and the newest the game has read (or will never be given).
static std::atomic<uint64_t> g_arrived_count{0}, g_game_took{0};

// --- A record of the mouse and the frames (the menu's Advanced part) ---------
// Nothing is changed by it. Every mouse report, every camera the game hands over and every warp is written to
// framewarp-record.csv beside the game, for three minutes at most: ways of guessing where the mouse will point
// are then tried on it afterwards, away from the game.
//   M, report, when it came (us), the counts so far (x, y)
//   C, when (us), which hand-over, the game's heading, pitch, drawn ahead by (heading, pitch), a frame's time to the
//      screen (us), the time since the hand-over before (us), the newest report, the newest the game had read,
//      the share drawn ahead, which axes could be drawn ahead here (1: the heading, 2: the pitch, 3: both), the
//      speed the stick turned the view at (radians a second: heading, pitch)
//   W, when (us), frame, which hand-over, the newest report the game had read for it, the newest report, radians a
//      count (x, y), drawn ahead by (x, y), turned by (x, y), which picture of how many, made by frame generation,
//      frozen, the mouse known
//   A, when the card got to the warp (us), which hand-over, the report it was aimed by, turned by (x, y), an extra frame
//   L, when (us), the turn the game's look code wrote (degrees: heading, pitch), the mouse as it was told it (x, y), the
//      stick (x, y), the zoom, its step (s), the newest report the game had read, its thread, where it was called from
//   X, when (us), which pad, its packet's number, the left stick (x, y), the right stick (x, y), the triggers (left,
//      right), the buttons: an Xbox pad as the game read it (see "The pad, for the record")
//   P, the same: the pad as the add-on reads it for itself while recording, each time it has changed
static std::atomic<bool> g_rec{false};
static std::mutex g_rec_lock;
static std::string g_rec_text;
static FILE *g_rec_file = nullptr;
static uint64_t g_rec_mouse = 0;
static std::atomic<uint64_t> g_rec_began_us{0};
static const uint64_t REC_MOST_US = 180000000;

static void rec(const char *format, ...)
{
	if (!g_rec.load(std::memory_order_relaxed))
		return;
	char line[320];
	va_list args;
	va_start(args, format);
	const int length = vsnprintf(line, sizeof(line), format, args);
	va_end(args);
	if (length <= 0 || length >= static_cast<int>(sizeof(line)))
		return;
	std::lock_guard<std::mutex> hold(g_rec_lock);
	g_rec_text.append(line, static_cast<size_t>(length));
}
// --- The pad, for the record -----------------------------------------------------
// Cyberpunk 2077 reads an Xbox pad with XInputGetState (which it imports from xinput9_1_0.dll), and a PlayStation
// pad's reports for itself. The first passes through the add-on and is written to the record: when the game reads
// the pad, and what it is told. While recording the add-on also reads the pad for itself, about a thousand times
// a second, to see how much newer than the game's read the stick is known. Nothing is changed by either: the
// warp follows the game's look input separately from this recording.
using XInputGetStateFn = DWORD WINAPI(DWORD, XINPUT_STATE *);
static XInputGetStateFn *g_xinput_get_state = nullptr;
static std::atomic<bool> g_pad_thread{false};
static std::atomic<uint64_t> g_pad_game_reads{0}, g_pad_own_reads{0};

static void rec_pad(char whose, uint64_t now, DWORD user, const XINPUT_STATE &state)
{
	rec("%c,%llu,%lu,%lu,%d,%d,%d,%d,%u,%u,%u\n", whose, now, user, state.dwPacketNumber, static_cast<int>(state.Gamepad.sThumbLX),
		static_cast<int>(state.Gamepad.sThumbLY), static_cast<int>(state.Gamepad.sThumbRX), static_cast<int>(state.Gamepad.sThumbRY),
		static_cast<unsigned int>(state.Gamepad.bLeftTrigger), static_cast<unsigned int>(state.Gamepad.bRightTrigger),
		static_cast<unsigned int>(state.Gamepad.wButtons));
}
static DWORD WINAPI on_xinput_get_state(DWORD user, XINPUT_STATE *state)
{
	const DWORD result = g_xinput_get_state(user, state);
	if (result == ERROR_SUCCESS && state != nullptr && g_rec.load(std::memory_order_relaxed))
	{
		rec_pad('X', now_us(), user, *state);
		g_pad_game_reads.fetch_add(1, std::memory_order_relaxed);
	}
	return result;
}
// (A thread of its own, while a record is made.)
static void pad_thread()
{
	XInputGetStateFn *read = g_xinput_get_state;
	if (read == nullptr)
	{
		HMODULE xinput = LoadLibraryW(L"xinput1_4.dll");
		if (xinput == nullptr)
			xinput = LoadLibraryW(L"xinput9_1_0.dll");
		if (xinput != nullptr)
			read = reinterpret_cast<XInputGetStateFn *>(GetProcAddress(xinput, "XInputGetState"));
	}
	const HANDLE timer = CreateWaitableTimerExW(nullptr, nullptr, 0x00000002 /* CREATE_WAITABLE_TIMER_HIGH_RESOLUTION */, TIMER_ALL_ACCESS);
	bool there[4] = {}, seen[4] = {};
	DWORD packet[4] = {};
	uint64_t looked = 0;
	while (read != nullptr && g_rec.load(std::memory_order_relaxed))
	{
		const uint64_t now = now_us();
		// (Asking after a pad that is not there takes long: once a second.)
		const bool look = looked == 0 || now - looked > 1000000;
		if (look)
			looked = now;
		for (DWORD user = 0; user < 4; user++)
		{
			if (!there[user] && !look)
				continue;
			XINPUT_STATE state = {};
			there[user] = read(user, &state) == ERROR_SUCCESS;
			if (there[user] && (!seen[user] || state.dwPacketNumber != packet[user]))
			{
				seen[user] = true;
				packet[user] = state.dwPacketNumber;
				rec_pad('P', now_us(), user, state);
				g_pad_own_reads.fetch_add(1, std::memory_order_relaxed);
			}
		}
		LARGE_INTEGER due;
		due.QuadPart = -10000;
		if (timer != nullptr && SetWaitableTimer(timer, &due, 0, nullptr, nullptr, FALSE))
			WaitForSingleObject(timer, 5);
		else
			Sleep(1);
	}
	if (timer != nullptr)
		CloseHandle(timer);
	g_pad_thread.store(false);
}

// (The thread that presents, once a present.)
static void rec_flush()
{
	const bool want = g_rec.load(std::memory_order_relaxed);
	if (!want && g_rec_file == nullptr)
		return;
	const uint64_t now = now_us();
	if (g_rec_file == nullptr)
	{
		g_rec_file = _wfsopen(beside(L"framewarp-record.csv").c_str(), L"wb", _SH_DENYWR);
		if (g_rec_file == nullptr)
		{
			g_rec.store(false);
			say("Frame Warp: framewarp-record.csv could not be written; nothing is recorded");
			return;
		}
		setvbuf(g_rec_file, nullptr, _IOFBF, 1 << 20);
		g_rec_mouse = g_arrived_count.load(std::memory_order_acquire);
		g_rec_began_us.store(now);
		{
			std::lock_guard<std::mutex> hold(g_rec_lock);
			g_rec_text.clear();
		}
		g_pad_game_reads.store(0);
		g_pad_own_reads.store(0);
		if (!g_pad_thread.exchange(true))
			std::thread(pad_thread).detach();
		say("Frame Warp: recording the mouse, the pad and the frames (framewarp-record.csv, three minutes at most)");
	}
	const uint64_t newest = g_arrived_count.load(std::memory_order_acquire);
	if (newest - g_rec_mouse > ARRIVED - 2)
		g_rec_mouse = newest - (ARRIVED - 2);
	while (g_rec_mouse < newest)
	{
		const Arrived &one = g_arrived[++g_rec_mouse % ARRIVED];
		fprintf(g_rec_file, "M,%llu,%llu,%lld,%lld\n", g_rec_mouse, one.us, one.sum_x, one.sum_y);
	}
	std::string text;
	{
		std::lock_guard<std::mutex> hold(g_rec_lock);
		text.swap(g_rec_text);
	}
	fwrite(text.data(), 1, text.size(), g_rec_file);
	if (!want || now - g_rec_began_us.load() > REC_MOST_US)
	{
		g_rec.store(false);
		fclose(g_rec_file);
		g_rec_file = nullptr;
		g_rec_began_us.store(0);
		say("Frame Warp: the recording is done (framewarp-record.csv); of an Xbox pad, %llu reads by the game and %llu changes read by the add-on are in it",
			g_pad_game_reads.load(), g_pad_own_reads.load());
	}
}
// When the newest report came.
static std::atomic<uint64_t> g_last_report_us{0};
static std::atomic<bool> g_taken{false};
static HWND g_mouse_window = nullptr;
// Where the game asked for the mouse's input (null: the window with the focus), and how.
static std::atomic<HWND> g_game_mouse_window{nullptr}, g_game_window{nullptr};
static std::atomic<DWORD> g_game_mouse_flags{0};
static std::atomic<uint64_t> g_passed_on{0}, g_kept_back{0};
static const uintptr_t MADE_UP = 0x4657000000000000ull, MADE_UP_MASK = 0xFFFF000000000000ull;

using RegisterRawInputDevicesFn = BOOL WINAPI(PCRAWINPUTDEVICE, UINT, UINT);
static RegisterRawInputDevicesFn *g_register_raw_input_devices = nullptr;

static void took(uint64_t report)
{
	uint64_t before = g_game_took.load(std::memory_order_relaxed);
	while (before < report && !g_game_took.compare_exchange_weak(before, report))
	{
	}
}

// The harness (a plug-in of its own, for testing: it starts the game out of the way and drives it; on only in a
// game started with FRAMEWARP_HARNESS=1) hands the add-on mouse reports of its making, which go the way the
// mouse's own do; and asks for a picture of the screen.
static bool g_harness = false;
static std::atomic<int> g_shot{0};
static const UINT HARNESS_MOVE = WM_APP + 0x157, HARNESS_SHOT = WM_APP + 0x158, HARNESS_BUTTONS = WM_APP + 0x159;

static LRESULT CALLBACK mouse_proc(HWND window, UINT message, WPARAM wparam, LPARAM lparam)
{
	if (g_harness && message == HARNESS_SHOT)
	{
		g_shot.store(1);
		return 0;
	}
	if (g_harness && (message == HARNESS_MOVE || message == HARNESS_BUTTONS))
	{
		HWND to = g_game_mouse_window.load(std::memory_order_relaxed);
		if (to == nullptr)
			to = g_game_window.load(std::memory_order_relaxed);
		const uint64_t report = g_arrived_count.load(std::memory_order_relaxed) + 1;
		const Arrived &last = g_arrived[(report - 1) % ARRIVED];
		Arrived &one = g_arrived[report % ARRIVED];
		const int64_t sum_x = last.sum_x, sum_y = last.sum_y;
		one.header = {};
		one.header.dwType = RIM_TYPEMOUSE;
		one.header.dwSize = sizeof(RAWINPUTHEADER) + sizeof(RAWMOUSE);
		one.header.wParam = RIM_INPUT;
		one.mouse = {};
		if (message == HARNESS_MOVE)
		{
			one.mouse.lLastX = static_cast<LONG>(static_cast<intptr_t>(wparam));
			one.mouse.lLastY = static_cast<LONG>(static_cast<intptr_t>(lparam));
		}
		else
		{
			one.mouse.usButtonFlags = static_cast<USHORT>(wparam);
			one.mouse.usButtonData = static_cast<USHORT>(static_cast<short>(lparam));
		}
		one.sum_x = sum_x + (to != nullptr ? one.mouse.lLastX : 0);
		one.sum_y = sum_y + (to != nullptr ? one.mouse.lLastY : 0);
		one.us = now_us();
		g_arrived_count.store(report, std::memory_order_release);
		if (to != nullptr && PostMessageW(to, WM_INPUT, RIM_INPUT, static_cast<LPARAM>(MADE_UP | report)))
		{
			g_last_report_us.store(now_us(), std::memory_order_relaxed);
			g_passed_on++;
		}
		else
		{
			took(report);
			g_kept_back++;
		}
		return 0;
	}
	if (message == WM_INPUT)
	{
		struct
		{
			RAWINPUTHEADER header;
			RAWMOUSE mouse;
			BYTE more[128];
		} raw;
		UINT size = sizeof(raw);
		if (GetRawInputData(reinterpret_cast<HRAWINPUT>(lparam), RID_INPUT, &raw, &size, sizeof(RAWINPUTHEADER)) != static_cast<UINT>(-1) &&
			raw.header.dwType == RIM_TYPEMOUSE)
		{
			// On to the game, as it would have had it: while the game has the focus (or always, if it asked for that).
			HWND to = g_game_mouse_window.load(std::memory_order_relaxed);
			if (to == nullptr)
				to = g_game_window.load(std::memory_order_relaxed);
			bool ours = (g_game_mouse_flags.load(std::memory_order_relaxed) & RIDEV_INPUTSINK) != 0;
			bool front = false;
			if (const HWND focus = GetForegroundWindow())
			{
				DWORD process = 0;
				GetWindowThreadProcessId(focus, &process);
				front = process == GetCurrentProcessId();
			}
			// (A report the game is not to have, the mouse being another window's, does not turn its picture either.)
			const bool passed = to != nullptr && (front || ours);
			const uint64_t report = g_arrived_count.load(std::memory_order_relaxed) + 1;
			const Arrived &last = g_arrived[(report - 1) % ARRIVED];
			Arrived &one = g_arrived[report % ARRIVED];
			const bool relative = passed && (raw.mouse.usFlags & MOUSE_MOVE_ABSOLUTE) == 0;
			const int64_t sum_x = last.sum_x + (relative ? raw.mouse.lLastX : 0), sum_y = last.sum_y + (relative ? raw.mouse.lLastY : 0);
			one.header = raw.header;
			one.mouse = raw.mouse;
			one.sum_x = sum_x;
			one.sum_y = sum_y;
			one.us = now_us();
			g_arrived_count.store(report, std::memory_order_release);
			if (passed)
				g_last_report_us.store(now_us(), std::memory_order_relaxed);

			if (passed && PostMessageW(to, WM_INPUT, front ? RIM_INPUT : RIM_INPUTSINK, static_cast<LPARAM>(MADE_UP | report)))
				g_passed_on++;
			else
			{
				// (Never to be read by the game: not news to it either.)
				took(report);
				g_kept_back++;
			}
		}
	}
	return DefWindowProcW(window, message, wparam, lparam);
}

static DWORD WINAPI mouse_thread(void *ready)
{
	SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
	WNDCLASSW cls = {};
	cls.lpfnWndProc = mouse_proc;
	cls.hInstance = g_module;
	cls.lpszClassName = L"FrameWarpMouse";
	RegisterClassW(&cls);
	g_mouse_window = CreateWindowExW(0, cls.lpszClassName, L"", 0, 0, 0, 0, 0, HWND_MESSAGE, nullptr, g_module, nullptr);
	SetEvent(static_cast<HANDLE>(ready));
	if (g_mouse_window == nullptr)
		return 1;
	MSG message;
	while (GetMessageW(&message, nullptr, 0, 0) > 0)
		DispatchMessageW(&message);
	return 0;
}

// The registration the game made (or is making) for the mouse, with our
// window in place of its own. Not for a registration that is not plainly the mouse's.
static bool ours_instead(RAWINPUTDEVICE &device)
{
	const DWORD kind = device.dwFlags & 0x30;
	if (g_mouse_window == nullptr || device.usUsagePage != 1 || device.usUsage != 2 || (device.dwFlags & RIDEV_REMOVE) != 0 || kind == RIDEV_EXCLUDE ||
		kind == RIDEV_PAGEONLY)
		return false;
	g_game_mouse_flags.store(device.dwFlags);
	g_game_mouse_window.store(device.hwndTarget);
	device.dwFlags |= RIDEV_INPUTSINK;
	device.hwndTarget = g_mouse_window;
	return true;
}

static BOOL WINAPI on_register_raw_input_devices(PCRAWINPUTDEVICE devices, UINT count, UINT size)
{
	if (devices == nullptr || size != sizeof(RAWINPUTDEVICE) || count == 0 || count > 64)
		return g_register_raw_input_devices(devices, count, size);
	RAWINPUTDEVICE mine[64];
	memcpy(mine, devices, count * sizeof(RAWINPUTDEVICE));
	bool taking = false, leaving = false;
	for (UINT i = 0; i < count; i++)
	{
		if (mine[i].usUsagePage == 1 && mine[i].usUsage == 2 && (mine[i].dwFlags & RIDEV_REMOVE) != 0)
			leaving = true;
		else if (ours_instead(mine[i]))
			taking = true;
	}
	const BOOL done = g_register_raw_input_devices(mine, count, size);
	if (done && (taking || leaving))
	{
		g_taken.store(taking);
		say("Frame Warp: the game %s the mouse's raw input (flags 0x%lX)%s", taking ? "registered for" : "let go of", g_game_mouse_flags.load(),
			taking ? "; it arrives at the add-on first" : "");
	}
	return done;
}

// Once: the window, and the mouse if the game has registered for it already.
static void start_mouse()
{
	static bool started = false;
	if (started)
		return;
	started = true;
	const HANDLE ready = CreateEventW(nullptr, TRUE, FALSE, nullptr);
	const HANDLE thread = ready != nullptr ? CreateThread(nullptr, 0, mouse_thread, ready, 0, nullptr) : nullptr;
	if (thread == nullptr || WaitForSingleObject(ready, 2000) != WAIT_OBJECT_0 || g_mouse_window == nullptr)
	{
		say("Frame Warp: no window for the mouse; it is taken as the game reads it");
		return;
	}
	CloseHandle(thread);
	UINT count = 0;
	GetRegisteredRawInputDevices(nullptr, &count, sizeof(RAWINPUTDEVICE));
	RAWINPUTDEVICE devices[64];
	if (count == 0 || count > 64 || GetRegisteredRawInputDevices(devices, &count, sizeof(RAWINPUTDEVICE)) == static_cast<UINT>(-1))
	{
		say("Frame Warp: the game has not registered for raw input yet; the mouse is taken over when it does");
		return;
	}
	for (UINT i = 0; i < count; i++)
	{
		const DWORD flags = devices[i].dwFlags;
		if (!ours_instead(devices[i]))
			continue;
		if (RegisterRawInputDevices(&devices[i], 1, sizeof(RAWINPUTDEVICE)))
		{
			g_taken.store(true);
			say("Frame Warp: the game had registered for the mouse's raw input (flags 0x%lX); it arrives at the add-on first now", flags);
		}
		else
			say("Frame Warp: the mouse's raw input could not be taken over (error %lu); it is taken as the game reads it", GetLastError());
		return;
	}
	say("Frame Warp: the game has not registered for the mouse's raw input yet; it is taken over when it does");
}

// --- What is known of each frame ---------------------------------------------

struct Vec3
{
	double x, y, z;
};

static Vec3 vec(const float *v)
{
	return {v[0], v[1], v[2]};
}
static double dot(const Vec3 &a, const Vec3 &b)
{
	return a.x * b.x + a.y * b.y + a.z * b.z;
}

// A camera's three directions in the world (the world's Z is up).
struct Axes
{
	Vec3 right, up, fwd;
};

// `part` of the way from camera `a` to camera `b`, which are not far apart.
static Axes partway(const Axes &a, const Axes &b, double part)
{
	const double rest = 1.0 - part;
	const auto unit = [](const Vec3 &v) {
		const double length = std::sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
		return Vec3{v.x / length, v.y / length, v.z / length};
	};
	const auto less = [](const Vec3 &v, const Vec3 &along) {
		const double by = v.x * along.x + v.y * along.y + v.z * along.z;
		return Vec3{v.x - along.x * by, v.y - along.y * by, v.z - along.z * by};
	};
	Axes mid;
	const auto mix = [&](const Vec3 &u, const Vec3 &v) { return Vec3{u.x * rest + v.x * part, u.y * rest + v.y * part, u.z * rest + v.z * part}; };
	mid.fwd = unit(mix(a.fwd, b.fwd));
	mid.right = unit(less(mix(a.right, b.right), mid.fwd));
	mid.up = unit(less(less(mix(a.up, b.up), mid.fwd), mid.right));
	return mid;
}

// The camera turned by `heading` about the world's up and then by `pitch`
// about its own right (radians; the heading is atan2(fwd.y, fwd.x), the
// pitch asin(fwd.z)).
static Axes turned(const Axes &a, double heading, double pitch)
{
	const double c = std::cos(heading), s = std::sin(heading);
	const auto about_up = [&](const Vec3 &v) { return Vec3{v.x * c - v.y * s, v.x * s + v.y * c, v.z}; };
	const Vec3 right = about_up(a.right), up = about_up(a.up), fwd = about_up(a.fwd);
	const double cp = std::cos(pitch), sp = std::sin(pitch);
	return {right, {up.x * cp - fwd.x * sp, up.y * cp - fwd.y * sp, up.z * cp - fwd.z * sp},
		{fwd.x * cp + up.x * sp, fwd.y * cp + up.y * sp, fwd.z * cp + up.z * sp}};
}

static double heading_of(const Vec3 &fwd)
{
	return std::atan2(fwd.y, fwd.x);
}
static double pitch_of(const Vec3 &fwd)
{
	return std::asin(std::clamp(fwd.z, -1.0, 1.0));
}
static double wrapped(double angle)
{
	const double pi = 3.14159265358979323846;
	while (angle > pi)
		angle -= 2 * pi;
	while (angle < -pi)
		angle += 2 * pi;
	return angle;
}
static double between(const Vec3 &a, const Vec3 &b)
{
	return std::acos(std::clamp(dot(a, b), -1.0, 1.0));
}

// World to view for a camera at the origin (the warp turns, it does not
// move, so both cameras are put there): rows are the world's axes, columns
// the camera's right, up and forward.
static void world_to_view(const Axes &a, float out[16])
{
	const float m[16] = {
		static_cast<float>(a.right.x), static_cast<float>(a.up.x), static_cast<float>(a.fwd.x), 0,
		static_cast<float>(a.right.y), static_cast<float>(a.up.y), static_cast<float>(a.fwd.y), 0,
		static_cast<float>(a.right.z), static_cast<float>(a.up.z), static_cast<float>(a.fwd.z), 0,
		0, 0, 0, 1};
	memcpy(out, m, sizeof(m));
}

// The same for a camera that stands `at` from where the world is counted from.
static void world_to_view_at(const Axes &a, const double at[3], float out[16])
{
	world_to_view(a, out);
	out[12] = static_cast<float>(-(at[0] * a.right.x + at[1] * a.right.y + at[2] * a.right.z));
	out[13] = static_cast<float>(-(at[0] * a.up.x + at[1] * a.up.y + at[2] * a.up.z));
	out[14] = static_cast<float>(-(at[0] * a.fwd.x + at[1] * a.fwd.y + at[2] * a.fwd.z));
}

// From one place to another, if that is a step: not nothing (a tenth of a millimetre) and not a jump (a metre).
static bool stepped(const double from[3], const double to[3], double out[3])
{
	const double step[3] = {to[0] - from[0], to[1] - from[1], to[2] - from[2]};
	const double far_off = std::sqrt(step[0] * step[0] + step[1] * step[1] + step[2] * step[2]);
	const bool is = far_off > 1e-4 && far_off < 1.0;
	for (int i = 0; i < 3; i++)
		out[i] = is ? step[i] : 0.0;
	return is;
}

// A check of the camera's place and of the matrices built from it: the game
// tells Streamline, with each frame, the matrix from this frame's picture to
// the one before. The same matrix is built here from the two cameras, and the
// two are compared by where they put points of the picture (in pixels of a
// picture 2560 wide), with the camera's place and without it.
struct Placed
{
	uint64_t count = 0;
	double off_sum = 0, off_most = 0, without_sum = 0, step_sum = 0;
};
static Placed g_placed;
// The camera's place goes into the warp only while that check holds: a score
// that a frame in agreement raises by one and one out of it lowers by four
// (0 to 60; in the warp from 30).
static std::atomic<int> g_place_score{0};
static const int PLACE_ON = 30, PLACE_MOST = 60;
#include "camera_profiles.h"
#include "markers.h"

struct Frame
{
	views::Pose profile = {};
	uint32_t index = 0xFFFFFFFFu;
	bool has_camera = false, has_mouse = false;
	Axes axes = {};
	float view_to_clip[16] = {};
	float fov = 0;
	bool depth_inverted = false;
	// Where the camera stands in the game's world.
	double pos[3] = {};
	bool has_pos = false;
	// The mouse's sums and the time when the game began to simulate the frame.
	int64_t mouse[2] = {};
	uint64_t simulated_us = 0;
	// The newest mouse report the game had read by then (if the mouse arrives at the add-on first).
	uint64_t game_took = 0;
	bool taken = false;
	// Which of our copies holds its depth, and the part of it that counts.
	int depth = -1;
	uint32_t depth_size[2] = {};
	// Which of our copies holds its motion vectors (-1: none that can be used), what turns one into a share of the
	// picture, and how a point of its picture goes to the frame before's (Streamline's: a row of four times it).
	int motion = -1;
	bool has_motion = false;
	float motion_scale[2] = {};
	float clip_to_before[16] = {};
	// How far ahead of the game's own camera the frame was drawn (heading and pitch, radians; see "Drawing ahead").
	double lead[2] = {};
	bool has_lead = false;
	// The stick's turn summed up to the camera it was drawn with (see "The stick").
	double stick[2] = {};
	// Which of the cameras handed over it was drawn with (counted from 1; 0: not known), and where that one stands.
	uint64_t handed = 0;
	double handed_pos[3] = {};
	// The markers in its HUD that belong to a place in the world (see markers.h).
	std::shared_ptr<const markers::Marks> marks;
};

// Everything below is under this lock: the game's threads write, the thread
// that presents reads.
static CRITICAL_SECTION g_lock;
static Frame g_frames[64];

static Frame &frame_for(uint32_t index)
{
	Frame &frame = g_frames[index & 63];
	if (frame.index != index)
	{
		frame = Frame{};
		frame.index = index;
	}
	return frame;
}

// --- How far a mouse count turns the camera, measured ------------------------

// One axis (0: the heading from the mouse's x, 1: the pitch from its y).
struct Axis
{
	// Radians a count, once enough frames agree on it.
	double per_count = 0;
	bool known = false;
	// What the last frames the mouse moved in gave, each on its own.
	double window[15] = {};
	int count = 0, next = 0;
	// Raised by a frame the measure foretold, cut by one it did not; the
	// axis is warped while it is high.
	int trust = 0;
	// The last frames the mouse moved in: its counts, and the turn the camera made. See SWAY.
	double said[32] = {}, did[32] = {};
	int said_count = 0, said_next = 0;
};
static Axis g_axis[2];
static const int TRUST_MOST = 24, TRUST_ON = 12, TRUST_CUT = 6;
// The game turns the camera a little by itself as the player walks (in Cyberpunk 2077 about twice a second; in a
// record of play, by under 0.23 degrees a frame for 95 frames in 100 and under 0.85 for 99). It comes on top of what
// the mouse does: a count went on turning the camera by the same 0.03 degrees throughout. A frame that is off by no
// more than this is therefore not held against the mouse straight away. It is, if the camera did not turn at all
// (a menu), or if over the last frames the camera has not turned by what the counts foretell: the turn fitted to
// the counts by least squares, and the fit off from one by more than 0.15 and by more than 3.5 of its own
// uncertainties. Otherwise the frame is left open: trust neither raised nor cut. Tried on the record: the axes were
// trusted on 91% and 86% of the frames the mouse moved in (82% and 69% before), and with the camera made to turn
// half as much, or not at all under the same sway, on about as few as before (5% and 19% against 3% and 14%).
static const double SWAY = 0.0087;

struct Checks
{
	uint64_t told = 0, missed = 0, open = 0;
	double off_sum = 0, off_most = 0;
};
static Checks g_checks[2];

// How far the camera built from the measures (as the warp builds its own)
// was from the game's next camera.
struct Built
{
	uint64_t count = 0;
	double off_sum = 0, off_most = 0;
};
static Built g_built;

// The camera turned by `angle` while the game was handed `counts` of the mouse.
// The game's own look code passes through the add-on (Cyberpunk 2077: see Looked). It then says what the mouse turns
// and by how much, and nothing of that is worked out from the camera.
static bool g_look_hooked = false;

static void measured(int which, double counts, double angle)
{
	Axis &axis = g_axis[which];
	if (g_look_hooked)
	{
		// (Only counted: how well what the look code said foretold the game's next camera.)
		if (counts != 0 && axis.known && axis.trust >= TRUST_ON)
		{
			const double told = axis.per_count * counts, off = std::fabs(angle - told);
			Checks &checks = g_checks[which];
			checks.told++;
			checks.missed += off > 1.5 * std::fabs(axis.per_count) + 0.1 * std::fabs(told) ? 1 : 0;
			checks.off_sum += off;
			checks.off_most = std::max(checks.off_most, off);
		}
		return;
	}
	if (counts == 0)
	{
		// Turned by something else (a scene, a pad, a vehicle): not the mouse's to foretell.
		if (std::fabs(angle) > 0.01)
			axis.trust = std::max(0, axis.trust - TRUST_CUT);
		return;
	}
	if (axis.known)
	{
		const double told = axis.per_count * counts, off = std::fabs(angle - told);
		const double within = 1.5 * std::fabs(axis.per_count) + 0.1 * std::fabs(told);
		const int kept = static_cast<int>(sizeof(axis.said) / sizeof(axis.said[0]));
		axis.said[axis.said_next] = counts;
		axis.did[axis.said_next] = angle;
		axis.said_next = (axis.said_next + 1) % kept;
		axis.said_count = std::min(kept, axis.said_count + 1);
		// 1: foretold, -1: not, 0: left open.
		int verdict = off <= within ? 1 : -1;
		if (verdict < 0 && std::fabs(angle) < 1e-5)
			// (The camera stood still: what came before says nothing of what the mouse is moving now.)
			axis.said_count = axis.said_next = 0;
		else if (verdict < 0 && off <= within + SWAY)
		{
			verdict = 0;
			if (axis.said_count >= 8)
			{
				double both = 0, square = 0;
				for (int i = 0; i < axis.said_count; i++)
				{
					const double t = axis.per_count * axis.said[i];
					both += t * axis.did[i];
					square += t * t;
				}
				const double fit = square > 0 ? both / square : 1;
				double left = 0;
				for (int i = 0; i < axis.said_count; i++)
				{
					const double rest = axis.did[i] - fit * axis.per_count * axis.said[i];
					left += rest * rest;
				}
				const double unsure = square > 0 ? std::sqrt(left / ((axis.said_count - 1) * square)) : 0;
				if (std::fabs(fit - 1) > std::max(0.15, 3.5 * unsure))
					verdict = -1;
			}
		}
		const bool right = verdict > 0;
		if (verdict != 0)
			axis.trust = right ? std::min(TRUST_MOST, axis.trust + 1) : std::max(0, axis.trust - TRUST_CUT);
		Checks &checks = g_checks[which];
		checks.told++;
		checks.missed += verdict < 0 ? 1 : 0;
		checks.open += verdict == 0 ? 1 : 0;
		checks.off_sum += off;
		checks.off_most = std::max(checks.off_most, off);
	}
	if (std::fabs(counts) < 6 || std::fabs(counts) > 4000)
		return;
	axis.window[axis.next] = angle / counts;
	axis.next = (axis.next + 1) % 15;
	axis.count = std::min(15, axis.count + 1);
	if (axis.count < 8)
		return;
	double sorted[15];
	std::copy(axis.window, axis.window + axis.count, sorted);
	std::sort(sorted, sorted + axis.count);
	const double middle = sorted[axis.count / 2];
	int agree = 0;
	for (int i = 0; i < axis.count; i++)
		agree += std::fabs(sorted[i] - middle) <= 0.15 * std::fabs(middle) ? 1 : 0;
	// (A middle of nothing: the mouse is moving something that is not the camera, a menu's pointer.)
	if (std::fabs(middle) > 2e-5 && agree * 10 >= axis.count * 6)
	{
		axis.per_count = middle;
		axis.known = true;
	}
}

// --- The frame's depth, copied ------------------------------------------------

struct DepthTag
{
	ID3D12Resource *texture = nullptr;
	uint32_t state = 0;
	uint32_t size[2] = {};
};
static DepthTag g_depth_tag, g_motion_tag;

static ID3D12Device *g_device = nullptr;
// The device as the game has it: ReShade's wrapper of the one above (and
// Streamline's of that). ReShade wraps descriptor heaps, and only a command
// list made through its device takes a wrapped heap; NVIDIA's runtime binds
// heaps made through the game's device, so the list it records on must be
// made through that device too.
static ComPtr<ID3D12Device> g_game_device;
static ComPtr<ID3D12Resource> g_depth[3], g_motion[3];
static uint64_t g_depth_like[3] = {}, g_motion_like[3] = {};
// Textures no longer used, each kept until lists that may name it have run.
static std::vector<std::pair<uint64_t, ComPtr<ID3D12Resource>>> g_retired;
static std::atomic<uint64_t> g_presents{0};

static const D3D12_RESOURCE_STATES REST = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;

static D3D12_RESOURCE_BARRIER transition(ID3D12Resource *resource, D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after)
{
	D3D12_RESOURCE_BARRIER barrier = {};
	barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
	barrier.Transition.pResource = resource;
	barrier.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
	barrier.Transition.StateBefore = before;
	barrier.Transition.StateAfter = after;
	return barrier;
}

static ComPtr<ID3D12Resource> texture(DXGI_FORMAT format, uint64_t width, uint32_t height, D3D12_RESOURCE_FLAGS flags)
{
	D3D12_HEAP_PROPERTIES heap = {};
	heap.Type = D3D12_HEAP_TYPE_DEFAULT;
	D3D12_RESOURCE_DESC desc = {};
	desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
	desc.Width = width;
	desc.Height = height;
	desc.DepthOrArraySize = 1;
	desc.MipLevels = 1;
	desc.Format = format;
	desc.SampleDesc.Count = 1;
	desc.Flags = flags;
	ComPtr<ID3D12Resource> made;
	if (FAILED(g_device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, REST, nullptr, IID_PPV_ARGS(&made))))
		return nullptr;
	return made;
}

static std::atomic<bool> g_on{true}, g_gave_up{false};
static base_cap::Limiter g_cap;
static int g_cap_choice = 8000; // Menu preference, retained when the cap is off.
// Whether the camera's going through the world (walking) is in the warp, or its turning alone.
static std::atomic<bool> g_move{false};

static void load_movement()
{
	bool move = false;
	g_move.store(reshade::get_config_value(nullptr, "FrameWarp", "Movement", move) && move);
}
// A check of the whole path without anyone at the mouse: with a file
// framewarp-selftest.on next to the add-on, the first frames that have a
// camera and a depth are warped by a sixth of a degree, whatever the mouse does.
static int g_selftest = 0;
static std::atomic<uint64_t> g_depth_copies{0};

// On the game's own list, while the picture is as the game tagged it: it is
// copied into one of three textures of ours (`kept`), since the game draws the
// next frame's over it. `slot_of`: where a frame keeps which of them has its. (Under the lock.)
static bool copy_tagged(const DepthTag &tag, DXGI_FORMAT format, D3D12_RESOURCE_FLAGS flags, ComPtr<ID3D12Resource> (&kept)[3], uint64_t (&kept_like)[3], int Frame::*slot_of,
	uint32_t index, ID3D12GraphicsCommandList *list)
{
	const D3D12_RESOURCE_DESC desc = tag.texture->GetDesc();
	const int slot = static_cast<int>(index % 3);
	const uint64_t like[3] = {desc.Width, desc.Height, static_cast<uint64_t>(format)};
	if (memcmp(like, kept_like, sizeof(like)) != 0)
	{
		for (ComPtr<ID3D12Resource> &old : kept)
			if (old != nullptr)
				g_retired.emplace_back(g_presents.load() + 600, std::move(old));
		memcpy(kept_like, like, sizeof(like));
		for (Frame &frame : g_frames)
			frame.*slot_of = -1;
	}
	if (kept[slot] == nullptr)
	{
		kept[slot] = texture(format, desc.Width, desc.Height, flags);
		if (kept[slot] == nullptr)
			return false;
	}
	ID3D12Resource *ours = kept[slot].Get();
	const D3D12_RESOURCE_STATES tagged = static_cast<D3D12_RESOURCE_STATES>(tag.state);
	const bool readable = (tagged & D3D12_RESOURCE_STATE_COPY_SOURCE) != 0;
	D3D12_RESOURCE_BARRIER to[2] = {transition(ours, REST, D3D12_RESOURCE_STATE_COPY_DEST), transition(tag.texture, tagged, D3D12_RESOURCE_STATE_COPY_SOURCE)};
	D3D12_RESOURCE_BARRIER from[2] = {transition(ours, D3D12_RESOURCE_STATE_COPY_DEST, REST), transition(tag.texture, D3D12_RESOURCE_STATE_COPY_SOURCE, tagged)};
	list->ResourceBarrier(readable ? 1 : 2, to);
	D3D12_TEXTURE_COPY_LOCATION source = {}, target = {};
	source.pResource = tag.texture;
	source.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
	target.pResource = ours;
	target.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
	list->CopyTextureRegion(&target, 0, 0, 0, &source, nullptr);
	list->ResourceBarrier(readable ? 1 : 2, from);
	frame_for(index).*slot_of = slot;
	return true;
}
static void copy_depth(uint32_t index, ID3D12GraphicsCommandList *list)
{
	const DepthTag tag = g_depth_tag;
	if (tag.texture == nullptr || g_device == nullptr || list == nullptr)
		return;
	const D3D12_RESOURCE_DESC desc = tag.texture->GetDesc();
	if (desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || desc.SampleDesc.Count != 1)
		return;
	// Read as plain numbers where the format allows a copy into one that is.
	DXGI_FORMAT format = desc.Format;
	D3D12_RESOURCE_FLAGS flags = desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
	switch (desc.Format)
	{
	case DXGI_FORMAT_R32_TYPELESS:
	case DXGI_FORMAT_D32_FLOAT:
	case DXGI_FORMAT_R32_FLOAT:
		format = DXGI_FORMAT_R32_FLOAT;
		flags = D3D12_RESOURCE_FLAG_NONE;
		break;
	case DXGI_FORMAT_R16_TYPELESS:
	case DXGI_FORMAT_D16_UNORM:
	case DXGI_FORMAT_R16_UNORM:
		format = DXGI_FORMAT_R16_UNORM;
		flags = D3D12_RESOURCE_FLAG_NONE;
		break;
	default:
		break;
	}
	if (!copy_tagged(tag, format, flags, g_depth, g_depth_like, &Frame::depth, index, list))
		return;
	Frame &frame = frame_for(index);
	frame.depth_size[0] = tag.size[0] != 0 ? tag.size[0] : static_cast<uint32_t>(desc.Width);
	frame.depth_size[1] = tag.size[1] != 0 ? tag.size[1] : desc.Height;
	g_depth_copies.fetch_add(1, std::memory_order_relaxed);
}
// The motion vectors, where each belongs to one pixel of the depth: what the gun is told from the scene by (see MASK_SOURCE).
static void copy_motion(uint32_t index, ID3D12GraphicsCommandList *list)
{
	const DepthTag tag = g_motion_tag;
	if (tag.texture == nullptr || g_device == nullptr || list == nullptr)
		return;
	const D3D12_RESOURCE_DESC desc = tag.texture->GetDesc();
	if (desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || desc.SampleDesc.Count != 1 || desc.Width != g_depth_like[0] || desc.Height != g_depth_like[1])
		return;
	if (desc.Format == DXGI_FORMAT_R16G16_FLOAT || desc.Format == DXGI_FORMAT_R16G16_TYPELESS)
		copy_tagged(tag, DXGI_FORMAT_R16G16_FLOAT, D3D12_RESOURCE_FLAG_NONE, g_motion, g_motion_like, &Frame::motion, index, list);
	else if (desc.Format == DXGI_FORMAT_R32G32_FLOAT || desc.Format == DXGI_FORMAT_R32G32_TYPELESS)
		copy_tagged(tag, DXGI_FORMAT_R32G32_FLOAT, D3D12_RESOURCE_FLAG_NONE, g_motion, g_motion_like, &Frame::motion, index, list);
}

static void hudlook_tagged(void *list, ID3D12Resource *picture);

// --- The picture without the HUD, and the HUD ---------------------------------
//
// A game that can do DLSS frame generation hands Streamline, while that is
// switched on, the frame without its HUD and the HUD's own colour and alpha.
// Those are what NVIDIA's Frame Warp takes to leave the HUD where it is. Each
// is copied when the game tags it (on the game's list, if it gives one, or
// at the present if the game says it stays valid until then).

struct Layer
{
	ComPtr<ID3D12Resource> copy;
	// The two copies before this one: the frame on screen may still be warped from its own (see "Frames of the add-on's own").
	ComPtr<ID3D12Resource> spare[2];
	uint64_t like[3] = {};
	// Tagged since the last present, and copied on the game's list already.
	bool fresh = false, copied = false;
	// Not copied yet: the game's own texture, and the state it is in.
	ID3D12Resource *held = nullptr;
	uint32_t held_state = 0;
	// How many times it was tagged and copied.
	uint64_t tagged = 0;
};
static Layer g_hudless, g_ui;
// The picture without the HUD of each of the game's last frames, by the frame's number: as it stood when the game
// said it was about to present that frame. (Under frame generation the pictures of a frame are presented by
// NVIDIA's thread, while the game may have tagged the next frame's already.) (Under the lock.)
struct Scene
{
	uint32_t index = 0xFFFFFFFFu;
	ComPtr<ID3D12Resource> picture, layer;
	// What glows on the gun, drawn apart from the frame (see sights.h).
	ComPtr<ID3D12Resource> sight;
	// The game was given this frame without its HUD to show (see "The HUD, laid on last").
	bool bare = false;
};
static Scene g_scenes[4];

// --- The HUD, laid on last (Cyberpunk 2077, under frame generation) -------------
// Frame generation and the warp both work on the frame without its HUD, and the HUD is laid on each picture after
// them: so neither touches it. The game writes the frame with the HUD and the frame without in one step (see "The
// HUD's cover, from the game's own step") and shows the first. Here the second is copied over the first, on the
// game's own list, right after the first was copied for the add-on: what the game shows, and what frame generation
// makes its pictures from, has no HUD in it. At each present, after the warp, the HUD is laid on from the copy:
//     shown = frame with HUD + (1 - the HUD's cover) x (this picture - frame without HUD)
// which is the game's own frame with its HUD exactly where the picture is that frame, and the HUD as the game drew
// it over whatever the picture is where it is not. (The add-on's own step, not NVIDIA's: its runtime is given a
// picture with no HUD in it and no HUD to leave.) Not wanted: framewarp-hudlast.off next to the add-on.
// (Under the lock: the count of the HUD's copies at the last frame shown bare.)
static uint64_t g_ui_bare_tag = 0;
// Wanted, and the present's side is ready for it: set at each present.
static std::atomic<bool> g_bare_wanted{false};
// (Looks: without frame generation too, framewarp-hudlast-test.on; the HUD not laid on, framewarp-hudlast-nolay.on.)
static std::atomic<bool> g_bare_test{false}, g_bare_nolay{false}, g_bare_off{false};
static std::atomic<uint64_t> g_bare_frames{0}, g_bare_laid{0}, g_bare_missed{0};
static std::atomic<uint64_t> g_layer_copies{0};

// A format a copy can be made in and NVIDIA's runtime can read.
static DXGI_FORMAT readable(DXGI_FORMAT format)
{
	switch (format)
	{
	case DXGI_FORMAT_R8G8B8A8_TYPELESS:
		return DXGI_FORMAT_R8G8B8A8_UNORM;
	case DXGI_FORMAT_B8G8R8A8_TYPELESS:
		return DXGI_FORMAT_B8G8R8A8_UNORM;
	case DXGI_FORMAT_R10G10B10A2_TYPELESS:
		return DXGI_FORMAT_R10G10B10A2_UNORM;
	case DXGI_FORMAT_R16G16B16A16_TYPELESS:
		return DXGI_FORMAT_R16G16B16A16_FLOAT;
	default:
		return format;
	}
}

// The game's texture into the layer's copy, on `list`. (Under the lock.)
static bool copy_layer(Layer &layer, ID3D12Resource *from, uint32_t state, ID3D12GraphicsCommandList *list)
{
	if (from == nullptr || g_device == nullptr || list == nullptr)
		return false;
	const D3D12_RESOURCE_DESC desc = from->GetDesc();
	if (desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || desc.SampleDesc.Count != 1)
		return false;
	const DXGI_FORMAT format = readable(desc.Format);
	const uint64_t like[3] = {desc.Width, desc.Height, static_cast<uint64_t>(format)};
	if (memcmp(like, layer.like, sizeof(like)) != 0)
		for (ComPtr<ID3D12Resource> *old : {std::addressof(layer.copy), std::addressof(layer.spare[0]), std::addressof(layer.spare[1])})
			if (*old != nullptr)
				g_retired.emplace_back(g_presents.load() + 600, std::move(*old));
	std::swap(layer.copy, layer.spare[0]);
	std::swap(layer.spare[0], layer.spare[1]);
	if (memcmp(like, layer.like, sizeof(like)) != 0 || layer.copy == nullptr)
	{
		layer.copy = texture(format, desc.Width, desc.Height, D3D12_RESOURCE_FLAG_NONE);
		if (layer.copy == nullptr)
			return false;
		memcpy(layer.like, like, sizeof(like));
	}
	const D3D12_RESOURCE_STATES tagged = static_cast<D3D12_RESOURCE_STATES>(state);
	const bool as_it_is = (tagged & D3D12_RESOURCE_STATE_COPY_SOURCE) != 0;
	D3D12_RESOURCE_BARRIER to[2] = {transition(layer.copy.Get(), REST, D3D12_RESOURCE_STATE_COPY_DEST), transition(from, tagged, D3D12_RESOURCE_STATE_COPY_SOURCE)};
	D3D12_RESOURCE_BARRIER back[2] = {transition(layer.copy.Get(), D3D12_RESOURCE_STATE_COPY_DEST, REST), transition(from, D3D12_RESOURCE_STATE_COPY_SOURCE, tagged)};
	list->ResourceBarrier(as_it_is ? 1 : 2, to);
	D3D12_TEXTURE_COPY_LOCATION source = {}, target = {};
	source.pResource = from;
	source.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
	target.pResource = layer.copy.Get();
	target.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
	list->CopyTextureRegion(&target, 0, 0, 0, &source, nullptr);
	list->ResourceBarrier(as_it_is ? 1 : 2, back);
	g_layer_copies.fetch_add(1, std::memory_order_relaxed);
	return true;
}

// --- The HUD's cover, from the game's own step (Cyberpunk 2077) ----------------

// Cyberpunk 2077 hands Streamline the frame without its HUD and nothing of the HUD itself. How it lays the HUD on
// the frame, read from a record of a frame's steps and from the two compute shaders that do it:
//   - the HUD is drawn flat into a picture of its own, and blurred copies of it are made;
//   - one compute step then writes two pictures in one go, tile by tile: the frame with the HUD and the frame without
//     (the one handed over). A tile with HUD in it is run by one shader, the others by a plainer one;
//   - in the first, the HUD is bent (so it does not sit where it was drawn), and each pixel of the frame under it is
//     multiplied by (1 - the HUD's alpha there) x (1 - the HUD's shadow there), with the HUD's colour and glow added.
// So the HUD's cover of a pixel is 1 - (1 - alpha)(1 - shadow), and it is only known inside that shader. Both
// pictures are written with alpha 1, which nothing reads. The add-on gives the game the same two shaders with that
// one number written in place of the 1 in the frame with the HUD (0 where there is no HUD): nothing else in them is
// changed. They are the game's own code and are not in the add-on: each is made again from the game's own copy the
// first time the game makes a pipeline with it, by Microsoft's shader compiler (hud_rebuild.h: taken apart into
// text, the few lines changed, put together and signed). That needs dxcompiler.dll and dxil.dll next to the add-on,
// or a Windows SDK on the machine; without them nothing is swapped, and the cover is worked out as before.
// The game's shaders are known by their digests: after an update that changes them nothing is swapped either.
// Not wanted at all: framewarp-gamecover.off next to the add-on.
#include "hud_rebuild.h"
struct HudShader
{
	// Made again (once, under g_hud_rebuild_lock; `ready` says it is there to read).
	std::vector<unsigned char> patched;
	bool tried = false;
	std::atomic<bool> ready{false};
};
static HudShader g_hud_shaders[2];
static SRWLOCK g_hud_rebuild_lock = SRWLOCK_INIT;
// 0: neither shader was seen yet; 1: made again; 2: seen, and not made again (the menu says so).
static std::atomic<int> g_hud_rebuilt{0};
// Whether the shaders are swapped (set once, at the start), and whether the cover they give is used (looked at as
// the game runs).
static bool g_hud_swap = true;
static std::atomic<bool> g_ui_native{false}, g_game_cover{true};
static std::atomic<uint32_t> g_hud_swapped[2];
// The pipelines made with them (a few of each at most).
static std::atomic<uint64_t> g_hud_pipes[2][4];
static std::atomic<uint32_t> g_hud_pipes_made[2];
static std::atomic<uint32_t> g_back_width{0}, g_back_height{0};
static std::atomic<DXGI_FORMAT> g_hud_format{DXGI_FORMAT_UNKNOWN};

// Destination of the last pass. The intermediate scene and HUD can have a
// different storage format. scRGB output needs a different compositor.
static DXGI_FORMAT hud_format(DXGI_FORMAT back)
{
	switch (back)
	{
	case DXGI_FORMAT_R8G8B8A8_UNORM:
	case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB:
		return DXGI_FORMAT_R8G8B8A8_UNORM;
	case DXGI_FORMAT_R10G10B10A2_UNORM:
		return DXGI_FORMAT_R10G10B10A2_UNORM;
	default:
		return DXGI_FORMAT_UNKNOWN;
	}
}
static std::atomic<uint64_t> g_ui_copied{0}, g_ui_none{0}, g_ui_unsure{0};
// Pictures frame generation made that were given the game's cover (of its frame before), and a worked-out one.
static std::atomic<uint64_t> g_ui_made_own{0}, g_ui_made_worked{0};
static std::atomic<uint64_t> g_ui_layer_now{0}, g_scene_now{0};

// The game is about to make a pipeline: one with either of the two shaders gets ours.
static bool hud_pipeline_wanted(reshade::api::device *, reshade::api::pipeline_layout, uint32_t count, const reshade::api::pipeline_subobject *subobjects)
{
	bool changed = false;
	for (uint32_t i = 0; g_hud_swap && i < count; i++)
	{
		if (subobjects[i].type != reshade::api::pipeline_subobject_type::compute_shader || subobjects[i].data == nullptr || subobjects[i].count == 0)
			continue;
		auto &shader = *const_cast<reshade::api::shader_desc *>(static_cast<const reshade::api::shader_desc *>(subobjects[i].data));
		const int k = HudRebuild::known(shader.code, shader.code_size);
		if (k < 0)
			continue;
		HudShader &ours = g_hud_shaders[k];
		AcquireSRWLockExclusive(&g_hud_rebuild_lock);
		if (!ours.tried)
		{
			ours.tried = true;
			static HudRebuild::Tools tools;
			static bool looked = false, found = false;
			if (!looked)
			{
				looked = true;
				found = HudRebuild::load(beside(L"") + L"\\", tools);
			}
			std::string why = "dxcompiler.dll is not next to the add-on, and no Windows SDK has one";
			if (found)
				ours.patched = HudRebuild::rebuild(tools, HudRebuild::KNOWN[k].kind, shader.code, shader.code_size, why);
			if (!ours.patched.empty())
			{
				ours.ready.store(true);
				int none = 0;
				g_hud_rebuilt.compare_exchange_strong(none, 1);
				say("Frame Warp: the game's HUD shader %c is made again with the HUD's cover as one more output (%zu bytes, with the compiler in %ls)",
					HudRebuild::KNOWN[k].kind, ours.patched.size(), tools.from.c_str());
			}
			else
			{
				g_hud_rebuilt.store(2);
				say("Frame Warp: the game's HUD shader %c was NOT made again: %s. The HUD's cover is worked out as before", HudRebuild::KNOWN[k].kind, why.c_str());
			}
		}
		ReleaseSRWLockExclusive(&g_hud_rebuild_lock);
		if (!ours.ready.load())
			continue;
		shader.code = ours.patched.data();
		shader.code_size = ours.patched.size();
		g_hud_swapped[k].fetch_add(1, std::memory_order_relaxed);
		changed = true;
	}
	return changed;
}
// It is made: noted if it has ours.
static void hud_pipeline_made(reshade::api::device *, reshade::api::pipeline_layout, uint32_t count, const reshade::api::pipeline_subobject *subobjects, reshade::api::pipeline pipeline)
{
	for (uint32_t i = 0; i < count; i++)
	{
		if (subobjects[i].type != reshade::api::pipeline_subobject_type::compute_shader || subobjects[i].data == nullptr || subobjects[i].count == 0)
			continue;
		const auto &shader = *static_cast<const reshade::api::shader_desc *>(subobjects[i].data);
		for (int k = 0; k < 2; k++)
			if (shader.code != nullptr && g_hud_shaders[k].ready.load() && shader.code_size == g_hud_shaders[k].patched.size() &&
				memcmp(static_cast<const unsigned char *>(shader.code) + 4, g_hud_shaders[k].patched.data() + 4, 16) == 0)
				g_hud_pipes[k][g_hud_pipes_made[k].fetch_add(1, std::memory_order_relaxed) & 3].store(pipeline.handle, std::memory_order_relaxed);
	}
}

// Cyberpunk 2.51 can hand Streamline FP16 surfaces (DXGI format 10) even
// when the swap chain is HDR10 PQ (24). The HUD-free copy is PQ. The other
// copy is still linear, so only its alpha can be used with the back buffer.
static bool hud_surface(DXGI_FORMAT output, DXGI_FORMAT surface)
{
	if (output == DXGI_FORMAT_R8G8B8A8_UNORM)
		return surface == DXGI_FORMAT_R8G8B8A8_TYPELESS;
	return output == DXGI_FORMAT_R10G10B10A2_UNORM &&
		(readable(surface) == DXGI_FORMAT_R16G16B16A16_FLOAT || readable(surface) == DXGI_FORMAT_R10G10B10A2_UNORM);
}

struct UiSeen
{
	// On the list this thread is filling: the pipeline bound, and which of the two it is (1, 2; 0: neither).
	uint64_t pipeline = 0, checked = 0;
	uint32_t which = 0;
	// The last screen-sized outputs moved to compute write, and the shaders run since.
	struct Target { uint64_t handle; DXGI_FORMAT format; };
	Target written[4] = {};
	uint32_t next = 0, ran = 0;
};
static thread_local UiSeen t_ui;

static void ui_pipeline_bound(reshade::api::command_list *, reshade::api::pipeline_stage, reshade::api::pipeline pipeline)
{
	t_ui.pipeline = pipeline.handle;
}
static bool ui_draw_indirect(reshade::api::command_list *, reshade::api::indirect_command, reshade::api::resource, uint64_t, uint32_t, uint32_t)
{
	UiSeen &s = t_ui;
	if (s.pipeline != s.checked)
	{
		s.checked = s.pipeline;
		s.which = 0;
		for (int k = 0; k < 2; k++)
			for (int j = 0; j < 4; j++)
				if (s.pipeline != 0 && g_hud_pipes[k][j].load(std::memory_order_relaxed) == s.pipeline)
					s.which = 1u << k;
	}
	s.ran |= s.which;
	return false;
}
static void ui_barrier(reshade::api::command_list *, uint32_t count, const reshade::api::resource *resources, const reshade::api::resource_usage *before,
	const reshade::api::resource_usage *after)
{
	UiSeen &s = t_ui;
	for (uint32_t i = 0; i < count; i++)
	{
		if (resources[i].handle == 0)
			continue;
		if (after[i] != reshade::api::resource_usage::unordered_access)
		{
			// Discard older FP16 passes before the HUD dispatches. After them
			// the scene itself leaves UAV state just before Streamline tags it.
			if (s.ran == 0 && before && before[i] == reshade::api::resource_usage::unordered_access)
				for (auto &candidate : s.written)
					if (candidate.handle == resources[i].handle)
						candidate = {};
			continue;
		}
		const D3D12_RESOURCE_DESC desc = reinterpret_cast<ID3D12Resource *>(resources[i].handle)->GetDesc();
		if (desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || desc.SampleDesc.Count != 1 || desc.DepthOrArraySize != 1 || desc.MipLevels != 1 ||
			desc.Width != g_back_width.load(std::memory_order_relaxed) || desc.Height != g_back_height.load(std::memory_order_relaxed))
			continue;
		if (!hud_surface(g_hud_format.load(std::memory_order_relaxed), desc.Format))
			continue;
		s.written[s.next++ & 3] = {resources[i].handle, desc.Format};
		s.ran = 0;
	}
}
static void ui_list_reset(reshade::api::command_list *)
{
	t_ui = UiSeen();
}
// The frame without its HUD is handed over on this thread, on `list`. If both of our shaders have just run, the
// other picture they wrote is the frame with the HUD, and its alpha is the HUD's cover: it is copied on the same
// list. (Under the lock.)
static ID3D12Resource *ui_layer_handed(ID3D12GraphicsCommandList *list, ID3D12Resource *scene)
{
	UiSeen &s = t_ui;
	const uint32_t ran = s.ran;
	UiSeen::Target written[4];
	memcpy(written, s.written, sizeof(written));
	s.ran = 0;
	memset(s.written, 0, sizeof(s.written));
	if (list == nullptr || scene == nullptr || !g_hud_swap)
		return nullptr;
	if (ran != 3)
	{
		g_ui_none.fetch_add(1, std::memory_order_relaxed);
		return nullptr;
	}
	const DXGI_FORMAT format = scene->GetDesc().Format;
	const DXGI_FORMAT output = g_hud_format.load(std::memory_order_relaxed);
	bool with_scene = false;
	uint64_t shown = 0;
	int others = 0;
	for (const auto &candidate : written)
	{
		if (candidate.format != format)
			continue;
		const uint64_t one = candidate.handle;
		if (one == reinterpret_cast<uint64_t>(scene))
			with_scene = true;
		else if (one != 0 && one != shown)
		{
			shown = one;
			others++;
		}
	}
	if (!with_scene || others != 1 || !hud_surface(output, format))
	{
		static uint64_t last_miss = 0;
		const uint64_t now = now_us();
		if (now - last_miss > 5000000)
		{
			last_miss = now;
			say("Frame Warp: HUD pair missing: output %u, scene %u, matched %d, alternatives %d, target formats %u/%u/%u/%u",
				output, format, with_scene, others, written[0].format, written[1].format, written[2].format, written[3].format);
		}
		g_ui_unsure.fetch_add(1, std::memory_order_relaxed);
		return nullptr;
	}
	g_ui.held = nullptr;
	g_ui.fresh = g_ui.copied = copy_layer(g_ui, reinterpret_cast<ID3D12Resource *>(shown), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, list);
	if (g_ui.copied)
	{
		static DXGI_FORMAT last_format = DXGI_FORMAT_UNKNOWN;
		if (last_format != format)
		{
			last_format = format;
			say("Frame Warp: captured the game's HUD coverage, texture format %u, copy format %u, output %u", format, readable(format), output);
		}
		g_ui.tagged++;
		g_ui_native.store(true, std::memory_order_relaxed);
		g_ui_copied.fetch_add(1, std::memory_order_relaxed);
		return reinterpret_cast<ID3D12Resource *>(shown);
	}
	return nullptr;
}
// The frame without the HUD over the frame with it, on the game's list: what the game goes on to show has no HUD.
// (Both were copied for the add-on just before. Under the lock.)
static void ui_show_bare(ID3D12GraphicsCommandList *list, ID3D12Resource *shown, ID3D12Resource *scene, uint32_t scene_state)
{
	const D3D12_RESOURCE_DESC a = shown->GetDesc(), b = scene->GetDesc();
	if (a.Width != b.Width || a.Height != b.Height || a.Format != b.Format || a.SampleDesc.Count != 1 || b.SampleDesc.Count != 1 ||
		a.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || b.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D)
		return;
	const D3D12_RESOURCE_STATES tagged = static_cast<D3D12_RESOURCE_STATES>(scene_state);
	const bool as_it_is = (tagged & D3D12_RESOURCE_STATE_COPY_SOURCE) != 0;
	D3D12_RESOURCE_BARRIER to[2] = {transition(shown, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST),
		transition(scene, tagged, D3D12_RESOURCE_STATE_COPY_SOURCE)};
	D3D12_RESOURCE_BARRIER back[2] = {transition(shown, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
		transition(scene, D3D12_RESOURCE_STATE_COPY_SOURCE, tagged)};
	list->ResourceBarrier(as_it_is ? 1 : 2, to);
	D3D12_TEXTURE_COPY_LOCATION source = {}, target = {};
	source.pResource = scene;
	source.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
	target.pResource = shown;
	target.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
	list->CopyTextureRegion(&target, 0, 0, 0, &source, nullptr);
	list->ResourceBarrier(as_it_is ? 1 : 2, back);
	g_ui_bare_tag = g_ui.tagged;
	g_bare_frames.fetch_add(1, std::memory_order_relaxed);
}

#include "sights.h"

// --- A few frames' steps, in the order they are recorded (a look, on request) ---

// Only if framewarp-hudseq.on is next to the add-on at the game's start; begins when framewarp-hudseq.go is put
// there, lasts four presents, and is written to framewarp-hudseq.txt. Nothing is changed by it.
struct SeqEvent
{
	uint32_t type, thread;
	uint64_t list, a, b, c, d;
};
static const uint32_t SEQ_MOST = 60000;
static SeqEvent *g_seq = nullptr;
static std::atomic<uint32_t> g_seq_count{0};
static std::atomic<int> g_seq_state{0};
static uint64_t g_seq_until = 0;
static thread_local uint64_t t_seq_graphics = 0, t_seq_compute = 0, t_seq_view = 0, t_seq_views = 0;
// The compute shaders of the pipelines the game makes (their code, kept to be written out for those seen at work).
static std::mutex g_seq_code_lock;
static std::unordered_map<uint64_t, std::vector<uint8_t>> g_seq_code;
static void seq_pipeline_made(reshade::api::device *, reshade::api::pipeline_layout, uint32_t count, const reshade::api::pipeline_subobject *subobjects, reshade::api::pipeline pipeline)
{
	for (uint32_t i = 0; i < count; i++)
	{
		if (subobjects[i].type != reshade::api::pipeline_subobject_type::compute_shader || subobjects[i].data == nullptr || subobjects[i].count == 0)
			continue;
		const auto &shader = *static_cast<const reshade::api::shader_desc *>(subobjects[i].data);
		if (shader.code == nullptr || shader.code_size == 0 || shader.code_size > (8u << 20))
			continue;
		std::lock_guard<std::mutex> lock(g_seq_code_lock);
		g_seq_code[pipeline.handle].assign(static_cast<const uint8_t *>(shader.code), static_cast<const uint8_t *>(shader.code) + shader.code_size);
	}
}

static void seq(uint32_t type, void *list, uint64_t a = 0, uint64_t b = 0, uint64_t c = 0, uint64_t d = 0)
{
	if (g_seq_state.load(std::memory_order_relaxed) != 1)
		return;
	const uint32_t n = g_seq_count.fetch_add(1);
	if (n < SEQ_MOST)
		g_seq[n] = {type, GetCurrentThreadId(), reinterpret_cast<uint64_t>(list), a, b, c, d};
}
// A texture the size of the screen: its format (0: not one).
static uint32_t seq_full(uint64_t resource)
{
	if (resource == 0)
		return 0;
	const D3D12_RESOURCE_DESC desc = reinterpret_cast<ID3D12Resource *>(resource)->GetDesc();
	if (desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || desc.Width != g_back_width.load(std::memory_order_relaxed) ||
		desc.Height != g_back_height.load(std::memory_order_relaxed))
		return 0;
	return static_cast<uint32_t>(desc.Format);
}
static void seq_barrier(reshade::api::command_list *list, uint32_t count, const reshade::api::resource *resources, const reshade::api::resource_usage *before,
	const reshade::api::resource_usage *after)
{
	if (g_seq_state.load(std::memory_order_relaxed) != 1)
		return;
	for (uint32_t i = 0; i < count; i++)
		if (const uint32_t format = seq_full(resources[i].handle))
			seq(1, list, resources[i].handle, static_cast<uint32_t>(before[i]), static_cast<uint32_t>(after[i]), format);
}
static void seq_pipeline(reshade::api::command_list *, reshade::api::pipeline_stage stages, reshade::api::pipeline pipeline)
{
	// (D3D12 binds one pipeline for either: which it is, is known from whether it has a compute shader.)
	bool compute = false;
	{
		std::lock_guard<std::mutex> lock(g_seq_code_lock);
		compute = g_seq_code.count(pipeline.handle) != 0;
	}
	(void)stages;
	if (compute)
		t_seq_compute = pipeline.handle;
	else
		t_seq_graphics = pipeline.handle;
}
static void seq_targets(reshade::api::command_list *list, uint32_t count, const reshade::api::resource_view *targets, reshade::api::resource_view)
{
	t_seq_view = count != 0 ? targets[0].handle : 0;
	t_seq_views = count;
	if (g_seq_state.load(std::memory_order_relaxed) == 1 && count != 0 && targets[0].handle != 0)
	{
		// (Any target at all: its size and which part of it the view is.)
		reshade::api::device *const device = list->get_device();
		const uint64_t target = device->get_resource_from_view(targets[0]).handle;
		if (target != 0)
		{
			const D3D12_RESOURCE_DESC desc = reinterpret_cast<ID3D12Resource *>(target)->GetDesc();
			const reshade::api::resource_view_desc view = device->get_resource_view_desc(targets[0]);
			seq(11, list, target, (static_cast<uint64_t>(desc.Width) << 32) | desc.Height,
				(static_cast<uint64_t>(desc.DepthOrArraySize) << 48) | (static_cast<uint64_t>(desc.MipLevels) << 32) | static_cast<uint32_t>(desc.Format),
				(static_cast<uint64_t>(view.texture.first_layer) << 32) | (static_cast<uint64_t>(view.texture.first_level) << 16) | static_cast<uint32_t>(view.format));
		}
	}
}
static bool seq_pass(reshade::api::command_list *, uint32_t count, const reshade::api::render_pass_render_target_desc *targets, const reshade::api::render_pass_depth_stencil_desc *,
	reshade::api::render_pass_flags)
{
	t_seq_view = count != 0 ? targets[0].view.handle : 0;
	t_seq_views = count | 0x100;
	return false;
}
static void seq_drawn(reshade::api::command_list *list, uint64_t kind, uint64_t first, uint64_t second)
{
	if (g_seq_state.load(std::memory_order_relaxed) != 1 || t_seq_view == 0)
		return;
	const uint64_t target = list->get_device()->get_resource_from_view(reshade::api::resource_view{t_seq_view}).handle;
	seq(2, list, target, t_seq_graphics, (kind << 60) | (first << 24) | second, seq_full(target) | (t_seq_views << 16));
}
static bool seq_draw(reshade::api::command_list *list, uint32_t vertices, uint32_t instances, uint32_t, uint32_t)
{
	seq_drawn(list, 1, vertices, instances);
	return false;
}
static bool seq_draw_indexed(reshade::api::command_list *list, uint32_t indices, uint32_t instances, uint32_t, int32_t, uint32_t)
{
	seq_drawn(list, 2, indices, instances);
	return false;
}
static bool seq_indirect(reshade::api::command_list *list, reshade::api::indirect_command type, reshade::api::resource, uint64_t, uint32_t, uint32_t)
{
	seq(10, list, t_seq_compute, t_seq_graphics, static_cast<uint64_t>(type));
	return false;
}
static bool seq_dispatch(reshade::api::command_list *list, uint32_t x, uint32_t y, uint32_t z)
{
	seq(3, list, t_seq_compute, x, y, z);
	return false;
}
static bool seq_copy(reshade::api::command_list *list, reshade::api::resource source, reshade::api::resource dest)
{
	if (g_seq_state.load(std::memory_order_relaxed) == 1)
	{
		const uint32_t from = seq_full(source.handle), to = seq_full(dest.handle);
		if (from != 0 || to != 0)
			seq(4, list, source.handle, dest.handle, from, to);
	}
	return false;
}
static bool seq_copy_region(reshade::api::command_list *list, reshade::api::resource source, uint32_t, const reshade::api::subresource_box *, reshade::api::resource dest,
	uint32_t, const reshade::api::subresource_box *, reshade::api::filter_mode)
{
	return seq_copy(list, source, dest);
}
static bool seq_clear(reshade::api::command_list *list, reshade::api::resource_view view, const float colour[4], uint32_t, const reshade::api::rect *)
{
	if (g_seq_state.load(std::memory_order_relaxed) == 1)
	{
		const uint64_t target = list->get_device()->get_resource_from_view(view).handle;
		if (const uint32_t format = seq_full(target))
			seq(8, list, target, static_cast<uint64_t>(colour[0] * 255) | (static_cast<uint64_t>(colour[3] * 255) << 8), 0, format);
	}
	return false;
}
static void seq_execute(reshade::api::command_queue *queue, reshade::api::command_list *list)
{
	seq(5, list, reinterpret_cast<uint64_t>(queue));
}
static void seq_reset(reshade::api::command_list *list)
{
	t_seq_graphics = t_seq_compute = t_seq_view = 0;
	seq(9, list);
}
static void seq_write()
{
	FILE *file = _wfsopen(beside(L"framewarp-hudseq.txt").c_str(), L"wb", _SH_DENYNO);
	if (file == nullptr)
		return;
	const uint32_t count = std::min(g_seq_count.load(), SEQ_MOST);
	fprintf(file, "%u steps; the frame without the HUD is %llX, the HUD's layer %llX\n", count, g_scene_now.load(), g_ui_layer_now.load());
	for (uint32_t i = 0; i < count; i++)
	{
		const SeqEvent &e = g_seq[i];
		fprintf(file, "%5u t%-6u L%012llX ", i, e.thread, e.list);
		switch (e.type)
		{
		case 1: fprintf(file, "move %llX (format %llu) from 0x%llX to 0x%llX\n", e.a, e.d, e.b, e.c); break;
		case 2: fprintf(file, "draw into %llX (format %llu, %llu targets%s) pipeline %llX kind %llu, %llu x %llu\n", e.a, e.d & 0xFFFF, (e.d >> 16) & 0xFF,
			(e.d >> 24) != 0 ? ", in a pass" : "", e.b, e.c >> 60, (e.c >> 24) & 0xFFFFFFFFFull, e.c & 0xFFFFFF); break;
		case 3: fprintf(file, "dispatch %llu x %llu x %llu pipeline %llX\n", e.b, e.c, e.d, e.a); break;
		case 4: fprintf(file, "copy %llX (format %llu) to %llX (format %llu)\n", e.a, e.c, e.b, e.d); break;
		case 5: fprintf(file, "EXECUTE on queue %llX\n", e.a); break;
		case 6: fprintf(file, "TAG the frame without the HUD: %llX\n", e.a); break;
		case 7: fprintf(file, "PRESENT\n"); break;
		case 8: fprintf(file, "clear %llX (format %llu) to %llu, alpha %llu\n", e.a, e.d, e.b & 0xFF, e.b >> 8); break;
		case 9: fprintf(file, "reset\n"); break;
		case 11: fprintf(file, "target %llX: %llux%llu, %llu layers, %llu levels, format %llu; the view: layer %llu, level %llu, format %llu\n", e.a, e.b >> 32,
			e.b & 0xFFFFFFFFu, e.c >> 48, (e.c >> 32) & 0xFFFF, e.c & 0xFFFFFFFFu, e.d >> 32, (e.d >> 16) & 0xFFFF, e.d & 0xFFFF); break;
		case 10: fprintf(file, "indirect, type %llu (1 draw, 2 indexed, 3 dispatch, 0 not known): last compute pipeline %llX, last graphics pipeline %llX\n", e.c, e.a, e.b); break;
		}
	}
	fclose(file);
	// The compute shaders seen at work, each to a file of its own.
	int shaders = 0;
	CreateDirectoryW(beside(L"framewarp-shaders").c_str(), nullptr);
	std::unordered_set<uint64_t> seen;
	for (uint32_t i = 0; i < count; i++)
		if ((g_seq[i].type == 3 || g_seq[i].type == 10) && seen.insert(g_seq[i].a).second)
		{
			std::lock_guard<std::mutex> lock(g_seq_code_lock);
			const auto code = g_seq_code.find(g_seq[i].a);
			if (code == g_seq_code.end())
				continue;
			wchar_t name[64];
			swprintf(name, 64, L"framewarp-shaders\\%llX.bin", g_seq[i].a);
			if (FILE *out = _wfsopen(beside(name).c_str(), L"wb", _SH_DENYNO))
			{
				fwrite(code->second.data(), 1, code->second.size(), out);
				fclose(out);
				shaders++;
			}
		}
	say("Frame Warp: %u steps of a few frames are written next to the add-on (framewarp-hudseq.txt), and %d compute shaders seen at work (framewarp-shaders)", count,
		shaders);
}

// --- The game's calls into Streamline ---------------------------------------

using SetConstants = uint32_t(const sl::Constants &, const sl::FrameToken &, const sl::ViewportHandle &);
using SetTag = uint32_t(const sl::ViewportHandle &, const sl::ResourceTag *, uint32_t, void *);
using EvaluateFeature = uint32_t(uint32_t, const sl::FrameToken &, const sl::BaseStructure **, uint32_t, void *);
using GetFeatureFunction = uint32_t(uint32_t, const char *, void *&);
using SetMarker = uint32_t(uint32_t, const sl::FrameToken &);
using ReflexSleep = uint32_t(const sl::FrameToken &);
static std::atomic<ReflexSleep *> g_reflex_sleep{nullptr};
using GetRawInputDataFn = UINT WINAPI(HRAWINPUT, UINT, LPVOID, PUINT, UINT);

static SetConstants *g_set_constants = nullptr;
static SetTag *g_set_tag = nullptr;
static EvaluateFeature *g_evaluate_feature = nullptr;
static GetFeatureFunction *g_get_feature_function = nullptr;
static SetMarker *g_reflex_set_marker = nullptr, *g_pcl_set_marker = nullptr;
static GetRawInputDataFn *g_get_raw_input_data = nullptr;

static std::atomic<uint32_t> g_presenting{0xFFFFFFFFu};
static std::atomic<uint64_t> g_cameras{0};

// --- Drawing ahead -----------------------------------------------------------

// NVIDIA's part: a frame drawn with the camera where it is foretold to be,
// by the speed it had (slReflexGetPredictedCameraData: the turn since the
// frame before, made once more), so that the warp has less to make up.
// Ours: where that is put into a game that does not ask for it, how far
// ahead (NVIDIA's goes one frame ahead; here it is a share of the time from
// the camera's hand-over to the card's warp of its frame, as measured, from
// framewarp-ahead.txt: 1 is all of it, 0 none), and what the camera is
// foretold from: the mouse itself and not the camera's turn (see
// on_set_frame_camera).
//
// Cyberpunk 2077 (2.x) hands its camera to the frame it is about to draw in
// one function, once a frame, on its main thread: f(frame, camera) copies the
// camera to frame + 0x330; the turn is a quaternion (x, y, z, w) at + 0x10
// of it, the camera's x being its right, y its forward and z its up. That
// copy is turned; the camera it was copied from is the game's own and is left.

static constexpr float AHEAD_DEFAULT = 0.70f, AHEAD_MOST = 2.f;
static constexpr const wchar_t *AHEAD_FILE = L"framewarp-ahead.txt";
static std::atomic<float> g_ahead_share{AHEAD_DEFAULT};
static std::atomic<bool> g_ahead_editing{false};
static std::atomic<uint64_t> g_game_delay_us{0}, g_able_us{0};
// How long it is from the game handing a camera over to the card running the warp of its frame (microseconds,
// smoothed over the frames; 0: not known yet). What a frame is drawn ahead by.
static std::atomic<uint64_t> g_reach_us{0};
// The mouse's speed, for drawing ahead, is taken over its reports of about this long before its newest.
static const uint64_t AHEAD_WINDOW_US = 5000;
using SetFrameCamera = void *(void *, void *);
static SetFrameCamera *g_set_frame_camera = nullptr;

// Each camera handed over: as it is drawn, and how far that is ahead of the game's own. (Under g_lock.)
struct Handed
{
	views::Pose profile = {};
	Axes drawn = {};
	double lead[2] = {};
	// The stick's turn, summed up to this camera (see "The stick").
	double stick[2] = {};
	// The game's own turn (x, y, z, w), before it was drawn ahead.
	double own[4] = {};
	// Where it stands in the game's world.
	double pos[3] = {};
	// When it was handed over.
	uint64_t us = 0;
	// The markers the game had placed for its frame by then.
	std::shared_ptr<const markers::Marks> marks;
};
static Handed g_handed[16];
static uint64_t g_handed_count = 0;
// Movement in the warp. NVIDIA's plugin's way: a frame is warped to the camera the game has made for its next frame,
// as it is, with nothing guessed ahead. So here: the camera is put where the newest camera the game has handed over
// stands (a frame or two on from the frame's own). The newest one, which it is (counted from 1), when it came and
// when a camera last stood somewhere else than the one before it. (A lock of its own, taken last.)
struct Next
{
	uint64_t serial = 0, us = 0, stepped_us = 0;
	double pos[3] = {};
};
static Next g_next;
static std::mutex g_next_lock;
// How well the cameras handed over agree with the place Streamline is told for the same frames. (Under g_lock.)
struct Stood
{
	uint64_t found = 0, lost = 0;
	double sum = 0, most = 0;
};
static Stood g_stood;
struct Ahead
{
	uint64_t handed = 0, turned = 0, alone = 0, found = 0, lost = 0;
	double sum = 0, most = 0;
};
static Ahead g_ahead;

static void spun(const double q[4], const double v[3], double out[3])
{
	const double t[3] = {2 * (q[1] * v[2] - q[2] * v[1]), 2 * (q[2] * v[0] - q[0] * v[2]), 2 * (q[0] * v[1] - q[1] * v[0])};
	out[0] = v[0] + q[3] * t[0] + (q[1] * t[2] - q[2] * t[1]);
	out[1] = v[1] + q[3] * t[1] + (q[2] * t[0] - q[0] * t[2]);
	out[2] = v[2] + q[3] * t[2] + (q[0] * t[1] - q[1] * t[0]);
}
static Axes axes_of(const double q[4])
{
	const double x[3] = {1, 0, 0}, y[3] = {0, 1, 0}, z[3] = {0, 0, 1};
	double right[3], fwd[3], up[3];
	spun(q, x, right);
	spun(q, y, fwd);
	spun(q, z, up);
	return {{right[0], right[1], right[2]}, {up[0], up[1], up[2]}, {fwd[0], fwd[1], fwd[2]}};
}
// a * b
static void times(const double a[4], const double b[4], double out[4])
{
	out[0] = a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1];
	out[1] = a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0];
	out[2] = a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3];
	out[3] = a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2];
}

// --- The game's own look code (Cyberpunk 2077) --------------------------------

// Cyberpunk 2077 (2.x) works out how far the player's view is to turn in one function, each time it brings its
// first-person camera up to date: f(self, out, step, zoom, something, actions). `actions` is the list of what the
// input did since the last time: 0x30 bytes each, a name's hash (FNV-1a 64 of its text) and at + 0xC how much; a
// pointer to them at + 8 of the list and their number at + 0x14. The function looks up CameraMouseX and CameraMouseY
// (the mouse) and CameraX and CameraY (the stick), sets them against the sensitivities and the weapon's zoom, and
// writes the turn to `out`: three floats, a roll that is always 0, the pitch and the heading, in degrees.
// (Found in the program's file and read there.)
// Heard in play (two minutes on foot, 13,000 runs): it runs once before each hand-over of the camera, on another
// thread; the mouse it is told is the very counts the game had read since its run before (x as it is, y the other way
// round), in every run; a count turned the view by 0.03 degrees, and by 0.03 / zoom with a weapon's sights up; and the
// camera then handed over had turned by what it wrote (0.00 to 0.01 degrees off on average, of 0.4 to 2.3).
// With no run before a hand-over (a menu that stops the game), or with counts read that it was not handed (a
// pointer on the screen), the mouse is not turning the view. Nor with two runs before one hand-over: seen in one of
// the game's full-screen menus, where it ran in pairs some 60 times a second, most hand-overs having none (what
// those pairs are is not known yet; they are counted for the log). In play there was never anything but one.
// Not covered yet: in a car the look code runs and is handed the mouse as on foot, but the camera handed over was
// 0.3 to 2.6 degrees a frame off from what it wrote (the car's own turning, and the view's limit to either side,
// which is the caller's and not hooked). The warp there goes by the look code all the same.
// So with this function in the program, what the mouse turns and how far a count turns it are taken from it, at
// each hand-over, and not worked out from the camera (g_axis is filled from here; `measured` only counts).
using LookTurn = void *(void *, float *, float *, float *, void *, void *);
static LookTurn *g_look_turn = nullptr;
static std::atomic<DWORD> g_camera_thread{0};
struct Looked
{
	// Since the camera was last handed over: how often the look code ran and the turn it wrote (degrees: the
	// heading, the pitch). And the same for the hand-over before.
	int calls = 0, calls_before = 0;
	double turn[2] = {}, turn_before[2] = {};
	// The counts of the reports the game had read at the last run, and which report was its newest.
	int64_t read[2] = {};
	bool read_known = false;
	uint64_t took = 0;
	// The game hands the mouse to the look code: the last run before which it had read counts was told those.
	bool turns = false;
	// Radians of heading and of pitch for a count of the mouse's x and y, as the look code last turned them (runs
	// without the stick), and the zoom it did so at; the zoom at the last run.
	bool rate_known[2] = {};
	double rate[2] = {}, zoom_at[2] = {}, zoom = 0;
	// Counted for the log: runs before which the game had read counts; of them, the look code was not handed them;
	// runs with the mouse's actions in the list at all, and of those not handed their counts; hand-overs at which
	// the mouse turned the view; and at which the game had read further than at the look code's run (by how much).
	uint64_t judged = 0, kept = 0, listed = 0, kept_listed = 0, turning = 0, read_on = 0;
	double read_on_counts = 0;
	// Whose runs they were (the function's first argument), the first of this hand-over's, and its step (seconds).
	void *self[4] = {}, *self_first = nullptr;
	uint64_t self_runs[4] = {}, self_differed = 0, more_turned = 0;
	double step_least = 0, step_most = 0;
	// Counted for the log. The runs: all, by where they were called from, not on the camera's thread, with the stick.
	uint64_t runs = 0, other_thread = 0, stick = 0;
	uintptr_t from[4] = {};
	uint64_t from_runs[4] = {};
	// Each axis of the mouse (x, y): runs it moved in; of them, the look code told the very counts the game had
	// read since the run before, or those the other way round; and both summed.
	uint64_t moved[2] = {}, same[2] = {}, flipped[2] = {};
	double said_sum[2] = {}, read_sum[2] = {};
	// Degrees of turn for one of what the mouse was said to have done (runs without the stick).
	uint64_t rated[2] = {};
	double rate_least[2] = {}, rate_most[2] = {};
	double zoom_least = 0, zoom_most = 0;
	// The hand-overs: all; with no run since the one before, with one, with more; the camera turned with no run.
	uint64_t handed = 0, none = 0, once = 0, more = 0, turned_without = 0;
	// Hand-overs the mouse moved before: the camera's own turn, and how far it is from the look code's: with the
	// same sign, with the other, and both again for the look code's turn of the hand-over before.
	uint64_t fits = 0;
	double camera_sum[2] = {}, off[2][4] = {};
};
static Looked g_looked;
// (Taken last, after g_lock where both are held.)
static std::mutex g_looked_lock;

// --- The stick -----------------------------------------------------------------
// A pad's stick does not say where the view points but how fast it turns, and that changes slowly: the game's own
// camera can be carried on from its newest turn. (The add-on's own step. Tried on a record of play with an Xbox
// pad, 78 seconds at 70 frames a second, 2,600 frames with the stick out, against where the game's camera then
// was when each frame came to the screen, 22 ms after its hand-over: a frame shown as it is was 2.88 degrees
// behind sideways on average; drawn ahead by the speed the look code had just turned it at, 0.60; warped to the
// newest camera handed over, carried on at its speed, 0.19.)
// So the look code's turn, whenever it is told the stick is out, is summed (radians: heading, pitch), and with
// each camera handed over the sum that is in it is kept, with when, and the speed it was then turned at. A frame
// is drawn ahead by that speed over the time to its warp; and the warp turns it by what the sum has grown by
// since its camera, the newest sum carried on at its speed to now (40 ms at most: the game may have stopped).
// Nothing of the pad itself is read for this: the game reads it 60 times a second and what it then makes of it
// (its curve, its run-up, its help with aiming) is all in the look code's turn. So the picture is where the
// game's camera is now, and not yet where the stick is now: that is at most one of the game's reads newer.
struct StickAt
{
	uint64_t us = 0;
	double sum[2] = {}, speed[2] = {};
};
static StickAt g_stick[32];
static uint64_t g_stick_count = 0;
// (Taken last, and alone.)
static std::mutex g_stick_lock;
// Since the camera was last handed over: the stick's part of the look code's turn, and its speed at the last run
// (radians a second). (Under g_looked_lock.)
static double g_stick_pending[2] = {}, g_stick_speed[2] = {};
static std::atomic<bool> g_stick_on{true};
// When the stick last turned the view; and for the log.
static std::atomic<uint64_t> g_stick_us{0}, g_stick_handed{0}, g_stick_ahead{0}, g_stick_warped{0};
static const uint64_t STICK_CARRY_US = 40000;

// The stick's turn summed up to `when`.
static void stick_at(uint64_t when, double out[2])
{
	out[0] = out[1] = 0;
	std::lock_guard<std::mutex> hold(g_stick_lock);
	if (g_stick_count == 0)
		return;
	const StickAt &newest = g_stick[(g_stick_count - 1) % 32];
	if (when >= newest.us)
	{
		const double on = static_cast<double>(std::min(when - newest.us, STICK_CARRY_US)) / 1e6;
		out[0] = newest.sum[0] + newest.speed[0] * on;
		out[1] = newest.sum[1] + newest.speed[1] * on;
		return;
	}
	for (uint64_t n = 1; n < 32 && n < g_stick_count; n++)
	{
		const StickAt &a = g_stick[(g_stick_count - 1 - n) % 32], &b = g_stick[(g_stick_count - n) % 32];
		if (when >= a.us || n + 1 == 32 || n + 1 == g_stick_count)
		{
			const double part = when > a.us && b.us > a.us ? static_cast<double>(when - a.us) / static_cast<double>(b.us - a.us) : 0.0;
			out[0] = a.sum[0] + part * (b.sum[0] - a.sum[0]);
			out[1] = a.sum[1] + part * (b.sum[1] - a.sum[1]);
			return;
		}
	}
	out[0] = newest.sum[0];
	out[1] = newest.sum[1];
}
// The time the warp aims the stick at: now, or with an input delay (and for a picture frame generation shows
// earlier) that long ago; never before `floor_us`, the time the picture's own camera is of.
static uint64_t stick_aim_us(uint64_t now, uint64_t further_us, uint64_t floor_us)
{
	const uint64_t delay = static_cast<uint64_t>(std::clamp(g_input_delay_ms.load(std::memory_order_relaxed), 0, INPUT_DELAY_MOST)) * 1000 + further_us;
	return std::max(now > delay ? now - delay : now, floor_us);
}

static void *on_look_turn(void *self, float *out, float *step, float *zoom, void *something, void *actions)
{
	void *const result = g_look_turn(self, out, step, zoom, something, actions);
	const uintptr_t from = reinterpret_cast<uintptr_t>(_ReturnAddress()) - reinterpret_cast<uintptr_t>(GetModuleHandleW(nullptr));
	// What the input did, as the function was told it: the mouse (x, y) and the stick (x, y).
	static const uint64_t names[4] = {0xCEA226A8E3DE8737ull, 0xCEA225A8E3DE8584ull, 0x88360689A2878182ull, 0x88360789A2878335ull};
	double said[4] = {};
	bool listed = false;
	if (actions != nullptr)
	{
		const uint8_t *at = nullptr;
		uint32_t count = 0;
		memcpy(&at, static_cast<const uint8_t *>(actions) + 8, sizeof(at));
		memcpy(&count, static_cast<const uint8_t *>(actions) + 0x14, sizeof(count));
		for (uint32_t i = 0; at != nullptr && i < count && i < 1024; i++, at += 0x30)
		{
			uint64_t name;
			float value;
			memcpy(&name, at, sizeof(name));
			memcpy(&value, at + 0xC, sizeof(value));
			for (int n = 0; n < 4; n++)
				if (name == names[n])
				{
					said[n] = value;
					listed = listed || n < 2;
				}
		}
	}
	const double turn[2] = {out[2], out[1]}, zoomed = zoom != nullptr ? *zoom : 0.0;
	const uint64_t took = g_game_took.load(std::memory_order_acquire);
	int64_t read[2] = {};
	EnterCriticalSection(&g_lock);
	if (took != 0)
	{
		read[0] = g_arrived[took % ARRIVED].sum_x;
		read[1] = g_arrived[took % ARRIVED].sum_y;
	}
	LeaveCriticalSection(&g_lock);
	const DWORD thread = GetCurrentThreadId(), camera_thread = g_camera_thread.load(std::memory_order_relaxed);
	rec("L,%llu,%.6f,%.6f,%.3f,%.3f,%.3f,%.3f,%.4f,%.5f,%llu,%lu,%llX\n", now_us(), turn[0], turn[1], said[0], said[1], said[2], said[3], zoomed,
		step != nullptr ? static_cast<double>(step[0]) : 0.0, took, thread, static_cast<unsigned long long>(from));
	std::lock_guard<std::mutex> hold(g_looked_lock);
	Looked &l = g_looked;
	{
		// What the mouse did as the add-on counts it, against what the game had read since the run before. (Not
		// judged on the first run after a rest: the game read a menu's counts meanwhile.)
		const bool went_on = l.read_known && l.calls + l.calls_before != 0, sticked = said[2] != 0 || said[3] != 0;
		const double mine[2] = {said[0], -said[1]};
		const double counts[2] = {went_on ? static_cast<double>(read[0] - l.read[0]) : 0.0, went_on ? static_cast<double>(read[1] - l.read[1]) : 0.0};
		l.listed += listed ? 1 : 0;
		if (counts[0] != 0 || counts[1] != 0)
		{
			l.turns = std::fabs(mine[0] - counts[0]) < 0.01 && std::fabs(mine[1] - counts[1]) < 0.01;
			l.judged++;
			l.kept += l.turns ? 0 : 1;
			l.kept_listed += !l.turns && listed ? 1 : 0;
			for (int i = 0; i < 2 && l.turns && !sticked; i++)
				if (counts[i] != 0)
				{
					l.rate[i] = 0.017453292519943295 * turn[i] / counts[i];
					l.zoom_at[i] = zoomed;
					l.rate_known[i] = true;
				}
		}
		// The stick's part of the turn, and how fast that is (see "The stick").
		if (sticked)
		{
			const double stepped = step != nullptr ? step[0] : 0.0;
			for (int i = 0; i < 2; i++)
			{
				const double part = 0.017453292519943295 * turn[i] - (counts[i] != 0 && l.turns && l.rate_known[i] ? l.rate[i] * counts[i] : 0.0);
				g_stick_pending[i] += part;
				g_stick_speed[i] = stepped > 1e-4 ? part / stepped : 0.0;
			}
		}
		else
			g_stick_speed[0] = g_stick_speed[1] = 0;
		l.zoom = zoomed;
		l.took = took;
		for (int n = 0; n < 4; n++)
			if (l.self[n] == self || l.self[n] == nullptr)
			{
				l.self[n] = self;
				l.self_runs[n]++;
				break;
			}
		if (l.calls == 0)
			l.self_first = self;
		l.self_differed += l.calls != 0 && l.self_first != self ? 1 : 0;
		const double stepped = step != nullptr ? step[0] : 0.0;
		if (l.runs == 0)
			l.step_least = l.step_most = stepped;
		l.step_least = std::min(l.step_least, stepped);
		l.step_most = std::max(l.step_most, stepped);
	}
	l.calls++;
	l.runs++;
	l.other_thread += camera_thread != 0 && camera_thread != thread ? 1 : 0;
	const bool stick = said[2] != 0 || said[3] != 0;
	l.stick += stick ? 1 : 0;
	for (int n = 0; n < 4; n++)
		if (l.from[n] == from || l.from[n] == 0)
		{
			l.from[n] = from;
			l.from_runs[n]++;
			break;
		}
	if (l.zoom_least == 0 && l.zoom_most == 0)
		l.zoom_least = l.zoom_most = zoomed;
	l.zoom_least = std::min(l.zoom_least, zoomed);
	l.zoom_most = std::max(l.zoom_most, zoomed);
	for (int i = 0; i < 2; i++)
	{
		l.turn[i] += turn[i];
		const double counts = l.read_known ? static_cast<double>(read[i] - l.read[i]) : 0.0;
		if (l.read_known && (said[i] != 0 || counts != 0))
		{
			l.moved[i]++;
			l.same[i] += std::fabs(said[i] - counts) < 0.01 ? 1 : 0;
			l.flipped[i] += std::fabs(said[i] + counts) < 0.01 ? 1 : 0;
			l.said_sum[i] += std::fabs(said[i]);
			l.read_sum[i] += std::fabs(counts);
		}
		if (!stick && std::fabs(said[i]) >= 1)
		{
			const double rate = turn[i] / said[i];
			if (l.rated[i]++ == 0)
				l.rate_least[i] = l.rate_most[i] = rate;
			l.rate_least[i] = std::min(l.rate_least[i], rate);
			l.rate_most[i] = std::max(l.rate_most[i], rate);
		}
		l.read[i] = read[i];
	}
	l.read_known = true;
	return result;
}

static bool divert(uint8_t *, size_t, void *, void **);
#include "native_cameras.h"

static void *on_set_frame_camera(void *frame, void *camera)
{
	void *const result = g_set_frame_camera(frame, camera);
	float *const stored = reinterpret_cast<float *>(static_cast<uint8_t *>(frame) + 0x340);
	const double q[4] = {stored[0], stored[1], stored[2], stored[3]};
	const double length = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
	if (!(std::fabs(length - 1) < 0.01))
		return result;
	const uint64_t now = now_us();
	const Axes own = axes_of(q);
	const double steepest = 1.4, heading = heading_of(own.fwd), pitch = pitch_of(own.fwd);
	// (Not while it leans or looks straight up or down: the heading and the pitch are not the whole of it then.)
	const bool level = std::fabs(own.right.z) < 0.02 && std::fabs(pitch) < steepest;
	// The game's own camera at the hand-over before (this thread's alone).
	static double last_heading = 0, last_pitch = 0;
	static uint64_t last_us = 0;
	static bool last_level = false;
	auto eye = static_cast<uint8_t *>(frame)+0x330;
	views::Pose profile = views::resolve(own,eye,now);
	const auto previous_mode = views::active.exchange(profile.mode);
	if (previous_mode != profile.mode)
	{
		last_level = false;
		say("Frame Warp: camera %s, Draw Ahead %.2f",views::names[profile.mode],g_ahead_share.load());
	}
	const double share = profile.pause() ? 0 : g_ahead_share.load(), delay = static_cast<double>(g_reach_us.load(std::memory_order_relaxed));
	const double dt = static_cast<double>(now - last_us);
	double lead[2] = {}, stick_did[2] = {}, stick_speed[2] = {};
	EnterCriticalSection(&g_lock);
	g_camera_thread.store(GetCurrentThreadId(), std::memory_order_relaxed);
	if (g_look_hooked)
	{
		std::lock_guard<std::mutex> hold(g_looked_lock);
		Looked &l = g_looked;
		l.handed++;
		(l.calls == 0 ? l.none : l.calls == 1 ? l.once : l.more)++;
		// The stick's turn that is in this camera, and the speed it was turned at (only with one run of the look
		// code before the hand-over, as for the mouse).
		for (int i = 0; i < 2; i++)
		{
			stick_did[i] = l.calls == 1 ? g_stick_pending[i] : 0.0;
			stick_speed[i] = l.calls == 1 ? g_stick_speed[i] : 0.0;
			g_stick_pending[i] = 0;
		}
		const double did[2] = {wrapped(heading - last_heading), pitch - last_pitch}, radians = 0.017453292519943295;
		if (level && last_level && last_us != 0)
		{
			const bool mouse = l.turn[0] != 0 || l.turn[1] != 0 || l.turn_before[0] != 0 || l.turn_before[1] != 0;
			if (l.calls == 0 && l.calls_before == 0)
				l.turned_without += std::fabs(did[0]) > 2e-4 || std::fabs(did[1]) > 2e-4 ? 1 : 0;
			else if (l.calls != 0 && l.calls_before != 0 && mouse)
			{
				l.fits++;
				for (int i = 0; i < 2; i++)
				{
					l.camera_sum[i] += std::fabs(did[i]);
					l.off[i][0] += std::fabs(did[i] - radians * l.turn[i]);
					l.off[i][1] += std::fabs(did[i] + radians * l.turn[i]);
					l.off[i][2] += std::fabs(did[i] - radians * l.turn_before[i]);
					l.off[i][3] += std::fabs(did[i] + radians * l.turn_before[i]);
				}
			}
		}
		// What the mouse turns, for the drawing ahead below and for the warp: both axes while the look code runs and
		// is handed the mouse, each by what a count last turned it. (With a weapon's sights up the look code
		// divides by the zoom: so here, when the zoom has changed since.)
		for (int i = 0; i < 2; i++)
		{
			const bool zooms = l.rate_known[i] && l.zoom_at[i] > 1 && l.zoom > 1 && l.calls != 0;
			g_axis[i].known = l.rate_known[i];
			g_axis[i].per_count = l.rate_known[i] ? l.rate[i] * (zooms ? l.zoom_at[i] / l.zoom : 1.0) : 0.0;
			g_axis[i].trust = l.calls == 1 && l.turns && l.rate_known[i] ? TRUST_MOST : 0;
		}
		l.turning += l.calls == 1 && l.turns ? 1 : 0;
		l.more_turned += l.calls > 1 && (std::fabs(did[0]) > 2e-4 || std::fabs(did[1]) > 2e-4) ? 1 : 0;
		if (const uint64_t took_now = g_game_took.load(std::memory_order_acquire); l.calls != 0 && took_now != l.took && took_now != 0 && l.took != 0)
		{
			l.read_on++;
			l.read_on_counts += std::fabs(static_cast<double>(g_arrived[took_now % ARRIVED].sum_x - g_arrived[l.took % ARRIVED].sum_x)) +
				std::fabs(static_cast<double>(g_arrived[took_now % ARRIVED].sum_y - g_arrived[l.took % ARRIVED].sum_y));
		}
		l.calls_before = l.calls;
		l.calls = 0;
		for (int i = 0; i < 2; i++)
		{
			l.turn_before[i] = l.turn[i];
			l.turn[i] = 0;
		}
	}
	// Only while the warp is at work and knows where the mouse points: it has to make up for what is done here.
	// Each axis on its own, as the warp takes them. (Both had to be trusted once. But the game sways the camera as
	// the player walks, about twice a second, and the pitch is not trusted while it does; in a record of play that
	// stopped the drawing ahead sideways too, where nine tenths of the turning is, on a fifth of the frames.)
	const bool told[2] = {g_axis[0].known && g_axis[0].trust >= TRUST_ON, g_axis[1].known && g_axis[1].trust >= TRUST_ON};
	const uint64_t took = g_game_took.load(std::memory_order_acquire), newest = g_arrived_count.load(std::memory_order_acquire);
	if (share > 0 && level && last_level && (told[0] || told[1]) && g_on.load() && !g_gave_up.load() && now - g_able_us.load(std::memory_order_relaxed) < 250000 &&
		delay >= 1000 && delay <= 100000 && newest >= took && newest - took < ARRIVED - 2)
	{
		// Where the mouse will point when the card runs the warp of this frame, as far as can be told now, from the
		// mouse itself. The camera is the game's as of the newest report it has read. Past that there are the reports
		// that have come since, which are known; and the time from now to the warp, in which the mouse is taken to
		// keep the speed it had over the last few milliseconds. (The window and the share that leave the least to
		// warp were found by trying them on a record of play: see rec. Before, the guess was NVIDIA's way, the
		// camera's own turn over the frame before, stretched forward, which left near twice as much.)
		// (With an input delay the warp aims that much earlier: so much less far ahead, or where the mouse pointed
		// that long ago, which is known.)
		const double ahead_us = share * delay - 1000.0 * std::clamp(g_input_delay_ms.load(std::memory_order_relaxed), 0, INPUT_DELAY_MOST), most = 0.35;
		const Arrived &read = g_arrived[took % ARRIVED];
		double counts[2] = {};
		if (ahead_us >= 0)
		{
			// The speed: the counts between the newest report and the one about the window before it, over the time
			// between those two. None once the newest is older than the window, or than one and a half times the gap
			// before it: the mouse has stopped. (By the reports' own times and not a fixed window from now: a mouse
			// that reports every 8 ms has no report or one in 5 ms, and the guess then jumps from frame to frame. On
			// the record thinned to such a mouse this left 37% to the warp where the fixed window left 65%; with a
			// report every millisecond the two are the same.)
			const Arrived &latest = g_arrived[newest % ARRIVED];
			double speed[2] = {};
			if (newest > 0)
			{
				const uint64_t gap = latest.us - std::min(latest.us, g_arrived[(newest - 1) % ARRIVED].us);
				const uint64_t hold = gap < 25000 ? std::max(AHEAD_WINDOW_US, gap + gap / 2) : AHEAD_WINDOW_US;
				if (now <= latest.us || now - latest.us <= hold)
				{
					uint64_t from = newest;
					for (int steps = 0; from > 0 && steps < 2048 && g_arrived[from % ARRIVED].us + (AHEAD_WINDOW_US - 500) > latest.us; steps++)
						from--;
					uint64_t span = latest.us - std::min(latest.us, g_arrived[from % ARRIVED].us);
					// (The first report after a rest: its own counts, over the window.)
					if (from >= newest || span == 0 || span > 4 * AHEAD_WINDOW_US)
					{
						from = newest - 1;
						span = AHEAD_WINDOW_US;
					}
					const Arrived &then = g_arrived[from % ARRIVED];
					speed[0] = static_cast<double>(latest.sum_x - then.sum_x) / static_cast<double>(span);
					speed[1] = static_cast<double>(latest.sum_y - then.sum_y) / static_cast<double>(span);
				}
			}
			counts[0] = static_cast<double>(latest.sum_x - read.sum_x) + speed[0] * ahead_us;
			counts[1] = static_cast<double>(latest.sum_y - read.sum_y) + speed[1] * ahead_us;
		}
		else
		{
			uint64_t report = newest;
			for (int steps = 0; report > took && steps < 8192 && static_cast<double>(g_arrived[report % ARRIVED].us) - ahead_us > static_cast<double>(now); steps++)
				report--;
			counts[0] = static_cast<double>(g_arrived[report % ARRIVED].sum_x - read.sum_x);
			counts[1] = static_cast<double>(g_arrived[report % ARRIVED].sum_y - read.sum_y);
		}
		lead[0] = told[0] ? std::clamp(g_axis[0].per_count * counts[0], -most, most) : 0.0;
		lead[1] = told[1] ? std::clamp(g_axis[1].per_count * counts[1], -most, most) : 0.0;
		lead[1] = std::clamp(pitch + lead[1], -steepest, steepest) - pitch;
		if (std::fabs(lead[0]) < 1e-6 && std::fabs(lead[1]) < 1e-6)
			lead[0] = lead[1] = 0;
	}
	// The stick (see "The stick"): the frame is drawn as far on as the stick turns the view in the time to its warp,
	// at the speed the look code has just turned it at. By the share the mouse is drawn ahead by (the menu's Draw
	// ahead). (On the record of play, in a steady fast turn: 0.20 degrees were left to the warp at the whole of
	// that time, 1.76 at 0.7 of it, 0.61 at 1.1. But the whole way was tried in play on 2026-12-12 and the player
	// would sooner have a strip at the edge all through a held turn than the jolt when the stick is let go, when
	// the frames already drawn too far on are turned back: so it is theirs to set, as for the mouse.)
	double stick_sum[2] = {};
	{
		const bool live = stick_speed[0] != 0 || stick_speed[1] != 0;
		if (live || stick_did[0] != 0 || stick_did[1] != 0)
		{
			g_stick_us.store(now, std::memory_order_relaxed);
			g_stick_handed.fetch_add(1, std::memory_order_relaxed);
		}
		if (live && g_stick_on.load(std::memory_order_relaxed) && share > 0 && level && last_level && g_on.load() && !g_gave_up.load() &&
			now - g_able_us.load(std::memory_order_relaxed) < 250000 && delay >= 1000 && delay <= 100000)
		{
			const double ahead_s = std::max(0.0, share * delay - 1000.0 * std::clamp(g_input_delay_ms.load(std::memory_order_relaxed), 0, INPUT_DELAY_MOST)) / 1e6;
			// (Up to half a radian: a fast spin turns the view further in that time than the mouse's most.)
			lead[0] = std::clamp(lead[0] + stick_speed[0] * ahead_s, -0.5, 0.5);
			lead[1] = std::clamp(lead[1] + stick_speed[1] * ahead_s, -0.5, 0.5);
			lead[1] = std::clamp(pitch + lead[1], -steepest, steepest) - pitch;
			if (std::fabs(lead[0]) < 1e-6 && std::fabs(lead[1]) < 1e-6)
				lead[0] = lead[1] = 0;
			else
				g_stick_ahead.fetch_add(1, std::memory_order_relaxed);
		}
		std::lock_guard<std::mutex> hold(g_stick_lock);
		const StickAt &last = g_stick[(g_stick_count + 31) % 32];
		StickAt next;
		next.us = now;
		for (int i = 0; i < 2; i++)
		{
			next.sum[i] = last.sum[i] + stick_did[i];
			next.speed[i] = stick_speed[i];
			stick_sum[i] = next.sum[i];
		}
		g_stick[g_stick_count++ % 32] = next;
	}
	// Move the render copy and rotate it as a unit. Never change simulation state.
	if (profile.valid && (lead[0] || lead[1]))
	{
		int32_t xyz[3];
		memcpy(xyz,eye,sizeof(xyz));
		if (views::translate(profile,own,turned(own,lead[0],lead[1]),xyz))
			memcpy(eye,xyz,sizeof(xyz));
		else
		{
			profile.valid = false;
			lead[0] = lead[1] = 0;
		}
	}
	views::usable.store(!profile.pause());
	if (profile.mode != views::First)
		rec("V,%llu,%llu,%u,%d,%.6f,%.6f,%.6f,%.2f\n",now,g_handed_count+1,unsigned(profile.mode),int(profile.valid),profile.arm.x,profile.arm.y,profile.arm.z,share);
	rec("C,%llu,%llu,%.7f,%.7f,%.7f,%.7f,%.0f,%.0f,%llu,%llu,%.2f,%d,%.6f,%.6f\n", now, g_handed_count + 1, heading, pitch, lead[0], lead[1], delay, dt, newest, took, share,
		level && last_level ? (told[0] ? 1 : 0) + (told[1] ? 2 : 0) : 0, stick_speed[0], stick_speed[1]);
	Handed &handed = g_handed[g_handed_count++ % 16];
	handed.profile = profile;
	handed.drawn = own;
	memcpy(handed.own, q, sizeof(handed.own));
	handed.us = now;
	handed.marks = markers::handed();
	row("handed,%llu,%zu,%.6f,%.6f,%.6f", g_handed_count, handed.marks ? handed.marks->size() : 0, own.fwd.x, own.fwd.y, own.fwd.z);
	handed.lead[0] = lead[0];
	handed.lead[1] = lead[1];
	handed.stick[0] = stick_sum[0];
	handed.stick[1] = stick_sum[1];
	// Where the camera stands: before its turn, three whole numbers of 1/131072 of a metre.
	int32_t whole[3];
	memcpy(whole, static_cast<uint8_t *>(frame) + 0x330, sizeof(whole));
	for (int i = 0; i < 3; i++)
		handed.pos[i] = whole[i] / 131072.0;
	{
		std::lock_guard<std::mutex> hold(g_next_lock);
		double step[3];
		if (profile.mode == views::First && previous_mode == views::First && g_next.serial != 0 && stepped(g_next.pos, handed.pos, step))
			g_next.stepped_us = now;
		g_next.serial = profile.mode == views::First ? g_handed_count : 0;
		if (!g_next.serial) g_next.stepped_us = 0;
		g_next.us = now;
		memcpy(g_next.pos, handed.pos, sizeof(g_next.pos));
	}
	g_ahead.handed++;
	if (lead[0] != 0 || lead[1] != 0)
	{
		// About the world's up by the heading, about the camera's own right by the pitch (as `turned` does).
		const double about_up[4] = {0, 0, std::sin(lead[0] / 2), std::cos(lead[0] / 2)}, about_right[4] = {std::sin(lead[1] / 2), 0, 0, std::cos(lead[1] / 2)};
		double half[4], whole[4];
		times(about_up, q, half);
		times(half, about_right, whole);
		for (int i = 0; i < 4; i++)
			stored[i] = static_cast<float>(whole[i]);
		const double written[4] = {stored[0], stored[1], stored[2], stored[3]};
		handed.drawn = axes_of(written);
		const double by = between(own.fwd, handed.drawn.fwd);
		g_ahead.turned++;
		g_ahead.alone += told[0] != told[1] ? 1 : 0;
		g_ahead.sum += by;
		g_ahead.most = std::max(g_ahead.most, by);
	}
	LeaveCriticalSection(&g_lock);
	last_heading = heading;
	last_pitch = pitch;
	last_us = now;
	last_level = level;
	return result;
}

// --- The cameras of the game's rendering planes (Cyberpunk 2077) ---------------

// Cyberpunk 2077 draws what it shows in planes (ERenderingPlane: 0 the scene, 1 the background, 2 the weapon: the gun
// and the arms), and its renderer keeps a camera for each: at frame + 224, 992 bytes each, four of them, made once a
// frame in one function, f(something, something, frame). The scene's is made from the camera handed over, and the
// others are copies of it, each with its plane's own field of view and near and far planes put over. A pass that
// draws the weapon plane takes camera 2, the others camera 0. In a camera the turn (x, y, z, w) is at + 0x10, the
// field of view at + 32, the picture's width over its height at + 40, the zoom at + 44, the near and far planes at
// + 64 and + 68; another of the game's functions, f(camera), works
// out all its matrices again from those. At the start of the next frame the same maker keeps each plane's camera
// as that plane's camera of the frame before, which the motion vectors go by. (All read in the program's file.)
//
// The game places the gun and the arms in the world from its own camera. A frame drawn ahead has a camera turned
// on from that, so the gun is drawn pushed the other way, by as much as the frame is drawn ahead, which changes
// with every frame: it shakes while the view turns. So here the weapon plane's camera gets the game's own turn
// back, and the gun is drawn where the game put it on the screen, as it is without drawing ahead. The world is
// still drawn ahead, and the warp still leaves the gun where it is drawn. (THE FINALS has its gun fixed to the
// camera it draws ahead with, which comes to the same picture.)
using PlaneCameras = void *(void *, void *, void *);
static PlaneCameras *g_plane_cameras = nullptr;
static bool g_planes_hooked = false;
// The game's own: all of a camera's matrices again, from its turn, its place and the rest.
using CameraUpdate = void *(void *);
static CameraUpdate *g_camera_update = nullptr;
// The gun drawn with the game's own camera in a frame drawn ahead (the menu's switch).
static std::atomic<bool> g_gun_own{true};
struct Planes
{
	uint64_t calls = 0, other_thread = 0, found = 0, led = 0, lost = 0, own = 0;
	// The weapon plane's camera: given the game's own turn back; left, as it was not the scene's; left, as it has
	// cameras within it (two eyes).
	uint64_t gun = 0, gun_differs = 0, gun_within = 0;
	uint8_t flags[4] = {};
	// The last call's: each plane's turn, field of view, width over height, zoom, near and far planes, and two more
	// numbers; and whether
	// the frame had a camera of its own to go by (frame + 9072).
	float turn[4][4] = {}, fov[4] = {}, nearest[4] = {}, farthest[4] = {}, more[4][4] = {};
	bool other = false;
};
static Planes g_planes;
static std::mutex g_planes_lock;

static void *on_plane_cameras(void *a, void *b, void *frame)
{
	void *const result = g_plane_cameras(a, b, frame);
	if (frame == nullptr)
		return result;
	uint8_t *const at = static_cast<uint8_t *>(frame);
	Planes seen;
	void *other = nullptr;
	memcpy(&other, at + 9072, sizeof(other));
	seen.other = other != nullptr;
	for (int p = 0; p < 4; p++)
	{
		const uint8_t *const camera = at + 224 + 992 * p;
		memcpy(seen.turn[p], camera + 0x10, sizeof(seen.turn[p]));
		memcpy(&seen.fov[p], camera + 32, 4);
		memcpy(&seen.nearest[p], camera + 40, 4);
		memcpy(&seen.farthest[p], camera + 44, 4);
		memcpy(&seen.more[p][0], camera + 64, 8);
		memcpy(&seen.more[p][2], camera + 960, 8);
		seen.flags[p] = camera[921];
	}
	// Which hand-over the scene's camera is: the camera as drawn, or the game's own.
	const double q[4] = {seen.turn[0][0], seen.turn[0][1], seen.turn[0][2], seen.turn[0][3]};
	const Axes axes = axes_of(q);
	const auto apart = [](const Vec3 &a, const Vec3 &b) { return std::sqrt((a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y) + (a.z - b.z) * (a.z - b.z)); };
	int found = 0;
	double own_turn[4] = {};
	EnterCriticalSection(&g_lock);
	for (uint64_t n = 0; found == 0 && n < 16 && n < g_handed_count; n++)
	{
		const Handed &handed = g_handed[(g_handed_count - 1 - n) % 16];
		const bool led = handed.lead[0] != 0 || handed.lead[1] != 0;
		if (apart(handed.drawn.fwd, axes.fwd) < 5e-5 && apart(handed.drawn.right, axes.right) < 5e-5)
		{
			found = led && handed.profile.mode == views::First ? 2 : 1;
			memcpy(own_turn, handed.own, sizeof(own_turn));
		}
		else if (led)
		{
			const Axes own = axes_of(handed.own);
			if (apart(own.fwd, axes.fwd) < 5e-5 && apart(own.right, axes.right) < 5e-5)
				found = 3;
		}
	}
	LeaveCriticalSection(&g_lock);
	// The gun: the weapon plane's camera with the game's own turn, in a frame drawn ahead.
	int gun = 0;
	if (found == 2 && g_camera_update != nullptr && g_gun_own.load(std::memory_order_relaxed))
	{
		uint8_t *const scene = at + 224, *const weapon = at + 224 + 992 * 2;
		if (memcmp(scene + 0x10, weapon + 0x10, 16) != 0)
			gun = 2;
		else if ((weapon[921] & 1) != 0)
			gun = 3;
		else
		{
			const float back[4] = {static_cast<float>(own_turn[0]), static_cast<float>(own_turn[1]), static_cast<float>(own_turn[2]), static_cast<float>(own_turn[3])};
			memcpy(weapon + 0x10, back, sizeof(back));
			g_camera_update(weapon);
			gun = 1;
		}
	}
	const DWORD thread = GetCurrentThreadId(), camera_thread = g_camera_thread.load(std::memory_order_relaxed);
	std::lock_guard<std::mutex> hold(g_planes_lock);
	seen.calls = g_planes.calls + 1;
	seen.other_thread = g_planes.other_thread + (camera_thread != 0 && camera_thread != thread ? 1 : 0);
	seen.found = g_planes.found + (found == 1 || found == 2 ? 1 : 0);
	seen.led = g_planes.led + (found == 2 ? 1 : 0);
	seen.own = g_planes.own + (found == 3 ? 1 : 0);
	seen.lost = g_planes.lost + (found == 0 ? 1 : 0);
	seen.gun = g_planes.gun + (gun == 1 ? 1 : 0);
	seen.gun_differs = g_planes.gun_differs + (gun == 2 ? 1 : 0);
	seen.gun_within = g_planes.gun_within + (gun == 3 ? 1 : 0);
	g_planes = seen;
	return result;
}

// Programs that hook every swap chain of the game to draw on it or to record it take the add-on's own layer for one
// of the game's: they make a D3D11-on-12 device for it (D3D11On12CreateDevice, on the layer's thread, in its present)
// and the game then crashes with a breakpoint in dxgi.dll. Seen with RivaTuner Statistics Server (MSI Afterburner's
// overlay) and with OBS's game capture. With one of them in the program there are no extra frames. (Its name, or null.)
static const char *layer_breaker()
{
	if (GetModuleHandleW(L"RTSSHooks64.dll") != nullptr)
		return "RivaTuner (MSI Afterburner's overlay)";
	if (GetModuleHandleW(L"graphics-hook64.dll") != nullptr)
		return "OBS's game capture";
	return nullptr;
}
// (`settled`: not while the menu's slider is still being dragged; the file and the log once it is let go of.)
static void set_ahead(float share, bool settled = true)
{
	if (!g_set_frame_camera || !std::isfinite(share)) return;
	share = std::round(std::clamp(share,0.f,AHEAD_MOST)*100.f)/100.f;
	g_ahead_editing.store(true);
	g_ahead_share.store(share);
	if (!settled) return;
	bool saved = false;
	if (FILE *file = _wfsopen(beside(AHEAD_FILE).c_str(), L"wb", _SH_DENYNO))
	{
		const int written = fprintf(file,"%.2f",share);
		saved = fclose(file)==0 && written>0;
	}
	g_ahead_editing.store(false);
	say("Frame Warp: Draw Ahead %.2f%s",share,saved ? "" : " (save failed)");
}
static void load_ahead()
{
	if (!g_set_frame_camera || g_ahead_editing.load()) return;
	float value = AHEAD_DEFAULT;
	if (FILE *file = _wfsopen(beside(AHEAD_FILE).c_str(),L"rb",_SH_DENYNO))
	{
		if (fscanf(file,"%f",&value)!=1 || !(value >= 0 && value <= AHEAD_MOST))
			value = AHEAD_DEFAULT;
		fclose(file);
	}
	if (!g_ahead_editing.load()) g_ahead_share.store(value);
}
static void step_ahead(float step)
{
	set_ahead(std::round((g_ahead_share.load()+step)*10)/10);
}

// A function of the game's is made to begin with a jump to one of the add-on's: its first `moved` bytes (whole
// instructions that run the same anywhere, 14 to 24 of them) are copied, with a jump back to the rest behind them,
// and `*copy` is that copy, for the add-on's function to call. False: the game's function is as it was.
static bool divert(uint8_t *target, size_t moved, void *ours, void **copy)
{
	auto *const kept = static_cast<uint8_t *>(VirtualAlloc(nullptr, 64, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE));
	if (kept == nullptr || moved < 14 || moved > 24)
		return false;
	const uint8_t jump[6] = {0xFF, 0x25, 0, 0, 0, 0};
	const void *const back = target + moved;
	memcpy(kept, target, moved);
	memcpy(kept + moved, jump, 6);
	memcpy(kept + moved + 6, &back, 8);
	*copy = kept;
	uint8_t begins[24];
	memset(begins, 0x90, sizeof(begins));
	memcpy(begins, jump, 6);
	memcpy(begins + 6, &ours, 8);
	// The other threads stand still meanwhile, and none of them is inside those instructions.
	static HANDLE threads[1024];
	int count = 0;
	const HANDLE all = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
	if (all != INVALID_HANDLE_VALUE)
	{
		THREADENTRY32 entry = {sizeof(entry)};
		for (BOOL more = Thread32First(all, &entry); more && count < 1024; more = Thread32Next(all, &entry))
			if (entry.th32OwnerProcessID == GetCurrentProcessId() && entry.th32ThreadID != GetCurrentThreadId())
				if (const HANDLE thread = OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT, FALSE, entry.th32ThreadID))
					threads[count++] = thread;
		CloseHandle(all);
	}
	bool clear = true, written = false;
	for (int i = 0; i < count; i++)
		SuspendThread(threads[i]);
	for (int i = 0; i < count && clear; i++)
	{
		CONTEXT context;
		context.ContextFlags = CONTEXT_CONTROL;
		if (GetThreadContext(threads[i], &context))
			clear = !(context.Rip >= reinterpret_cast<uintptr_t>(target) && context.Rip < reinterpret_cast<uintptr_t>(target) + moved);
	}
	DWORD protection = 0;
	if (clear && VirtualProtect(target, moved, PAGE_EXECUTE_READWRITE, &protection))
	{
		memcpy(target, begins, moved);
		VirtualProtect(target, moved, protection, &protection);
		FlushInstructionCache(GetCurrentProcess(), target, moved);
		written = true;
	}
	for (int i = 0; i < count; i++)
	{
		ResumeThread(threads[i]);
		CloseHandle(threads[i]);
	}
	return written;
}

// The game's function is found by its first instructions (once in the whole
// program, or it is left alone), and made to begin with a jump to ours; ours
// calls a copy of those instructions that jumps back into the rest.
static void hook_frame_camera()
{
	static bool tried = false;
	if (tried)
		return;
	tried = true;
	static const uint8_t first[] = {0x40, 0x53, 0x48, 0x83, 0xEC, 0x40, 0x48, 0x8B, 0xD9, 0x48, 0x81, 0xC1, 0x30, 0x03, 0x00, 0x00, 0xE8};
	static const uint8_t after[] = {0x48, 0x8B, 0x93, 0xB8, 0x06, 0x00, 0x00, 0x48, 0x85, 0xD2};
	const size_t whole = sizeof(first) + 4 + sizeof(after), moved = 16;
	const auto base = reinterpret_cast<uint8_t *>(GetModuleHandleW(nullptr));
	const auto dos = reinterpret_cast<const IMAGE_DOS_HEADER *>(base);
	if (dos->e_magic != IMAGE_DOS_SIGNATURE)
		return;
	const auto nt = reinterpret_cast<const IMAGE_NT_HEADERS *>(base + dos->e_lfanew);
	const IMAGE_SECTION_HEADER *section = IMAGE_FIRST_SECTION(nt);
	uint8_t *target = nullptr;
	int found = 0;
	for (unsigned i = 0; i < nt->FileHeader.NumberOfSections; i++, section++)
	{
		if ((section->Characteristics & IMAGE_SCN_MEM_EXECUTE) == 0 || section->Misc.VirtualSize < whole)
			continue;
		uint8_t *const begin = base + section->VirtualAddress, *const end = begin + section->Misc.VirtualSize - whole;
		for (uint8_t *at = begin; at <= end; at++)
		{
			at = static_cast<uint8_t *>(memchr(at, first[0], end - at + 1));
			if (at == nullptr)
				break;
			if (memcmp(at, first, sizeof(first)) == 0 && memcmp(at + sizeof(first) + 4, after, sizeof(after)) == 0)
			{
				target = at;
				found++;
			}
		}
	}
	if (found != 1)
	{
		say("Frame Warp: this game's hand-over of its camera is not known (%d places like Cyberpunk 2077's): no drawing ahead", found);
		return;
	}
	const bool written = divert(target, moved, reinterpret_cast<void *>(&on_set_frame_camera), reinterpret_cast<void **>(&g_set_frame_camera));
	say("Frame Warp: the game's hand-over of its camera to the frame it draws (Cyberpunk 2077's, at +0x%llX) %s", static_cast<unsigned long long>(target - base),
		written ? "now passes through the add-on: frames can be drawn ahead (framewarp-ahead.txt)" : "could not be changed: no drawing ahead");
}

// The look code is found the same way, by how it begins (up to its first call), and listened to.
static void hook_look_turn()
{
	static bool tried = false;
	if (tried)
		return;
	tried = true;
	static const uint8_t first[] = {
		0x4C, 0x89, 0x4C, 0x24, 0x20, 0x4C, 0x89, 0x44, 0x24, 0x18, 0x55, 0x56, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56, 0x41, 0x57, 0x48, 0x8D,
		0x6C, 0x24, 0x98, 0x48, 0x81, 0xEC, 0x68, 0x01, 0x00, 0x00, 0x44, 0x0F, 0x29, 0x9C, 0x24, 0x00, 0x01, 0x00, 0x00, 0x4C, 0x8B, 0xE2,
		0x44, 0x0F, 0x29, 0xA4, 0x24, 0xF0, 0x00, 0x00, 0x00, 0x48, 0x8B, 0xF1, 0x44, 0x0F, 0x29, 0xAC, 0x24, 0xE0, 0x00, 0x00, 0x00, 0xE8};
	const size_t moved = 16;
	const auto base = reinterpret_cast<uint8_t *>(GetModuleHandleW(nullptr));
	const auto dos = reinterpret_cast<const IMAGE_DOS_HEADER *>(base);
	if (dos->e_magic != IMAGE_DOS_SIGNATURE)
		return;
	const auto nt = reinterpret_cast<const IMAGE_NT_HEADERS *>(base + dos->e_lfanew);
	const IMAGE_SECTION_HEADER *section = IMAGE_FIRST_SECTION(nt);
	uint8_t *target = nullptr;
	int found = 0;
	for (unsigned i = 0; i < nt->FileHeader.NumberOfSections; i++, section++)
	{
		if ((section->Characteristics & IMAGE_SCN_MEM_EXECUTE) == 0 || section->Misc.VirtualSize < sizeof(first))
			continue;
		uint8_t *const begin = base + section->VirtualAddress, *const end = begin + section->Misc.VirtualSize - sizeof(first);
		for (uint8_t *at = begin; at <= end; at++)
		{
			at = static_cast<uint8_t *>(memchr(at, first[0], end - at + 1));
			if (at == nullptr)
				break;
			if (memcmp(at, first, sizeof(first)) == 0)
			{
				target = at;
				found++;
			}
		}
	}
	if (found != 1)
	{
		say("Frame Warp: this game's look code is not known (%d places like Cyberpunk 2077's): what the mouse turns is worked out from the camera", found);
		return;
	}
	g_look_hooked = divert(target, moved, reinterpret_cast<void *>(&on_look_turn), reinterpret_cast<void **>(&g_look_turn));
	say("Frame Warp: the game's look code (Cyberpunk 2077's, at +0x%llX) %s", static_cast<unsigned long long>(target - base),
		g_look_hooked ? "now passes through the add-on: what the mouse turns, and by how much, is taken from it" : "could not be changed: that is worked out from the camera");
}

// Where in the program something that begins like this is, and in how many places.
static uint8_t *find_code(const uint8_t *first, size_t size, int &found)
{
	found = 0;
	const auto base = reinterpret_cast<uint8_t *>(GetModuleHandleW(nullptr));
	const auto dos = reinterpret_cast<const IMAGE_DOS_HEADER *>(base);
	if (dos->e_magic != IMAGE_DOS_SIGNATURE)
		return nullptr;
	const auto nt = reinterpret_cast<const IMAGE_NT_HEADERS *>(base + dos->e_lfanew);
	const IMAGE_SECTION_HEADER *section = IMAGE_FIRST_SECTION(nt);
	uint8_t *target = nullptr;
	for (unsigned i = 0; i < nt->FileHeader.NumberOfSections; i++, section++)
	{
		if ((section->Characteristics & IMAGE_SCN_MEM_EXECUTE) == 0 || section->Misc.VirtualSize < size)
			continue;
		uint8_t *const begin = base + section->VirtualAddress, *const end = begin + section->Misc.VirtualSize - size;
		for (uint8_t *at = begin; at <= end; at++)
		{
			at = static_cast<uint8_t *>(memchr(at, first[0], end - at + 1));
			if (at == nullptr)
				break;
			if (memcmp(at, first, size) == 0)
			{
				target = at;
				found++;
			}
		}
	}
	return target;
}

// The maker of the planes' cameras and the camera's own update, found by how they begin: the first passes through
// the add-on from here on, the second is only called.
static void hook_plane_cameras()
{
	static bool tried = false;
	if (tried)
		return;
	tried = true;
	static const uint8_t maker[] = {
		0x48, 0x8B, 0xC4, 0x48, 0x89, 0x50, 0x10, 0x48, 0x89, 0x48, 0x08, 0x55, 0x53, 0x56, 0x57, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56, 0x41, 0x57, 0x48,
		0x8D, 0xA8, 0xF8, 0xF6, 0xFF, 0xFF, 0x48, 0x81, 0xEC, 0xC8, 0x09, 0x00, 0x00, 0x0F, 0x29, 0x70, 0xA8, 0x4D, 0x8D, 0xA0, 0xE0, 0x00, 0x00, 0x00};
	static const uint8_t update[] = {
		0x4C, 0x8B, 0xDC, 0x49, 0x89, 0x5B, 0x10, 0x57, 0x48, 0x81, 0xEC, 0xF0, 0x00, 0x00, 0x00, 0x41, 0x0F, 0x29, 0x73, 0xE8, 0x4C, 0x8D, 0x49, 0x40,
		0x41, 0x0F, 0x29, 0x7B, 0xD8, 0x4C, 0x8D, 0x41, 0x44, 0x45, 0x0F, 0x29, 0x43, 0xC8, 0x49, 0x8D, 0x43, 0x08, 0x45, 0x0F, 0x29, 0x4B, 0xB8, 0x48};
	const auto base = reinterpret_cast<uint8_t *>(GetModuleHandleW(nullptr));
	int found = 0, found_update = 0;
	uint8_t *const target = find_code(maker, sizeof(maker), found), *const camera_update = find_code(update, sizeof(update), found_update);
	if (found != 1)
	{
		say("Frame Warp: this game's maker of its planes' cameras is not known (%d places like Cyberpunk 2077's)", found);
		return;
	}
	if (found_update == 1)
		g_camera_update = reinterpret_cast<CameraUpdate *>(camera_update);
	g_planes_hooked = divert(target, 15, reinterpret_cast<void *>(&on_plane_cameras), reinterpret_cast<void **>(&g_plane_cameras));
	if (!g_planes_hooked)
		g_camera_update = nullptr;
	say("Frame Warp: the maker of the game's planes' cameras (Cyberpunk 2077's, at +0x%llX) %s; the camera's own update (at +0x%llX) %s", static_cast<unsigned long long>(target - base),
		g_planes_hooked ? "now passes through the add-on" : "could not be changed",
		static_cast<unsigned long long>(found_update == 1 ? camera_update - base : 0),
		g_camera_update != nullptr ? "is known: the gun is drawn with the game's own camera in a frame drawn ahead" :
			"is not known: the gun is left as it is");
}

static uint32_t on_set_constants(const sl::Constants &c, const sl::FrameToken &token, const sl::ViewportHandle &viewport)
{
	const uint32_t index = static_cast<uint32_t>(token);
	bool sound = true;
	for (int i = 0; i < 3; i++)
		sound = sound && std::isfinite(c.camera_right[i]) && std::isfinite(c.camera_up[i]) && std::isfinite(c.camera_fwd[i]);
	const Axes axes = {vec(c.camera_right), vec(c.camera_up), vec(c.camera_fwd)};
	sound = sound && std::fabs(dot(axes.fwd, axes.fwd) - 1) < 0.01 && std::fabs(dot(axes.right, axes.right) - 1) < 0.01 && c.orthographic_projection != 1;
	EnterCriticalSection(&g_lock);
	Frame &frame = frame_for(index);
	frame.has_camera = sound;
	frame.axes = axes;
	memcpy(frame.view_to_clip, c.camera_view_to_clip, sizeof(frame.view_to_clip));
	frame.fov = c.camera_fov;
	frame.depth_inverted = c.depth_inverted == 1;
	memcpy(frame.clip_to_before, c.clip_to_prev_clip, sizeof(frame.clip_to_before));
	frame.has_motion = sound && c.camera_motion_included == 1 && c.motion_vectors_3d != 1 && c.reset != 1;
	for (int i = 0; i < 2; i++)
	{
		frame.motion_scale[i] = c.mvec_scale[i];
		frame.has_motion = frame.has_motion && std::isfinite(c.mvec_scale[i]) && c.mvec_scale[i] != 0;
	}
	for (const float one : frame.clip_to_before)
		frame.has_motion = frame.has_motion && std::isfinite(one);
	frame.has_pos = sound;
	for (int i = 0; i < 3; i++)
	{
		frame.pos[i] = c.camera_pos[i];
		frame.has_pos = frame.has_pos && std::isfinite(c.camera_pos[i]);
	}
	{
		const Frame &last = g_frames[(index - 1) & 63];
		const double step[3] = {last.pos[0] - frame.pos[0], last.pos[1] - frame.pos[1], last.pos[2] - frame.pos[2]};
		const double far_off = std::sqrt(step[0] * step[0] + step[1] * step[1] + step[2] * step[2]);
		if (frame.has_pos && last.index == index - 1 && last.has_camera && last.has_pos && far_off > 0.01 && far_off < 3 && c.camera_view_to_clip[11] == 1)
		{
			const double none[3] = {};
			float here[16], there[16], there_without[16], with[32], without[32];
			world_to_view(axes, here);
			world_to_view_at(last.axes, step, there);
			world_to_view_at(last.axes, none, there_without);
			Latewarp::buildMatrixBuffer(with, here, c.camera_view_to_clip, there, last.view_to_clip);
			Latewarp::buildMatrixBuffer(without, here, c.camera_view_to_clip, there_without, last.view_to_clip);
			double off = 0, off_without = 0;
			for (int n = 0; n < 8; n++)
			{
				// Four points of the picture, 2 and 20 metres away.
				const double z = n < 4 ? 2.0 : 20.0;
				const double point[4] = {(n & 1) ? 0.7 : -0.7, (n & 2) ? 0.7 : -0.7, c.camera_view_to_clip[10] + c.camera_view_to_clip[14] / z, 1.0};
				double put[3][2];
				const float *const by[3] = {c.clip_to_prev_clip, with, without};
				for (int m = 0; m < 3; m++)
				{
					double out[4];
					for (int k = 0; k < 4; k++)
						out[k] = point[0] * by[m][k] + point[1] * by[m][4 + k] + point[2] * by[m][8 + k] + point[3] * by[m][12 + k];
					put[m][0] = out[0] / out[3] * 1280.0;
					put[m][1] = out[1] / out[3] * 1280.0;
				}
				off = std::max(off, std::hypot(put[1][0] - put[0][0], put[1][1] - put[0][1]));
				off_without = std::max(off_without, std::hypot(put[2][0] - put[0][0], put[2][1] - put[0][1]));
			}
			if (std::isfinite(off) && std::isfinite(off_without))
			{
				g_placed.count++;
				g_placed.off_sum += off;
				g_placed.off_most = std::max(g_placed.off_most, off);
				g_placed.without_sum += off_without;
				g_placed.step_sum += far_off;
				// (In agreement: within two pixels and a third of what the camera's place makes.)
				if (off_without > 3.0)
					g_place_score.store(std::clamp(g_place_score.load() + (off < 2.0 + 0.3 * off_without ? 1 : -4), 0, PLACE_MOST));
			}
		}
	}
	// Which hand-over this camera is: how far ahead of the game's own it was drawn.
	frame.profile = {};
	frame.has_lead = false;
	frame.lead[0] = frame.lead[1] = 0;
	frame.stick[0] = frame.stick[1] = 0;
	frame.handed = 0;
	frame.marks.reset();
	// (Of the cameras that point the same way, the one that stands nearest to where Streamline is told this frame's
	// stands, if that is within 2 millimetres: Streamline's numbers are less fine than the game's own.)
	double nearest = 2e-3;
	for (uint64_t n = 0; sound && n < 16 && n < g_handed_count; n++)
	{
		const Handed &handed = g_handed[(g_handed_count - 1 - n) % 16];
		const auto apart = [](const Vec3 &a, const Vec3 &b) { return std::sqrt((a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y) + (a.z - b.z) * (a.z - b.z)); };
		if (apart(handed.drawn.fwd, axes.fwd) < 5e-5 && apart(handed.drawn.right, axes.right) < 5e-5)
		{
			if (!frame.has_lead)
			{
				frame.profile = handed.profile;
				frame.has_lead = true;
				frame.lead[0] = handed.lead[0];
				frame.lead[1] = handed.lead[1];
				frame.stick[0] = handed.stick[0];
				frame.stick[1] = handed.stick[1];
			}
			if (!frame.has_pos)
				break;
			const double off = std::sqrt((handed.pos[0] - frame.pos[0]) * (handed.pos[0] - frame.pos[0]) + (handed.pos[1] - frame.pos[1]) * (handed.pos[1] - frame.pos[1]) +
				(handed.pos[2] - frame.pos[2]) * (handed.pos[2] - frame.pos[2]));
			if (off < nearest)
			{
				nearest = off;
				if (frame.profile.mode != views::First || handed.profile.mode != views::First)
				{
					frame.profile = handed.profile;
					memcpy(frame.lead,handed.lead,sizeof(frame.lead));
					memcpy(frame.stick,handed.stick,sizeof(frame.stick));
				}
				frame.handed = g_handed_count - n;
				memcpy(frame.handed_pos, handed.pos, sizeof(frame.handed_pos));
				frame.marks = handed.marks;
			}
		}
	}
	if ((!frame.has_lead || !frame.handed) && (frame.profile.mode != views::First ||
		(g_handed_count && g_handed[(g_handed_count-1)%16].profile.mode != views::First))) frame.profile = {views::Hold};
	if (sound && frame.has_lead && frame.has_pos)
	{
		if (frame.handed != 0)
		{
			g_stood.found++;
			g_stood.sum += nearest;
			g_stood.most = std::max(g_stood.most, nearest);
		}
		else
			g_stood.lost++;
	}
	if (sound && g_handed_count != 0)
		(frame.has_lead ? g_ahead.found : g_ahead.lost)++;
	// What the mouse did between the frame before and this one, against what the camera did.
	const Frame &before = g_frames[(index - 1) & 63];
	if (sound && before.index == index - 1 && before.has_camera && before.has_mouse && frame.has_mouse && before.fov == frame.fov)
	{
		const double counts[2] = {static_cast<double>(frame.mouse[0] - before.mouse[0]), static_cast<double>(frame.mouse[1] - before.mouse[1])};
		// (The game's own cameras: without what the two frames were drawn ahead by.)
		const double led[2] = {frame.lead[0] - before.lead[0], frame.lead[1] - before.lead[1]};
		measured(0, counts[0], wrapped(heading_of(axes.fwd) - heading_of(before.axes.fwd) - led[0]));
		measured(1, counts[1], pitch_of(axes.fwd) - pitch_of(before.axes.fwd) - led[1]);
		if (g_axis[0].known && g_axis[1].known && (counts[0] != 0 || counts[1] != 0))
		{
			const Axes told = turned(before.axes, g_axis[0].per_count * counts[0] + led[0], g_axis[1].per_count * counts[1] + led[1]);
			const double off = std::max(between(told.fwd, axes.fwd), between(told.right, axes.right));
			g_built.count++;
			g_built.off_sum += off;
			g_built.off_most = std::max(g_built.off_most, off);
		}
	}
	LeaveCriticalSection(&g_lock);
	g_cameras.fetch_add(1, std::memory_order_relaxed);
	row("camera,%u,%.7f,%.7f,%.7f,%.5f,%lld,%lld", index, c.camera_fwd[0], c.camera_fwd[1], c.camera_fwd[2], c.camera_fov, g_mouse_x.load(), g_mouse_y.load());
	return g_set_constants(c, token, viewport);
}

static uint32_t on_set_tag(const sl::ViewportHandle &viewport, const sl::ResourceTag *tags, uint32_t count, void *list)
{
	for (uint32_t i = 0; tags != nullptr && i < count; i++)
	{
		const sl::ResourceTag &one = tags[i];
		ID3D12Resource *const native = one.resource != nullptr ? static_cast<ID3D12Resource *>(one.resource->native) : nullptr;
		// What the game tags, for the log: each kind once, and again when it changes how.
		static uint32_t said[64] = {};
		const uint32_t how = 1 + (native != nullptr ? 2 : 0) + (list != nullptr ? 4 : 0) + one.lifecycle * 8;
		if (one.type < 64 && said[one.type] != how)
		{
			said[one.type] = how;
			if (native != nullptr)
			{
				const D3D12_RESOURCE_DESC desc = native->GetDesc();
				say("Frame Warp: the game tags buffer type %u: %llux%u format %u, state 0x%X, part %ux%u, lifecycle %u, %s", one.type, desc.Width, desc.Height,
					static_cast<uint32_t>(desc.Format), one.resource->state, one.extent.width, one.extent.height, one.lifecycle,
					list != nullptr ? "with a command list" : "without a command list");
			}
			else
				say("Frame Warp: the game tags buffer type %u as nothing", one.type);
		}
		if (one.type == sl::BUFFER_HUDLESS)
			hudlook_tagged(list, native);
		if (one.type == sl::BUFFER_HUDLESS || one.type == sl::BUFFER_UI)
		{
			EnterCriticalSection(&g_lock);
			// (The game's own HUD layer, from a game that tags none: copied with the frame without the HUD.)
			ID3D12Resource *with_hud = nullptr;
			if (one.type == sl::BUFFER_HUDLESS && native != nullptr)
			{
				seq(6, list, reinterpret_cast<uint64_t>(native));
				g_scene_now.store(reinterpret_cast<uint64_t>(native), std::memory_order_relaxed);
				with_hud = ui_layer_handed(static_cast<ID3D12GraphicsCommandList *>(list), native);
			}
			else if (one.type == sl::BUFFER_UI)
				g_ui_native.store(false, std::memory_order_relaxed);
			Layer &layer = one.type == sl::BUFFER_HUDLESS ? g_hudless : g_ui;
			layer.fresh = layer.copied = false;
			layer.held = nullptr;
			// (Kept by the game until the present: copied then, when it surely holds the frame. Otherwise now.)
			if (native != nullptr && one.lifecycle != sl::VALID_UNTIL_PRESENT && list != nullptr)
			{
				layer.fresh = layer.copied = copy_layer(layer, native, one.resource->state, static_cast<ID3D12GraphicsCommandList *>(list));
				if (layer.copied)
					layer.tagged++;
				// SDR only. In HDR the two outputs have different transfer functions.
				// Leave both in place for the game's own colour transform and DLSS-G.
				const bool bare = layer.copied && with_hud != nullptr && g_bare_wanted.load(std::memory_order_relaxed) &&
					readable(native->GetDesc().Format) == DXGI_FORMAT_R8G8B8A8_UNORM;
				if (bare)
					ui_show_bare(static_cast<ID3D12GraphicsCommandList *>(list), with_hud, native, one.resource->state);
				if (one.type == sl::BUFFER_HUDLESS)
					sights::handed(static_cast<ID3D12GraphicsCommandList *>(list), native, one.resource->state, bare);
			}
			else if (native != nullptr && one.lifecycle == sl::VALID_UNTIL_PRESENT)
			{
				layer.fresh = true;
				layer.held = native;
				layer.held_state = one.resource->state;
			}
			LeaveCriticalSection(&g_lock);
		}
		if (one.type == sl::BUFFER_OUTPUT)
			sights::g_target.store(reinterpret_cast<uint64_t>(native), std::memory_order_relaxed);
		if (tags[i].type != sl::BUFFER_DEPTH && tags[i].type != sl::BUFFER_MOTION)
			continue;
		DepthTag tag;
		if (tags[i].resource != nullptr && tags[i].resource->native != nullptr)
		{
			tag.texture = static_cast<ID3D12Resource *>(tags[i].resource->native);
			tag.state = tags[i].resource->state;
			tag.size[0] = tags[i].extent.width;
			tag.size[1] = tags[i].extent.height;
		}
		EnterCriticalSection(&g_lock);
		(tags[i].type == sl::BUFFER_DEPTH ? g_depth_tag : g_motion_tag) = tag;
		LeaveCriticalSection(&g_lock);
	}
	return g_set_tag(viewport, tags, count, list);
}

static uint32_t on_evaluate_feature(uint32_t feature, const sl::FrameToken &token, const sl::BaseStructure **inputs, uint32_t count, void *list)
{
	if ((feature == sl::FEATURE_DLSS || feature == sl::FEATURE_DLSS_RR) && list != nullptr && g_on.load() && !g_gave_up.load())
	{
		const uint32_t index = static_cast<uint32_t>(token);
		EnterCriticalSection(&g_lock);
		if (g_game_device == nullptr)
			static_cast<ID3D12GraphicsCommandList *>(list)->GetDevice(IID_PPV_ARGS(&g_game_device));
		if (frame_for(index).depth < 0)
		{
			copy_depth(index, static_cast<ID3D12GraphicsCommandList *>(list));
			copy_motion(index, static_cast<ID3D12GraphicsCommandList *>(list));
		}
		LeaveCriticalSection(&g_lock);
	}
	return g_evaluate_feature(feature, token, inputs, count, list);
}

static uint32_t on_reflex_sleep(const sl::FrameToken &token)
{
	// Credit any time Reflex already waited. Leave its queue management,
	// settings and return value intact, including when the cap is disabled.
	const uint32_t result = g_reflex_sleep.load()(token);
	g_cap.pace(static_cast<uint32_t>(token), true, g_frequency.QuadPart);
	return result;
}

static void marked(uint32_t marker, const sl::FrameToken &token)
{
	const uint32_t index = static_cast<uint32_t>(token);
	if (marker == sl::MARKER_SIMULATION_START)
	{
		g_cap.pace(index, false, g_frequency.QuadPart);
		const uint64_t now = now_us();
		EnterCriticalSection(&g_lock);
		Frame &frame = frame_for(index);
		frame.mouse[0] = g_mouse_x.load(std::memory_order_relaxed);
		frame.mouse[1] = g_mouse_y.load(std::memory_order_relaxed);
		frame.game_took = g_game_took.load(std::memory_order_acquire);
		frame.taken = g_taken.load(std::memory_order_relaxed);
		frame.simulated_us = now;
		frame.has_mouse = true;
		LeaveCriticalSection(&g_lock);
	}
	else if (marker == sl::MARKER_PRESENT_START)
	{
		g_presenting.store(index, std::memory_order_relaxed);
		static uint64_t counted = 0;
		EnterCriticalSection(&g_lock);
		Scene &scene = g_scenes[index & 3];
		scene.index = index;
		scene.picture = g_hudless.tagged != counted ? g_hudless.copy : nullptr;
		counted = g_hudless.tagged;
		static uint64_t counted_layer = 0;
		scene.layer = g_ui.tagged != counted_layer ? g_ui.copy : nullptr;
		scene.bare = scene.layer != nullptr && scene.picture != nullptr && g_ui_bare_tag == g_ui.tagged;
		scene.sight = scene.bare ? sights::copy_with(g_ui.tagged) : nullptr;
		counted_layer = g_ui.tagged;
		LeaveCriticalSection(&g_lock);
	}
}

static uint32_t on_reflex_set_marker(uint32_t marker, const sl::FrameToken &token)
{
	marked(marker, token);
	return g_reflex_set_marker(marker, token);
}

static uint32_t on_pcl_set_marker(uint32_t marker, const sl::FrameToken &token)
{
	marked(marker, token);
	return g_pcl_set_marker(marker, token);
}

// The game hands over the frame without its HUD only while its DLSS frame
// generation is switched on. Frame generation itself is not wanted (the warp
// is of the frames the game draws): what the game asks for is passed on to
// Streamline as "off", and the game goes on tagging.
using DlssgSetOptions = uint32_t(const sl::ViewportHandle &, const sl::BaseStructure &);
static DlssgSetOptions *g_dlssg_set_options = nullptr;
static std::atomic<uint32_t> g_dlssg_asked{0};
// Frame generation under the warp (the menu's box): NVIDIA's frame generation left to run. 0: not (as above). 3: it
// runs and every picture it shows is warped, the ones it made too. (1 and 2 are tests, set in ReShade.ini only: 1
// warps nothing and counts what reaches the screen, 2 gives every picture of a frame the same aim.) The pictures it
// made of a frame are shown first and the game's own last; a made picture is taken as drawn that share of the way
// from the camera of the frame before to this frame's. It has the HUD in it and no depth of its own: it is turned
// and not moved, and its picture without the HUD is worked out (see APART_SOURCE).
static std::atomic<int> g_fg_test{0};
struct Generated
{
	std::atomic<uint64_t> first{0}, again{0}, gap_sum_us{0}, gap_most_us{0}, warped{0}, warped_real{0}, unhud{0}, unsure{0};
	std::atomic<uint32_t> first_thread{0}, again_thread{0};
};
static Generated g_fg;
// This present: the same frame of the game's as the present before (under frame generation: the game's own picture,
// after the one made for it). And whether the frame before this one was shown twice (frame generation is at work).
static bool g_present_again = false;
// How many pictures the frame before this one was shown as (1: no frame generation at work), and which of this
// frame's pictures this present is (0 the first). The pictures frame generation made come first, the game's own last.
static uint32_t g_fg_size = 1, g_fg_place = 0;
// How many of the game's frames in a row have been shown as the same number of pictures as the one before. Which
// picture of a frame's is the game's own is told by counting (it is the last), from the frame before's count: so it
// is only known while that count holds. Frame generation drops pictures when the card cannot keep up, and the count
// then changes from frame to frame.
static uint32_t g_fg_steady = 0;
// The time from one of the game's frames to the next, as they are presented (microseconds, smoothed). The pictures
// of a frame usually arrive together and the card shows them evenly apart: in experiment 3
// each picture frame generation made is aimed where the mouse pointed as long ago as it is shown before the game's
// own, so that the aims are as far apart as the pictures.
static uint64_t g_fg_frame_us = 0;
static std::atomic<uint32_t> g_fg_sizes[8];
// How many pictures to a frame are asked of frame generation in the experiment (2 to 6; 0: what the game asks), and
// the most frames it says it can make between two of the game's (0: not said yet).
static const int FG_MULT_MOST = 6;
static std::atomic<int> g_fg_mult{0};
static std::atomic<uint32_t> g_fg_most{0};
static std::atomic<bool> g_spaced{false};
// Actual number of generated pictures requested after the card's limit and
// Streamline fallback. Only one interpolated picture uses the 2x pair tracker.
static std::atomic<uint32_t> g_fg_requested{0};
static std::atomic<unsigned> g_swapchain_generation{0};

static void load_fg_timing()
{
	int timing = 0;
	g_spaced.store(reshade::get_config_value(nullptr, "FrameWarp", "FrameGenTiming", timing) && timing == 1);
}

// How much earlier than now the mouse is read for this present's picture (experiment 3).
static uint64_t fg_earlier_us()
{
	if (g_fg_test.load(std::memory_order_relaxed) != 3 || g_fg_size < 2 || g_fg_place + 1 >= g_fg_size)
		return 0;
	return g_fg_frame_us * (g_fg_size - 1 - g_fg_place) / g_fg_size;
}

// What frame generation says of itself, as the game asks it (sl::DLSSGState: from version 2 on, the most frames it
// can make between two of the game's is its fourth 32-bit number after the 64-bit one).
using DlssgGetState = uint32_t(const sl::ViewportHandle &, sl::BaseStructure &, const sl::BaseStructure *);
static DlssgGetState *g_dlssg_get_state = nullptr;

static uint32_t on_dlssg_get_state(const sl::ViewportHandle &viewport, sl::BaseStructure &state, const sl::BaseStructure *options)
{
	const uint32_t result = g_dlssg_get_state(viewport, state, options);
	if (result == 0 && state.version >= 2)
	{
		const uint32_t most = *reinterpret_cast<const uint32_t *>(reinterpret_cast<const char *>(&state) + sizeof(sl::BaseStructure) + 20);
		if (most < 16 && g_fg_most.exchange(most) != most)
			say("Frame Warp: frame generation says it can make at most %u frames between two of the game's (%ux)", most, most + 1);
	}
	return result;
}

static uint32_t on_dlssg_set_options(const sl::ViewportHandle &viewport, const sl::BaseStructure &options)
{
	// (sl::DLSSGOptions: its mode comes first, 0 off, 1 on, 2 auto.)
	uint32_t *const mode = reinterpret_cast<uint32_t *>(const_cast<char *>(reinterpret_cast<const char *>(&options)) + sizeof(sl::BaseStructure));
	const uint32_t asked = *mode;
	const bool news = g_dlssg_asked.exchange(asked) != asked;
	static std::atomic<int> passed{-1};
	const int test = g_fg_test.load(std::memory_order_relaxed);
	if (test != 0 && asked != 0)
	{
		// (Its count of frames to make between two of the game's comes after the mode.)
		uint32_t *const count = mode + 1;
		const uint32_t own = *count, most = g_fg_most.load();
		const int mult = g_fg_mult.load(std::memory_order_relaxed);
		uint32_t want = mult >= 2 ? static_cast<uint32_t>(mult - 1) : own;
		if (most != 0 && want > most)
			want = most;
		MEMORY_BASIC_INFORMATION where = {};
		if (want != own && (VirtualQuery(count, &where, sizeof(where)) == 0 || (where.Protect & (PAGE_READWRITE | PAGE_WRITECOPY | PAGE_EXECUTE_READWRITE)) == 0))
			want = own;
		static std::atomic<uint32_t> refused{0};
		if (want == refused.load())
			want = own;
		const int what = test * 100 + static_cast<int>(want);
		if (passed.exchange(what) != what || news)
			say("Frame Warp: experiment %d: the game's DLSS frame generation (mode %u, %u frames between two of its own) is passed on to Streamline "
				"asking for %u (%ux): frames are generated", test, asked, own, want, want + 1);
		if (want == own)
		{
			const uint32_t result = g_dlssg_set_options(viewport, options);
			g_fg_requested.store(result == 0 ? own : 0);
			return result;
		}
		*count = want;
		uint32_t result = g_dlssg_set_options(viewport, options);
		*count = own;
		if (result != 0)
		{
			say("Frame Warp: Streamline refused %u frames between two of the game's (result %u); the game's own %u is asked for instead", want, result, own);
			refused.store(want);
			result = g_dlssg_set_options(viewport, options);
			want = own;
		}
		g_fg_requested.store(result == 0 ? want : 0);
		return result;
	}
	g_fg_requested.store(0);
	if (passed.exchange(0) > 0)
		say("Frame Warp: the experiment with frame generation is over: passed on to Streamline as off again");
	if (asked == 0)
	{
		if (news)
			say("Frame Warp: the game switched its DLSS frame generation off; it no longer hands over the frame without the HUD");
		return g_dlssg_set_options(viewport, options);
	}
	MEMORY_BASIC_INFORMATION memory = {};
	if (VirtualQuery(mode, &memory, sizeof(memory)) == 0 || (memory.Protect & (PAGE_READWRITE | PAGE_WRITECOPY | PAGE_EXECUTE_READWRITE)) == 0)
	{
		if (news)
			say("Frame Warp: the game switched its DLSS frame generation on (mode %u) and that could not be passed on as off: frames are generated", asked);
		return g_dlssg_set_options(viewport, options);
	}
	if (news)
		say("Frame Warp: the game switched its DLSS frame generation on (mode %u); passed on to Streamline as off, no frames are generated", asked);
	*mode = 0;
	const uint32_t result = g_dlssg_set_options(viewport, options);
	*mode = asked;
	return result;
}

// What the game asks Streamline about its features, for the log (each answer once, and again when it changes).
using IsFeatureSupported = uint32_t(uint32_t, const void *);
using IsFeatureLoaded = uint32_t(uint32_t, bool &);
using SetFeatureLoaded = uint32_t(uint32_t, bool);
static IsFeatureSupported *g_is_feature_supported = nullptr;
static IsFeatureLoaded *g_is_feature_loaded = nullptr;
static SetFeatureLoaded *g_set_feature_loaded = nullptr;

static bool news_of(uint32_t feature, int what, uint32_t answer)
{
	static std::atomic<uint32_t> last[3][8];
	const uint32_t features[8] = {0, 1, 3, 4, 1000, 1001, 1002, 1003};
	for (int i = 0; i < 8; i++)
		if (features[i] == feature)
			return last[what][i].exchange(answer + 1) != answer + 1;
	return false;
}

static uint32_t on_is_feature_supported(uint32_t feature, const void *adapter)
{
	const uint32_t result = g_is_feature_supported(feature, adapter);
	if (news_of(feature, 0, result))
		say("Frame Warp: the game asked whether feature %u is supported: result %u (0 is yes)", feature, result);
	return result;
}

static uint32_t on_is_feature_loaded(uint32_t feature, bool &loaded)
{
	const uint32_t result = g_is_feature_loaded(feature, loaded);
	if (news_of(feature, 1, result * 2 + (loaded ? 1 : 0)))
		say("Frame Warp: the game asked whether feature %u is loaded: %s (result %u)", feature, loaded ? "yes" : "no", result);
	return result;
}

static uint32_t on_set_feature_loaded(uint32_t feature, bool loaded)
{
	const uint32_t result = g_set_feature_loaded(feature, loaded);
	if (news_of(feature, 2, result * 2 + (loaded ? 1 : 0)))
		say("Frame Warp: the game %s feature %u (result %u)", loaded ? "loaded" : "unloaded", feature, result);
	return result;
}

static uint32_t on_get_feature_function(uint32_t feature, const char *name, void *&function)
{
	const uint32_t result = g_get_feature_function(feature, name, function);
	if (name != nullptr && (feature == sl::FEATURE_DLSS_G || result != 0))
	{
		// (Each of a feature's functions once per answer.)
		static char said[32][48];
		static uint32_t said_result[32];
		static std::atomic<int> count{0};
		bool told = false;
		const int known = count.load();
		for (int i = 0; i < known && !told; i++)
			told = strncmp(said[i], name, 47) == 0 && said_result[i] == result;
		if (!told && known < 32)
		{
			strncpy_s(said[known], name, 47);
			said_result[known] = result;
			count.store(known + 1);
			say("Frame Warp: the game asked for function %s of feature %u: result %u (0 is given, 31 is feature missing)", name, feature, result);
		}
	}
	if (result != 0 || name == nullptr || function == nullptr)
		return result;
	if (feature == sl::FEATURE_REFLEX && strcmp(name, "slReflexSleep") == 0)
	{
		if (function != reinterpret_cast<void *>(&on_reflex_sleep))
			g_reflex_sleep.store(reinterpret_cast<ReflexSleep *>(function));
		function = reinterpret_cast<void *>(&on_reflex_sleep);
		return result;
	}
	if (feature == sl::FEATURE_DLSS_G && strcmp(name, "slDLSSGGetState") == 0)
	{
		if (function != reinterpret_cast<void *>(&on_dlssg_get_state))
			g_dlssg_get_state = reinterpret_cast<DlssgGetState *>(function);
		function = reinterpret_cast<void *>(&on_dlssg_get_state);
		return result;
	}
	if (feature == sl::FEATURE_DLSS_G && strcmp(name, "slDLSSGSetOptions") == 0)
	{
		if (function != reinterpret_cast<void *>(&on_dlssg_set_options))
			g_dlssg_set_options = reinterpret_cast<DlssgSetOptions *>(function);
		function = reinterpret_cast<void *>(&on_dlssg_set_options);
		return result;
	}
	const struct
	{
		const char *name;
		SetMarker **real;
		SetMarker *ours;
	} wrapped[] = {{"slReflexSetMarker", &g_reflex_set_marker, &on_reflex_set_marker}, {"slPCLSetMarker", &g_pcl_set_marker, &on_pcl_set_marker}};
	for (const auto &one : wrapped)
	{
		if (strcmp(name, one.name) != 0)
			continue;
		if (function != reinterpret_cast<void *>(one.ours))
			*one.real = reinterpret_cast<SetMarker *>(function);
		function = reinterpret_cast<void *>(one.ours);
	}
	return result;
}

static UINT WINAPI on_get_raw_input_data(HRAWINPUT input, UINT command, LPVOID data, PUINT size, UINT header_size)
{
	// A report of ours, passed on to the game under a made-up handle.
	if ((reinterpret_cast<uintptr_t>(input) & MADE_UP_MASK) == MADE_UP)
	{
		const uint64_t report = reinterpret_cast<uintptr_t>(input) & ~MADE_UP_MASK, newest = g_arrived_count.load(std::memory_order_acquire);
		const UINT whole = command == RID_HEADER ? sizeof(RAWINPUTHEADER) : sizeof(RAWINPUTHEADER) + sizeof(RAWMOUSE);
		if (report == 0 || report > newest || newest - report >= ARRIVED - 2 || size == nullptr || header_size != sizeof(RAWINPUTHEADER) ||
			(command != RID_INPUT && command != RID_HEADER))
		{
			SetLastError(ERROR_INVALID_HANDLE);
			return static_cast<UINT>(-1);
		}
		if (data == nullptr)
		{
			*size = whole;
			return 0;
		}
		if (*size < whole)
		{
			*size = whole;
			SetLastError(ERROR_INSUFFICIENT_BUFFER);
			return static_cast<UINT>(-1);
		}
		const Arrived &one = g_arrived[report % ARRIVED];
		memcpy(data, &one, whole);
		if (command == RID_INPUT && report > g_game_took.load(std::memory_order_relaxed))
		{
			if ((one.mouse.usFlags & MOUSE_MOVE_ABSOLUTE) == 0)
			{
				g_mouse_x.fetch_add(one.mouse.lLastX, std::memory_order_relaxed);
				g_mouse_y.fetch_add(one.mouse.lLastY, std::memory_order_relaxed);
			}
			took(report);
		}
		return whole;
	}
	const UINT result = g_get_raw_input_data(input, command, data, size, header_size);
	if (command == RID_INPUT && data != nullptr && result != static_cast<UINT>(-1) && result >= sizeof(RAWINPUTHEADER) + sizeof(RAWMOUSE))
	{
		const RAWINPUT *raw = static_cast<const RAWINPUT *>(data);
		if (raw->header.dwType == RIM_TYPEMOUSE && (raw->data.mouse.usFlags & MOUSE_MOVE_ABSOLUTE) == 0)
		{
			g_mouse_x.fetch_add(raw->data.mouse.lLastX, std::memory_order_relaxed);
			g_mouse_y.fetch_add(raw->data.mouse.lLastY, std::memory_order_relaxed);
		}
	}
	return result;
}

// Another module in the game that reads the game's raw input for itself (Cyber Engine Tweaks does, for its keys):
// it meets the made-up handles too, and the system knows nothing of them. It is given the kept report, and is not
// counted as the game reading it.
static GetRawInputDataFn *g_others_get_raw_input_data = nullptr;
static UINT WINAPI on_others_get_raw_input_data(HRAWINPUT input, UINT command, LPVOID data, PUINT size, UINT header_size)
{
	if ((reinterpret_cast<uintptr_t>(input) & MADE_UP_MASK) != MADE_UP)
		return g_others_get_raw_input_data(input, command, data, size, header_size);
	const uint64_t report = reinterpret_cast<uintptr_t>(input) & ~MADE_UP_MASK, newest = g_arrived_count.load(std::memory_order_acquire);
	const UINT whole = command == RID_HEADER ? sizeof(RAWINPUTHEADER) : sizeof(RAWINPUTHEADER) + sizeof(RAWMOUSE);
	if (report == 0 || report > newest || newest - report >= ARRIVED - 2 || size == nullptr || header_size != sizeof(RAWINPUTHEADER) ||
		(command != RID_INPUT && command != RID_HEADER))
	{
		SetLastError(ERROR_INVALID_HANDLE);
		return static_cast<UINT>(-1);
	}
	if (data == nullptr)
	{
		*size = whole;
		return 0;
	}
	if (*size < whole)
	{
		*size = whole;
		SetLastError(ERROR_INSUFFICIENT_BUFFER);
		return static_cast<UINT>(-1);
	}
	memcpy(data, &g_arrived[report % ARRIVED], whole);
	return whole;
}

// --- Import table entries ----------------------------------------------------

// Points `module`'s import of `name` from `dll` at `ours` (null: at nothing
// new); what it pointed at before, or null if there is no such import.
static void *redirect(HMODULE module, const char *dll, const char *name, void *ours)
{
	const auto base = reinterpret_cast<uint8_t *>(module);
	const auto dos = reinterpret_cast<const IMAGE_DOS_HEADER *>(base);
	if (dos->e_magic != IMAGE_DOS_SIGNATURE)
		return nullptr;
	const auto nt = reinterpret_cast<const IMAGE_NT_HEADERS *>(base + dos->e_lfanew);
	const IMAGE_DATA_DIRECTORY &directory = nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_IMPORT];
	if (directory.VirtualAddress == 0)
		return nullptr;
	for (auto imports = reinterpret_cast<const IMAGE_IMPORT_DESCRIPTOR *>(base + directory.VirtualAddress); imports->Name != 0; imports++)
	{
		if (_stricmp(reinterpret_cast<const char *>(base + imports->Name), dll) != 0 || imports->OriginalFirstThunk == 0)
			continue;
		auto names = reinterpret_cast<const IMAGE_THUNK_DATA *>(base + imports->OriginalFirstThunk);
		auto slots = reinterpret_cast<IMAGE_THUNK_DATA *>(base + imports->FirstThunk);
		for (; names->u1.AddressOfData != 0; names++, slots++)
		{
			if (IMAGE_SNAP_BY_ORDINAL(names->u1.Ordinal))
				continue;
			const auto by_name = reinterpret_cast<const IMAGE_IMPORT_BY_NAME *>(base + names->u1.AddressOfData);
			if (strcmp(by_name->Name, name) != 0)
				continue;
			void *before = reinterpret_cast<void *>(slots->u1.Function);
			if (ours == nullptr)
				return before;
			DWORD protection = 0;
			if (!VirtualProtect(&slots->u1.Function, sizeof(void *), PAGE_READWRITE, &protection))
				return nullptr;
			slots->u1.Function = reinterpret_cast<ULONG_PTR>(ours);
			VirtualProtect(&slots->u1.Function, sizeof(void *), protection, &protection);
			return before;
		}
	}
	return nullptr;
}

static bool g_redirected = false;

static void redirect_all()
{
	if (g_redirected)
		return;
	g_redirected = true;
	const HMODULE game = GetModuleHandleW(nullptr);
	const struct
	{
		const char *dll, *name;
		void **real;
		void *ours;
	} imports[] = {
		{"sl.interposer.dll", "slSetConstants", reinterpret_cast<void **>(&g_set_constants), reinterpret_cast<void *>(&on_set_constants)},
		{"sl.interposer.dll", "slSetTag", reinterpret_cast<void **>(&g_set_tag), reinterpret_cast<void *>(&on_set_tag)},
		{"sl.interposer.dll", "slEvaluateFeature", reinterpret_cast<void **>(&g_evaluate_feature), reinterpret_cast<void *>(&on_evaluate_feature)},
		{"sl.interposer.dll", "slGetFeatureFunction", reinterpret_cast<void **>(&g_get_feature_function), reinterpret_cast<void *>(&on_get_feature_function)},
		{"sl.interposer.dll", "slIsFeatureSupported", reinterpret_cast<void **>(&g_is_feature_supported), reinterpret_cast<void *>(&on_is_feature_supported)},
		{"sl.interposer.dll", "slIsFeatureLoaded", reinterpret_cast<void **>(&g_is_feature_loaded), reinterpret_cast<void *>(&on_is_feature_loaded)},
		{"sl.interposer.dll", "slSetFeatureLoaded", reinterpret_cast<void **>(&g_set_feature_loaded), reinterpret_cast<void *>(&on_set_feature_loaded)},
		{"USER32.dll", "GetRawInputData", reinterpret_cast<void **>(&g_get_raw_input_data), reinterpret_cast<void *>(&on_get_raw_input_data)},
		{"USER32.dll", "RegisterRawInputDevices", reinterpret_cast<void **>(&g_register_raw_input_devices),
			reinterpret_cast<void *>(&on_register_raw_input_devices)},
	};
	char found[512] = "", missing[512] = "";
	for (const auto &import : imports)
	{
		// (The real function is known before the entry points at ours: another thread may be calling.)
		void *before = redirect(game, import.dll, import.name, nullptr);
		if (before != nullptr)
		{
			*import.real = before;
			redirect(game, import.dll, import.name, import.ours);
		}
		char *list = before != nullptr ? found : missing;
		strcat_s(list, 512, list[0] != 0 ? ", " : "");
		strcat_s(list, 512, import.name);
	}
	say("Frame Warp: the game's calls now pass through the add-on: %s%s%s", found[0] != 0 ? found : "none",
		missing[0] != 0 ? "; not imported by the game (no warp without them): " : "", missing);
	// (For the record only: the game's reads of an Xbox pad.)
	for (const char *dll : {"xinput9_1_0.dll", "xinput1_4.dll", "xinput1_3.dll"})
	{
		void *before = g_xinput_get_state == nullptr ? redirect(game, dll, "XInputGetState", nullptr) : nullptr;
		if (before != nullptr)
		{
			g_xinput_get_state = reinterpret_cast<XInputGetStateFn *>(before);
			redirect(game, dll, "XInputGetState", reinterpret_cast<void *>(&on_xinput_get_state));
			say("Frame Warp: the game's reads of an Xbox pad pass through the add-on too (%s), for the record", dll);
		}
	}
	if (const HMODULE tweaks = GetModuleHandleW(L"cyber_engine_tweaks.asi"))
	{
		void *before = redirect(tweaks, "USER32.dll", "GetRawInputData", nullptr);
		if (before != nullptr)
		{
			g_others_get_raw_input_data = reinterpret_cast<GetRawInputDataFn *>(before);
			redirect(tweaks, "USER32.dll", "GetRawInputData", reinterpret_cast<void *>(&on_others_get_raw_input_data));
			say("Frame Warp: Cyber Engine Tweaks reads the mouse's reports too: it is given the add-on's as well");
		}
	}
}

// --- The warp, at the present --------------------------------------------------

// Clean fast turns (see g_clean). How much of a turn of `by` past the drawn camera is shown, on one axis: up to `most`,
// the last half of it ever more slowly. A frame drawn ahead by `lead` may be turned back by that much more: when the
// mouse stops, the view stops with it.
static double held_turn(double by, double lead, double most)
{
	const double knee = most * 0.5 + (by * lead < 0 ? std::fabs(lead) : 0.0), size = std::fabs(by);
	return size <= knee ? by : std::copysign(knee + most * 0.5 * std::tanh((size - knee) / (most * 0.5)), by);
}
// One warp's own things: there are four, used in turn.
struct Own
{
	views::Pose profile = {};
	ComPtr<ID3D12CommandAllocator> allocator;
	uint64_t sent = 0;
	// The two cameras as NVIDIA's runtime reads them when the card runs the
	// warp (Latewarp.MatrixBuffer), and what it takes to write them once more
	// at that moment, with the mouse as it is then. (Under g_late_lock.)
	ComPtr<ID3D12Resource> buffer;
	float *map = nullptr;
	Axes axes = {};
	float view_to_clip[16] = {};
	double per_count[2] = {};
	int64_t base[2] = {};
	// The camera the picture was drawn with, if that is not `axes` (a picture frame generation made: see g_fg_test),
	// and how much earlier than now the mouse is read for it.
	Axes rendered = {};
	uint64_t earlier_us = 0, floor_us = 0;
	// The aimed camera's projection (wider than the drawn one's when the view is zoomed out), and whether the
	// picture is a frozen one: its camera may then stand any distance from where it was drawn.
	float clip_aimed[16] = {};
	bool any_distance = false;
	// The report the game drew the frame from.
	uint64_t took = 0;
	bool again = false, again_mouse = false, moving = false;
	// The stick: whether it is read again when the card gets to the warp; the sum in the frame's camera; what it
	// had turned by at the present; and the time the picture's camera is of.
	bool stick = false;
	double stick_base[2] = {}, stick_was[2] = {};
	uint64_t stick_floor_us = 0;
	uint64_t handed_us = 0, aimed_us = 0;
	// When the game handed over the camera of the frame (0: not known, or not a frame of the game's own).
	uint64_t camera_us = 0;
	// The turn as it was at the present, and when its frame was simulated.
	double turn[2] = {};
	uint64_t simulated_us = 0;
	// Movement in the warp: which camera handed over the frame was drawn with, and where that one stands.
	bool place = false;
	uint64_t handed = 0;
	double pos[3] = {};
	// How far ahead of the game's own camera the frame was drawn.
	double lead[2] = {};
	// Clean fast turns: how far the picture may be moved (in radians; 0: any distance).
	double clean = 0;
	// One of the add-on's own frames between the game's (not counted with the warps of the game's frames).
	bool extra = false;
	// The three pictures of the pass that works out the HUD's cover, as the card is shown them.
	ComPtr<ID3D12DescriptorHeap> views;
};
static Own g_own[4];
static uint64_t g_warps = 0;
// NVIDIA's own plugin has the card wait, right before the warp, on a fence
// that is signalled once the newest camera is in the buffer. So here: the
// card waits at a gate before each warp, and the thread that watches the
// card writes the buffer again and opens the gate the moment the card gets
// there. A gate that is not opened in a quarter of a second is opened anyway.
static CRITICAL_SECTION g_late_lock;
static ComPtr<ID3D12Fence> g_gate;
static uint64_t g_gates = 0, g_gate_at_us[64] = {};
static std::atomic<uint64_t> g_late_count{0}, g_late_sum_us{0}, g_gates_forced{0};
static ComPtr<ID3D12GraphicsCommandList> g_list;
// The list above as the card's queue takes it: what ReShade's wrapper holds.
static ID3D12CommandList *g_list_inside = nullptr;
static thread_local bool t_making_list = false;
static ComPtr<ID3D12Device> g_list_device;
static ComPtr<ID3D12Fence> g_fence;
static uint64_t g_sent = 0;
static HANDLE g_done = nullptr;

static ComPtr<ID3D12Resource> g_colour, g_output;
static uint64_t g_picture_like[3] = {};
static Latewarp g_warp;
static int g_failures = 0;
static bool g_said_format = false, g_said_first = false;

// Since the last line in the log.
struct Stats
{
	uint64_t warped = 0, still = 0, off = 0, untold = 0, no_camera = 0, no_depth = 0, cut = 0, failed = 0, fresh = 0, fresh_reports = 0, hud = 0;
	uint64_t walked = 0, masked = 0, led = 0;
	double lead_sum = 0;
	double angle_sum = 0, angle_most = 0, age_sum_ms = 0, walk_sum = 0, walk_most = 0;
};
static Stats g_stats;
static uint64_t g_last_line_us = 0, g_last_presents = 0;

// How long after a warp was aimed (the mouse read, the list handed to the
// queue) the card had finished it: a thread waits on the fence for each.
static std::atomic<uint64_t> g_sent_known{0}, g_sent_at_us[64];
// For the counter on screen: of each present, when the game began to simulate
// its frame (0: not known) and whether it was warped. From those and the time
// the card was done: how old the mouse in the picture is when the card has
// finished it, as the game made it and as shown.
static std::atomic<uint64_t> g_sent_simulated_us[64], g_sent_gate[64];
// What each signal on the fence marks: 0 a frame as the game made it, 1 the
// card about to run a warp (it waits at the gate), 2 a warp done. And whose.
static std::atomic<uint8_t> g_sent_kind[64], g_sent_slot[64];
static std::atomic<float> g_osd_game_ms{0}, g_osd_warp_ms{0};
// Indexed by the final fence signal for a picture. The GPU gate may replace
// the initial mouse selection right up until it releases the warp.
static std::atomic<uint64_t> g_completed_us[64]{}, g_warp_report[64]{};
static std::atomic<pc_latency::Reading> g_latency{};
static std::atomic<uint64_t> g_latency_at{0};
static std::atomic<bool> g_latency_reset{true};

static pc_latency::Reading latency_now()
{
	const uint64_t stamp = g_latency_at.load();
	return stamp && now_us() - stamp < 1500000 ? g_latency.load() : pc_latency::Reading{};
}
static std::atomic<bool> g_osd_trusted{false};
// The frame being presented: without its HUD, and the HUD (null: the game did not hand them over).
static ComPtr<ID3D12Resource> g_present_hudless, g_present_ui;
static ID3D12Resource *g_present_held[2] = {};
static uint32_t g_present_held_state[2] = {};
static bool g_said_hud = false, g_said_no_hud = false;
static bool g_signalled = false;

// The HUD's cover, worked out. (This step is the add-on's, not NVIDIA's.)
// NVIDIA's runtime leaves the HUD where it is given three pictures: the frame
// with the HUD, the frame without it, and how much the HUD covers each pixel.
// This game hands over the second only. The third is worked out from the
// other two, per pixel: the least cover a HUD must have to turn the frame
// without it into the frame with it (0 where the two are the same).
static const char COVER_SOURCE[] =
	"Texture2D<float4> shown : register(t0);\n"
	"Texture2D<float4> scene : register(t1);\n"
	"RWTexture2D<float4> cover : register(u0);\n"
	"[numthreads(8, 8, 1)]\n"
	"void main(uint3 id : SV_DispatchThreadID)\n"
	"{\n"
	"	float3 b = saturate(shown[id.xy].rgb), h = saturate(scene[id.xy].rgb);\n"
	"	float3 lit = (b - h) / max(1.0 - h, 1.0 / 255.0);\n"
	"	float3 dimmed = (h - b) / max(h, 1.0 / 255.0);\n"
	"	float3 each = max(lit, dimmed);\n"
	"	float3 apart = abs(b - h);\n"
	"	float gap = max(apart.r, max(apart.g, apart.b));\n"
	"	float a = saturate(max(each.r, max(each.g, each.b))) * smoothstep(1.5 / 255.0, 4.0 / 255.0, gap);\n"
	"	cover[id.xy] = float4(0.0, 0.0, 0.0, a);\n"
	"}\n";
// What the camera holds: the gun and the arms. (Filling the mask is the
// add-on's; the mask is NVIDIA's: Latewarp.NoWarpMask, a pixel marked in it
// is left where it is.) The game hands over no such mask. What the camera
// holds is drawn nearer than the rest of the world, so the mask is filled
// from the frame's depth: everything nearer than a distance that is set per
// game, in metres, in framewarp-gun.txt next to the add-on (default 0.75, 0 disables).
//
// A long gun's barrel reaches further than that, where a wall or a table can be as near. There (up to `reach`, the
// file's second number) the game's motion vectors tell them apart: what is held stays where it is on the screen while
// the view turns, and what stands in the world goes the way the camera says a thing at that distance goes. (Against
// the camera's turn alone as well as with its step: the inside of a car goes with the car, but turns with the view.)
// While the view stands still they look alike: then what was found before is kept. It is kept for a pixel, with its
// distance, and looked up where that pixel was in the frame before.
static const char MASK_SOURCE[] =
	"Texture2D<float> depth : register(t0);\n"
	"Texture2D<float2> motion : register(t1);\n"
	"Texture2D<float2> before : register(t2);\n"
	"RWTexture2D<float2> found : register(u0);\n"
	"cbuffer how : register(b0) { row_major float4x4 to_before; float2 size; float2 scale; float a; float b; float nearest; float reach; uint known; };\n"
	// How far a point of the picture has come since the frame before, in pixels, if it stands still in the world.
	"float2 went(float2 ndc, float d)\n"
	"{\n"
	"	float4 was = mul(float4(ndc, d, 1.0), to_before);\n"
	"	return was.w > 1e-6 ? (was.xy / was.w - ndc) * float2(0.5, -0.5) * size : 1e5;\n"
	"}\n"
	"[numthreads(8, 8, 1)]\n"
	"void main(uint3 id : SV_DispatchThreadID)\n"
	"{\n"
	"	float d = depth[id.xy];\n"
	"	float z = d != a ? b / (d - a) : -1.0;\n"
	"	float stay = 0.0;\n"
	"	if (z > 0.0 && z < reach && all(float2(id.xy) < size))\n"
	"	{\n"
	"		float2 ndc = (float2(id.xy) + 0.5) / size * float2(2.0, -2.0) + float2(-1.0, 1.0);\n"
	"		float2 by = motion[id.xy] * scale;\n"
	"		float stays = length(by);\n"
	"		float goes = min(length(by - went(ndc, d)), length(by - went(ndc, a)));\n"
	"		int2 from = int2(floor(float2(id.xy) + 0.5 + (known == 2 ? by : 0.0)));\n"
	"		float2 last = known != 0 && all(from >= 0) && all(from < int2(size)) ? before[from] : 0.0;\n"
	"		if (abs(last.y - z) < 0.15 * z) stay = last.x;\n"
	"		if (goes > 1.0 && stays < 0.5 * goes) stay = 1.0;\n"
	"		else if (stays > 1.0 && goes < 0.5 * stays) stay = 0.0;\n"
	"	}\n"
	"	found[id.xy] = float2(z > 0.0 && z < nearest ? 1.0 : stay, z);\n"
	"}\n";
// The mask itself, from what that step found. (Asked for on 2026-12-25: a ghost of the gun beside the gun in a turn.)
// A few pixels wider than the gun: the frame is drawn at a part of the screen's size, and the soft rim that is made of
// the gun's edge reaches past the pixels its depth has. Left out of the mask, that rim went with the scene and stood
// beside the gun as a line of its colour. And where the gun is in this picture: one that frame generation made is of a
// moment before its frame's (by `behind` of a frame), and the gun, which sways in a turn, was somewhere else then.
static const char SPREAD_SOURCE[] =
	"Texture2D<float2> found : register(t0);\n"
	"Texture2D<float2> motion : register(t1);\n"
	"RWTexture2D<float> mask : register(u0);\n"
	"cbuffer how : register(b0) { float2 size; float2 scale; float behind; int wider; };\n"
	"static const int2 ways[8] = {int2(1, 0), int2(-1, 0), int2(0, 1), int2(0, -1), int2(1, 1), int2(-1, 1), int2(1, -1), int2(-1, -1)};\n"
	"bool held(int2 p) { return all(p >= 0) && all(p < int2(size)) && found[p].x > 0.5; }\n"
	"[numthreads(8, 8, 1)]\n"
	"void main(uint3 id : SV_DispatchThreadID)\n"
	"{\n"
	"	int2 p = id.xy;\n"
	"	if (behind != 0.0)\n"
	"	{\n"
	// (How far the gun has come since the frame before: as the nearest of its pixels says.)
	"		int2 near = p;\n"
	"		bool any_held = held(p);\n"
	"		[loop] for (int out_by = 2; out_by <= 64 && !any_held; out_by *= 2)\n"
	"			[loop] for (int k = 0; k < 8 && !any_held; k++)\n"
	"			{\n"
	"				near = p + ways[k] * out_by;\n"
	"				any_held = held(near);\n"
	"			}\n"
	"		if (any_held) p -= int2(round(clamp(motion[near] * scale * behind, -64.0, 64.0)));\n"
	"	}\n"
	"	bool stays = false;\n"
	"	[loop] for (int y = -wider; y <= wider && !stays; y++)\n"
	"		[loop] for (int x = -wider; x <= wider && !stays; x++)\n"
	"			stays = x * x + y * y <= wider * wider && held(p + int2(x, y));\n"
	"	mask[id.xy] = stays ? 1.0 : 0.0;\n"
	"}\n";
struct SpreadTold
{
	float size[2], scale[2], behind;
	int32_t wider;
};
// What that step is told, as its shader has it.
struct MaskTold
{
	float to_before[16], size[2], scale[2], a, b, nearest, reach;
	uint32_t known;
};
// The HUD on a picture frame generation made. (These two steps are the add-on's, not NVIDIA's.) Such a picture has
// the HUD in it and the game hands over none without. What the HUD added to the game's last frame (that frame with
// the HUD less that frame without it) is kept, and taken off the made picture: that is its picture without the HUD,
// as near as it can be had. NVIDIA's runtime is then given the same three pictures as for a frame of the game's.
static const char APART_SOURCE[] =
	"Texture2D<float4> shown : register(t0);\n"
	"Texture2D<float4> scene : register(t1);\n"
	"RWTexture2D<float4> apart : register(u0);\n"
	"[numthreads(8, 8, 1)]\n"
	"void main(uint3 id : SV_DispatchThreadID)\n"
	"{\n"
	"	float3 d = shown[id.xy].rgb - scene[id.xy].rgb;\n"
	"	float gap = max(abs(d.r), max(abs(d.g), abs(d.b)));\n"
	"	apart[id.xy] = float4(d * smoothstep(1.5 / 255.0, 4.0 / 255.0, gap), 1.0);\n"
	"}\n";
static const char UNHUD_SOURCE[] =
	"Texture2D<float4> made : register(t0);\n"
	"Texture2D<float4> apart : register(t1);\n"
	"RWTexture2D<float4> scene : register(u0);\n"
	"[numthreads(8, 8, 1)]\n"
	"void main(uint3 id : SV_DispatchThreadID)\n"
	"{\n"
	"	scene[id.xy] = float4(max(made[id.xy].rgb - apart[id.xy].rgb, 0.0), 1.0);\n"
	"}\n";
// Where the game's own cover of the HUD is had (Cyberpunk 2077), nothing is taken off the made picture: what the HUD
// added to one frame is not what it adds to the next (the minimap turns with the player), and what was left of it in
// the picture "without the HUD" was dragged along by the warp, as a ghost of the map beside the map. Under the HUD
// the picture without it is the game's own frame's, which has no HUD in it at all; everywhere else it is the made
// picture itself. (For the game's own picture of a frame this is that frame without its HUD, exactly: so no picture
// has to be told from another for it.) Where the HUD covers next to nothing it still adds light (the glow around
// its parts, which has no cover at all): there, what the HUD added to the game's frame is taken off the made
// picture. That glow is soft, so it comes off cleanly; left in, it moved with the camera on every made picture and
// stood still on the game's own. This step too is the add-on's, not NVIDIA's.
static const char SWAP_SOURCE[] =
	"Texture2D<float4> made : register(t0);\n"
	"Texture2D<float4> scene : register(t1);\n"
	"Texture2D<float4> layer : register(t2);\n"
	"RWTexture2D<float4> under : register(u0);\n"
	"[numthreads(8, 8, 1)]\n"
	"void main(uint3 id : SV_DispatchThreadID)\n"
	"{\n"
	"	float4 with = layer[id.xy];\n"
	"	float3 without = scene[id.xy].rgb;\n"
	"	float3 off = max(made[id.xy].rgb - (with.rgb - without), 0.0);\n"
	"	under[id.xy] = float4(lerp(off, without, saturate(with.a * 16.0)), 1.0);\n"
	"}\n";
// HDR10: DLSS-G presents a complete picture, without a separate interpolated
// HUD-free texture. Supply the game's clean PQ scene under the UI and keep
// interpolated scenery elsewhere. This is the input to the warp, not its
// output. Latewarp gets the full fractional alpha separately on every frame.
static const char PQ_SCENE_SOURCE[] =
	"Texture2D<float4> made : register(t0);\n"
	"Texture2D<float4> scene : register(t1);\n"
	"Texture2D<float4> layer : register(t2);\n"
	"RWTexture2D<float4> under : register(u0);\n"
	"[numthreads(8, 8, 1)]\n"
	"void main(uint3 id : SV_DispatchThreadID)\n"
	"{\n"
	"	float3 rgb = layer[id.xy].a > 0.0 ? scene[id.xy].rgb : made[id.xy].rgb;\n"
	"	under[id.xy] = float4(rgb, 1.0);\n"
	"}\n";
// The HUD laid on a picture that has none in it (see "The HUD, laid on last").
static const char LAST_SOURCE[] =
	"Texture2D<float4> picture : register(t0);\n"
	"Texture2D<float4> layer : register(t1);\n"
	"Texture2D<float4> scene : register(t2);\n"
	"RWTexture2D<float4> shown : register(u0);\n"
	"[numthreads(8, 8, 1)]\n"
	"void main(uint3 id : SV_DispatchThreadID)\n"
	"{\n"
	"	float4 with = layer[id.xy];\n"
	"	shown[id.xy] = float4(saturate(with.rgb + (1.0 - with.a) * (picture[id.xy].rgb - scene[id.xy].rgb)), 1.0);\n"
	"}\n";
// The same, with the markers that belong to a place in the world (the quest's, a vehicle's: see markers.h) taken off
// where the game drew them and laid where their place is in the picture as it was warped. The game draws them where its
// own camera sees that place: left there, they slide over the scene by all the frame was drawn ahead and warped by.
// Each is known by the boxes around its icon and its texts, in the picture the HUD was drawn for. Where its place is now
// is worked out from the cameras the card ran the warp with (as late as the warp's own aim), and it is moved by whole
// pixels, as the game does, so its texts stay sharp.
static const char MARKS_SOURCE[] =
	"Texture2D<float4> picture : register(t0);\n"
	"Texture2D<float4> layer : register(t1);\n"
	"Texture2D<float4> scene : register(t2);\n"
	"RWTexture2D<float4> shown : register(u0);\n"
	"cbuffer cameras : register(b0) { row_major float4x4 to_drawn; row_major float4x4 from_drawn; };\n"
	"cbuffer marks : register(b1) { float2 size; uint count; uint unused; float4 boxes[64]; float4 clips[64]; float4 at[64]; };\n"
	"groupshared int2 by[64];\n"
	"groupshared uint touched[2];\n"
	"bool inside(int2 p, float4 box) { return all(p >= int2(box.xy)) && all(p < int2(box.zw)); }\n"
	"bool touches(int2 tile, float4 box) { return all(tile + 8 > int2(box.xy)) && all(tile < int2(box.zw)); }\n"
	"[numthreads(8, 8, 1)]\n"
	"void main(uint3 id : SV_DispatchThreadID, uint3 group : SV_GroupID, uint i : SV_GroupIndex)\n"
	"{\n"
	"	if (i < 2) touched[i] = 0;\n"
	"	GroupMemoryBarrierWithGroupSync();\n"
	// (Each of the group's 64 looks at one box: how far it is moved, and whether it has to do with these 64 pixels.)
	"	if (i < count)\n"
	"	{\n"
	"		float4 now = mul(clips[i], from_drawn);\n"
	"		float2 place = now.w > 1e-4 ? (float2(now.x, -now.y) / now.w + 1.0) * 0.5 * size : -1e5;\n"
	"		by[i] = int2(round(clamp(place - at[i].xy, -1e5, 1e5)));\n"
	"		int2 tile = group.xy * 8;\n"
	"		if (touches(tile, boxes[i]) || touches(tile - by[i], boxes[i]))\n"
	"			InterlockedOr(touched[i >> 5], 1u << (i & 31));\n"
	"	}\n"
	"	GroupMemoryBarrierWithGroupSync();\n"
	"	int2 p = id.xy;\n"
	"	uint2 left = uint2(touched[0], touched[1]);\n"
	"	float3 under = picture[p].rgb;\n"
	"	bool lifted = false;\n"
	"	uint word, k;\n"
	"	[loop] for (word = 0; word < 2; word++)\n"
	"		[loop] for (uint bits = left[word]; bits != 0; bits &= bits - 1)\n"
	"			lifted = lifted || inside(p, boxes[word * 32 + firstbitlow(bits)]);\n"
	"	float4 with = layer[p];\n"
	"	float3 rgb = lifted ? under : with.rgb + (1.0 - with.a) * (under - scene[p].rgb);\n"
	// (A marker's boxes are next to each other, and are moved alike: it is laid once where they overlap.)
	"	float laid = 0;\n"
	"	[loop] for (word = 0; word < 2; word++)\n"
	"		[loop] for (uint bits = left[word]; bits != 0; bits &= bits - 1)\n"
	"		{\n"
	"			k = word * 32 + firstbitlow(bits);\n"
	"			int2 q = p - by[k];\n"
	"			if (at[k].z == laid || !inside(q, boxes[k]) || any(q < 0) || any(q >= int2(size))) continue;\n"
	"			laid = at[k].z;\n"
	"			with = layer[q];\n"
	"			rgb = with.rgb + (1.0 - with.a) * (rgb - scene[q].rgb);\n"
	"		}\n"
	"	shown[p] = float4(saturate(rgb), 1.0);\n"
	"}\n";
// What glows on the gun laid on a picture that has none of it (see sights.h): the light a shown colour stands for is
// looked up in the game's measured tone curve, what glows is laid on it as the game blends it, and the shown colour
// changes by what that makes of it. Where nothing glows the picture stays as it is, to the bit.
static const char SIGHT_SOURCE[] =
	"Texture2D<float4> picture : register(t0);\n"
	"Texture2D<float4> glow : register(t1);\n"
	"RWTexture2D<float4> shown : register(u0);\n"
	"cbuffer curve : register(b1) { float4 at[33]; };\n"
	"float3 shows(float3 light)\n"
	"{\n"
	"	float3 k = clamp((log2(max(light, 1e-6)) + 10.0) * 2.0, 0.0, 31.999);\n"
	"	int3 i = int3(k);\n"
	"	float3 low = float3(at[i.x].x, at[i.y].y, at[i.z].z), high = float3(at[i.x + 1].x, at[i.y + 1].y, at[i.z + 1].z);\n"
	"	return lerp(low, high, k - i);\n"
	"}\n"
	"[numthreads(8, 8, 1)]\n"
	"void main(uint3 id : SV_DispatchThreadID)\n"
	"{\n"
	"	float4 under = picture[id.xy], over = glow[id.xy];\n"
	"	over = float4(max(over.rgb, 0.0), saturate(over.a));\n"
	"	if (any(over > 0.0))\n"
	"	{\n"
	"		float3 k = 0.0;\n"
	"		[loop] for (int i = 0; i < 32; i++)\n"
	"		{\n"
	"			float3 low = at[i].rgb, high = at[i + 1].rgb;\n"
	"			k = under.rgb >= low && high > low ? i + saturate((under.rgb - low) / max(high - low, 1e-6)) : k;\n"
	"		}\n"
	"		float3 light = exp2(k * 0.5 - 10.0);\n"
	"		under.rgb = saturate(under.rgb + shows(light * (1.0 - over.a) + over.rgb) - shows(light));\n"
	"	}\n"
	"	shown[id.xy] = float4(under.rgb, 1.0);\n"
	"}\n";
// A smear over the edge the warp had to make up. (The add-on's own, not NVIDIA's; asked for on 2026-12-12 to hide
// that edge better. Off at 0 in the menu.) When the picture is turned, the strip that comes into view at the
// screen's edge was never drawn: NVIDIA's runtime fills it in. Which pixels those are is worked out from the same
// two cameras its warp runs with (the card reads them from the same buffer, written as late as the warp's own):
// a pixel is made up where the place it came from lies outside the picture that was drawn. Those pixels, and a few
// next to them so that no line shows where they begin, are smeared along the way the picture moved, with what is
// drawn further in. Nothing else of the picture is touched, and the HUD is left out of it.
static const char SMEAR_SOURCE[] =
	"Texture2D<float4> picture : register(t0);\n"
	"Texture2D<float4> cover : register(t1);\n"
	"RWTexture2D<float4> smeared : register(u0);\n"
	"cbuffer cameras : register(b0) { row_major float4x4 to_drawn; row_major float4x4 from_drawn; };\n"
	"cbuffer how : register(b1) { float2 size; float far_z; float strength; float covered; float3 unused; };\n"
	"[numthreads(8, 8, 1)]\n"
	"void main(uint3 id : SV_DispatchThreadID)\n"
	"{\n"
	"	float4 here = picture[id.xy];\n"
	"	float2 at = float2(id.xy) + 0.5;\n"
	"	float2 ndc = float2(at.x / size.x * 2.0 - 1.0, 1.0 - at.y / size.y * 2.0);\n"
	"	float4 from = mul(float4(ndc, far_z, 1.0), to_drawn);\n"
	"	float2 came = from.w > 1e-6 ? from.xy / from.w : ndc * 4.0;\n"
	"	float2 moved = float2(came.x - ndc.x, ndc.y - came.y) * size * 0.5;\n"
	"	float shift = length(moved);\n"
	"	float over = max((abs(came.x) - 1.0) * size.x, (abs(came.y) - 1.0) * size.y) * 0.5;\n"
	"	float soft = max(3.0, shift * 0.2);\n"
	"	float made_up = smoothstep(-soft, soft, over) * (1.0 - covered * cover[id.xy].a);\n"
	"	if (made_up <= 0.001 || shift < 0.5)\n"
	"	{\n"
	"		smeared[id.xy] = here;\n"
	"		return;\n"
	"	}\n"
	"	float2 inward = -moved / shift;\n"
	"	float reach = min(max(shift, over) * (0.5 + strength), 240.0);\n"
	"	float noise = frac(52.9829189 * frac(dot(at, float2(0.06711056, 0.00583715))));\n"
	"	float3 sum = 0.0;\n"
	"	float weight = 0.0;\n"
	"	for (int i = 0; i < 16; i++)\n"
	"	{\n"
	"		float2 p = at + inward * reach * ((i + noise) / 16.0 * 1.5 - 0.5);\n"
	"		int2 q = clamp(int2(p), int2(0, 0), int2(size) - 1);\n"
	"		float w = 1.0 - covered * cover[q].a;\n"
	"		sum += picture[q].rgb * w;\n"
	"		weight += w;\n"
	"	}\n"
	"	float3 smear = weight > 0.01 ? sum / weight : here.rgb;\n"
	"	smeared[id.xy] = float4(lerp(here.rgb, smear, made_up), here.a);\n"
	"}\n";
static ComPtr<ID3D12RootSignature> g_smear_signature;
static ComPtr<ID3D12PipelineState> g_smear_pipeline;
static ComPtr<ID3D12Resource> g_smeared;
static uint64_t g_smeared_like[3] = {};
static bool g_smear_tried = false;
// How strong (the menu's "Edge blur"): 0 off.
static std::atomic<float> g_smear{0.0f};
static std::atomic<uint64_t> g_smears{0};
// Clean fast turns (the menu's; asked for on 2026-12-25): how far a fast turn may move the picture, in degrees. 0: any
// distance. What is wrong in a warped picture (the made-up edge, the made-up scene beside the gun) is as wide as the
// picture was moved, so past this the view is let lag a little instead. (Drawing the picture closer to put the edge off
// the screen was tried in play the same day: the view was seen to zoom in and out with every turn, and it was taken out. Nor was filling the strip that the gun hid in the add-on in place
// of NVIDIA's runtime any better: stretched, the scene bent beside the gun; unturned, its lines broke there.)
static constexpr float CLEAN_MOST = 3.0f;
static std::atomic<float> g_clean{0.0f};
static ComPtr<ID3D12RootSignature> g_spread_signature;
static ComPtr<ID3D12PipelineState> g_spread_pipeline;
static ComPtr<ID3D12RootSignature> g_cover_signature, g_mask_signature, g_apart_signature, g_unhud_signature, g_swap_signature, g_last_signature;
static ComPtr<ID3D12PipelineState> g_cover_pipeline, g_mask_pipeline, g_apart_pipeline, g_unhud_pipeline, g_swap_pipeline, g_last_pipeline;
static ComPtr<ID3D12RootSignature> g_pq_scene_signature;
static ComPtr<ID3D12PipelineState> g_pq_scene_pipeline;
// (A look at that step without frame generation: framewarp-swap-test.on next to the add-on.)
static std::atomic<bool> g_swap_test{false};
// What the HUD added to the game's last frame that was warped, and its cover; the frame's number; and the picture
// without the HUD of the picture being warped now.
static ComPtr<ID3D12Resource> g_fg_apart, g_fg_cover, g_fg_scene;
// The game's own HUD layer of that frame, where its alpha is the cover (and not one worked out).
static ComPtr<ID3D12Resource> g_fg_layer;
static uint64_t g_fg_like[3] = {};
static uint32_t g_fg_apart_of = 0xFFFFFFFFu;
static ComPtr<ID3D12Resource> g_cover, g_mask;
// (The two before each, and before the frame's own picture: see turn_pictures.)
static ComPtr<ID3D12Resource> g_colour_before[2], g_cover_before[2], g_mask_before[2];
static uint64_t g_mask_like[2] = {};
// What the mask's step found of the gun beyond the nearest distance, in the frame it last ran for and the one before.
static ComPtr<ID3D12Resource> g_found[2];
static uint32_t g_found_of = 0, g_found_known = 0;
static bool g_passes_tried = false, g_passes = false;
static ComPtr<ID3D12RootSignature> g_marks_signature;
static ComPtr<ID3D12PipelineState> g_marks_pipeline, g_sight_pipeline;
// The cameras of the last warp as the card ran it: copied right after it, for the step above.
static ComPtr<ID3D12Resource> g_marks_cameras;
// The picture being presented: the camera it was drawn with and which moment it is of (counted in the game's frames:
// 9.5 is halfway from the 9th to the 10th), and whether it was warped. (The thread that presents.)
struct Shown
{
	bool known = false, warped = false;
	Axes axes = {};
	double pos[3] = {}, moment = 0;
	float view_to_clip[16] = {};
};
static Shown g_shown;
static constexpr float DEFAULT_VIEWMODEL_METRES = 0.75f, DEFAULT_VIEWMODEL_REACH = 2.5f;
// How much wider than the gun its mask is, in pixels of the frame's own (DLSS's input) size.
static constexpr int DEFAULT_VIEWMODEL_WIDER = 2, VIEWMODEL_WIDER_MOST = 8;
static std::atomic<int> g_gun_wider{DEFAULT_VIEWMODEL_WIDER};
static constexpr const wchar_t *VIEWMODEL_FILE = L"framewarp-gun.txt";
static std::atomic<float> g_gun_metres{DEFAULT_VIEWMODEL_METRES}, g_gun_reach{DEFAULT_VIEWMODEL_REACH};

static void load_viewmodel_distance(bool startup = false)
{
	const auto path = beside(VIEWMODEL_FILE);
	float metres = DEFAULT_VIEWMODEL_METRES, reach = DEFAULT_VIEWMODEL_REACH;
	int wider = DEFAULT_VIEWMODEL_WIDER;
	if (FILE *file = _wfsopen(path.c_str(), L"rb", _SH_DENYNO))
	{
		// Keep the previous behaviour for explicit zero and invalid overrides.
		const int read = fscanf(file, "%f %f %d", &metres, &reach, &wider);
		if (read < 1 || !(metres > 0 && metres < 100))
			metres = 0;
		if (read < 2)
			reach = DEFAULT_VIEWMODEL_REACH;
		if (metres == 0 || !(reach > 0 && reach < 100))
			reach = 0;
		fclose(file);
	}
	else if (errno != ENOENT)
		return; // A temporarily locked file is not a request to reset the distance.
	wider = std::clamp(wider, 0, VIEWMODEL_WIDER_MOST);
	if (g_gun_wider.exchange(wider) != wider || startup)
		say("Frame Warp: the gun's mask is %d pixels wider than the gun (framewarp-gun.txt, the third number)", wider);
	const bool changed = g_gun_metres.exchange(metres) != metres;
	if (g_gun_reach.exchange(reach) != reach || changed || startup)
		say("Frame Warp: what is nearer than %.3f metres is left out of the warp, and up to %.3f metres what stays with the view as it turns (framewarp-gun.txt; 0: nothing)",
			metres, reach);
}

// A compute pass that reads `reads` textures and writes `writes` (and takes so many numbers).
static bool one_pass(const char *source, size_t size, const char *name, uint32_t reads, ComPtr<ID3D12RootSignature> &signature,
	ComPtr<ID3D12PipelineState> &pipeline, uint32_t writes = 1, uint32_t numbers = 0)
{
	ID3D12Device *device = g_list_device.Get();
	ComPtr<ID3DBlob> code, errors, blob;
	if (FAILED(D3DCompile(source, size, name, nullptr, nullptr, "main", "cs_5_0", 0, 0, &code, &errors)))
	{
		say("Frame Warp: the pass '%s' did not compile: %s", name, errors != nullptr ? static_cast<const char *>(errors->GetBufferPointer()) : "?");
		return false;
	}
	D3D12_DESCRIPTOR_RANGE ranges[2] = {};
	ranges[0].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
	ranges[0].NumDescriptors = reads;
	ranges[0].OffsetInDescriptorsFromTableStart = 0;
	ranges[1].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
	ranges[1].NumDescriptors = writes;
	ranges[1].OffsetInDescriptorsFromTableStart = reads;
	D3D12_ROOT_PARAMETER parameters[2] = {};
	parameters[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
	parameters[0].DescriptorTable.NumDescriptorRanges = 2;
	parameters[0].DescriptorTable.pDescriptorRanges = ranges;
	parameters[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
	parameters[1].Constants.ShaderRegister = 0;
	parameters[1].Constants.Num32BitValues = numbers;
	D3D12_ROOT_SIGNATURE_DESC desc = {};
	desc.NumParameters = numbers != 0 ? 2 : 1;
	desc.pParameters = parameters;
	if (FAILED(D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &blob, &errors)) ||
		FAILED(device->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&signature))))
		return false;
	D3D12_COMPUTE_PIPELINE_STATE_DESC state = {};
	state.pRootSignature = signature.Get();
	state.CS = {code->GetBufferPointer(), code->GetBufferSize()};
	return SUCCEEDED(device->CreateComputePipelineState(&state, IID_PPV_ARGS(&pipeline)));
}

// The steps of the picture's last touches (the markers moved, the gun's glow): three pictures read and one written, the
// cameras, and the markers or the curve.
static bool marks_pass()
{
	ID3D12Device *device = g_list_device.Get();
	ComPtr<ID3DBlob> code, sight, errors, blob;
	if (FAILED(D3DCompile(MARKS_SOURCE, sizeof(MARKS_SOURCE) - 1, "marks", nullptr, nullptr, "main", "cs_5_0", 0, 0, &code, &errors)) ||
		FAILED(D3DCompile(SIGHT_SOURCE, sizeof(SIGHT_SOURCE) - 1, "sight", nullptr, nullptr, "main", "cs_5_0", 0, 0, &sight, errors.ReleaseAndGetAddressOf())))
	{
		say("Frame Warp: the pass '%s' did not compile: %s", "marks", errors != nullptr ? static_cast<const char *>(errors->GetBufferPointer()) : "?");
		return false;
	}
	const D3D12_DESCRIPTOR_RANGE ranges[2] = {{D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 3, 0, 0, 0}, {D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 0, 0, 3}};
	D3D12_ROOT_PARAMETER parameters[3] = {};
	parameters[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
	parameters[0].DescriptorTable = {2, ranges};
	parameters[1].ParameterType = parameters[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
	parameters[2].Descriptor.ShaderRegister = 1;
	D3D12_ROOT_SIGNATURE_DESC desc = {};
	desc.NumParameters = 3;
	desc.pParameters = parameters;
	if (FAILED(D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &blob, &errors)) ||
		FAILED(device->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&g_marks_signature))))
		return false;
	D3D12_COMPUTE_PIPELINE_STATE_DESC state = {};
	state.pRootSignature = g_marks_signature.Get();
	state.CS = {sight->GetBufferPointer(), sight->GetBufferSize()};
	if (FAILED(device->CreateComputePipelineState(&state, IID_PPV_ARGS(&g_sight_pipeline))))
		return false;
	state.CS = {code->GetBufferPointer(), code->GetBufferSize()};
	D3D12_HEAP_PROPERTIES heap = {};
	heap.Type = D3D12_HEAP_TYPE_DEFAULT;
	D3D12_RESOURCE_DESC buffer = {};
	buffer.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
	buffer.Width = 256;
	buffer.Height = buffer.DepthOrArraySize = buffer.MipLevels = 1;
	buffer.SampleDesc.Count = 1;
	buffer.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
	return SUCCEEDED(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &buffer, D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&g_marks_cameras))) &&
		SUCCEEDED(device->CreateComputePipelineState(&state, IID_PPV_ARGS(&g_marks_pipeline)));
}

static bool pass_objects()
{
	if (g_passes_tried)
		return g_passes;
	g_passes_tried = true;
	if (!one_pass(COVER_SOURCE, sizeof(COVER_SOURCE) - 1, "cover", 2, g_cover_signature, g_cover_pipeline) ||
		!one_pass(MASK_SOURCE, sizeof(MASK_SOURCE) - 1, "mask", 3, g_mask_signature, g_mask_pipeline, 1, sizeof(MaskTold) / 4) ||
		!one_pass(SPREAD_SOURCE, sizeof(SPREAD_SOURCE) - 1, "spread", 2, g_spread_signature, g_spread_pipeline, 1, sizeof(SpreadTold) / 4) ||
		!one_pass(APART_SOURCE, sizeof(APART_SOURCE) - 1, "apart", 2, g_apart_signature, g_apart_pipeline) ||
		!one_pass(UNHUD_SOURCE, sizeof(UNHUD_SOURCE) - 1, "unhud", 2, g_unhud_signature, g_unhud_pipeline) ||
		!one_pass(SWAP_SOURCE, sizeof(SWAP_SOURCE) - 1, "swap", 3, g_swap_signature, g_swap_pipeline) ||
		!one_pass(PQ_SCENE_SOURCE, sizeof(PQ_SCENE_SOURCE) - 1, "PQ scene", 3, g_pq_scene_signature, g_pq_scene_pipeline) ||
		!one_pass(LAST_SOURCE, sizeof(LAST_SOURCE) - 1, "last", 3, g_last_signature, g_last_pipeline) || !marks_pass())
		return false;
	for (Own &own : g_own)
	{
		// (Three for the cover's pass, two not used, and three each for the three passes of frame generation's HUD.)
		D3D12_DESCRIPTOR_HEAP_DESC heap = {};
		heap.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
		// (And for the black view: three for the picture of places, seven for the picture shown. Then four for the
		// step that puts the game's frame under the HUD of a made picture, three for the edge's smear, and at 32 the
		// seven of the gun's mask.)
		heap.NumDescriptors = 39;
		heap.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
		if (FAILED(g_list_device->CreateDescriptorHeap(&heap, IID_PPV_ARGS(&own.views))))
			return false;
	}
	g_passes = true;
	say("Frame Warp: the add-on's own passes (the HUD's cover, the gun's mask) are ready");
	return true;
}

static bool cover_objects(uint64_t width, uint32_t height)
{
	if (!pass_objects())
		return false;
	if (g_cover == nullptr)
		g_cover = texture(DXGI_FORMAT_R8G8B8A8_UNORM, width, height, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
	return g_cover != nullptr;
}

// On `list`: the cover from the frame with the HUD and the frame without it.
static void work_out_cover(ID3D12GraphicsCommandList *list, Own &own, ID3D12Resource *shown, ID3D12Resource *scene, uint32_t width, uint32_t height)
{
	ID3D12Device *device = g_list_device.Get();
	const uint32_t step = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
	D3D12_CPU_DESCRIPTOR_HANDLE at = own.views->GetCPUDescriptorHandleForHeapStart();
	device->CreateShaderResourceView(shown, nullptr, at);
	at.ptr += step;
	device->CreateShaderResourceView(scene, nullptr, at);
	at.ptr += step;
	device->CreateUnorderedAccessView(g_cover.Get(), nullptr, nullptr, at);
	ID3D12DescriptorHeap *heaps[] = {own.views.Get()};
	list->SetDescriptorHeaps(1, heaps);
	list->SetComputeRootSignature(g_cover_signature.Get());
	list->SetPipelineState(g_cover_pipeline.Get());
	list->SetComputeRootDescriptorTable(0, own.views->GetGPUDescriptorHandleForHeapStart());
	D3D12_RESOURCE_BARRIER barrier = transition(g_cover.Get(), REST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
	list->ResourceBarrier(1, &barrier);
	list->Dispatch((width + 7) / 8, (height + 7) / 8, 1);
	barrier = transition(g_cover.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, REST);
	list->ResourceBarrier(1, &barrier);
}

// On `list`: a pass that reads two pictures and writes a third, its views at `slot` of the heap.
static void two_into_one(ID3D12GraphicsCommandList *list, Own &own, uint32_t slot, ID3D12RootSignature *signature, ID3D12PipelineState *pipeline,
	ID3D12Resource *first, ID3D12Resource *second, ID3D12Resource *into, uint32_t width, uint32_t height)
{
	ID3D12Device *device = g_list_device.Get();
	const uint32_t step = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
	D3D12_CPU_DESCRIPTOR_HANDLE at = own.views->GetCPUDescriptorHandleForHeapStart();
	at.ptr += static_cast<uint64_t>(slot) * step;
	device->CreateShaderResourceView(first, nullptr, at);
	at.ptr += step;
	device->CreateShaderResourceView(second, nullptr, at);
	at.ptr += step;
	device->CreateUnorderedAccessView(into, nullptr, nullptr, at);
	D3D12_GPU_DESCRIPTOR_HANDLE table = own.views->GetGPUDescriptorHandleForHeapStart();
	table.ptr += static_cast<uint64_t>(slot) * step;
	ID3D12DescriptorHeap *heaps[] = {own.views.Get()};
	list->SetDescriptorHeaps(1, heaps);
	list->SetComputeRootSignature(signature);
	list->SetPipelineState(pipeline);
	list->SetComputeRootDescriptorTable(0, table);
	D3D12_RESOURCE_BARRIER barrier = transition(into, REST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
	list->ResourceBarrier(1, &barrier);
	list->Dispatch((width + 7) / 8, (height + 7) / 8, 1);
	barrier = transition(into, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, REST);
	list->ResourceBarrier(1, &barrier);
}

// On `list`: a pass that reads three pictures and writes a fourth, its views at `slot` of the heap. (And reads two
// buffers, if there are any.)
static void three_into_one(ID3D12GraphicsCommandList *list, ID3D12DescriptorHeap *views, uint32_t slot, ID3D12RootSignature *signature, ID3D12PipelineState *pipeline,
	ID3D12Resource *first, ID3D12Resource *second, ID3D12Resource *third, ID3D12Resource *into, uint32_t width, uint32_t height,
	D3D12_GPU_VIRTUAL_ADDRESS cameras = 0, D3D12_GPU_VIRTUAL_ADDRESS marks = 0)
{
	ID3D12Device *device = g_list_device.Get();
	const uint32_t step = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
	D3D12_CPU_DESCRIPTOR_HANDLE at = views->GetCPUDescriptorHandleForHeapStart();
	at.ptr += static_cast<uint64_t>(slot) * step;
	for (ID3D12Resource *read : {first, second, third})
	{
		device->CreateShaderResourceView(read, nullptr, at);
		at.ptr += step;
	}
	device->CreateUnorderedAccessView(into, nullptr, nullptr, at);
	D3D12_GPU_DESCRIPTOR_HANDLE table = views->GetGPUDescriptorHandleForHeapStart();
	table.ptr += static_cast<uint64_t>(slot) * step;
	ID3D12DescriptorHeap *heaps[] = {views};
	list->SetDescriptorHeaps(1, heaps);
	list->SetComputeRootSignature(signature);
	list->SetPipelineState(pipeline);
	list->SetComputeRootDescriptorTable(0, table);
	if (marks != 0)
	{
		list->SetComputeRootConstantBufferView(1, cameras);
		list->SetComputeRootConstantBufferView(2, marks);
	}
	D3D12_RESOURCE_BARRIER barrier = transition(into, REST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
	list->ResourceBarrier(1, &barrier);
	list->Dispatch((width + 7) / 8, (height + 7) / 8, 1);
	barrier = transition(into, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, REST);
	list->ResourceBarrier(1, &barrier);
}

// Whether the picture being presented, of the game's frame `index`, has no HUD in it; and that frame's copies (the
// frame's own; or, before the game has said it presents it, the frame before's), and whose they are.
static bool bare_picture(uint32_t index, ComPtr<ID3D12Resource> *layer, ComPtr<ID3D12Resource> *scene, uint32_t *of = nullptr, ComPtr<ID3D12Resource> *sight = nullptr)
{
	bool bare = false;
	EnterCriticalSection(&g_lock);
	for (uint32_t back_by = 0; back_by < 2; back_by++)
	{
		const Scene &one = g_scenes[(index - back_by) & 3];
		if (one.index != index - back_by)
			continue;
		bare = one.bare;
		if (layer != nullptr)
			*layer = one.layer;
		if (scene != nullptr)
			*scene = one.picture;
		if (of != nullptr)
			*of = one.index;
		if (sight != nullptr)
			*sight = one.sight;
		break;
	}
	LeaveCriticalSection(&g_lock);
	return bare;
}

// The edge's smear: its pass (two pictures read, one written, the warp's cameras, and eight numbers) and its picture.
static bool smear_objects(DXGI_FORMAT format, uint64_t width, uint32_t height)
{
	if (!pass_objects())
		return false;
	ID3D12Device *device = g_list_device.Get();
	if (!g_smear_tried)
	{
		g_smear_tried = true;
		ComPtr<ID3DBlob> code, errors, blob;
		if (FAILED(D3DCompile(SMEAR_SOURCE, sizeof(SMEAR_SOURCE) - 1, "smear", nullptr, nullptr, "main", "cs_5_0", 0, 0, &code, &errors)))
		{
			say("Frame Warp: the pass '%s' did not compile: %s", "smear", errors != nullptr ? static_cast<const char *>(errors->GetBufferPointer()) : "?");
			return false;
		}
		D3D12_DESCRIPTOR_RANGE ranges[2] = {};
		ranges[0].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
		ranges[0].NumDescriptors = 2;
		ranges[0].OffsetInDescriptorsFromTableStart = 0;
		ranges[1].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
		ranges[1].NumDescriptors = 1;
		ranges[1].OffsetInDescriptorsFromTableStart = 2;
		D3D12_ROOT_PARAMETER parameters[3] = {};
		parameters[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
		parameters[0].DescriptorTable.NumDescriptorRanges = 2;
		parameters[0].DescriptorTable.pDescriptorRanges = ranges;
		parameters[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
		parameters[1].Descriptor.ShaderRegister = 0;
		parameters[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
		parameters[2].Constants.ShaderRegister = 1;
		parameters[2].Constants.Num32BitValues = 8;
		D3D12_ROOT_SIGNATURE_DESC desc = {};
		desc.NumParameters = 3;
		desc.pParameters = parameters;
		D3D12_COMPUTE_PIPELINE_STATE_DESC state = {};
		if (FAILED(D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &blob, &errors)) ||
			FAILED(device->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&g_smear_signature))))
			return false;
		state.pRootSignature = g_smear_signature.Get();
		state.CS = {code->GetBufferPointer(), code->GetBufferSize()};
		if (FAILED(device->CreateComputePipelineState(&state, IID_PPV_ARGS(&g_smear_pipeline))))
			g_smear_pipeline.Reset();
	}
	if (g_smear_pipeline == nullptr)
		return false;
	const uint64_t like[3] = {width, height, static_cast<uint64_t>(format)};
	if (memcmp(like, g_smeared_like, sizeof(like)) != 0 || g_smeared == nullptr)
	{
		EnterCriticalSection(&g_lock);
		if (g_smeared != nullptr)
			g_retired.emplace_back(g_presents.load() + 600, std::move(g_smeared));
		LeaveCriticalSection(&g_lock);
		g_smeared = texture(format, width, height, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
		memcpy(g_smeared_like, like, sizeof(like));
	}
	return g_smeared != nullptr;
}

// On `list`: the warped picture into g_smeared, its made-up edge smeared. (Both rest before and after.)
static void smear_edge(ID3D12GraphicsCommandList *list, Own &own, ID3D12Resource *picture, ID3D12Resource *cover, uint32_t width, uint32_t height,
	bool depth_inverted, float strength)
{
	ID3D12Device *device = g_list_device.Get();
	const uint32_t step = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
	const uint32_t slot = 28;
	D3D12_CPU_DESCRIPTOR_HANDLE at = own.views->GetCPUDescriptorHandleForHeapStart();
	at.ptr += static_cast<uint64_t>(slot) * step;
	device->CreateShaderResourceView(picture, nullptr, at);
	at.ptr += step;
	device->CreateShaderResourceView(cover != nullptr ? cover : picture, nullptr, at);
	at.ptr += step;
	device->CreateUnorderedAccessView(g_smeared.Get(), nullptr, nullptr, at);
	D3D12_GPU_DESCRIPTOR_HANDLE table = own.views->GetGPUDescriptorHandleForHeapStart();
	table.ptr += static_cast<uint64_t>(slot) * step;
	const float numbers[8] = {static_cast<float>(width), static_cast<float>(height), depth_inverted ? 1e-5f : 0.99999f, strength, cover != nullptr ? 1.0f : 0.0f, 0, 0, 0};
	ID3D12DescriptorHeap *heaps[] = {own.views.Get()};
	list->SetDescriptorHeaps(1, heaps);
	list->SetComputeRootSignature(g_smear_signature.Get());
	list->SetPipelineState(g_smear_pipeline.Get());
	list->SetComputeRootDescriptorTable(0, table);
	list->SetComputeRootConstantBufferView(1, own.buffer->GetGPUVirtualAddress());
	list->SetComputeRoot32BitConstants(2, 8, numbers, 0);
	D3D12_RESOURCE_BARRIER barrier = transition(g_smeared.Get(), REST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
	list->ResourceBarrier(1, &barrier);
	list->Dispatch((width + 7) / 8, (height + 7) / 8, 1);
	barrier = transition(g_smeared.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, REST);
	list->ResourceBarrier(1, &barrier);
}

// The textures for the HUD of the pictures frame generation makes (the picture's size and format).
static bool fg_hud_objects(DXGI_FORMAT format, uint64_t width, uint32_t height)
{
	if (!pass_objects())
		return false;
	const uint64_t like[3] = {width, height, static_cast<uint64_t>(format)};
	if (memcmp(like, g_fg_like, sizeof(like)) != 0)
	{
		EnterCriticalSection(&g_lock);
		for (ComPtr<ID3D12Resource> *old : {std::addressof(g_fg_apart), std::addressof(g_fg_cover), std::addressof(g_fg_scene)})
			if (*old != nullptr)
				g_retired.emplace_back(g_presents.load() + 600, std::move(*old));
		LeaveCriticalSection(&g_lock);
		g_fg_apart_of = 0xFFFFFFFFu;
		g_fg_apart = texture(DXGI_FORMAT_R16G16B16A16_FLOAT, width, height, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
		g_fg_cover = texture(DXGI_FORMAT_R8G8B8A8_UNORM, width, height, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
		g_fg_scene = texture(format, width, height, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
		memcpy(g_fg_like, like, sizeof(like));
	}
	return g_fg_apart != nullptr && g_fg_cover != nullptr && g_fg_scene != nullptr;
}

// --- A look at the warp itself (the menu's Advanced part) --------------------
// None of this is for play, and only the warp in it is NVIDIA's.
//   Freeze: the game's frames are no longer shown. The pictures of one frame are kept, and that frame is warped at
//     every present to where the camera looks and stands by then: how far one frame goes.
//   Zoom out: the aimed camera sees wider than the one the picture was drawn with, so the warped frame sits inside
//     the screen and its edges are seen.
//   Black: NVIDIA's runtime leaves the old pixel where it has nothing to warp, which cannot be told from picture.
//     To tell, a picture whose colours say each pixel's own place is warped in place of the frame. Each pixel that
//     comes out then names the pixel it was taken from. That one is put through the same cameras with its depth:
//     if it does not land here, nothing was warped here and the pixel is drawn black; if it does, the frame's own
//     pixel from there is drawn. (The way the pictures are told apart is reflex2-warp-lab's.)
static std::atomic<bool> g_freeze{false}, g_black{false}, g_black_auto{false};
static std::atomic<float> g_zoom_out{0};
struct Frozen
{
	bool have = false, has_pos = false, depth_inverted = false;
	Axes axes = {};
	float view_to_clip[16] = {};
	uint32_t depth_size[2] = {}, mask_size[2] = {};
	double pos[3] = {};
	// The frame without its HUD (or, from a game that hands none over, the frame); with its HUD and the HUD's cover, if there are those; its depth; the gun's mask.
	ComPtr<ID3D12Resource> picture, shown, cover, depth, mask;
};
static Frozen g_frozen;
static const char CODES_SOURCE[] =
	"RWTexture2D<float4> codes : register(u0);\n"
	"[numthreads(8, 8, 1)]\n"
	"void main(uint3 id : SV_DispatchThreadID)\n"
	"{\n"
	"	uint2 p = id.xy;\n"
	"	codes[p] = float4((p.x & 255) / 255.0, (p.y & 255) / 255.0, ((p.x >> 8) + ((p.y >> 8) << 4)) / 255.0, 1.0);\n"
	"}\n";
static const char LOOK_SOURCE[] =
	"Texture2D<float4> codes : register(t0);\n"
	"Texture2D<float4> picture : register(t1);\n"
	"Texture2D<float4> shown : register(t2);\n"
	"Texture2D<float4> cover : register(t3);\n"
	"Texture2D<float> depth : register(t4);\n"
	"Texture2D<float> mask : register(t5);\n"
	"RWTexture2D<float4> view : register(u0);\n"
	"cbuffer how : register(b0) { float2 size; float2 depth_size; float2 mask_size; float hud; float near_enough; };\n"
	"cbuffer cameras : register(b1) { row_major float4x4 to_drawn; row_major float4x4 to_aimed; };\n"
	"[numthreads(8, 8, 1)]\n"
	"void main(uint3 id : SV_DispatchThreadID)\n"
	"{\n"
	"	uint2 own = id.xy;\n"
	"	if (own.x >= uint(size.x) || own.y >= uint(size.y))\n"
	"		return;\n"
	"	float3 here = shown[own].rgb;\n"
	"	if (mask_size.x > 0.5 && mask[uint2((own + 0.5) * mask_size / size)] > 0.0)\n"
	"	{\n"
	"		view[own] = float4(here, 1.0);\n"
	"		return;\n"
	"	}\n"
	"	float4 e = codes[own];\n"
	"	uint r = uint(e.r * 255.0 + 0.5), g = uint(e.g * 255.0 + 0.5), b = uint(e.b * 255.0 + 0.5);\n"
	"	uint2 from = uint2(r + ((b & 15) << 8), g + ((b >> 4) << 8));\n"
	"	float3 warped = float3(0.0, 0.0, 0.0);\n"
	"	if (from.x < uint(size.x) && from.y < uint(size.y))\n"
	"	{\n"
	"		float d = depth[uint2((from + 0.5) * depth_size / size)];\n"
	"		float2 ndc = float2((from.x + 0.5) / size.x * 2.0 - 1.0, 1.0 - (from.y + 0.5) / size.y * 2.0);\n"
	"		float4 c = mul(float4(ndc, d, 1.0), to_aimed);\n"
	"		float w = max(c.w, 1e-6);\n"
	"		float2 lands = float2((c.x / w * 0.5 + 0.5) * size.x, (0.5 - c.y / w * 0.5) * size.y);\n"
	"		if (c.w > 1e-6 && abs(lands.x - (own.x + 0.5)) < near_enough && abs(lands.y - (own.y + 0.5)) < near_enough)\n"
	"			warped = picture[from].rgb;\n"
	"	}\n"
	"	float3 o = hud > 0.5 ? here + (warped - picture[own].rgb) * (1.0 - cover[own].a) : warped;\n"
	"	view[own] = float4(max(o, 0.0), 1.0);\n"
	"}\n";
static ComPtr<ID3D12RootSignature> g_codes_signature, g_look_signature;
static ComPtr<ID3D12PipelineState> g_codes_pipeline, g_look_pipeline;
// The picture of places, and the picture that is shown in the end.
static ComPtr<ID3D12Resource> g_codes, g_look;
static uint64_t g_look_like[3] = {};
static bool g_codes_filled = false, g_look_tried = false, g_look_ready = false;

static bool look_pass()
{
	ID3D12Device *device = g_list_device.Get();
	ComPtr<ID3DBlob> code, errors, blob;
	if (FAILED(D3DCompile(LOOK_SOURCE, sizeof(LOOK_SOURCE) - 1, "look", nullptr, nullptr, "main", "cs_5_0", 0, 0, &code, &errors)))
	{
		say("Frame Warp: the pass 'look' did not compile: %s", errors != nullptr ? static_cast<const char *>(errors->GetBufferPointer()) : "?");
		return false;
	}
	D3D12_DESCRIPTOR_RANGE ranges[2] = {};
	ranges[0].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
	ranges[0].NumDescriptors = 6;
	ranges[0].OffsetInDescriptorsFromTableStart = 0;
	ranges[1].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
	ranges[1].NumDescriptors = 1;
	ranges[1].OffsetInDescriptorsFromTableStart = 6;
	D3D12_ROOT_PARAMETER parameters[3] = {};
	parameters[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
	parameters[0].DescriptorTable.NumDescriptorRanges = 2;
	parameters[0].DescriptorTable.pDescriptorRanges = ranges;
	parameters[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
	parameters[1].Constants.ShaderRegister = 0;
	parameters[1].Constants.Num32BitValues = 8;
	// (The two cameras: read by the card from the buffer NVIDIA's runtime reads them from, when it gets there.)
	parameters[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
	parameters[2].Descriptor.ShaderRegister = 1;
	D3D12_ROOT_SIGNATURE_DESC desc = {};
	desc.NumParameters = 3;
	desc.pParameters = parameters;
	if (FAILED(D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &blob, &errors)) ||
		FAILED(device->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&g_look_signature))))
		return false;
	D3D12_COMPUTE_PIPELINE_STATE_DESC state = {};
	state.pRootSignature = g_look_signature.Get();
	state.CS = {code->GetBufferPointer(), code->GetBufferSize()};
	return SUCCEEDED(device->CreateComputePipelineState(&state, IID_PPV_ARGS(&g_look_pipeline)));
}

// The passes and textures for the black view (the picture's size and format).
static bool look_objects(DXGI_FORMAT format, uint64_t width, uint32_t height)
{
	if (!pass_objects())
		return false;
	if (!g_look_tried)
	{
		g_look_tried = true;
		g_look_ready = one_pass(CODES_SOURCE, sizeof(CODES_SOURCE) - 1, "codes", 2, g_codes_signature, g_codes_pipeline) && look_pass();
	}
	if (!g_look_ready)
		return false;
	const uint64_t like[3] = {width, height, static_cast<uint64_t>(format)};
	if (memcmp(like, g_look_like, sizeof(like)) != 0)
	{
		EnterCriticalSection(&g_lock);
		for (ComPtr<ID3D12Resource> *old : {std::addressof(g_codes), std::addressof(g_look)})
			if (*old != nullptr)
				g_retired.emplace_back(g_presents.load() + 600, std::move(*old));
		LeaveCriticalSection(&g_lock);
		g_codes = texture(DXGI_FORMAT_R8G8B8A8_UNORM, width, height, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
		g_look = texture(format, width, height, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
		g_codes_filled = false;
		memcpy(g_look_like, like, sizeof(like));
	}
	return g_codes != nullptr && g_look != nullptr;
}

// On `list`: the picture that is shown, from the places NVIDIA's runtime wrote to `in.output`. Left to be copied from.
static void rebuild(ID3D12GraphicsCommandList *list, Own &own, const WarpInputs &in, ID3D12Resource *picture, ID3D12Resource *shown, ID3D12Resource *cover)
{
	ID3D12Device *device = g_list_device.Get();
	const uint32_t step = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
	const bool hud = shown != nullptr && cover != nullptr;
	ID3D12Resource *const reads[6] = {in.output, picture, hud ? shown : picture, hud ? cover : picture, in.depth, in.noWarpMask != nullptr ? in.noWarpMask : in.depth};
	D3D12_CPU_DESCRIPTOR_HANDLE at = own.views->GetCPUDescriptorHandleForHeapStart();
	at.ptr += 17ull * step;
	for (ID3D12Resource *one : reads)
	{
		device->CreateShaderResourceView(one, nullptr, at);
		at.ptr += step;
	}
	device->CreateUnorderedAccessView(g_look.Get(), nullptr, nullptr, at);
	D3D12_GPU_DESCRIPTOR_HANDLE table = own.views->GetGPUDescriptorHandleForHeapStart();
	table.ptr += 17ull * step;
	ID3D12DescriptorHeap *heaps[] = {own.views.Get()};
	list->SetDescriptorHeaps(1, heaps);
	list->SetComputeRootSignature(g_look_signature.Get());
	list->SetPipelineState(g_look_pipeline.Get());
	list->SetComputeRootDescriptorTable(0, table);
	// (How near a pixel must land to count: the depth is coarser than the picture in most DLSS modes.)
	const float how[8] = {static_cast<float>(in.width), static_cast<float>(in.height), static_cast<float>(in.depthWidth), static_cast<float>(in.depthHeight),
		in.noWarpMask != nullptr ? static_cast<float>(in.maskWidth) : 0.0f, static_cast<float>(in.maskHeight), hud ? 1.0f : 0.0f,
		1.5f + static_cast<float>(in.width) / static_cast<float>(std::max<uint32_t>(in.depthWidth, 1))};
	list->SetComputeRoot32BitConstants(1, 8, how, 0);
	list->SetComputeRootConstantBufferView(2, in.matrixBuffer->GetGPUVirtualAddress());
	D3D12_RESOURCE_BARRIER barrier = transition(g_look.Get(), REST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
	list->ResourceBarrier(1, &barrier);
	list->Dispatch((in.width + 7) / 8, (in.height + 7) / 8, 1);
	barrier = transition(g_look.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
	list->ResourceBarrier(1, &barrier);
}

// On `list`: a copy of a picture, to keep.
static ComPtr<ID3D12Resource> kept(ID3D12GraphicsCommandList *list, ID3D12Resource *from)
{
	if (from == nullptr)
		return nullptr;
	const D3D12_RESOURCE_DESC desc = from->GetDesc();
	ComPtr<ID3D12Resource> copy = texture(desc.Format, desc.Width, desc.Height, D3D12_RESOURCE_FLAG_NONE);
	if (copy == nullptr)
		return nullptr;
	D3D12_RESOURCE_BARRIER to[2] = {transition(from, REST, D3D12_RESOURCE_STATE_COPY_SOURCE), transition(copy.Get(), REST, D3D12_RESOURCE_STATE_COPY_DEST)};
	D3D12_RESOURCE_BARRIER back[2] = {transition(from, D3D12_RESOURCE_STATE_COPY_SOURCE, REST), transition(copy.Get(), D3D12_RESOURCE_STATE_COPY_DEST, REST)};
	list->ResourceBarrier(2, to);
	D3D12_TEXTURE_COPY_LOCATION source = {}, target = {};
	source.pResource = from;
	source.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
	target.pResource = copy.Get();
	target.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
	list->CopyTextureRegion(&target, 0, 0, 0, &source, nullptr);
	list->ResourceBarrier(2, back);
	return copy;
}

// The frozen frame is let go of (the card may still be reading it).
static void unfreeze()
{
	EnterCriticalSection(&g_lock);
	for (ComPtr<ID3D12Resource> *old : {std::addressof(g_frozen.picture), std::addressof(g_frozen.shown), std::addressof(g_frozen.cover),
			 std::addressof(g_frozen.depth), std::addressof(g_frozen.mask)})
		if (*old != nullptr)
			g_retired.emplace_back(g_presents.load() + 600, std::move(*old));
	LeaveCriticalSection(&g_lock);
	g_frozen = Frozen{};
	say("Frame Warp: the frame is no longer frozen");
}

// On `list`: the mask of `frame` from its depth (a texture the depth's size) and, if it has them, its
// motion vectors. (More than once for a frame that is shown as more than one picture: what is found is the same, and
// the mask is put where the gun is in a picture `behind` of a frame before it.)
static bool work_out_mask(ID3D12GraphicsCommandList *list, ID3D12DescriptorHeap *views, uint32_t first, const Frame &frame, ID3D12Resource *depth, ID3D12Resource *motion,
	float nearest, float reach, float behind = 0, int wider = 0)
{
	if (!pass_objects())
		return false;
	const D3D12_RESOURCE_DESC desc = depth->GetDesc();
	if (desc.Format != DXGI_FORMAT_R32_FLOAT && desc.Format != DXGI_FORMAT_R16_UNORM)
		return false;
	if (g_mask_like[0] != desc.Width || g_mask_like[1] != desc.Height)
	{
		EnterCriticalSection(&g_lock);
		for (ComPtr<ID3D12Resource> *old : {std::addressof(g_mask), std::addressof(g_mask_before[0]), std::addressof(g_mask_before[1]), std::addressof(g_found[0]), std::addressof(g_found[1])})
			if (*old != nullptr)
				g_retired.emplace_back(g_presents.load() + 600, std::move(*old));
		LeaveCriticalSection(&g_lock);
		g_mask_like[0] = g_mask_like[1] = 0;
	}
	if (g_mask == nullptr)
	{
		g_mask = texture(DXGI_FORMAT_R8_UNORM, desc.Width, desc.Height, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
		if (g_mask == nullptr)
			return false;
		g_mask_like[0] = desc.Width;
		g_mask_like[1] = desc.Height;
	}
	if (g_found[0] == nullptr || g_found[1] == nullptr)
	{
		for (ComPtr<ID3D12Resource> &one : g_found)
			if ((one = texture(DXGI_FORMAT_R16G16_FLOAT, desc.Width, desc.Height, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)) == nullptr)
				return false;
		g_found_of = frame.index;
		g_found_known = 0;
	}
	else if (g_found_of != frame.index)
	{
		// (Along the motion vectors only from the frame right before: they go no further back.)
		std::swap(g_found[0], g_found[1]);
		g_found_known = frame.index - g_found_of == 1 ? 2 : 1;
		g_found_of = frame.index;
	}
	MaskTold told = {};
	memcpy(told.to_before, frame.clip_to_before, sizeof(told.to_before));
	told.size[0] = static_cast<float>(frame.depth_size[0]);
	told.size[1] = static_cast<float>(frame.depth_size[1]);
	told.scale[0] = frame.motion_scale[0] * told.size[0];
	told.scale[1] = frame.motion_scale[1] * told.size[1];
	told.a = frame.view_to_clip[10];
	told.b = frame.view_to_clip[14];
	told.nearest = nearest;
	told.reach = motion != nullptr && frame.has_motion ? reach : 0.0f;
	told.known = g_found_known;
	ID3D12Device *device = g_list_device.Get();
	const uint32_t step = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
	D3D12_CPU_DESCRIPTOR_HANDLE at = views->GetCPUDescriptorHandleForHeapStart();
	at.ptr += static_cast<size_t>(first) * step;
	D3D12_SHADER_RESOURCE_VIEW_DESC none = {};
	none.Format = DXGI_FORMAT_R16G16_FLOAT;
	none.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
	none.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
	none.Texture2D.MipLevels = 1;
	device->CreateShaderResourceView(depth, nullptr, at);
	at.ptr += step;
	device->CreateShaderResourceView(motion, motion != nullptr ? nullptr : &none, at);
	at.ptr += step;
	device->CreateShaderResourceView(g_found[1].Get(), nullptr, at);
	at.ptr += step;
	device->CreateUnorderedAccessView(g_found[0].Get(), nullptr, nullptr, at);
	at.ptr += step;
	device->CreateShaderResourceView(g_found[0].Get(), nullptr, at);
	at.ptr += step;
	device->CreateShaderResourceView(motion, motion != nullptr ? nullptr : &none, at);
	at.ptr += step;
	device->CreateUnorderedAccessView(g_mask.Get(), nullptr, nullptr, at);
	D3D12_GPU_DESCRIPTOR_HANDLE table = views->GetGPUDescriptorHandleForHeapStart();
	table.ptr += static_cast<uint64_t>(first) * step;
	list->SetDescriptorHeaps(1, &views);
	list->SetComputeRootSignature(g_mask_signature.Get());
	list->SetPipelineState(g_mask_pipeline.Get());
	list->SetComputeRootDescriptorTable(0, table);
	list->SetComputeRoot32BitConstants(1, sizeof(told) / 4, &told, 0);
	const uint32_t groups[2] = {static_cast<uint32_t>((desc.Width + 7) / 8), (desc.Height + 7) / 8};
	D3D12_RESOURCE_BARRIER barriers[2] = {transition(g_found[0].Get(), REST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)};
	list->ResourceBarrier(1, barriers);
	list->Dispatch(groups[0], groups[1], 1);
	SpreadTold spread = {};
	memcpy(spread.size, told.size, sizeof(spread.size));
	memcpy(spread.scale, told.scale, sizeof(spread.scale));
	spread.behind = motion != nullptr && frame.has_motion ? behind : 0.0f;
	spread.wider = wider;
	table.ptr += 4ull * step;
	list->SetComputeRootSignature(g_spread_signature.Get());
	list->SetPipelineState(g_spread_pipeline.Get());
	list->SetComputeRootDescriptorTable(0, table);
	list->SetComputeRoot32BitConstants(1, sizeof(spread) / 4, &spread, 0);
	barriers[0] = transition(g_found[0].Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, REST);
	barriers[1] = transition(g_mask.Get(), REST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
	list->ResourceBarrier(2, barriers);
	list->Dispatch(groups[0], groups[1], 1);
	barriers[0] = transition(g_mask.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, REST);
	list->ResourceBarrier(1, barriers);
	return true;
}

// A look at one warp: with a file framewarp-dump.on next to the add-on (or
// in the self-test), the pictures of one warp are written next to it as
// framewarp-dump-shown.bmp (the frame as the game made it, HUD and all),
// -scene.bmp (without its HUD), -cover.bmp (the HUD's cover, white is all),
// -warped.bmp (what went to the screen) and -depth.bin (the frame's depth,
// row after row of 32-bit floats).
static int g_dump = 0; // 1 wanted, 2 on its way back from the card
// (With framewarp-dump-made.on: of a picture frame generation made. Its pictures: that picture, the picture without
// the HUD worked out for it, the cover it is given, and what went to the screen.)
static bool g_dump_made = false;
static uint64_t g_dump_sent = 0;
static ComPtr<ID3D12Resource> g_dump_buffer[6];
static D3D12_PLACED_SUBRESOURCE_FOOTPRINT g_dump_print[6];
static double g_dump_angle = 0;
static float g_dump_projection[2] = {};

// A look at a run of pictures as they go to the screen (framewarp-burst.on next to the add-on): a part of each (the
// top right of the screen, where Cyberpunk 2077's minimap is) before its warp and after, and what kind of picture
// it was. Written as framewarp-burst.bin (each picture's two parts, 4 bytes a pixel) and framewarp-burst.txt.
static const uint32_t BURST_SIDE = 384, BURST_COUNT = 80;
struct BurstOne
{
	ComPtr<ID3D12Resource> buffer[2];
	char note[240];
};
static std::mutex g_burst_lock;
static std::vector<BurstOne> g_burst;
static int g_burst_state = 0; // 1 recording, 2 on its way back from the card
static uint64_t g_burst_sent = 0;
static D3D12_PLACED_SUBRESOURCE_FOOTPRINT g_burst_print;

// (`after` is a copy's source as it is; `before` is at rest.)
static bool burst_record(ID3D12GraphicsCommandList *list, ID3D12Resource *before, ID3D12Resource *after, const char *note)
{
	const D3D12_RESOURCE_DESC desc = after->GetDesc();
	if (desc.Format != DXGI_FORMAT_R8G8B8A8_UNORM || before->GetDesc().Format != DXGI_FORMAT_R8G8B8A8_UNORM || desc.Width < BURST_SIDE + 64 ||
		desc.Height < BURST_SIDE + 32 || before->GetDesc().Width != desc.Width)
		return false;
	D3D12_RESOURCE_DESC part = {};
	part.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
	part.Width = BURST_SIDE;
	part.Height = BURST_SIDE;
	part.DepthOrArraySize = 1;
	part.MipLevels = 1;
	part.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
	part.SampleDesc.Count = 1;
	uint64_t bytes = 0;
	g_device->GetCopyableFootprints(&part, 0, 1, 0, &g_burst_print, nullptr, nullptr, &bytes);
	BurstOne one;
	for (int i = 0; i < 2; i++)
	{
		D3D12_HEAP_PROPERTIES heap = {};
		heap.Type = D3D12_HEAP_TYPE_READBACK;
		D3D12_RESOURCE_DESC buffer = {};
		buffer.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
		buffer.Width = bytes;
		buffer.Height = 1;
		buffer.DepthOrArraySize = 1;
		buffer.MipLevels = 1;
		buffer.SampleDesc.Count = 1;
		buffer.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
		if (FAILED(g_device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &buffer, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&one.buffer[i]))))
			return false;
	}
	D3D12_BOX box = {};
	box.left = static_cast<UINT>(desc.Width) - BURST_SIDE - 64;
	box.top = 32;
	box.right = box.left + BURST_SIDE;
	box.bottom = box.top + BURST_SIDE;
	box.back = 1;
	for (int i = 0; i < 2; i++)
	{
		ID3D12Resource *const from = i == 0 ? before : after;
		D3D12_RESOURCE_BARRIER barrier = transition(from, REST, D3D12_RESOURCE_STATE_COPY_SOURCE);
		if (i == 0)
			list->ResourceBarrier(1, &barrier);
		D3D12_TEXTURE_COPY_LOCATION source = {}, target = {};
		source.pResource = from;
		source.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
		target.pResource = one.buffer[i].Get();
		target.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
		target.PlacedFootprint = g_burst_print;
		list->CopyTextureRegion(&target, 0, 0, 0, &source, &box);
		barrier = transition(from, D3D12_RESOURCE_STATE_COPY_SOURCE, REST);
		if (i == 0)
			list->ResourceBarrier(1, &barrier);
	}
	strncpy(one.note, note, sizeof(one.note) - 1);
	one.note[sizeof(one.note) - 1] = 0;
	std::lock_guard<std::mutex> hold(g_burst_lock);
	g_burst.push_back(std::move(one));
	return true;
}
static void burst_write()
{
	std::lock_guard<std::mutex> hold(g_burst_lock);
	FILE *const pictures = _wfsopen(beside(L"framewarp-burst.bin").c_str(), L"wb", _SH_DENYWR);
	FILE *const notes = _wfsopen(beside(L"framewarp-burst.txt").c_str(), L"wb", _SH_DENYNO);
	uint32_t written = 0;
	if (pictures != nullptr && notes != nullptr)
	{
		fprintf(notes, "%u pictures, each twice (before its warp, after), %u x %u, 4 bytes a pixel\n", static_cast<uint32_t>(g_burst.size()), BURST_SIDE, BURST_SIDE);
		for (BurstOne &one : g_burst)
		{
			for (int i = 0; i < 2; i++)
			{
				void *map = nullptr;
				std::vector<uint8_t> none(BURST_SIDE * 4);
				const bool have = SUCCEEDED(one.buffer[i]->Map(0, nullptr, &map)) && map != nullptr;
				for (uint32_t y = 0; y < BURST_SIDE; y++)
					fwrite(have ? static_cast<const uint8_t *>(map) + g_burst_print.Offset + static_cast<size_t>(y) * g_burst_print.Footprint.RowPitch : none.data(), 4,
						BURST_SIDE, pictures);
				if (have)
					one.buffer[i]->Unmap(0, nullptr);
			}
			fprintf(notes, "%s\n", one.note);
			written++;
		}
	}
	if (pictures != nullptr)
		fclose(pictures);
	if (notes != nullptr)
		fclose(notes);
	g_burst.clear();
	DeleteFileW(beside(L"framewarp-burst.on").c_str());
	say("Frame Warp: a run of %u pictures as they went to the screen is written next to the add-on (framewarp-burst.bin, framewarp-burst.txt)", written);
}

static bool dump_record(ID3D12GraphicsCommandList *list, ID3D12Resource *const pictures[6])
{
	ID3D12Resource *use[6] = {};
	for (int i = 0; i < 6; i++)
	{
		g_dump_buffer[i].Reset();
		if (pictures[i] == nullptr)
			continue;
		const D3D12_RESOURCE_DESC desc = pictures[i]->GetDesc();
		if (desc.Format != (i == 4 ? DXGI_FORMAT_R32_FLOAT : DXGI_FORMAT_R8G8B8A8_UNORM) && !(i == 5 && desc.Format == DXGI_FORMAT_R8G8B8A8_UNORM_SRGB))
		{
			if (i >= 4)
				continue;
			return false;
		}
		uint64_t bytes = 0;
		g_device->GetCopyableFootprints(&desc, 0, 1, 0, &g_dump_print[i], nullptr, nullptr, &bytes);
		D3D12_HEAP_PROPERTIES heap = {};
		heap.Type = D3D12_HEAP_TYPE_READBACK;
		D3D12_RESOURCE_DESC buffer = {};
		buffer.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
		buffer.Width = bytes;
		buffer.Height = 1;
		buffer.DepthOrArraySize = 1;
		buffer.MipLevels = 1;
		buffer.SampleDesc.Count = 1;
		buffer.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
		if (FAILED(g_device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &buffer, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&g_dump_buffer[i]))))
			return false;
		use[i] = pictures[i];
	}
	for (int i = 0; i < 6; i++)
	{
		if (use[i] == nullptr)
			continue;
		// (The fourth is the warped picture, which is a copy's source as it is.)
		D3D12_RESOURCE_BARRIER barrier = transition(use[i], REST, D3D12_RESOURCE_STATE_COPY_SOURCE);
		if (i != 3)
			list->ResourceBarrier(1, &barrier);
		D3D12_TEXTURE_COPY_LOCATION source = {}, target = {};
		source.pResource = use[i];
		source.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
		target.pResource = g_dump_buffer[i].Get();
		target.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
		target.PlacedFootprint = g_dump_print[i];
		list->CopyTextureRegion(&target, 0, 0, 0, &source, nullptr);
		barrier = transition(use[i], D3D12_RESOURCE_STATE_COPY_SOURCE, REST);
		if (i != 3)
			list->ResourceBarrier(1, &barrier);
	}
	return true;
}

static void dump_write()
{
	// Each file: which of the five pictures, and what of it (0 its colour; 1 its alpha, as grey; 2 the depth as it is).
	// (The alpha of the frame with the HUD and of the frame without: to see whether the game leaves the HUD's own
	// cover there.)
	static const struct { int of; int what; const wchar_t *name; } files[10] = {{2, 0, L"framewarp-dump-cover-colour.bmp"}, {0, 0, L"framewarp-dump-shown.bmp"}, {1, 0, L"framewarp-dump-scene.bmp"},
		{2, 1, L"framewarp-dump-cover.bmp"}, {3, 0, L"framewarp-dump-warped.bmp"}, {4, 2, L"framewarp-dump-depth.bin"}, {0, 1, L"framewarp-dump-shown-alpha.bmp"},
		{1, 1, L"framewarp-dump-scene-alpha.bmp"}, {5, 0, L"framewarp-dump-layer.bmp"}, {5, 1, L"framewarp-dump-layer-alpha.bmp"}};
	int written = 0;
	uint32_t depth_size[2] = {};
	void *maps[6] = {};
	for (int i = 0; i < 6; i++)
		if (g_dump_buffer[i] == nullptr || FAILED(g_dump_buffer[i]->Map(0, nullptr, &maps[i])))
			maps[i] = nullptr;
	// The alpha of the first two: the least, the most and the mean (of 255).
	uint32_t alpha_least[2] = {255, 255}, alpha_most[2] = {}, alpha_sizes[2][2] = {};
	double alpha_mean[2] = {};
	for (int i = 0; i < 2; i++)
	{
		if (maps[i] == nullptr)
			continue;
		const uint32_t width = g_dump_print[i].Footprint.Width, height = g_dump_print[i].Footprint.Height, pitch = g_dump_print[i].Footprint.RowPitch;
		uint64_t sum = 0;
		for (uint32_t y = 0; y < height; y++)
		{
			const uint8_t *from = static_cast<const uint8_t *>(maps[i]) + g_dump_print[i].Offset + static_cast<size_t>(y) * pitch;
			for (uint32_t x = 0; x < width; x++)
			{
				const uint32_t alpha = from[x * 4 + 3];
				alpha_least[i] = std::min(alpha_least[i], alpha);
				alpha_most[i] = std::max(alpha_most[i], alpha);
				sum += alpha;
			}
		}
		alpha_mean[i] = width != 0 && height != 0 ? static_cast<double>(sum) / width / height : 0.0;
		alpha_sizes[i][0] = static_cast<uint32_t>(g_dump_print[i].Footprint.Format);
		alpha_sizes[i][1] = width;
	}
	for (const auto &one : files)
	{
		const int i = one.of;
		const uint32_t width = g_dump_print[i].Footprint.Width, height = g_dump_print[i].Footprint.Height, pitch = g_dump_print[i].Footprint.RowPitch;
		void *const map = maps[i];
		if (map == nullptr)
			continue;
		if (FILE *file = _wfsopen(beside(one.name).c_str(), L"wb", _SH_DENYWR))
		{
			if (one.what == 2)
			{
				for (uint32_t y = 0; y < height; y++)
					fwrite(static_cast<const uint8_t *>(map) + g_dump_print[i].Offset + static_cast<size_t>(y) * pitch, 4, width, file);
				depth_size[0] = width;
				depth_size[1] = height;
			}
			else
			{
				BITMAPFILEHEADER head = {};
				BITMAPINFOHEADER info = {};
				head.bfType = 0x4D42;
				head.bfOffBits = sizeof(head) + sizeof(info);
				head.bfSize = head.bfOffBits + width * height * 3;
				info.biSize = sizeof(info);
				info.biWidth = static_cast<LONG>(width);
				info.biHeight = -static_cast<LONG>(height);
				info.biPlanes = 1;
				info.biBitCount = 24;
				fwrite(&head, sizeof(head), 1, file);
				fwrite(&info, sizeof(info), 1, file);
				std::vector<uint8_t> line((width * 3 + 3) & ~3u);
				for (uint32_t y = 0; y < height; y++)
				{
					const uint8_t *from = static_cast<const uint8_t *>(map) + g_dump_print[i].Offset + static_cast<size_t>(y) * pitch;
					for (uint32_t x = 0; x < width; x++)
					{
						const bool grey = one.what == 1;
						line[x * 3 + 0] = from[x * 4 + (grey ? 3 : 2)];
						line[x * 3 + 1] = from[x * 4 + (grey ? 3 : 1)];
						line[x * 3 + 2] = from[x * 4 + (grey ? 3 : 0)];
					}
					fwrite(line.data(), 1, line.size(), file);
				}
			}
			fclose(file);
			written++;
		}
	}
	for (int i = 0; i < 6; i++)
	{
		if (maps[i] != nullptr)
			g_dump_buffer[i]->Unmap(0, nullptr);
		g_dump_buffer[i].Reset();
	}
	say("Frame Warp: the alpha of the frame with its HUD (format %u): %u to %u of 255, mean %.2f; of the frame without (format %u): %u to %u, mean %.2f",
		alpha_sizes[0][0], alpha_least[0], alpha_most[0], alpha_mean[0], alpha_sizes[1][0], alpha_least[1], alpha_most[1], alpha_mean[1]);
	DeleteFileW(beside(L"framewarp-dump.on").c_str());
	// (The same, under a name only builds that write the alpha go by.)
	DeleteFileW(beside(L"framewarp-dump-alpha.on").c_str());
	DeleteFileW(beside(L"framewarp-dump-made.on").c_str());
	if (g_dump_made)
		say("Frame Warp: those pictures are of a picture frame generation made");
	g_dump_made = false;
	say("Frame Warp: the pictures of one warp (by %.3f degrees) are written next to the add-on: %d of 10 (the last two: the game's own HUD layer and its alpha, if there is one); depth %ux%u, a point z metres away has depth %.9g + %.9g / z",
		g_dump_angle * 57.29577951308232, written, depth_size[0], depth_size[1], g_dump_projection[0], g_dump_projection[1]);
}static uint64_t g_present_simulated_us = 0;
static std::atomic<uint64_t> g_lag_sum_us{0}, g_lag_count{0}, g_lag_most_us{0}, g_behind_sum{0};
static HANDLE g_sent_event = nullptr;

static void open_gate(uint64_t gate)
{
	EnterCriticalSection(&g_late_lock);
	if (g_gate != nullptr && g_gate->GetCompletedValue() < gate)
		g_gate->Signal(gate);
	LeaveCriticalSection(&g_late_lock);
}

// The warps as the card ran them: by how much, and by how much they would have been had their frames not been drawn
// ahead (from the game's own camera to the same aim). (Under g_late_lock.)
struct Final
{
	uint64_t count = 0;
	double sum = 0, most = 0, bare_sum = 0, bare_most = 0;
};
static Final g_final;

// The report the warp is aimed by: the newest, or with an input delay the newest that had come that long ago; never
// one older than `floor`, the one the game drew the frame from (the frame is not turned back past its own camera).
// A picture frame generation made has a camera of its own, between two of the game's: for it `floor` is the report
// the game drew the frame before from, and the mouse is not looked up earlier than `floor_us`, the time its camera
// is of.
static uint64_t report_to_aim_by(uint64_t newest, uint64_t floor, uint64_t now, uint64_t further_us = 0, uint64_t floor_us = 0)
{
	const uint64_t delay = static_cast<uint64_t>(std::clamp(g_input_delay_ms.load(std::memory_order_relaxed), 0, INPUT_DELAY_MOST)) * 1000 + further_us;
	if (delay == 0 || now < delay)
		return newest;
	const uint64_t aim_us = std::max(now - delay, floor_us);
	uint64_t report = newest;
	for (uint64_t steps = 0; report > floor && steps < ARRIVED - 2 && g_arrived[report % ARRIVED].us > aim_us; steps++)
		report--;
	return report;
}

// Clean fast turns: the camera to show in place of `wanted`.
static Axes clean_aim(const Own &own, const Axes &wanted)
{
	if (!(own.clean > 0))
		return wanted;
	const double by[2] = {wrapped(heading_of(wanted.fwd) - heading_of(own.rendered.fwd)), pitch_of(wanted.fwd) - pitch_of(own.rendered.fwd)};
	const double held[2] = {held_turn(by[0], own.lead[0], own.clean), held_turn(by[1], own.lead[1], own.clean)};
	return held[0] == by[0] && held[1] == by[1] ? wanted : turned(wanted, held[0] - by[0], held[1] - by[1]);
}

// The warp's cameras once more, with the mouse as it is now (or as it was the input delay ago). (Under g_late_lock.)
static bool aim_again(Own &own, uint64_t now, uint64_t *selected = nullptr)
{
	if (!own.again || own.map == nullptr)
		return false;
	double turn[2] = {own.turn[0], own.turn[1]};
	uint64_t used = 0;
	// The stick, by now (see "The stick").
	double sticked[2] = {own.stick_was[0], own.stick_was[1]};
	if (own.stick)
	{
		double at[2];
		stick_at(stick_aim_us(now, own.earlier_us, own.stick_floor_us), at);
		sticked[0] = at[0] - own.stick_base[0];
		sticked[1] = at[1] - own.stick_base[1];
		turn[0] += sticked[0] - own.stick_was[0];
		turn[1] += sticked[1] - own.stick_was[1];
	}
	if (own.again_mouse)
	{
		const uint64_t newest = g_arrived_count.load(std::memory_order_acquire);
		used = report_to_aim_by(newest, own.took, now, own.earlier_us, own.floor_us);
		const Arrived &latest = g_arrived[used % ARRIVED];
		const double counts[2] = {static_cast<double>(latest.sum_x - own.base[0]), static_cast<double>(latest.sum_y - own.base[1])};
		const double steepest = 1.4, pitch = pitch_of(own.axes.fwd), game_pitch = pitch - own.lead[1];
		turn[0] = own.per_count[0] * counts[0] + sticked[0] - own.lead[0];
		turn[1] = own.per_count[1] * counts[1] + sticked[1];
		turn[1] = (std::fabs(game_pitch) < steepest ? std::clamp(game_pitch + turn[1], -steepest, steepest) : game_pitch) - pitch;
	}
	const Axes wanted = turned(own.axes, turn[0], turn[1]);
	// (Too far: the cameras stay as they were written at the present.)
	if (!(between(own.axes.fwd, wanted.fwd) < 0.6))
		return false;
	const Axes target = own.extra ? wanted : clean_aim(own, wanted);
	float rendered[16], aimed[16], both[32];
	// To where the newest camera the game has handed over stands by now.
	double moved[3] = {};
	if (own.place)
	{
		Next next;
		{
			std::lock_guard<std::mutex> hold(g_next_lock);
			next = g_next;
		}
		if (own.any_distance)
		{
			for (int i = 0; i < 3 && next.serial != 0; i++)
				moved[i] = next.pos[i] - own.pos[i];
		}
		else if (next.serial > own.handed)
			stepped(own.pos, next.pos, moved);
	}
	views::displacement(own.profile,own.rendered,target,moved);
	world_to_view(own.rendered, rendered);
	world_to_view_at(target, moved, aimed);
	Latewarp::buildMatrixBuffer(both, aimed, own.clip_aimed[5] != 0 ? own.clip_aimed : own.view_to_clip, rendered, own.view_to_clip);
	memcpy(own.map, both, sizeof(both));
	own.aimed_us = now;
	if (selected && own.again_mouse)
		*selected = used;
	rec("A,%llu,%llu,%llu,%.7f,%.7f,%d\n", now, own.handed, used, turn[0], turn[1], own.extra ? 1 : 0);
	if (own.extra)
		return true;
	const double by = between(own.axes.fwd, target.fwd), bare = between(turned(own.axes, -own.lead[0], -own.lead[1]).fwd, wanted.fwd);
	g_final.count++;
	g_final.sum += by;
	g_final.most = std::max(g_final.most, by);
	g_final.bare_sum += bare;
	g_final.bare_most = std::max(g_final.bare_most, bare);
	own.moving = own.moving || now - g_last_report_us.load(std::memory_order_relaxed) < 30000;
	return true;
}

static DWORD WINAPI watch_the_card(void *)
{
	SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_TIME_CRITICAL);
	const HANDLE finished = CreateEventW(nullptr, FALSE, FALSE, nullptr);
	uint64_t seen = 0, since = now_us(), game_sum = 0, game_count = 0, warp_sum = 0, warp_count = 0;
	for (;;)
	{
		WaitForSingleObject(g_sent_event, 500);
		const uint64_t sent = g_sent_known.load();
		ID3D12Fence *fence = g_fence.Get();
		if (fence == nullptr || finished == nullptr)
			continue;
		while (seen < sent)
		{
			const uint64_t next = seen + 1;
			// (Found done already, and not the newest: when it was done is not known.)
			bool timed = true;
			if (fence->GetCompletedValue() < next)
			{
				if (FAILED(fence->SetEventOnCompletion(next, finished)) || WaitForSingleObject(finished, 1000) != WAIT_OBJECT_0)
					break;
			}
			else if (next < sent)
				timed = false;
			seen = next;
			const uint64_t done = now_us(), simulated = g_sent_simulated_us[seen % 64].load();
			const uint8_t kind = g_sent_kind[seen % 64].load();
			Own &own = g_own[g_sent_slot[seen % 64].load() % 4];
			if (kind == 1)
			{
				// The card has the game's frame done and waits at the gate: the cameras once more, and on.
				const uint64_t gate = g_sent_gate[seen % 64].load();
				EnterCriticalSection(&g_late_lock);
				if (g_gate != nullptr && g_gate->GetCompletedValue() < gate)
				{
					uint64_t selected = 0;
					if (aim_again(own, done, &selected))
					{
						if (selected && g_sent_kind[(seen + 1) % 64].load() == 2)
							g_warp_report[(seen + 1) % 64].store(selected, std::memory_order_release);
						g_late_count++;
						g_late_sum_us += done - own.handed_us;
					}
					if (own.camera_us != 0 && done > own.camera_us && done - own.camera_us < 200000)
					{
						const uint64_t reach = done - own.camera_us, before = g_reach_us.load(std::memory_order_relaxed);
						g_reach_us.store(before == 0 ? reach : static_cast<uint64_t>(static_cast<double>(before) + (static_cast<double>(reach) - static_cast<double>(before)) * 0.05),
							std::memory_order_relaxed);
						own.camera_us = 0;
					}
					g_gate->Signal(gate);
				}
				LeaveCriticalSection(&g_late_lock);
				continue;
			}
			if (timed)
				g_completed_us[seen % 64].store(done, std::memory_order_release);
			if (kind == 2 && timed)
			{
				EnterCriticalSection(&g_late_lock);
				const uint64_t aimed = own.aimed_us;
				const bool moving = own.moving;
				LeaveCriticalSection(&g_late_lock);
				const uint64_t lag = done - aimed;
				if (done > aimed && lag < 1000000)
				{
					g_lag_sum_us += lag;
					g_lag_count++;
					if (lag > g_lag_most_us.load())
						g_lag_most_us = lag;
					if (moving)
					{
						warp_sum += lag;
						warp_count++;
					}
				}
			}
			if (timed && simulated != 0 && done > simulated && done - simulated < 1000000)
			{
				game_sum += done - simulated;
				game_count++;
			}
			if (done - since >= 500000)
			{
				if (game_count != 0)
				{
					g_osd_game_ms = static_cast<float>(game_sum / 1e3 / game_count);
					g_game_delay_us = game_sum / game_count;
				}
				if (warp_count >= 3)
				{
					g_osd_warp_ms = static_cast<float>(warp_sum / 1e3 / warp_count);
				}
				since = done;
				game_sum = game_count = warp_sum = warp_count = 0;
			}
		}
	}
}

// A gate the watching thread has not opened in a quarter of a second is opened here: the card is never left waiting.
static void open_stale_gates(uint64_t now)
{
	if (g_gate == nullptr)
		return;
	const uint64_t open = g_gate->GetCompletedValue();
	for (uint64_t gate = g_gates; gate > open && g_gates - gate < 60; gate--)
	{
		if (now - g_gate_at_us[gate % 64] < 250000)
			continue;
		open_gate(gate);
		g_gates_forced++;
		break;
	}
}
static void wait_for(uint64_t value)
{
	if (g_fence == nullptr || g_fence->GetCompletedValue() >= value)
		return;
	if (SUCCEEDED(g_fence->SetEventOnCompletion(value, g_done)))
		WaitForSingleObject(g_done, 2000);
}

// --- Frames of the add-on's own, between the game's -----------------------------

// The game's newest finished frame is warped once more, to where the mouse
// points by then, and shown, a number of times before the game's next frame is
// finished. No new picture of the world is made: only the turn (and the walk)
// is newer. This is the add-on's own; NVIDIA's Frame Warp in THE FINALS warps
// each frame once. Each such frame is one more of NVIDIA's warps of the same
// inputs.
//
// Measured in Cyberpunk 2077: work handed to the game's own queue is done by
// the card about 11 ms later (behind the game's frame), work handed to a queue
// of the add-on's own about 1.6 ms later. And the game names the swap chain's
// next buffer a frame's work before the card fills it. So these frames go
// through a queue of the add-on's own to a swap chain of its own, in a window
// of its own that covers the game's and lets the mouse through. Every frame
// seen is then the add-on's: the game's frames that are not warped are shown
// there as the game made them.
static std::atomic<int> g_extra_fps{0};
// (The most that can be asked for by number. One more than it: no limit, each is sent as soon as the card has the one before done.)
static const int EXTRA_MOST = 1000;
static std::atomic<bool> g_menu_open{false}, g_over_showing{false};
// A test, from a file framewarp-layer-test.txt beside the add-on (looked up a few times a second), of what it is about
// these frames that makes the game's own frames older: 1: the frames between the game's are warped on the card but not
// shown; 2: they are shown but not warped (the warp of the game's frame, again); 3: there are none; 5: the layer is a
// small square in the corner of the game's window; 6: the layer is presented to but hidden; 7: the game's frames are not
// held back. (Measured with 1: the game's frames as fresh as without the layer; with 2: as old as with all of it. So it
// is the showing, not the warps' work on the card.)
//
// While the layer is shown, the game's frame is not handed on before the card has the one before done (the add-on's
// own; not NVIDIA's). Measured at 2560x1440, 56 to 58 frames a second, 250 to 290 a second shown: without it the card
// had each of the game's frames whole 46 to 49 ms after its present, with 4 earlier steps unfinished at the hand-over,
// and the warps were by 3.2 to 4.2 degrees on average; with it 18.7 ms, none unfinished, 0.75 to 1.2 degrees, and the
// game's frames a second the same. Each frame is held 7 to 8 ms.
static std::atomic<int> g_layer_test{0};
// The game's frames a second and the frames a second shown (the layer's, while it is over the game), for the counters,
// over a second. A time the layer had nothing new to show (the aim as it was) counts as shown: the picture on the screen
// was the one a new frame would have been. Counting only new pictures, the number went up and down with the mouse.
static std::atomic<float> g_fps_base{0}, g_fps_shown{0};
// The game's own frames a second: without the pictures frame generation makes of them.
static std::atomic<float> g_fps_game{0};
// The counters on screen (the menu's Advanced part): the small ones not shown, and a big one on black.
static std::atomic<bool> g_osd_hide{false}, g_osd_big{false};
// The presents that were the first of one of the game's frames.
static std::atomic<uint64_t> g_game_frames{0};
static std::atomic<HWND> g_over_window{nullptr};
// NVIDIA's runtime, used by one thread at a time; and a count that goes up when the picture's textures are let go.
static std::mutex g_ngx_lock;
static std::atomic<uint64_t> g_epoch{0};

// One of the game's frames as it was taken at its present: what it takes to show it, and to warp it once more.
struct Taken
{
	bool warp = false;
	uint64_t epoch = 0, at_us = 0, ready = 0;
	// (Its pictures are whole once the card has passed `ready` on this fence.)
	ComPtr<ID3D12Fence> fence;
	WarpInputs in;
	float both[32] = {}, rendered[16] = {}, aimed[16] = {}, view_to_clip[16] = {};
	Own aim;
	ComPtr<ID3D12Resource> colour, depth, hudless, ui, mask;
	uint32_t width = 0, height = 0;
	DXGI_FORMAT format = DXGI_FORMAT_UNKNOWN;
};
static std::mutex g_taken_lock;
static std::deque<Taken> g_queue_of_taken;
// (The thread that presents.)
static bool g_taken_now = false;

struct Over
{
	std::atomic<uint64_t> shown{0}, warped{0}, plain{0}, same{0}, busy{0}, failed{0}, taken{0}, dropped{0}, timed{0}, lag_sum_us{0}, lag_most_us{0}, present_most_us{0};
	// Warped but not shown, shown again but not warped (the test), and how long after its present the card had each of the game's frames whole.
	std::atomic<uint64_t> unseen{0}, again{0}, age_sum_us{0}, age_most_us{0}, held{0}, held_sum_us{0}, presents{0};
};
static Over g_over;

// The aim of a warp, for one more warp of the same frame.
static void copy_aim(Own &to, const Own &from)
{
	to.profile = from.profile;
	to.axes = from.axes;
	memcpy(to.view_to_clip, from.view_to_clip, sizeof(to.view_to_clip));
	memcpy(to.per_count, from.per_count, sizeof(to.per_count));
	memcpy(to.base, from.base, sizeof(to.base));
	to.rendered = from.rendered;
	to.earlier_us = from.earlier_us;
	to.floor_us = from.floor_us;
	memcpy(to.clip_aimed, from.clip_aimed, sizeof(to.clip_aimed));
	to.any_distance = from.any_distance;
	to.took = from.took;
	memcpy(to.turn, from.turn, sizeof(to.turn));
	to.place = from.place;
	to.handed = from.handed;
	memcpy(to.pos, from.pos, sizeof(to.pos));
	memcpy(to.lead, from.lead, sizeof(to.lead));
	to.again = from.again;
	to.again_mouse = from.again_mouse;
	to.stick = from.stick;
	memcpy(to.stick_base, from.stick_base, sizeof(to.stick_base));
	memcpy(to.stick_was, from.stick_was, sizeof(to.stick_was));
	to.stick_floor_us = from.stick_floor_us;
	to.simulated_us = from.simulated_us;
}

// Each frame's pictures are in textures of their own, three in turn: the frame being shown keeps its own while the
// game's next are written. (The thread that presents, once for each frame taken.)
static void turn_pictures()
{
	std::swap(g_colour, g_colour_before[0]);
	std::swap(g_colour_before[0], g_colour_before[1]);
	std::swap(g_cover, g_cover_before[0]);
	std::swap(g_cover_before[0], g_cover_before[1]);
	std::swap(g_mask, g_mask_before[0]);
	std::swap(g_mask_before[0], g_mask_before[1]);
}

// A frame of the game's that is not warped (the mouse still, a menu): taken as it is. (The thread that presents.)
static ComPtr<ID3D12GraphicsCommandList> g_plain_list;
static ID3D12CommandList *g_plain_inside = nullptr;
static thread_local bool t_making_plain = false;
// (And the list the HUD is laid on with.)
static ID3D12CommandList *g_bare_inside = nullptr;
static thread_local bool t_making_bare = false;
static ComPtr<ID3D12CommandAllocator> g_plain_allocator[4];
static uint64_t g_plain_sent_of[4] = {}, g_plain_sent = 0, g_plains = 0;
static ComPtr<ID3D12Fence> g_plain_fence;

static void take_plain(reshade::api::command_queue *queue, reshade::api::swapchain *swapchain)
{
	if (swapchain->get_device()->get_api() != reshade::api::device_api::d3d12)
		return;
	ID3D12Resource *back = reinterpret_cast<ID3D12Resource *>(swapchain->get_current_back_buffer().handle);
	ID3D12CommandQueue *native_queue = reinterpret_cast<ID3D12CommandQueue *>(queue->get_native());
	ID3D12Device *device = g_list_device.Get();
	// (The picture's textures are made at the first warp: none taken before that.)
	if (back == nullptr || native_queue == nullptr || device == nullptr || g_output == nullptr || g_done == nullptr)
		return;
	const D3D12_RESOURCE_DESC desc = back->GetDesc();
	const uint64_t like[3] = {desc.Width, desc.Height, static_cast<uint64_t>(desc.Format)};
	if (memcmp(like, g_picture_like, sizeof(like)) != 0)
		return;
	if (g_plain_list == nullptr)
	{
		if (g_plain_fence != nullptr || FAILED(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&g_plain_fence))))
			return;
		for (ComPtr<ID3D12CommandAllocator> &allocator : g_plain_allocator)
			if (FAILED(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&allocator))))
				return;
		ComPtr<ID3D12GraphicsCommandList> list;
		t_making_plain = true;
		const HRESULT made = device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, g_plain_allocator[0].Get(), nullptr, IID_PPV_ARGS(&list));
		t_making_plain = false;
		if (FAILED(made))
			return;
		list->Close();
		if (g_plain_inside == nullptr)
			g_plain_inside = list.Get();
		g_plain_list = list;
	}
	const DXGI_FORMAT written = g_output->GetDesc().Format;
	turn_pictures();
	if (g_colour == nullptr && (g_colour = texture(written, desc.Width, desc.Height, D3D12_RESOURCE_FLAG_NONE)) == nullptr)
		return;
	const int slot = static_cast<int>(g_plains++ % 4);
	if (g_plain_fence->GetCompletedValue() < g_plain_sent_of[slot] && SUCCEEDED(g_plain_fence->SetEventOnCompletion(g_plain_sent_of[slot], g_done)))
		WaitForSingleObject(g_done, 2000);
	if (FAILED(g_plain_allocator[slot]->Reset()) || FAILED(g_plain_list->Reset(g_plain_allocator[slot].Get(), nullptr)))
		return;
	ID3D12GraphicsCommandList *list = g_plain_list.Get();
	D3D12_RESOURCE_BARRIER barriers[2] = {transition(back, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_COPY_SOURCE),
		transition(g_colour.Get(), REST, D3D12_RESOURCE_STATE_COPY_DEST)};
	list->ResourceBarrier(2, barriers);
	list->CopyResource(g_colour.Get(), back);
	barriers[0] = transition(back, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_PRESENT);
	barriers[1] = transition(g_colour.Get(), D3D12_RESOURCE_STATE_COPY_DEST, REST);
	list->ResourceBarrier(2, barriers);
	if (FAILED(list->Close()))
		return;
	ID3D12CommandList *lists[] = {g_plain_inside};
	native_queue->ExecuteCommandLists(1, lists);
	g_plain_sent_of[slot] = ++g_plain_sent;
	native_queue->Signal(g_plain_fence.Get(), g_plain_sent);
	Taken taken;
	taken.epoch = g_epoch.load();
	taken.at_us = now_us();
	taken.fence = g_plain_fence;
	taken.ready = g_plain_sent;
	taken.colour = g_colour;
	taken.width = static_cast<uint32_t>(desc.Width);
	taken.height = desc.Height;
	taken.format = written;
	std::lock_guard<std::mutex> hold(g_taken_lock);
	g_queue_of_taken.push_back(std::move(taken));
	g_taken_now = true;
}

// The add-on's own thread, queue, window and swap chain.
static ComPtr<ID3D12GraphicsCommandList> g_extra_list;
static ID3D12CommandList *g_extra_inside = nullptr;
static thread_local bool t_making_extra = false;
static ComPtr<ID3D12CommandAllocator> g_extra_allocator;
static Own *g_extra_own = nullptr;
static ComPtr<ID3D12CommandQueue> g_over_queue;
static ComPtr<ID3D12Fence> g_over_fence;
static std::atomic<uint64_t> g_over_sent{0};

static bool over_objects()
{
	if (g_extra_list != nullptr)
		return true;
	static bool tried = false;
	ID3D12Device *device = g_list_device.Get();
	if (tried || device == nullptr || g_device == nullptr)
		return false;
	tried = true;
	g_extra_own = new Own;
	D3D12_COMMAND_QUEUE_DESC queue = {};
	queue.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
	queue.Priority = D3D12_COMMAND_QUEUE_PRIORITY_HIGH;
	D3D12_HEAP_PROPERTIES heap = {};
	heap.Type = D3D12_HEAP_TYPE_UPLOAD;
	D3D12_RESOURCE_DESC desc = {};
	desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
	desc.Width = 256;
	desc.Height = 1;
	desc.DepthOrArraySize = 1;
	desc.MipLevels = 1;
	desc.SampleDesc.Count = 1;
	desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
	void *map = nullptr;
	if (FAILED(g_device->CreateCommandQueue(&queue, IID_PPV_ARGS(&g_over_queue))) ||
		FAILED(g_device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&g_over_fence))) ||
		FAILED(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&g_extra_allocator))) ||
		FAILED(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr,
			IID_PPV_ARGS(&g_extra_own->buffer))) ||
		FAILED(g_extra_own->buffer->Map(0, nullptr, &map)))
	{
		say("Frame Warp extra: the add-on's own queue could not be made");
		return false;
	}
	g_extra_own->map = static_cast<float *>(map);
	g_extra_own->extra = true;
	t_making_extra = true;
	ComPtr<ID3D12GraphicsCommandList> list;
	const HRESULT made = device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, g_extra_allocator.Get(), nullptr, IID_PPV_ARGS(&list));
	t_making_extra = false;
	if (FAILED(made))
		return false;
	list->Close();
	if (g_extra_inside == nullptr)
		g_extra_inside = list.Get();
	g_extra_list = list;
	say("Frame Warp extra: the add-on has a queue of its own on the card");
	return true;
}

// The game's frames a second and the frames a second shown, written on the layer (ReShade's own counter is drawn on the
// game's frames, which are under it). (The buffer is the big counter's size; the small one is written in a corner of it.)
static const UINT LABEL_WIDTH = 768, LABEL_HEIGHT = 320, LABEL_SMALL_WIDTH = 320, LABEL_SMALL_HEIGHT = 92;

// The big counter (the menu's Advanced part). Its words and digits are painted once, by GDI, into one picture. What
// it shows is then put together out of pieces of that picture: by ReShade on the game's own frames, and copied piece
// by piece into the layer's label while the layer is shown.
struct Piece
{
	int x = 0, y = 0, w = 0, h = 0;
};
enum
{
	NAME_FPS,
	NAME_BASE,
	NAME_GEN,
	NAME_SHOWN,
	NAME_PC,
	NAME_GPU,
	NAMES
};
static const UINT ATLAS_WIDTH = 640, ATLAS_HEIGHT = 448;
static const int BIG_PAD_X = 32, BIG_PAD_Y = 18, BIG_GAP = 44, BIG_UNIT_GAP = 11;
static const int BIG_HEADER = 32;

// The setting is part of the age of the selected mouse report. Display it
// separately so it stays visible at idle without adding it to latency twice.
static int overlay_delay()
{
	return g_on.load() && !g_gave_up.load() ? std::clamp(g_input_delay_ms.load(), 0, INPUT_DELAY_MOST) : -1;
}
struct Big
{
	bool ready = false;
	// (Red, green, blue and all of alpha, a byte each.)
	std::vector<uint32_t> pixels;
	Piece digit[10], dash, point, names[NAMES], ms;
	Piece status[2], delay, inactive, small_ms, small_digit[10];
	// A digit's width, a row's height, the whole width; where the letters stand in a piece.
	int cell = 0, row = 0, width = 0, value_ascent = 0, name_ascent = 0;
};
static Big g_big;
static std::once_flag g_big_once;

static bool big_ready()
{
	std::call_once(g_big_once, [] {
		const HDC dc = CreateCompatibleDC(nullptr);
		BITMAPINFO info = {};
		info.bmiHeader.biSize = sizeof(info.bmiHeader);
		info.bmiHeader.biWidth = ATLAS_WIDTH;
		info.bmiHeader.biHeight = -static_cast<LONG>(ATLAS_HEIGHT);
		info.bmiHeader.biPlanes = 1;
		info.bmiHeader.biBitCount = 32;
		info.bmiHeader.biCompression = BI_RGB;
		void *memory = nullptr;
		const HBITMAP bitmap = dc != nullptr ? CreateDIBSection(dc, &info, DIB_RGB_COLORS, &memory, nullptr, 0) : nullptr;
		const HFONT value = CreateFontW(-58, 0, 0, 0, FW_BOLD, FALSE, FALSE, FALSE, DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, ANTIALIASED_QUALITY,
			DEFAULT_PITCH | FF_SWISS, L"Segoe UI");
		const HFONT name = CreateFontW(-26, 0, 0, 0, FW_SEMIBOLD, FALSE, FALSE, FALSE, DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, ANTIALIASED_QUALITY,
			DEFAULT_PITCH | FF_SWISS, L"Segoe UI");
		const HFONT header = CreateFontW(-19, 0, 0, 0, FW_BOLD, FALSE, FALSE, FALSE, DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, ANTIALIASED_QUALITY,
			DEFAULT_PITCH | FF_SWISS, L"Segoe UI");
		if (bitmap != nullptr && memory != nullptr && value != nullptr && name != nullptr && header != nullptr)
		{
			const HGDIOBJ bitmap_before = SelectObject(dc, bitmap);
			memset(memory, 0, ATLAS_WIDTH * ATLAS_HEIGHT * 4);
			SetBkMode(dc, TRANSPARENT);
			// The digits (and a dash, for a number not known yet), each in a cell of the widest's width: white.
			const HGDIOBJ font_before = SelectObject(dc, value);
			TEXTMETRICW metrics = {};
			GetTextMetricsW(dc, &metrics);
			const int value_height = metrics.tmHeight;
			g_big.value_ascent = metrics.tmAscent;
			SetTextColor(dc, RGB(255, 255, 255));
			int cell = 0;
			for (wchar_t c = L'0'; c <= L'9'; c++)
			{
				SIZE size = {};
				GetTextExtentPoint32W(dc, &c, 1, &size);
				cell = std::max(cell, static_cast<int>(size.cx));
			}
			cell += 2;
			int x = 2, y = 2;
			for (int i = 0; i <= 11; i++)
			{
				const wchar_t c = i < 10 ? static_cast<wchar_t>(L'0' + i) : i == 10 ? L'-' : L'.';
				SIZE size = {};
				GetTextExtentPoint32W(dc, &c, 1, &size);
				const int width = i == 11 ? static_cast<int>(size.cx) : cell;
				TextOutW(dc, x + (width - static_cast<int>(size.cx)) / 2, y, &c, 1);
				(i < 10 ? g_big.digit[i] : i == 10 ? g_big.dash : g_big.point) = {x, y, width, value_height};
				x += width + 2;
			}
			// The words, one under the other: grey, smaller, a little apart.
			SelectObject(dc, name);
			GetTextMetricsW(dc, &metrics);
			g_big.name_ascent = metrics.tmAscent;
			SetTextColor(dc, RGB(150, 158, 172));
			SetTextCharacterExtra(dc, 1);
			static const wchar_t *const WORDS[NAMES + 1] = {L"FPS", L"BASE FPS", L"FRAME GEN FPS", L"SHOWN FPS", L"TURN LATENCY", L"TURN TO GPU", L"ms"};
			y += value_height + 4;
			int widest = 0;
			for (int i = 0; i <= NAMES; i++)
			{
				const int length = static_cast<int>(wcslen(WORDS[i]));
				SIZE size = {};
				GetTextExtentPoint32W(dc, WORDS[i], length, &size);
				TextOutW(dc, 2, y, WORDS[i], length);
				(i < NAMES ? g_big.names[i] : g_big.ms) = {2, y, static_cast<int>(size.cx) + 2, static_cast<int>(metrics.tmHeight)};
				if (i < NAMES)
					widest = std::max(widest, static_cast<int>(size.cx) + 2);
				y += metrics.tmHeight + 2;
			}
			SelectObject(dc, header);
			GetTextMetricsW(dc, &metrics);
			int left = 2;
			const auto part = [&](const wchar_t *word) {
				const int length = static_cast<int>(wcslen(word));
				SIZE size = {};
				GetTextExtentPoint32W(dc, word, length, &size);
				TextOutW(dc, left, y, word, length);
				const Piece piece{left, y, static_cast<int>(size.cx), static_cast<int>(metrics.tmHeight)};
				left += piece.w + 4;
				return piece;
			};
			SetTextColor(dc, RGB(102, 230, 174));
			g_big.status[1] = part(L"FRAME WARP ON");
			SetTextColor(dc, RGB(255, 178, 115));
			g_big.status[0] = part(L"FRAME WARP OFF");
			y += metrics.tmHeight + 2;
			left = 2;
			SetTextColor(dc, RGB(178, 188, 204));
			g_big.delay = part(L"INPUT DELAY");
			g_big.inactive = part(L"DELAY INACTIVE");
			g_big.small_ms = part(L"ms");
			for (int i = 0; i < 10; ++i)
			{
				const wchar_t digit[] = {static_cast<wchar_t>(L'0' + i), 0};
				g_big.small_digit[i] = part(digit);
			}
			y += metrics.tmHeight + 2;
			GdiFlush();
			g_big.cell = cell;
			g_big.row = value_height - 4;
			g_big.width = BIG_PAD_X + widest + BIG_GAP + 4 * cell + BIG_UNIT_GAP + g_big.ms.w + BIG_PAD_X;
			const uint32_t *const bits = static_cast<const uint32_t *>(memory);
			g_big.pixels.resize(ATLAS_WIDTH * ATLAS_HEIGHT);
			for (UINT i = 0; i < ATLAS_WIDTH * ATLAS_HEIGHT; i++)
				g_big.pixels[i] = ((bits[i] >> 16) & 255) | (bits[i] & 0xFF00) | ((bits[i] & 255) << 16) | 0xFF000000u;
			g_big.ready = x <= static_cast<int>(ATLAS_WIDTH) && y <= static_cast<int>(ATLAS_HEIGHT) && g_big.width <= static_cast<int>(LABEL_WIDTH) &&
				left <= static_cast<int>(ATLAS_WIDTH) && BIG_PAD_Y * 2 + BIG_HEADER + 3 * g_big.row + 4 <= static_cast<int>(LABEL_HEIGHT);
			SelectObject(dc, font_before);
			SelectObject(dc, bitmap_before);
		}
		if (value != nullptr)
			DeleteObject(value);
		if (name != nullptr)
			DeleteObject(name);
		if (header != nullptr)
			DeleteObject(header);
		if (bitmap != nullptr)
			DeleteObject(bitmap);
		if (dc != nullptr)
			DeleteDC(dc);
		if (!g_big.ready)
			say("Frame Warp: the big counter could not be painted; it is not shown");
	});
	return g_big.ready;
}

// What the big counter says: the frames a second (the game's own and the pictures shown apart, where frame generation
// or the extra frames make more of them), and latency in tenths of a millisecond.
struct BigRow
{
	int name = 0, value = -1;
	bool unit = false;
};
static int big_rows(BigRow rows[3])
{
	const bool on = g_on.load() && !g_gave_up.load();
	const auto whole = [](float number) { return number > 0 ? static_cast<int>(number + 0.5f) : 0; };
	const int presents = whole(g_fps_base.load());
	int count = 0;
	// (While the menu's frame generation runs: the two rows always, so that they do not come and go.)
	if (g_fg_test.load(std::memory_order_relaxed) != 0 && g_dlssg_asked.load() != 0)
	{
		rows[count++] = {NAME_BASE, whole(g_fps_game.load()), false};
		rows[count++] = {NAME_GEN, presents, false};
	}
	else if (on && g_extra_fps.load() > 0 && g_over_showing.load())
	{
		rows[count++] = {NAME_BASE, presents, false};
		rows[count++] = {NAME_SHOWN, whole(g_fps_shown.load()), false};
	}
	else
		rows[count++] = {NAME_FPS, presents, false};
	const auto latency = latency_now();
	rows[count++] = {latency.us && !latency.flip ? NAME_GPU : NAME_PC, latency.us ? static_cast<int>((latency.us + 50) / 100) : -1, true};
	return count;
}
static int big_height(int count)
{
	return BIG_PAD_Y * 2 + BIG_HEADER + count * g_big.row + 4;
}
// Each piece and where its top left corner goes: the word on the left, the number's digits up to a line on the right,
// "ms" after that line.
template <class Put>
static void big_compose(const BigRow *rows, int count, int delay, Put &&put)
{
	put(g_big.status[delay >= 0], BIG_PAD_X, BIG_PAD_Y);
	int end = g_big.width - BIG_PAD_X;
	const auto header_right = [&](const Piece &piece) {
		end -= piece.w;
		put(piece, end, BIG_PAD_Y);
	};
	if (delay < 0)
		header_right(g_big.inactive);
	else
	{
		header_right(g_big.small_ms);
		end -= 4;
		header_right(g_big.small_digit[delay % 10]);
		if (delay >= 10)
			header_right(g_big.small_digit[delay / 10]);
		end -= 8;
		header_right(g_big.delay);
	}
	const int right = g_big.width - BIG_PAD_X - g_big.ms.w - BIG_UNIT_GAP;
	for (int i = 0; i < count; i++)
	{
		const int y = BIG_PAD_Y + BIG_HEADER + i * g_big.row, word_y = y + g_big.value_ascent - g_big.name_ascent;
		put(g_big.names[rows[i].name], BIG_PAD_X, word_y);
		if (rows[i].value < 0)
		{
			put(g_big.dash, right - 2 * g_big.cell, y);
			put(g_big.dash, right - g_big.cell, y);
		}
		else
		{
			int value = std::min(rows[i].value, 9999), x = right;
			if (rows[i].unit)
			{
				x -= g_big.cell;
				put(g_big.digit[value % 10], x, y);
				value /= 10;
				x -= g_big.point.w;
				put(g_big.point, x, y);
			}
			do
			{
				x -= g_big.cell;
				put(g_big.digit[value % 10], x, y);
				value /= 10;
			} while (value != 0);
		}
		if (rows[i].unit)
			put(g_big.ms, right + BIG_UNIT_GAP, word_y);
	}
}

struct Screen
{
	HWND window = nullptr;
	ComPtr<IDXGISwapChain3> chain;
	ComPtr<ID3D12Resource> buffers[3], output, label;
	uint32_t *label_map = nullptr;
	// What is written in it, and how much of it that takes (none: nothing is shown).
	wchar_t label_text[160] = {};
	UINT label_size[2] = {};
	bool label_big = false;
	uint32_t width = 0, height = 0;
	DXGI_FORMAT format = DXGI_FORMAT_UNKNOWN;
	bool tearing = false, visible = false, failed = false;
	RECT at = {};
};

static LRESULT CALLBACK over_proc(HWND window, UINT message, WPARAM first, LPARAM second)
{
	// (Never the window the mouse or the keys go to.)
	if (message == WM_NCHITTEST)
		return HTTRANSPARENT;
	if (message == WM_MOUSEACTIVATE)
		return MA_NOACTIVATE;
	return DefWindowProcW(window, message, first, second);
}

// Windows' own DXGI (the game's folder has ReShade under that name).
static ComPtr<IDXGIFactory2> windows_factory()
{
	wchar_t path[MAX_PATH + 16] = {};
	const UINT length = GetSystemDirectoryW(path, MAX_PATH);
	if (length == 0 || length >= MAX_PATH)
		return nullptr;
	wcscat_s(path, L"\\dxgi.dll");
	const HMODULE dxgi = LoadLibraryW(path);
	const auto make = dxgi != nullptr ? reinterpret_cast<HRESULT(WINAPI *)(UINT, REFIID, void **)>(GetProcAddress(dxgi, "CreateDXGIFactory2")) : nullptr;
	ComPtr<IDXGIFactory2> factory;
	if (make == nullptr || FAILED(make(0, IID_PPV_ARGS(&factory))))
		return nullptr;
	return factory;
}

// (Only while the card has nothing of the layer's in hand: it copies from this buffer.)
static void label_write(Screen &screen, int base, int shown)
{
	if (screen.label_map == nullptr)
		return;
	const bool ten = screen.format == DXGI_FORMAT_R10G10B10A2_UNORM;
	const auto stored = [ten](uint32_t red, uint32_t green, uint32_t blue) {
		return ten ? (red * 720 / 255) | ((green * 720 / 255) << 10) | ((blue * 720 / 255) << 20) | 0xC0000000u : red | (green << 8) | (blue << 16) | 0xFF000000u;
	};
	wchar_t all[160];
	const int delay = overlay_delay();
	if (g_osd_big.load(std::memory_order_relaxed) && big_ready())
	{
		BigRow rows[3];
		const int count = big_rows(rows);
		swprintf_s(all, L"B|%d|%d|%d:%d|%d:%d|%d:%d", delay, count, rows[0].name, rows[0].value, rows[1].name, rows[1].value, rows[2].name, rows[2].value);
		if (wcscmp(all, screen.label_text) == 0)
			return;
		static std::vector<uint32_t> canvas(LABEL_WIDTH * LABEL_HEIGHT);
		std::fill(canvas.begin(), canvas.end(), 0xFF000000u);
		big_compose(rows, count, delay, [](const Piece &piece, int x, int y) {
			const int wide = std::min(piece.w, static_cast<int>(LABEL_WIDTH) - x);
			for (int row = 0; row < piece.h && x >= 0 && wide > 0; row++)
				if (y + row >= 0 && y + row < static_cast<int>(LABEL_HEIGHT))
					memcpy(&canvas[(y + row) * LABEL_WIDTH + x], &g_big.pixels[(piece.y + row) * ATLAS_WIDTH + piece.x], static_cast<size_t>(wide) * 4);
		});
		for (UINT i = 0; i < LABEL_WIDTH * LABEL_HEIGHT; i++)
			screen.label_map[i] = stored(canvas[i] & 255, (canvas[i] >> 8) & 255, (canvas[i] >> 16) & 255);
		wcscpy_s(screen.label_text, all);
		screen.label_big = true;
		screen.label_size[0] = static_cast<UINT>(g_big.width);
		screen.label_size[1] = std::min<UINT>(LABEL_HEIGHT, static_cast<UINT>(big_height(count)));
		return;
	}
	const bool hidden = g_osd_hide.load(std::memory_order_relaxed);
	const auto latency = latency_now();
	swprintf_s(all, L"S|%d|%d|%d|%d|%u|%d", delay, hidden ? 1 : 0, base, shown, (latency.us + 50) / 100, latency.flip ? 1 : 0);
	if (wcscmp(all, screen.label_text) == 0)
		return;
	static HDC dc = nullptr;
	static uint32_t *bits = nullptr;
	static bool tried = false;
	if (!tried)
	{
		tried = true;
		dc = CreateCompatibleDC(nullptr);
		BITMAPINFO info = {};
		info.bmiHeader.biSize = sizeof(info.bmiHeader);
		info.bmiHeader.biWidth = LABEL_SMALL_WIDTH;
		info.bmiHeader.biHeight = -static_cast<LONG>(LABEL_SMALL_HEIGHT);
		info.bmiHeader.biPlanes = 1;
		info.bmiHeader.biBitCount = 32;
		info.bmiHeader.biCompression = BI_RGB;
		void *memory = nullptr;
		const HBITMAP bitmap = dc != nullptr ? CreateDIBSection(dc, &info, DIB_RGB_COLORS, &memory, nullptr, 0) : nullptr;
		if (bitmap != nullptr)
		{
			bits = static_cast<uint32_t *>(memory);
			SelectObject(dc, bitmap);
			if (const HFONT font = CreateFontW(-19, 0, 0, 0, FW_BOLD, FALSE, FALSE, FALSE, DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
					ANTIALIASED_QUALITY, FIXED_PITCH | FF_MODERN, L"Consolas"))
				SelectObject(dc, font);
			SetBkMode(dc, TRANSPARENT);
			SetTextColor(dc, RGB(255, 255, 255));
		}
	}
	if (bits == nullptr)
		return;
	wcscpy_s(screen.label_text, all);
	screen.label_big = false;
	screen.label_size[0] = hidden ? 0 : LABEL_SMALL_WIDTH;
	screen.label_size[1] = hidden ? 0 : LABEL_SMALL_HEIGHT;
	if (hidden)
		return;
	memset(bits, 0, LABEL_SMALL_WIDTH * LABEL_SMALL_HEIGHT * 4);
	wchar_t text[48];
	int length = swprintf_s(text, L"Base fps   %4d", base);
	TextOutW(dc, 10, 3, text, length);
	length = swprintf_s(text, L"Shown fps  %4d", shown);
	TextOutW(dc, 10, 25, text, length);
	length = latency.us ? swprintf_s(text, L"%s ~%.1f ms", latency.flip ? L"Turn latency" : L"Turn to GPU", latency.us / 1000.0)
		: swprintf_s(text, L"Turn latency --");
	TextOutW(dc, 10, 47, text, length);
	length = delay < 0 ? swprintf_s(text, L"Warp OFF  Delay inactive") : swprintf_s(text, L"Warp ON   Input delay %d ms", delay);
	TextOutW(dc, 10, 69, text, length);
	GdiFlush();
	for (UINT y = 0; y < LABEL_SMALL_HEIGHT; y++)
		for (UINT x = 0; x < LABEL_SMALL_WIDTH; x++)
		{
			const uint32_t one = bits[y * LABEL_SMALL_WIDTH + x];
			screen.label_map[y * LABEL_WIDTH + x] = stored((one >> 16) & 255, (one >> 8) & 255, one & 255);
		}
}

// A window over the game's and a swap chain in it, for pictures of this size. (The add-on's own thread.)
static bool screen_make(Screen &screen, const Taken &like, HANDLE done)
{
	if (screen.failed)
		return false;
	if (screen.chain != nullptr && screen.width == like.width && screen.height == like.height && screen.format == like.format)
		return true;
	if (like.format != DXGI_FORMAT_R8G8B8A8_UNORM && like.format != DXGI_FORMAT_R10G10B10A2_UNORM)
	{
		say("Frame Warp extra: pictures of format %u are not shown on a layer of the add-on's own here; none", static_cast<uint32_t>(like.format));
		screen.failed = true;
		return false;
	}
	// (Nothing of the one before still with the card.)
	const uint64_t sent = g_over_sent.load();
	if (g_over_fence->GetCompletedValue() < sent && SUCCEEDED(g_over_fence->SetEventOnCompletion(sent, done)))
		WaitForSingleObject(done, 2000);
	for (ComPtr<ID3D12Resource> &buffer : screen.buffers)
		buffer.Reset();
	screen.chain.Reset();
	screen.output.Reset();
	screen.label.Reset();
	screen.label_map = nullptr;
	screen.label_text[0] = 0;
	screen.label_size[0] = screen.label_size[1] = 0;
	screen.failed = true;
	if (screen.window == nullptr)
	{
		WNDCLASSEXW kind = {sizeof(kind)};
		kind.lpfnWndProc = over_proc;
		kind.hInstance = GetModuleHandleW(nullptr);
		kind.lpszClassName = L"FrameWarpLayer";
		RegisterClassExW(&kind);
		screen.window = CreateWindowExW(WS_EX_TOPMOST | WS_EX_NOACTIVATE | WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOOLWINDOW | WS_EX_NOREDIRECTIONBITMAP,
			kind.lpszClassName, L"", WS_POPUP, 0, 0, 64, 64, nullptr, nullptr, kind.hInstance, nullptr);
		if (screen.window == nullptr)
		{
			say("Frame Warp extra: no window for the add-on's own layer (error %lu)", GetLastError());
			return false;
		}
		SetLayeredWindowAttributes(screen.window, 0, 255, LWA_ALPHA);
		g_over_window.store(screen.window);
	}
	const ComPtr<IDXGIFactory2> factory = windows_factory();
	if (factory == nullptr)
	{
		say("Frame Warp extra: Windows' DXGI could not be reached");
		return false;
	}
	BOOL tearing = FALSE;
	ComPtr<IDXGIFactory5> newer;
	screen.tearing = SUCCEEDED(factory.As(&newer)) && SUCCEEDED(newer->CheckFeatureSupport(DXGI_FEATURE_PRESENT_ALLOW_TEARING, &tearing, sizeof(tearing))) && tearing;
	DXGI_SWAP_CHAIN_DESC1 desc = {};
	desc.Width = like.width;
	desc.Height = like.height;
	desc.Format = like.format;
	desc.SampleDesc.Count = 1;
	desc.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
	desc.BufferCount = 3;
	desc.Scaling = DXGI_SCALING_STRETCH;
	desc.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
	desc.AlphaMode = DXGI_ALPHA_MODE_IGNORE;
	desc.Flags = screen.tearing ? DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING : 0;
	ComPtr<IDXGISwapChain1> chain;
	const HRESULT made = factory->CreateSwapChainForHwnd(g_over_queue.Get(), screen.window, &desc, nullptr, nullptr, &chain);
	if (FAILED(made) || FAILED(chain.As(&screen.chain)))
	{
		say("Frame Warp extra: no swap chain for the add-on's own layer (0x%08lX)", static_cast<unsigned long>(made));
		return false;
	}
	factory->MakeWindowAssociation(screen.window, DXGI_MWA_NO_WINDOW_CHANGES | DXGI_MWA_NO_ALT_ENTER);
	for (UINT i = 0; i < 3; i++)
		if (FAILED(screen.chain->GetBuffer(i, IID_PPV_ARGS(&screen.buffers[i]))))
			return false;
	screen.output = texture(like.format, like.width, like.height, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
	if (screen.output == nullptr)
		return false;
	{
		// (The two numbers: without them the layer still works.)
		D3D12_HEAP_PROPERTIES heap = {};
		heap.Type = D3D12_HEAP_TYPE_UPLOAD;
		D3D12_RESOURCE_DESC buffer = {};
		buffer.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
		buffer.Width = LABEL_WIDTH * LABEL_HEIGHT * 4;
		buffer.Height = 1;
		buffer.DepthOrArraySize = 1;
		buffer.MipLevels = 1;
		buffer.SampleDesc.Count = 1;
		buffer.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
		void *map = nullptr;
		if (SUCCEEDED(g_device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &buffer, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&screen.label))) &&
			SUCCEEDED(screen.label->Map(0, nullptr, &map)))
			screen.label_map = static_cast<uint32_t *>(map);
		else
			screen.label.Reset();
	}
	screen.width = like.width;
	screen.height = like.height;
	screen.format = like.format;
	screen.failed = false;
	say("Frame Warp extra: the add-on's own layer over the game's window: %ux%u, format %u, %s", like.width, like.height, static_cast<uint32_t>(like.format),
		screen.tearing ? "presented without waiting for the screen" : "tearing not allowed here");
	return true;
}

// One frame of the add-on's own: the frame taken, warped to where the mouse points now (or as it is), and shown.
// False if there is nothing new to show. (The add-on's own thread.)
static bool over_draw(Screen &screen, Taken &taken, bool fresh, uint64_t now, float *last, uint64_t &sent_us, int test)
{
	// (The test: see g_layer_test.)
	const bool work = taken.warp && (fresh || test != 2), show = fresh || test != 1;
	std::lock_guard<std::mutex> hold(g_ngx_lock);
	if (taken.epoch != g_epoch.load())
		return false;
	Own &own = *g_extra_own;
	if (taken.warp)
	{
		EnterCriticalSection(&g_late_lock);
		copy_aim(own, taken.aim);
		own.extra = true;
		memcpy(own.map, taken.both, sizeof(taken.both));
		aim_again(own, now);
		float both[32];
		memcpy(both, own.map, sizeof(both));
		LeaveCriticalSection(&g_late_lock);
		const bool same = memcmp(both, last, sizeof(both)) == 0;
		memcpy(last, both, sizeof(both));
		if (same && !fresh)
		{
			// (The picture on the screen is the one this would have been: counted as shown for the counter, as a game counts a frame that is the same as its last.)
			g_over.same++;
			g_over.presents++;
			return false;
		}
	}
	else if (!fresh)
	{
		g_over.presents++;
		return false;
	}
	if (FAILED(g_extra_allocator->Reset()) || FAILED(g_extra_list->Reset(g_extra_allocator.Get(), nullptr)))
	{
		g_over.failed++;
		return false;
	}
	ID3D12GraphicsCommandList *list = g_extra_list.Get();
	ID3D12Resource *const back = screen.buffers[screen.chain->GetCurrentBackBufferIndex() % 3].Get();
	label_write(screen, static_cast<int>(g_fps_base.load() + 0.5f), static_cast<int>(g_fps_shown.load() + 0.5f));
	D3D12_RESOURCE_BARRIER barriers[2];
	bool warped = false;
	if (work)
	{
		WarpInputs in = taken.in;
		in.output = screen.output.Get();
		in.renderedWorldToView = taken.rendered;
		in.targetWorldToView = taken.aimed;
		in.renderedViewToClip = in.targetViewToClip = taken.view_to_clip;
		in.matrixBuffer = own.buffer.Get();
		barriers[0] = transition(screen.output.Get(), REST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
		list->ResourceBarrier(1, barriers);
		warped = g_warp.evaluate(list, in);
		barriers[0] = transition(screen.output.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, warped ? D3D12_RESOURCE_STATE_COPY_SOURCE : REST);
		list->ResourceBarrier(1, barriers);
		if (!warped)
			g_over.failed++;
	}
	// (A frame that is not warped, or could not be: as the game made it. In the test: the last warp once more.)
	ID3D12Resource *const from = warped || (taken.warp && !work) ? screen.output.Get() : taken.colour.Get();
	if (show)
	{
		barriers[0] = transition(back, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_COPY_DEST);
		barriers[1] = transition(from, REST, D3D12_RESOURCE_STATE_COPY_SOURCE);
		list->ResourceBarrier(warped ? 1 : 2, barriers);
		list->CopyResource(back, from);
		if (screen.label_map != nullptr && screen.label_size[0] != 0 && screen.width >= LABEL_WIDTH + 64 && screen.height >= LABEL_HEIGHT + 64)
		{
			D3D12_TEXTURE_COPY_LOCATION to = {}, source = {};
			to.pResource = back;
			to.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
			source.pResource = screen.label.Get();
			source.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
			source.PlacedFootprint.Footprint.Format = screen.format;
			source.PlacedFootprint.Footprint.Width = screen.label_size[0];
			source.PlacedFootprint.Footprint.Height = screen.label_size[1];
			source.PlacedFootprint.Footprint.Depth = 1;
			source.PlacedFootprint.Footprint.RowPitch = LABEL_WIDTH * 4;
			// (The small one in the middle of the top; the big one in the top left corner, where ReShade draws it on the game's own frames.)
			list->CopyTextureRegion(&to, screen.label_big ? 24 : (screen.width - screen.label_size[0]) / 2, screen.label_big ? 24 : 8, 0, &source, nullptr);
		}
		barriers[0] = transition(back, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PRESENT);
		barriers[1] = transition(from, D3D12_RESOURCE_STATE_COPY_SOURCE, REST);
		list->ResourceBarrier(2, barriers);
	}
	else if (warped)
	{
		barriers[0] = transition(screen.output.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, REST);
		list->ResourceBarrier(1, barriers);
	}
	if (FAILED(list->Close()))
	{
		g_over.failed++;
		return false;
	}
	ID3D12CommandList *lists[] = {g_extra_inside};
	sent_us = now_us();
	g_over_queue->ExecuteCommandLists(1, lists);
	const uint64_t sent = g_over_sent.load() + 1;
	g_over_queue->Signal(g_over_fence.Get(), sent);
	g_over_sent.store(sent);
	if (!show)
	{
		g_over.unseen++;
		return true;
	}
	if (taken.warp && !work)
		g_over.again++;
	const HRESULT presented = screen.chain->Present(0, screen.tearing ? DXGI_PRESENT_ALLOW_TEARING : 0);
	const uint64_t took = now_us() - sent_us;
	if (took > g_over.present_most_us.load())
		g_over.present_most_us = took;
	if (FAILED(presented))
	{
		say("Frame Warp extra: presenting on the add-on's own layer failed (0x%08lX); no more of it", static_cast<unsigned long>(presented));
		screen.failed = true;
		return false;
	}
	g_over.shown++;
	g_over.presents++;
	(warped ? g_over.warped : g_over.plain)++;
	return true;
}

static void sleep_until(HANDLE timer, uint64_t due)
{
	uint64_t now = now_us();
	if (due > now + 400 && timer != nullptr)
	{
		LARGE_INTEGER wait;
		wait.QuadPart = -static_cast<LONGLONG>((due - now - 250) * 10);
		if (SetWaitableTimer(timer, &wait, 0, nullptr, nullptr, FALSE))
			WaitForSingleObject(timer, 200);
	}
	while (now_us() < due)
		YieldProcessor();
}

static DWORD WINAPI over_thread(void *)
{
	SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
	const HANDLE timer = CreateWaitableTimerExW(nullptr, nullptr, 0x00000002 /* high resolution */, TIMER_ALL_ACCESS);
	const HANDLE done = CreateEventW(nullptr, FALSE, FALSE, nullptr);
	Screen screen;
	Taken taken;
	bool have = false, fresh = false;
	uint64_t taken_us = 0, next = 0, placed_us = 0;
	int placed_test = 0;
	float last[32] = {};
	const auto hide = [&screen]() {
		g_over_showing.store(false);
		if (screen.visible)
			ShowWindow(screen.window, SW_HIDE);
		screen.visible = false;
	};
	for (;;)
	{
		MSG message;
		while (PeekMessageW(&message, nullptr, 0, 0, PM_REMOVE))
			DispatchMessageW(&message);
		const char *const breaker = g_extra_fps.load() > 0 ? layer_breaker() : nullptr;
		static const char *said_breaker = nullptr;
		if (breaker != nullptr && breaker != said_breaker)
			say("Frame Warp extra: %s is hooked into the game: no extra frames, the game would crash", breaker);
		said_breaker = breaker;
		const bool looking = g_freeze.load(std::memory_order_relaxed) || g_zoom_out.load(std::memory_order_relaxed) > 0.5f || g_black.load(std::memory_order_relaxed);
		const int fps = breaker != nullptr || looking || g_fg_test.load(std::memory_order_relaxed) != 0 ? 0 : g_extra_fps.load();
		const HWND game = g_game_window.load();
		// Only over the game while it is played: not off, not behind another window, not with ReShade's menu open (that is drawn on the game's own frames).
		if (fps <= 0 || done == nullptr || !g_on.load() || g_gave_up.load() || g_menu_open.load() || game == nullptr || GetForegroundWindow() != GetAncestor(game, GA_ROOT) ||
			IsIconic(game) || screen.failed)
		{
			hide();
			{
				std::lock_guard<std::mutex> hold(g_taken_lock);
				g_queue_of_taken.clear();
			}
			if (have)
				taken = Taken{};
			have = fresh = false;
			Sleep(20);
			continue;
		}
		uint64_t now = now_us();
		// The game's newest frame that the card has finished.
		{
			std::lock_guard<std::mutex> hold(g_taken_lock);
			while (!g_queue_of_taken.empty() && g_queue_of_taken.front().fence->GetCompletedValue() >= g_queue_of_taken.front().ready)
			{
				if (fresh)
					g_over.dropped++;
				taken = std::move(g_queue_of_taken.front());
				g_queue_of_taken.pop_front();
				have = fresh = true;
				taken_us = now;
				g_over.taken++;
				const uint64_t age = now - std::min(now, taken.at_us);
				g_over.age_sum_us += age;
				if (age > g_over.age_most_us.load())
					g_over.age_most_us = age;
			}
			while (g_queue_of_taken.size() > 8)
			{
				g_queue_of_taken.pop_front();
				g_over.dropped++;
			}
		}
		if (have && taken.epoch != g_epoch.load())
		{
			taken = Taken{};
			have = fresh = false;
		}
		// None for a while (the game is loading, or stopped): the game's own window is seen again.
		if (!have || now - taken_us > 150000)
		{
			hide();
			sleep_until(timer, now + 1000);
			continue;
		}
		if (!over_objects() || !screen_make(screen, taken, done))
		{
			hide();
			Sleep(50);
			continue;
		}
		const int test = g_layer_test.load();
		if (test != placed_test)
		{
			placed_test = test;
			placed_us = 0;
		}
		if (now - placed_us > 250000)
		{
			placed_us = now;
			RECT inside = {};
			POINT corner = {};
			if (GetClientRect(game, &inside) && ClientToScreen(game, &corner) && inside.right > 0 && inside.bottom > 0)
			{
				RECT at = {corner.x, corner.y, corner.x + inside.right, corner.y + inside.bottom};
				// (The test: a small square in the corner.)
				if (test == 5)
				{
					at.right = at.left + 32;
					at.bottom = at.top + 32;
				}
				// (Leaving the bottom row of the game's window uncovered was tried: measured, it changes nothing.)
				if (memcmp(&at, &screen.at, sizeof(at)) != 0)
				{
					screen.at = at;
					SetWindowPos(screen.window, HWND_TOPMOST, at.left, at.top, at.right - at.left, at.bottom - at.top, SWP_NOACTIVATE);
				}
			}
		}
		// The card first finishes the one before: the game's own work is not held up by a pile of these.
		uint64_t sent = g_over_sent.load();
		if (g_over_fence->GetCompletedValue() < sent)
		{
			ResetEvent(done);
			if (SUCCEEDED(g_over_fence->SetEventOnCompletion(sent, done)))
				WaitForSingleObject(done, 4);
			if (g_over_fence->GetCompletedValue() < sent)
			{
				g_over.busy++;
				continue;
			}
			now = now_us();
		}
		if (next < now)
			next = now;
		uint64_t sent_us = 0;
		const bool no_limit = fps > EXTRA_MOST;
		const uint64_t period = no_limit ? 0 : 1000000ull / static_cast<uint64_t>(fps);
		bool drew = false;
		if ((fresh || test != 3) && over_draw(screen, taken, fresh, now, last, sent_us, test))
		{
			drew = true;
			fresh = false;
			sent = g_over_sent.load();
			ResetEvent(done);
			// (Seen only once its first picture is there.)
			const DWORD patience = !screen.visible ? 100 : static_cast<DWORD>(std::max<uint64_t>(period / 1000, 1));
			if (SUCCEEDED(g_over_fence->SetEventOnCompletion(sent, done)) && WaitForSingleObject(done, patience) == WAIT_OBJECT_0)
			{
				const uint64_t lag = now_us() - sent_us;
				g_over.timed++;
				g_over.lag_sum_us += lag;
				if (lag > g_over.lag_most_us.load())
					g_over.lag_most_us = lag;
			}
			if (test == 6 && screen.visible)
			{
				ShowWindow(screen.window, SW_HIDE);
				screen.visible = false;
			}
			if (test != 6 && !screen.visible)
			{
				SetWindowPos(screen.window, HWND_TOPMOST, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE | SWP_SHOWWINDOW);
				screen.visible = true;
			}
			// (The game's own window is seen in these two tests: its frames are warped as without the layer.)
			g_over_showing.store(test != 5 && test != 6);
		}
		if (no_limit)
		{
			// (No wait between them: the wait above, for the card to have the one before done, is the only one.)
			next = 0;
			if (!drew)
				sleep_until(timer, now_us() + 500);
			continue;
		}
		next += period;
		sleep_until(timer, next);
	}
}

// Nothing of ours names the swap chain's buffers or the picture's textures any more.
static void forget_picture()
{
	// (None of the add-on's own frames under way, and none more of this picture: NVIDIA's runtime is let go of below.)
	std::lock_guard<std::mutex> hold(g_ngx_lock);
	g_epoch++;
	{
		std::lock_guard<std::mutex> also(g_taken_lock);
		g_queue_of_taken.clear();
	}
	if (g_over_fence != nullptr && g_over_fence->GetCompletedValue() < g_over_sent.load() && g_done != nullptr &&
		SUCCEEDED(g_over_fence->SetEventOnCompletion(g_over_sent.load(), g_done)))
		WaitForSingleObject(g_done, 2000);
	if (g_plain_fence != nullptr && g_plain_fence->GetCompletedValue() < g_plain_sent && g_done != nullptr &&
		SUCCEEDED(g_plain_fence->SetEventOnCompletion(g_plain_sent, g_done)))
		WaitForSingleObject(g_done, 2000);
	open_gate(g_gates);
	wait_for(g_sent);
	g_warp.releaseFeature();
	g_colour.Reset();
	g_output.Reset();
	g_cover.Reset();
	g_fg_apart.Reset();
	g_fg_cover.Reset();
	g_fg_layer.Reset();
	g_fg_scene.Reset();
	g_fg_like[0] = g_fg_like[1] = g_fg_like[2] = 0;
	g_fg_apart_of = 0xFFFFFFFFu;
	g_frozen = Frozen{};
	g_codes.Reset();
	g_look.Reset();
	g_look_like[0] = g_look_like[1] = g_look_like[2] = 0;
	g_codes_filled = false;
	for (int i = 0; i < 2; i++)
	{
		g_colour_before[i].Reset();
		g_cover_before[i].Reset();
	}
	memset(g_picture_like, 0, sizeof(g_picture_like));
}

// ReShade tells of each list made through its device: ours is the one made
// while the flag is up.
static void on_init_command_list(reshade::api::command_list *list)
{
	if (t_making_list)
		g_list_inside = reinterpret_cast<ID3D12CommandList *>(list->get_native());
	if (t_making_extra)
		g_extra_inside = reinterpret_cast<ID3D12CommandList *>(list->get_native());
	if (t_making_plain)
		g_plain_inside = reinterpret_cast<ID3D12CommandList *>(list->get_native());
	if (t_making_bare)
		g_bare_inside = reinterpret_cast<ID3D12CommandList *>(list->get_native());
}

static bool own_objects()
{
	if (g_list != nullptr)
		return g_done != nullptr;
	EnterCriticalSection(&g_lock);
	g_list_device = g_game_device;
	LeaveCriticalSection(&g_lock);
	// (Not known before the game has evaluated DLSS once.)
	if (g_list_device == nullptr)
		return false;
	ID3D12Device *device = g_list_device.Get();
	if (FAILED(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&g_fence))) ||
		FAILED(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&g_gate))))
		return false;
	for (Own &own : g_own)
	{
		if (FAILED(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&own.allocator))))
			return false;
		D3D12_HEAP_PROPERTIES heap = {};
		heap.Type = D3D12_HEAP_TYPE_UPLOAD;
		D3D12_RESOURCE_DESC desc = {};
		desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
		desc.Width = 256;
		desc.Height = 1;
		desc.DepthOrArraySize = 1;
		desc.MipLevels = 1;
		desc.SampleDesc.Count = 1;
		desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
		void *map = nullptr;
		if (FAILED(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr,
				IID_PPV_ARGS(&own.buffer))) ||
			FAILED(own.buffer->Map(0, nullptr, &map)))
			return false;
		own.map = static_cast<float *>(map);
	}
	t_making_list = true;
	const HRESULT made = device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, g_own[0].allocator.Get(), nullptr, IID_PPV_ARGS(&g_list));
	t_making_list = false;
	if (FAILED(made))
		return false;
	g_list->Close();
	// (No word from ReShade: the list is not wrapped.)
	if (g_list_inside == nullptr)
		g_list_inside = g_list.Get();
	say("Frame Warp: its command list was made through the game's device (%s the card's own device; the list %s wrapped)",
		device == g_device ? "which is" : "a wrapper of", g_list_inside == static_cast<ID3D12CommandList *>(g_list.Get()) ? "is not" : "is");
	g_done = CreateEventW(nullptr, FALSE, FALSE, nullptr);
	g_sent_event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
	if (g_sent_event != nullptr)
		if (const HANDLE thread = CreateThread(nullptr, 0, watch_the_card, nullptr, 0, nullptr))
			CloseHandle(thread);
	return g_done != nullptr;
}

static void line(uint64_t presents)
{
	const uint64_t now = now_us();
	if (now - g_last_line_us < 5000000)
		return;
	const double seconds = (now - g_last_line_us) / 1e6;
	if (const auto latency = latency_now(); latency.us)
		say("Frame Warp turn latency: %.2f ms mouse movement to %s (warp %s)", latency.us / 1000.0, latency.flip ? "DXGI refresh" : "GPU completion", g_on.load() ? "on" : "off");
	if (const int cap = g_cap.target.load())
	{
		const int measured = g_cap.measured.load();
		if (measured > 0)
			say("Frame Warp base cap: %.2f FPS via %s, %.2f base FPS, %.3f ms average added wait, %u late arrivals in the last sample",
				cap / 100.0, g_cap.via_reflex.load() ? "Reflex sleep" : "simulation start", measured / 100.0,
				g_cap.mean_wait_us.load() / 1000.0, g_cap.late.load());
		else
			say("Frame Warp base cap: %.2f FPS requested, waiting for frame start samples", cap / 100.0);
	}
	Axis axis[2];
	Checks checks[2];
	EnterCriticalSection(&g_lock);
	memcpy(axis, g_axis, sizeof(axis));
	memcpy(checks, g_checks, sizeof(checks));
	g_checks[0] = g_checks[1] = Checks{};
	const Built built = g_built;
	g_built = Built{};
	const Placed placed = g_placed;
	g_placed = Placed{};
	const Ahead ahead = g_ahead;
	g_ahead = Ahead{};
	const Stood stood = g_stood;
	g_stood = Stood{};
	if (const uint64_t stick_handed = g_stick_handed.exchange(0); stick_handed != 0)
		say("Frame Warp stick: the stick turned the view at %llu hand-overs (%llu of them drawn ahead for it); %llu pictures were warped with it", stick_handed,
			g_stick_ahead.exchange(0), g_stick_warped.exchange(0));
	Looked looked;
	{
		std::lock_guard<std::mutex> hold(g_looked_lock);
		looked = g_looked;
		Looked fresh;
		fresh.calls = looked.calls;
		fresh.calls_before = looked.calls_before;
		fresh.read_known = looked.read_known;
		fresh.took = looked.took;
		fresh.turns = looked.turns;
		fresh.zoom = looked.zoom;
		for (int i = 0; i < 2; i++)
		{
			fresh.rate_known[i] = looked.rate_known[i];
			fresh.rate[i] = looked.rate[i];
			fresh.zoom_at[i] = looked.zoom_at[i];
			fresh.turn[i] = looked.turn[i];
			fresh.turn_before[i] = looked.turn_before[i];
			fresh.read[i] = looked.read[i];
		}
		g_looked = fresh;
	}
	LeaveCriticalSection(&g_lock);
	const double deg = 57.29577951308232;
	const Stats s = g_stats;
	const uint64_t lag_count = g_lag_count.exchange(0), behind = g_behind_sum.exchange(0), late_count = g_late_count.exchange(0);
	const double late_sum = static_cast<double>(g_late_sum_us.exchange(0));
	const double lag_sum = static_cast<double>(g_lag_sum_us.exchange(0)), lag_most = static_cast<double>(g_lag_most_us.exchange(0));
	if (g_cameras.exchange(0) != 0 || s.warped != 0)
		say("Frame Warp %s: %.0f frames a second; warped %llu (by %.2f degrees on average, at most %.2f, with mouse motion %.1f ms newer than the "
			"frame's own); not warped: %llu the mouse still, %llu the mouse not trusted to turn the camera, %llu no camera or frame, %llu no depth, "
			"%llu too far, %llu failed, %llu switched off; a count turns the camera %.5f degrees sideways (%s, trust %d of %d) and %.5f up and down "
			"(%s, trust %d of %d); the game's next camera was foretold %llu times sideways (%llu missed, off by %.4f degrees on average, at most "
			"%.3f) and %llu times up and down (%llu missed, off by %.4f, at most %.3f); the camera built from the measures was %.4f degrees "
			"from the game's next on average (at most %.3f, %llu frames); %llu depth copies; the card had each warp finished %.1f ms after it was "
			"aimed (at most %.1f, %llu timed), with %.2f earlier warps still unfinished when it was handed over; the mouse was the add-on's own "
			"for %llu presents (%.1f reports newer than the game had read; %llu reports passed on to the game, %llu kept back, %s); GPU completion: "
			"%.1f ms from simulation, %.1f ms from late aim; aimed again when the card got to the warp for %llu of them, %.1f ms after the "
			"hand-over (%llu gates opened late); the HUD was left out of the warp for %llu (%llu copies of the game's layers)",
			g_gave_up.load() ? "gave up" : (g_on.load() ? "on" : "off"), (presents - g_last_presents) / seconds, s.warped,
			s.warped != 0 ? s.angle_sum / s.warped * deg : 0.0, s.angle_most * deg, s.warped != 0 ? s.age_sum_ms / s.warped : 0.0, s.still, s.untold,
			s.no_camera, s.no_depth, s.cut, s.failed, s.off, axis[0].per_count * deg, axis[0].known ? "measured" : "not known yet", axis[0].trust,
			TRUST_MOST, axis[1].per_count * deg, axis[1].known ? "measured" : "not known yet", axis[1].trust, TRUST_MOST, checks[0].told,
			checks[0].missed, checks[0].told != 0 ? checks[0].off_sum / checks[0].told * deg : 0.0, checks[0].off_most * deg, checks[1].told,
			checks[1].missed, checks[1].told != 0 ? checks[1].off_sum / checks[1].told * deg : 0.0, checks[1].off_most * deg,
			built.count != 0 ? built.off_sum / built.count * deg : 0.0, built.off_most * deg, built.count, g_depth_copies.exchange(0),
			lag_count != 0 ? lag_sum / 1e3 / lag_count : 0.0, lag_most / 1e3, lag_count, s.warped != 0 ? static_cast<double>(behind) / s.warped : 0.0,
			s.fresh, s.fresh != 0 ? static_cast<double>(s.fresh_reports) / s.fresh : 0.0, g_passed_on.exchange(0), g_kept_back.exchange(0),
			g_taken.load() ? "arriving at the add-on first" : "as the game reads it", g_osd_game_ms.load(), g_osd_warp_ms.load(), late_count,
			late_count != 0 ? late_sum / 1e3 / late_count : 0.0, g_gates_forced.exchange(0), s.hud, g_layer_copies.exchange(0));
	if (checks[0].open != 0 || checks[1].open != 0)
		say("Frame Warp sway: of the frames the measure did not foretell, %llu sideways and %llu up and down were off by no more than the game's "
			"own sway and left open (trust neither raised nor cut)", checks[0].open, checks[1].open);
	if (s.warped != 0 || placed.count != 0)
		say("Frame Warp motion: the camera's place was in the warp for %llu frames (%.1f cm on average, at most %.1f); the gun's mask was given "
			"for %llu; the game's own matrix to the frame before against the one built here: %llu frames, %.2f pixels apart on average (at most "
			"%.2f; %.2f without the camera's place; the camera went %.1f cm a frame; agreement %d of %d, in the warp from %d)",
			s.walked, s.walked != 0 ? s.walk_sum / s.walked * 100 : 0.0, s.walk_most * 100, s.masked, placed.count,
			placed.count != 0 ? placed.off_sum / placed.count : 0.0, placed.off_most, placed.count != 0 ? placed.without_sum / placed.count : 0.0,
			placed.count != 0 ? placed.step_sum / placed.count * 100 : 0.0, g_place_score.load(), PLACE_MOST, PLACE_ON);
	if (g_fg_test.load() != 0)
	{
		const uint64_t first = g_fg.first.exchange(0), again = g_fg.again.exchange(0);
		const double gap_sum = static_cast<double>(g_fg.gap_sum_us.exchange(0)), gap_most = static_cast<double>(g_fg.gap_most_us.exchange(0));
		uint32_t sizes[8];
		for (int i = 0; i < 8; i++)
			sizes[i] = g_fg_sizes[i].exchange(0);
		say("Frame Warp frame generation: of the game's frames, %u were shown as 1 picture, %u as 2, %u as 3, %u as 4, %u as 5, %u as 6 and %u as more; "
			"asked for: %d pictures to a frame (0: what the game asks), at most %u; the HUD was left where it is on %llu pictures frame generation made; "
			"%llu pictures came while that number did not hold, and none of those was taken for the game's own",
			sizes[1], sizes[2], sizes[3], sizes[4], sizes[5], sizes[6], sizes[7], g_fg_mult.load(), g_fg_most.load() + 1, g_fg.unhud.exchange(0), g_fg.unsure.exchange(0));
		say("Frame Warp frame generation: experiment %d, a frame %.2f ms (the game asks for mode %u); %llu presents were the first of one of the game's frames "
			"(thread %u) and %llu were the same frame again (thread %u), %.2f ms after the first on average (at most %.2f); warped: %llu "
			"pictures that frame generation made and %llu of the game's own; timing %s",
			g_fg_test.load(), g_fg_frame_us / 1000.0, g_dlssg_asked.load(), first, g_fg.first_thread.load(), again, g_fg.again_thread.load(),
			again != 0 ? gap_sum / again / 1000.0 : 0.0, gap_most / 1000.0, g_fg.warped.exchange(0), g_fg.warped_real.exchange(0),
			g_spaced.load() ? "Spaced" : "Original");
	}
	if (stood.found + stood.lost != 0)
		say("Frame Warp place: of the cameras the game drew with, %llu were found among those handed over by where they stand (%.2f mm from "
			"where Streamline is told on average, at most %.2f) and %llu were not; movement is %s the warp",
			stood.found, stood.found != 0 ? stood.sum / stood.found * 1000 : 0.0, stood.most * 1000, stood.lost,
			g_move.load() ? "in" : "left out of");
	EnterCriticalSection(&g_late_lock);
	const Final final = g_final;
	g_final = Final{};
	LeaveCriticalSection(&g_late_lock);
	if (final.count != 0 && g_set_frame_camera != nullptr)
		say("Frame Warp strips: as the card ran them, %llu warps were by %.2f degrees on average (at most %.2f); had their frames not been drawn "
			"ahead they would have been by %.2f degrees on average (at most %.2f); input delay %d ms",
			final.count, final.sum / final.count * deg, final.most * deg, final.bare_sum / final.count * deg, final.bare_most * deg,
			g_input_delay_ms.load());
	{
		const uint64_t copied = g_ui_copied.exchange(0), none = g_ui_none.exchange(0), unsure = g_ui_unsure.exchange(0);
		if (copied != 0 || none != 0 || unsure != 0)
			say("Frame Warp HUD cover: the game's own number for how much the HUD covers each pixel was taken at %llu frames (not at %llu: the two shaders had "
				"not both run; nor at %llu: the picture they wrote was not made out); it %s used; the game made %u and %u pipelines with the two shaders; of the "
				"pictures frame generation made, %llu were given the game's cover and %llu a worked-out one",
				copied, none, unsure, g_game_cover.load() ? "is" : "is not", g_hud_swapped[0].load(), g_hud_swapped[1].load(), g_ui_made_own.exchange(0),
				g_ui_made_worked.exchange(0));
	}
	if (g_planes_hooked)
	{
		Planes planes;
		{
			std::lock_guard<std::mutex> hold(g_planes_lock);
			planes = g_planes;
			g_planes.calls = g_planes.other_thread = g_planes.found = g_planes.led = g_planes.lost = g_planes.own = 0;
			g_planes.gun = g_planes.gun_differs = g_planes.gun_within = 0;
		}
		if (planes.calls != 0)
		{
			char each[640] = "";
			for (int p = 0, length = 0; p < 4 && length < 520; p++)
				length += snprintf(each + length, sizeof(each) - length, "; plane %d: turn %.5f %.5f %.5f %.5f, field of view %.2f, width over height %.4f, zoom %.4f, flags %02X, near %.4f, far %.1f, and %.4f %.4f",
					p, planes.turn[p][0], planes.turn[p][1], planes.turn[p][2], planes.turn[p][3], planes.fov[p], planes.nearest[p], planes.farthest[p], planes.flags[p],
					planes.more[p][0], planes.more[p][1], planes.more[p][2], planes.more[p][3]);
			say("Frame Warp planes: the game made its planes' cameras %llu times (%llu not on the thread that hands the camera over); the scene's was a "
				"camera handed over, as drawn, at %llu (%llu of them drawn ahead), the game's own of one drawn ahead at %llu, and neither at %llu; the "
				"weapon plane's camera was given the game's own turn back at %llu (left at %llu: not the scene's turn; at %llu: cameras within it; the "
				"switch is %s); at the last, the frame %s a camera of its own to go by%s",
				planes.calls, planes.other_thread, planes.found, planes.led, planes.own, planes.lost, planes.gun, planes.gun_differs, planes.gun_within,
				g_gun_own.load() ? "on" : "off", planes.other ? "had" : "had not", each);
		}
	}
	if (g_look_hooked && looked.handed != 0)
	{
		char from[160] = "";
		for (int n = 0, length = 0; n < 4 && looked.from[n] != 0 && length < 120; n++)
			length += snprintf(from + length, sizeof(from) - length, "%s%llu from +0x%llX", n != 0 ? ", " : "", looked.from_runs[n],
				static_cast<unsigned long long>(looked.from[n]));
		say("Frame Warp look: the game's look code ran %llu times (%s; %llu not on the thread that hands the camera over, %llu with the stick); of %llu "
			"hand-overs of the camera, %llu had no run since the one before, %llu one and %llu more; with no run the camera still turned at %llu",
			looked.runs, from, looked.other_thread, looked.stick, looked.handed, looked.none, looked.once, looked.more, looked.turned_without);
		if (looked.runs != 0)
			say("Frame Warp look: the mouse as the look code was told it, against the counts the game had read since its run before: sideways it moved in "
				"%llu runs, the same in %llu and the other way round in %llu (%.0f told, %.0f read); up and down in %llu, %llu and %llu (%.0f, %.0f); one "
				"of it turned the view by %.5f to %.5f degrees sideways (%llu runs) and by %.5f to %.5f up and down (%llu); zoom %.3f to %.3f",
				looked.moved[0], looked.same[0], looked.flipped[0], looked.said_sum[0], looked.read_sum[0], looked.moved[1], looked.same[1],
				looked.flipped[1], looked.said_sum[1], looked.read_sum[1], looked.rate_least[0], looked.rate_most[0], looked.rated[0],
				looked.rate_least[1], looked.rate_most[1], looked.rated[1], looked.zoom_least, looked.zoom_most);
		say("Frame Warp look: the mouse turned the view at %llu of the %llu hand-overs (the look code ran before them and had been handed the counts "
			"the game read); before %llu runs the game had read counts, and at %llu of those the look code was not handed them (the mouse's actions "
			"were in its list in %llu runs, and in %llu of those); a count turns the view by %.5f degrees sideways (%s, last at zoom %.3f) and %.5f "
			"up and down (%s, zoom %.3f); zoom now %.3f; at %llu hand-overs the game had read further than at its look code's run (%.0f counts); "
			"at %llu of the hand-overs with more than one run the camera had turned, and %llu such runs were not for the same camera as the first "
			"(runs for each: %llu, %llu, %llu, %llu); its step was %.4f to %.4f s",
			looked.turning, looked.handed, looked.judged, looked.kept, looked.listed, looked.kept_listed, looked.rate[0] * deg,
			looked.rate_known[0] ? "from the look code" : "not known yet", looked.zoom_at[0], looked.rate[1] * deg,
			looked.rate_known[1] ? "from the look code" : "not known yet", looked.zoom_at[1], looked.zoom, looked.read_on, looked.read_on_counts,
			looked.more_turned, looked.self_differed, looked.self_runs[0], looked.self_runs[1], looked.self_runs[2], looked.self_runs[3],
			looked.step_least, looked.step_most);
		if (looked.fits != 0)
			say("Frame Warp look: over %llu hand-overs the mouse moved before, the camera's own turn was %.4f degrees sideways on average and off from "
				"the look code's by %.4f (%.4f with the other sign; %.4f and %.4f against the look code's turn of the hand-over before); up and down "
				"%.4f, off by %.4f (%.4f; %.4f and %.4f)",
				looked.fits, looked.camera_sum[0] / looked.fits * deg, looked.off[0][0] / looked.fits * deg, looked.off[0][1] / looked.fits * deg,
				looked.off[0][2] / looked.fits * deg, looked.off[0][3] / looked.fits * deg, looked.camera_sum[1] / looked.fits * deg,
				looked.off[1][0] / looked.fits * deg, looked.off[1][1] / looked.fits * deg, looked.off[1][2] / looked.fits * deg,
				looked.off[1][3] / looked.fits * deg);
	}
	views::report();
	markers::report();
	if (ahead.handed != 0 && (ahead.turned != 0 || g_ahead_share.load() > 0))
		say("Frame Warp ahead: the game handed %llu cameras to its frames; %llu were turned ahead (by %.2f degrees on average, at most %.2f; "
			"%.2f of the %.1f ms from a camera to its warp), %llu of them on one axis alone, the other not being trusted; of the cameras the game then drew with, %llu were known as handed over and %llu "
			"were not; %llu warps were of frames drawn ahead (by %.2f degrees on average), and the warps themselves were by %.2f degrees on average",
			ahead.handed, ahead.turned, ahead.turned != 0 ? ahead.sum / ahead.turned * deg : 0.0, ahead.most * deg, g_ahead_share.load(),
			g_reach_us.load() / 1e3, ahead.alone, ahead.found, ahead.lost, s.led, s.led != 0 ? s.lead_sum / s.led * deg : 0.0,
			s.warped != 0 ? s.angle_sum / s.warped * deg : 0.0);
	{
		const uint64_t shown = g_over.shown.exchange(0), warped = g_over.warped.exchange(0), plain = g_over.plain.exchange(0), same = g_over.same.exchange(0),
			busy = g_over.busy.exchange(0), failed = g_over.failed.exchange(0), taken = g_over.taken.exchange(0), dropped = g_over.dropped.exchange(0),
			timed = g_over.timed.exchange(0), sum = g_over.lag_sum_us.exchange(0), most = g_over.lag_most_us.exchange(0), present = g_over.present_most_us.exchange(0),
			unseen = g_over.unseen.exchange(0), again = g_over.again.exchange(0), age = g_over.age_sum_us.exchange(0), oldest = g_over.age_most_us.exchange(0),
			held = g_over.held.exchange(0), held_sum = g_over.held_sum_us.exchange(0);
		if (g_extra_fps.load() > 0 || shown != 0)
			say("Frame Warp extra: %.0f frames a second shown on the add-on's own layer (asked for %d; the layer is %s now) from %.0f of the game's a second "
				"(%.0f presented): %.0f warped to the mouse and %.0f as the game made them; the card had each done %.2f ms after it was handed over (at "
				"most %.2f, %llu timed); handing one over and presenting it took at most %.2f ms; not shown: %llu the aim as it was, %llu the card busy "
				"with the one before, %llu failed, %llu of the game's frames passed over",
				shown / seconds, g_extra_fps.load(), g_over_showing.load() ? "over the game" : "hidden", taken / seconds, (presents - g_last_presents) / seconds,
				warped / seconds, plain / seconds, timed != 0 ? sum / 1e3 / timed : 0.0, most / 1e3, timed, present / 1e3, same, busy, failed, dropped);
		if (taken != 0)
			say("Frame Warp layer: test %d; the card had each of the game's frames whole %.1f ms after its present on average (at most %.1f, %llu frames); "
				"%.0f frames a second shown, %.0f a second warped and not shown, %.0f a second shown again and not warped; "
				"%llu of the game's frames held back, %.1f ms each on average",
				g_layer_test.load(), age / 1e3 / taken, oldest / 1e3, taken, shown / seconds, unseen / seconds, again / seconds,
				held, held != 0 ? held_sum / 1e3 / held : 0.0);
	}
	g_stats = Stats{};
	g_last_line_us = now;
	g_last_presents = presents;
	if (g_trace != nullptr)
	{
		EnterCriticalSection(&g_trace_lock);
		fflush(g_trace);
		LeaveCriticalSection(&g_trace_lock);
	}
}

static void beep(DWORD pitch)
{
	CloseHandle(CreateThread(
		nullptr, 0, [](LPVOID pitch) -> DWORD { Beep(static_cast<DWORD>(reinterpret_cast<uintptr_t>(pitch)), 90); return 0; },
		reinterpret_cast<LPVOID>(static_cast<uintptr_t>(pitch)), 0, nullptr));
}

// A marker can change one present early or late. Use a neighbouring camera only
// when it was actually recorded, belongs to this view and is not across a cut.
static int spaced_camera(const spaced_2x::Picture &picture, const Frame &before, const Frame &frame,
	const Frame &after, double original_part, Axes &drawn, views::Pose &orbit)
{
	const auto available = [&](int step) {
		if (step == spaced_2x::unknown || step == 1 || (step + 1) * 0.5 == original_part) return true;
		const Frame &other = step == 2 ? after : before;
		return other.has_camera && other.index == (step == 2 ? frame.index + 1 : frame.index - 1) &&
			other.profile.mode == frame.profile.mode && (!frame.profile.orbit() || views::compatible(frame.profile, other.profile)) &&
			between(other.axes.fwd, frame.axes.fwd) < 0.6;
	};
	const int step = available(picture.step) ? picture.step : picture.fallback;
	if (!available(step) || step == spaced_2x::unknown || (step + 1) * 0.5 == original_part)
		return spaced_2x::unknown;
	if (step == -1 || step == 1)
	{
		const Frame &source = step == -1 ? before : frame;
		drawn = source.axes;
		orbit = source.profile;
	}
	else
	{
		const Frame &a = step == 2 ? frame : before;
		const Frame &b = step == 2 ? after : frame;
		drawn = partway(a.axes, b.axes, 0.5);
		orbit = frame.profile.mode == views::First ? frame.profile : views::interpolate(a.profile, b.profile, 0.5);
	}
	return step;
}

static void warp_at_present(reshade::api::command_queue *queue, reshade::api::swapchain *swapchain, const spaced_2x::Picture &timing)
{
	const uint64_t presents = g_presents.fetch_add(1, std::memory_order_relaxed) + 1;
	line(presents);
	g_shown = Shown{};

	// F10: on and off.
	static bool held = false;
	const bool down = (GetAsyncKeyState(VK_F10) & 0x8000) != 0;
	if (down && !held)
	{
		DWORD process = 0;
		GetWindowThreadProcessId(GetForegroundWindow(), &process);
		if (process == GetCurrentProcessId())
		{
			const bool on = !g_on.load();
			g_on.store(on);
			g_latency_reset.store(true);
			g_latency_at.store(0);
			beep(on ? 1200 : 500);
			say("Frame Warp switched %s (F10)", on ? "on" : "off");
		}
	}
	held = down;
	// Page Up and Page Down: frames drawn further ahead and less far, a tenth at a time (a higher beep: further).
	static bool held_more = false, held_less = false;
	const bool more = (GetAsyncKeyState(VK_PRIOR) & 0x8000) != 0, less = (GetAsyncKeyState(VK_NEXT) & 0x8000) != 0;
	if (((more && !held_more) || (less && !held_less)) && g_set_frame_camera != nullptr)
	{
		DWORD process = 0;
		GetWindowThreadProcessId(GetForegroundWindow(), &process);
		if (process == GetCurrentProcessId())
		{
			const float step = more && !held_more ? 0.1f : -0.1f;
			step_ahead(step);
			beep(static_cast<DWORD>(600 + 400 * g_ahead_share.load()));
		}
	}
	held_more = more;
	held_less = less;

	if (!g_on.load() || g_gave_up.load())
	{
		g_stats.off++;
		return;
	}
	// (The experiment with frame generation: 1, nothing is warped.)
	const int fg = g_dlssg_asked.load() != 0 ? g_fg_test.load(std::memory_order_relaxed) : 0;
	if (fg == 1)
		return;
	reshade::api::device *device = swapchain->get_device();
	if (device->get_api() != reshade::api::device_api::d3d12 || queue == nullptr)
		return;
	g_device = reinterpret_cast<ID3D12Device *>(device->get_native());

	// The frame being presented: its camera, its depth, and how far the mouse has gone since it was simulated.
	const bool spaced = timing.active && fg == 3 && g_spaced.load() && !g_freeze.load();
	const uint32_t index = spaced ? timing.marker : g_presenting.load(std::memory_order_relaxed);
	const uint64_t now = now_us();
	const int64_t mouse[2] = {g_mouse_x.load(std::memory_order_relaxed), g_mouse_y.load(std::memory_order_relaxed)};
	Frame frame, before, after;
	ComPtr<ID3D12Resource> depth, motion;
	double per_count[2] = {};
	EnterCriticalSection(&g_lock);
	frame = g_frames[index & 63];
	before = g_frames[(index - 1) & 63];
	if (spaced && (timing.step == 2 || timing.fallback == 2))
		after = g_frames[(index + 1) & 63];
	if (frame.index == index && frame.depth >= 0)
		depth = g_depth[frame.depth];
	if (frame.index == index && frame.motion >= 0)
		motion = g_motion[frame.motion];
	for (int i = 0; i < 2; i++)
		per_count[i] = g_axis[i].known && g_axis[i].trust >= TRUST_ON ? g_axis[i].per_count : 0.0;
	const uint64_t camera_us = frame.index == index && frame.handed != 0 && g_handed_count >= frame.handed && g_handed_count - frame.handed < 16 ?
		g_handed[(frame.handed - 1) % 16].us : 0;
	const uint64_t before_camera_us = before.handed != 0 && g_handed_count >= before.handed && g_handed_count - before.handed < 16 ?
		g_handed[(before.handed - 1) % 16].us : 0;
	g_retired.erase(std::remove_if(g_retired.begin(), g_retired.end(), [&](const auto &old) { return old.first <= presents; }), g_retired.end());
	LeaveCriticalSection(&g_lock);

	if (frame.index != index || !frame.has_camera || !frame.has_mouse)
	{
		g_stats.no_camera++;
		return;
	}
	g_osd_trusted.store(per_count[0] != 0 || per_count[1] != 0, std::memory_order_relaxed);
	const bool testing = g_selftest > 0 && depth != nullptr;
	if (testing)
		g_selftest--;
	// (The experiment with frame generation: 2 and 3, this is a picture it made, on the way from the frame before to this one.)
	const bool generated = fg >= 2 && !testing && g_fg_size > 1 && g_fg_place + 1 < g_fg_size && before.index == index - 1 && before.has_camera;
	// Spaced callbacks already sample at separate times. Preserve the user's Input delay.
	const uint64_t earlier_us = generated && !spaced ? fg_earlier_us() : 0;
	const double original_part = generated ? static_cast<double>(g_fg_place + 1) / g_fg_size : 1.0;
	Axes drawn = generated ? partway(before.axes, frame.axes, original_part) : frame.axes;
	// A look at the warp itself (the menu's Advanced part): a frozen frame is warped in place of the game's, and the
	// aimed camera may see wider than the one the picture was drawn with. Black is switched on with either, and off
	// again after, unless it was set by hand.
	const bool want_frozen = !testing && g_freeze.load(std::memory_order_relaxed);
	if (!want_frozen && g_frozen.have)
		unfreeze();
	const bool frozen = want_frozen && g_frozen.have;
	const float zoom = testing ? 0.0f : g_zoom_out.load(std::memory_order_relaxed);
	const bool looking = want_frozen || zoom > 0.5f;
	{
		static bool looked = false;
		if (looking && !looked && !g_black.load())
		{
			g_black.store(true);
			g_black_auto.store(true);
		}
		if (!looking && looked && g_black_auto.exchange(false))
			g_black.store(false);
		looked = looking;
	}
	views::Pose orbit = testing || frozen ? views::Pose{} : frame.profile;
	if (!testing && !frozen && generated && (orbit.mode != views::First || before.profile.mode != views::First))
		orbit = views::interpolate(before.profile,orbit,original_part);
	double part = original_part;
	if (spaced && timing.step != spaced_2x::unknown)
	{
		const int step = spaced_camera(timing, before, frame, after, original_part, drawn, orbit);
		if (step != spaced_2x::unknown)
			part = (step + 1) * 0.5;
	}
	const Axes from = frozen ? g_frozen.axes : drawn;
	// (For the markers in the HUD, which go with the picture whether it is warped or not.)
	const Frame &beside_it = part > 1 ? after : before;
	if (!frozen && !testing && frame.has_pos && (part == 1 || beside_it.has_pos))
	{
		g_shown.known = true;
		g_shown.axes = drawn;
		g_shown.moment = index - 1.0 + part;
		for (int i = 0; i < 3; i++)
			g_shown.pos[i] = part == 1 ? frame.pos[i] : frame.pos[i] + (beside_it.pos[i] - frame.pos[i]) * std::fabs(1 - part);
		memcpy(g_shown.view_to_clip, frame.view_to_clip, sizeof(g_shown.view_to_clip));
	}
	if (orbit.pause()) return;
	// (How far back the mouse is looked up at most: see report_to_aim_by.)
	uint64_t floor = frame.game_took, floor_us = 0;
	if (generated && before.has_mouse && before.taken && before.game_took <= frame.game_took && before.simulated_us != 0 &&
		frame.simulated_us >= before.simulated_us)
	{
		floor = before.game_took;
		floor_us = before.simulated_us + (frame.simulated_us - before.simulated_us) * (g_fg_place + 1) / g_fg_size;
	}
	// The mouse since the frame was simulated: as the game has read it, or,
	// from the reader, as it has arrived.
	double counts[2] = {static_cast<double>(mouse[0] - frame.mouse[0]), static_cast<double>(mouse[1] - frame.mouse[1])};
	int64_t base[2] = {};
	bool have_base = false;
	uint64_t selected_report = 0;
	if (frame.taken && g_taken.load(std::memory_order_relaxed))
	{
		const uint64_t newest = g_arrived_count.load(std::memory_order_acquire);
		if (newest >= frame.game_took && newest - floor < ARRIVED - 2)
		{
			selected_report = report_to_aim_by(newest, floor, now, earlier_us, floor_us);
			const Arrived &then = g_arrived[frame.game_took % ARRIVED], &latest = g_arrived[selected_report % ARRIVED];
			counts[0] = static_cast<double>(latest.sum_x - then.sum_x);
			counts[1] = static_cast<double>(latest.sum_y - then.sum_y);
			base[0] = then.sum_x;
			base[1] = then.sum_y;
			have_base = true;
			g_stats.fresh++;
			g_stats.fresh_reports += newest - frame.game_took;
		}
	}
	// Movement in the warp: the camera is put where the newest camera the game has handed over stands (see g_next).
	// A frame is warped for it while the camera is on its way (a camera stood somewhere else than the one before it in
	// the last 150 ms): the next camera may yet come before the card runs the warp.
	double moved[3] = {};
	bool walking = false;
	if (orbit.mode == views::First && !testing && !generated && g_move.load(std::memory_order_relaxed) && g_set_frame_camera != nullptr && frame.handed != 0 &&
		g_place_score.load(std::memory_order_relaxed) >= PLACE_ON)
	{
		Next next;
		{
			std::lock_guard<std::mutex> hold(g_next_lock);
			next = g_next;
		}
		if (next.serial > frame.handed)
			stepped(frame.handed_pos, next.pos, moved);
		walking = next.stepped_us != 0 && now - next.stepped_us < 150000;
	}
	if (frozen)
	{
		// (To where the newest camera the game has handed over stands: any distance from where the frame was drawn.)
		moved[0] = moved[1] = moved[2] = 0;
		walking = false;
		Next next;
		{
			std::lock_guard<std::mutex> hold(g_next_lock);
			next = g_next;
		}
		if (g_frozen.has_pos && next.serial != 0)
		{
			for (int i = 0; i < 3; i++)
				moved[i] = next.pos[i] - g_frozen.pos[i];
			walking = true;
		}
	}
	// The mouse may yet move before the card runs the warp: a frame is warped
	// while the mouse is in motion, whether or not it has moved since the frame.
	const uint64_t reported = g_last_report_us.load(std::memory_order_relaxed);
	const bool lately = have_base && reported != 0 && now - reported < 150000;
	// A frame drawn ahead of the game's own camera is warped whatever the mouse does: back by what the mouse did not do.
	const double lead[2] = {testing ? 0.0 : frame.lead[0], testing ? 0.0 : frame.lead[1]};
	const bool ahead = lead[0] != 0 || lead[1] != 0;
	// The stick (see "The stick"): how far it has turned the view since this frame's camera, by now. A frame is
	// warped for it while the stick is turning the view (it did in the last 150 ms).
	double sticked[2] = {};
	uint64_t stick_floor_us = 0;
	bool stick_read = false, stick = false;
	if (!testing && g_stick_on.load(std::memory_order_relaxed) && g_look_hooked && frame.has_lead && camera_us != 0 && (!generated || before_camera_us != 0))
	{
		// (A picture frame generation made: not before the time its own camera is of.)
		stick_floor_us = generated ? before_camera_us + (camera_us - std::min(camera_us, before_camera_us)) * (g_fg_place + 1) / g_fg_size : camera_us;
		double at[2];
		stick_at(stick_aim_us(now, earlier_us, stick_floor_us), at);
		sticked[0] = at[0] - frame.stick[0];
		sticked[1] = at[1] - frame.stick[1];
		stick_read = true;
		const uint64_t turned_us = g_stick_us.load(std::memory_order_relaxed);
		stick = turned_us != 0 && now - std::min(now, turned_us) < 150000;
		if (stick)
		{
			g_osd_trusted.store(true, std::memory_order_relaxed);
			g_stick_warped.fetch_add(1, std::memory_order_relaxed);
		}
	}
	if (!testing && counts[0] == 0 && counts[1] == 0 && !lately && !walking && !ahead && !looking && !stick)
	{
		g_stats.still++;
		g_able_us.store(now, std::memory_order_relaxed);
		return;
	}
	if (!testing && per_count[0] == 0 && per_count[1] == 0 && !walking && !ahead && !looking && !stick)
	{
		g_stats.untold++;
		return;
	}
	// The pitch stops short of straight up and down, as the game's does.
	const double steepest = 1.4, pitch = pitch_of(frame.axes.fwd), game_pitch = pitch - lead[1];
	double turn[2] = {per_count[0] * counts[0] + sticked[0] - lead[0], per_count[1] * counts[1] + sticked[1]};
	turn[1] = (std::fabs(game_pitch) < steepest ? std::clamp(game_pitch + turn[1], -steepest, steepest) : game_pitch) - pitch;
	if (testing)
	{
		turn[0] = 0.003;
		turn[1] = 0;
	}
	const Axes wanted = turned(frame.axes, turn[0], turn[1]);
	const double angle = between(from.fwd, wanted.fwd);
	if (!frozen && !(angle < 0.6))
	{
		g_stats.cut++;
		return;
	}
	if (depth == nullptr && !frozen)
	{
		g_stats.no_depth++;
		return;
	}

	ID3D12Resource *back = reinterpret_cast<ID3D12Resource *>(swapchain->get_current_back_buffer().handle);
	ID3D12CommandQueue *native_queue = reinterpret_cast<ID3D12CommandQueue *>(queue->get_native());
	if (back == nullptr || native_queue == nullptr || !own_objects())
		return;
	if (!g_warp.tried())
		g_warp.init(g_list_device.Get(), beside(L""), beside(L"framewarp-ngx-logs"));
	if (!g_warp.ready())
	{
		if (!g_gave_up.exchange(true))
			say("Frame Warp: NVIDIA's runtime is not usable here (%s); the game's frames are shown as they are", g_warp.status().c_str());
		return;
	}

	const D3D12_RESOURCE_DESC desc = back->GetDesc();
	// The picture is written by a compute pass: a format one can write that way, and copy to the buffer's.
	DXGI_FORMAT written = DXGI_FORMAT_UNKNOWN;
	switch (desc.Format)
	{
	case DXGI_FORMAT_R8G8B8A8_UNORM:
	case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB:
		written = DXGI_FORMAT_R8G8B8A8_UNORM;
		break;
	case DXGI_FORMAT_R10G10B10A2_UNORM:
	case DXGI_FORMAT_R16G16B16A16_FLOAT:
		written = desc.Format;
		break;
	default:
		break;
	}
	if (written == DXGI_FORMAT_UNKNOWN)
	{
		if (!g_said_format)
			say("Frame Warp: the swap chain's format %u is not one the warp is written to here; no warp", static_cast<uint32_t>(desc.Format));
		g_said_format = true;
		return;
	}
	const uint64_t like[3] = {desc.Width, desc.Height, static_cast<uint64_t>(desc.Format)};
	if (memcmp(like, g_picture_like, sizeof(like)) != 0 || g_output == nullptr)
	{
		forget_picture();
		g_output = texture(written, desc.Width, desc.Height, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
		if (g_output == nullptr)
			return;
		memcpy(g_picture_like, like, sizeof(like));
	}
	// (The picture's size changed: the frozen frame went with it.)
	if (frozen && !g_frozen.have)
		return;
	turn_pictures();
	if (g_colour == nullptr && (g_colour = texture(written, desc.Width, desc.Height, D3D12_RESOURCE_FLAG_NONE)) == nullptr)
		return;

	const uint8_t slot = static_cast<uint8_t>(g_warps % 4);
	Own &own = g_own[slot];
	wait_for(own.sent);
	if (FAILED(own.allocator->Reset()) || FAILED(g_list->Reset(own.allocator.Get(), nullptr)))
		return;
	ID3D12GraphicsCommandList *list = g_list.Get();

	float rendered[16], aimed[16];
	world_to_view(from, rendered);
	// (The projections: the one the picture was drawn with, and for the aimed camera the same seeing `zoom` degrees wider.)
	const float *const clip_drawn = frozen ? g_frozen.view_to_clip : frame.view_to_clip;
	float clip_aimed[16];
	memcpy(clip_aimed, clip_drawn, sizeof(clip_aimed));
	if (zoom > 0.5f && clip_drawn[5] != 0)
	{
		const double half = std::atan(1.0 / std::fabs(clip_drawn[5])), wider = std::min(half + zoom * 0.5 * 3.14159265358979 / 180.0, 1.5);
		const float by = static_cast<float>(std::tan(half) / std::tan(wider));
		for (const int i : {0, 5, 8, 9})
			clip_aimed[i] *= by;
	}
	// Clean fast turns: not in a look at the warp itself, nor under the extra frames (which are there to turn further).
	const float clean = testing || looking || frozen || g_black.load(std::memory_order_relaxed) || g_extra_fps.load(std::memory_order_relaxed) > 0 ? 0.0f :
		g_clean.load(std::memory_order_relaxed);
	WarpInputs in;
	in.colour = g_colour.Get();
	in.depth = depth.Get();
	in.output = g_output.Get();
	in.width = static_cast<uint32_t>(desc.Width);
	in.height = desc.Height;
	in.depthWidth = frame.depth_size[0];
	in.depthHeight = frame.depth_size[1];
	in.depthInverted = frame.depth_inverted;
	in.renderedWorldToView = rendered;
	in.renderedViewToClip = clip_drawn;
	in.targetWorldToView = aimed;
	in.targetViewToClip = clip_aimed;
	// The cameras as they are now, in the buffer the card reads them from when it runs the warp.
	float both[32];
	EnterCriticalSection(&g_late_lock);
	own.rendered = from;
	own.clean = clean * 3.14159265358979 / 180.0;
	own.lead[0] = lead[0];
	own.lead[1] = lead[1];
	memcpy(own.view_to_clip, clip_drawn, sizeof(own.view_to_clip));
	const Axes target = clean_aim(own, wanted);
	views::displacement(orbit, from, target, moved);
	world_to_view_at(target, moved, aimed);
	Latewarp::buildMatrixBuffer(both, aimed, clip_aimed, rendered, clip_drawn);
	memcpy(own.map, both, sizeof(both));
	own.profile = orbit;
	own.axes = frame.axes;
	memcpy(own.clip_aimed, clip_aimed, sizeof(own.clip_aimed));
	own.any_distance = frozen;
	own.earlier_us = earlier_us;
	if (fg >= 2)
		(generated ? g_fg.warped : g_fg.warped_real)++;
	own.per_count[0] = per_count[0];
	own.per_count[1] = per_count[1];
	own.base[0] = base[0];
	own.base[1] = base[1];
	own.took = floor;
	own.floor_us = floor_us;
	own.again_mouse = have_base && !testing;
	own.stick = stick_read;
	own.stick_base[0] = frame.stick[0];
	own.stick_base[1] = frame.stick[1];
	own.stick_was[0] = sticked[0];
	own.stick_was[1] = sticked[1];
	own.stick_floor_us = stick_floor_us;
	own.again = !testing && (have_base || walking || stick_read);
	own.moving = counts[0] != 0 || counts[1] != 0 || testing || walking || ahead || stick;
	own.turn[0] = turn[0];
	own.turn[1] = turn[1];
	own.place = walking;
	own.handed = frozen ? 0 : frame.handed;
	own.camera_us = frozen || generated || testing ? 0 : camera_us;
	memcpy(own.pos, frozen ? g_frozen.pos : frame.handed_pos, sizeof(own.pos));
	own.simulated_us = frame.simulated_us;
	own.handed_us = own.aimed_us = now;
	LeaveCriticalSection(&g_late_lock);
	rec("W,%llu,%u,%llu,%llu,%llu,%.9g,%.9g,%.7f,%.7f,%.7f,%.7f,%u,%u,%d,%d,%d\n", now, index, frame.handed, frame.game_took,
		g_arrived_count.load(std::memory_order_relaxed), per_count[0], per_count[1], lead[0], lead[1], turn[0], turn[1], g_fg_place, g_fg_size,
		generated ? 1 : 0, frozen ? 1 : 0, have_base ? 1 : 0);
	in.matrixBuffer = own.buffer.Get();

	// The frame without its HUD, if the game handed it over for this frame and it is the picture's size: NVIDIA's
	// runtime then warps what is under the HUD and leaves the HUD. The HUD's own layer too, from a game that hands
	// that over; from one that does not, its cover is worked out here.
	// (Under frame generation: the game's own picture of a frame has that frame's picture without the HUD, by the
	// frame's number. A picture frame generation made has none: see APART_SOURCE. Nor has one more than a frame's
	// pictures were counted to be, which may be either.)
	ComPtr<ID3D12Resource> scene = g_present_hudless, hud_layer = g_present_ui;
	// (And the newest frame's the game handed both over for: this frame's, or the one before it.)
	ComPtr<ID3D12Resource> near_scene, near_layer;
	const bool beyond = fg >= 2 && g_fg_size > 1 && g_fg_place >= g_fg_size;
	if (fg >= 2)
	{
		EnterCriticalSection(&g_lock);
		scene = g_scenes[index & 3].index == index ? g_scenes[index & 3].picture : nullptr;
		hud_layer = g_scenes[index & 3].index == index ? g_scenes[index & 3].layer : nullptr;
		for (uint32_t back_by = 0; back_by < 2 && (near_scene == nullptr || near_layer == nullptr); back_by++)
		{
			const Scene &one = g_scenes[(index - back_by) & 3];
			near_scene = one.index == index - back_by ? one.picture : nullptr;
			near_layer = one.index == index - back_by ? one.layer : nullptr;
		}
		LeaveCriticalSection(&g_lock);
	}
	// (While the count of pictures to a frame does not hold, no picture is taken for the game's own: taken wrongly, a
	// picture frame generation made would be warped with another frame's picture without the HUD, and the two do not
	// agree anywhere. It is handled as one that may be either.)
	const bool unsure = fg >= 2 && g_fg_steady < 2;
	if (unsure)
		g_fg.unsure++;
	// (The HUD's layer: one the game tagged, without frame generation; one found in the game's draws, if wanted.)
	const bool native_layer = g_ui_native.load(std::memory_order_relaxed);
	bool have[2] = {scene != nullptr && !generated && !beyond && !unsure,
		hud_layer != nullptr && (native_layer ? g_game_cover.load(std::memory_order_relaxed) && !generated && !beyond && !unsure : fg < 2)};
	for (int i = 0; i < 2; i++)
	{
		if (!have[i])
			continue;
		Layer &layer = i == 0 ? g_hudless : g_ui;
		ID3D12Resource *const copy = i == 0 ? scene.Get() : hud_layer.Get();
		const D3D12_RESOURCE_DESC ours = copy->GetDesc();
		have[i] = ours.Width == desc.Width && ours.Height == desc.Height;
		if (have[i] && g_present_held[i] != nullptr && fg < 2)
		{
			// (Not copied when it was tagged: the game keeps it until the present, in the state it said.)
			const D3D12_RESOURCE_DESC theirs = g_present_held[i]->GetDesc();
			if (theirs.Width != ours.Width || theirs.Height != ours.Height || readable(theirs.Format) != static_cast<DXGI_FORMAT>(layer.like[2]))
			{
				have[i] = false;
				continue;
			}
			const D3D12_RESOURCE_STATES tagged = static_cast<D3D12_RESOURCE_STATES>(g_present_held_state[i]);
			const bool as_it_is = (tagged & D3D12_RESOURCE_STATE_COPY_SOURCE) != 0;
			D3D12_RESOURCE_BARRIER to[2] = {transition(copy, REST, D3D12_RESOURCE_STATE_COPY_DEST), transition(g_present_held[i], tagged, D3D12_RESOURCE_STATE_COPY_SOURCE)};
			D3D12_RESOURCE_BARRIER from[2] = {transition(copy, D3D12_RESOURCE_STATE_COPY_DEST, REST), transition(g_present_held[i], D3D12_RESOURCE_STATE_COPY_SOURCE, tagged)};
			list->ResourceBarrier(as_it_is ? 1 : 2, to);
			list->CopyResource(copy, g_present_held[i]);
			list->ResourceBarrier(as_it_is ? 1 : 2, from);
		}
	}
	const bool pq = written == DXGI_FORMAT_R10G10B10A2_UNORM;
	bool hud = have[0] && (!pq || hud_surface(written, scene->GetDesc().Format));
	const bool worked_out = hud && !have[1];
	if (worked_out && !cover_objects(desc.Width, desc.Height))
		hud = false;
	// (A look at the step below without frame generation: the frame's own picture goes through it.)
	// (The picture has no HUD in it: it is warped whole, and the HUD is laid on after. See "The HUD, laid on last".)
	const bool bare = bare_picture(index, nullptr, nullptr);
	if (bare)
		hud = false;
	const bool swap_test = fg < 2 && hud && !worked_out && native_layer && g_swap_test.load(std::memory_order_relaxed);
	if (swap_test)
	{
		near_scene = scene;
		near_layer = hud_layer;
		hud = false;
	}
	// (Any picture under frame generation the game's own frame was not taken for, where the game's own cover is had:
	// the game's frame is put under the HUD. See SWAP_SOURCE.)
	const auto fits = [&desc](ID3D12Resource *one) {
		if (one == nullptr)
			return false;
		const D3D12_RESOURCE_DESC its = one->GetDesc();
		return its.Width == desc.Width && its.Height == desc.Height;
	};
	// With staggered 2x even an apparent real picture can have an adjacent
	// frame's token. Keep the actual presented colour outside the native HUD.
	const bool current_picture = spaced && hud && pq && !worked_out && !frozen;
	const bool swap = (!hud || current_picture) && !bare && (fg >= 2 || swap_test) && native_layer && g_game_cover.load(std::memory_order_relaxed) && fits(near_scene.Get()) &&
		fits(near_layer.Get()) && (!pq || (hud_surface(written, near_scene->GetDesc().Format) &&
			near_scene->GetDesc().Format == near_layer->GetDesc().Format)) && fg_hud_objects(written, desc.Width, desc.Height);
	if (current_picture && swap) hud = false;
	// (Else, a picture frame generation made: the HUD of the game's frame before it, or of one not long before, is taken off it.)
	const bool unhud = !hud && !swap && !bare && (generated || beyond || unsure) && fg_hud_objects(written, desc.Width, desc.Height) && index - g_fg_apart_of - 1 < 4;
	const bool left = hud || swap || unhud || bare;
	if (left && !g_said_hud)
		say("Frame Warp: the game hands over the frame without its HUD: the HUD is left out of the warp (its cover %s)",
			worked_out ? "worked out from the frame with it and the frame without" : "as the game gives it");
	if (!left && g_said_hud && !g_said_no_hud)
		say("Frame Warp: the game no longer hands over the frame without its HUD: the HUD is warped with the picture");
	g_said_no_hud = !left && g_said_hud;
	g_said_hud = left || (g_said_hud && !g_said_no_hud);

	// The buffer's picture into ours, warped, and back into the buffer.
	D3D12_RESOURCE_BARRIER barriers[2] = {transition(back, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_COPY_SOURCE),
		transition(g_colour.Get(), REST, D3D12_RESOURCE_STATE_COPY_DEST)};
	list->ResourceBarrier(2, barriers);
	list->CopyResource(g_colour.Get(), back);
	barriers[0] = transition(g_colour.Get(), D3D12_RESOURCE_STATE_COPY_DEST, REST);
	barriers[1] = transition(g_output.Get(), REST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
	list->ResourceBarrier(2, barriers);
	// What the camera holds (the gun, the arms) is left where it is: NVIDIA's mask, filled from the depth and the motion vectors.
	// (The motion vectors only in Cyberpunk 2077, known by its planes' cameras: elsewhere this has not been tried.)
	const float gun = g_gun_metres.load(std::memory_order_relaxed), reach = g_planes_hooked ? g_gun_reach.load(std::memory_order_relaxed) : 0.0f;
	if (frame.profile.mode == views::First && !frozen && gun > 0 && frame.view_to_clip[11] == 1 && frame.view_to_clip[14] != 0 && pass_objects() &&
		work_out_mask(list, own.views.Get(), 32, frame, depth.Get(), motion.Get(), gun, reach, static_cast<float>(1 - part), g_gun_wider.load(std::memory_order_relaxed)))
	{
		in.noWarpMask = g_mask.Get();
		in.maskWidth = in.depthWidth;
		in.maskHeight = in.depthHeight;
		g_stats.masked++;
	}
	if (hud)
	{
		if (worked_out)
			work_out_cover(list, own, g_colour.Get(), scene.Get(), in.width, in.height);
		in.backbuffer = g_colour.Get();
		in.colour = scene.Get();
		in.uiColorAlpha = worked_out ? g_cover.Get() : hud_layer.Get();
		g_stats.hud++;
		// (Under frame generation: what the HUD added to this frame and its cover, for the pictures made of the next.)
		// (The cover: worked out; or the game's own layer of this frame, kept as it is.)
		if (fg >= 2 && fg_hud_objects(written, desc.Width, desc.Height))
		{
			two_into_one(list, own, 5, g_apart_signature.Get(), g_apart_pipeline.Get(), g_colour.Get(), scene.Get(), g_fg_apart.Get(), in.width, in.height);
			if (worked_out)
				two_into_one(list, own, 8, g_cover_signature.Get(), g_cover_pipeline.Get(), g_colour.Get(), scene.Get(), g_fg_cover.Get(), in.width, in.height);
			g_fg_layer = worked_out ? nullptr : hud_layer;
			g_fg_apart_of = index;
		}
	}
	else if (swap)
	{
		three_into_one(list, own.views.Get(), 24, pq ? g_pq_scene_signature.Get() : g_swap_signature.Get(),
			pq ? g_pq_scene_pipeline.Get() : g_swap_pipeline.Get(), g_colour.Get(), near_scene.Get(), near_layer.Get(), g_fg_scene.Get(), in.width, in.height);
		in.backbuffer = g_colour.Get();
		in.colour = g_fg_scene.Get();
		in.uiColorAlpha = near_layer.Get();
		g_stats.hud++;
		if (!current_picture)
		{
			g_ui_made_own.fetch_add(1, std::memory_order_relaxed);
			g_fg.unhud++;
		}
	}
	else if (unhud)
	{
		two_into_one(list, own, 11, g_unhud_signature.Get(), g_unhud_pipeline.Get(), g_colour.Get(), g_fg_apart.Get(), g_fg_scene.Get(), in.width, in.height);
		in.backbuffer = g_colour.Get();
		in.colour = g_fg_scene.Get();
		in.uiColorAlpha = g_fg_layer != nullptr ? g_fg_layer.Get() : g_fg_cover.Get();
		(g_fg_layer != nullptr ? g_ui_made_own : g_ui_made_worked).fetch_add(1, std::memory_order_relaxed);
		g_stats.hud++;
		g_fg.unhud++;
	}
	if (pq && (hud || swap) && !worked_out)
	{
		static bool said = false;
		if (!said)
			say("Frame Warp: HDR10 PQ game picture and HUD-free scene, fractional HUD alpha passed to Latewarp");
		said = true;
	}
	// A look at the warp itself. Frozen: the kept pictures are warped in place of this frame's; or, at the present
	// the frame is frozen at, this frame's pictures are kept.
	if (frozen)
	{
		in.colour = g_frozen.picture.Get();
		in.backbuffer = g_frozen.shown.Get();
		in.uiColorAlpha = g_frozen.cover.Get();
		in.depth = g_frozen.depth.Get();
		in.depthWidth = g_frozen.depth_size[0];
		in.depthHeight = g_frozen.depth_size[1];
		in.depthInverted = g_frozen.depth_inverted;
		in.noWarpMask = g_frozen.mask.Get();
		in.maskWidth = g_frozen.mask_size[0];
		in.maskHeight = g_frozen.mask_size[1];
	}
	else if (want_frozen)
	{
		g_frozen.picture = kept(list, in.colour);
		g_frozen.shown = kept(list, in.backbuffer);
		g_frozen.cover = kept(list, in.uiColorAlpha);
		g_frozen.depth = kept(list, in.depth);
		g_frozen.mask = kept(list, in.noWarpMask);
		// (What is let go of here was just copied into on this list: let go of once the card is done with it.)
		const auto let_go = [](ComPtr<ID3D12Resource> &old) {
			if (old == nullptr)
				return;
			EnterCriticalSection(&g_lock);
			g_retired.emplace_back(g_presents.load() + 600, std::move(old));
			LeaveCriticalSection(&g_lock);
			old.Reset();
		};
		if (g_frozen.shown == nullptr || g_frozen.cover == nullptr)
		{
			let_go(g_frozen.shown);
			let_go(g_frozen.cover);
		}
		g_frozen.axes = drawn;
		memcpy(g_frozen.view_to_clip, frame.view_to_clip, sizeof(g_frozen.view_to_clip));
		g_frozen.depth_size[0] = in.depthWidth;
		g_frozen.depth_size[1] = in.depthHeight;
		g_frozen.depth_inverted = in.depthInverted;
		g_frozen.mask_size[0] = g_frozen.mask != nullptr ? in.maskWidth : 0;
		g_frozen.mask_size[1] = g_frozen.mask != nullptr ? in.maskHeight : 0;
		g_frozen.has_pos = g_set_frame_camera != nullptr && frame.handed != 0 && g_place_score.load(std::memory_order_relaxed) >= PLACE_ON;
		memcpy(g_frozen.pos, frame.handed_pos, sizeof(g_frozen.pos));
		g_frozen.have = g_frozen.picture != nullptr && g_frozen.depth != nullptr;
		say("Frame Warp: the frame is frozen: %s (its HUD %s, the gun's mask %s, the camera's place %s)", g_frozen.have ? "kept" : "it could not be kept",
			g_frozen.shown != nullptr ? "kept" : "none", g_frozen.mask != nullptr ? "kept" : "none", g_frozen.has_pos ? "known" : "not known");
		if (!g_frozen.have)
		{
			// (Not tried again at every present.)
			for (ComPtr<ID3D12Resource> *old : {std::addressof(g_frozen.picture), std::addressof(g_frozen.shown), std::addressof(g_frozen.cover),
					 std::addressof(g_frozen.depth), std::addressof(g_frozen.mask)})
				let_go(*old);
			g_frozen = Frozen{};
			g_freeze.store(false);
		}
	}
	// Black where nothing was warped: the picture of places is warped in place of the frame (see CODES_SOURCE).
	ID3D12Resource *const picture = in.colour, *const shown = in.backbuffer, *const cover = in.uiColorAlpha;
	// (Places are told in 12 bits each way; the depth is read as one number a pixel.)
	const DXGI_FORMAT depth_format = in.depth != nullptr ? in.depth->GetDesc().Format : DXGI_FORMAT_UNKNOWN;
	const bool black = !testing && g_dump != 1 && g_black.load(std::memory_order_relaxed) && desc.Width <= 4096 && desc.Height <= 4096 &&
		(depth_format == DXGI_FORMAT_R32_FLOAT || depth_format == DXGI_FORMAT_R16_UNORM) && look_objects(written, desc.Width, desc.Height);
	if (black)
	{
		if (!g_codes_filled)
		{
			two_into_one(list, own, 14, g_codes_signature.Get(), g_codes_pipeline.Get(), g_look.Get(), g_look.Get(), g_codes.Get(), in.width, in.height);
			g_codes_filled = true;
		}
		in.colour = g_codes.Get();
		in.backbuffer = nullptr;
		in.uiColorAlpha = nullptr;
	}
	// (While the add-on's own layer covers the game's window, the game's own frame is not warped here: it is not seen,
	// and its pictures are warped on the layer.)
	const bool covered = g_over_showing.load() && g_extra_fps.load() > 0 && g_dump != 1 && !testing;
	bool ran = false;
	if (!covered)
	{
		std::lock_guard<std::mutex> hold(g_ngx_lock);
		ran = g_warp.evaluate(list, in);
	}
	if (ran && g_shown.known)
		list->CopyBufferRegion(g_marks_cameras.Get(), 0, own.buffer.Get(), 0, sizeof(both));
	const bool evaluated = ran || covered;
	const bool rebuilt = ran && black;
	barriers[0] = transition(g_output.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, ran && !rebuilt ? D3D12_RESOURCE_STATE_COPY_SOURCE : REST);
	barriers[1] = transition(back, D3D12_RESOURCE_STATE_COPY_SOURCE, ran ? D3D12_RESOURCE_STATE_COPY_DEST : D3D12_RESOURCE_STATE_PRESENT);
	list->ResourceBarrier(2, barriers);
	bool dumped = false;
	if (ran)
	{
		if (rebuilt)
		{
			rebuild(list, own, in, picture, shown, cover);
			list->CopyResource(back, g_look.Get());
		}
		else
		{
			// (The edge the warp made up, smeared: see SMEAR_SOURCE. The cameras are the ones the card reads for the warp.)
			const float smear = g_smear.load(std::memory_order_relaxed);
			if (smear > 0.01f && !frozen && !testing && in.matrixBuffer == own.buffer.Get() && own.buffer != nullptr && smear_objects(written, desc.Width, desc.Height))
			{
				D3D12_RESOURCE_BARRIER turn_to = transition(g_output.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, REST);
				list->ResourceBarrier(1, &turn_to);
				smear_edge(list, own, g_output.Get(), in.uiColorAlpha, in.width, in.height, in.depthInverted, smear);
				D3D12_RESOURCE_BARRIER both[2] = {transition(g_output.Get(), REST, D3D12_RESOURCE_STATE_COPY_SOURCE),
					transition(g_smeared.Get(), REST, D3D12_RESOURCE_STATE_COPY_SOURCE)};
				list->ResourceBarrier(2, both);
				list->CopyResource(back, g_smeared.Get());
				both[1] = transition(g_smeared.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, REST);
				list->ResourceBarrier(1, &both[1]);
				g_smears.fetch_add(1, std::memory_order_relaxed);
			}
			else
				list->CopyResource(back, g_output.Get());
		}
		// A look at this warp, if one is wanted (in the self-test: of its 300th).
		static bool looked = false;
		if ((g_dump_made ? swap || unhud || (bare && generated) : hud || (bare && !generated)) && !frozen && !rebuilt && angle > (testing ? 0.002 : 0.01) && (g_dump == 1 || (testing && g_selftest <= 300 && g_dump == 0 && !looked)))
		{
			ID3D12Resource *const pictures[6] = {g_colour.Get(), in.colour, in.uiColorAlpha, g_output.Get(), depth.Get(), hud_layer.Get()};
			g_dump_projection[0] = frame.view_to_clip[10];
			g_dump_projection[1] = frame.view_to_clip[14];
			dumped = dump_record(list, pictures);
			looked = looked || testing;
			g_dump_angle = angle;
		}
		// (And a run of pictures, if one is wanted: begun at a warp that turns the picture.)
		// (In play: begun only while frame generation makes pictures and the HUD is being left where it is.)
		if (!rebuilt && g_burst_state == 1 && ((angle > 0.004 && (g_harness || (g_fg_size > 1 && left))) || !g_burst.empty()) && g_burst.size() < BURST_COUNT)
		{
			char note[240];
			snprintf(note, sizeof(note), "present %llu at %llu us: frame %u, picture %u of %u, %s%s%s; HUD %s; cover %s; warp %.4f degrees",
				static_cast<unsigned long long>(g_presents.load()), static_cast<unsigned long long>(now), static_cast<uint32_t>(index), g_fg_place + 1, g_fg_size,
				generated ? "made by frame generation" : "the game's own", beyond ? ", beyond the count" : "", unsure ? ", count not steady" : "",
				bare ? "laid on after the warp" : hud ? "left (own frame)" : swap ? "left (the game's frame put under it)" : unhud ? "left (taken off a made picture)" : "WARPED WITH THE PICTURE",
				!left ? "none" : hud ? (worked_out ? "worked out" : "the game's") : swap ? "the game's, of the newest frame" : g_fg_layer != nullptr ? "the game's, of the frame before" : "worked out, of the frame before",
				angle * 57.29577951308232);
			burst_record(list, g_colour.Get(), g_output.Get(), note);
		}
		barriers[0] = transition(rebuilt ? g_look.Get() : g_output.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, REST);
		barriers[1] = transition(back, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PRESENT);
		list->ResourceBarrier(2, barriers);
	}	if (FAILED(list->Close()))
		return;
	ID3D12CommandList *lists[] = {g_list_inside};
	g_behind_sum += g_sent - std::min(g_sent, g_fence->GetCompletedValue());
	// The card tells when it gets to the warp, and waits there for the gate.
	const uint64_t gate = ++g_gates;
	g_gate_at_us[gate % 64] = now;
	g_sent++;
	g_sent_at_us[g_sent % 64] = now;
	g_sent_simulated_us[g_sent % 64] = 0;
	g_sent_kind[g_sent % 64] = 1;
	g_sent_slot[g_sent % 64] = slot;
	g_sent_gate[g_sent % 64] = gate;
	native_queue->Signal(g_fence.Get(), g_sent);
	native_queue->Wait(g_gate.Get(), gate);
	native_queue->ExecuteCommandLists(1, lists);
	g_sent++;
	g_sent_at_us[g_sent % 64] = now;
	g_sent_simulated_us[g_sent % 64] = frame.simulated_us;
	g_sent_kind[g_sent % 64] = evaluated ? 2 : 0;
	g_warp_report[g_sent % 64].store(ran && !testing ? selected_report : 0, std::memory_order_release);
	g_sent_slot[g_sent % 64] = slot;
	g_signalled = true;
	native_queue->Signal(g_fence.Get(), g_sent);
	g_warps++;
	own.sent = g_sent;
	g_shown.warped = ran;
	if (dumped)
	{
		g_dump = 2;
		g_dump_sent = g_sent;
	}
	if (g_burst_state == 1 && g_burst.size() >= BURST_COUNT)
	{
		g_burst_state = 2;
		g_burst_sent = g_sent;
	}
	g_sent_known = g_sent;
	if (g_sent_event != nullptr)
		SetEvent(g_sent_event);
	if (evaluated && g_extra_fps.load(std::memory_order_relaxed) > 0)
	{
		// (For the add-on's own layer: this frame, to be warped there as often as is asked for.)
		Taken taken;
		taken.warp = true;
		taken.epoch = g_epoch.load();
		taken.at_us = now;
		taken.fence = g_fence;
		taken.ready = g_sent;
		taken.in = in;
		memcpy(taken.both, both, sizeof(both));
		memcpy(taken.rendered, rendered, sizeof(rendered));
		memcpy(taken.aimed, aimed, sizeof(aimed));
		memcpy(taken.view_to_clip, frame.view_to_clip, sizeof(taken.view_to_clip));
		EnterCriticalSection(&g_late_lock);
		copy_aim(taken.aim, own);
		LeaveCriticalSection(&g_late_lock);
		taken.colour = g_colour;
		taken.depth = depth;
		taken.hudless = hud ? scene : swap || unhud ? g_fg_scene : nullptr;
		taken.ui = hud ? (worked_out ? g_cover : hud_layer) : swap ? near_layer : unhud ? (g_fg_layer != nullptr ? g_fg_layer : g_fg_cover) : nullptr;
		taken.mask = in.noWarpMask != nullptr ? g_mask : nullptr;
		taken.width = in.width;
		taken.height = in.height;
		taken.format = written;
		std::lock_guard<std::mutex> hold(g_taken_lock);
		g_queue_of_taken.push_back(std::move(taken));
		g_taken_now = true;
	}

	if (evaluated)
	{
		g_failures = 0;
		g_stats.warped++;
		views::displayed[frame.profile.mode].fetch_add(1,std::memory_order_relaxed);
		g_able_us.store(now, std::memory_order_relaxed);
		if (ahead)
		{
			g_stats.led++;
			g_stats.lead_sum += between(frame.axes.fwd, turned(frame.axes, -lead[0], -lead[1]).fwd);
		}
		if (walking)
		{
			const double far_off = std::sqrt(moved[0] * moved[0] + moved[1] * moved[1] + moved[2] * moved[2]);
			g_stats.walked++;
			g_stats.walk_sum += far_off;
			g_stats.walk_most = std::max(g_stats.walk_most, far_off);
		}
		g_stats.angle_sum += angle;
		g_stats.angle_most = std::max(g_stats.angle_most, angle);
		g_stats.age_sum_ms += (now - frame.simulated_us) / 1e3;
		if (!g_said_first)
			say("Frame Warp: the first frame warped: %ux%u format %u, depth %ux%u%s, by %.3f degrees", in.width, in.height,
				static_cast<uint32_t>(desc.Format), in.depthWidth, in.depthHeight, in.depthInverted ? " inverted" : "", angle * 57.29577951308232);
		g_said_first = true;
		row("warp,%u,%.6f,%.6f,%.0f,%.0f,%.2f", index, turn[0], turn[1], counts[0], counts[1], (now - frame.simulated_us) / 1e3);
	}
	else
	{
		g_stats.failed++;
		if (++g_failures >= 30 && !g_gave_up.exchange(true))
			say("Frame Warp: 30 evaluations failed in a row (%s); the game's frames are shown as they are for the rest of the run", g_warp.status().c_str());
	}
}

// --- The HUD, laid on last: at the present ---------------------------------------

static ComPtr<ID3D12GraphicsCommandList> g_bare_list;
static ComPtr<ID3D12CommandAllocator> g_bare_allocator[8];
static ComPtr<ID3D12DescriptorHeap> g_bare_views[8];
// The markers in the HUD being laid, and before them two cameras that are the same (for a picture that was not warped).
static ComPtr<ID3D12Resource> g_bare_marks[8];
static uint8_t *g_bare_marks_map[8] = {};
static constexpr size_t MARKS_AT = 256, CURVE_AT = (MARKS_AT + sizeof(markers::Told) + 255) & ~size_t(255);
static uint64_t g_bare_sent_of[8] = {}, g_bare_sent = 0, g_bare_lists = 0;
static ComPtr<ID3D12Fence> g_bare_fence;
static HANDLE g_bare_done = nullptr;
static ComPtr<ID3D12Resource> g_bare_in, g_bare_out, g_bare_sight;
static uint64_t g_bare_like[3] = {};
static bool g_bare_failed = false;
static std::atomic<uint64_t> g_sights_laid{0};

// What it takes to lay the HUD on a picture of this size. (At the present.)
static bool bare_objects(const D3D12_RESOURCE_DESC &desc, DXGI_FORMAT written)
{
	if (g_bare_failed || !own_objects() || !pass_objects())
		return false;
	ID3D12Device *device = g_list_device.Get();
	if (g_bare_list == nullptr)
	{
		g_bare_failed = true;
		g_bare_done = CreateEventW(nullptr, FALSE, FALSE, nullptr);
		if (g_bare_done == nullptr || FAILED(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&g_bare_fence))))
			return false;
		for (int i = 0; i < 8; i++)
		{
			D3D12_DESCRIPTOR_HEAP_DESC heap = {};
			heap.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
			heap.NumDescriptors = 8; // (Four for the HUD's step and four for the glow's.)
			heap.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
			if (FAILED(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&g_bare_allocator[i]))) ||
				FAILED(device->CreateDescriptorHeap(&heap, IID_PPV_ARGS(&g_bare_views[i]))))
				return false;
			D3D12_HEAP_PROPERTIES upload = {};
			upload.Type = D3D12_HEAP_TYPE_UPLOAD;
			D3D12_RESOURCE_DESC buffer = {};
			buffer.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
			buffer.Width = (CURVE_AT + sizeof(sights::Curve) + 255) & ~255ull;
			buffer.Height = buffer.DepthOrArraySize = buffer.MipLevels = 1;
			buffer.SampleDesc.Count = 1;
			buffer.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
			if (FAILED(device->CreateCommittedResource(&upload, D3D12_HEAP_FLAG_NONE, &buffer, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&g_bare_marks[i]))) ||
				FAILED(g_bare_marks[i]->Map(0, nullptr, reinterpret_cast<void **>(&g_bare_marks_map[i]))))
				return false;
			float same[32] = {};
			for (int k = 0; k < 4; k++)
				same[5 * k] = same[16 + 5 * k] = 1;
			memcpy(g_bare_marks_map[i], same, sizeof(same));
		}
		ComPtr<ID3D12GraphicsCommandList> list;
		t_making_bare = true;
		const HRESULT made = device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, g_bare_allocator[0].Get(), nullptr, IID_PPV_ARGS(&list));
		t_making_bare = false;
		if (FAILED(made))
			return false;
		list->Close();
		if (g_bare_inside == nullptr)
			g_bare_inside = list.Get();
		g_bare_list = list;
		g_bare_failed = false;
	}
	const uint64_t like[3] = {desc.Width, desc.Height, static_cast<uint64_t>(written)};
	if (memcmp(like, g_bare_like, sizeof(like)) != 0 || g_bare_in == nullptr || g_bare_out == nullptr)
	{
		EnterCriticalSection(&g_lock);
		for (ComPtr<ID3D12Resource> *old : {std::addressof(g_bare_in), std::addressof(g_bare_out), std::addressof(g_bare_sight)})
			if (*old != nullptr)
				g_retired.emplace_back(g_presents.load() + 600, std::move(*old));
		LeaveCriticalSection(&g_lock);
		g_bare_in = texture(written, desc.Width, desc.Height, D3D12_RESOURCE_FLAG_NONE);
		g_bare_out = texture(written, desc.Width, desc.Height, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
		memcpy(g_bare_like, like, sizeof(like));
	}
	return g_bare_in != nullptr && g_bare_out != nullptr;
}

// At each present, after the warp: whether the game is to show its frames without the HUD from here on, and the HUD
// laid on this picture if it has none in it.
static void hud_last(reshade::api::command_queue *queue, reshade::api::swapchain *swapchain)
{
	if (queue == nullptr || swapchain->get_device()->get_api() != reshade::api::device_api::d3d12)
		return;
	ID3D12Resource *back = reinterpret_cast<ID3D12Resource *>(swapchain->get_current_back_buffer().handle);
	ID3D12CommandQueue *native_queue = reinterpret_cast<ID3D12CommandQueue *>(queue->get_native());
	if (back == nullptr || native_queue == nullptr)
		return;
	const D3D12_RESOURCE_DESC desc = back->GetDesc();
	const DXGI_FORMAT written = hud_format(desc.Format);
	const int fg = g_dlssg_asked.load() != 0 ? g_fg_test.load(std::memory_order_relaxed) : 0;
	const bool asked = g_on.load() && !g_gave_up.load() && !g_bare_off.load(std::memory_order_relaxed) && written == DXGI_FORMAT_R8G8B8A8_UNORM &&
		g_ui_native.load(std::memory_order_relaxed) && (fg >= 2 || g_bare_test.load(std::memory_order_relaxed) ||
		// (To move the markers in the HUD. Not under the extra frames: their layer lays no HUD on.)
		(markers::ready.load() && markers::wanted.load() && g_extra_fps.load(std::memory_order_relaxed) == 0));
	const uint32_t index = g_presenting.load(std::memory_order_relaxed);
	ComPtr<ID3D12Resource> layer, scene, sight;
	uint32_t of = 0;
	const bool bare = bare_picture(index, &layer, &scene, &of, &sight);
	if (!asked && !bare)
	{
		g_bare_wanted.store(false, std::memory_order_relaxed);
		return;
	}
	const bool able = written != DXGI_FORMAT_UNKNOWN && bare_objects(desc, written);
	if (g_bare_wanted.exchange(asked && able) != (asked && able))
		say("Frame Warp: the HUD is %s", asked && able ? "laid on last: the game shows its frames without it, and frame generation and the warp work under it" :
			"the game's to show again");
	static uint64_t said_us = 0;
	const uint64_t now = now_us();
	if (now - said_us > 5000000)
	{
		said_us = now;
		say("Frame Warp HUD last: the game showed %llu frames without the HUD; it was laid on %llu pictures after the warp, and not on %llu that had none",
			static_cast<unsigned long long>(g_bare_frames.exchange(0)), static_cast<unsigned long long>(g_bare_laid.exchange(0)),
			static_cast<unsigned long long>(g_bare_missed.exchange(0)));
		if (const uint64_t drawn = sights::g_drawn.exchange(0), left = sights::g_left.exchange(0); drawn + left != 0)
			say("Frame Warp sights: what glows on the gun was drawn apart from the frame %llu times and left in it %llu times; laid on %llu pictures after the warp",
				static_cast<unsigned long long>(drawn), static_cast<unsigned long long>(left), static_cast<unsigned long long>(g_sights_laid.exchange(0)));
	}
	if (!bare)
		return;
	const auto fits = [&desc](ID3D12Resource *one) {
		if (one == nullptr)
			return false;
		const D3D12_RESOURCE_DESC its = one->GetDesc();
		return its.Width == desc.Width && its.Height == desc.Height;
	};
	if (!able || !fits(layer.Get()) || !fits(scene.Get()) || g_bare_nolay.load(std::memory_order_relaxed))
	{
		g_bare_missed.fetch_add(1, std::memory_order_relaxed);
		return;
	}
	const int slot = static_cast<int>(g_bare_lists++ % 8);
	if (g_bare_fence->GetCompletedValue() < g_bare_sent_of[slot] && SUCCEEDED(g_bare_fence->SetEventOnCompletion(g_bare_sent_of[slot], g_bare_done)))
		WaitForSingleObject(g_bare_done, 2000);
	if (FAILED(g_bare_allocator[slot]->Reset()) || FAILED(g_bare_list->Reset(g_bare_allocator[slot].Get(), nullptr)))
	{
		g_bare_missed.fetch_add(1, std::memory_order_relaxed);
		return;
	}
	ID3D12GraphicsCommandList *list = g_bare_list.Get();
	D3D12_RESOURCE_BARRIER barriers[2] = {transition(back, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_COPY_SOURCE),
		transition(g_bare_in.Get(), REST, D3D12_RESOURCE_STATE_COPY_DEST)};
	list->ResourceBarrier(2, barriers);
	list->CopyResource(g_bare_in.Get(), back);
	barriers[0] = transition(back, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COPY_DEST);
	barriers[1] = transition(g_bare_in.Get(), D3D12_RESOURCE_STATE_COPY_DEST, REST);
	list->ResourceBarrier(2, barriers);
	// The markers of the frame whose HUD this is.
	std::shared_ptr<const markers::Marks> marks, before;
	if (g_shown.known && markers::wanted.load())
	{
		EnterCriticalSection(&g_lock);
		const Frame &its = g_frames[of & 63], &last = g_frames[(of - 1) & 63];
		if (its.index == of)
			marks = its.marks;
		if (last.index == of - 1)
			before = last.marks;
		LeaveCriticalSection(&g_lock);
	}
	const bool move = marks != nullptr;
	row("laid,%u,%u,%.2f,%d,%zu", index, of, g_shown.moment, g_shown.warped ? 1 : 0, move ? marks->size() : 0);
	if (move)
	{
		static markers::Told told;
		markers::tell(*marks, before.get(), std::clamp(g_shown.moment - of + 1.0, 0.0, 1.0), g_shown.axes, g_shown.pos, g_shown.view_to_clip,
			static_cast<float>(desc.Width), static_cast<float>(desc.Height), told);
		memcpy(g_bare_marks_map[slot] + MARKS_AT, &told, sizeof(told));
	}
	const D3D12_GPU_VIRTUAL_ADDRESS at = g_bare_marks[slot]->GetGPUVirtualAddress();
	ID3D12Resource *picture = g_bare_in.Get();
	if (fits(sight.Get()))
	{
		if (g_bare_sight == nullptr)
			g_bare_sight = texture(written, desc.Width, desc.Height, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
		if (g_bare_sight != nullptr)
		{
			const sights::Curve curve = sights::curve();
			memcpy(g_bare_marks_map[slot] + CURVE_AT, &curve, sizeof(curve));
			three_into_one(list, g_bare_views[slot].Get(), 4, g_marks_signature.Get(), g_sight_pipeline.Get(), picture, sight.Get(), sight.Get(), g_bare_sight.Get(),
				static_cast<uint32_t>(desc.Width), desc.Height, at, at + CURVE_AT);
			picture = g_bare_sight.Get();
			g_sights_laid.fetch_add(1, std::memory_order_relaxed);
		}
	}
	three_into_one(list, g_bare_views[slot].Get(), 0, move ? g_marks_signature.Get() : g_last_signature.Get(), move ? g_marks_pipeline.Get() : g_last_pipeline.Get(),
		picture, layer.Get(), scene.Get(), g_bare_out.Get(), static_cast<uint32_t>(desc.Width), desc.Height,
		g_shown.warped ? g_marks_cameras->GetGPUVirtualAddress() : at, move ? at + MARKS_AT : 0);
	D3D12_RESOURCE_BARRIER out = transition(g_bare_out.Get(), REST, D3D12_RESOURCE_STATE_COPY_SOURCE);
	list->ResourceBarrier(1, &out);
	list->CopyResource(back, g_bare_out.Get());
	barriers[0] = transition(back, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PRESENT);
	barriers[1] = transition(g_bare_out.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, REST);
	list->ResourceBarrier(2, barriers);
	if (FAILED(list->Close()))
	{
		g_bare_missed.fetch_add(1, std::memory_order_relaxed);
		return;
	}
	ID3D12CommandList *lists[] = {g_bare_inside};
	native_queue->ExecuteCommandLists(1, lists);
	g_bare_sent_of[slot] = ++g_bare_sent;
	native_queue->Signal(g_bare_fence.Get(), g_bare_sent);
	g_bare_laid.fetch_add(1, std::memory_order_relaxed);
}

// --- A look at how the game presents ---------------------------------------------

// With a file framewarp-presents.on next to the add-on when the game starts:
// for 240 presents, once frames are being warped, every use of the swap
// chain and of its buffers is noted (when, on which thread, from where) and
// written to framewarp-presents.csv. Nothing is changed by it. It is what
// showing frames of the add-on's own between the game's has to be built on.
struct Seen
{
	uint64_t at_us = 0, a = 0, b = 0;
	uint32_t thread = 0;
	uint8_t kind = 0, inside = 0;
	void *stack[6] = {};
};
static const uint32_t SEEN = 32768;
static Seen *g_seen = nullptr;
static std::atomic<uint32_t> g_seen_count{0};
static std::atomic<int> g_looking{0}; // 0: not, 1: looking, 2: done
static bool g_look_wanted = false;
static int g_look_presents = 0;
static uint64_t g_look_buffers[16] = {};
static uint32_t g_look_buffer_count = 0;
static thread_local bool t_presenting = false;
static std::mutex g_touched_lock;
static std::vector<void *> g_touched;
static void **g_chain_table = nullptr;
static void *g_chain_real[4] = {};
static const char *const SEEN_NAMES[] = {"present (ReShade's event)", "GetCurrentBackBufferIndex", "GetBuffer", "barrier on a back buffer", "back buffer bound as target",
	"copy to a back buffer", "list that used a back buffer executed", "Present called", "present finished", "Present1 called", "copy from a back buffer"};

static void seen(uint8_t kind, uint64_t a = 0, uint64_t b = 0)
{
	if (g_looking.load(std::memory_order_relaxed) != 1)
		return;
	const uint32_t n = g_seen_count.fetch_add(1);
	if (n >= SEEN)
		return;
	Seen &one = g_seen[n];
	one.at_us = now_us();
	one.a = a;
	one.b = b;
	one.thread = GetCurrentThreadId();
	one.kind = kind;
	one.inside = t_presenting ? 1 : 0;
	RtlCaptureStackBackTrace(2, 6, one.stack, nullptr);
}
static bool is_back(reshade::api::resource resource)
{
	for (uint32_t i = 0; i < g_look_buffer_count; i++)
		if (g_look_buffers[i] == resource.handle)
			return resource.handle != 0;
	return false;
}
static void touched(void *list)
{
	std::lock_guard<std::mutex> lock(g_touched_lock);
	if (std::find(g_touched.begin(), g_touched.end(), list) == g_touched.end())
		g_touched.push_back(list);
}
static void look_barrier(reshade::api::command_list *list, uint32_t count, const reshade::api::resource *resources, const reshade::api::resource_usage *,
	const reshade::api::resource_usage *after)
{
	if (g_looking.load(std::memory_order_relaxed) != 1)
		return;
	for (uint32_t i = 0; i < count; i++)
		if (is_back(resources[i]))
		{
			seen(3, reinterpret_cast<uint64_t>(list), static_cast<uint64_t>(after[i]));
			touched(list);
		}
}
static void look_targets(reshade::api::command_list *list, uint32_t count, const reshade::api::resource_view *targets, reshade::api::resource_view)
{
	if (g_looking.load(std::memory_order_relaxed) != 1)
		return;
	for (uint32_t i = 0; i < count; i++)
		if (targets[i].handle != 0 && is_back(list->get_device()->get_resource_from_view(targets[i])))
		{
			seen(4, reinterpret_cast<uint64_t>(list));
			touched(list);
		}
}
static bool look_copy(reshade::api::command_list *list, reshade::api::resource from, reshade::api::resource to)
{
	if (g_looking.load(std::memory_order_relaxed) == 1 && (is_back(to) || is_back(from)))
	{
		seen(is_back(to) ? 5 : 10, reinterpret_cast<uint64_t>(list));
		touched(list);
	}
	return false;
}
static bool look_copy_region(reshade::api::command_list *list, reshade::api::resource from, uint32_t, const reshade::api::subresource_box *, reshade::api::resource to,
	uint32_t, const reshade::api::subresource_box *, reshade::api::filter_mode)
{
	return look_copy(list, from, to);
}
static void look_reset(reshade::api::command_list *list)
{
	if (g_looking.load(std::memory_order_relaxed) != 1)
		return;
	std::lock_guard<std::mutex> lock(g_touched_lock);
	g_touched.erase(std::remove(g_touched.begin(), g_touched.end(), static_cast<void *>(list)), g_touched.end());
}
static void look_execute(reshade::api::command_queue *queue, reshade::api::command_list *list)
{
	if (g_looking.load(std::memory_order_relaxed) != 1)
		return;
	bool used;
	{
		std::lock_guard<std::mutex> lock(g_touched_lock);
		used = std::find(g_touched.begin(), g_touched.end(), static_cast<void *>(list)) != g_touched.end();
	}
	if (used)
		seen(6, reinterpret_cast<uint64_t>(list), reinterpret_cast<uint64_t>(queue));
}
static void look_finished(reshade::api::command_queue *, reshade::api::swapchain *)
{
	seen(8);
}
// The card's own swap chain: four of its functions pass through here while the look lasts.
static HRESULT STDMETHODCALLTYPE look_present(IDXGISwapChain *chain, UINT interval, UINT flags)
{
	seen(7, interval, flags);
	return reinterpret_cast<HRESULT(STDMETHODCALLTYPE *)(IDXGISwapChain *, UINT, UINT)>(g_chain_real[0])(chain, interval, flags);
}
static HRESULT STDMETHODCALLTYPE look_get_buffer(IDXGISwapChain *chain, UINT buffer, REFIID riid, void **out)
{
	seen(2, buffer);
	return reinterpret_cast<HRESULT(STDMETHODCALLTYPE *)(IDXGISwapChain *, UINT, REFIID, void **)>(g_chain_real[1])(chain, buffer, riid, out);
}
static HRESULT STDMETHODCALLTYPE look_present1(IDXGISwapChain1 *chain, UINT interval, UINT flags, const DXGI_PRESENT_PARAMETERS *parameters)
{
	seen(9, interval, flags);
	return reinterpret_cast<HRESULT(STDMETHODCALLTYPE *)(IDXGISwapChain1 *, UINT, UINT, const DXGI_PRESENT_PARAMETERS *)>(g_chain_real[2])(chain, interval, flags, parameters);
}
static UINT STDMETHODCALLTYPE look_index(IDXGISwapChain3 *chain)
{
	const UINT index = reinterpret_cast<UINT(STDMETHODCALLTYPE *)(IDXGISwapChain3 *)>(g_chain_real[3])(chain);
	seen(1, index);
	return index;
}
static const int CHAIN_SLOTS[4] = {8, 9, 22, 36};
static void chain_table(bool ours)
{
	static void *const mine[4] = {reinterpret_cast<void *>(&look_present), reinterpret_cast<void *>(&look_get_buffer), reinterpret_cast<void *>(&look_present1),
		reinterpret_cast<void *>(&look_index)};
	for (int i = 0; i < 4 && g_chain_table != nullptr; i++)
	{
		void **const slot = g_chain_table + CHAIN_SLOTS[i];
		if (ours)
			g_chain_real[i] = *slot;
		if (g_chain_real[i] == nullptr)
			continue;
		DWORD protection = 0;
		if (VirtualProtect(slot, sizeof(void *), PAGE_READWRITE, &protection))
		{
			*slot = ours ? mine[i] : g_chain_real[i];
			VirtualProtect(slot, sizeof(void *), protection, &protection);
		}
	}
}
static void look_start(reshade::api::swapchain *swapchain)
{
	if (g_seen == nullptr)
		g_seen = new Seen[SEEN];
	g_look_buffer_count = std::min<uint32_t>(swapchain->get_back_buffer_count(), 16);
	for (uint32_t i = 0; i < g_look_buffer_count; i++)
		g_look_buffers[i] = swapchain->get_back_buffer(i).handle;
	ComPtr<IDXGISwapChain3> chain;
	IUnknown *const native = reinterpret_cast<IUnknown *>(swapchain->get_native());
	if (native == nullptr || FAILED(native->QueryInterface(IID_PPV_ARGS(&chain))))
	{
		g_looking = 2;
		return;
	}
	DXGI_SWAP_CHAIN_DESC1 desc = {};
	chain->GetDesc1(&desc);
	say("Frame Warp: a look at the game's presents begins: the swap chain has %u buffers (%u seen through ReShade), swap effect %u, flags 0x%X, usage 0x%X",
		desc.BufferCount, g_look_buffer_count, static_cast<uint32_t>(desc.SwapEffect), desc.Flags, static_cast<uint32_t>(desc.BufferUsage));
	g_chain_table = *reinterpret_cast<void ***>(chain.Get());
	g_seen_count = 0;
	g_look_presents = 0;
	chain_table(true);
	g_looking = 1;
}
static void look_write()
{
	chain_table(false);
	const uint32_t count = std::min(g_seen_count.load(), SEEN);
	FILE *file = _wfsopen(beside(L"framewarp-presents.csv").c_str(), L"wb", _SH_DENYWR);
	if (file != nullptr)
	{
		fprintf(file, "n,us,thread,what,in_addon_present,a,b,from\n");
		for (uint32_t n = 0; n < count; n++)
		{
			const Seen &one = g_seen[n];
			fprintf(file, "%u,%llu,%u,%s,%u,%llu,%llu,", n, one.at_us - g_seen[0].at_us, one.thread, SEEN_NAMES[one.kind], one.inside, one.a, one.b);
			for (void *const address : one.stack)
			{
				HMODULE module = nullptr;
				wchar_t path[MAX_PATH] = L"";
				if (address == nullptr || !GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
						static_cast<LPCWSTR>(address), &module) || GetModuleFileNameW(module, path, MAX_PATH) == 0)
					continue;
				const wchar_t *name = wcsrchr(path, L'\\');
				fprintf(file, "%ls+%llX|", name != nullptr ? name + 1 : path, static_cast<unsigned long long>(static_cast<uint8_t *>(address) - reinterpret_cast<uint8_t *>(module)));
			}
			fprintf(file, "\n");
		}
		fclose(file);
	}
	DeleteFileW(beside(L"framewarp-presents.on").c_str());
	say("Frame Warp: the look at the game's presents is done: %u things noted over %d presents (framewarp-presents.csv)", count, g_look_presents);
}

// --- A look at how the game draws its HUD ----------------------------------------

// With a file framewarp-hud.on next to the add-on when the game starts: for 240 presents, once frames are being
// warped, every draw into a picture the size of the screen is noted, with the pipeline it is drawn with and how
// that blends, and whether it comes after the game handed over the frame without its HUD on the same list; and
// every copy from or to such a picture. Written to ReShade's log. Nothing is changed by it. It is what taking the
// HUD's real cover from the game's own blending has to be built on.
struct HudPipeline
{
	bool blend = false, depth = false;
	uint8_t src = 0, dst = 0, op = 0, src_alpha = 0, dst_alpha = 0, op_alpha = 0, mask = 0;
	uint32_t targets = 0, format = 0;
};
struct HudList
{
	uint64_t pipeline = 0, target = 0;
	uint32_t format = 0;
	bool full = false, after = false;
};
struct HudDraws
{
	uint64_t target = 0, pipeline = 0, draws = 0, first = 0, other = 0;
	void *list = nullptr;
	uint32_t format = 0, thread = 0;
	bool after = false, copy = false;
};
static std::mutex g_hudlook_lock;
static std::unordered_map<uint64_t, HudPipeline> g_hud_pipelines;
static std::unordered_map<void *, HudList> g_hud_lists;
static std::vector<HudDraws> g_hud_draws;
static std::atomic<int> g_hudlook{0}; // 0: not, 1: looking, 2: done
static bool g_hudlook_wanted = false;
static int g_hudlook_presents = 0;
static uint64_t g_hudlook_next = 0, g_hudlook_size[2] = {}, g_hudlook_tags = 0, g_hudlook_picture = 0, g_hudlook_unknown = 0;
// This thread handed over the frame without its HUD, and has not begun another list since. (The list the game
// names there is ReShade's stand-in for it and the lists seen here are the card's own: so what this thread
// does next is taken to be on that list.)
static thread_local bool t_hud_tagged = false;

static void hudlook_pipeline(reshade::api::device *, reshade::api::pipeline_layout, uint32_t count, const reshade::api::pipeline_subobject *subobjects, reshade::api::pipeline pipeline)
{
	HudPipeline info;
	bool drawn = false;
	for (uint32_t i = 0; i < count; i++)
	{
		const reshade::api::pipeline_subobject &one = subobjects[i];
		if (one.data == nullptr || one.count == 0)
			continue;
		if (one.type == reshade::api::pipeline_subobject_type::blend_state)
		{
			const auto &blend = *static_cast<const reshade::api::blend_desc *>(one.data);
			info.blend = blend.blend_enable[0];
			info.src = static_cast<uint8_t>(blend.source_color_blend_factor[0]);
			info.dst = static_cast<uint8_t>(blend.dest_color_blend_factor[0]);
			info.op = static_cast<uint8_t>(blend.color_blend_op[0]);
			info.src_alpha = static_cast<uint8_t>(blend.source_alpha_blend_factor[0]);
			info.dst_alpha = static_cast<uint8_t>(blend.dest_alpha_blend_factor[0]);
			info.op_alpha = static_cast<uint8_t>(blend.alpha_blend_op[0]);
			info.mask = blend.render_target_write_mask[0];
			drawn = true;
		}
		else if (one.type == reshade::api::pipeline_subobject_type::render_target_formats)
		{
			info.targets = one.count;
			info.format = static_cast<uint32_t>(static_cast<const reshade::api::format *>(one.data)[0]);
		}
		else if (one.type == reshade::api::pipeline_subobject_type::depth_stencil_state)
			info.depth = static_cast<const reshade::api::depth_stencil_desc *>(one.data)->depth_enable;
	}
	if (!drawn)
		return;
	std::lock_guard<std::mutex> lock(g_hudlook_lock);
	g_hud_pipelines[pipeline.handle] = info;
}
static void hudlook_bind(reshade::api::command_list *list, reshade::api::pipeline_stage, reshade::api::pipeline pipeline)
{
	if (g_hudlook.load(std::memory_order_relaxed) != 1)
		return;
	std::lock_guard<std::mutex> lock(g_hudlook_lock);
	HudList &state = g_hud_lists[reinterpret_cast<void *>(list->get_native())];
	state.pipeline = pipeline.handle;
	state.after = state.after || t_hud_tagged;
}
static void hudlook_target(reshade::api::command_list *list, reshade::api::resource_view view)
{
	const reshade::api::resource resource = view.handle != 0 ? list->get_device()->get_resource_from_view(view) : reshade::api::resource{0};
	HudList now;
	now.target = resource.handle;
	if (resource.handle != 0)
	{
		const D3D12_RESOURCE_DESC desc = reinterpret_cast<ID3D12Resource *>(resource.handle)->GetDesc();
		now.format = static_cast<uint32_t>(desc.Format);
		now.full = desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && desc.Width == g_hudlook_size[0] && desc.Height == g_hudlook_size[1];
	}
	std::lock_guard<std::mutex> lock(g_hudlook_lock);
	HudList &state = g_hud_lists[reinterpret_cast<void *>(list->get_native())];
	state.target = now.target;
	state.format = now.format;
	state.full = now.full;
	state.after = state.after || t_hud_tagged;
}
static void hudlook_targets(reshade::api::command_list *list, uint32_t count, const reshade::api::resource_view *targets, reshade::api::resource_view)
{
	if (g_hudlook.load(std::memory_order_relaxed) == 1)
		hudlook_target(list, count != 0 ? targets[0] : reshade::api::resource_view{0});
}
static bool hudlook_pass(reshade::api::command_list *list, uint32_t count, const reshade::api::render_pass_render_target_desc *targets, const reshade::api::render_pass_depth_stencil_desc *,
	reshade::api::render_pass_flags)
{
	if (g_hudlook.load(std::memory_order_relaxed) == 1)
		hudlook_target(list, count != 0 ? targets[0].view : reshade::api::resource_view{0});
	return false;
}
// (Under the lock.)
static void hudlook_note(const HudList &state, void *list, uint64_t pipeline, uint64_t other, bool copy)
{
	for (HudDraws &one : g_hud_draws)
		if (one.target == state.target && one.pipeline == pipeline && one.list == list && one.after == state.after && one.copy == copy && one.other == other)
		{
			one.draws++;
			return;
		}
	if (g_hud_draws.size() >= 4096)
		return;
	HudDraws one;
	one.target = state.target;
	one.pipeline = pipeline;
	one.other = other;
	one.draws = 1;
	one.first = g_hudlook_next++;
	one.thread = GetCurrentThreadId();
	one.list = list;
	one.format = state.format;
	one.after = state.after;
	one.copy = copy;
	g_hud_draws.push_back(one);
}
static void hudlook_drawn(reshade::api::command_list *list)
{
	if (g_hudlook.load(std::memory_order_relaxed) != 1)
		return;
	void *const native = reinterpret_cast<void *>(list->get_native());
	std::lock_guard<std::mutex> lock(g_hudlook_lock);
	HudList &state = g_hud_lists[native];
	state.after = state.after || t_hud_tagged;
	if (state.full)
		hudlook_note(state, native, state.pipeline, 0, false);
}
static bool hudlook_draw(reshade::api::command_list *list, uint32_t, uint32_t, uint32_t, uint32_t)
{
	hudlook_drawn(list);
	return false;
}
static bool hudlook_draw_indexed(reshade::api::command_list *list, uint32_t, uint32_t, uint32_t, int32_t, uint32_t)
{
	hudlook_drawn(list);
	return false;
}
static bool hudlook_draw_indirect(reshade::api::command_list *list, reshade::api::indirect_command, reshade::api::resource, uint64_t, uint32_t, uint32_t)
{
	hudlook_drawn(list);
	return false;
}
static bool hudlook_copied(reshade::api::command_list *list, reshade::api::resource from, reshade::api::resource to)
{
	if (g_hudlook.load(std::memory_order_relaxed) != 1 || from.handle == 0 || to.handle == 0)
		return false;
	const D3D12_RESOURCE_DESC a = reinterpret_cast<ID3D12Resource *>(from.handle)->GetDesc(), b = reinterpret_cast<ID3D12Resource *>(to.handle)->GetDesc();
	const bool full = (a.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && a.Width == g_hudlook_size[0] && a.Height == g_hudlook_size[1]) ||
		(b.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && b.Width == g_hudlook_size[0] && b.Height == g_hudlook_size[1]);
	if (!full)
		return false;
	void *const native = reinterpret_cast<void *>(list->get_native());
	std::lock_guard<std::mutex> lock(g_hudlook_lock);
	HudList state = g_hud_lists[native];
	state.after = state.after || t_hud_tagged;
	state.target = to.handle;
	state.format = static_cast<uint32_t>(b.Format);
	hudlook_note(state, native, 0, from.handle, true);
	return false;
}
static bool hudlook_copy(reshade::api::command_list *list, reshade::api::resource from, reshade::api::resource to)
{
	return hudlook_copied(list, from, to);
}
static bool hudlook_copy_region(reshade::api::command_list *list, reshade::api::resource from, uint32_t, const reshade::api::subresource_box *, reshade::api::resource to,
	uint32_t, const reshade::api::subresource_box *, reshade::api::filter_mode)
{
	return hudlook_copied(list, from, to);
}
static void hudlook_reset(reshade::api::command_list *list)
{
	t_hud_tagged = false;
	if (g_hudlook.load(std::memory_order_relaxed) != 1)
		return;
	std::lock_guard<std::mutex> lock(g_hudlook_lock);
	g_hud_lists[reinterpret_cast<void *>(list->get_native())] = HudList();
}
// The game hands over the frame without its HUD, on this list: what is drawn on the list from here on is after it.
static void hudlook_tagged(void *list, ID3D12Resource *picture)
{
	if (g_hudlook.load(std::memory_order_relaxed) != 1)
		return;
	t_hud_tagged = true;
	std::lock_guard<std::mutex> lock(g_hudlook_lock);
	g_hudlook_tags++;
	g_hudlook_picture = reinterpret_cast<uint64_t>(picture);
	if (list != nullptr)
		g_hud_lists[list].after = true;
	else
		g_hudlook_unknown++;
}
static void hudlook_start(reshade::api::swapchain *swapchain)
{
	const D3D12_RESOURCE_DESC desc = reinterpret_cast<ID3D12Resource *>(swapchain->get_back_buffer(0).handle)->GetDesc();
	std::lock_guard<std::mutex> lock(g_hudlook_lock);
	g_hudlook_size[0] = desc.Width;
	g_hudlook_size[1] = desc.Height;
	g_hud_lists.clear();
	g_hud_draws.clear();
	g_hudlook_presents = 0;
	g_hudlook = 1;
}
static void hudlook_write()
{
	static const char *const factors[] = {"0", "1", "src", "1-src", "dst", "1-dst", "src.a", "1-src.a", "dst.a", "1-dst.a", "const", "1-const", "const.a", "1-const.a", "sat",
		"src1", "1-src1", "src1.a", "1-src1.a"};
	const auto factor = [](uint8_t f) { return f < 19 ? factors[f] : "?"; };
	std::lock_guard<std::mutex> lock(g_hudlook_lock);
	std::sort(g_hud_draws.begin(), g_hud_draws.end(), [](const HudDraws &a, const HudDraws &b) { return a.first < b.first; });
	say("Frame Warp: the look at the game's HUD is done: over %d presents the game handed over the frame without its HUD %llu times (%llu without a list; "
		"the last picture %llX); %zu kinds of draws and copies on pictures of %llux%llu; %zu pipelines seen being made",
		g_hudlook_presents, g_hudlook_tags, g_hudlook_unknown, g_hudlook_picture, g_hud_draws.size(), g_hudlook_size[0], g_hudlook_size[1], g_hud_pipelines.size());
	size_t said = 0;
	for (const HudDraws &one : g_hud_draws)
	{
		if (said++ >= 160)
			break;
		if (one.copy)
		{
			say("Frame Warp HUD: %s: %llu copies from %llX to %llX (format %u), list %p, thread %u", one.after ? "AFTER" : "before", one.draws, one.other, one.target, one.format, one.list, one.thread);
			continue;
		}
		const auto found = g_hud_pipelines.find(one.pipeline);
		if (found == g_hud_pipelines.end())
		{
			say("Frame Warp HUD: %s: %llu draws into %llX (format %u), list %p, thread %u, pipeline %llX (not seen being made)", one.after ? "AFTER" : "before", one.draws,
				one.target, one.format, one.list, one.thread, one.pipeline);
			continue;
		}
		const HudPipeline &p = found->second;
		say("Frame Warp HUD: %s: %llu draws into %llX (format %u), list %p, thread %u, pipeline %llX: blend %s, colour %s*%s %u %s*%s, alpha %s*%s %u %s*%s, writes %X, depth %s, "
			"made for %u targets (the first's format %u)",
			one.after ? "AFTER" : "before", one.draws, one.target, one.format, one.list, one.thread, one.pipeline, p.blend ? "on" : "off", "src", factor(p.src), p.op, "dst", factor(p.dst),
			"src.a", factor(p.src_alpha), p.op_alpha, "dst.a", factor(p.dst_alpha), p.mask, p.depth ? "on" : "off", p.targets, p.format);
	}
	DeleteFileW(beside(L"framewarp-hud.on").c_str());
}

static std::atomic<reshade::api::effect_runtime *> g_runtime{nullptr};
static void on_init_runtime(reshade::api::effect_runtime *runtime)
{
	if (g_over_window.load() == nullptr || static_cast<HWND>(runtime->get_hwnd()) != g_over_window.load())
		g_runtime.store(runtime);
}
static void on_destroy_runtime(reshade::api::effect_runtime *runtime)
{
	reshade::api::effect_runtime *is = runtime;
	g_runtime.compare_exchange_strong(is, nullptr);
}
static bool on_set_fullscreen(reshade::api::swapchain *, bool fullscreen, void *)
{
	return g_harness && fullscreen;
}
static bool on_create_swapchain(reshade::api::device_api, reshade::api::swapchain_desc &desc, void *)
{
	if (!g_harness || !desc.fullscreen_state)
		return false;
	desc.fullscreen_state = false;
	return true;
}
// What is on the screen now, to framewarp-shot.bmp next to the add-on.
static void shot_write()
{
	reshade::api::effect_runtime *const runtime = g_runtime.load();
	uint32_t width = 0, height = 0;
	if (runtime != nullptr)
		runtime->get_screenshot_width_and_height(&width, &height);
	if (runtime == nullptr || width == 0 || height == 0 || width > 16384 || height > 16384)
	{
		say("Frame Warp: no picture of the screen: nothing to take it from");
		return;
	}
	std::vector<uint8_t> pixels(static_cast<size_t>(width) * height * 4);
	if (!runtime->capture_screenshot(pixels.data()))
	{
		say("Frame Warp: no picture of the screen: it could not be read back");
		return;
	}
	const uint32_t row = (width * 3 + 3) & ~3u;
	std::vector<uint8_t> out(static_cast<size_t>(row) * height);
	for (uint32_t y = 0; y < height; y++)
	{
		const uint8_t *from = pixels.data() + static_cast<size_t>(y) * width * 4;
		uint8_t *to = out.data() + static_cast<size_t>(height - 1 - y) * row;
		for (uint32_t x = 0; x < width; x++, from += 4, to += 3)
		{
			to[0] = from[2];
			to[1] = from[1];
			to[2] = from[0];
		}
	}
	BITMAPFILEHEADER file = {};
	BITMAPINFOHEADER info = {};
	file.bfType = 0x4D42;
	file.bfOffBits = sizeof(file) + sizeof(info);
	file.bfSize = file.bfOffBits + static_cast<DWORD>(out.size());
	info.biSize = sizeof(info);
	info.biWidth = static_cast<LONG>(width);
	info.biHeight = static_cast<LONG>(height);
	info.biPlanes = 1;
	info.biBitCount = 24;
	const std::wstring temporary = beside(L"framewarp-shot.tmp"), final = beside(L"framewarp-shot.bmp");
	FILE *written = _wfsopen(temporary.c_str(), L"wb", _SH_DENYNO);
	if (written == nullptr)
		return;
	fwrite(&file, sizeof(file), 1, written);
	fwrite(&info, sizeof(info), 1, written);
	fwrite(out.data(), 1, out.size(), written);
	fclose(written);
	MoveFileExW(temporary.c_str(), final.c_str(), MOVEFILE_REPLACE_EXISTING);
	say("Frame Warp: a picture of the screen is written next to the add-on (framewarp-shot.bmp, %ux%u)", width, height);
}

static void on_present_inner(reshade::api::command_queue *queue, reshade::api::swapchain *swapchain);
static void on_present(reshade::api::command_queue *queue, reshade::api::swapchain *swapchain, const reshade::api::rect *, const reshade::api::rect *,
	uint32_t, const reshade::api::rect *)
{
	if (g_look_wanted && g_looking.load() == 0 && g_said_first && g_stats.warped > 20)
		look_start(swapchain);
	if (g_hudlook_wanted && g_hudlook.load() == 0 && g_said_hud && g_stats.warped > 20)
		hudlook_start(swapchain);
	else if (g_hudlook.load() == 1 && ++g_hudlook_presents > 240)
	{
		g_hudlook = 2;
		hudlook_write();
	}
	if (g_looking.load() == 1)
	{
		seen(0, swapchain->get_current_back_buffer_index(), reinterpret_cast<uint64_t>(queue));
		if (++g_look_presents > 240 || g_seen_count.load() >= SEEN)
		{
			g_looking = 2;
			look_write();
		}
	}
	if (g_seq_state.load(std::memory_order_relaxed) == 1)
	{
		seq(7, nullptr);
		if (g_presents.load(std::memory_order_relaxed) >= g_seq_until)
		{
			g_seq_state.store(2);
			seq_write();
		}
	}
	t_presenting = true;
	on_present_inner(queue, swapchain);
	t_presenting = false;
	if (g_shot.load(std::memory_order_relaxed) == 1 && g_shot.exchange(0) == 1)
		shot_write();
}

// ReShade runs before Present. Match the preceding picture to its DXGI ID
// and fence, including intervening pictures made by frame generation.
static void track_latency(reshade::api::swapchain *swapchain, bool first, uint64_t game_report)
{
	static pc_latency::Tracker tracker;
	static uint64_t last_sent = 0;
	static UINT last_id = 0;
	if (swapchain->get_device()->get_api() != reshade::api::device_api::d3d12)
		return;
	if ((!g_osd_big.load() && g_osd_hide.load()) || g_over_showing.load() || !g_taken.load())
	{
		g_latency_reset.store(true);
		g_latency_at.store(0);
		return;
	}
	if (g_latency_reset.exchange(false))
	{
		tracker.reset(g_arrived_count.load(std::memory_order_acquire), now_us());
		last_id = 0;
		last_sent = g_sent;
		g_latency_at.store(0);
	}
	auto *chain = reinterpret_cast<IDXGISwapChain *>(swapchain->get_native());
	UINT id = 0;
	if (!chain || FAILED(chain->GetLastPresentCount(&id)) || id == last_id)
		id = 0;
	if (id)
		last_id = id;
	DXGI_FRAME_STATISTICS stats = {};
	uint64_t flip = 0;
	if (chain && chain->GetFrameStatistics(&stats) == S_OK && stats.PresentRefreshCount == stats.SyncRefreshCount &&
		stats.SyncQPCTime.QuadPart > g_started.QuadPart)
		flip = static_cast<uint64_t>((stats.SyncQPCTime.QuadPart - g_started.QuadPart) * 1000000 / g_frequency.QuadPart);
	const uint64_t now = now_us(), newest = g_arrived_count.load(std::memory_order_acquire);
	tracker.present(first, game_report, g_sent > last_sent ? g_sent : 0, id, now);
	last_sent = g_sent;
	tracker.observe(stats.PresentCount, flip, now,
		[](uint64_t signal) { return g_warp_report[signal % 64].load(std::memory_order_acquire); },
		[](uint64_t signal) { return g_completed_us[signal % 64].load(std::memory_order_acquire); },
		[newest](uint64_t report) -> uint64_t {
			if (newest - report >= ARRIVED - 2)
				return 0;
			const auto &one = g_arrived[report % ARRIVED], &prev = g_arrived[(report - 1) % ARRIVED];
			return one.sum_x != prev.sum_x || one.sum_y != prev.sum_y ? one.us : 0;
		});
	if (now - tracker.since >= 500000)
	{
		const auto reading = tracker.sample(now);
		if (reading.us)
		{
			g_latency.store(reading);
			g_latency_at.store(now);
		}
	}
}

static spaced_2x::Picture observe_spaced(uint32_t index, uint64_t at)
{
	static spaced_2x::Tracker cadence;
	static unsigned generation = 0;
	const auto count = g_fg_requested.load(std::memory_order_relaxed);
	const bool active = g_spaced.load() && g_fg_test.load() == 3 && g_dlssg_asked.load() != 0 &&
		count != 0 && g_on.load() && !g_gave_up.load() && !g_selftest && !g_freeze.load();
	if (!active || count != 1)
	{
		if (cadence.seen) cadence = {};
		return {active, index};
	}
	const unsigned current = g_swapchain_generation.load();
	if (current != generation)
	{
		cadence = {};
		generation = current;
	}
	return cadence.observe(index, at);
}

static void on_present_inner(reshade::api::command_queue *queue, reshade::api::swapchain *swapchain)
{
	// (Not the add-on's own layer.)
	if (g_over_window.load() != nullptr && static_cast<HWND>(swapchain->get_hwnd()) == g_over_window.load())
		return;
	rec_flush();
	// When the game began to simulate the frame being presented (once a frame).
	static uint32_t last = 0xFFFFFFFFu;
	const uint32_t index = g_presenting.load(std::memory_order_relaxed);
	spaced_2x::Picture picture;
	g_signalled = false;
	g_present_simulated_us = 0;
	{
		static uint64_t first_us = 0;
		const uint64_t at = now_us();
		picture = observe_spaced(index, at);
		g_present_again = index == last;
		if (!g_present_again)
		{
			const uint32_t size = first_us != 0 ? g_fg_place + 1 : 1;
			g_fg_steady = size == g_fg_size ? std::min<uint32_t>(g_fg_steady + 1, 1000) : 0;
			g_fg_size = size;
			g_fg_sizes[std::min<uint32_t>(g_fg_size, 7)]++;
			g_fg_place = 0;
			if (first_us != 0 && at - first_us > 2000 && at - first_us < 100000)
				g_fg_frame_us = g_fg_frame_us == 0 ? at - first_us : (g_fg_frame_us * 7 + (at - first_us)) / 8;
			first_us = at;
			g_fg.first++;
			g_game_frames++;
			g_fg.first_thread = GetCurrentThreadId();
		}
		else
		{
			g_fg_place++;
			g_fg.again++;
			g_fg.again_thread = GetCurrentThreadId();
			const uint64_t gap = at - first_us;
			g_fg.gap_sum_us += gap;
			if (gap > g_fg.gap_most_us.load())
				g_fg.gap_most_us = gap;
		}
	}
	uint64_t game_report = 0;
	if (index != last)
	{
		EnterCriticalSection(&g_lock);
		const Frame &frame = g_frames[index & 63];
		if (frame.index == index && frame.has_mouse)
		{
			g_present_simulated_us = frame.simulated_us;
			game_report = frame.taken ? frame.game_took : 0;
		}
		LeaveCriticalSection(&g_lock);
	}
	track_latency(swapchain, index != last, game_report);
	last = index;

	// The frame's layers, if the game tagged them since the last present.
	EnterCriticalSection(&g_lock);
	for (int i = 0; i < 2; i++)
	{
		Layer &layer = i == 0 ? g_hudless : g_ui;
		// (Held, not copied: its copy is made at the present, in a texture like the game's.)
		if (layer.fresh && layer.held != nullptr && g_device != nullptr)
		{
			const D3D12_RESOURCE_DESC desc = layer.held->GetDesc();
			const uint64_t like[3] = {desc.Width, desc.Height, static_cast<uint64_t>(readable(desc.Format))};
			if (layer.copy != nullptr && memcmp(like, layer.like, sizeof(like)) != 0)
				g_retired.emplace_back(g_presents.load() + 600, std::move(layer.copy));
			if (layer.copy == nullptr && desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && desc.SampleDesc.Count == 1)
			{
				layer.copy = texture(readable(desc.Format), desc.Width, desc.Height, D3D12_RESOURCE_FLAG_NONE);
				memcpy(layer.like, like, sizeof(like));
			}
		}
		const bool have = layer.fresh && layer.copy != nullptr;
		(i == 0 ? g_present_hudless : g_present_ui) = have ? layer.copy : nullptr;
		g_present_held[i] = have && !layer.copied ? layer.held : nullptr;
		g_present_held_state[i] = layer.held_state;
		layer.fresh = layer.copied = false;
		layer.held = nullptr;
	}
	LeaveCriticalSection(&g_lock);
	if (g_dump == 2 && g_fence != nullptr && g_fence->GetCompletedValue() >= g_dump_sent)
	{
		g_dump = 0;
		dump_write();
	}
	if (g_burst_state == 2 && g_fence != nullptr && g_fence->GetCompletedValue() >= g_burst_sent)
	{
		g_burst_state = 0;
		burst_write();
	}
	else if (g_burst_state == 0 && (g_presents.load(std::memory_order_relaxed) & 63) == 0 &&
		GetFileAttributesW(beside(L"framewarp-burst.on").c_str()) != INVALID_FILE_ATTRIBUTES)
		g_burst_state = 1;
	else if (g_dump == 0 && (g_presents.load(std::memory_order_relaxed) & 63) == 0 &&
		(GetFileAttributesW(beside(L"framewarp-dump.on").c_str()) != INVALID_FILE_ATTRIBUTES ||
			GetFileAttributesW(beside(L"framewarp-dump-alpha.on").c_str()) != INVALID_FILE_ATTRIBUTES ||
			GetFileAttributesW(beside(L"framewarp-dump-made.on").c_str()) != INVALID_FILE_ATTRIBUTES))
	{
		g_dump_made = GetFileAttributesW(beside(L"framewarp-dump-made.on").c_str()) != INVALID_FILE_ATTRIBUTES;
		g_dump = 1;
	}
	// How near the gun is, for this game (looked up a few times a second).
	if ((g_presents.load(std::memory_order_relaxed) & 63) == 0)
	{
		if (g_seq != nullptr && g_seq_state.load() == 0 && GetFileAttributesW(beside(L"framewarp-hudseq.go").c_str()) != INVALID_FILE_ATTRIBUTES)
		{
			DeleteFileW(beside(L"framewarp-hudseq.go").c_str());
			g_seq_count.store(0);
			g_seq_until = g_presents.load() + 4;
			g_seq_state.store(1);
		}
		g_swap_test.store(GetFileAttributesW(beside(L"framewarp-swap-test.on").c_str()) != INVALID_FILE_ATTRIBUTES);
		g_bare_test.store(GetFileAttributesW(beside(L"framewarp-hudlast-test.on").c_str()) != INVALID_FILE_ATTRIBUTES);
		g_bare_nolay.store(GetFileAttributesW(beside(L"framewarp-hudlast-nolay.on").c_str()) != INVALID_FILE_ATTRIBUTES);
		g_bare_off.store(GetFileAttributesW(beside(L"framewarp-hudlast.off").c_str()) != INVALID_FILE_ATTRIBUTES);
		// (And whether the game's own HUD layer gives the HUD's cover.)
		const bool game_cover = GetFileAttributesW(beside(L"framewarp-gamecover.off").c_str()) == INVALID_FILE_ATTRIBUTES;
		if (g_game_cover.exchange(game_cover) != game_cover)
			say("Frame Warp: the HUD's cover is %s", game_cover ? "the game's own again" : "worked out (framewarp-gamecover.off)");
		load_viewmodel_distance();
		load_ahead();
	}
	if ((g_presents.load(std::memory_order_relaxed) & 15) == 0)
	{
		int test = 0;
		if (FILE *file = _wfsopen(beside(L"framewarp-layer-test.txt").c_str(), L"rb", _SH_DENYNO))
		{
			if (fscanf(file, "%d", &test) != 1 || test < 0 || test > 7)
				test = 0;
			fclose(file);
		}
		if (g_layer_test.exchange(test) != test)
			say("Frame Warp extra: test %d (framewarp-layer-test.txt; 1: frames between the game's warped but not shown, 2: shown but not warped, 3: none, "
				"5: the layer a small square, 6: the layer hidden, 7: the game's frames not held back, 0: no test)", test);
	}
	{
		static uint64_t since = 0, presents_then = 0, shown_then = 0, first_then = 0;
		const uint64_t now = now_us(), presents = g_presents.load(std::memory_order_relaxed), shown = g_over.presents.load(), first = g_game_frames.load();
		if (since == 0 || now - since >= 1000000)
		{
			if (since != 0)
			{
				const float base = (presents - presents_then) * 1e6f / (now - since);
				g_fps_base.store(base);
				g_fps_game.store((first - first_then) * 1e6f / (now - since));
				g_fps_shown.store(g_over_showing.load() ? (shown - shown_then) * 1e6f / (now - since) : base);
			}
			since = now;
			presents_then = presents;
			shown_then = shown;
			first_then = first;
		}
	}
	// While the layer is shown, the game's frame is not handed on before the card has the one before done (see g_layer_test).
	if (g_layer_test.load() != 7 && g_over_showing.load() && g_fence != nullptr && g_fence->GetCompletedValue() < g_sent)
	{
		static const HANDLE waited = CreateEventW(nullptr, FALSE, FALSE, nullptr);
		const uint64_t from = now_us();
		if (waited != nullptr && SUCCEEDED(g_fence->SetEventOnCompletion(g_sent, waited)))
			WaitForSingleObject(waited, 50);
		g_over.held++;
		g_over.held_sum_us += now_us() - from;
	}
	open_stale_gates(now_us());
	g_taken_now = false;
	warp_at_present(queue, swapchain, picture);
	// (A frame that was not warped is shown on the add-on's own layer as it is.)
	if (!g_taken_now && g_extra_fps.load(std::memory_order_relaxed) > 0 && g_on.load() && !g_gave_up.load())
		take_plain(queue, swapchain);
	hud_last(queue, swapchain);
	g_present_hudless.Reset();
	g_present_ui.Reset();

	// Not warped: the card is still asked when it has the frame done.
	if (g_signalled || queue == nullptr || swapchain->get_device()->get_api() != reshade::api::device_api::d3d12 || !own_objects())
		return;
	ID3D12CommandQueue *native_queue = reinterpret_cast<ID3D12CommandQueue *>(queue->get_native());
	if (native_queue == nullptr)
		return;
	g_sent++;
	g_sent_at_us[g_sent % 64] = now_us();
	g_sent_simulated_us[g_sent % 64] = g_present_simulated_us;
	g_sent_kind[g_sent % 64] = 0;
	g_warp_report[g_sent % 64].store(0, std::memory_order_release);
	native_queue->Signal(g_fence.Get(), g_sent);
	g_sent_known = g_sent;
	if (g_sent_event != nullptr)
		SetEvent(g_sent_event);
}

// The big counter on the game's own frames: the picture of its pieces as a texture of ReShade's (made once for a
// device), and a black window of ReShade's in the top left corner with the pieces put in it.
static reshade::api::device *g_big_device = nullptr;
static reshade::api::resource g_big_texture = {};
static reshade::api::resource_view g_big_view = {};

static void on_destroy_device(reshade::api::device *device)
{
	// (Its textures go with it.)
	if (device == g_big_device)
	{
		g_big_device = nullptr;
		g_big_texture = {};
		g_big_view = {};
	}
}

static void draw_big(reshade::api::effect_runtime *runtime)
{
	if (runtime == nullptr || !big_ready())
		return;
	reshade::api::device *const device = runtime->get_device();
	if (device != g_big_device)
	{
		g_big_device = device;
		g_big_texture = {};
		g_big_view = {};
		reshade::api::subresource_data data = {};
		data.data = g_big.pixels.data();
		data.row_pitch = ATLAS_WIDTH * 4;
		data.slice_pitch = ATLAS_WIDTH * ATLAS_HEIGHT * 4;
		if (!device->create_resource(reshade::api::resource_desc(ATLAS_WIDTH, ATLAS_HEIGHT, 1, 1, reshade::api::format::r8g8b8a8_unorm, 1, reshade::api::memory_heap::default_,
					reshade::api::resource_usage::shader_resource),
				&data, reshade::api::resource_usage::shader_resource, &g_big_texture) ||
			!device->create_resource_view(g_big_texture, reshade::api::resource_usage::shader_resource,
				reshade::api::resource_view_desc(reshade::api::format::r8g8b8a8_unorm, 0, 1, 0, 1), &g_big_view))
		{
			g_big_view = {};
			say("Frame Warp: the big counter's picture could not be handed to ReShade; it is not shown");
		}
	}
	if (g_big_view.handle == 0)
		return;
	BigRow rows[3];
	const int count = big_rows(rows);
	ImGui::SetNextWindowPos(ImVec2(24, 24), ImGuiCond_Always, ImVec2(0, 0));
	ImGui::SetNextWindowSize(ImVec2(static_cast<float>(g_big.width), static_cast<float>(big_height(count))), ImGuiCond_Always);
	ImGui::SetNextWindowBgAlpha(1.0f);
	ImGui::PushStyleColor(ImGuiCol_WindowBg, ImVec4(0, 0, 0, 1));
	ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0, 0));
	ImGui::PushStyleVar(ImGuiStyleVar_WindowMinSize, ImVec2(1, 1));
	ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
	ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 0.0f);
	if (ImGui::Begin("##framewarp-big", nullptr, ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoInputs | ImGuiWindowFlags_NoSavedSettings |
			ImGuiWindowFlags_NoFocusOnAppearing | ImGuiWindowFlags_NoNav | ImGuiWindowFlags_NoMove))
		big_compose(rows, count, overlay_delay(), [](const Piece &piece, int x, int y) {
			ImGui::SetCursorPos(ImVec2(static_cast<float>(x), static_cast<float>(y)));
			ImGui::Image(ImTextureRef(static_cast<ImTextureID>(g_big_view.handle)), ImVec2(static_cast<float>(piece.w), static_cast<float>(piece.h)),
				ImVec2(static_cast<float>(piece.x) / ATLAS_WIDTH, static_cast<float>(piece.y) / ATLAS_HEIGHT),
				ImVec2(static_cast<float>(piece.x + piece.w) / ATLAS_WIDTH, static_cast<float>(piece.y + piece.h) / ATLAS_HEIGHT));
		});
	ImGui::End();
	ImGui::PopStyleVar(4);
	ImGui::PopStyleColor(1);
}

// The counter on screen (drawn by ReShade after the warp, so it is not warped).
static void draw_counter(reshade::api::effect_runtime *runtime)
{
	const bool on = g_on.load() && !g_gave_up.load();
	// (ReShade draws this on the game's frames, which are under the add-on's own layer while that is shown: the two numbers are written on the layer then.)
	if (on && g_extra_fps.load() > 0 && g_over_showing.load())
		return;
	if (g_osd_big.load())
		draw_big(runtime);
	if (g_osd_hide.load())
		return;
	const bool generating = g_fg_test.load() != 0 && g_dlssg_asked.load() != 0;
	ImGui::Text("Base fps: %.0f", generating ? g_fps_game.load() : g_fps_base.load());
	ImGui::Text("Shown fps: %.0f", g_fps_shown.load());
	ImGui::Text("Frame Warp %s", g_gave_up.load() ? "FAILED" : !on ? "OFF" : g_osd_trusted.load() ? "ON" : "ON (learning the mouse)");
	if (on)
		ImGui::Text("Input delay: %d ms", g_input_delay_ms.load());
	else
		ImGui::TextUnformatted("Input delay: inactive");
	if (g_set_frame_camera != nullptr)
		{
		const auto mode = views::active.load();
		ImGui::Text("Draw ahead: %.2f  %s%s",g_ahead_share.load(),views::names[mode],views::usable.load() ? "" : " (paused)");
	}
	const auto latency = latency_now();
	if (latency.us)
		ImGui::Text("%s: %.1f ms", latency.flip ? "Turn latency (est.)" : "Turn to GPU (est.)", latency.us / 1000.0);
	else
		ImGui::TextUnformatted("Turn latency: --");
}

// The add-on's own settings, in ReShade's menu (Add-ons, under Frame Warp).
static void draw_settings(reshade::api::effect_runtime *)
{
	// (What a setting does, when the mouse is on it.)
	const auto tip = [](const char *text) {
		if (ImGui::IsItemHovered(0))
			ImGui::SetTooltip("%s", text);
	};
	bool on = g_on.load();
	if (ImGui::Checkbox("Frame Warp (F10)", &on))
	{
		g_on.store(on);
		g_latency_reset.store(true);
		g_latency_at.store(0);
		say("Frame Warp switched %s (menu)", on ? "on" : "off");
	}
	if (g_set_frame_camera != nullptr)
	{
		bool move = g_move.load();
		if (ImGui::Checkbox("Movement", &move))
		{
			g_move.store(move);
			reshade::set_config_value(nullptr, "FrameWarp", "Movement", move);
			say("Frame Warp: the camera's movement is %s the warp (menu)", move ? "in" : "left out of");
		}
		tip("Walking is in the warp too: the picture is moved to the game's newest camera position.");
	}
	if (g_look_hooked)
	{
		bool pad = g_stick_on.load();
		if (ImGui::Checkbox("Controller", &pad))
		{
			g_stick_on.store(pad);
			reshade::set_config_value(nullptr, "FrameWarp", "Controller", pad);
			say("Frame Warp: a pad's stick is %s (menu)", pad ? "followed" : "not followed");
		}
		tip("The warp and draw ahead follow a controller's stick too.");
	}
	bool cap = g_cap.target.load() != 0;
	if (ImGui::Checkbox("Base FPS cap", &cap))
	{
		g_cap.target.store(cap ? g_cap_choice : 0);
		reshade::set_config_value(nullptr, "FrameWarp", "BaseFpsCap", cap);
	}
	tip("Limits real frames before frame generation. Turn off other FPS caps. F10 only toggles the warp.");
	if (cap)
	{
		float fps = g_cap_choice / 100.0f;
		if (ImGui::InputFloat("Base FPS", &fps, 1.f, 10.f, "%.2f", ImGuiInputTextFlags_EnterReturnsTrue))
		{
			if (const int choice = base_cap::rate(std::clamp(fps, 10.f, 500.f)))
			{
				g_cap_choice = choice;
				g_cap.target.store(choice);
				reshade::set_config_value(nullptr, "FrameWarp", "BaseFpsLimit", choice / 100.0f);
			}
		}
		tip("10 to 500 FPS. Press Enter to apply. At 4x, 80 base FPS allows up to 320 displayed FPS.");
		const int measured = g_cap.measured.load();
		if (measured > 0)
			ImGui::Text("Measured %.2f base FPS, %.2f ms added wait", measured / 100.0, g_cap.mean_wait_us.load() / 1000.0);
		else
			ImGui::TextUnformatted("Waiting for frame start samples...");
	}
	bool generate = g_fg_test.load() != 0;
	if (ImGui::Checkbox("Frame generation", &generate))
	{
		const int fg = generate ? 3 : 0;
		g_fg_test.store(fg);
		g_latency_reset.store(true);
		g_latency_at.store(0);
		reshade::set_config_value(nullptr, "FrameWarp", "FrameGen", fg);
		say("Frame Warp: the experiment with frame generation is set to %d (menu)", fg);
	}
	tip("Keep DLSS Frame Generation ON in Cyberpunk. This optional switch enables generated frames under the warp. Extra frames are off while it is on.");
	if (g_hud_rebuilt.load() == 2)
		ImGui::TextUnformatted("HUD: dxcompiler.dll and dxil.dll are missing (see the README).");
	if (generate)
	{
		const int most = g_fg_most.load() != 0 ? std::clamp(static_cast<int>(g_fg_most.load()) + 1, 2, FG_MULT_MOST) : FG_MULT_MOST;
		int mult = std::clamp(g_fg_mult.load(), 2, most);
		if (ImGui::SliderInt("Multiplier", &mult, 2, most, "%dx"))
		{
			mult = std::clamp(mult, 2, most);
			g_fg_mult.store(mult);
			g_latency_reset.store(true);
			g_latency_at.store(0);
			reshade::set_config_value(nullptr, "FrameWarp", "FrameGenMult", mult);
			say("Frame Warp: frame generation is asked for %d pictures to a frame (menu; 0: what the game asks)", mult);
		}
		tip("How many pictures are shown for each frame the game draws.");
		int timing = g_spaced.load() ? 1 : 0;
		if (ImGui::Combo("Frame generation timing", &timing, "Original\0Spaced\0"))
		{
			g_spaced.store(timing == 1);
			reshade::set_config_value(nullptr, "FrameWarp", "FrameGenTiming", timing);
			g_latency_reset.store(true);
			g_latency_at.store(0);
		}
		tip("Original (default) spaces input samples for frames delivered together.\n"
			"Spaced reads input as each picture arrives. Try it for judder or outlines\n"
			"when turning, especially at 2x. Switch back if it feels less smooth.");
	}
	int extra = g_extra_fps.load();
	// (The same slider under either name: what comes after ## is not shown.)
	if (ImGui::SliderInt(generate ? "Extra frames (off with frame generation)##extra" : "Extra frames (fps)##extra", &extra, 0, EXTRA_MOST + 1,
			extra > EXTRA_MOST ? "no limit" : "%d"))
	{
		extra = std::clamp(extra, 0, EXTRA_MOST + 1);
		g_extra_fps.store(extra);
		reshade::set_config_value(nullptr, "FrameWarp", "ExtraFps", extra);
	}
	tip("The game's newest frame shown again, aimed at the mouse. 0 = off, far right = no limit. Paused while this menu is open.");
	if (const char *const breaker = !generate ? layer_breaker() : nullptr)
		ImGui::Text("Extra frames are off: close %s and restart the game.", breaker);
	int delay = g_input_delay_ms.load();
	if (ImGui::SliderInt("Input delay (ms)", &delay, 0, INPUT_DELAY_MOST))
	{
		delay = std::clamp(delay, 0, INPUT_DELAY_MOST);
		g_input_delay_ms.store(delay);
		g_latency_reset.store(true);
		g_latency_at.store(0);
		reshade::set_config_value(nullptr, "FrameWarp", "InputDelay", delay);
		say("Frame Warp: input delay %d ms (menu)", delay);
	}
	tip("Turn latency includes the applied delay. The slider has no effect while Frame Warp is off.");
	if (!on || g_gave_up.load())
		ImGui::TextUnformatted("Input delay is inactive while Frame Warp is off.");
	if (g_set_frame_camera != nullptr)
	{
		float value = g_ahead_share.load();
		if (ImGui::SliderFloat("Draw ahead",&value,0.f,AHEAD_MOST,"%.2f"))
			set_ahead(value,false);
		if (ImGui::IsItemDeactivatedAfterEdit())
			set_ahead(g_ahead_share.load());
		tip("Shared by all cameras. Default 0.70. Page Up / Page Down adjust by 0.1. Set to 0 to disable prediction.");
		if (views::tracking.load())
			ImGui::Text("Camera: %s%s",views::names[views::active.load()],views::usable.load() ? "" : " (prediction paused)");
		else ImGui::TextUnformatted("Camera detection unavailable on this build.");
	}
	float clean = g_clean.load();
	if (ImGui::SliderFloat("Clean fast turns", &clean, 0.0f, CLEAN_MOST, clean < 0.05f ? "off" : "%.1f deg"))
		g_clean.store(clean < 0.05f ? 0.0f : std::clamp(clean, 0.0f, CLEAN_MOST));
	if (ImGui::IsItemDeactivatedAfterEdit())
	{
		reshade::set_config_value(nullptr, "FrameWarp", "CleanTurns", g_clean.load());
		say("Frame Warp: clean fast turns %.1f degrees (menu)", g_clean.load());
	}
	tip("How far a fast turn may move the picture. Lower = less ghosting around the gun and at the edges,\n"
		"but the view trails the mouse a little until you slow down. 0 = off.");
	float smear = g_smear.load();
	if (ImGui::SliderFloat("Edge blur", &smear, 0.0f, 2.0f, smear < 0.05f ? "off" : "%.1f"))
	{
		smear = smear < 0.05f ? 0.0f : std::clamp(smear, 0.0f, 2.0f);
		g_smear.store(smear);
	}
	if (ImGui::IsItemDeactivatedAfterEdit())
	{
		reshade::set_config_value(nullptr, "FrameWarp", "EdgeBlur", g_smear.load());
		say("Frame Warp: edge blur %.1f (menu)", g_smear.load());
	}
	tip("Smears the strip at the screen's edge that the warp has to make up when you turn. 0 = off.");
	// A look at the warp itself: not for play, and not kept from one run of the game to the next.
	if (!ImGui::CollapsingHeader("Advanced", 0))
		return;
	bool freeze = g_freeze.load();
	if (ImGui::Checkbox("Freeze the frame", &freeze))
	{
		g_freeze.store(freeze);
		say("Frame Warp: freezing the frame switched %s (menu)", freeze ? "on" : "off");
	}
	tip("No new frames are shown: the last one is warped to wherever you look or walk. Close this menu to look around.");
	float zoom = g_zoom_out.load();
	if (ImGui::SliderFloat("Zoom out", &zoom, 0.0f, 70.0f, zoom < 0.5f ? "off" : "+%.0f deg"))
	{
		g_zoom_out.store(std::clamp(zoom, 0.0f, 70.0f));
		say("Frame Warp: the view is zoomed out by %.0f degrees (menu)", zoom);
	}
	tip("Only the warp's aimed camera sees wider, so the frame sits inside the screen and its edges show.");
	bool black = g_black.load();
	if (ImGui::Checkbox("Black where nothing is warped", &black))
	{
		g_black.store(black);
		g_black_auto.store(false);
		say("Frame Warp: black where nothing is warped switched %s (menu)", black ? "on" : "off");
	}
	tip("NVIDIA's warp leaves the old pixel where it has nothing to show. This draws those pixels black instead. Comes on with the two above.");
	if (g_set_frame_camera != nullptr)
	{
		if (g_camera_update != nullptr)
		{
			bool gun = g_gun_own.load();
			if (ImGui::Checkbox("Gun held still", &gun))
			{
				g_gun_own.store(gun);
				say("Frame Warp: the gun drawn with the game's own camera switched %s (menu)", gun ? "on" : "off");
			}
			tip("Draws the gun and arms where the game put them while the world is drawn ahead. Off: the gun shakes as you turn.");
		}
		if (g_planes_hooked)
		{
			bool still = sights::wanted.load();
			if (ImGui::Checkbox("Sights held still", &still))
			{
				sights::wanted.store(still);
				reshade::set_config_value(nullptr, "FrameWarp", "HeldSights", still);
				say("Frame Warp: laying on last what glows on the gun switched %s (menu)", still ? "on" : "off");
			}
			tip("Keeps holographic sights on the gun as you turn. Off: the dot and ring drag behind. SDR only, and not while Extra frames are on.");
		}
		if (markers::ready.load())
		{
			bool with_scene = markers::wanted.load();
			if (ImGui::Checkbox("Markers move with the scene", &with_scene))
			{
				markers::wanted.store(with_scene);
				reshade::set_config_value(nullptr, "FrameWarp", "SceneMarkers", with_scene);
				say("Frame Warp: moving the HUD's markers with the scene switched %s (menu)", with_scene ? "on" : "off");
			}
			tip("Keeps quest, vehicle and loot markers on their place in the world as you turn. Off: they slide over it. SDR only, and not while Extra frames are on.");
		}
	}
	ImGui::TextUnformatted("No extra frames while any of the first three is on.");
	bool hide = g_osd_hide.load();
	if (ImGui::Checkbox("Hide the small counters", &hide))
	{
		g_osd_hide.store(hide);
		reshade::set_config_value(nullptr, "FrameWarp", "HideCounters", hide ? 1 : 0);
	}
	tip("Hides the fps and mouse delay lines ReShade draws, and the fps box of the extra frames.");
	bool big = g_osd_big.load();
	if (ImGui::Checkbox("Big fps and latency", &big))
	{
		g_osd_big.store(big);
		reshade::set_config_value(nullptr, "FrameWarp", "BigCounter", big ? 1 : 0);
	}
	tip("Move the mouse to measure turn latency. Tracks the input used by each warp or the game. Turn to GPU excludes presentation delay. Mouse hardware and monitor response are excluded.");
	bool record = g_rec.load();
	if (ImGui::Checkbox("Record mouse and frames (3 min)", &record))
		g_rec.store(record);
	tip("Writes framewarp-record.csv next to the game, to tune draw ahead from: the mouse, an Xbox pad and the frames. Changes nothing in the game. Unticks itself when done.");
	if (const uint64_t began = g_rec_began_us.load())
	{
		ImGui::SameLine();
		ImGui::Text("%d s left", static_cast<int>((REC_MOST_US - std::min(now_us() - began, REC_MOST_US)) / 1000000));
	}
}

static void on_init_swapchain(reshade::api::swapchain *swapchain, bool resize)
{
	if (g_over_window.load() != nullptr && static_cast<HWND>(swapchain->get_hwnd()) == g_over_window.load())
		return;
	reshade::api::device *device = swapchain->get_device();
	const reshade::api::resource_desc desc = device->get_resource_desc(swapchain->get_current_back_buffer());
	g_game_window.store(static_cast<HWND>(swapchain->get_hwnd()));
	++g_swapchain_generation;
	g_latency_reset.store(true);
	g_latency_at.store(0);
	g_back_width.store(desc.texture.width);
	g_back_height.store(desc.texture.height);
	const DXGI_FORMAT format = hud_format(static_cast<DXGI_FORMAT>(desc.texture.format));
	if (g_hud_format.exchange(format) != format)
	{
		g_bare_wanted.store(false);
		g_ui_native.store(false);
	}
	say("Frame Warp: swap chain %s: %ux%u, format %u", resize ? "resized" : "made", desc.texture.width, desc.texture.height,
		static_cast<uint32_t>(desc.texture.format));
}

static bool on_open_overlay(reshade::api::effect_runtime *, bool open, reshade::api::input_source)
{
	// (ReShade draws its menu on the game's frames alone: none of the add-on's own while it is open.)
	g_menu_open.store(open);
	return false;
}

static void on_destroy_swapchain(reshade::api::swapchain *swapchain, bool)
{
	if (g_over_window.load() != nullptr && static_cast<HWND>(swapchain->get_hwnd()) == g_over_window.load())
		return;
	if (g_fence != nullptr)
		forget_picture();
}

// --- The add-on ---------------------------------------------------------------

extern "C" __declspec(dllexport) const char *NAME = "Frame Warp";
extern "C" __declspec(dllexport) const char *DESCRIPTION =
	"MAKE SURE DLSS FRAME GENERATION IS ON IN CYBERPUNK'S GRAPHICS SETTINGS.\n"
	"Enable DLSS too. The Frame generation checkbox below is optional. F10 toggles NVIDIA Reflex 2 Frame Warp.";

// ReShade calls these each time it loads and unloads its add-ons; the
// module itself stays (the game holds functions of ours).
extern "C" __declspec(dllexport) bool AddonInit(HMODULE addon_module, HMODULE reshade_module)
{
	if (!reshade::register_addon(addon_module, reshade_module))
		return false;
	reshade::register_event<reshade::addon_event::init_swapchain>(on_init_swapchain);
	reshade::register_event<reshade::addon_event::destroy_swapchain>(on_destroy_swapchain);
	reshade::register_event<reshade::addon_event::destroy_device>(on_destroy_device);
	reshade::register_event<reshade::addon_event::present>(on_present);
	reshade::register_event<reshade::addon_event::init_command_list>(on_init_command_list);
	{
		wchar_t value[8] = L"";
		g_harness = GetEnvironmentVariableW(L"FRAMEWARP_HARNESS", value, 8) == 1 && value[0] == L'1';
		if (g_harness)
		{
			reshade::register_event<reshade::addon_event::init_effect_runtime>(on_init_runtime);
			reshade::register_event<reshade::addon_event::destroy_effect_runtime>(on_destroy_runtime);
			reshade::register_event<reshade::addon_event::set_fullscreen_state>(on_set_fullscreen);
			reshade::register_event<reshade::addon_event::create_swapchain>(on_create_swapchain);
			say("Frame Warp: the harness is on (FRAMEWARP_HARNESS=1): it may hand the add-on mouse reports and ask for pictures of the screen");
		}
	}
	reshade::register_overlay("OSD", draw_counter);
	reshade::register_overlay(nullptr, draw_settings);
	load_movement();
	float limit = 80.f;
	reshade::get_config_value(nullptr, "FrameWarp", "BaseFpsLimit", limit);
	bool cap = false;
	reshade::get_config_value(nullptr, "FrameWarp", "BaseFpsCap", cap);
	const int choice = base_cap::rate(limit);
	g_cap_choice = choice ? choice : 8000;
	g_cap.target.store(cap ? choice : 0);
	bool pad = true;
	if (reshade::get_config_value(nullptr, "FrameWarp", "Controller", pad))
		g_stick_on.store(pad);
	bool with_scene = true;
	if (reshade::get_config_value(nullptr, "FrameWarp", "SceneMarkers", with_scene))
		markers::wanted.store(with_scene);
	bool still = true;
	if (reshade::get_config_value(nullptr, "FrameWarp", "HeldSights", still))
		sights::wanted.store(still);
	int extra = 0;
	int counters = 0;
	if (reshade::get_config_value(nullptr, "FrameWarp", "HideCounters", counters))
		g_osd_hide.store(counters != 0);
	if (reshade::get_config_value(nullptr, "FrameWarp", "BigCounter", counters))
		g_osd_big.store(counters != 0);
	if (reshade::get_config_value(nullptr, "FrameWarp", "ExtraFps", extra))
		g_extra_fps.store(std::clamp(extra, 0, EXTRA_MOST + 1));
	int delay = 0;
	if (reshade::get_config_value(nullptr, "FrameWarp", "InputDelay", delay))
		g_input_delay_ms.store(std::clamp(delay, 0, INPUT_DELAY_MOST));
	int fg = 0;
	if (reshade::get_config_value(nullptr, "FrameWarp", "FrameGen", fg))
		g_fg_test.store(std::clamp(fg, 0, 3));
	float smear = 0;
	if (reshade::get_config_value(nullptr, "FrameWarp", "EdgeBlur", smear))
		g_smear.store(smear < 0.05f ? 0.0f : std::clamp(smear, 0.0f, 2.0f));
	float clean = 0;
	if (reshade::get_config_value(nullptr, "FrameWarp", "CleanTurns", clean))
		g_clean.store(clean < 0.05f ? 0.0f : std::clamp(clean, 0.0f, CLEAN_MOST));
	int mult = 0;
	if (reshade::get_config_value(nullptr, "FrameWarp", "FrameGenMult", mult))
		g_fg_mult.store(mult >= 2 && mult <= FG_MULT_MOST ? mult : 0);
	load_fg_timing();
	reshade::register_event<reshade::addon_event::reshade_open_overlay>(on_open_overlay);
	static bool started = false;
	if (!started)
	{
		started = true;
		if (const HANDLE thread = CreateThread(nullptr, 0, over_thread, nullptr, 0, nullptr))
			CloseHandle(thread);
	}
	if (GetFileAttributesW(beside(L"framewarp-presents.on").c_str()) != INVALID_FILE_ATTRIBUTES)
	{
		g_look_wanted = true;
		reshade::register_event<reshade::addon_event::barrier>(look_barrier);
		reshade::register_event<reshade::addon_event::bind_render_targets_and_depth_stencil>(look_targets);
		reshade::register_event<reshade::addon_event::copy_resource>(look_copy);
		reshade::register_event<reshade::addon_event::copy_texture_region>(look_copy_region);
		reshade::register_event<reshade::addon_event::reset_command_list>(look_reset);
		reshade::register_event<reshade::addon_event::execute_command_list>(look_execute);
		reshade::register_event<reshade::addon_event::finish_present>(look_finished);
	}
	if (GetFileAttributesW(beside(L"framewarp-hud.on").c_str()) != INVALID_FILE_ATTRIBUTES)
	{
		g_hudlook_wanted = true;
		reshade::register_event<reshade::addon_event::init_pipeline>(hudlook_pipeline);
		reshade::register_event<reshade::addon_event::bind_pipeline>(hudlook_bind);
		reshade::register_event<reshade::addon_event::bind_render_targets_and_depth_stencil>(hudlook_targets);
		reshade::register_event<reshade::addon_event::begin_render_pass>(hudlook_pass);
		reshade::register_event<reshade::addon_event::draw>(hudlook_draw);
		reshade::register_event<reshade::addon_event::draw_indexed>(hudlook_draw_indexed);
		reshade::register_event<reshade::addon_event::draw_or_dispatch_indirect>(hudlook_draw_indirect);
		reshade::register_event<reshade::addon_event::copy_resource>(hudlook_copy);
		reshade::register_event<reshade::addon_event::copy_texture_region>(hudlook_copy_region);
		reshade::register_event<reshade::addon_event::reset_command_list>(hudlook_reset);
		say("Frame Warp: a look at how the game draws its HUD is wanted (framewarp-hud.on): it begins once frames are warped");
	}
	if (GetFileAttributesW(beside(L"framewarp-hudseq.on").c_str()) != INVALID_FILE_ATTRIBUTES)
	{
		g_seq = new SeqEvent[SEQ_MOST];
		reshade::register_event<reshade::addon_event::init_pipeline>(seq_pipeline_made);
		reshade::register_event<reshade::addon_event::barrier>(seq_barrier);
		reshade::register_event<reshade::addon_event::bind_pipeline>(seq_pipeline);
		reshade::register_event<reshade::addon_event::bind_render_targets_and_depth_stencil>(seq_targets);
		reshade::register_event<reshade::addon_event::begin_render_pass>(seq_pass);
		reshade::register_event<reshade::addon_event::draw>(seq_draw);
		reshade::register_event<reshade::addon_event::draw_indexed>(seq_draw_indexed);
		reshade::register_event<reshade::addon_event::draw_or_dispatch_indirect>(seq_indirect);
		reshade::register_event<reshade::addon_event::dispatch>(seq_dispatch);
		reshade::register_event<reshade::addon_event::copy_resource>(seq_copy);
		reshade::register_event<reshade::addon_event::copy_texture_region>(seq_copy_region);
		reshade::register_event<reshade::addon_event::clear_render_target_view>(seq_clear);
		reshade::register_event<reshade::addon_event::execute_command_list>(seq_execute);
		reshade::register_event<reshade::addon_event::reset_command_list>(seq_reset);
		say("Frame Warp: a record of a few frames' steps is wanted (framewarp-hudseq.on): it is made when framewarp-hudseq.go is put next to the add-on");
	}
	g_hud_swap = GetFileAttributesW(beside(L"framewarp-gamecover.off").c_str()) == INVALID_FILE_ATTRIBUTES;
	g_game_cover.store(g_hud_swap);
	reshade::register_event<reshade::addon_event::create_pipeline>(hud_pipeline_wanted);
	reshade::register_event<reshade::addon_event::init_pipeline>(hud_pipeline_made);
	reshade::register_event<reshade::addon_event::bind_pipeline>(ui_pipeline_bound);
	reshade::register_event<reshade::addon_event::draw_or_dispatch_indirect>(ui_draw_indirect);
	reshade::register_event<reshade::addon_event::barrier>(ui_barrier);
	reshade::register_event<reshade::addon_event::reset_command_list>(ui_list_reset);
	redirect_all();
	hook_frame_camera();
	load_viewmodel_distance(true);
	load_ahead();
	views::install();
	markers::install();
	hook_look_turn();
	hook_plane_cameras();
	if (g_planes_hooked)
		sights::install();
	start_mouse();
	return true;
}

extern "C" __declspec(dllexport) void AddonUninit(HMODULE addon_module, HMODULE reshade_module)
{
	g_cap.target.store(0);
	reshade::unregister_addon(addon_module, reshade_module);
}

BOOL APIENTRY DllMain(HMODULE module, DWORD reason, LPVOID)
{
	if (reason == DLL_PROCESS_ATTACH)
	{
		g_module = module;
		DisableThreadLibraryCalls(module);
		InitializeCriticalSection(&g_lock);
		InitializeCriticalSection(&g_trace_lock);
		InitializeCriticalSection(&g_late_lock);
		QueryPerformanceFrequency(&g_frequency);
		QueryPerformanceCounter(&g_started);
		// Never unloaded: the game's import table and what it asked Streamline for point here.
		HMODULE pinned = nullptr;
		GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_PIN | GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, reinterpret_cast<LPCWSTR>(&DllMain), &pinned);
		if (GetFileAttributesW(beside(L"framewarp-selftest.on").c_str()) != INVALID_FILE_ATTRIBUTES)
			g_selftest = 600;
		if (GetFileAttributesW(beside(L"framewarp-trace.on").c_str()) != INVALID_FILE_ATTRIBUTES)
		{
			g_trace = _wfsopen(beside(L"framewarp-trace.csv").c_str(), L"wb", _SH_DENYWR);
			if (g_trace != nullptr)
				setvbuf(g_trace, nullptr, _IOFBF, 1 << 20);
		}
	}
	return TRUE;
}

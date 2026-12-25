# FrameWarp settings and technical notes

[Back to FrameWarp](../README.md) · [Base FPS timing](base-fps.md) · [Build instructions](#building-from-source)

The NVIDIA runtime `nvngx_latewarp.dll` performs the warp. FrameWarp supplies the camera, depth and HUD data and chooses the input sample for each picture. The runtime wrapper comes from [reflex2-warp-lab](https://github.com/chasmlol/reflex2-warp-lab). Cyberpunk supplies the frame generation runtime.

## Camera prediction

**Draw ahead** predicts where you'll be looking when the GPU runs the warp. It uses recent mouse movement, including reports the game hasn't read yet, and a short velocity estimate. A steady turn needs less correction at the edges. Abrupt direction changes can overshoot. With a controller the prediction uses the most recent stick turn rate reported by the game's look code.

The same value applies to all cameras. `0` disables prediction, `0.70` is the default and `1` targets the full estimated interval before accounting for input delay. **Page Up** and **Page Down** adjust it in 0.10 steps. The value lives in `framewarp-ahead.txt` beside the add-on. A replay of one three-minute mouse recording left roughly 33% of the original turn for the warp at 1.0. That figure describes prediction error in that recording, not a latency reduction.

**Input delay** selects an older mouse sample. It reduces the correction needed, up to the original age of the game's camera. **Edge blur** softens exposed pixels at the frame boundary. It cannot recover detail beyond the screen and doesn't apply to Extra frames.

**Clean fast turns** sets the most, in degrees, that the warp may turn a picture further on each axis. The strip at the edge and the filled-in scenery beside the gun are as wide as that turn, so a lower value leaves less to fill in. Small movements up to half the value are warped in full. In a faster turn the view trails the mouse until you slow down, and the turn latency counter doesn't include that. Turning back after Draw ahead overshoots isn't limited, so a wider strip can still show for a moment when you stop a hard flick. The setting has no effect with Extra frames on.

**First person.** Everything within 0.75 m is left out of the warp, which keeps hands and held items steady but can also exclude nearby scenery. In Cyberpunk, from there to 2.5 m, FrameWarp uses the game's motion vectors to leave out only what stays with the view, such as a long barrel. To change the distances, put them in metres in `framewarp-gun.txt` beside the add-on, for example `0.75 2.5`. A second number of `0` turns off the motion check, and a single `0` turns off both. An optional third number, 0 to 8 (default `2`), is how many render pixels past the gun's outline are left out too. Raise it if a line of the gun's colour trails beside it in a turn. Remove the file to restore the defaults. **Advanced → Gun held still** separately compensates for Draw ahead on the game's first-person arms and held items.

**Holographic sights.** Cyberpunk draws a sight's ring, dot and numbers after DLSS, without depth, so the warp and frame generation would drag them along. **Advanced → Sights held still** draws them apart from the frame and lays them on each picture after the warp. It's on by default and works in SDR on PC 2.51 with Extra frames off. At 4K it uses about 270 MB more video memory from the first aim until you haven't aimed for about a minute.

**Third person.** FrameWarp follows existing on-foot and vehicle cameras on PC 2.51. It uses the camera's pivot and offset to move and rotate the view together, independently of Movement. It doesn't add a walking camera. Prediction can pause during transitions or when a camera can't be matched. Check `Frame Warp camera` in the log. Near walls, the predicted camera can intersect scenery because the game hasn't checked the new position for collisions.

## Frame generation and the HUD

Cyberpunk hands Streamline a HUD-free frame when the game's DLSS Frame Generation switch is on. FrameWarp can then keep frame generation disabled in Streamline until you check **Frame generation** in ReShade. While enabled, generated pictures use interpolated cameras and real-frame depth. The Movement option applies to real frames only.

**Original** spreads input samples across a burst. **Spaced** reads input when each picture arrives. At 2× the Spaced tracker also follows half-frame camera steps through brief marker changes. Higher multipliers retain the usual camera interpolation. Look for `timing Original` or `timing Spaced` in `ReShade.log`. ReShade stores `FrameGenTiming=0` or `1` under `[FrameWarp]`.

FrameWarp uses Microsoft's DirectX Shader Compiler locally to rebuild two recognised game shaders with an extra HUD coverage output. If the compiler is missing or a game update changes the shaders, coverage estimates can be less accurate. Check the log and the [compiler instructions](manual-install.md#3-get-the-hud-compiler).

- In SDR, FrameWarp can composite the HUD after the warp. In-game screenshots or photo mode may capture a different stage of rendering.
- Quest, vehicle, loot and enemy markers belong to a place in the world. On PC 2.51 in SDR, FrameWarp moves them with the warped scene while the rest of the HUD stays put. Markers held at the screen edge stay there. A HUD element that overlaps a marker moves with it. Turn this off with **Advanced → Markers move with the scene** (`SceneMarkers=0` under `[FrameWarp]`). In HDR10, or while Extra frames are on, markers still slide with the HUD.
- HDR10 PQ combines the HUD-free scene, coverage and presented picture. FP16 textures used with RenoDX are supported. Translucent elements can still differ slightly in colour.
- The HUD can update at the base frame rate. Compositing adds GPU work. If the GPU cannot sustain the chosen multiplier or object edges appear unstable, try a lower multiplier and compare modes in the same scene.

## Latency

The large top-left counter displays the Frame Warp state, requested input delay and estimated mouse turn latency. With Frame Warp off, the measurement follows the reports Cyberpunk read for a real frame. With it on, the measurement follows the reports used for each successful warp, including warped generated pictures. Each movement counts once.

**Turn latency** ends at a matching [DXGI refresh](https://learn.microsoft.com/en-us/windows/win32/direct3ddxgi/dxgi-flip-model). **Turn to GPU** ends at GPU completion if there aren't enough matching refresh timestamps. The actual input delay can be smaller than the slider value. It is already included. Delay is inactive with Frame Warp off.

Move the mouse continuously to compare. Changing modes clears previous samples. Dashes can also mean the raw mouse reader is unavailable or the Extra frames window is active. Mouse hardware and monitor response are outside this estimate. [NVIDIA FrameView](https://developer.nvidia.com/blog/understanding-and-measuring-pc-latency/) measures a different interval.

## Extra frames

Extra frames repeatedly warp the latest finished picture to a newer aim in a separate click-through window. Moving objects still update at the game's rate. Increasing the target adds GPU work and can lower base FPS. The far-right setting removes the limit. Use borderless or windowed mode and an 8-bit or 10-bit swap chain.

- Turn off **Frame generation** in ReShade. Extra frames pause while the ReShade menu or the visual debugging tools are active.
- **RTSS and OBS Game Capture** can crash the extra window ([issue 1](https://github.com/chasmlol/reflex2-framewarp-reshade/issues/1)). FrameWarp blocks Extra frames when it detects these hooks. Close the conflicting tool and restart the game. For OBS try Display Capture or Window Capture.
- The base FPS cap limits the game independently of this window. Late extra pictures may show wider edge smears during rapid turns.

## DLSS 5 startup helper

Use this only for the [RenoDX DLSS 5 startup problem](../README.md#hdr-and-renodx). With Cyberpunk closed, place `00-FrameWarp-NGX-Compat.addon64` next to `FrameWarp.addon64` and `renodx-dlss5.addon64` in `bin\x64`. Keep all three filenames exactly as shown. The helper checks for Cyberpunk and these two add-ons by filename.

On startup it retains references to already-loaded game copies of `nvngx_dlss.dll`, `nvngx_dlssd.dll` and `nvngx_latewarp.dll` until the process exits. Check `ReShade.log` for `[FrameWarp NGX compatibility]` and `holding 3/3`. This workaround may affect other tools that replace or unload those libraries during play. It doesn't install, enable or configure neural rendering.

If it causes a problem, exit the game completely and remove the helper. If the original crash returns, move the DLSS 5 add-on outside the game folder and retry. Regular RenoDX can stay installed.

## Diagnostics

Under **Advanced**, freeze a frame to inspect the warp, zoom out to see its edges or mark uncovered pixels in black. Return all three controls to their defaults before playing.

**Record mouse and frames (3 min)** writes `framewarp-record.csv` beside the game. The recording can include mouse reports, camera timing, poses and XInput stick, trigger and button states. Review it before sharing.

For development, the following files beside the add-on enable additional diagnostics. Remove the files after use. Captures can be large and include gameplay images.

| File | Purpose |
|---|---|
| `framewarp-trace.on` or `framewarp-presents.on` | Write frame or presentation timing to CSV. |
| `framewarp-dump.on` or `framewarp-burst.on` | Capture warp buffers or a sequence of picture samples. |
| `framewarp-hud.on` or `framewarp-hudseq.on` | Trace HUD rendering. The sequence can also write shaders. |
| `framewarp-selftest.on` | Check early frames. |
| `framewarp-gamecover.off` or `framewarp-hudlast.off` | Disable shader replacement or the final HUD pass for comparisons. |

## Building from source

Use the [source checkout](https://github.com/chasmlol/reflex2-framewarp-reshade/tree/v0.6.0) with Visual Studio 2022 or newer, the Desktop development with C++ workload, Git for Windows with Git LFS and Python 3 for tests. Run these commands from the repository root.

```powershell
.\build.bat
.\tests\run.bat
```

The build fetches ReShade and Dear ImGui headers plus the NVIDIA NGX SDK from Streamline. It writes `build\FrameWarp.addon64`. [Manual installation](manual-install.md) still requires the runtime. Offline tests cover camera prediction, timing, HUD composition, markers, limiter scheduling and latency calculations.

Run `.\build.bat --ngx-compat` separately to compile the optional startup helper from `src\ngx_compat.cpp`. The normal build and [Windows installer](../installer/README.md) leave it out.

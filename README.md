# FrameWarp for Cyberpunk 2077

FrameWarp is a ReShade add-on that uses NVIDIA Reflex 2 Frame Warp to update your view with recent mouse or controller input just before display. Camera turns can feel faster even when the game renders at a lower frame rate. Clicks, movement and the game simulation still run on the game's schedule.

**[Download v0.6.0](https://github.com/chasmlol/reflex2-framewarp-reshade/releases/tag/v0.6.0)** · [Manual install](docs/manual-install.md) · [Settings](#settings) · [Troubleshooting](#troubleshooting) · [Discord](https://discord.gg/zd5C6dv3y)

> **Enable DLSS and DLSS Frame Generation in Cyberpunk's graphics settings.** The separate **Frame generation** checkbox in ReShade is optional. [Why are there two switches?](#first-launch)

## Install or update

Use Windows 10 or 11 x64, a GeForce RTX GPU with DLSS Frame Generation available in Cyberpunk, and ReShade with **full add-on support**. Tested on Cyberpunk 2077 PC 2.51 (Steam `3.0.5832351`) with ReShade 6.8.0. Game updates can affect camera and HUD support.

Close Cyberpunk and choose **one** download.

| Download | Best for |
|---|---|
| [FrameWarp-Setup.exe](https://github.com/chasmlol/reflex2-framewarp-reshade/releases/download/v0.6.0/FrameWarp-Setup.exe) | **Easy install or update.** Finds Cyberpunk and installs missing dependencies. Launch your game normally afterwards. |
| [FrameWarp-v0.6.0.zip](https://github.com/chasmlol/reflex2-framewarp-reshade/releases/download/v0.6.0/FrameWarp-v0.6.0.zip) | **Manual install.** Includes the add-on, [instructions](docs/manual-install.md) and optional download scripts. |
| [FrameWarp.addon64](https://github.com/chasmlol/reflex2-framewarp-reshade/releases/download/v0.6.0/FrameWarp.addon64) | **Manual update.** If the dependencies are already installed, replace only this file in `Cyberpunk 2077\bin\x64`. |

### Using setup

1. Run the unsigned Windows installer. Check the game folder or browse to `bin\x64\Cyberpunk2077.exe`.
2. Select **Install FrameWarp** or **Update FrameWarp**. Leave existing files in place. Setup keeps your settings and skips Steam sign-in when it verifies `nvngx_latewarp.dll` in the game folder.
3. If the runtime is missing, setup can reuse a copy from THE FINALS or **Use a local NVIDIA file**. Otherwise add [THE FINALS](https://store.steampowered.com/app/2073850/) to your Steam library for free. Scan the QR code with Steam Guard and approve the DepotDownloader sign-in you started. Only the runtime file is requested from the game.

Setup includes FrameWarp, checks GitHub for updates and verifies file hashes. It fetches ReShade 6.8.0, Microsoft's x64 shader compiler files and [DepotDownloader](https://github.com/SteamRE/DepotDownloader) as needed. If it flags an existing graphics mod, check which files that mod needs before replacing anything. You can use the [manual route](docs/manual-install.md) with a compatible ReShade installation.

## First launch

1. In **Cyberpunk → Settings → Graphics**, turn on **DLSS** (DLAA works too) and **DLSS Frame Generation**. FrameWarp uses DLSS for depth and the game's Frame Generation setting to receive the scene without the HUD.
2. Load a save. Open **Home → Add-ons → Frame Warp**. Leave **Frame generation** unchecked for warp alone, or check it and choose a **Multiplier** to display generated frames too.
3. Close the menu and pan past a nearby object. Press **F10** to compare Frame Warp on and off. Your base FPS cap stays in effect either way.

## Settings

Fresh installs use the defaults below. Updates keep saved choices in `ReShade.ini` and the existing FrameWarp text files.

| Setting | Default | What to change |
|---|---|---|
| Frame Warp | On | Press **F10** to toggle during play. |
| Frame generation | Off | Enable to warp generated frames. Available multipliers depend on your GPU and game files. |
| Frame generation timing | Original | If you see outlines, ghosting or judder when turning with frame generation, try [Spaced](#frame-generation-timing). |
| Base FPS cap | Off | Limit real frames before generation. [Choosing a cap](#base-fps-cap) |
| Draw ahead | 0.70 | **Page Up / Page Down** adjust prediction by 0.10 for all cameras. Lower it if the view overshoots when you stop. |
| Input delay | 0 ms | Increase to reduce edge smearing at the cost of a slower mouse turn. |
| Edge blur | Off | Soften the exposed strip at the edge of the screen. |
| Controller | On | Follow the game's right-stick turn rate when the look code is available. |
| Movement | Off | Include first-person position changes on real frames. |
| Extra frames | Off | Reuse the latest frame with updated aim. [Restrictions and overlay conflicts](docs/advanced.md#extra-frames) |
| Counters | Small on, big off | Under **Advanced**, use **Hide the small counters** and **Big fps and latency** independently. Both checkboxes start unchecked. |

### Frame generation timing

With **Frame generation** checked, look below **Multiplier**. **Original** spaces input samples across pictures delivered together. **Spaced** reads input as each picture arrives. At 2×, it also tracks the halfway camera position when frame markers shift. You choose the mode and ReShade remembers it. GPU model and HDR never select it automatically.

If Original feels smooth, leave it there. To compare, stand still and pan past a high-contrast object in the centre of the screen. Switch modes in the same scene. Spaced helped on a reported RTX 4090 Laptop setup at 2×, though some uneven pacing remained. Combining FrameWarp with frame generation is experimental.

### Base FPS cap

Disable Cyberpunk's Maximum FPS setting and other limits such as RTSS or a driver cap for this game. Tick **Base FPS cap**, enter **Base FPS** and press Enter. Valid rates run from 10 to 500, including fractional values like 59.94.

**80 base FPS at fixed 4×** allows up to 320 displayed FPS. Choose a base rate your PC can sustain. Leave the cap off with Dynamic Multi Frame Generation. [How the limiter works](docs/base-fps.md)

### Latency counter

Pan continuously and toggle **F10**. **Turn latency** estimates the time from mouse reports to a matching display refresh. **Turn to GPU** ends earlier, at GPU completion, when display timestamps are unavailable. Compare readings with the same label. Dashes mean there are too few recent samples.

The big counter shows Frame Warp ON or OFF and the requested input delay. The reading already includes the delay applied to the picture. It excludes mouse hardware and monitor response. [Measurement details](docs/advanced.md#latency)

## Troubleshooting

| Symptom | Try this |
|---|---|
| Frame Warp is missing from ReShade | Check for the full add-on build and `FrameWarp.addon64` beside `Cyberpunk2077.exe`. |
| F10 makes no visible difference | Check both **in-game** graphics switches, close the ReShade menu and test while turning in gameplay. |
| Bright outlines or trails around objects | Compare with **Frame generation** off in ReShade, then try **Spaced** with it on. Keep the in-game switch on. |
| Smearing at the screen edges | Fast turns expose areas outside the rendered picture. Try a higher base FPS or adjust Draw ahead, Input delay or Edge blur. |
| Hands or held items jitter | Check **Advanced → Gun held still** and any `framewarp-gun.txt` override. The default first-person exclusion is 0.75 m. |
| HUD or minimap moves with the scene | Check for `dxcompiler.dll` and `dxil.dll` and look for HUD messages in `ReShade.log`. [HDR and RenoDX](#hdr-and-renodx) |
| Extra frames stay off | Disable ReShade's Frame generation option and close the menu. RTSS and OBS Game Capture can also block Extra frames. |

### HDR and RenoDX

v0.6.0 improves HUD separation for HDR10 PQ, including FP16 scene and HUD textures seen with RenoDX. This works with either timing mode. Regular Cyberpunk RenoDX is optional. Setup leaves it alone.

**Crash on startup with RenoDX DLSS 5 v10.8.0?** Close the game and move `renodx-dlss5.addon64` outside the game folder to confirm the cause. Leave `renodx-cp2077.addon64` in place. Turning off the DLSS 5 effect alone may still allow the startup crash.

If that fixes startup and you want to keep DLSS 5, restore the file with the game closed and place [00-FrameWarp-NGX-Compat.addon64](https://github.com/chasmlol/reflex2-framewarp-reshade/releases/download/v0.6.0/00-FrameWarp-NGX-Compat.addon64) beside it in `bin\x64`. Keep the filename. This **optional, experimental** helper keeps three already-loaded NVIDIA libraries in memory until game exit. It allowed startup on one affected system. [Checks and removal](docs/advanced.md#dlss-5-startup-helper)

Skip the helper if the game already starts. Neither setup nor the manual ZIP installs it. FrameWarp doesn't include RenoDX or DLSS 5.

## Uninstall

Close the game. Run setup and choose **Uninstall** for a managed installation. For a manual install, remove `FrameWarp.addon64`. Remove the optional helper separately if you added it. Keep shared DLLs that other mods use. Settings remain available for reinstalling.

## Indiana Jones native Vulkan build

The Windows x64 Vulkan target uses the existing DLSS pipeline in Indiana Jones and the Great Circle. A worker on the same GPU evaluates NVIDIA Latewarp on shared Vulkan images, then the game submits the resulting image on its original present queue.

Build from a PowerShell with Git, CMake, MSVC Build Tools and Vulkan SDK 1.4.309 or later installed.

```powershell
powershell -ExecutionPolicy Bypass -File scripts/fetch-vulkan-deps.ps1
cmake -S src/vulkan -B build/vulkan -A x64
cmake --build build/vulkan --config Release
```

Pass the game's folder, a ReShade 6.8.0 Vulkan DLL with full add-on support and the NVIDIA driver NGX core to the launcher. It uses the signed `nvngx_latewarp.dll` in the game directory by default and stages its runtime files in the build directory. The Vulkan layers are enabled for the launched process.

```powershell
powershell -ExecutionPolicy Bypass -File scripts/launch-indiana-jones-vulkan.ps1 -GameDirectory 'D:\Games\Indiana Jones and the Great Circle' -ReShade64 'C:\path\to\ReShade64.dll' -NgxCore 'C:\path\to\_nvngx.dll'
```

F10 toggles Frame Warp. The Vulkan target currently handles first-person mouse turns and an 8-bit BGRA swapchain with the scene and UI textures supplied by DLSS Frame Generation. When those inputs are unavailable or the GPU worker is busy, the game presents its original frame. Frame Warp pauses while the ReShade menu is open. HUD transparency and overlays already drawn into the swapchain can show artifacts during a turn. Include MinHook's BSD license and notices when redistributing a built add-on.

Open ReShade with **Shift+F2** (or your configured ReShade shortcut) and expand **Add-ons → Vulkan Frame Warp** to toggle Frame Warp and check how many warped and generated frames Vulkan accepted for presentation. The panel also shows the game's Reflex mode when observed through the Vulkan driver. It leaves that setting under the game's control.

## Help and development

[Discord](https://discord.gg/zd5C6dv3y) · [Report an issue](https://github.com/chasmlol/reflex2-framewarp-reshade/issues) · [Advanced settings and building from source](docs/advanced.md) · [Installer development](installer/README.md)

For bug reports, include the game version, GPU, driver, base FPS, multiplier, timing mode, HDR setting and relevant `[Frame Warp]` lines from `bin\x64\ReShade.log`. Review logs for personal paths before sharing.

**Single-player Cyberpunk 2077 only.** FrameWarp hooks game functions and modifies HUD shaders in memory. Never load it into an anti-cheat or online game, including THE FINALS.

[MIT licence](LICENSE) for this project's code. The NVIDIA runtime is obtained separately. This project is independent of NVIDIA, Embark Studios, CD PROJEKT RED and ReShade.

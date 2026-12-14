[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$GameDirectory,
    [Parameter(Mandatory)][string]$ReShade64,
    [Parameter(Mandatory)][string]$NgxCore,
    [string]$Latewarp,
    [string]$BuildDirectory,
    [string]$RuntimeDirectory,
    [ValidateSet(-1, 0, 1, 2, 3)][int]$FrameGenerationMode = -1,
    [switch]$FixedYawBenchmark
)

$ErrorActionPreference = 'Stop'
Import-Module (Join-Path $PSHOME 'Modules/Microsoft.PowerShell.Security/Microsoft.PowerShell.Security.psd1')
if (!$BuildDirectory) { $BuildDirectory = Join-Path $PSScriptRoot '../build/vulkan/Release' }
if (!$RuntimeDirectory) { $RuntimeDirectory = Join-Path $PSScriptRoot '../build/vulkan/indiana-jones' }
$GameDirectory = (Resolve-Path -LiteralPath $GameDirectory).Path
$BuildDirectory = (Resolve-Path -LiteralPath $BuildDirectory).Path
$gameExe = (Resolve-Path -LiteralPath (Join-Path $GameDirectory 'TheGreatCircle.exe')).Path
$ReShade64 = (Resolve-Path -LiteralPath $ReShade64).Path
$NgxCore = (Resolve-Path -LiteralPath $NgxCore).Path
if (!$Latewarp) { $Latewarp = Join-Path $GameDirectory 'nvngx_latewarp.dll' }
$Latewarp = (Resolve-Path -LiteralPath $Latewarp).Path
if (Get-Process -Name 'TheGreatCircle' -ErrorAction SilentlyContinue) {
    throw 'Close the running Indiana Jones session before launching Frame Warp.'
}
foreach ($library in $NgxCore, $Latewarp) {
    if ((Get-AuthenticodeSignature -LiteralPath $library).Status -ne 'Valid') {
        throw "The NVIDIA runtime signature could not be verified for $library"
    }
}

$RuntimeDirectory = [IO.Path]::GetFullPath($RuntimeDirectory)
$directorySeparators = [char[]]('\', '/')
$normalizedGameDirectory = $GameDirectory.TrimEnd($directorySeparators) + [IO.Path]::DirectorySeparatorChar
$normalizedRuntimeDirectory = $RuntimeDirectory.TrimEnd($directorySeparators) + [IO.Path]::DirectorySeparatorChar
if ($normalizedRuntimeDirectory.StartsWith($normalizedGameDirectory, [StringComparison]::OrdinalIgnoreCase)) {
    throw 'Use a runtime directory outside the game installation.'
}
$workerDirectory = Join-Path $RuntimeDirectory 'worker'
$logDirectory = Join-Path $RuntimeDirectory 'ngx'
New-Item -ItemType Directory -Path $RuntimeDirectory, $workerDirectory, $logDirectory -Force | Out-Null
Copy-Item -LiteralPath (Join-Path $BuildDirectory 'FrameWarpVulkan.addon64') -Destination $RuntimeDirectory
Copy-Item -LiteralPath (Join-Path $BuildDirectory 'FrameWarpDeviceBridge.dll') -Destination $RuntimeDirectory
Copy-Item -LiteralPath (Join-Path $BuildDirectory 'LatewarpWorker.exe') -Destination $workerDirectory
Copy-Item -LiteralPath $ReShade64 -Destination (Join-Path $RuntimeDirectory 'ReShade64.dll')
Copy-Item -LiteralPath $NgxCore -Destination (Join-Path $workerDirectory '_nvngx.dll')
Copy-Item -LiteralPath $Latewarp -Destination (Join-Path $workerDirectory 'nvngx_latewarp.dll')

$reshadeLayer = @{
    name = 'VK_LAYER_reshade_override'
    type = 'GLOBAL'
    library_path = (Join-Path $RuntimeDirectory 'ReShade64.dll').Replace('\', '/')
    api_version = '1.3.268'
    implementation_version = '1'
    description = 'ReShade add-on support'
    device_extensions = @(@{
        name = 'VK_EXT_tooling_info'
        spec_version = '1'
        entrypoints = @('vkGetPhysicalDeviceToolPropertiesEXT')
    })
}
$bridgeLayer = @{
    name = 'VK_LAYER_framewarp_device_bridge'
    type = 'GLOBAL'
    library_path = (Join-Path $RuntimeDirectory 'FrameWarpDeviceBridge.dll').Replace('\', '/')
    api_version = '1.4.0'
    implementation_version = '1'
    description = 'Frame Warp Vulkan device binding'
}
foreach ($layer in $reshadeLayer, $bridgeLayer) {
    @{ file_format_version = '1.0.0'; layer = $layer } |
        ConvertTo-Json -Depth 6 |
        Set-Content -LiteralPath (Join-Path $RuntimeDirectory ($layer.name + '.json')) -Encoding ASCII
}

function Set-ReShadeValue([Collections.Generic.List[string]]$Lines, [string]$Section, [string]$Key, [string]$Value) {
    $sectionIndex = $Lines.IndexOf("[$Section]")
    if ($sectionIndex -lt 0) {
        $Lines.Add('')
        $Lines.Add("[$Section]")
        $Lines.Add("$Key=$Value")
        return
    }
    $index = $sectionIndex + 1
    while ($index -lt $Lines.Count -and !$Lines[$index].StartsWith('[')) {
        if ($Lines[$index].StartsWith("$Key=", [StringComparison]::OrdinalIgnoreCase)) {
            $Lines[$index] = "$Key=$Value"
            return
        }
        ++$index
    }
    $Lines.Insert($sectionIndex + 1, "$Key=$Value")
}

$iniFile = Join-Path $RuntimeDirectory 'ReShade.ini'
$originalIni = Join-Path $GameDirectory 'ReShade.ini'
$settings = [Collections.Generic.List[string]]::new()
if (Test-Path -LiteralPath $iniFile) {
    $settings.AddRange([IO.File]::ReadAllLines($iniFile))
} elseif (Test-Path -LiteralPath $originalIni) {
    $settings.AddRange([IO.File]::ReadAllLines($originalIni))
}
Set-ReShadeValue $settings 'ADDON' 'AddonPath' $RuntimeDirectory
Set-ReShadeValue $settings 'INSTALL' 'PreventUnloading' '1'
Set-ReShadeValue $settings 'INSTALL' 'Logging' '1'
Set-ReShadeValue $settings 'OVERLAY' 'TutorialProgress' '4'
if (![bool]($settings -match '^KeyOverlay=')) {
    Set-ReShadeValue $settings 'INPUT' 'KeyOverlay' '113,0,1,0'
}
foreach ($entry in @(
    @{Key='PresetPath'; Default=''},
    @{Key='StartupPresetPath'; Default=''},
    @{Key='EffectSearchPaths'; Default='.'},
    @{Key='TextureSearchPaths'; Default='.'}
)) {
    $key = $entry.Key
    $line = $settings | Where-Object { $_.StartsWith("$key=", [StringComparison]::OrdinalIgnoreCase) } | Select-Object -First 1
    $value = if ($line) { $line.Substring($key.Length + 1) } else { $entry.Default }
    if (!$value) { continue }
    $paths = foreach ($path in $value.Split(',')) {
        if (!$path -or [IO.Path]::IsPathRooted($path)) { $path }
        else { Join-Path $GameDirectory $path }
    }
    Set-ReShadeValue $settings 'GENERAL' $key ($paths -join ',')
}
[IO.File]::WriteAllLines($iniFile, $settings)

$flag = Join-Path $RuntimeDirectory 'run-warp-test.flag'
$launchEnvironment = @{
    VK_LAYER_PATH = $RuntimeDirectory.Replace('\', '/')
    VK_INSTANCE_LAYERS = 'VK_LAYER_reshade_override;VK_LAYER_framewarp_device_bridge'
    DISABLE_VK_LAYER_reshade_1 = '1'
    VK_LOADER_LAYERS_DISABLE = 'VK_LAYER_reshade'
    RESHADE_BASE_PATH_OVERRIDE = $RuntimeDirectory.Replace('\', '/')
    __NGX_LOG_PATH_OVERRIDE = $logDirectory
    LW_NGX_CORE = (Join-Path $workerDirectory '_nvngx.dll')
    LW_WORKER_EXE = (Join-Path $workerDirectory 'LatewarpWorker.exe')
    LW_GAME_TRIGGER = $(if ($FixedYawBenchmark) { $flag } else { $null })
    LW_ENABLE_ON_START = $(if ($FixedYawBenchmark) { $null } else { '1' })
    LW_FOLLOW_MOUSE = $(if ($FixedYawBenchmark) { $null } else { '1' })
    LW_RECONSTRUCT_SCENE = '1'
    LW_NO_FG = $(if ($FixedYawBenchmark -and $FrameGenerationMode -eq 0) { '1' } else { $null })
}
$previousEnvironment = @{}
$gameArguments = @('+r_allowBlackListedLayers', '1')
if ($FrameGenerationMode -ge 0) {
    $gameArguments += @('+r_streamlineDLSSGMode', [string]$FrameGenerationMode)
}
function Set-LaunchEnvironmentValue([string]$Name, $Value) {
    if ($null -eq $Value) {
        # A null PowerShell argument can become an empty string, which leaves the flag present in newer .NET versions.
        [Environment]::SetEnvironmentVariable($Name, [NullString]::Value, 'Process')
    } else {
        [Environment]::SetEnvironmentVariable($Name, $Value, 'Process')
    }
}
try {
    foreach ($name in $launchEnvironment.Keys) {
        $previousEnvironment[$name] = [Environment]::GetEnvironmentVariable($name, 'Process')
        Set-LaunchEnvironmentValue $name $launchEnvironment[$name]
    }
    Start-Process -FilePath $gameExe -ArgumentList $gameArguments -WorkingDirectory $GameDirectory -WindowStyle Normal -PassThru `
        -RedirectStandardOutput (Join-Path $RuntimeDirectory 'game.stdout.log') `
        -RedirectStandardError (Join-Path $RuntimeDirectory 'game.stderr.log')
} finally {
    foreach ($name in $previousEnvironment.Keys) {
        Set-LaunchEnvironmentValue $name $previousEnvironment[$name]
    }
}

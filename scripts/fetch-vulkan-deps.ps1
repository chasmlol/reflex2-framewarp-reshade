[CmdletBinding()]
param([string]$Destination)

$ErrorActionPreference = 'Stop'
if (!$Destination) { $Destination = Join-Path $PSScriptRoot '../deps' }
$Destination = [IO.Path]::GetFullPath($Destination)
New-Item -ItemType Directory -Path $Destination -Force | Out-Null

function Get-Source([string]$Name, [string]$Repository, [string]$Tag, [string]$TestFile, [string]$SparsePath) {
    $target = Join-Path $Destination $Name
    if (Test-Path -LiteralPath (Join-Path $target $TestFile)) { return }
    if (Test-Path -LiteralPath $target) {
        throw "$target already exists but does not contain $TestFile."
    }
    $arguments = @('clone', '--quiet', '--depth', '1', '--branch', $Tag, '-c', 'advice.detachedHead=false')
    if ($SparsePath) { $arguments += @('--filter=blob:none', '--sparse') }
    & git @arguments $Repository $target
    if ($LASTEXITCODE) { throw "Could not fetch $Name at $Tag" }
    if ($SparsePath) {
        & git -C $target sparse-checkout set $SparsePath
        if ($LASTEXITCODE) { throw "Could not select $SparsePath from $Name" }
    }
    if (!(Test-Path -LiteralPath (Join-Path $target $TestFile))) { throw "$TestFile is missing from $Name" }
}

Get-Source 'reshade' 'https://github.com/crosire/reshade.git' 'v6.8.0' 'include/reshade.hpp' 'include'
Get-Source 'streamline-vulkan' 'https://github.com/NVIDIA-RTX/Streamline.git' 'v2.7.32' 'include/sl.h' 'include'
Get-Source 'ngx-vulkan' 'https://github.com/NVIDIA-RTX/Streamline.git' 'v2.12.0' 'external/ngx-sdk/include/nvsdk_ngx_vk.h' 'external/ngx-sdk/include'
Get-Source 'minhook' 'https://github.com/TsudaKageyu/minhook.git' 'v1.3.4' 'include/MinHook.h' ''

$imgui = Join-Path $Destination 'imgui'
if (!(Test-Path -LiteralPath (Join-Path $imgui 'imgui.h'))) {
    & git init --quiet $imgui
    if ($LASTEXITCODE) { throw 'Could not initialize the ImGui checkout.' }
    # ReShade 6.8.0 uses this exact docking build of Dear ImGui.
    & git -C $imgui fetch --quiet --depth 1 https://github.com/ocornut/imgui.git 3912b3d9a9c1b3f17431aebafd86d2f40ee6e59c
    if ($LASTEXITCODE) { throw 'Could not fetch the ReShade-compatible ImGui headers.' }
    & git -C $imgui -c advice.detachedHead=false checkout --quiet FETCH_HEAD
    if ($LASTEXITCODE) { throw 'Could not check out the ReShade-compatible ImGui headers.' }
}

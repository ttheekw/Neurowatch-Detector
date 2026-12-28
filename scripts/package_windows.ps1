# Build the nw-detect Windows release: an installer and portable zip with GStreamer
# (only the plugins the analysis uses, and the DLLs they need) and the MSVC
# runtime, so it runs without installing anything.
#
# Run from an MSVC developer shell with GStreamer's MSVC runtime and
# development packages installed (GSTREAMER_1_0_ROOT_MSVC_X86_64), as the
# release workflow does. Nothing is published.
param(
    [Parameter(Mandatory = $true)][string]$Version,
    [string]$OutDir = 'dist/release',
    [string]$GStreamerRoot = $env:GSTREAMER_1_0_ROOT_MSVC_X86_64,
    [string]$InnoSetupCompiler = "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe"
)
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
$Root = Split-Path -Parent $PSScriptRoot

function Invoke-Native {
    param([string]$Command, [string[]]$Arguments)
    $output = @(& $Command @Arguments 2>&1)
    $exitCode = $LASTEXITCODE
    $output | ForEach-Object { Write-Host $_ }
    if ($exitCode -ne 0) {
        $tail = ($output | Select-Object -Last 30) -join "`n"
        throw "$Command failed with exit code ${exitCode}:`n$tail"
    }
}

$Version = $Version.TrimStart('v')
if ($Version -notmatch '^\d+\.\d+\.\d+(-[0-9A-Za-z]+(\.[0-9A-Za-z]+)*)?$') {
    throw "Version must look like 1.2.3 or 1.2.3-rc.1, got: $Version"
}
$CargoVersion = (Select-String -Path (Join-Path $Root 'Cargo.toml') -Pattern '^version\s*=\s*"(.*)"' |
    Select-Object -First 1).Matches[0].Groups[1].Value
if ($Version.Split('-')[0] -ne $CargoVersion) {
    throw "Version $Version does not match Cargo.toml ($CargoVersion)"
}
if (-not $GStreamerRoot -or -not (Test-Path (Join-Path $GStreamerRoot 'bin/gstreamer-1.0-0.dll'))) {
    throw 'GStreamer MSVC runtime not found: set GSTREAMER_1_0_ROOT_MSVC_X86_64'
}
if (-not $env:VCToolsRedistDir) { throw 'Run from an MSVC developer shell (VCToolsRedistDir missing)' }
if (-not (Test-Path $InnoSetupCompiler)) { throw "Inno Setup compiler not found: $InnoSetupCompiler" }

$WorkDir = Join-Path $Root 'build/release-windows-x86_64'
$BundleDir = Join-Path $WorkDir 'bundle/nw-detect'
$Bin = Join-Path $BundleDir 'bin'
$Plugins = Join-Path $BundleDir 'gstreamer/lib/gstreamer-1.0'
if (Test-Path $WorkDir) { Remove-Item -Recurse -Force $WorkDir }
New-Item -ItemType Directory -Force -Path $Bin, $Plugins, $OutDir | Out-Null
$OutDir = (Resolve-Path $OutDir).Path

Write-Host '[1/5] Building nw-detect (release)'
$env:PKG_CONFIG_PATH = Join-Path $GStreamerRoot 'lib/pkgconfig'
Invoke-Native 'cargo' @('build', '--manifest-path', (Join-Path $Root 'Cargo.toml'), '--release', '--locked')
$Target = if ($env:CARGO_TARGET_DIR) { $env:CARGO_TARGET_DIR } else { Join-Path $Root 'target' }
Copy-Item (Join-Path $Target 'release/nw-detect.exe') $Bin
Invoke-Native 'rustc' @('--edition=2021', '-C', 'opt-level=s', '-C', 'strip=symbols',
    (Join-Path $PSScriptRoot 'packaging/windows-launcher.rs'), '-o', (Join-Path $Bin 'nw-detect-launcher.exe'))
foreach ($file in @('LICENSE', 'NOTICE', 'README.md')) {
    Copy-Item (Join-Path $Root $file) $BundleDir
}

Write-Host '[2/5] Bundling GStreamer and the MSVC runtime'
# The plugins the analysis pipelines use (src/worker.rs), then the hardware
# decoders --hardware-decoding may pick, when this GStreamer has them.
$Required = @('coreelements', 'app', 'playback', 'typefindfunctions',
    'videoconvertscale', 'videoparsersbad', 'libav')
$Optional = @('d3d11', 'd3d12', 'nvcodec', 'qsv')
foreach ($name in $Required) {
    $dll = Join-Path $GStreamerRoot "lib/gstreamer-1.0/gst$name.dll"
    if (-not (Test-Path $dll)) { throw "GStreamer lacks the $name plugin" }
    Copy-Item $dll $Plugins
}
foreach ($name in $Optional) {
    $dll = Join-Path $GStreamerRoot "lib/gstreamer-1.0/gst$name.dll"
    if (Test-Path $dll) { Copy-Item $dll $Plugins } else { Write-Host "  (no $name plugin: left out)" }
}
# The runtime DLLs they need, following their own needs. Beside the program:
# Windows finds a DLL in the program's folder, plugins' needs included.
$RuntimeBin = Join-Path $GStreamerRoot 'bin'
$Queue = [System.Collections.Generic.Queue[string]]::new()
Get-ChildItem $Bin, $Plugins -File | Where-Object { $_.Extension -in '.exe', '.dll' } |
    ForEach-Object { $Queue.Enqueue($_.FullName) }
while ($Queue.Count -gt 0) {
    $file = $Queue.Dequeue()
    $dependents = & dumpbin /nologo /dependents $file
    if ($LASTEXITCODE -ne 0) { throw "dumpbin failed on $file" }
    foreach ($dll in ($dependents | ForEach-Object { $_.Trim() } | Where-Object { $_ -match '^[^\\/:\s]+\.dll$' })) {
        $source = Join-Path $RuntimeBin $dll
        $copy = Join-Path $Bin $dll
        if ((Test-Path $source) -and -not (Test-Path $copy)) {
            Copy-Item $source $copy
            $Queue.Enqueue($copy)
        }
    }
}
# The LGPL and other media licences must ship: a layout without them fails.
$Licenses = @('share/licenses', 'share/gstreamer-1.0/licenses') |
    ForEach-Object { Join-Path $GStreamerRoot $_ } | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $Licenses) { throw "GStreamer licences not found under $GStreamerRoot" }
Copy-Item -Recurse -Force $Licenses (Join-Path $BundleDir 'gstreamer/licenses')
# App-local MSVC runtime: no system-wide installer or administrator rights.
$Crt = Get-ChildItem (Join-Path $env:VCToolsRedistDir 'x64/Microsoft.VC*.CRT') -Directory | Select-Object -First 1
if (-not $Crt) { throw 'MSVC x64 redistributable runtime missing' }
Copy-Item (Join-Path $Crt.FullName '*.dll') $Bin -Force
# ONNX Runtime with DirectML, for detection on any DirectX 12 graphics card.
# It uses the DirectML.dll that comes with Windows (its own licence does not
# suit an Apache-2.0 package, so none is shipped); where that one is missing
# or too old, detection stays on the processor.
$OrtVersion = '1.24.4'
$OrtSha256 = '57e9f11b73437bef7a309496135d4c1f96b1a8e9ddba60013fa27bfc1d788681'
$OrtDir = Join-Path $WorkDir 'onnxruntime'
$OrtZip = Join-Path $WorkDir 'onnxruntime.zip'
$OrtId = 'microsoft.ml.onnxruntime.directml'
Invoke-Native 'curl.exe' @('--fail', '--location', '--silent', '--show-error', '--retry', '4',
    '--output', $OrtZip, "https://api.nuget.org/v3-flatcontainer/$OrtId/$OrtVersion/$OrtId.$OrtVersion.nupkg")
$got = (Get-FileHash -Algorithm SHA256 $OrtZip).Hash.ToLowerInvariant()
if ($got -ne $OrtSha256) { throw "ONNX Runtime $OrtVersion has SHA-256 $got, not $OrtSha256" }
Expand-Archive -Path $OrtZip -DestinationPath $OrtDir
Copy-Item (Join-Path $OrtDir 'runtimes/win-x64/native/onnxruntime.dll') $Bin
$OrtLicenses = Join-Path $BundleDir 'onnxruntime/licenses'
New-Item -ItemType Directory -Force -Path $OrtLicenses | Out-Null
foreach ($file in @('LICENSE', 'ThirdPartyNotices.txt')) {
    Copy-Item (Join-Path $OrtDir $file) $OrtLicenses
}

Write-Host '[3/5] Checking the bundle without the GStreamer install'
$SavedPath = $env:PATH
$SavedLocal = $env:LOCALAPPDATA
try {
    $env:PATH = "$env:SystemRoot\System32;$env:SystemRoot"
    $env:LOCALAPPDATA = Join-Path $WorkDir 'check-cache'
    foreach ($name in @('GST_PLUGIN_PATH', 'GST_PLUGIN_PATH_1_0', 'GST_PLUGIN_SYSTEM_PATH',
            'GST_PLUGIN_SYSTEM_PATH_1_0', 'GST_REGISTRY', 'GST_REGISTRY_1_0')) {
        Remove-Item "Env:$name" -ErrorAction SilentlyContinue
    }
    Invoke-Native (Join-Path $Bin 'nw-detect.exe') @('--check')
    # The bundled ONNX Runtime loads and brings DirectML. On a build machine
    # without a graphics card this must end on the processor, not in a crash.
    $asked = & (Join-Path $Bin 'nw-detect.exe') --check --device directml 2>&1 | Out-String
    Write-Host $asked
    if ($LASTEXITCODE -ne 0) { throw "--check --device directml ended with $LASTEXITCODE" }
    if ($asked -notmatch 'Can be used here: auto, cpu, directml\b') {
        throw 'The bundled ONNX Runtime does not offer DirectML'
    }
} finally {
    $env:PATH = $SavedPath
    $env:LOCALAPPDATA = $SavedLocal
}

Write-Host '[4/5] Zip'
$Zip = Join-Path $OutDir "nw-detect-$Version-windows-x86_64.zip"
if (Test-Path $Zip) { Remove-Item $Zip }
Compress-Archive -Path $BundleDir -DestinationPath $Zip
Write-Host "  zip: $Zip"

Write-Host '[5/5] Installer (starts locally now and at sign-in)'
Invoke-Native $InnoSetupCompiler @("/DVersion=$Version", "/DBundleDir=$BundleDir", "/DOutputDir=$OutDir",
    (Join-Path $PSScriptRoot 'packaging/windows-installer.iss'))

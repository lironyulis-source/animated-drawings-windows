<#
One-time setup of Meta's Animated Drawings (MIT, archived 2025-09) on Windows, without TorchServe/Docker.
Creates a Python 3.10 virtual environment with uv (managed Python, nothing installed system-wide),
clones the AnimatedDrawings repo (shallow) and installs the pinned dependencies.

  powershell -ExecutionPolicy Bypass -File .\setup.ps1 [-InstallDir .\animdraw]

Requires: git and uv on PATH.
#>
param(
    [string]$InstallDir = (Join-Path $PSScriptRoot "animdraw")
)
$ErrorActionPreference = "Stop"
foreach ($tool in "git", "uv") {
    if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) { throw "$tool was not found on PATH" }
}
$root = $InstallDir
New-Item -ItemType Directory -Force $root | Out-Null
$root = (Resolve-Path $root).Path
if (-not (Test-Path "$root\repo")) { git clone --depth 1 https://github.com/facebookresearch/AnimatedDrawings "$root\repo" }
if (-not (Test-Path "$root\venv")) { uv venv --python 3.10 "$root\venv" }
$py = "$root\venv\Scripts\python.exe"
# Pins taken from the upstream setup.py, minus torchserve / Flask / requests (auto-annotation is skipped).
uv pip install --python $py numpy==1.24.4 scipy==1.10.0 scikit-image==0.19.3 scikit-learn==1.1.2 "shapely==1.8.5.post1" opencv-python==4.6.0.66 Pillow==10.1.0 glfw==2.5.5 PyOpenGL==3.1.6 PyYAML==6.0.1 tqdm==4.66.3 "setuptools<70"
uv pip install --python $py --no-deps -e "$root\repo"
& $py -c "import animated_drawings, glfw, OpenGL; print('import ok')"
Get-ChildItem $root -Recurse -File -Force | Measure-Object Length -Sum | ForEach-Object { "installed size: {0:N0} MB" -f ($_.Sum / 1MB) }
Write-Output "python: $py"
Write-Output "repo:   $root\repo"

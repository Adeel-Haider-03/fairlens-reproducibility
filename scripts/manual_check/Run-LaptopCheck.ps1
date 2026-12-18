[CmdletBinding()]
param(
    [string]$PythonExe,
    [string]$Wheelhouse
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
Set-StrictMode -Version Latest

function Require-Success([string]$Step) {
    if ($LASTEXITCODE -ne 0) { throw "$Step failed with exit code $LASTEXITCODE." }
}

# Resolve caller-supplied paths before changing to the extracted package.
if ($PythonExe) { $PythonExe = (Get-Command $PythonExe -CommandType Application -ErrorAction Stop).Source }
if ($Wheelhouse) { $Wheelhouse = (Resolve-Path -LiteralPath $Wheelhouse).Path }
Push-Location -LiteralPath $PSScriptRoot
try {
    foreach ($variable in 'PYTHONPATH','PYTHONHOME','PYTHONOPTIMIZE','PYTHONHASHSEED') {
        [Environment]::SetEnvironmentVariable($variable, $null, 'Process')
    }
    $env:PYTHONNOUSERSITE = '1'
    $probe = "import platform,struct,sys; assert sys.version_info[:3] == (3,11,0) and sys.implementation.name == 'cpython' and platform.system() == 'Windows' and platform.machine() == 'AMD64' and struct.calcsize('P') == 8; print(sys.executable)"
    $python = $null
    if ($PythonExe) {
        $python = & $PythonExe -I -c $probe
        Require-Success 'Checking the supplied CPython 3.11.0 x64 interpreter'
    } else {
        foreach ($name in 'py','python') {
            $candidate = Get-Command $name -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
            if (-not $candidate) { continue }
            $opts = @('-I','-c',$probe)
            if ($name -eq 'py') { $opts = @('-3.11') + $opts }
            try { $found = & $candidate.Source @opts 2>$null } catch { continue }
            if ($LASTEXITCODE -eq 0 -and $found) { $python = $found; break }
        }
    }
    if (-not $python) { throw 'Install 64-bit CPython 3.11.0 for Windows, or pass its full path with -PythonExe.' }
    foreach ($newPath in 'peer-env','peer-output','docs/phase1','return.zip','return.partial.zip') {
        if (Test-Path -LiteralPath $newPath) { throw "Existing $newPath found. For a fresh attempt extract the ZIP to a new empty directory." }
    }
    Write-Host 'Checking the transfer inventory...'
    & $python -I scripts/laptop_check_files.py check
    Require-Success 'Checking source files'
    Write-Host 'Creating the isolated environment and installing the exact 74-package lock...'
    & $python -I -m venv peer-env
    Require-Success 'Creating the isolated environment'
    $peerPython = (Resolve-Path peer-env/Scripts/python.exe).Path
    $options = @('--disable-pip-version-check','--no-cache-dir','--only-binary=:all:','--require-hashes')
    if ($Wheelhouse) {
        $options += @('--no-index','--find-links',$Wheelhouse)
    } else {
        $options += @('--index-url','https://pypi.org/simple')
    }
    & $peerPython -I -m pip install @options -r research/environments/windows-cp311.lock.txt
    Require-Success 'Installing the locked environment'
    Write-Host 'Validating installed package files and imports...'
    & $peerPython scripts/validate_reference_environment.py --output peer-output/environment
    Require-Success 'Validating the peer environment'
    $reports = @(Get-ChildItem -LiteralPath peer-output/environment -Filter 'environment-*.json' -File)
    if ($reports.Count -ne 1) { throw 'Expected exactly one new environment report.' }
    Write-Host 'Running 37 full-recipe synthetic checks on this laptop...'
    & $peerPython scripts/validate_full_recipes.py --environment-report $reports[0].FullName --store peer-output/store
    $recipeExit = $LASTEXITCODE
    if (-not (Test-Path -LiteralPath docs/phase1)) { throw "Fixture exited $recipeExit before producing a report. The partial files remain in peer-output." }
    & $peerPython -I scripts/laptop_check_files.py pack
    Require-Success 'Packaging and verifying the peer results'
    Write-Host "Return this file to the first laptop: $PSScriptRoot\return.zip"
    if ($recipeExit -ne 0) { throw "Fixture exited $recipeExit. Send the preserved return.zip for diagnosis." }
} finally {
    Pop-Location
}

# Compare a returned synthetic fixture run with the saved reference on laptop A.
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string] $ReturnZip
)

$ErrorActionPreference = 'Stop'
$archive = Get-Item -LiteralPath $ReturnZip
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root '.venvs/fairlens-reference/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    throw 'Run this command in the original FairLearn workspace on laptop A.'
}

$directory = Join-Path $root ('artifacts/manual-checks/returns/' + [guid]::NewGuid().ToString('N'))
$incoming = Join-Path $directory 'incoming'
New-Item -ItemType Directory -Path $incoming | Out-Null
Expand-Archive -LiteralPath $archive.FullName -DestinationPath $incoming
$reports = @(Get-ChildItem -LiteralPath $incoming -File -Filter 'full-recipes-*.json')
$store = Join-Path $incoming 'store'
if ($reports.Count -ne 1 -or -not (Test-Path -LiteralPath $store -PathType Container)) {
    throw "The return ZIP needs one full-recipes report and a store directory at its top level. Extracted files: $incoming"
}
$result = Join-Path $directory 'comparison.json'
Push-Location -LiteralPath $root
try {
    & $python -B -m scripts.compare_portable_fixture --other-report $reports[0].FullName --other-store $store --output $result
    $comparisonExit = $LASTEXITCODE
} finally {
    Pop-Location
}
if (Test-Path -LiteralPath $result -PathType Leaf) {
    Write-Host "Comparison report: $result"
}
if ($comparisonExit -ne 0) {
    Write-Host "Keep the return ZIP and the output in $directory for investigation."
    exit $comparisonExit
}

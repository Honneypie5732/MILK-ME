# Collect the model code into the repository skeleton.
#
#   cd <code-dir>
#   powershell -ExecutionPolicy Bypass -File scripts\collect_code.ps1 -Src "."
#
# The source root is passed as a parameter so that this file contains no
# non-ASCII characters (Windows PowerShell 5.1 reads .ps1 as ANSI otherwise).

param(
    [Parameter(Mandatory = $true)][string]$Src,
    [string]$Repo = ""
)

$ErrorActionPreference = "Stop"

# $PSScriptRoot is not available inside the param block, so resolve it here.
if ([string]::IsNullOrWhiteSpace($Repo)) {
    if ([string]::IsNullOrWhiteSpace($PSScriptRoot)) {
        throw "cannot determine the repository root; pass -Repo <path>"
    }
    $Repo = Split-Path -Parent $PSScriptRoot
}

if (-not (Test-Path $Src)) { throw "source not found: $Src" }
if (-not (Test-Path $Repo)) { throw "repository not found: $Repo" }
Write-Host ("source     : {0}" -f (Resolve-Path $Src).Path)
Write-Host ("repository : {0}" -f (Resolve-Path $Repo).Path)

$script:copied = 0

function Copy-Set {
    param([string]$From, [string]$To, [string[]]$Filters)
    if (-not (Test-Path $From)) { Write-Host "  [missing] $From"; return }
    New-Item -ItemType Directory -Force -Path $To | Out-Null
    foreach ($f in $Filters) {
        Get-ChildItem -Path (Join-Path $From $f) -File -ErrorAction SilentlyContinue | ForEach-Object {
            Copy-Item $_.FullName -Destination (Join-Path $To $_.Name) -Force
            Write-Host ("    {0}" -f $_.Name)
            $script:copied++
        }
    }
}

Write-Host "MER -> mer/"
Copy-Set -From (Join-Path $Src "MWACT") -To (Join-Path $Repo "mer") `
         -Filters @("main_lmvd_*.py", "data_apex.csv", "All_sub.txt")
Copy-Set -From (Join-Path $Src "MWACT\datasets") -To (Join-Path $Repo "mer\datasets") -Filters @("*.py")
Copy-Set -From (Join-Path $Src "MWACT\models")   -To (Join-Path $Repo "mer\models")   -Filters @("*.py")

Write-Host "Hedonic -> hedonic/"
Copy-Set -From (Join-Path $Src "MWACT") -To (Join-Path $Repo "hedonic") `
         -Filters @("main_256layer2.py", "main_256layer2_noME.py", "main_256layer1_milkMaE.py")
Copy-Set -From (Join-Path $Src "E4") -To (Join-Path $Repo "hedonic") `
         -Filters @("main_ablation.py", "milk_data.py", "common.py", "lstm_model.py", "short_flow.py")

Write-Host "Preprocessing -> preprocessing/"
Copy-Set -From (Join-Path $Src "WACT\preprocess") -To (Join-Path $Repo "preprocessing") `
         -Filters @("construct_EXPR.py", "split_EXPR.py", "construct_EXPR_ablationRefimg.py")
Copy-Set -From (Join-Path $Src "WACT\R6C3") -To (Join-Path $Repo "preprocessing") `
         -Filters @("OPprocess_lambdaSweep.py")

Write-Host "Configs -> configs/"
Copy-Set -From (Join-Path $Src "MWACT\config") -To (Join-Path $Repo "configs") -Filters @("*.yaml")

Write-Host ""
Write-Host ("copied {0} files" -f $script:copied)
Write-Host "next: remove absolute paths, then git add / commit / push"

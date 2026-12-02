# Collect the model code into the repository skeleton.
#
#   powershell -ExecutionPolicy Bypass -File scripts\collect_code.ps1
#
# Adjust $src if the code lives elsewhere. Nothing is deleted; files are copied.

$ErrorActionPreference = "Stop"

$src  = "H:\zqy\代码"
$repo = Split-Path -Parent $PSScriptRoot

function Copy-Set {
    param([string]$from, [string]$to, [string[]]$filters)
    New-Item -ItemType Directory -Force -Path $to | Out-Null
    foreach ($f in $filters) {
        $items = Get-ChildItem -Path (Join-Path $from $f) -File -ErrorAction SilentlyContinue
        foreach ($i in $items) {
            Copy-Item $i.FullName -Destination (Join-Path $to $i.Name) -Force
            Write-Host ("  {0}" -f $i.Name)
        }
    }
}

Write-Host "MER pre-training -> mer/"
Copy-Set -from "$src\MWACT" -to "$repo\mer" -filters @(
    "main_lmvd_*.py", "All_sub.txt", "data_apex.csv"
)
Copy-Set -from "$src\MWACT\datasets" -to "$repo\mer\datasets" -filters @("*.py")
Copy-Set -from "$src\MWACT\models"   -to "$repo\mer\models"   -filters @("*.py")

Write-Host "Hedonic prediction -> hedonic/"
Copy-Set -from "$src\MWACT" -to "$repo\hedonic" -filters @(
    "main_256layer2*.py", "main_256layer1_milkMaE.py"
)
$e4 = "$src\MWACT\..\DepMamba\E4"
if (Test-Path $e4) {
    Copy-Set -from $e4 -to "$repo\hedonic" -filters @(
        "main_ablation.py", "milk_data.py", "common.py", "lstm_model.py", "short_flow.py"
    )
} else {
    Write-Host "  [skip] E4 pack not found at $e4 - copy main_ablation.py / milk_data.py manually"
}

Write-Host "Preprocessing -> preprocessing/"
Copy-Set -from "$src\WACT\preprocess" -to "$repo\preprocessing" -filters @(
    "construct_EXPR.py", "split_EXPR.py", "construct_EXPR_ablationRefimg.py"
)
Copy-Set -from "$src\WACT\R6C3" -to "$repo\preprocessing" -filters @(
    "OPprocess_lambdaSweep.py"
)

Write-Host "Configs -> configs/"
Copy-Set -from "$src\MWACT\config" -to "$repo\configs" -filters @("*.yaml")

Write-Host ""
Write-Host "Done. Next: review the tree, remove absolute paths from configs, then:"
Write-Host "  git init; git add .; git commit -m 'initial release'"

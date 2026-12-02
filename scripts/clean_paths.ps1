# Replace the hard-coded server paths with repository-relative paths.
#
#   powershell -ExecutionPolicy Bypass -File scripts\clean_paths.ps1 -DryRun
#   powershell -ExecutionPolicy Bypass -File scripts\clean_paths.ps1 -Fix
#
# After running, all commands in the README are executed from the repository root.

param(
    [switch]$DryRun,
    [switch]$Fix,
    [string]$Repo = ""
)

$ErrorActionPreference = "Stop"

if ([string]::IsNullOrWhiteSpace($Repo)) {
    if ([string]::IsNullOrWhiteSpace($PSScriptRoot)) { throw "pass -Repo <path>" }
    $Repo = Split-Path -Parent $PSScriptRoot
}
Write-Host ("repository : {0}" -f (Resolve-Path $Repo).Path)

# Order matters: longer, more specific patterns first.
$rules = @(
    @{ From = '/data2/zqy/DepMamba/milkAll_sub.txt'; To = 'splits/milk_subjects.txt' },
    @{ From = '/data2/zqy/DepMamba/All_sub.txt';     To = 'splits/mer_subjects.txt'  },
    @{ From = '/data2/zqy/DepMamba/config/';         To = 'configs/'                  },
    @{ From = '/data2/zqy/DepMamba/logs/';           To = 'logs/'                     },
    @{ From = '/data2/zqy/DepMamba/save_path';       To = 'runs'                      },
    @{ From = '/data2/zqy/DepMamba/download';        To = 'runs'                      },
    @{ From = '/data2/zqy/DepMamba/milk';            To = 'data/milk'                 },
    @{ From = '/data2/zqy/DepMamba/';                To = ''                          },
    @{ From = '/home/server806/';                    To = ''                          }
)

$files = Get-ChildItem -Path (Join-Path $Repo "mer"), (Join-Path $Repo "hedonic"), `
                       (Join-Path $Repo "preprocessing"), (Join-Path $Repo "configs") `
                       -Recurse -Include *.py, *.yaml -File -ErrorAction SilentlyContinue

$total = 0
foreach ($f in $files) {
    $text = Get-Content $f.FullName -Raw
    if ($null -eq $text) { continue }
    $orig = $text
    $hits = 0
    foreach ($r in $rules) {
        $n = ([regex]::Matches($text, [regex]::Escape($r.From))).Count
        if ($n -gt 0) {
            $hits += $n
            $text = $text.Replace($r.From, $r.To)
        }
    }
    if ($hits -gt 0) {
        $total += $hits
        Write-Host ("  {0,3}  {1}" -f $hits, $f.FullName.Substring($Repo.Length + 1))
        if ($Fix) { Set-Content -Path $f.FullName -Value $text -NoNewline }
    }
}

Write-Host ""
Write-Host ("{0} replacements in {1} files" -f $total, $files.Count)
if ($DryRun -or -not $Fix) {
    Write-Host "dry run only - re-run with -Fix to apply"
}

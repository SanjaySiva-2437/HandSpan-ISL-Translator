# Reorganise the ISL Translator repo into modules (data-pipeline/, ml-model/, web-app/), like CattleGo.
#
# Run from the repo root in PowerShell, with restructure_files.zip next to this script:
#   cd F:\isl-translator
#   powershell -ExecutionPolicy Bypass -File restructure.ps1
#
# 1. moves files with "git mv" (keeps their history), 2. unpacks the new READMEs, figures and updated scripts,
# 3. removes the empty old folders. Your data\ folder is not touched. Nothing is committed: review it in GitHub Desktop.

$ErrorActionPreference = "Continue"   # "Stop" would turn git's normal stderr output into errors in Windows PowerShell 5.1
if (-not (Test-Path ".git")) { Write-Host "Run this from the repo root (F:\isl-translator)." -ForegroundColor Red; exit 1 }
$zip = Join-Path $PSScriptRoot "restructure_files.zip"
if (-not (Test-Path $zip)) { Write-Host "restructure_files.zip not found next to this script." -ForegroundColor Red; exit 1 }

function Move-Tracked($from, $to) {
    if (-not (Test-Path $from)) { Write-Host "  (skip, not found) $from"; return }
    $dir = Split-Path $to -Parent
    if ($dir) { New-Item -ItemType Directory -Force -Path $dir | Out-Null }
    git ls-files --error-unmatch -- $from 2>$null | Out-Null
    if ($LASTEXITCODE -eq 0) { git mv -- $from $to } else { Move-Item -Force $from $to }
    Write-Host "  $from -> $to"
}
function Remove-Tracked($path) {
    if (-not (Test-Path $path)) { return }
    git ls-files --error-unmatch -- $path 2>$null | Out-Null
    if ($LASTEXITCODE -eq 0) { git rm -q -f -- $path } else { Remove-Item -Force $path }
    Write-Host "  removed $path"
}

Write-Host "Moving files..." -ForegroundColor Cyan
Move-Tracked "app" "web-app"
Remove-Tracked "web-app\.gitkeep"
Remove-Tracked "src\.gitkeep"
Remove-Tracked "docs\.gitkeep"
Remove-Tracked "docs\results_run1.txt"          # now ml-model\results\experiments\run1_results.txt

foreach ($f in "download_include.ps1", "extract_landmarks.py", "prepare_data.py", "merge_clips.py") {
    Move-Tracked "scripts\$f" "data-pipeline\$f" }
foreach ($f in "train.py", "augmentation.py", "isl_feats.py", "ensemble.py") {
    Move-Tracked "scripts\$f" "ml-model\training\$f" }
foreach ($f in "cv_eval.py", "cv_utils.py", "stress_test.py") {
    Move-Tracked "scripts\$f" "ml-model\evaluation\$f" }
Move-Tracked "scripts\export_onnx.py" "ml-model\export\export_onnx.py"
Move-Tracked "label_map.json" "ml-model\label_maps\label_map.json"
Move-Tracked "label_map_full.json" "ml-model\label_maps\label_map_full.json"

Write-Host "Unpacking new READMEs, figures and updated scripts..." -ForegroundColor Cyan
Expand-Archive -Path $zip -DestinationPath . -Force

Write-Host "Cleaning up empty folders..." -ForegroundColor Cyan
foreach ($d in "scripts", "src", "app") {
    if (Test-Path $d) {
        $left = Get-ChildItem $d -Recurse -File | Where-Object { $_.FullName -notmatch "__pycache__" }
        if (-not $left) { Remove-Item -Recurse -Force $d; Write-Host "  removed $d\" }
        else { Write-Host "  kept $d\ (still has files: $($left.Name -join ', '))" -ForegroundColor Yellow }
    }
}
Remove-Item -Force $zip
Write-Host ""
Write-Host "Done. Open GitHub Desktop to review the changes, then commit and push." -ForegroundColor Green
Write-Host "You can delete restructure.ps1 afterwards."

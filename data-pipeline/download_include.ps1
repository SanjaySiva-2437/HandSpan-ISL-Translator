# Download and unzip the WHOLE INCLUDE dataset (15 categories, 263 words, ~57 GB of zips) from Zenodo.
#
# Safe to stop and re-run: aria2c resumes half-finished downloads (-c), finished zips are skipped,
# and a category that is already unzipped is not unzipped again.
#
# Needs: aria2c on PATH (you already used it), about 60 GB free for the zips + about 60 GB for the videos.
# Use -DeleteZips to remove each zip right after it is unzipped (then you need only ~65 GB in total).
#
# Usage (PowerShell, from the repo root):
#   powershell -ExecutionPolicy Bypass -File data-pipeline\download_include.ps1 -Root F:\include_data
#   powershell -ExecutionPolicy Bypass -File data-pipeline\download_include.ps1 -Root F:\include_data -DeleteZips
#   powershell -ExecutionPolicy Bypass -File data-pipeline\download_include.ps1 -Root F:\include_data -Only Animals,Colours   # just some categories

param(
    [string]$Root = "F:\include_data",
    [string[]]$Only = @(),
    [switch]$DeleteZips,
    [int]$Connections = 8
)

$ErrorActionPreference = "Stop"
$Base = "https://zenodo.org/records/4010759/files"

# category name -> number of zip parts (from the Zenodo record page)
$Parts = [ordered]@{
    "Adjectives" = 8; "Animals" = 2; "Clothes" = 2; "Colours" = 2; "Days_and_Time" = 3;
    "Electronics" = 2; "Greetings" = 2; "Home" = 4; "Jobs" = 2; "Means_of_Transportation" = 2;
    "People" = 5; "Places" = 4; "Pronouns" = 2; "Seasons" = 1; "Society" = 3
}

if (-not (Get-Command aria2c -ErrorAction SilentlyContinue)) {
    Write-Host "aria2c was not found. Install it (winget install aria2.aria2) or add it to PATH, then re-run." -ForegroundColor Red
    exit 1
}

$ZipDir = Join-Path $Root "zips"
$VidDir = Join-Path $Root "videos"
New-Item -ItemType Directory -Force -Path $ZipDir, $VidDir | Out-Null
$DoneDir = Join-Path $ZipDir ".unzipped"
New-Item -ItemType Directory -Force -Path $DoneDir | Out-Null

$cats = $Parts.Keys | Where-Object { $Only.Count -eq 0 -or $Only -contains $_ }
$total = ($cats | ForEach-Object { $Parts[$_] } | Measure-Object -Sum).Sum
$n = 0

foreach ($cat in $cats) {
    $k = $Parts[$cat]
    for ($i = 1; $i -le $k; $i++) {
        $n++
        $name = "${cat}_${i}of${k}.zip"
        $zip = Join-Path $ZipDir $name
        $marker = Join-Path $DoneDir "$name.done"
        if (Test-Path $marker) { Write-Host "[$n/$total] $name already unzipped, skipping"; continue }

        # also accept zips you downloaded earlier into the root folder (e.g. Greetings_1of2.zip)
        $old = Join-Path $Root $name
        if ((-not (Test-Path $zip)) -and (Test-Path $old) -and -not (Test-Path "$old.aria2")) {
            Write-Host "[$n/$total] using existing $old"
            Move-Item $old $zip
        }

        if ((-not (Test-Path $zip)) -or (Test-Path "$zip.aria2")) {
            Write-Host "[$n/$total] downloading $name ..." -ForegroundColor Cyan
            & aria2c -x $Connections -s $Connections -c --file-allocation=none --console-log-level=warn `
                --summary-interval=30 --max-tries=0 --retry-wait=10 -d $ZipDir -o $name "$Base/${name}?download=1"
            if ($LASTEXITCODE -ne 0) { Write-Host "Download of $name failed. Re-run the script to resume." -ForegroundColor Red; exit 1 }
        }

        Write-Host "[$n/$total] unzipping $name ..." -ForegroundColor Cyan
        try {
            # tar.exe ships with Windows 10/11 and is much faster than Expand-Archive on big zips
            & tar.exe -xf $zip -C $VidDir
            if ($LASTEXITCODE -ne 0) { throw "tar exit code $LASTEXITCODE" }
        } catch {
            Write-Host "  tar failed ($_), trying Expand-Archive ..." -ForegroundColor Yellow
            Expand-Archive -Path $zip -DestinationPath $VidDir -Force
        }
        New-Item -ItemType File -Force -Path $marker | Out-Null
        if ($DeleteZips) { Remove-Item $zip; Write-Host "  deleted $name" }
    }
}

$count = (Get-ChildItem -Path $VidDir -Recurse -File -Include *.mov, *.MOV, *.mp4, *.MP4 | Measure-Object).Count
$words = (Get-ChildItem -Path $VidDir -Directory | ForEach-Object { Get-ChildItem $_.FullName -Directory } | Measure-Object).Count
Write-Host ""
Write-Host "Done. $count videos in $words word folders under $VidDir" -ForegroundColor Green
Write-Host "Expected for the full dataset: about 4,287 videos and 263 words."

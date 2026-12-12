param(
    [Parameter(Mandatory = $true)][string]$ExportedReviews,
    [string]$ViewerFolder,
    [string]$OutputFolder
)

$ErrorActionPreference = 'Stop'
if (-not $ViewerFolder) { $ViewerFolder = $PSScriptRoot }
if (-not $OutputFolder) { $OutputFolder = Join-Path $ViewerFolder 'dist' }
$rows = Get-Content -LiteralPath $ExportedReviews -Raw | ConvertFrom-Json
$manifestText = Get-Content -LiteralPath (Join-Path $ViewerFolder 'manifest.js') -Raw
$manifestJson = $manifestText.Substring('window.V3_SAMPLES = '.Length).TrimEnd(';')
$manifest = ConvertFrom-Json $manifestJson
if ($rows.Count -ne 600 -or $manifest.Count -ne 600) { throw 'Expected 600 reviews and 600 manifest entries.' }

$byId = @{}
foreach ($sample in $manifest) { $byId[[string]$sample.id] = $sample }
$seen = @{}
foreach ($row in $rows) {
    $id = [string]$row.id
    if ($seen.ContainsKey($id)) { throw "Duplicate review ID: $id" }
    $seen[$id] = $true
    if (-not $byId.ContainsKey($id)) { throw "Review ID missing from manifest: $id" }
    $sample = $byId[$id]
    if ($row.object_class -ne $sample.object_class -or [int]$row.target_count -ne [int]$sample.target_count -or
        [int]$row.replicate -ne [int]$sample.replicate -or $row.image_path -ne $sample.image.Substring(7) -or
        [string]$row.seed -ne [string]$sample.seed) { throw "Metadata mismatch at ID $id" }
    if ($row.annotation_status -notin @('correct', 'incorrect', 'uncertain')) { throw "Incomplete or invalid status at ID $id" }
    if ($row.annotation_status -ne 'uncertain') {
        if ($null -eq $row.observed_count -or [int]$row.observed_count -lt 0) { throw "Missing observed count at ID $id" }
        $expected = if ([int]$row.observed_count -eq [int]$row.target_count) { 'correct' } else { 'incorrect' }
        if ($row.annotation_status -ne $expected) { throw "Incorrect label/count combination at ID $id" }
    }
}
if ($seen.Count -ne 600) { throw 'Incomplete review ID coverage.' }

New-Item -ItemType Directory -Force -Path $OutputFolder, (Join-Path $OutputFolder 'reviews'), (Join-Path $ViewerFolder 'reviews') | Out-Null
$ordered = @($rows | Sort-Object {[int]$_.id})
$json = ConvertTo-Json -InputObject $ordered -Depth 6
$utf8 = [Text.UTF8Encoding]::new($false)
[IO.File]::WriteAllText((Join-Path $ViewerFolder 'annotations.json'), $json, $utf8)
[IO.File]::WriteAllText((Join-Path $OutputFolder 'sd35-v3-reviews.json'), $json, $utf8)

$defaults = @{}
foreach ($row in $ordered) {
    $defaults[[string]$row.id] = [pscustomobject]@{
        observed_count = $row.observed_count
        annotation_status = $row.annotation_status
        notes = [string]$row.notes
    }
}
$defaultsJson = ConvertTo-Json -InputObject $defaults -Depth 4 -Compress
[IO.File]::WriteAllText((Join-Path $ViewerFolder 'reviews.js'), "window.V3_DEFAULT_REVIEWS = $defaultsJson;", $utf8)

foreach ($class in @($ordered.object_class | Sort-Object -Unique)) {
    $classRows = @($ordered | Where-Object object_class -EQ $class)
    if ($classRows.Count -ne 60) { throw "Expected 60 rows for $class" }
    $fileName = ($class -replace '\s+', '-') + '.csv'
    $path = Join-Path (Join-Path $OutputFolder 'reviews') $fileName
    $classRows | Select-Object id,image_path,object_class,target_count,replicate,seed,observed_count,annotation_status,notes |
        Export-Csv -LiteralPath $path -NoTypeInformation -Encoding UTF8
    Copy-Item -LiteralPath $path -Destination (Join-Path (Join-Path $ViewerFolder 'reviews') $fileName) -Force
}

$counts = @{}
foreach ($status in 'correct', 'incorrect', 'uncertain') { $counts[$status] = @($ordered | Where-Object annotation_status -EQ $status).Count }
$readme = @"
SD3.5 Medium numeracy v3 annotated data

This share has 600 samples: 10 classes, target counts 3-6, 15 generations per class/count pair.
Annotations: $($counts['correct']) correct, $($counts['incorrect']) incorrect, $($counts['uncertain']) uncertain.

The ten sd35-v3-<class>.tar.gz archives contain the full generation packets:
PNG images, JSON metadata, and safetensors features. Extract all ten into one
folder to restore the complete data. They contain the original blank review CSVs.

sd35-v3-annotated-viewer.tar.gz contains a standalone HTML viewer, all 600 PNGs,
the completed annotations.json, and completed per-class reviews/*.csv. Extract
that archive, then open index.html. The viewer displays the packaged labels on
first use; edits in each person's browser are local until exported.

The completed labels are also supplied separately as sd35-v3-reviews.json and
reviews/*.csv. Use these completed files instead of the blank CSVs inside the
generation archives. Exclude annotation_status=uncertain from supervised training.

SHA256SUMS verifies the ten generation archives. SHA256SUMS-ANNOTATED verifies
the added viewer archive and completed JSON.
"@
[IO.File]::WriteAllText((Join-Path $OutputFolder 'README-ANNOTATED.txt'), $readme, $utf8)

$viewerArchive = Join-Path $OutputFolder 'sd35-v3-annotated-viewer.tar.gz'
& tar.exe -czf $viewerArchive -C $ViewerFolder index.html manifest.js reviews.js annotations.json README.md images reviews
if ($LASTEXITCODE -ne 0) { throw 'Viewer archive creation failed.' }
$hashLines = foreach ($name in 'sd35-v3-annotated-viewer.tar.gz', 'sd35-v3-reviews.json') {
    $hash = (Get-FileHash -LiteralPath (Join-Path $OutputFolder $name) -Algorithm SHA256).Hash.ToLowerInvariant()
    "$hash  $name"
}
[IO.File]::WriteAllLines((Join-Path $OutputFolder 'SHA256SUMS-ANNOTATED'), $hashLines, $utf8)
Write-Output "Packaged $($ordered.Count) labeled images: $($counts['correct']) correct, $($counts['incorrect']) incorrect, $($counts['uncertain']) uncertain."
Write-Output "Viewer archive: $viewerArchive"

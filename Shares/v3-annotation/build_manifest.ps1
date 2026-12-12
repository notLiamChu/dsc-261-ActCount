param(
    [string]$ArchiveFolder = 'C:\Users\Liam Chu\Desktop\sd35-numeracy-v3-share',
    [string]$OutputFolder = $PSScriptRoot
)

$ErrorActionPreference = 'Stop'
$rows = @(Get-ChildItem -LiteralPath (Join-Path $ArchiveFolder 'reviews') -Filter '*.csv' |
    ForEach-Object { Import-Csv -LiteralPath $_.FullName })
if ($rows.Count -ne 600) { throw "Expected 600 review rows, found $($rows.Count)" }

$ids = @{}
$samples = foreach ($row in $rows) {
    if ($ids.ContainsKey($row.id)) { throw "Duplicate ID: $($row.id)" }
    $ids[$row.id] = $true
    $image = Join-Path (Join-Path $OutputFolder 'images') ($row.image_path.Replace('/', [IO.Path]::DirectorySeparatorChar))
    if (-not (Test-Path -LiteralPath $image -PathType Leaf)) { throw "Missing image: $image" }
    [pscustomobject]@{
        id = $row.id
        image = 'images/' + $row.image_path
        object_class = $row.object_class
        target_count = [int]$row.target_count
        replicate = [int]$row.replicate
        seed = $row.seed
    }
}
$json = ConvertTo-Json -InputObject @($samples | Sort-Object {[int]$_.id}) -Depth 4 -Compress
[IO.File]::WriteAllText((Join-Path $OutputFolder 'manifest.js'), "window.V3_SAMPLES = $json;", [Text.UTF8Encoding]::new($false))
Write-Output "Built manifest for $($samples.Count) images."

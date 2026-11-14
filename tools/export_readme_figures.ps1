param(
    [Parameter(Mandatory=$true)][string]$ViewerHtml,
    [string]$OutputDir = "docs/figures"
)

$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.Drawing
$html = [IO.File]::ReadAllText((Resolve-Path -LiteralPath $ViewerHtml).Path)
$match = [regex]::Match($html, 'const data=(.*?);const grid=', [Text.RegularExpressions.RegexOptions]::Singleline)
if (-not $match.Success) { throw "Embedded viewer data was not found" }
$data = $match.Groups[1].Value | ConvertFrom-Json
if ($data.rows.Count -ne 5 -or $data.stages.Count -ne 6) { throw "Expected a five-row, six-stage viewer" }
New-Item -ItemType Directory -Force -Path $OutputDir | Out-Null

function Draw-DataImage([Drawing.Graphics]$graphics, [string]$uri, [Drawing.Rectangle]$target) {
    if (-not $uri.StartsWith('data:image/png;base64,')) { throw "Unexpected image data" }
    $bytes = [Convert]::FromBase64String($uri.Substring('data:image/png;base64,'.Length))
    $stream = [IO.MemoryStream]::new($bytes)
    try {
        $image = [Drawing.Image]::FromStream($stream)
        try { $graphics.DrawImage($image, $target) } finally { $image.Dispose() }
    } finally { $stream.Dispose() }
}

$tile = 140
$gap = 8
$left = 112
$top = 82
$width = $left + 7 * ($tile + $gap) + 8
$height = $top + 5 * ($tile + $gap) + 27
$white = [Drawing.Brushes]::White
$muted = [Drawing.Brushes]::LightGray
$titleFont = [Drawing.Font]::new('Arial', 17, [Drawing.FontStyle]::Bold)
$labelFont = [Drawing.Font]::new('Arial', 11, [Drawing.FontStyle]::Regular)

try {
    foreach ($k in @(3,48)) {
        $canvas = [Drawing.Bitmap]::new($width, $height)
        $graphics = [Drawing.Graphics]::FromImage($canvas)
        try {
            $graphics.Clear([Drawing.Color]::FromArgb(13,19,32))
            $graphics.InterpolationMode = [Drawing.Drawing2D.InterpolationMode]::NearestNeighbor
            $graphics.PixelOffsetMode = [Drawing.Drawing2D.PixelOffsetMode]::Half
            $variance = $data.cumulative_variance[($k / 3) - 1]
            $graphics.DrawString("Block 20 - cumulative PCA energy, PCs 1-$k", $titleFont, $white, 12, 9)
            $graphics.DrawString("$variance% reference variance; one shared color scale across stages and cutoffs", $labelFont, $muted, 13, 41)
            for ($column=0; $column -lt 7; $column++) {
                $label = if ($column -eq 6) { 'Final image' } else { "$($data.stages[$column])%" }
                $graphics.DrawString($label, $labelFont, $white, ($left + $column * ($tile + $gap)), 61)
            }
            for ($rowIndex=0; $rowIndex -lt 5; $rowIndex++) {
                $row = $data.rows[$rowIndex]
                $y = $top + $rowIndex * ($tile + $gap)
                $graphics.DrawString("ID $($row.id)", $labelFont, $white, 12, ($y + 5))
                $graphics.DrawString("sample $($rowIndex + 1)", $labelFont, $muted, 12, ($y + 26))
                for ($column=0; $column -lt 7; $column++) {
                    $x = $left + $column * ($tile + $gap)
                    $uri = if ($column -eq 6) { $row.final } else {
                        $stage = [string]$data.stages[$column]
                        $row.maps.$stage.("energy_$k")
                    }
                    Draw-DataImage $graphics $uri ([Drawing.Rectangle]::new($x,$y,$tile,$tile))
                }
            }
            $path = Join-Path $OutputDir "block20-cumulative-pc1-$k.png"
            $canvas.Save([IO.Path]::GetFullPath($path), [Drawing.Imaging.ImageFormat]::Png)
            Write-Output "$path ($([math]::Round((Get-Item $path).Length / 1KB)) KiB)"
        } finally { $graphics.Dispose(); $canvas.Dispose() }
    }
} finally {
    $titleFont.Dispose()
    $labelFont.Dispose()
}

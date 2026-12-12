param(
  [string]$SampleId = '0138'
)

$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Drawing
$root = Join-Path $PSScriptRoot 'heatmap-20-full'
$raw = Get-Content (Join-Path $root 'manifest.js') -Raw -Encoding UTF8
$manifest = ($raw -replace '^window\.HEATMAP_ANNOTATION_MANIFEST = ', '' -replace ';\s*$','') | ConvertFrom-Json
$card = $manifest.cards | Where-Object id -eq $SampleId | Select-Object -First 1
if (-not $card) { throw "Sample ID $SampleId is missing" }
$annotation = $manifest.default_annotations."$($card.id):$($card.stage)"
if (-not $annotation) { throw "Sample $SampleId has no embedded annotation" }
$imagePath = Join-Path $root $card.image
$outputPath = Join-Path $PSScriptRoot "annotation-viewer-$SampleId-slide.png"

function C([string]$hex) { return [System.Drawing.ColorTranslator]::FromHtml($hex) }
function Fill($g, [string]$hex, [int]$x, [int]$y, [int]$w, [int]$h) {
  $brush = [System.Drawing.SolidBrush]::new((C $hex))
  try { $g.FillRectangle($brush,$x,$y,$w,$h) } finally { $brush.Dispose() }
}
function Stroke($g, [string]$hex, [int]$x, [int]$y, [int]$w, [int]$h, [int]$width=1) {
  $pen = [System.Drawing.Pen]::new((C $hex),$width)
  try { $g.DrawRectangle($pen,$x,$y,$w,$h) } finally { $pen.Dispose() }
}
function Label($g, [string]$value, [int]$x, [int]$y, [int]$size, [string]$hex, [bool]$bold=$false) {
  $style = if ($bold) { [System.Drawing.FontStyle]::Bold } else { [System.Drawing.FontStyle]::Regular }
  $font = [System.Drawing.Font]::new('Segoe UI',$size,$style,[System.Drawing.GraphicsUnit]::Pixel)
  $brush = [System.Drawing.SolidBrush]::new((C $hex))
  try { $g.DrawString($value,$font,$brush,[float]$x,[float]$y) } finally { $font.Dispose(); $brush.Dispose() }
}
function Button($g, [string]$value, [int]$x, [int]$y, [int]$w, [int]$h, [bool]$selected=$false) {
  $bg = if ($selected) { '#166c75' } else { '#30435d' }
  $edge = if ($selected) { '#64d9d5' } else { '#5b7694' }
  Fill $g $bg $x $y $w $h
  Stroke $g $edge $x $y $w $h
  Label $g $value ($x+12) ($y+8) 19 '#edf4fc' $selected
}

$bitmap = [System.Drawing.Bitmap]::new(1600,900)
$graphics = [System.Drawing.Graphics]::FromImage($bitmap)
$source = [System.Drawing.Image]::FromFile($imagePath)
try {
  $graphics.SmoothingMode = [System.Drawing.Drawing2D.SmoothingMode]::AntiAlias
  $graphics.InterpolationMode = [System.Drawing.Drawing2D.InterpolationMode]::HighQualityBicubic
  $graphics.TextRenderingHint = [System.Drawing.Text.TextRenderingHint]::AntiAliasGridFit
  $graphics.Clear((C '#0b1320'))

  # A slide-sized reproduction of the local HTML annotation viewer.
  Fill $graphics '#101724' 55 45 1490 810
  Stroke $graphics '#3a4a61' 55 45 1490 810 2
  Fill $graphics '#1c2a3e' 56 46 1488 106
  Label $graphics 'Block 20: what can you count?' 86 65 32 '#e9eff7' $true
  Label $graphics 'PCs 1-48 cumulative energy  |  20% denoising  |  final image and requested count hidden' 87 112 17 '#bbcede'

  Fill $graphics '#182538' 89 184 680 620
  Stroke $graphics '#40546f' 89 184 680 620 2
  $mapX=139; $mapY=204; $mapSize=580
  $graphics.DrawImage($source,$mapX,$mapY,$mapSize,$mapSize)
  foreach ($point in $annotation.points) {
    $px = $mapX + (($point[0]+0.5)/48)*$mapSize
    $py = $mapY + (($point[1]+0.5)/48)*$mapSize
    $white = [System.Drawing.SolidBrush]::new((C '#ffffff'))
    $red = [System.Drawing.Pen]::new((C '#ff354b'),3)
    try {
      $graphics.FillEllipse($white,[float]($px-9),[float]($py-9),18,18)
      $graphics.DrawEllipse($red,[float]($px-9),[float]($py-9),18,18)
    } finally { $white.Dispose(); $red.Dispose() }
  }

  Fill $graphics '#1b2a3e' 800 184 655 620
  Stroke $graphics '#40546f' 800 184 655 620 2
  Label $graphics "Sample ID $($card.id)  |  Stage $($card.stage)%" 830 207 25 '#e9eff7' $true
  Label $graphics 'Card 1 of 540  |  537 counted' 830 248 16 '#d4e0ed' $true
  Label $graphics 'Show cards' 830 285 17 '#bbcede'
  Button $graphics 'All stages' 830 315 584 39
  Label $graphics 'Jump to sample ID (not card number)' 830 373 17 '#bbcede'
  Button $graphics $card.id 830 402 175 42
  Button $graphics 'Go' 1016 402 73 42
  Label $graphics "How many $($card.object_class) can you distinguish in this heatmap?" 830 472 20 '#e9eff7' $true
  for ($n=0; $n -le 9; $n++) {
    $bx = 830 + ($n % 10)*59
    Button $graphics ([string]$n) $bx 511 50 43 ($n -eq $annotation.apparent_count)
  }
  Label $graphics 'Confidence' 830 576 17 '#bbcede'
  Button $graphics $annotation.confidence 830 606 584 39
  Button $graphics 'Mark uncountable' 830 675 220 45
  Button $graphics 'Clear points' 1061 675 155 45
  Button $graphics 'Next' 1227 675 93 45
  Label $graphics 'White/red dots mark the centers of apparent objects.' 830 752 17 '#b7c8da'

  $bitmap.Save($outputPath,[System.Drawing.Imaging.ImageFormat]::Png)
} finally {
  $source.Dispose(); $graphics.Dispose(); $bitmap.Dispose()
}
Write-Output $outputPath

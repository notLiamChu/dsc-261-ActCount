param(
    [string]$InputCsv = (Join-Path $PSScriptRoot 'molmo2_all_folds_timecourse.csv'),
    [int]$Stage = 20,
    [switch]$Aligned
)

$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Drawing

function CountBin([int]$count) {
    if ($count -le 2) { return 0 }
    if ($count -ge 9) { return 7 }
    return $count - 2
}

function HeatColor([int]$value, [int]$maximum) {
    if ($value -eq 0) { return '#f5f8fc' }
    $t = [math]::Pow($value / $maximum, 0.72)
    $lo = @(235, 243, 252)
    $hi = @(13, 62, 141)
    $parts = for ($i = 0; $i -lt 3; $i++) { [int][math]::Round($lo[$i] * (1 - $t) + $hi[$i] * $t) }
    return ('#{0:X2}{1:X2}{2:X2}' -f $parts[0], $parts[1], $parts[2])
}

function GdiColor([string]$hex) { return [System.Drawing.ColorTranslator]::FromHtml($hex) }

function DrawText($graphics, [string]$value, [single]$x, [single]$y,
                  [int]$size, [string]$color, [string]$alignment = 'center',
                  [bool]$bold = $false) {
    $style = if ($bold) { [System.Drawing.FontStyle]::Bold } else { [System.Drawing.FontStyle]::Regular }
    $font = [System.Drawing.Font]::new('Georgia', $size, $style, [System.Drawing.GraphicsUnit]::Pixel)
    $brush = [System.Drawing.SolidBrush]::new((GdiColor $color))
    try {
        $bounds = $graphics.MeasureString($value, $font)
        if ($alignment -eq 'center') { $x -= $bounds.Width / 2 }
        if ($alignment -eq 'right') { $x -= $bounds.Width }
        $graphics.DrawString($value, $font, $brush, $x, $y)
    } finally { $font.Dispose(); $brush.Dispose() }
}

$rows = @(Import-Csv -LiteralPath $InputCsv | Where-Object { [int]$_.timestep_pct -eq $Stage })
$expected = 540
$suffix = ''
if ($Aligned) {
    $alignedPath = Join-Path $PSScriptRoot '..\v3-density-count\aligned_eval_ids.csv'
    $alignedRows = @(Import-Csv -LiteralPath $alignedPath)
    $alignedById = @{}
    foreach ($item in $alignedRows) {
        if ($alignedById.ContainsKey($item.id)) { throw "Duplicate aligned ID: $($item.id)" }
        $alignedById[$item.id] = $item.fold
    }
    if ($alignedRows.Count -ne 487) { throw "Expected 487 aligned IDs; got $($alignedRows.Count)" }
    $rows = @($rows | Where-Object { $alignedById.ContainsKey($_.sample_id) })
    foreach ($item in $rows) {
        if ($alignedById[$item.sample_id] -ne $item.fold) { throw "Fold mismatch: $($item.sample_id)" }
    }
    $expected = 487
    $suffix = '-aligned'
}
$seen = @{}
$matrix = [int[,]]::new(8, 9)
$exact = 0
$unparsed = 0
foreach ($row in $rows) {
    if ($seen.ContainsKey($row.sample_id)) { throw "Duplicate sample at $Stage%: $($row.sample_id)" }
    $seen[$row.sample_id] = $true
    $actual = [int]$row.human_final_count
    $r = CountBin $actual
    if ($row.molmo_predicted_count -eq '') {
        $c = 8
        $unparsed++
    } else {
        $predicted = [int]$row.molmo_predicted_count
        $c = CountBin $predicted
        if ($predicted -eq $actual) { $exact++ }
    }
    $matrix[$r, $c]++
}
if ($rows.Count -ne $expected -or $seen.Count -ne $expected) {
    throw "Expected $expected distinct samples at $Stage%; got $($rows.Count)"
}
if ($Stage -eq 20 -and $Aligned -and ($exact -ne 414 -or $unparsed -ne 2)) {
    throw "Unexpected aligned 20% scores: exact=$exact unparsed=$unparsed"
}
if ($Stage -eq 20 -and !$Aligned -and ($exact -ne 417 -or $unparsed -ne 4)) {
    throw "Unexpected 20% scores: exact=$exact unparsed=$unparsed"
}
$total = 0; $maximum = 0
for ($r = 0; $r -lt 8; $r++) {
    for ($c = 0; $c -lt 9; $c++) {
        $total += $matrix[$r, $c]
        $value = $matrix[$r,$c]
        $maximum = [math]::Max($maximum, $value)
    }
}
if ($total -ne $expected) { throw "Confusion matrix sums to $total, expected $expected" }

$le = [char]0x2264
$ge = [char]0x2265
$rowLabels = @("${le}2", '3', '4', '5', '6', '7', '8', "${ge}9")
$columnLabels = @("${le}2", '3', '4', '5', '6', '7', '8', "${ge}9", 'No count')
$width = 1300; $height = 1050
$left = 260; $top = 170; $cellW = 95; $cellH = 84
$centerX = $left + 9 * $cellW / 2
$rate = 100 * $exact / $rows.Count
$title = 'Molmo2-4B'
$subtitle = ('exact {0:0.0}%' -f $rate)

$svg = [System.Collections.Generic.List[string]]::new()
$svg.Add("<svg xmlns=`"http://www.w3.org/2000/svg`" width=`"$width`" height=`"$height`" viewBox=`"0 0 $width $height`" role=`"img`" aria-label=`"Molmo count confusion matrix at $Stage percent`">")
$svg.Add('<rect width="100%" height="100%" fill="#ffffff"/>')
$svg.Add("<text x=`"$centerX`" y=`"58`" text-anchor=`"middle`" font-family=`"Georgia,serif`" font-size=`"40`">$title</text>")
$svg.Add("<text x=`"$centerX`" y=`"104`" text-anchor=`"middle`" font-family=`"Georgia,serif`" font-size=`"35`">$subtitle</text>")
for ($r = 0; $r -lt 8; $r++) {
    $y = $top + $r * $cellH
    $labelY = $y + $cellH / 2 + 9
    $svg.Add("<text x=`"225`" y=`"$labelY`" text-anchor=`"end`" font-family=`"Georgia,serif`" font-size=`"26`" fill=`"#27313c`">$($rowLabels[$r])</text>")
    for ($c = 0; $c -lt 9; $c++) {
        $x = $left + $c * $cellW
        $value = $matrix[$r, $c]
        $fill = HeatColor $value $maximum
        $svg.Add("<rect x=`"$x`" y=`"$y`" width=`"$cellW`" height=`"$cellH`" fill=`"$fill`" stroke=`"#ffffff`" stroke-width=`"1`"/>")
        if ($value -gt 0) {
            $ink = if ($value / $maximum -ge 0.34) { '#ffffff' } else { '#15283f' }
            $cx = $x + $cellW / 2; $cy = $y + $cellH / 2 + 9
            $svg.Add("<text x=`"$cx`" y=`"$cy`" text-anchor=`"middle`" font-family=`"Georgia,serif`" font-size=`"26`" fill=`"$ink`">$value</text>")
        }
    }
}
for ($c = 0; $c -lt 9; $c++) {
    $cx = $left + $c * $cellW + $cellW / 2
    $svg.Add("<text x=`"$cx`" y=`"872`" text-anchor=`"middle`" font-family=`"Georgia,serif`" font-size=`"24`" fill=`"#27313c`">$($columnLabels[$c])</text>")
}
$svg.Add("<text x=`"$centerX`" y=`"965`" text-anchor=`"middle`" font-family=`"Georgia,serif`" font-size=`"32`" fill=`"#172638`">Predicted at $Stage%</text>")
$svg.Add('<text transform="translate(74 506) rotate(-90)" text-anchor="middle" font-family="Georgia,serif" font-size="32" fill="#172638">Generated (human count)</text>')
$svg.Add('</svg>')
$svgPath = Join-Path $PSScriptRoot "molmo-confusion-$Stage`pct$suffix.svg"
[System.IO.File]::WriteAllLines($svgPath, $svg, [System.Text.UTF8Encoding]::new($false))

$bitmap = [System.Drawing.Bitmap]::new($width, $height)
$g = [System.Drawing.Graphics]::FromImage($bitmap)
try {
    $g.SmoothingMode = [System.Drawing.Drawing2D.SmoothingMode]::AntiAlias
    $g.TextRenderingHint = [System.Drawing.Text.TextRenderingHint]::AntiAliasGridFit
    $g.Clear([System.Drawing.Color]::White)
    DrawText $g $title $centerX 18 40 '#172638'
    DrawText $g $subtitle $centerX 65 35 '#172638'
    for ($r = 0; $r -lt 8; $r++) {
        $y = $top + $r * $cellH
        DrawText $g $rowLabels[$r] 225 ($y + 25) 26 '#27313c' 'right'
        for ($c = 0; $c -lt 9; $c++) {
            $x = $left + $c * $cellW
            $value = $matrix[$r, $c]
            $brush = [System.Drawing.SolidBrush]::new((GdiColor (HeatColor $value $maximum)))
            try { $g.FillRectangle($brush, $x, $y, $cellW - 1, $cellH - 1) }
            finally { $brush.Dispose() }
            if ($value -gt 0) {
                $ink = if ($value / $maximum -ge 0.34) { '#ffffff' } else { '#15283f' }
                DrawText $g "$value" ($x + $cellW / 2) ($y + 25) 26 $ink
            }
        }
    }
    for ($c = 0; $c -lt 9; $c++) {
        DrawText $g $columnLabels[$c] ($left + $c * $cellW + $cellW / 2) 848 23 '#27313c'
    }
    DrawText $g "Predicted at $Stage%" $centerX 920 32 '#172638'
    $state = $g.Save()
    try {
        $g.TranslateTransform(34, 506)
        $g.RotateTransform(-90)
        DrawText $g 'Generated (human count)' 0 0 32 '#172638'
    } finally { $g.Restore($state) }
    $pngPath = Join-Path $PSScriptRoot "molmo-confusion-$Stage`pct$suffix.png"
    $bitmap.Save($pngPath, [System.Drawing.Imaging.ImageFormat]::Png)
} finally { $g.Dispose(); $bitmap.Dispose() }

Write-Output "Stage $Stage%: exact=$exact/$expected ($subtitle); unparsed=$unparsed; matrix total=$total"
Write-Output $svgPath
Write-Output $pngPath

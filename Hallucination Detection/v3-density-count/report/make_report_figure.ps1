param(
    [string]$MetricsCsv = (Join-Path $PSScriptRoot '..\figures\performance_summary.csv'),
    [string]$OutputPng = (Join-Path $PSScriptRoot 'fig_20pct_count_exact.png')
)

$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Drawing
$rows = @(Import-Csv -LiteralPath $MetricsCsv)
$models = @(
    @{ Key = 'direct-cnn'; Label = 'Direct CNN'; Color = '#4569B4' },
    @{ Key = 'point-unet'; Label = 'Point U-Net'; Color = '#178A99' },
    @{ Key = 'human-heatmap'; Label = 'Human count'; Color = '#25865F' },
    @{ Key = 'target-only'; Label = 'Target-only'; Color = '#8E98A8' }
)

function Brush([string]$hex) {
    return [System.Drawing.SolidBrush]::new([System.Drawing.ColorTranslator]::FromHtml($hex))
}

$bitmap = [System.Drawing.Bitmap]::new(1600, 1030)
$graphics = [System.Drawing.Graphics]::FromImage($bitmap)
$graphics.SmoothingMode = [System.Drawing.Drawing2D.SmoothingMode]::AntiAlias
$graphics.TextRenderingHint = [System.Drawing.Text.TextRenderingHint]::AntiAliasGridFit
$graphics.Clear([System.Drawing.Color]::White)
$titleFont = [System.Drawing.Font]::new('Arial', 31, [System.Drawing.FontStyle]::Bold)
$panelFont = [System.Drawing.Font]::new('Arial', 25, [System.Drawing.FontStyle]::Bold)
$labelFont = [System.Drawing.Font]::new('Arial', 23)
$valueFont = [System.Drawing.Font]::new('Arial', 22, [System.Drawing.FontStyle]::Bold)
$tickFont = [System.Drawing.Font]::new('Arial', 18)
$ink = Brush '#192638'
$muted = Brush '#536174'
$gridPen = [System.Drawing.Pen]::new([System.Drawing.ColorTranslator]::FromHtml('#E3E8ED'), 2)
$dividerPen = [System.Drawing.Pen]::new([System.Drawing.ColorTranslator]::FromHtml('#CCD5DE'), 2)

try {
    $graphics.DrawString('Exact final-image count from the 20% heatmap', $titleFont, $ink, 48, 26)
    $graphics.DrawString('Count prediction rounded to the nearest integer', $labelFont, $muted, 50, 89)
    $plotX = 370
    $plotW = 960
    foreach ($panel in @(
        @{ Split = 'CV'; Heading = 'Development CV (n = 347)'; Top = 156 },
        @{ Split = 'Test'; Heading = 'Held-out test (n = 89)'; Top = 564 }
    )) {
        $top = [int]$panel.Top
        $graphics.DrawString($panel.Heading, $panelFont, $ink, 52, $top)
        $gridTop = $top + 82
        $gridBottom = $top + 343
        foreach ($tick in @(0, 25, 50, 75, 100)) {
            $x = $plotX + [int]($plotW * $tick / 100)
            $graphics.DrawLine($gridPen, $x, $gridTop, $x, $gridBottom)
            $graphics.DrawString("$tick%", $tickFont, $muted, $x - 24, $gridBottom + 8)
        }
        for ($i = 0; $i -lt $models.Count; $i++) {
            $model = $models[$i]
            $match = @($rows | Where-Object { $_.split -eq $panel.Split -and $_.model -eq $model.Key })
            if ($match.Count -ne 1) { throw "Expected one row for $($panel.Split)/$($model.Key)" }
            $value = [double]::Parse($match[0].final_exact, [Globalization.CultureInfo]::InvariantCulture)
            $y = $gridTop + 12 + $i * 61
            $graphics.DrawString($model.Label, $labelFont, $ink, 55, $y + 1)
            $barBrush = Brush $model.Color
            try { $graphics.FillRectangle($barBrush, $plotX, $y + 4, [int]($plotW * $value), 36) }
            finally { $barBrush.Dispose() }
            $graphics.DrawString(('{0:0.0}%' -f (100 * $value)), $valueFont, $ink,
                [Math]::Min($plotX + [int]($plotW * $value) + 13, 1405), $y + 2)
        }
        if ($panel.Split -eq 'CV') { $graphics.DrawLine($dividerPen, 50, 548, 1538, 548) }
    }
    $graphics.DrawString('Human = manual count; target-only = requested count (no image input).',
        $tickFont, $muted, 52, 976)
    $parent = Split-Path -Parent $OutputPng
    New-Item -ItemType Directory -Path $parent -Force | Out-Null
    $bitmap.Save($OutputPng, [System.Drawing.Imaging.ImageFormat]::Png)
    Write-Output "Saved $OutputPng"
}
finally {
    $gridPen.Dispose(); $dividerPen.Dispose(); $ink.Dispose(); $muted.Dispose()
    $titleFont.Dispose(); $panelFont.Dispose(); $labelFont.Dispose(); $valueFont.Dispose(); $tickFont.Dispose()
    $graphics.Dispose(); $bitmap.Dispose()
}

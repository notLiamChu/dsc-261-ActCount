$ErrorActionPreference = 'Stop'
$culture = [System.Globalization.CultureInfo]::InvariantCulture
Add-Type -AssemblyName System.Drawing

function N([double]$value) { return $value.ToString('0.0',$culture) }
function Color([string]$hex) { return [System.Drawing.ColorTranslator]::FromHtml($hex) }
function Rect($g,[string]$hex,[double]$x,[double]$y,[double]$w,[double]$h) {
  $b=[System.Drawing.SolidBrush]::new((Color $hex))
  try { $g.FillRectangle($b,[float]$x,[float]$y,[float]$w,[float]$h) } finally { $b.Dispose() }
}
function Line($g,[string]$hex,[double]$x1,[double]$y1,[double]$x2,[double]$y2,[int]$width=1) {
  $p=[System.Drawing.Pen]::new((Color $hex),$width)
  try { $g.DrawLine($p,[float]$x1,[float]$y1,[float]$x2,[float]$y2) } finally { $p.Dispose() }
}
function Text($g,[string]$value,[double]$x,[double]$y,[int]$size,[string]$hex,[bool]$bold=$false,[bool]$right=$false) {
  $style=if($bold){[System.Drawing.FontStyle]::Bold}else{[System.Drawing.FontStyle]::Regular}
  $f=[System.Drawing.Font]::new('Segoe UI',$size,$style,[System.Drawing.GraphicsUnit]::Pixel)
  $b=[System.Drawing.SolidBrush]::new((Color $hex))
  try {
    $px=if($right){$x-$g.MeasureString($value,$f).Width}else{$x}
    $g.DrawString($value,$f,$b,[float]$px,[float]$y)
  } finally { $f.Dispose(); $b.Dispose() }
}

$root = Resolve-Path (Join-Path $PSScriptRoot '..\..')
$aligned = @(Import-Csv (Join-Path $root 'v3-density-count\aligned_eval_ids.csv'))
$molmo = @(Import-Csv (Join-Path $root 'v3-vlm-timecourse\molmo2_all_folds_timecourse.csv') | Where-Object { $_.timestep_pct -eq '20' })
$annotations = (Get-Content (Join-Path $root 'v3-density-count\input\annotations.json') -Raw | ConvertFrom-Json).annotations
$molmoById = @{}; foreach ($row in $molmo) {
  if ($molmoById.ContainsKey($row.sample_id)) { throw "Duplicate Molmo ID: $($row.sample_id)" }
  $molmoById[$row.sample_id] = $row
}
$annotationById = @{}; foreach ($row in $annotations) { if ($row.stage -eq 20) { $annotationById[$row.id] = $row } }
if ($molmo.Count -ne 540 -or $aligned.Count -ne 487 -or $molmoById.Count -ne 540) {
  throw 'Unexpected all-fold Molmo or aligned-baseline coverage'
}
$humanHits = 0; $molmoHits = 0; $targetHits = 0
foreach ($row in $aligned) {
  $id = $row.id
  if (!$molmoById.ContainsKey($id) -or !$annotationById.ContainsKey($id) -or $annotationById[$id].uncountable) {
    throw "Missing or uncountable heatmap for aligned ID $id"
  }
  if ($molmoById[$id].fold -ne $row.fold) { throw "Fold mismatch for $id" }
  $final = [int]$row.human_final_count
  if ($annotationById[$id].apparent_count -eq $final) { $humanHits++ }
  if ($molmoById[$id].molmo_predicted_count -ne '' -and [int]$molmoById[$id].molmo_predicted_count -eq $final) { $molmoHits++ }
  if ([int]$row.requested_count -eq $final) { $targetHits++ }
}
if ($humanHits -ne 475 -or $molmoHits -ne 414 -or $targetHits -ne 299) {
  throw "Unexpected scores: human=$humanHits Molmo=$molmoHits target=$targetHits"
}
$sets = @(
  @{key='test'; n=$aligned.Count; rows=@(
    @('Human annotated',$humanHits,'#f7c36b'),
    @('Molmo2-4B',$molmoHits,'#43c6ae'),
    @('Guessing target',$targetHits,'#93a5b9')
  )}
)

foreach ($set in $sets) {
  $svg = [System.Collections.Generic.List[string]]::new()
  $svg.Add('<svg xmlns="http://www.w3.org/2000/svg" width="1600" height="700" viewBox="0 0 1600 700" role="img" aria-label="Exact final-image count comparison">')
  $svg.Add('<rect width="1600" height="700" fill="#ffffff"/>')
  $svg.Add('<rect x="55" y="30" width="1490" height="640" rx="16" fill="#ffffff" stroke="#dbe2e8" stroke-width="2"/>')
  $svg.Add('<text x="105" y="106" fill="#172638" font-family="Segoe UI,Arial,sans-serif" font-size="45" font-weight="750">Exact final-image count</text>')
  $svg.Add('<text x="105" y="150" fill="#5d6b7a" font-family="Segoe UI,Arial,sans-serif" font-size="23">20% PCA heatmaps</text>')
  for ($tick=0; $tick -le 4; $tick++) {
    $x=440+$tick*213
    $svg.Add(('<line x1="{0}" y1="205" x2="{0}" y2="580" stroke="#dbe2e8" stroke-width="1"/><text x="{0}" y="625" fill="#66778a" text-anchor="middle" font-family="Segoe UI,Arial,sans-serif" font-size="19">{1}%</text>' -f $x,($tick*25)))
  }
  for ($i=0; $i -lt $set.rows.Count; $i++) {
    $row=$set.rows[$i]; $label=$row[0]; $hits=[int]$row[1]; $color=$row[2]
    $p=$hits/$set.n; $y=245+$i*110; $width=852*$p
    $svg.Add(('<text x="104" y="{0}" fill="#172638" font-family="Segoe UI,Arial,sans-serif" font-size="25" font-weight="650">{1}</text>' -f ($y+30),$label))
    $svg.Add(('<rect x="440" y="{0}" width="852" height="42" rx="6" fill="#edf2f7"/>' -f $y))
    $svg.Add(('<rect x="440" y="{0}" width="{1}" height="42" rx="6" fill="{2}"/>' -f $y,(N $width),$color))
    $svg.Add(('<text x="1480" y="{0}" text-anchor="end" fill="#172638" font-family="Segoe UI,Arial,sans-serif" font-size="30" font-weight="750">{1}%</text>' -f ($y+33),(N (100*$p))))
  }
  $svg.Add('</svg>')
  $path=Join-Path $PSScriptRoot "exact-final-count-$($set.key).svg"
  [System.IO.File]::WriteAllLines($path,$svg,[System.Text.UTF8Encoding]::new($false))
  Write-Output $path

  $bitmap=[System.Drawing.Bitmap]::new(1600,700)
  $g=[System.Drawing.Graphics]::FromImage($bitmap)
  try {
    $g.SmoothingMode=[System.Drawing.Drawing2D.SmoothingMode]::AntiAlias
    $g.TextRenderingHint=[System.Drawing.Text.TextRenderingHint]::AntiAliasGridFit
    $g.Clear((Color '#ffffff'))
    Line $g '#dbe2e8' 55 30 1545 30 2
    Line $g '#dbe2e8' 55 670 1545 670 2
    Line $g '#dbe2e8' 55 30 55 670 2
    Line $g '#dbe2e8' 1545 30 1545 670 2
    Text $g 'Exact final-image count' 105 60 45 '#172638' $true
    Text $g '20% PCA heatmaps' 105 124 23 '#5d6b7a'
    for ($tick=0; $tick -le 4; $tick++) {
      $x=440+$tick*213
      Line $g '#dbe2e8' $x 205 $x 580
      $tickLabel="$(($tick*25))%"
      $f=[System.Drawing.Font]::new('Segoe UI',19,[System.Drawing.FontStyle]::Regular,[System.Drawing.GraphicsUnit]::Pixel)
      try { $tickX=$x-$g.MeasureString($tickLabel,$f).Width/2 } finally { $f.Dispose() }
      Text $g $tickLabel $tickX 599 19 '#66778a'
    }
    for ($i=0; $i -lt $set.rows.Count; $i++) {
      $row=$set.rows[$i]; $label=$row[0]; $hits=[int]$row[1]; $barColor=$row[2]
      $p=$hits/$set.n; $y=245+$i*110; $barWidth=852*$p
      Text $g $label 104 ($y+2) 25 '#172638' $true
      Rect $g '#edf2f7' 440 $y 852 42
      Rect $g $barColor 440 $y $barWidth 42
      Text $g "$(N (100*$p))%" 1480 ($y+1) 30 '#172638' $true $true
    }
    $png=Join-Path $PSScriptRoot "exact-final-count-$($set.key).png"
    $bitmap.Save($png,[System.Drawing.Imaging.ImageFormat]::Png)
    Write-Output $png
  } finally { $g.Dispose(); $bitmap.Dispose() }
}

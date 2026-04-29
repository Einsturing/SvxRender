param(
    [Parameter(Mandatory = $true)]
    [string]$MagicPath,

    [Parameter(Mandatory = $true)]
    [string]$RtPath,

    [Parameter(Mandatory = $false)]
    [string]$OutDir = ".\docs\visual-baseline\results\latest",

    [Parameter(Mandatory = $false)]
    [ValidateRange(8, 256)]
    [int]$HistogramBins = 32
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

function Get-Luminance {
    param([byte]$R, [byte]$G, [byte]$B)
    return (0.2126 * $R + 0.7152 * $G + 0.0722 * $B) / 255.0
}

function Get-SobelStats {
    param(
        [double[]]$Luma,
        [int]$Width,
        [int]$Height
    )

    if ($Width -lt 3 -or $Height -lt 3) {
        return @{
            Mean = 0.0
            Std = 0.0
            Magnitudes = @()
        }
    }

    $magnitudes = New-Object System.Collections.Generic.List[double]

    for ($y = 1; $y -lt ($Height - 1); $y++) {
        for ($x = 1; $x -lt ($Width - 1); $x++) {
            $i00 = ($y - 1) * $Width + ($x - 1)
            $i01 = ($y - 1) * $Width + ($x)
            $i02 = ($y - 1) * $Width + ($x + 1)
            $i10 = ($y) * $Width + ($x - 1)
            $i12 = ($y) * $Width + ($x + 1)
            $i20 = ($y + 1) * $Width + ($x - 1)
            $i21 = ($y + 1) * $Width + ($x)
            $i22 = ($y + 1) * $Width + ($x + 1)

            $gx =
                (-1.0 * $Luma[$i00]) + (1.0 * $Luma[$i02]) +
                (-2.0 * $Luma[$i10]) + (2.0 * $Luma[$i12]) +
                (-1.0 * $Luma[$i20]) + (1.0 * $Luma[$i22])
            $gy =
                (-1.0 * $Luma[$i00]) + (-2.0 * $Luma[$i01]) + (-1.0 * $Luma[$i02]) +
                (1.0 * $Luma[$i20]) + (2.0 * $Luma[$i21]) + (1.0 * $Luma[$i22])

            $mag = [Math]::Sqrt($gx * $gx + $gy * $gy)
            $magnitudes.Add($mag)
        }
    }

    $count = [double]$magnitudes.Count
    if ($count -le 0) {
        return @{
            Mean = 0.0
            Std = 0.0
            Magnitudes = @()
        }
    }

    $sum = 0.0
    foreach ($v in $magnitudes) {
        $sum += $v
    }
    $mean = $sum / $count

    $var = 0.0
    foreach ($v in $magnitudes) {
        $d = $v - $mean
        $var += $d * $d
    }
    $std = [Math]::Sqrt($var / $count)

    return @{
        Mean = $mean
        Std = $std
        Magnitudes = $magnitudes
    }
}

Add-Type -AssemblyName System.Drawing

$magicFull = (Resolve-Path $MagicPath).Path
$rtFull = (Resolve-Path $RtPath).Path

$magic = [System.Drawing.Bitmap]::FromFile($magicFull)
$rt = [System.Drawing.Bitmap]::FromFile($rtFull)

try {
    if ($magic.Width -ne $rt.Width -or $magic.Height -ne $rt.Height) {
        throw ("Image dimensions mismatch: magic={0}x{1} rt={2}x{3}" -f $magic.Width, $magic.Height, $rt.Width, $rt.Height)
    }

    $width = $magic.Width
    $height = $magic.Height
    $pixelCount = [double]($width * $height)

    $histMagic = New-Object int[] $HistogramBins
    $histRt = New-Object int[] $HistogramBins

    $lumaMagic = New-Object double[] ($width * $height)
    $lumaRt = New-Object double[] ($width * $height)

    $mseAccum = 0.0
    $mseAccumR = 0.0
    $mseAccumG = 0.0
    $mseAccumB = 0.0

    for ($y = 0; $y -lt $height; $y++) {
        for ($x = 0; $x -lt $width; $x++) {
            $pA = $magic.GetPixel($x, $y)
            $pB = $rt.GetPixel($x, $y)

            $ra = $pA.R / 255.0
            $ga = $pA.G / 255.0
            $ba = $pA.B / 255.0
            $rb = $pB.R / 255.0
            $gb = $pB.G / 255.0
            $bb = $pB.B / 255.0

            $dr = $ra - $rb
            $dg = $ga - $gb
            $db = $ba - $bb

            $mseAccumR += $dr * $dr
            $mseAccumG += $dg * $dg
            $mseAccumB += $db * $db
            $mseAccum += ($dr * $dr + $dg * $dg + $db * $db) / 3.0

            $la = Get-Luminance -R $pA.R -G $pA.G -B $pA.B
            $lb = Get-Luminance -R $pB.R -G $pB.G -B $pB.B
            $idx = $y * $width + $x
            $lumaMagic[$idx] = $la
            $lumaRt[$idx] = $lb

            $binA = [Math]::Min($HistogramBins - 1, [int]([Math]::Floor($la * $HistogramBins)))
            $binB = [Math]::Min($HistogramBins - 1, [int]([Math]::Floor($lb * $HistogramBins)))
            $histMagic[$binA]++
            $histRt[$binB]++
        }
    }

    $mseRgb = $mseAccum / $pixelCount
    $mseR = $mseAccumR / $pixelCount
    $mseG = $mseAccumG / $pixelCount
    $mseB = $mseAccumB / $pixelCount
    $rmse = [Math]::Sqrt($mseRgb)
    $psnr = if ($mseRgb -gt 0.0) { 10.0 * [Math]::Log10(1.0 / $mseRgb) } else { 99.0 }

    $edgeMagic = Get-SobelStats -Luma $lumaMagic -Width $width -Height $height
    $edgeRt = Get-SobelStats -Luma $lumaRt -Width $width -Height $height

    $edgeMseAccum = 0.0
    $edgeCount = [Math]::Min($edgeMagic.Magnitudes.Count, $edgeRt.Magnitudes.Count)
    for ($i = 0; $i -lt $edgeCount; $i++) {
        $d = $edgeMagic.Magnitudes[$i] - $edgeRt.Magnitudes[$i]
        $edgeMseAccum += $d * $d
    }
    $edgeMse = if ($edgeCount -gt 0) { $edgeMseAccum / [double]$edgeCount } else { 0.0 }

    $edgeRatio = if ($edgeMagic.Mean -gt 1e-8) {
        $edgeRt.Mean / $edgeMagic.Mean
    } else {
        0.0
    }

    New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
    $outFull = (Resolve-Path $OutDir).Path

    $result = [ordered]@{
        timestamp = (Get-Date).ToString("s")
        magic_path = $magicFull
        rt_path = $rtFull
        width = $width
        height = $height
        histogram_bins = $HistogramBins
        mse_rgb = $mseRgb
        mse_r = $mseR
        mse_g = $mseG
        mse_b = $mseB
        rmse_rgb = $rmse
        psnr_db = $psnr
        edge_mean_magic = $edgeMagic.Mean
        edge_std_magic = $edgeMagic.Std
        edge_mean_rt = $edgeRt.Mean
        edge_std_rt = $edgeRt.Std
        edge_mean_ratio_rt_over_magic = $edgeRatio
        edge_mse = $edgeMse
    }

    $jsonPath = Join-Path $outFull "metrics.json"
    $txtPath = Join-Path $outFull "metrics.txt"
    $histPath = Join-Path $outFull "histogram.csv"

    $result | ConvertTo-Json -Depth 4 | Set-Content -Encoding UTF8 $jsonPath

    $lines = @()
    $lines += "Visual Baseline Metrics"
    $lines += "timestamp: $($result.timestamp)"
    $lines += "magic: $($result.magic_path)"
    $lines += "rt: $($result.rt_path)"
    $lines += "resolution: $($width)x$($height)"
    $lines += ""
    $lines += ("mse_rgb: {0:N8}" -f $result.mse_rgb)
    $lines += ("rmse_rgb: {0:N8}" -f $result.rmse_rgb)
    $lines += ("psnr_db: {0:N4}" -f $result.psnr_db)
    $lines += ("mse_r/g/b: {0:N8} / {1:N8} / {2:N8}" -f $result.mse_r, $result.mse_g, $result.mse_b)
    $lines += ("edge_mean_magic: {0:N8}" -f $result.edge_mean_magic)
    $lines += ("edge_mean_rt: {0:N8}" -f $result.edge_mean_rt)
    $lines += ("edge_ratio_rt_over_magic: {0:N8}" -f $result.edge_mean_ratio_rt_over_magic)
    $lines += ("edge_mse: {0:N8}" -f $result.edge_mse)
    $lines | Set-Content -Encoding UTF8 $txtPath

    $histLines = @("bin,magic_count,rt_count")
    for ($i = 0; $i -lt $HistogramBins; $i++) {
        $histLines += "$i,$($histMagic[$i]),$($histRt[$i])"
    }
    $histLines | Set-Content -Encoding UTF8 $histPath

    Write-Host "Comparison done."
    Write-Host ("mse_rgb: {0:N8}, psnr_db: {1:N4}, edge_ratio_rt_over_magic: {2:N6}" -f $result.mse_rgb, $result.psnr_db, $result.edge_mean_ratio_rt_over_magic)
    Write-Host "Saved:"
    Write-Host "  $jsonPath"
    Write-Host "  $txtPath"
    Write-Host "  $histPath"
}
finally {
    if ($null -ne $magic) { $magic.Dispose() }
    if ($null -ne $rt) { $rt.Dispose() }
}

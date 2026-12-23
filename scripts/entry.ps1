param(
    [Parameter(Position = 0, ValueFromRemainingArguments = $true)][string[]]$Inputs
)

# 四个入口的统一实现（由同目录 .bat 用环境变量 ZERODCE_ENTRY 指定）：
#   original → Zero 原版（不加任何改进）
#   edge     → 仅边缘增强版（论文 4.9~4.12 的 Sobel 边缘损失，无马赛克预处理）
#   mosaic   → 去马赛克最终版（统一近黑门控 Y<8：tile8 + 增益>8× + Y<8 块用近黑限增益；不含边缘损失）
#   mfnr     → 多帧融合 + 去马赛克最终版（同一场景连拍帧对齐→线性域平均→同一条最终版管线）
$Entry = "$($env:ZERODCE_ENTRY)".Trim().ToLower()
if ($Entry -notin @('original', 'edge', 'mosaic', 'mfnr')) { $Entry = 'mosaic' }

$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Windows.Forms | Out-Null

$repro = Split-Path -Parent $PSScriptRoot
if (-not (Test-Path (Join-Path $repro 'enhance.py'))) {
    $repro = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
}
$py  = Join-Path $repro '.venv\Scripts\python.exe'
$enh = Join-Path $repro 'enhance.py'

$cfg = switch ($Entry) {
    'original' { @{ Title = 'Zero 原版（不加任何改进）'; DirName = 'Zero原版结果'; Args = @('-m', 'sice') } }
    'edge'     { @{ Title = '仅边缘增强版（Sobel 边缘损失）'; DirName = '边缘增强结果'; Args = @('-m', 'edge') } }
    'mosaic'   { @{ Title = '去马赛克最终版（统一近黑门控 Y<8）'; DirName = '去马赛克最终版结果'; Args = @('--preprocess', 'auto') } }
    'mfnr'     { @{ Title = '多帧融合 + 去马赛克最终版（选同一场景的连拍帧）'; DirName = '多帧融合结果'; Args = @('--preprocess', 'auto') } }
}
$extPat = if ($Entry -eq 'mfnr') { '^\.(jpg|jpeg|png|bmp|tif|tiff|webp|dng)$' } else { '^\.(jpg|jpeg|png|bmp|tif|tiff|webp)$' }

function Collect-Files($paths) {
    $out = @()
    foreach ($p in $paths) {
        if (Test-Path -LiteralPath $p -PathType Container) {
            $out += Get-ChildItem -LiteralPath $p -Recurse -File |
                    Where-Object { $_.Extension -match $extPat } |
                    Where-Object { $_.BaseName -notmatch '(_enhanced16|_enhanced|_compare)$' } |
                    Where-Object { $_.DirectoryName -notmatch '(结果$|\\enhanced$)' } |
                    ForEach-Object { $_.FullName }
        } elseif (Test-Path -LiteralPath $p) {
            $out += (Resolve-Path -LiteralPath $p).Path
        }
    }
    return $out
}

if ($Inputs -and $Inputs.Count -gt 0) {
    $files = Collect-Files $Inputs
} else {
    $dlg = New-Object System.Windows.Forms.OpenFileDialog
    $dlg.Title = "选择照片：$($cfg.Title)（按住 Ctrl 可多选）"
    $dlg.Filter = if ($Entry -eq 'mfnr') { '连拍帧（推荐 PNG/DNG 无损）|*.png;*.jpg;*.jpeg;*.bmp;*.tif;*.tiff;*.dng|所有文件|*.*' } else { '图片文件|*.jpg;*.jpeg;*.png;*.bmp;*.tif;*.tiff;*.webp|所有文件|*.*' }
    $dlg.Multiselect = $true
    if ($dlg.ShowDialog() -ne [System.Windows.Forms.DialogResult]::OK) { exit }
    $files = @($dlg.FileNames)
}

$files = @($files | Where-Object { $_ })
if ($files.Count -eq 0) {
    [System.Windows.Forms.MessageBox]::Show('没有找到任何图片。', 'Zero-DCE') | Out-Null
    exit
}

$parent = Split-Path -Parent $files[0]
$outDir = Join-Path $parent $cfg.DirName

Write-Host ""
Write-Host "版本：$($cfg.Title)" -ForegroundColor Cyan
Write-Host "共 $($files.Count) 张，输出目录：$outDir" -ForegroundColor DarkGray
if ($Entry -eq 'edge') {
    Write-Host "  使用权重 snapshots_sice_edge\Epoch49.pth（50 轮，λ=0.22）" -ForegroundColor DarkGray
}
Write-Host ""

Push-Location $repro
try {
    if ($Entry -eq 'mfnr') {
        & $py (Join-Path $repro 'scripts\mfnr_enhance.py') @files -o $outDir --preprocess auto
    } else {
        & $py $enh @files @($cfg.Args) -c -o $outDir
    }
    $code = $LASTEXITCODE
} finally {
    Pop-Location
}

if ($code -eq 0) {
    Write-Host "`n完成！输出目录：" -ForegroundColor Green
    Write-Host "  $outDir"
    if ($Entry -eq 'mfnr') {
        Write-Host '  多帧融合结果：mfN_8bit_enhanced.png（成片）+ compare.png（四联对比）+ mfN_16bit.png（16bit 融合图）'
        Write-Host '  注意：请选同一场景的 8~16 帧连拍（静止或近似静止）；帧数越多降噪越接近 √N'
    } else {
        Write-Host '  每张：xxx_enhanced.png（成片）+ xxx_compare.png（左右对比）'
    }
    if (-not $env:ZERODCE_NO_OPEN) { try { Start-Process explorer.exe $outDir } catch { } }
} else {
    Write-Host '处理过程中出错了，把上面的报错发我。' -ForegroundColor Red
}
Write-Host ''
Read-Host '按回车键关闭窗口'

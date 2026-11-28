# Sextans（AI视觉工作站）一键部署 · Windows 10/11 64 位
# 不需要 Python，不需要管理员权限。装到 %USERPROFILE%\DFY\Sextans，并在桌面和开始菜单建快捷方式。
# 再运行一次 = 更新/修复（已下载的文件会跳过，断了的下载会续传）。
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
try { [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12 } catch {}
$Owner = '0000000042'; $Repo = 'Sextans'; $Tag = 'v1.0.0'
$Name  = 'Sextans AI视觉工作站'
$Root  = Join-Path $env:USERPROFILE 'DFY'
$Dest  = Join-Path $Root $Repo
$Base  = "https://github.com/$Owner/$Repo/releases/download/$Tag"
$NeedGB = 3

function Say($m, $c = 'Cyan') { Write-Host $m -ForegroundColor $c }
function Fetch([string]$Url, [string]$Out) {
  if (Test-Path -LiteralPath $Out) { Say "  已有 $(Split-Path $Out -Leaf)，跳过" 'DarkGray'; return }
  $dir = Split-Path $Out
  if (-not (Test-Path -LiteralPath $dir)) { New-Item -ItemType Directory -Force -Path $dir | Out-Null }
  $part = "$Out.part"
  Say "  下载 $(Split-Path $Out -Leaf)"
  $curl = Join-Path $env:WINDIR 'System32\curl.exe'
  $ok = $false
  if (Test-Path $curl) {
    & $curl -L --fail --retry 5 --retry-delay 3 -C - -# -o $part $Url
    $ok = ($LASTEXITCODE -eq 0)
  }
  if (-not $ok) { Invoke-WebRequest -Uri $Url -OutFile $part -UseBasicParsing }
  Move-Item -Force -LiteralPath $part -Destination $Out
}
function Unzip([string]$Zip, [string]$To) {
  Say "  解压 $(Split-Path $Zip -Leaf)"
  Add-Type -AssemblyName System.IO.Compression.FileSystem
  $z = [IO.Compression.ZipFile]::OpenRead($Zip)
  try {
    foreach ($e in $z.Entries) {
      $p = Join-Path $To $e.FullName
      if ($e.FullName.EndsWith('/')) { New-Item -ItemType Directory -Force -Path $p | Out-Null; continue }
      $d = Split-Path $p; if (-not (Test-Path -LiteralPath $d)) { New-Item -ItemType Directory -Force -Path $d | Out-Null }
      [IO.Compression.ZipFileExtensions]::ExtractToFile($e, $p, $true)
    }
  } finally { $z.Dispose() }
}
function Shortcut([string]$Title, [string]$Target, [string]$Icon) {
  $ws = New-Object -ComObject WScript.Shell
  $dirs = @([Environment]::GetFolderPath('Desktop'), (Join-Path ([Environment]::GetFolderPath('Programs')) 'DFY'))
  foreach ($d in $dirs) {
    if (-not (Test-Path -LiteralPath $d)) { New-Item -ItemType Directory -Force -Path $d | Out-Null }
    $s = $ws.CreateShortcut((Join-Path $d "$Title.lnk"))
    $s.TargetPath = $Target; $s.WorkingDirectory = (Split-Path $Target)
    if ($Icon) { $s.IconLocation = $Icon }
    $s.Save()
  }
}

try {
  Say "== $Name 一键部署 ==" 'Green'
  Say "安装位置：$Dest"
  $drive = (Get-Item $env:USERPROFILE).PSDrive
  $free = [math]::Round((Get-PSDrive $drive.Name).Free / 1GB, 1)
  if ($free -lt $NeedGB) { throw "磁盘空间不够：需要约 $NeedGB GB，现在只剩 $free GB。" }
  New-Item -ItemType Directory -Force -Path $Dest | Out-Null
  $dl = Join-Path $Dest '_download'

  Fetch "$Base/Sextans-win64.zip" (Join-Path $dl 'Sextans-win64.zip')
  Unzip (Join-Path $dl 'Sextans-win64.zip') $Dest
  Fetch "$Base/yolo11s.onnx" (Join-Path $Dest 'models\yolo11s.onnx')
  # AI 鉴别模型（1.2 GB）和 UrsaMajor 共用：已经装过 UrsaMajor 就不再下载
  $files = @('clipdet.onnx', 'clipdet_weights_01.bin', 'clipdet_weights_02.bin', 'clipdet_weights_03.bin', 'clipdet_weights_04.bin', 'clipdet_weights_05.bin', 'clipdet_weights_06.bin', 'clipdet_weights_07.bin', 'clipdet_weights_08.bin', 'clipdet_weights_09.bin', 'clipdet_weights_10.bin', 'clipdet_weights_11.bin', 'clipdet_weights_12.bin', 'clipdet_weights_13.bin', 'clipdet_weights_14.bin', 'clipdet_weights_15.bin', 'clipdet_weights_16.bin', 'clipdet_weights_17.bin', 'clipdet_weights_18.bin', 'clipdet_weights_19.bin', 'clipdet_weights_20.bin', 'clipdet_weights_21.bin', 'clipdet_weights_22.bin', 'clipdet_weights_23.bin', 'clipdet_weights_24.bin', 'clipdet_weights_25.bin')
  $shared = Join-Path $Root 'UrsaMajor\模型'
  $have = $true; foreach ($f in $files) { if (-not (Test-Path -LiteralPath (Join-Path $shared $f))) { $have = $false } }
  if ($have) { Say '  检测到已安装 UrsaMajor 的模型，直接共用' 'DarkGray' }
  else {
    $ub = "https://github.com/$Owner/UrsaMajor/releases/download/$Tag"
    $i = 0
    foreach ($f in $files) { $i++; Say "[AI 鉴别模型 $i/$($files.Count)]" 'DarkCyan'; Fetch "$ub/$f" (Join-Path $Dest "模型\$f") }
  }
  $Launch = Join-Path $Dest 'Sextans.exe'
  Shortcut $Name $Launch $Launch

  Say ''
  Say "完成！桌面上已经有「$Name」的快捷方式。" 'Green'
  Say "程序文件在：$Dest"
  Start-Process -FilePath $Launch -WorkingDirectory (Split-Path $Launch)
  exit 0
} catch {
  Say ''
  Say "部署失败：$($_.Exception.Message)" 'Red'
  Say '常见原因：网络断了（直接再双击一次一键部署，会续传）、杀毒软件拦截、磁盘满了。' 'Yellow'
  Say "还不行就截图这个窗口，到 https://github.com/$Owner/$Repo/issues 提问。" 'Yellow'
  exit 1
}

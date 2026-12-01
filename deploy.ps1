# Sextans（AI视觉工作站）一键部署 · Windows 10/11 64 位
# 不需要 Python，不需要管理员权限。装到 %USERPROFILE%\DFY\Sextans，并在桌面和开始菜单建快捷方式。
# 再运行一次 = 更新/修复（已下载的文件会跳过，断了的下载会续传）。
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
try { [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12 } catch {}
$Owner = '0000000042'; $Repo = 'Sextans'; $Tag = 'v1.1.0'
$ArchiveSHA256 = 'bbe0fb9658ac022aaf35acded95efc9383d53522b59bf443f591258b1661c3d5'
$ModelTag = 'v1.0.0'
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
      if ($e.FullName -eq 'label_map.json' -and (Test-Path -LiteralPath $p)) { continue }
      $d = Split-Path $p; if (-not (Test-Path -LiteralPath $d)) { New-Item -ItemType Directory -Force -Path $d | Out-Null }
      [IO.Compression.ZipFileExtensions]::ExtractToFile($e, $p, $true)
    }
  } finally { $z.Dispose() }
}
# 用 Unicode 版 IShellLinkW 建快捷方式：WScript.Shell 走系统 ANSI 代码页，非中文 Windows 上存不了中文名
Add-Type -TypeDefinition @"
using System; using System.Runtime.InteropServices; using System.Text;
[ComImport, Guid("00021401-0000-0000-C000-000000000046")] class DfyCShellLink { }
[ComImport, InterfaceType(ComInterfaceType.InterfaceIsIUnknown), Guid("000214F9-0000-0000-C000-000000000046")]
interface IDfyShellLinkW {
  void GetPath([Out, MarshalAs(UnmanagedType.LPWStr)] StringBuilder f, int c, IntPtr d, uint fl);
  void GetIDList(out IntPtr p); void SetIDList(IntPtr p);
  void GetDescription([Out, MarshalAs(UnmanagedType.LPWStr)] StringBuilder s, int c);
  void SetDescription([MarshalAs(UnmanagedType.LPWStr)] string s);
  void GetWorkingDirectory([Out, MarshalAs(UnmanagedType.LPWStr)] StringBuilder s, int c);
  void SetWorkingDirectory([MarshalAs(UnmanagedType.LPWStr)] string s);
  void GetArguments([Out, MarshalAs(UnmanagedType.LPWStr)] StringBuilder s, int c);
  void SetArguments([MarshalAs(UnmanagedType.LPWStr)] string s);
  void GetHotkey(out short h); void SetHotkey(short h);
  void GetShowCmd(out int c); void SetShowCmd(int c);
  void GetIconLocation([Out, MarshalAs(UnmanagedType.LPWStr)] StringBuilder s, int c, out int i);
  void SetIconLocation([MarshalAs(UnmanagedType.LPWStr)] string s, int i);
  void SetRelativePath([MarshalAs(UnmanagedType.LPWStr)] string s, uint r);
  void Resolve(IntPtr h, uint f);
  void SetPath([MarshalAs(UnmanagedType.LPWStr)] string s);
}
[ComImport, InterfaceType(ComInterfaceType.InterfaceIsIUnknown), Guid("0000010b-0000-0000-C000-000000000046")]
interface IDfyPersistFile {
  void GetClassID(out Guid g); [PreserveSig] int IsDirty();
  void Load([MarshalAs(UnmanagedType.LPWStr)] string f, uint m);
  void Save([MarshalAs(UnmanagedType.LPWStr)] string f, bool r);
  void SaveCompleted([MarshalAs(UnmanagedType.LPWStr)] string f);
  void GetCurFile([MarshalAs(UnmanagedType.LPWStr)] out string f);
}
public static class DfyLnk {
  public static void Make(string lnk, string target, string wd, string icon) {
    var l = (IDfyShellLinkW)new DfyCShellLink();
    l.SetPath(target); l.SetWorkingDirectory(wd);
    if (!String.IsNullOrEmpty(icon)) l.SetIconLocation(icon, 0);
    ((IDfyPersistFile)l).Save(lnk, true);
  }
}
"@
function Shortcut([string]$Title, [string]$Target, [string]$Icon) {
  $dirs = @([Environment]::GetFolderPath('Desktop'), (Join-Path ([Environment]::GetFolderPath('Programs')) 'DFY'))
  foreach ($d in $dirs) {
    if (-not (Test-Path -LiteralPath $d)) { New-Item -ItemType Directory -Force -Path $d | Out-Null }
    $wd = if (Test-Path -LiteralPath $Target -PathType Container) { $Target } else { Split-Path $Target }
    [DfyLnk]::Make((Join-Path $d "$Title.lnk"), $Target, $wd, $Icon)
  }
}

try {
  $source = Join-Path $PSScriptRoot 'src\main.py'
  if (Test-Path -LiteralPath $source) {
    $suite = Join-Path (Split-Path $PSScriptRoot) 'Sextans.bat'
    if ((Test-Path -LiteralPath $suite) -and (Test-Path -LiteralPath (Join-Path (Split-Path $PSScriptRoot) 'runtime\python.exe'))) {
      & $suite @args
      exit $LASTEXITCODE
    }
    $Dest = $PSScriptRoot
    $python = Join-Path $Dest '.venv\Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $python)) {
      $bootstrap = if ($env:SEXTANS_PYTHON) { $env:SEXTANS_PYTHON } else { 'python' }
      & $bootstrap -m venv (Join-Path $Dest '.venv')
      if ($LASTEXITCODE) { throw 'Install Python 3.12 x64 with Tk, or use the offline suite.' }
    }
    & $python -c "import importlib.util as u, sys; sys.exit(not all(u.find_spec(n) for n in ('tkinter','numpy','PIL','onnxruntime','pywt')))"
    if ($LASTEXITCODE) {
      & $python -m pip install -r (Join-Path $Dest 'requirements.txt')
      if ($LASTEXITCODE) { throw 'Could not install CPU dependencies.' }
    }
  }
  Say "== $Name 一键部署 / one-click install ==" 'Green'
  Say "安装位置 / Install to: $Dest"
  $drive = (Get-Item $env:USERPROFILE).PSDrive
  $free = [math]::Round((Get-PSDrive $drive.Name).Free / 1GB, 1)
  if ($free -lt $NeedGB) { throw "磁盘空间不够：需要约 $NeedGB GB，现在只剩 $free GB。" }
  New-Item -ItemType Directory -Force -Path $Dest | Out-Null
  $dl = Join-Path $Dest '_download'

  if (-not $python) {
    $archive = Join-Path $dl "Sextans-$Tag-win64.zip"
    Fetch "$Base/Sextans-win64.zip" $archive
    if ((Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash -ne $ArchiveSHA256) {
      Remove-Item -LiteralPath $archive
      throw 'Sextans archive checksum mismatch. Run the installer again to download a fresh copy.'
    }
    Unzip $archive $Dest
  }
  if ($python -and -not $env:SEXTANS_YOLO_MODEL -and ($args -notcontains '--no-yolo')) {
    Fetch "https://github.com/$Owner/$Repo/releases/download/$ModelTag/yolo11s.onnx" (Join-Path $Dest 'models\yolo11s.onnx')
  }
  # AI 鉴别模型（1.2 GB）和 UrsaMajor 共用：已经装过 UrsaMajor 就不再下载
  $files = @('clipdet.onnx', 'clipdet_weights_01.bin', 'clipdet_weights_02.bin', 'clipdet_weights_03.bin', 'clipdet_weights_04.bin', 'clipdet_weights_05.bin', 'clipdet_weights_06.bin', 'clipdet_weights_07.bin', 'clipdet_weights_08.bin', 'clipdet_weights_09.bin', 'clipdet_weights_10.bin', 'clipdet_weights_11.bin', 'clipdet_weights_12.bin', 'clipdet_weights_13.bin', 'clipdet_weights_14.bin', 'clipdet_weights_15.bin', 'clipdet_weights_16.bin', 'clipdet_weights_17.bin', 'clipdet_weights_18.bin', 'clipdet_weights_19.bin', 'clipdet_weights_20.bin', 'clipdet_weights_21.bin', 'clipdet_weights_22.bin', 'clipdet_weights_23.bin', 'clipdet_weights_24.bin', 'clipdet_weights_25.bin')
  $shared = Join-Path $Root 'UrsaMajor\模型'
  $have = $true; foreach ($f in $files) { if (-not (Test-Path -LiteralPath (Join-Path $shared $f))) { $have = $false } }
  if ($python -and -not $env:SEXTANS_CLIP_MODEL -and ($args -notcontains '--no-clip')) {
    if ($have) {
      $env:SEXTANS_CLIP_MODEL = Join-Path $shared 'clipdet.onnx'
      Say '  检测到已安装 UrsaMajor 的模型，直接共用' 'DarkGray'
    } else {
      $ub = "https://github.com/$Owner/UrsaMajor/releases/download/$ModelTag"
      $i = 0
      foreach ($f in $files) { $i++; Say "[AI 鉴别模型 $i/$($files.Count)]" 'DarkCyan'; Fetch "$ub/$f" (Join-Path $Dest "模型\$f") }
    }
  }
  if ($python) {
    & $python $source @args
    exit $LASTEXITCODE
  }
  $Launch = Join-Path $Dest 'Sextans.exe'
  Shortcut $Name $Launch $Launch

  Say ''
  Say "完成！Done! 桌面快捷方式 / Desktop shortcut: $Name" 'Green'
  Say "程序文件在：$Dest"
  Start-Process -FilePath $Launch -WorkingDirectory (Split-Path $Launch)
  exit 0
} catch {
  Say ''
  Say "部署失败 / Install failed: $($_.Exception.Message)" 'Red'
  Say '常见原因：网络断了（再双击一次会续传）、杀毒软件拦截、磁盘满了。 / Network, antivirus or disk full: just run it again, downloads resume.' 'Yellow'
  Say "还不行就截图这个窗口，到 https://github.com/$Owner/$Repo/issues 提问。" 'Yellow'
  exit 1
}

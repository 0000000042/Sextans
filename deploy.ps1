# Sextans（AI视觉工作站）一键部署 · Windows 10/11 64 位
# 不需要 Python，不需要管理员权限。装到 %USERPROFILE%\DFY\Sextans，并在桌面和开始菜单建快捷方式。
# 再运行一次 = 更新/修复（已下载的文件会跳过，断了的下载会续传，装好后删除安装包）。
# 源码目录里运行：建 .venv、装依赖（Windows 上带 DirectML 显卡加速），下载模型后直接启动 src\main.py。
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
try { [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12 } catch {}
$Owner = '0000000042'; $Repo = 'Sextans'; $Tag = 'v1.2.0'
$ArchiveSHA256 = '1D412FAC3133E28FFB5877B8C6AF1C21C85CD59405CDE6E53D827DFA5869AA0F'
$YoloUrl    = "https://github.com/$Owner/$Repo/releases/download/v1.0.0/yolo11s.onnx"
$YoloSHA256 = '1EF4623CD9860D461ABD7633063256C6D23E8EDE3BC01755650C04E7F30620A5'
$Name  = 'Sextans AI视觉工作站'
$Root  = Join-Path $env:USERPROFILE 'DFY'
$Dest  = Join-Path $Root $Repo
$Base  = "https://github.com/$Owner/$Repo/releases/download/$Tag"
$NeedGB = 3

# >>> dfy-install-common
function Say($m, $c = 'Cyan') { Write-Host $m -ForegroundColor $c }
function Get-Sha256([string]$Path) { (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash }
# 下载到 .part（curl 断点续传），校验 SHA-256 后才改成正式文件名；已有且校验通过就跳过，坏文件自动删掉重下。
function Fetch([string]$Url, [string]$Out, [string]$Sha256 = '') {
  if (Test-Path -LiteralPath $Out) {
    if (-not $Sha256 -or (Get-Sha256 $Out) -eq $Sha256) { Say "  已有 $(Split-Path $Out -Leaf)，跳过" 'DarkGray'; return }
    Remove-Item -LiteralPath $Out -Force
  }
  $dir = Split-Path $Out
  if (-not (Test-Path -LiteralPath $dir)) { New-Item -ItemType Directory -Force -Path $dir | Out-Null }
  $part = "$Out.part"
  Say "  下载 $(Split-Path $Out -Leaf)"
  $curl = Join-Path $env:WINDIR 'System32\curl.exe'
  $ok = $false
  if (Test-Path -LiteralPath $curl) {
    & $curl -L --fail --retry 5 --retry-delay 3 -C - -# -o $part $Url
    $ok = ($LASTEXITCODE -eq 0)
  }
  if (-not $ok) { Invoke-WebRequest -Uri $Url -OutFile $part -UseBasicParsing }
  if ($Sha256 -and (Get-Sha256 $part) -ne $Sha256) {
    Remove-Item -LiteralPath $part -Force
    throw "下载的文件校验失败（已删除），请再运行一次 / Checksum mismatch, run again: $(Split-Path $Out -Leaf)"
  }
  Move-Item -Force -LiteralPath $part -Destination $Out
}
# 程序开着时覆盖文件会失败：先提示关闭
function Assert-NotRunning([string]$Process, [string]$Folder) {
  $open = @(Get-Process -Name $Process -ErrorAction SilentlyContinue |
    Where-Object { $_.Path -and $_.Path.StartsWith($Folder, [StringComparison]::OrdinalIgnoreCase) })
  if ($open.Count) { throw "$Process 正在运行，请先关闭它再安装 / Close $Process first, then run this again." }
}
# 装好后删掉下载的安装包（断网时留着 .part 以便续传）
function Remove-Download([string]$Dir) {
  if (Test-Path -LiteralPath $Dir) { Remove-Item -LiteralPath $Dir -Recurse -Force -ErrorAction SilentlyContinue }
}
# 装好后在程序文件夹记下安装包的 SHA-256：再运行时版本没变就不用再下载、解压（-Repair 强制重装）
function Test-Installed([string]$Dir, [string]$Sha256, [string]$Exe) {
  $stamp = Join-Path $Dir '.installed'
  (Test-Path -LiteralPath (Join-Path $Dir $Exe)) -and (Test-Path -LiteralPath $stamp) -and
    ((Get-Content -LiteralPath $stamp -TotalCount 1) -eq $Sha256)
}
function Save-Installed([string]$Dir, [string]$Sha256) {
  Set-Content -LiteralPath (Join-Path $Dir '.installed') -Value $Sha256 -Encoding ASCII
}
# 旧版本的 PyInstaller 运行库（_internal、_runtime-x.y）整个删掉再解压：不留下新版已经不用的文件
function Clear-OldRuntime([string]$Dir) {
  Get-ChildItem -LiteralPath $Dir -Directory -ErrorAction SilentlyContinue |
    Where-Object { $_.Name -match '^(_internal|_runtime-[0-9.]+)$' } |
    ForEach-Object { Remove-Item -LiteralPath $_.FullName -Recurse -Force }
}
# 快捷方式用 Unicode 版 IShellLinkW：WScript.Shell 走系统 ANSI 代码页，非中文 Windows 上存不了中文名。
# DfyFile：NTFS 硬链接（同一份模型给两个程序用）与“是不是同一个文件”判断。
Add-Type -TypeDefinition @"
using System; using System.IO; using System.Runtime.InteropServices; using System.Text;
using Microsoft.Win32.SafeHandles;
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
  public static void Make(string lnk, string target, string wd, string icon, string arguments) {
    var l = (IDfyShellLinkW)new DfyCShellLink();
    l.SetPath(target); l.SetWorkingDirectory(wd);
    if (!String.IsNullOrEmpty(arguments)) l.SetArguments(arguments);
    if (!String.IsNullOrEmpty(icon)) l.SetIconLocation(icon, 0);
    ((IDfyPersistFile)l).Save(lnk, true);
  }
}
public static class DfyFile {
  [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
  static extern bool CreateHardLinkW(string link, string existing, IntPtr security);
  [StructLayout(LayoutKind.Sequential)]
  struct Info { public uint Attributes, C0, C1, A0, A1, W0, W1, Volume, SizeHigh, SizeLow, Links, IndexHigh, IndexLow; }
  [DllImport("kernel32.dll", SetLastError = true)]
  static extern bool GetFileInformationByHandle(SafeFileHandle handle, out Info info);
  public static bool HardLink(string link, string existing) { return CreateHardLinkW(link, existing, IntPtr.Zero); }
  static string Id(string path) {
    using (var f = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete)) {
      Info i;
      return GetFileInformationByHandle(f.SafeFileHandle, out i) ? i.Volume + ":" + i.IndexHigh + ":" + i.IndexLow : null;
    }
  }
  public static bool SameFile(string a, string b) {
    try { string x = Id(a); return x != null && x == Id(b); }
    catch (IOException) { return false; } catch (UnauthorizedAccessException) { return false; }
  }
}
"@
function Shortcut([string]$Title, [string]$Target, [string]$Icon, [string]$Arguments = '') {
  $dirs = @([Environment]::GetFolderPath('Desktop'), (Join-Path ([Environment]::GetFolderPath('Programs')) 'DFY'))
  foreach ($d in $dirs) {
    if (-not (Test-Path -LiteralPath $d)) { New-Item -ItemType Directory -Force -Path $d | Out-Null }
    $wd = if (Test-Path -LiteralPath $Target -PathType Container) { $Target } else { Split-Path $Target }
    [DfyLnk]::Make((Join-Path $d "$Title.lnk"), $Target, $wd, $Icon, $Arguments)
  }
}
function Fail($err, [string]$Owner, [string]$Repo) {
  Say ''
  Say "部署失败 / Install failed: $($err.Exception.Message)" 'Red'
  Say '常见原因：网络断了（再双击一次会续传）、杀毒软件拦截、磁盘满了。 / Network, antivirus or disk full: just run it again, downloads resume.' 'Yellow'
  Say "还不行就截图这个窗口，到 https://github.com/$Owner/$Repo/issues 提问。" 'Yellow'
  exit 1
}
# <<< dfy-install-common

# >>> dfy-model-store
# AI 鉴别模型 clipdet v1（26 个文件，1.2 GB）整台电脑只存一份：%USERPROFILE%\DFY\shared\clipdet-v1，
# 再用 NTFS 硬链接放进 UrsaMajor 和 Sextans 各自的“模型”文件夹。两个程序都在自己文件夹里找到模型，磁盘只占一份；
# 删掉其中一个程序也不影响另一个。不支持硬链接的盘（FAT32 / exFAT）自动改为复制。
$ModelStore  = Join-Path $env:USERPROFILE 'DFY\shared\clipdet-v1'
$ModelBase   = 'https://github.com/0000000042/UrsaMajor/releases/download/v1.0.0'
$ModelPrefix = '模型/'
$ModelHash   = [ordered]@{
  'clipdet.onnx' = '63F0A8B5993819400C8D21FE21586EA8E5CCC424FF2BEBF8DCDAD0D44988890F'
  'clipdet_weights_01.bin' = 'CE7F0391C1C67D3A663E246713406EA8C36B3332D910EB9E818255A877F2BA02'
  'clipdet_weights_02.bin' = '3A093A7FFB475010439C7D502A1F8A053740CA76A1E6A26CC0A527E4B1D0D7A1'
  'clipdet_weights_03.bin' = 'F85C09EFEF384DFF1B8533956DE4536249A7BAB5958DD5485FF80E7918CF7479'
  'clipdet_weights_04.bin' = '0F1867E80CC663D14253283EAE86B1002935CBF081461732A177CEA2AA9E918B'
  'clipdet_weights_05.bin' = '9AD2DD64C17D6D4D50416DA4CB182609F49EFEF96237CEBB3CA0779CB7E7DF8F'
  'clipdet_weights_06.bin' = 'CFDEA2428D0B4FC2E9C751822425CA7A3EFFDB32EEC91758143CC68A6DC372A7'
  'clipdet_weights_07.bin' = '98FB79BD85596A0FDE62C4ACD51C94F5E13EFC783EA0A7B0E8F58426B5E80D18'
  'clipdet_weights_08.bin' = 'F2C1C41B6870023E8A7137D2E91FD59CFF2AE0012FCF9463558A569A5DF4AD3A'
  'clipdet_weights_09.bin' = 'D8B17A2C7F8C9CB0F83D36C209C709C22B9A9EFB3393AC332E163D9520EEED0C'
  'clipdet_weights_10.bin' = '5E4C750B4C1A5577B31917CB996C195D64C72601B1D326B64A002E1E89F392A9'
  'clipdet_weights_11.bin' = '175237FE99F305CC904B2DDA8C553C2524B957C6B52D1D99B3497AEF3087D581'
  'clipdet_weights_12.bin' = 'F5C3BCA31A78A3ADD1CE882571A221669AA145EF12A3C7DE3A678120ABDD8B5E'
  'clipdet_weights_13.bin' = '4E70009112D8FE42C8062BF5C02FFE16C04E83F13F6E453B53C4A272CAF0CBB6'
  'clipdet_weights_14.bin' = 'AC79B377039FF6D45F059365F1A4EE4C759F681E79B9A4F947804225C3014873'
  'clipdet_weights_15.bin' = '61E63AE009CEE3139D0703997AEF71705FEA733799CEF29375C8442EDAB20DC9'
  'clipdet_weights_16.bin' = '371ABBE783B2E3A720EC12C4064FB917B4E567116A7BAC8372C315D14EDCD702'
  'clipdet_weights_17.bin' = '92A7B818BED66C87B98F8A384D484299312877095A5792BD0CC88C666395288E'
  'clipdet_weights_18.bin' = '62DC38A8F4C825742C5AB3D2EB6FF2E1A3EE365F2D40F2CE8F35CF26624FB9C8'
  'clipdet_weights_19.bin' = 'CCBEAEA88D15DFCB3C5A88734A8BD9AF4F9205241D103750155616272E73D99F'
  'clipdet_weights_20.bin' = '0C1D083B202880CCBB8D9F207610F1D0019C8A8FB50094A7D2F0F774EE4A8E33'
  'clipdet_weights_21.bin' = '68FE67525C322CF7494A2B5CCC97D9C7D455095A636C8D316B466480E1FC0E08'
  'clipdet_weights_22.bin' = 'EE76A3769C6D8D5149EF36AF3101845654789DB4B0A5754C8C10D0C717A42EA7'
  'clipdet_weights_23.bin' = '8740826594F30FC86455EBA67557B5A67F6E094239B2BC9539EDA23B90AE4993'
  'clipdet_weights_24.bin' = '5531DA010E0A4B95BE56FFAAE6051D09624DC0F3D710C7E6D6A5F5116708B767'
  'clipdet_weights_25.bin' = '13DC76987B53BAD5E18FECB8F01294494AF0F4379DDF00F8BD08690141FF54FC'
}
# 校验过的文件记下“路径|大小|修改时间”，下次不必再算 1.2 GB 的 SHA-256
$ModelStamp = Join-Path $ModelStore '.verified'
$script:ModelOk = @{}
if (Test-Path -LiteralPath $ModelStamp) {
  foreach ($k in (Get-Content -LiteralPath $ModelStamp -Encoding UTF8)) { if ($k) { $script:ModelOk[$k] = $true } }
}
function Get-ModelKey([string]$Path) {
  $item = Get-Item -LiteralPath $Path
  "$($item.FullName)|$($item.Length)|$($item.LastWriteTimeUtc.Ticks)"
}
function Test-ModelFile([string]$Path, [string]$File) {
  if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) { return $false }
  $key = Get-ModelKey $Path
  if (-not $script:ModelOk.ContainsKey($key)) { $script:ModelOk[$key] = ((Get-Sha256 $Path) -eq $ModelHash[$File]) }
  return $script:ModelOk[$key]
}
function Get-MissingModel { @($ModelHash.Keys | Where-Object { -not (Test-ModelFile (Join-Path $ModelStore $_) $_) }) }
function Save-ModelStamp {
  $mine = (Get-Item -LiteralPath $ModelStore).FullName + '\'
  $keys = @($script:ModelOk.GetEnumerator() | Where-Object { $_.Value -and $_.Key.StartsWith($mine) } | ForEach-Object { $_.Key })
  try { Set-Content -LiteralPath $ModelStamp -Value $keys -Encoding UTF8 } catch {}
}
# 1) 旧版各自带了一整份模型：校验后硬链接进共享存储（不复制）
function Import-LegacyModel([string[]]$Dirs) {
  New-Item -ItemType Directory -Force -Path $ModelStore | Out-Null
  foreach ($file in (Get-MissingModel)) {
    foreach ($dir in $Dirs) {
      $old = Join-Path $dir $file
      if (-not (Test-ModelFile $old $file)) { continue }
      $target = Join-Path $ModelStore $file
      if (Test-Path -LiteralPath $target) { Remove-Item -LiteralPath $target -Force }
      if (-not [DfyFile]::HardLink($target, $old)) { Copy-Item -LiteralPath $old -Destination $target }
      $script:ModelOk[(Get-ModelKey $target)] = $true                 # 刚校验过，不再算一遍
      break
    }
  }
}
# 2) 安装包里带着模型（v1.1.0）：只解压共享存储里还缺的文件，其余跳过
function Expand-ModelEntry($Entry) {
  $file = $Entry.FullName.Substring($ModelPrefix.Length)
  if (-not $file -or -not $ModelHash.Contains($file)) { return }
  $target = Join-Path $ModelStore $file
  if (Test-ModelFile $target $file) { return }
  New-Item -ItemType Directory -Force -Path $ModelStore | Out-Null
  $part = "$target.part"
  [IO.Compression.ZipFileExtensions]::ExtractToFile($Entry, $part, $true)
  if ((Get-Sha256 $part) -ne $ModelHash[$file]) { Remove-Item -LiteralPath $part -Force; throw "安装包里的模型文件校验失败：$file" }
  if (Test-Path -LiteralPath $target) { Remove-Item -LiteralPath $target -Force }
  Move-Item -LiteralPath $part -Destination $target
  $script:ModelOk[(Get-ModelKey $target)] = $true
}
# 3) 还缺的从 UrsaMajor v1.0.0 Release 逐个下载并校验（不带模型的安装包走这一步）
function Complete-ModelStore {
  $missing = Get-MissingModel
  $i = 0
  foreach ($file in $missing) {
    $i++; Say "[AI 鉴别模型 $i/$($missing.Count)]" 'DarkCyan'
    $target = Join-Path $ModelStore $file
    Fetch "$ModelBase/$file" $target $ModelHash[$file]
    $script:ModelOk[(Get-ModelKey $target)] = $true
  }
  Save-ModelStamp
}
# 4) 硬链接进程序自己的“模型”文件夹（已经是同一个文件就不动）
function Link-Model([string]$Dir) {
  New-Item -ItemType Directory -Force -Path $Dir | Out-Null
  foreach ($file in $ModelHash.Keys) {
    $src = Join-Path $ModelStore $file; $dst = Join-Path $Dir $file
    if ((Test-Path -LiteralPath $dst) -and [DfyFile]::SameFile($src, $dst)) { continue }
    if (Test-Path -LiteralPath $dst) { Remove-Item -LiteralPath $dst -Force }
    if (-not [DfyFile]::HardLink($dst, $src)) { Copy-Item -LiteralPath $src -Destination $dst }
  }
  Say "  AI 鉴别模型：全机共用一份 $ModelStore" 'DarkGray'
}
# <<< dfy-model-store

function Unzip([string]$Zip, [string]$To) {
  Say "  解压 $(Split-Path $Zip -Leaf)"
  Add-Type -AssemblyName System.IO.Compression.FileSystem
  $z = [IO.Compression.ZipFile]::OpenRead($Zip)
  try {
    foreach ($e in ($z.Entries | Sort-Object { [int]($_.FullName -eq 'Sextans.exe') })) {     # 启动器最后换
      if ($e.FullName.StartsWith($ModelPrefix)) { Expand-ModelEntry $e; continue }            # 模型 → 共享存储
      $p = Join-Path $To $e.FullName
      if ($e.FullName.EndsWith('/')) { New-Item -ItemType Directory -Force -Path $p | Out-Null; continue }
      if ($e.FullName -eq 'label_map.json' -and (Test-Path -LiteralPath $p)) { continue }    # 保留用户改过的中文标签
      $d = Split-Path $p; if (-not (Test-Path -LiteralPath $d)) { New-Item -ItemType Directory -Force -Path $d | Out-Null }
      [IO.Compression.ZipFileExtensions]::ExtractToFile($e, $p, $true)
    }
  } finally { $z.Dispose() }
}

# 源码目录：用 .venv 跑 src\main.py。旧版装过纯 CPU 的 onnxruntime 时换成 onnxruntime-directml（两者不能同时装）。
function Start-FromSource {
  $suite = Join-Path (Split-Path $PSScriptRoot) 'Sextans.bat'
  if ((Test-Path -LiteralPath $suite) -and (Test-Path -LiteralPath (Join-Path (Split-Path $PSScriptRoot) 'runtime\python.exe'))) {
    & $suite @args
    exit $LASTEXITCODE
  }
  $here = $PSScriptRoot
  $python = Join-Path $here '.venv\Scripts\python.exe'
  if (-not (Test-Path -LiteralPath $python)) {
    $bootstrap = if ($env:SEXTANS_PYTHON) { $env:SEXTANS_PYTHON } else { 'python' }
    & $bootstrap -m venv (Join-Path $here '.venv')
    if ($LASTEXITCODE) { throw '请安装 Python 3.11-3.14 x64（勾选 tcl/tk），或使用离线整合包 / Install Python 3.11-3.14 x64 with Tk.' }
  }
  # exit 2 = 旧版装的纯 CPU onnxruntime，要先卸掉
  $check = @'
import importlib.metadata as m, importlib.util as u, sys
def has(dist):
    try: return bool(m.version(dist))
    except m.PackageNotFoundError: return False
if has('onnxruntime'): sys.exit(2)
sys.exit(0 if has('onnxruntime-directml') and all(u.find_spec(n) for n in ('tkinter', 'numpy', 'PIL', 'onnxruntime', 'pywt')) else 1)
'@
  & $python -c $check
  $state = $LASTEXITCODE
  if ($state) {
    Say '  安装依赖（onnxruntime-directml：有独立显卡时自动用显卡，没有就用 CPU）'
    if ($state -eq 2) { & $python -m pip uninstall -y onnxruntime }
    & $python -m pip install -r (Join-Path $here 'requirements.txt')
    if ($LASTEXITCODE) { throw '依赖安装失败 / Could not install dependencies.' }
  }
  if (-not $env:SEXTANS_YOLO_MODEL -and ($args -notcontains '--no-yolo')) {
    Fetch $YoloUrl (Join-Path $here 'models\yolo11s.onnx') $YoloSHA256
  }
  if (-not $env:SEXTANS_CLIP_MODEL -and ($args -notcontains '--no-clip')) {
    Import-LegacyModel @((Join-Path $here '模型'), (Join-Path $Root 'UrsaMajor\模型'), (Join-Path $Root 'Sextans\模型'))
    Complete-ModelStore
    $env:SEXTANS_CLIP_MODEL = Join-Path $ModelStore 'clipdet.onnx'
    Say "  AI 鉴别模型：$ModelStore" 'DarkGray'
  }
  & $python (Join-Path $here 'src\main.py') @args
  exit $LASTEXITCODE
}

try {
  if (Test-Path -LiteralPath (Join-Path $PSScriptRoot 'src\main.py')) { Start-FromSource @args }

  Say "== $Name 一键部署 / one-click install ==" 'Green'
  Say "安装位置 / Install to: $Dest"
  New-Item -ItemType Directory -Force -Path $Dest | Out-Null
  Assert-NotRunning 'Sextans' $Dest
  $drive = (Get-Item -LiteralPath $Dest).PSDrive
  $free = [math]::Round((Get-PSDrive $drive.Name).Free / 1GB, 1)
  if ($free -lt $NeedGB) { throw "磁盘空间不够：需要约 $NeedGB GB，现在只剩 $free GB。" }
  $dl = Join-Path $Dest '_download'

  # 离线安装：“模型”文件夹放在脚本旁边也行
  Import-LegacyModel @((Join-Path $PSScriptRoot '模型'), (Join-Path $Dest '模型'), (Join-Path $Root 'UrsaMajor\模型'))
  if (($args -notcontains '-Repair') -and (Test-Installed $Dest $ArchiveSHA256 'Sextans.exe')) {
    Say "  $Tag 已安装，跳过下载（加 -Repair 强制重装）" 'DarkGray'
  } else {
    $archive = Join-Path $PSScriptRoot 'Sextans-win64.zip'       # 离线安装：压缩包放在脚本旁边
    if (Test-Path -LiteralPath $archive -PathType Leaf) {
      if ((Get-Sha256 $archive) -ne $ArchiveSHA256) { throw "本地压缩包不匹配 / Wrong ZIP for ${Tag}: $archive" }
    } else {
      $archive = Join-Path $dl "Sextans-$Tag-win64.zip"
      Fetch "$Base/Sextans-win64.zip" $archive $ArchiveSHA256
    }
    Clear-OldRuntime $Dest
    Unzip $archive $Dest
    Save-Installed $Dest $ArchiveSHA256
  }
  Complete-ModelStore
  Link-Model (Join-Path $Dest '模型')
  Remove-Download $dl
  $Launch = Join-Path $Dest 'Sextans.exe'
  if ($args -notcontains '-NoShortcuts') { Shortcut $Name $Launch $Launch }

  Say ''
  Say "完成！Done! $Name $Tag" 'Green'
  Say "程序文件在：$Dest"
  if ($args -notcontains '-NoLaunch') { Start-Process -FilePath $Launch -WorkingDirectory $Dest }
  exit 0
} catch { Fail $_ $Owner $Repo }

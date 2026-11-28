# Sextans · AI 视觉工作站

> **六分仪座（Sextans）**——MoM-z14：目前已知最远的星系，红移 z = 14.44，我们看到的是宇宙大爆炸后约 2.8 亿年时的它（JWST，2025 年确认，2026 年正式发表）。系列里最远的名字，给把所有工具合在一起的这一个。

把 [Cetus](https://github.com/0000000042/Cetus)（YOLO11 识别框 + 小波原生性）和 [UrsaMajor](https://github.com/0000000042/UrsaMajor)（CLIP AI 图像鉴别）整合成一个软件，两边的算法原样保留；新加的是 **Windows XP（Luna）× 复古未来主义** 风格的界面，主要用来 **在导出前实时预览识别框的效果**：

- **颜色**：框色、中英文文字色、AI / 存疑 / 实拍三色
- **大小与尺寸**：线宽、角标长度、框体缩放、字号；单击框显示像素尺寸、位置、占画面比例
- **透明度**：整体不透明度，以及细框、角标、填充、准星、标签底、HUD 条、鉴别面板分别可调
- 4 种框型、5 种中文字体、3 种标签位置、6 个预设（可保存自己的）
- 拖动置信度阈值即时看到框的增减；手动画框；按住空格对比原图；CRT 扫描线预览
- Ctrl+S 导出原图分辨率成品 + JSON；用同一套样式批量处理整个文件夹

所有尺寸以“1600px 长边”为基准随图等比缩放，预览与成品一致。默认样式下导出图与原版 Cetus 输出逐像素对比，平均差约 1.7/255（JPEG 误差级别），检测结果完全相同。

## 同系列

| 仓库 | 工具 | 名字来源 |
| --- | --- | --- |
| **Sextans**（本仓库） | AI 视觉工作站 | 六分仪座 · MoM-z14 |
| [Fornax](https://github.com/0000000042/Fornax) | 存在必要性 | 天炉座 · JADES-GS-z14-0 |
| [UrsaMajor](https://github.com/0000000042/UrsaMajor) | AI 图像鉴别器 | 大熊座 · GN-z11 |
| [Cetus](https://github.com/0000000042/Cetus) | AI 识别框工具 | 鲸鱼座 · Earendel |

## 一键部署（Windows 10 / 11，64 位）

**不需要装 Python，不需要管理员权限，不需要懂电脑。**

1. 打开 [Releases 页面](https://github.com/0000000042/Sextans/releases/latest)，下载 **`Install-Sextans.bat`**（或者在本仓库直接下载 `一键部署.bat`）。
2. 双击它。黑色窗口会自动下载、解压、在桌面建快捷方式，然后打开程序。第一次约需下载 1.3 GB（含 AI 鉴别模型；已经装过 UrsaMajor 的话会直接共用，不再下载）。
3. 以后从桌面的快捷方式打开。

- 下载断了：再双击一次，已下载的文件会跳过，断点续传。
- 想更新/修复：同样再双击一次。
- 想卸载：删掉 `%USERPROFILE%\DFY\Sextans` 文件夹和桌面快捷方式即可，没有写注册表。
- Windows 提示“已保护你的电脑”：点“更多信息”→“仍要运行”（脚本没有数字签名；内容就在本仓库，可以先打开看）。

## 操作

| 操作 | 效果 |
| --- | --- |
| Ctrl+O / ← → | 打开图片 / 同文件夹上一张、下一张 |
| 滚轮 · 左键拖空白 · 右键拖 · 双击 | 缩放 · 平移 · 平移 · 适应窗口 |
| 单击框 · “1:1” | 选中并显示尺寸 · 跳到选中框的实际像素 |
| 按住空格 | 临时看原图 |
| 双击任一滑块 | 恢复默认 |
| Ctrl+S | 导出 |

命令行批量：`Sextans.exe --cli <图片或文件夹> [--out DIR] [--style 预设.json] [--no-yolo] [--no-clip] [--orig fast|exact]`

## 从源码运行 / 自己打包

```powershell
git clone https://github.com/0000000042/Sextans.git
cd Sextans
python -m pip install -r requirements.txt
# 模型：Release 里的 yolo11s.onnx 放进 models\；UrsaMajor Release 里的 26 个 clipdet 文件放进 模型\
python src\main.py
build_exe.bat          # 打包成 dist\Sextans\Sextans.exe
```

| 文件 | 内容 |
| --- | --- |
| `src/main.py` | 界面与交互 |
| `src/xpui.py` | XP Luna 风格自绘控件（按钮、任务窗格、滑块、复选框、取色、进度条） |
| `src/render.py` | 参数化渲染器（识别框 / 鉴别面板 / 原生性网格 / HUD） |
| `src/engines.py` | 模型加载、推理、导出、批量 |
| `src/hud_app.py`、`src/wavecomplexity.py` | Cetus 原版引擎（未改动） |
| `src/clipdet_app.py` | UrsaMajor 原版引擎（未改动） |

## 依赖

| 组件 | 版本（发布包实际使用） | 授权 |
| --- | --- | --- |
| Python（含 tkinter） | 3.11.9 | PSF |
| numpy / Pillow / onnxruntime / PyWavelets | 2.4.6 / 13.0.0 / 1.32.0 / 1.8.0 | BSD-3 / MIT-CMU / MIT / MIT |
| PyInstaller（仅打包） | 6.22.3 | GPL-2.0 + 例外 |
| yolo11s.onnx | Ultralytics YOLO11 | **AGPL-3.0** |
| clipdet 模型 | CLIP ViT-L/14 + grip-unina 线性层 | MIT + Apache-2.0 |

## 授权

**GNU AGPL-3.0**（见 [LICENSE](LICENSE)）：本软件包含 YOLO11（AGPL-3.0）；其中来自 UrsaMajor 的 Apache-2.0 部分与 AGPLv3 兼容，其原始声明保留在 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

## 使用限制

**有法律约束力的：**
1. 商用或作为网络服务提供：必须按 AGPL-3.0 公开完整源代码，或向 Ultralytics 购买 YOLO 企业授权（https://www.ultralytics.com/license）。
2. 再分发保留 LICENSE 与 THIRD_PARTY_NOTICES。

> 下面的“使用须知”不是在开源许可证之外附加的法律条款（AGPL/Apache 都不允许再加限制），而是作者对使用方式的明确要求和免责说明；**真正有法律约束力的限制**单独列在前面。

**使用须知：**
- 识别框与 AI 鉴别都是统计猜测；AI 鉴别结果不是鉴定结论，不得作为新闻、法律、学术、版权、比赛判罚的唯一依据。
- 不得用于监控、执法、身份识别或对真实个人作出决定；处理他人照片请遵守当地肖像权与隐私法律（如 GDPR）。
- 原生性分析没有经过 AI 图像检测的验证，只是一种画作复杂度的度量。
- 软件按“现状”提供，没有任何担保。

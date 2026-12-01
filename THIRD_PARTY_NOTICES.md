# 第三方声明

本软件整合了 Cetus（AGPL-3.0）与 UrsaMajor（Apache-2.0）。以下为两者的第三方声明。

## Ultralytics YOLO11（模型权重 yolo11s.onnx，发布在 Release）
- https://github.com/ultralytics/ultralytics
- 授权：GNU AGPL-3.0。商业使用需 Ultralytics Enterprise License。

## 小波原生性算法（src/wavecomplexity.py）
- 依据论文重构实现，非论文作者代码：Milovanović & Rajković (2013, 2015)；Crouse, Nowak & Baraniuk (1998)。

## Python 依赖（发布包内）
- numpy（BSD-3-Clause）、Pillow（MIT-CMU）、onnxruntime-directml（MIT；内含 Microsoft DirectML 运行库 DirectML.dll，按 ONNX Runtime 的条款随包再分发）、PyWavelets（MIT）、Python 运行时（PSF License）。
- 发布包由 PyInstaller 生成（GPL-2.0 + bootloader 例外，不约束打包产物的授权）。

## 示例图
- The Metropolitan Museum of Art Open Access（CC0 公有领域）。

---

## grip-unina / ClipBased-SyntheticImageDetection
- https://github.com/grip-unina/ClipBased-SyntheticImageDetection
- 作者：GRIP，那不勒斯费德里科二世大学（University Federico II of Naples）图像处理研究组
- 授权：Apache License 2.0。线性层权重 clipdet_latent10k_plus 合并进 clipdet.onnx。
- 论文：Cozzolino et al., *Raising the Bar of AI-generated Image Detection with CLIP*, CVPR Workshops 2024, arXiv:2312.00195

## CLIP ViT-L/14（LAION CommonPool XL s13B b90K）
- https://huggingface.co/laion/CLIP-ViT-L-14-CommonPool.XL-s13B-b90K ，经 open_clip 加载
- 授权：MIT

## Python 依赖（发布包内）
- numpy（BSD-3-Clause）、Pillow（MIT-CMU）、onnxruntime-directml（MIT；内含 Microsoft DirectML 运行库 DirectML.dll，按 ONNX Runtime 的条款随包再分发）、Python 运行时（PSF License）；PyInstaller 打包。

## 示例图
- The Metropolitan Museum of Art Open Access（CC0）。

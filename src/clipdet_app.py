# -*- coding: utf-8 -*-
"""
AI 图像鉴别器（离线：CPU，有独立显卡时用 DirectML）
共用模块：权威版本在 UrsaMajor/src，Sextans 带一份完全相同的副本（Sextans/tools/sync_shared.py 同步）。
模型：Cozzolino, Poggi, Corvi, Nießner, Verdoliva, "Raising the Bar of AI-generated Image Detection with CLIP",
      CVPR Workshops 2024, arXiv:2312.00195；代码与线性层权重 github.com/grip-unina/ClipBased-SyntheticImageDetection
      （Apache-2.0，权重 clipdet_latent10k_plus）。主干 open_clip ViT-L/14，LAION CommonPool XL s13B b90K。
输出 LLR（对数似然比）：> 0 判为 AI 生成（论文仓库的判定规则）。
"""
import os, sys, csv, json, threading, queue, traceback, argparse, time
from pathlib import Path
from functools import lru_cache
from contextlib import contextmanager
from tempfile import NamedTemporaryFile
from collections import Counter
from thumbnail32 import score as thumbnail_score
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

import dfy_runtime

APP_DIR = Path(__file__).resolve().parent
HOME_DIR = Path(os.environ.get("DFY_HUD_HOME") or APP_DIR)
EXTS = (".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".bmp")
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], np.float32)
# 存疑区下界：在 Synthbuster 9 种生成器 108 张 + RAISE 实拍 59 张上，平衡准确率最高的阈值（见说明.txt）
DOUBT = -1.30
# GRIP 均衡二分类阈值：在 docs/grip-scores.csv 的 calibration 半（96 张，8 组各 12 张）上平衡准确率最高（0.792）；
# 在独立的 evaluation 半上 0.760（AI 召回 0.854，实拍召回 0.667），优于 LLR 0 的 0.719。tools/evaluate_clip.py 可复现。
GRIP_THRESHOLD = -1.1
CLIP_MODEL_STORE = "clipdet-v1"          # 安装程序把这份模型存一次，再硬链接到 UrsaMajor 和 Sextans
# 显卡自检：clipdet v1 在 dfy_runtime.probe_feeds() 输入上的 CPU 结果。UHD 620 的 DirectML 在这里算出 +10.8，
# 对每张图都给出约 +10.7（全判 AI），所以显卡结果必须先和它对上才用。
GPU_PROBE_LLR = (1.5720013, 0.05)
WIN_FONTS = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts")
FONT_CN = [os.path.join(WIN_FONTS, f) for f in ("msyh.ttc", "simhei.ttf", "simsun.ttc")] + ["/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"]
FONT_MONO = [os.path.join(WIN_FONTS, f) for f in ("consolab.ttf", "consola.ttf", "cour.ttf")] + ["/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"]


def find_model():
    dirs = [HOME_DIR / "模型", HOME_DIR, APP_DIR / "models", APP_DIR.parent / "模型"]
    if os.environ.get("URSAMAJOR_MODEL_DIR"):
        dirs.insert(0, Path(os.environ["URSAMAJOR_MODEL_DIR"]))
    dirs += [dfy_runtime.shared_model_dir(CLIP_MODEL_STORE), Path.home() / "DFY" / "UrsaMajor" / "模型"]
    for d in dirs:
        p = d / "clipdet.onnx"
        if p.exists():
            return p
    return None


class Detector:
    def __init__(self, path, log=None):
        # ViT-L/14 runs fastest one image at a time on the CPU; a discrete GPU takes whole tile grids.
        self.s = dfy_runtime.Model(path, cpu_batch=1, gpu_batch=16, arena=True, log=log, verify=GPU_PROBE_LLR)

    @property
    def device(self):
        return self.s.device

    @staticmethod
    def prep(im):
        """与 torchvision Resize(224, BICUBIC) + CenterCrop(224) + CLIP 归一化 一致（已逐张核对）。"""
        if im.mode != "RGB":
            im = im.convert("RGB")
        w, h = im.size
        if w <= h: nw, nh = 224, int(224 * h / w)
        else: nh, nw = 224, int(224 * w / h)
        im = im.resize((nw, nh), Image.BICUBIC)
        l = int(round((nw - 224) / 2.0)); t = int(round((nh - 224) / 2.0))
        a = (np.asarray(im.crop((l, t, l + 224, t + 224)), np.float32) / 255.0 - MEAN) / STD
        return a.transpose(2, 0, 1)

    def llr(self, ims):
        return self.s.run_batched("llr", "image", [self.prep(i) for i in ims])[:, 0].astype(float)


def verdict(v, *, balanced=False):
    if balanced:
        return ("判为AI生成", "AI") if v > GRIP_THRESHOLD else ("判为实拍", "REAL")
    if v > 0: return "判为AI生成", "AI"
    if v > DOUBT: return "存疑", "?"
    return "判为实拍", "REAL"


def p_ai(v):
    return 1.0 / (1.0 + np.exp(-v))     # LLR → 先验各 50% 时的后验概率


def tiles(im, g):
    W, H = im.size
    return [((c * W // g, r * H // g, (c + 1) * W // g, (r + 1) * H // g), f"{r+1}{c+1}") for r in range(g) for c in range(g)]


@lru_cache(maxsize=32)
def font(cands, size):
    for p in cands:
        if os.path.exists(p):
            try: return ImageFont.truetype(p, size)
            except Exception: pass
    return ImageFont.load_default()


def annotate(im, whole, tile_res, out, *, thumbnail=False, balanced=False):
    if thumbnail:
        im = im.resize((512, 512), Image.Resampling.NEAREST)
    W, H = im.size; s = max(W, H) / 1600
    fc, fm = font(tuple(FONT_CN), max(16, int(30 * s))), font(tuple(FONT_MONO), max(12, int(22 * s)))
    d = ImageDraw.Draw(im, "RGBA")
    col = {"AI": (232, 70, 46), "?": (240, 180, 40), "REAL": (70, 200, 140)}
    for (box, name), v in tile_res:
        c = col[verdict(v)[1]]; d.rectangle(box, outline=c + (200,), width=max(2, int(3 * s)))
        t = f"{name}  LLR {v:+.2f}"; d.rectangle([box[0] + 4, box[1] + 4, box[0] + 14 + d.textlength(t, font=fm), box[1] + 12 + fm.size], fill=(10, 14, 22, 170))
        d.text((box[0] + 9, box[1] + 6), t, font=fm, fill=c + (255,))
    v = whole
    cn, k = thumbnail_verdict(v) if thumbnail else verdict(v, balanced=balanced)
    c = col[k]
    t1 = f"CIFAKE-32 // {v:+.2f}" if thumbnail else f"CLIP-DET // LLR {v:+.2f}  P(AI) {p_ai(v)*100:.0f}%"
    if balanced:
        t1 = f"GRIP // LLR {v:+.2f}  T {GRIP_THRESHOLD:+.1f}"
    pad = int(12 * s) + 4; w1 = d.textlength(t1, font=fm); w2 = d.textlength(cn, font=fc)
    y0 = H - pad * 4 - fc.size
    d.rectangle([pad, y0, pad * 4 + w1 + w2, y0 + pad * 2 + fc.size], fill=(10, 14, 22, 210), outline=c + (255,), width=max(2, int(2 * s)))
    d.text((pad * 2, y0 + pad), t1, font=fm, fill=(225, 232, 240, 255))
    d.text((pad * 3 + w1, y0 + pad - int(4 * s)), cn, font=fc, fill=c + (255,))
    with atomic_output(out, mode="wb") as file:
        im.save(file, format="JPEG", quality=94)


@contextmanager
def atomic_output(destination, **open_options):
    target = Path(destination)
    tmp = NamedTemporaryFile(dir=target.parent, delete=False, **open_options)
    try:
        with tmp:
            yield tmp
        os.replace(tmp.name, target)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def list_inputs(p):
    p = Path(p)
    if p.is_file(): return [p]
    return sorted(x for x in p.rglob("*") if x.is_file() and x.suffix.lower() in EXTS and "_鉴别" not in x.stem and "鉴别输出" not in x.parts)


def annotated_names(files):
    """标注图文件名：<主名>_鉴别.jpg（与 Cetus 的 _HUD、Sextans 的 _工作站 一致）。
    同一文件夹里主名相同的输入（a.jpg 与 a.png）才带上扩展名区分：a_jpg_鉴别.jpg、a_png_鉴别.jpg。"""
    stems = Counter((f.parent, f.stem.lower()) for f in files)
    return {f: f"{f.stem}_{f.suffix[1:].lower()}_鉴别.jpg" if stems[(f.parent, f.stem.lower())] > 1
            else f"{f.stem}_鉴别.jpg" for f in files}


def thumbnail_verdict(v):
    return ("判为AI生成", "AI") if v > 0 else ("判为实拍", "REAL")


def process(inp, out, opts, log, det=None):
    thumbnail = opts.get("model", "clip") == "thumbnail"
    balanced = opts.get("model") == "clip-grip"
    grid = opts.get("grid", 0)
    if grid not in (0, 2, 3, 4) or ((thumbnail or balanced) and grid):
        raise ValueError("CIFAKE 和 GRIP 模式仅支持整图。常规 CLIP 支持 2、3、4 阶分块。")
    source = Path(inp)
    if not source.exists():
        log(f"输入不存在：{source}")
        return 0
    files = list_inputs(source)
    if not files:
        log("没有找到图片")
        return 0
    if not thumbnail and det is None:
        mp = find_model()
        if not mp:
            log("找不到 AI 鉴别模型（clipdet.onnx + 25 个 .bin）：请运行一键部署自动下载，或把“模型”文件夹放在程序旁边（或设置 URSAMAJOR_MODEL_DIR）。")
            return 0
        det = Detector(mp, log)
        log(f"推理设备：{det.device}")
    output = Path(out) if out else (source if source.is_dir() else source.parent) / "鉴别输出"
    output.mkdir(parents=True, exist_ok=True)
    # Respect custom output directories during repeated recursive scans.
    output_root = output.resolve()
    if source.is_dir() and source.resolve() in output_root.parents:
        files = [f for f in files if output_root not in f.resolve().parents]
    names = annotated_names(files)
    n = 0
    t0 = time.perf_counter()
    with atomic_output(output / "鉴别结果.csv", mode="w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.writer(fh)
        writer.writerow(["文件", "LLR", "P(AI)", "判定", "分块LLR", "模型", "CIFAKE分值"])
        for f in files:
            try:
                with Image.open(f) as original:
                    if thumbnail and original.size != (32, 32):
                        raise ValueError("此模型仅接受原生 32×32 缩略图")
                    im = ImageOps.exif_transpose(original).convert("RGB")
                tr = []
                if thumbnail:
                    v = thumbnail_score(im)
                    cn, _ = thumbnail_verdict(v)
                    summary = f"CIFAKE {v:+.2f}"
                else:
                    v = float(det.llr([im])[0])
                    cn, _ = verdict(v, balanced=balanced)
                    summary = f"LLR {v:+.2f}"
                    if grid:
                        if min(im.size) < grid:
                            raise ValueError("图片尺寸小于分块数")
                        grid_tiles = tiles(im, grid)                  # 显卡上一次算完整个网格
                        tr = list(zip(grid_tiles, (float(x) for x in det.llr([im.crop(b) for b, _ in grid_tiles]))))
                        summary += f"  分块最高 {max(value for _, value in tr):+.2f}"
                if opts.get("annotate", True):
                    dest = output / f.relative_to(source).parent if source.is_dir() else output
                    dest.mkdir(parents=True, exist_ok=True)
                    annotate(im, v, tr, dest / names[f], thumbnail=thumbnail, balanced=balanced)
                tile_values = {name: round(x, 4) for (_, name), x in tr}
                writer.writerow([str(f), "" if thumbnail else round(v, 4),
                                 "" if thumbnail else round(p_ai(v), 4), cn,
                                 json.dumps(tile_values, ensure_ascii=False) if tr else "",
                                 "CIFAKE-32" if thumbnail else ("CLIP-GRIP" if balanced else "CLIP-DET"), round(v, 4) if thumbnail else ""])
                log(f"{f.name}    {summary}    {cn}")
                n += 1
            except Exception as exc:
                log(f"{f.name} 失败：{exc}")
    log(f"完成 {n}/{len(files)} 张，用时 {time.perf_counter()-t0:.1f} 秒。结果：{output}")
    return n


HELP = ("怎么看结果：LLR 是模型给出的“像 AI 图 / 像实拍”的对数似然比。\n"
        "  LLR > 0 判为 AI 生成（论文规则）；-1.30 ~ 0 存疑；< -1.30 判为实拍。\n"
        "  实测：DALL·E、Stable Diffusion、GLIDE 抓得较准；Midjourney、Firefly、SDXL 只抓到约四分之一。\n"
        "  翻拍、重压缩、缩图都会让判断变差。这是参考数值，不是鉴定结论。\n")


def gui():
    try:
        import ctypes; ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception: pass
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox
    root = tk.Tk()
    root.title("UrsaMajor · 离线图像鉴别")
    root.geometry("860x560")
    root.minsize(630, 400)
    style = ttk.Style(root)
    style.theme_use("clam")
    paper = "#ece9d8"
    root.configure(background=paper)
    style.configure(".", background=paper, foreground="#162f4b", font=("Tahoma", 9))
    style.configure("TButton", background="#faf9ef", padding=(9, 4))
    style.configure("Run.TButton", background="#daefbc", foreground="#173a1f")
    style.map("TButton", background=[("active", "#e5f1ff")])
    header = tk.Canvas(root, height=48, background="#1554a8", highlightthickness=0)
    header.pack(fill="x")
    header.create_text(16, 24, text="UrsaMajor   /   图像鉴别", fill="white", anchor="w", font=("Tahoma", 15, "bold"))
    # Big Dipper motif on the instrument panel.
    points = [0, 5, 23, 8, 41, 18, 60, 16, 73, 33, 99, 29, 103, 13, 60, 16]
    def draw_stars(event):
        header.delete("stars")
        coords = [n + event.width - 126 if i % 2 == 0 else n for i, n in enumerate(points)]
        header.create_line(*coords, fill="#7eaedb", tags="stars")
        for x, y in zip(coords[::2], coords[1::2]):
            header.create_oval(x-2, y-2, x+2, y+2, fill="#e1efff", outline="", tags="stars")
    header.bind("<Configure>", draw_stars)
    q = queue.Queue()
    v_in, v_out = tk.StringVar(), tk.StringVar()
    v_grid = tk.StringVar(value="不分块")
    v_ann = tk.BooleanVar(value=True)
    v_model = tk.StringVar(value="原生 32×32 · CIFAKE" if os.environ.get("URSAMAJOR_DEFAULT_MODEL") == "thumbnail" else "常规照片 · CLIP")
    frm = ttk.Frame(root, padding=12)
    frm.pack(fill="both", expand=True)
    frm.columnconfigure(1, weight=1)
    ttk.Label(frm, text="图片或文件夹").grid(row=0, column=0, sticky="w")
    ttk.Entry(frm, textvariable=v_in).grid(row=0, column=1, sticky="we", padx=6)
    bf = ttk.Frame(frm); bf.grid(row=0, column=2)
    ttk.Button(bf, text="选文件夹", command=lambda: v_in.set(filedialog.askdirectory() or v_in.get())).pack(side="left")
    ttk.Button(bf, text="选图片", command=lambda: v_in.set(filedialog.askopenfilename(filetypes=[("图片", " ".join("*" + e for e in EXTS))]) or v_in.get())).pack(side="left", padx=4)
    ttk.Label(frm, text="输出目录（可选）").grid(row=1, column=0, sticky="w", pady=6)
    ttk.Entry(frm, textvariable=v_out).grid(row=1, column=1, sticky="we", padx=6)
    ttk.Button(frm, text="选择", command=lambda: v_out.set(filedialog.askdirectory() or v_out.get())).grid(row=1, column=2, sticky="w")
    of = ttk.Frame(frm); of.grid(row=2, column=1, sticky="w", pady=4)
    picker = ttk.Combobox(of, textvariable=v_model, values=["常规照片 · CLIP", "原生 32×32 · CIFAKE", "整图均衡 · GRIP"],
                          state="readonly", width=19)
    picker.pack(side="left", padx=(0, 8))
    ttk.Label(of, text="分块检测").pack(side="left")
    grids = ttk.Combobox(of, textvariable=v_grid, values=["不分块", "2×2", "3×3", "4×4"], state="readonly", width=7)
    grids.pack(side="left", padx=6)
    def switch_mode(event):
        whole_only = not v_model.get().endswith("CLIP")
        if whole_only:
            v_grid.set("不分块")
        grids.configure(state="disabled" if whole_only else "readonly")
    picker.bind("<<ComboboxSelected>>", switch_mode)
    switch_mode(None)
    ttk.Checkbutton(of, text="输出带标注的图片", variable=v_ann).pack(side="left", padx=10)
    btn = ttk.Button(frm, text="开始鉴别", style="Run.TButton"); btn.grid(row=3, column=1, sticky="w", pady=6)
    logbox = tk.Text(frm, height=12, wrap="word", background="#10243a", foreground="#c6e8ed", padx=8, pady=8, font=("Consolas", 10)); logbox.grid(row=4, column=0, columnspan=3, sticky="nsew")
    frm.rowconfigure(4, weight=1)
    log = q.put
    def pump():
        for _ in range(80):
            try:
                msg = q.get_nowait()
            except queue.Empty:
                break
            if msg is None:
                btn.state(["!disabled"])
            else:
                logbox.insert("end", msg + "\n")
        count = int(logbox.index("end-1c").split(".")[0])
        if count > 1100:
            logbox.delete("1.0", f"{count - 1000}.0")
        logbox.see("end")
        root.after(150, pump)
    state = {"det": None}
    def start():
        if not v_in.get(): messagebox.showwarning("缺少输入", "请先选图片或文件夹"); return
        g = {"不分块": 0, "2×2": 2, "3×3": 3, "4×4": 4}[v_grid.get()]
        src, dst = v_in.get(), v_out.get().strip()
        model = {"原生 32×32 · CIFAKE": "thumbnail", "整图均衡 · GRIP": "clip-grip"}.get(v_model.get(), "clip")
        if model == "clip-grip":
            log(f"GRIP 均衡二分类，整图 LLR > {GRIP_THRESHOLD:+.1f} 判为 AI。")
        opts = {"grid": g, "annotate": v_ann.get(), "model": model}
        btn.state(["disabled"])
        def work():
            try:
                if model != "thumbnail" and state["det"] is None:
                    mp = find_model()
                    if not mp: log("找不到 AI 鉴别模型（clipdet.onnx + 25 个 .bin）：请运行一键部署自动下载，或把“模型”文件夹放在程序旁边。"); return
                    log("正在加载模型（约 1.2 GB，第一次需要十几秒）…"); state["det"] = Detector(mp, log)
                    log(f"推理设备：{state['det'].device}")
                process(src, dst, opts, log, state["det"])
            except Exception: log("出错：\n" + traceback.format_exc())
            finally: q.put(None)
        threading.Thread(target=work, daemon=True).start()
    btn.configure(command=start)
    log(HELP); log("本机：" + dfy_runtime.describe()); pump(); root.mainloop()


def cli(argv):
    ap = argparse.ArgumentParser(prog="AI图像鉴别器"); ap.add_argument("src"); ap.add_argument("--out", default="")
    ap.add_argument("--model", choices=("clip", "thumbnail", "clip-grip"), default="clip")
    ap.add_argument("--grid", type=int, choices=(0, 2, 3, 4), default=0); ap.add_argument("--no-annotate", action="store_true")
    a = ap.parse_args(argv)
    if a.model != "clip" and a.grid:
        ap.error("此模式仅支持整图")
    messages = {"clip": HELP, "thumbnail": "CIFAKE 原生 32×32 专项鉴别，分值 > 0 判为 AI。",
                "clip-grip": f"GRIP 均衡二分类，整图 LLR > {GRIP_THRESHOLD:+.1f} 判为 AI。"}
    print(messages[a.model])
    return process(a.src, a.out, {"grid": a.grid, "model": a.model, "annotate": not a.no_annotate}, print)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--cli":
        raise SystemExit(0 if cli(sys.argv[2:]) else 1)
    else:
        try: gui()
        except Exception:
            msg = traceback.format_exc()
            try: (HOME_DIR / "AI图像鉴别器_错误日志.txt").write_text(msg, encoding="utf-8")
            except Exception: pass
            try:
                import ctypes; ctypes.windll.user32.MessageBoxW(None, msg[-1500:], "AI 图像鉴别器 出错", 0x10)
            except Exception: print(msg)

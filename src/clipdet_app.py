# -*- coding: utf-8 -*-
"""
AI 图像鉴别器（离线，CPU）
模型：Cozzolino, Poggi, Corvi, Nießner, Verdoliva, "Raising the Bar of AI-generated Image Detection with CLIP",
      CVPR Workshops 2024, arXiv:2312.00195；代码与线性层权重 github.com/grip-unina/ClipBased-SyntheticImageDetection
      （Apache-2.0，权重 clipdet_latent10k_plus）。主干 open_clip ViT-L/14，LAION CommonPool XL s13B b90K。
输出 LLR（对数似然比）：> 0 判为 AI 生成（论文仓库的判定规则）。
"""
import os, sys, csv, json, threading, queue, traceback, argparse, time
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

APP_DIR = Path(__file__).resolve().parent
HOME_DIR = Path(os.environ.get("DFY_HUD_HOME") or APP_DIR)
EXTS = (".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".bmp")
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], np.float32)
# 存疑区下界：在 Synthbuster 9 种生成器 108 张 + RAISE 实拍 59 张上，平衡准确率最高的阈值（见说明.txt）
DOUBT = -1.30
WIN_FONTS = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts")
FONT_CN = [os.path.join(WIN_FONTS, f) for f in ("msyh.ttc", "simhei.ttf", "simsun.ttc")] + ["/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"]
FONT_MONO = [os.path.join(WIN_FONTS, f) for f in ("consolab.ttf", "consola.ttf", "cour.ttf")] + ["/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"]


def find_model():
    for d in (HOME_DIR / "模型", HOME_DIR, APP_DIR / "models", APP_DIR.parent / "模型"):
        p = d / "clipdet.onnx"
        if p.exists():
            return p
    return None


class Detector:
    def __init__(self, path, threads=0):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads or min(2, os.cpu_count() or 1)
        so.enable_cpu_mem_arena = False
        so.add_session_config_entry("session.intra_op.allow_spinning", "0")
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.s = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])

    @staticmethod
    def prep(im):
        """与 torchvision Resize(224, BICUBIC) + CenterCrop(224) + CLIP 归一化 一致（已逐张核对）。"""
        im = im.convert("RGB"); w, h = im.size
        if w <= h: nw, nh = 224, int(224 * h / w)
        else: nh, nw = 224, int(224 * w / h)
        im = im.resize((nw, nh), Image.BICUBIC)
        l = int(round((nw - 224) / 2.0)); t = int(round((nh - 224) / 2.0))
        a = (np.asarray(im.crop((l, t, l + 224, t + 224)), np.float32) / 255.0 - MEAN) / STD
        return a.transpose(2, 0, 1)

    def llr(self, ims):
        x = np.stack([self.prep(i) for i in ims]).astype(np.float32)
        return self.s.run(["llr"], {"image": x})[0][:, 0].astype(float)


def verdict(v):
    if v > 0: return "判为AI生成", "AI"
    if v > DOUBT: return "存疑", "?"
    return "判为实拍", "REAL"


def p_ai(v):
    return 1.0 / (1.0 + np.exp(-v))     # LLR → 先验各 50% 时的后验概率


def tiles(im, g):
    W, H = im.size
    return [((c * W // g, r * H // g, (c + 1) * W // g, (r + 1) * H // g), f"{r+1}{c+1}") for r in range(g) for c in range(g)]


def font(cands, size):
    for p in cands:
        if os.path.exists(p):
            try: return ImageFont.truetype(p, size)
            except Exception: pass
    return ImageFont.load_default()


def annotate(im, whole, tile_res, out):
    W, H = im.size; s = max(W, H) / 1600
    fc, fm = font(FONT_CN, max(16, int(30 * s))), font(FONT_MONO, max(12, int(22 * s)))
    ov = Image.new("RGBA", im.size, (0, 0, 0, 0)); d = ImageDraw.Draw(ov)
    col = {"AI": (232, 70, 46), "?": (240, 180, 40), "REAL": (70, 200, 140)}
    for (box, name), v in tile_res:
        c = col[verdict(v)[1]]; d.rectangle(box, outline=c + (200,), width=max(2, int(3 * s)))
        t = f"{name}  LLR {v:+.2f}"; d.rectangle([box[0] + 4, box[1] + 4, box[0] + 14 + d.textlength(t, font=fm), box[1] + 12 + fm.size], fill=(10, 14, 22, 170))
        d.text((box[0] + 9, box[1] + 6), t, font=fm, fill=c + (255,))
    v = whole; cn, k = verdict(v); c = col[k]
    t1 = f"CLIP-DET // LLR {v:+.2f}  P(AI) {p_ai(v)*100:.0f}%"
    pad = int(12 * s) + 4; w1 = d.textlength(t1, font=fm); w2 = d.textlength(cn, font=fc)
    y0 = H - pad * 4 - fc.size
    d.rectangle([pad, y0, pad * 4 + w1 + w2, y0 + pad * 2 + fc.size], fill=(10, 14, 22, 210), outline=c + (255,), width=max(2, int(2 * s)))
    d.text((pad * 2, y0 + pad), t1, font=fm, fill=(225, 232, 240, 255))
    d.text((pad * 3 + w1, y0 + pad - int(4 * s)), cn, font=fc, fill=c + (255,))
    Image.alpha_composite(im.convert("RGBA"), ov).convert("RGB").save(out, quality=94)


def list_inputs(p):
    p = Path(p)
    if p.is_file(): return [p]
    return sorted(x for x in p.rglob("*") if x.suffix.lower() in EXTS and "_鉴别" not in x.stem and "鉴别输出" not in x.parts)


def process(inp, out, opts, log, det=None):
    mp = find_model()
    if not mp: log("找不到模型：请把“模型”文件夹放在程序旁边。"); return 0
    det = det or Detector(mp)
    files = list_inputs(inp)
    if not files: log("没有找到图片"); return 0
    out = Path(out) if out else (Path(inp) if Path(inp).is_dir() else Path(inp).parent) / "鉴别输出"
    out.mkdir(parents=True, exist_ok=True)
    rows, n, t0 = [], 0, time.time()
    for f in files:
        try:
            im = ImageOps.exif_transpose(Image.open(f)).convert("RGB")
            v = float(det.llr([im])[0])
            tr = []
            if opts.get("grid"):
                ts = tiles(im, opts["grid"]); vs = det.llr([im.crop(b) for b, _ in ts])
                tr = list(zip(ts, [float(x) for x in vs]))
            cn, _ = verdict(v)
            rows.append({"文件": str(f), "LLR": round(v, 4), "P(AI)": round(p_ai(v), 4), "判定": cn,
                         "分块": {name: round(x, 4) for (b, name), x in tr}})
            if opts.get("annotate", True): annotate(im, v, tr, out / (f.stem + "_鉴别.jpg"))
            log(f"{f.name:<42} LLR {v:+6.2f}  P(AI) {p_ai(v)*100:4.0f}%  {cn}" + (f"   分块最高 {max(x for _, x in tr):+.2f}" if tr else ""))
            n += 1
        except Exception as e:
            log(f"{f.name} 失败：{e}")
    with open(out / "鉴别结果.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh); w.writerow(["文件", "LLR", "P(AI)", "判定", "分块LLR"])
        for r in rows: w.writerow([r["文件"], r["LLR"], r["P(AI)"], r["判定"], json.dumps(r["分块"], ensure_ascii=False) if r["分块"] else ""])
    log(f"完成 {n}/{len(files)} 张，用时 {time.time()-t0:.0f} 秒。结果：{out}")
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
    root = tk.Tk(); root.title("AI 图像鉴别器 · CLIP（离线）"); root.geometry("860x600")
    q = queue.Queue(); v_in, v_out = tk.StringVar(), tk.StringVar()
    v_grid = tk.StringVar(value="不分块"); v_ann = tk.BooleanVar(value=True)
    frm = ttk.Frame(root, padding=12); frm.pack(fill="both", expand=True); frm.columnconfigure(1, weight=1)
    ttk.Label(frm, text="图片或文件夹").grid(row=0, column=0, sticky="w")
    ttk.Entry(frm, textvariable=v_in).grid(row=0, column=1, sticky="we", padx=6)
    bf = ttk.Frame(frm); bf.grid(row=0, column=2)
    ttk.Button(bf, text="选文件夹", command=lambda: v_in.set(filedialog.askdirectory() or v_in.get())).pack(side="left")
    ttk.Button(bf, text="选图片", command=lambda: v_in.set(filedialog.askopenfilename(filetypes=[("图片", " ".join("*" + e for e in EXTS))]) or v_in.get())).pack(side="left", padx=4)
    ttk.Label(frm, text="输出文件夹（留空=旁边的“鉴别输出”）").grid(row=1, column=0, sticky="w", pady=6)
    ttk.Entry(frm, textvariable=v_out).grid(row=1, column=1, sticky="we", padx=6)
    ttk.Button(frm, text="选择", command=lambda: v_out.set(filedialog.askdirectory() or v_out.get())).grid(row=1, column=2, sticky="w")
    of = ttk.Frame(frm); of.grid(row=2, column=1, sticky="w", pady=4)
    ttk.Label(of, text="分块检测").pack(side="left")
    ttk.Combobox(of, textvariable=v_grid, values=["不分块", "2×2", "3×3", "4×4"], state="readonly", width=7).pack(side="left", padx=6)
    ttk.Checkbutton(of, text="输出带标注的图片", variable=v_ann).pack(side="left", padx=10)
    btn = ttk.Button(frm, text="开始鉴别"); btn.grid(row=3, column=1, sticky="w", pady=6)
    logbox = tk.Text(frm, height=20, wrap="none", font=("Consolas", 10)); logbox.grid(row=4, column=0, columnspan=3, sticky="nsew")
    frm.rowconfigure(4, weight=1)
    log = q.put
    def pump():
        while not q.empty(): logbox.insert("end", q.get() + "\n"); logbox.see("end")
        root.after(150, pump)
    state = {"det": None}
    def start():
        if not v_in.get(): messagebox.showwarning("缺少输入", "请先选图片或文件夹"); return
        g = {"不分块": 0, "2×2": 2, "3×3": 3, "4×4": 4}[v_grid.get()]
        btn.state(["disabled"])
        def work():
            try:
                if state["det"] is None:
                    mp = find_model()
                    if not mp: log("找不到模型：请把“模型”文件夹放在程序旁边。"); return
                    log("正在加载模型（约 1.2 GB，第一次需要十几秒）…"); state["det"] = Detector(mp)
                process(v_in.get(), v_out.get().strip(), {"grid": g, "annotate": v_ann.get()}, log, state["det"])
            except Exception: log("出错：\n" + traceback.format_exc())
            finally: root.after(0, lambda: btn.state(["!disabled"]))
        threading.Thread(target=work, daemon=True).start()
    btn.configure(command=start)
    log(HELP); pump(); root.mainloop()


def cli(argv):
    ap = argparse.ArgumentParser(prog="AI图像鉴别器"); ap.add_argument("src"); ap.add_argument("--out", default="")
    ap.add_argument("--grid", type=int, default=0); ap.add_argument("--no-annotate", action="store_true")
    a = ap.parse_args(argv)
    print(HELP)
    return process(a.src, a.out, {"grid": a.grid, "annotate": not a.no_annotate}, print)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--cli":
        cli(sys.argv[2:])
    else:
        try: gui()
        except Exception:
            msg = traceback.format_exc()
            try: (HOME_DIR / "AI图像鉴别器_错误日志.txt").write_text(msg, encoding="utf-8")
            except Exception: pass
            try:
                import ctypes; ctypes.windll.user32.MessageBoxW(None, msg[-1500:], "AI 图像鉴别器 出错", 0x10)
            except Exception: print(msg)

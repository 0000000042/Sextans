# -*- coding: utf-8 -*-
"""
AI 识别框工具 (DFY HUD): offline version.
Runs real YOLO11 detection on photos (ONNX Runtime on the CPU, or a discrete GPU via DirectML; no internet needed)
and draws a red-orange recognition HUD.
Shared module: canonical copy in Cetus/src; Sextans carries an identical copy (Sextans/tools/sync_shared.py).
- Every box and confidence is a real model output; person: x.xx is the highest real confidence the model gave the person class in that image.
- Each output image gets a JSON log of the same name.
Double-click for the GUI; command-line use is also supported:
  AI识别框工具.exe --cli <input file or folder> [--out DIR] [--title TEXT] [--scene NAME] [--conf 0.25] [--show-person] [--model PATH]
Model: Ultralytics YOLO11 (AGPL-3.0); commercial use requires a separate Ultralytics licence.
"""
import json, os, sys, threading, queue, traceback, argparse, functools
from collections import Counter
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import dfy_runtime

APP_DIR = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
NAMES = ["person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"]
PERSON = 0
EXTS = (".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".bmp")
# Street-pedestrian precision mode: person-only minimum confidence, fitted per model with tools/fit_detection.py
# (best F1 on Penn-Fudan FudanPed, evaluated on the held-out PennPed half). Other models fall back to the
# YOLO11s value and say so. Re-fitted 2026-12 with dfy_runtime: yolo11s 0.81, held-out F1 0.780 -> 0.918
# (FP 148 -> 6); the general coco128 fit stays at the 0.25 default.
PEDESTRIAN_CONF = {"yolo11s.onnx": 0.81}
PEDESTRIAN_FALLBACK = 0.81


def pedestrian_threshold(model_name):
    """(threshold, calibrated) for the street-pedestrian precision mode."""
    value = PEDESTRIAN_CONF.get(Path(model_name).name.lower())
    return (value, True) if value is not None else (PEDESTRIAN_FALLBACK, False)
WIN_FONTS = os.path.join(os.environ.get("WINDIR", "C:/Windows"), "Fonts")
FONT_CANDIDATES = [os.path.join(WIN_FONTS, f) for f in ("simsun.ttc", "msmincho.ttc", "simhei.ttf", "msyh.ttc", "mingliub.ttc")] + [
    "/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"]
MONO_CANDIDATES = [os.path.join(WIN_FONTS, f) for f in ("consolab.ttf", "consola.ttf", "courbd.ttf", "cour.ttf")] + [
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"]

# ---------------- inference ----------------
class Detector:
    def __init__(self, model_path, log=None):
        self.sess = dfy_runtime.Model(model_path, log=log)          # discrete GPU if present, else tuned CPU
        self.inp = self.sess.get_inputs()[0].name
        shp = self.sess.get_inputs()[0].shape
        self.size = shp[2] if isinstance(shp[2], int) else 640
        self.model_name = Path(model_path).name

    @property
    def device(self):
        return self.sess.device

    def run(self, im, conf=0.25, iou=0.7):
        W, H = im.size; s = self.size
        r = min(s / W, s / H); nw, nh = max(1, round(W * r)), max(1, round(H * r))
        dw, dh = (s - nw) / 2, (s - nh) / 2
        py, px = int(round(dh - 0.1)), int(round(dw - 0.1))       # same rounding as Ultralytics LetterBox
        arr = resize_linear(np.asarray(im), nw, nh)
        x = np.full((1, 3, s, s), 114, dtype=np.float32)
        x[0, :, py:py + nh, px:px + nw] = arr.transpose(2, 0, 1)
        x /= 255.0
        out = self.sess.run(None, {self.inp: x})[0][0]          # (84, N)
        boxes, scores = out[:4].T, out[4:].T                    # (N,4) cx cy w h ; (N,80)
        person_max = float(scores[:, PERSON].max())
        cls = scores.argmax(1); cf = scores[np.arange(len(cls)), cls]
        keep = cf >= conf
        boxes, cls, cf = boxes[keep], cls[keep], cf[keep]
        if len(cf) == 0:
            return [], person_max
        xyxy = np.stack([boxes[:, 0] - boxes[:, 2] / 2, boxes[:, 1] - boxes[:, 3] / 2,
                         boxes[:, 0] + boxes[:, 2] / 2, boxes[:, 1] + boxes[:, 3] / 2], 1)
        xyxy[:, [0, 2]] = (xyxy[:, [0, 2]] - px) / r
        xyxy[:, [1, 3]] = (xyxy[:, [1, 3]] - py) / r
        xyxy[:, [0, 2]] = xyxy[:, [0, 2]].clip(0, W); xyxy[:, [1, 3]] = xyxy[:, [1, 3]].clip(0, H)
        dets = []
        for c in np.unique(cls):
            idx = np.where(cls == c)[0]
            for k in nms(xyxy[idx], cf[idx], iou):
                i = idx[k]; dets.append((NAMES[int(c)], float(cf[i]), xyxy[i].tolist()))
        dets.sort(key=lambda d: -d[1])
        return dets[:300], person_max

def resize_linear(a, nw, nh):
    """Bilinear resize matching OpenCV INTER_LINEAR (half-pixel centres, no anti-aliasing), so results match Ultralytics."""
    H, W = a.shape[:2]
    if (W, H) == (nw, nh): return a
    fx = (np.arange(nw) + 0.5) * (W / nw) - 0.5; fy = (np.arange(nh) + 0.5) * (H / nh) - 0.5
    fx = np.clip(fx, 0, W - 1); fy = np.clip(fy, 0, H - 1)
    x0 = np.floor(fx).astype(int); y0 = np.floor(fy).astype(int)
    x1 = np.minimum(x0 + 1, W - 1); y1 = np.minimum(y0 + 1, H - 1)
    wx = (fx - x0)[None, :, None]; wy = (fy - y0)[:, None, None]
    result = np.empty((nh, nw, a.shape[2]), dtype=np.uint8)
    for start in range(0, nh, 32):
        rows = slice(start, start + 32)
        upper = y0[rows, None]
        lower = y1[rows, None]
        top = a[upper, x0] * (1 - wx) + a[upper, x1] * wx
        bot = a[lower, x0] * (1 - wx) + a[lower, x1] * wx
        result[rows] = np.round(top * (1 - wy[rows]) + bot * wy[rows])
    return result

def nms(b, s, thr):
    order = s.argsort()[::-1]; keep = []
    area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    while order.size:
        i = order[0]; keep.append(i)
        xx1 = np.maximum(b[i, 0], b[order[1:], 0]); yy1 = np.maximum(b[i, 1], b[order[1:], 1])
        xx2 = np.minimum(b[i, 2], b[order[1:], 2]); yy2 = np.minimum(b[i, 3], b[order[1:], 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        ov = inter / (area[i] + area[order[1:]] - inter + 1e-9)
        order = order[1:][ov <= thr]
    return keep

# ---------------- drawing ----------------
def pick_font(cands, size, override=None):
    for p in ([override] if override else []) + cands:
        if p and os.path.exists(p):
            try: return ImageFont.truetype(p, size)
            except OSError: continue
    try: return ImageFont.load_default(size)
    except TypeError: return ImageFont.load_default()

def hex2rgb(h):
    h = h.strip().removeprefix("#")
    if len(h) != 6 or any(c not in "0123456789abcdefABCDEF" for c in h):
        raise ValueError("颜色应为 #RRGGBB")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))

def tsize(d, s, f):
    l, t, r, b = d.textbbox((0, 0), s, font=f); return r - l, b - t

def draw_box(d, xyxy, color, w, cn, en, f_cn, f_mono, W, H):
    x1, y1, x2, y2 = [int(v) for v in xyxy]
    d.rectangle([x1, y1, x2, y2], outline=color + (150,), width=max(1, w // 2))
    L = max(12, int(min(x2 - x1, y2 - y1) * 0.12))
    for cx, cy, dx, dy in [(x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)]:
        d.line([cx, cy, cx + dx * L, cy], fill=color + (255,), width=w)
        d.line([cx, cy, cx, cy + dy * L], fill=color + (255,), width=w)
    mx, my = (x1 + x2) // 2, (y1 + y2) // 2; c = max(8, L // 2)
    d.line([mx - c, my, mx + c, my], fill=color + (220,), width=max(1, w // 2))
    d.line([mx, my - c, mx, my + c], fill=color + (220,), width=max(1, w // 2))
    pad = max(6, w * 3)
    cw, ch = tsize(d, cn, f_cn) if cn else (0, 0)
    ew, eh = tsize(d, en, f_mono)
    bh = max(ch, eh) + pad * 2; bw = (cw + pad * 3 if cn else pad) + ew + pad
    bx, by = x1, y1 - bh - w
    if by < 0: by = y1 + w
    bx = max(0, min(bx, W - bw))
    d.rectangle([bx, by, bx + bw, by + bh], fill=color + (235,))
    x = bx + pad
    if cn:
        d.text((x, by + (bh - ch) // 2 - 2), cn, font=f_cn, fill=(255, 255, 255, 255)); x += cw + pad * 2
    d.text((x, by + (bh - eh) // 2 - 2), en, font=f_mono, fill=(255, 235, 225, 255))

def vertical_title(d, text, font, W, H, color):
    x = int(W * 0.80); y = int(H * 0.15); step = int(font.size * 1.08)
    d.line([x - int(font.size * 0.45), y, x - int(font.size * 0.45), y + step * len(text)], fill=color + (255,), width=3)
    for ch in text:
        d.text((x, y), ch, font=font, fill=(245, 245, 240, 255)); y += step


# ---------------- 原生性（Milovanović–Rajković 小波统计复杂度） ----------------
def region_patch(im, xyxy, size):
    """原始分辨率下、区域中心的 size×size 方块（不缩放：缩放本身会改变复杂度）。"""
    x1, y1, x2, y2 = [int(round(v)) for v in xyxy]
    if min(x2 - x1, y2 - y1) < size: return None
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    l, t = max(0, cx - size // 2), max(0, cy - size // 2)
    l, t = min(l, im.width - size), min(t, im.height - size)
    return im.crop((l, t, l + size, t + size)), (l, t, l + size, t + size)

def load_regions(path):
    """可选：照片旁的 <文件名>_regions.json，[{"name": "AI图1", "xyxy": [x1,y1,x2,y2]}, ...]"""
    f = path.with_name(path.stem + "_regions.json")
    if not f.exists(): return []
    try: return [(r.get("name", f"R{i+1}"), [float(v) for v in r["xyxy"]]) for i, r in enumerate(json.load(open(f, encoding="utf-8")))]
    except Exception: return []

def originality(im, dets, path, o, log):
    import wavecomplexity as wc
    regs = []
    if o["regions"] in ("boxes", "both"):
        regs += [(n, b, "det", c) for n, c, b in dets]
    elif o["regions"] == "grid":
        ps = sorted([x for x in dets if x[0] == "person"], key=lambda x: -x[1])[:1]   # 只取模特本人作参照
        regs += [(n, b, "det", c) for n, c, b in ps]
    if o["regions"] in ("grid", "both"):
        g = o.get("grid", 3); W, H = im.size
        regs += [(f"G{r+1}{c+1}", [c * W / g, r * H / g, (c + 1) * W / g, (r + 1) * H / g], "grid", None) for r in range(g) for c in range(g)]
    regs += [(n, b, "manual", None) for n, b in load_regions(path)]
    res = []
    for name, b, kind, conf in regs:
        pr = region_patch(im, b, o["size"])
        if pr is None:
            res.append({"name": name, "kind": kind, "xyxy": b, "skipped": f"区域短边小于 {o['size']} px"}); continue
        patch, box = pr
        r = wc.analyse(patch, size=o["size"], channels="Y" if o["mode"] == "fast" else (0, 1, 2))
        res.append({"name": name, "kind": kind, "conf": conf, "xyxy": b, "patch": box, "C": r["C"], "optimal": r["optimal"],
                    "tau": r["tau"], "local": r["local"], "orient": r["orient"], "table": r["table"]})
        log(f"   {name:<12} C={r['C']:.4f}  最优小波 {r['optimal']:<8} τ={r['tau']}")
    # 参照 = 置信度最高、且足够大可以分析的那个 person 框（即模特本人）
    ref = sorted([x for x in res if "C" in x and x["name"] == "person"], key=lambda x: -(x["conf"] or 0))
    refC = ref[0]["C"] if ref else None
    if ref: ref[0]["reference"] = True
    for x in res:
        if "C" in x and refC is not None: x["delta_vs_person"] = x["C"] - refC
    return res, refC

def annotate(det, path, out_dir, opts, cmap, log):
    im = Image.open(path)
    try:
        from PIL import ImageOps; im = ImageOps.exif_transpose(im)
    except Exception: pass
    im = im.convert("RGB"); W, H = im.size
    dets, pmax = det.run(im, conf=opts["conf"])
    person_floor = pedestrian_threshold(det.model_name)[0] if opts.get("pedestrian_precision") else 0.0
    if person_floor:
        dets = [row for row in dets if row[0] != "person" or row[1] >= person_floor]
    color = hex2rgb(opts["color"]); s = max(W, H) / 1600; w = max(2, int(3 * s))
    f_cn = pick_font(FONT_CANDIDATES, max(14, int(26 * s)))
    f_mono = pick_font(MONO_CANDIDATES, max(12, int(20 * s)))
    f_title = pick_font(FONT_CANDIDATES, max(24, int(64 * s)))
    ov = Image.new("RGBA", im.size, (0, 0, 0, 0)); d = ImageDraw.Draw(ov)
    shown = [x for x in dets if x[0] != "person" or opts["show_person"]]
    orig, refC = ([], None)
    if opts.get("orig"):
        log(f"{path.name}：原生性分析中（每个区域约半分钟到一分钟）…")
        orig, refC = originality(im, dets, path, opts["orig"], log)
    def otag(name, b):
        for x in orig:
            if x["name"] == name and x["xyxy"] == b and "C" in x:
                t = f" | C {x['C']:.3f} τ{x['tau']}"
                if "delta_vs_person" in x and name != "person": t += f" Δ{x['delta_vs_person']:+.3f}"
                return t, x
        return "", None
    def verdict(x):
        if x is None or refC is None or x.get("reference"): return "·参照" if x is not None and x.get("reference") else ""
        return "·原" if x["C"] >= refC else "·摹"
    for name, c, b in shown:
        t, x = otag(name, b)
        en = (f"person: {c:.2f}" if name == "person" else f"{name}: {c:.2f} | person: {pmax:.2f}") + t
        draw_box(d, b, color, w, cmap.get(name, "") + verdict(x), en, f_cn, f_mono, W, H)
    for x in orig:
        if x["kind"] in ("grid", "manual") and "C" in x:
            en = f"{x['name']} | C {x['C']:.3f} τ{x['tau']}" + (f" Δ{x['delta_vs_person']:+.3f}" if "delta_vs_person" in x else "")
            if x["kind"] == "grid":
                l, t_, r_, b_ = x["patch"]
                d.rectangle([l, t_, r_, b_], outline=color + (110,), width=max(1, w // 2))
                l1 = f"{x['name']} C {x['C']:.3f} τ{x['tau']}"
                l2 = f"Δ{x['delta_vs_person']:+.3f}" if "delta_vs_person" in x else x["optimal"]
                vt = verdict(x).strip("·")
                w1, h1 = tsize(d, l1, f_mono); w2, _ = tsize(d, l2, f_mono); vw = tsize(d, vt, f_cn)[0] + 10 if vt else 0
                bw_ = max(w1, w2 + vw); lh = int(h1 * 1.5)
                tx = max(0, min(l + 4, W - bw_ - 8)); ty = t_ + 4
                d.rectangle([tx - 4, ty - 3, tx + bw_ + 4, ty + lh * 2 + 2], fill=(10, 14, 22, 160))
                d.text((tx, ty), l1, font=f_mono, fill=color + (255,))
                d.text((tx, ty + lh), l2, font=f_mono, fill=color + (255,))
                if vt: d.text((tx + w2 + 10, ty + lh - 4), vt, font=f_cn, fill=(255, 255, 255, 255))
            else:
                draw_box(d, x["xyxy"], color, w, x["name"] + verdict(x), en, f_cn, f_mono, W, H)
    hud = f"YOLO11 // {opts['scene']}  |  OBJ: {len([x for x in shown if x[0] != 'person'])}  "
    if opts.get("orig"): hud += f"|  W-HMT C_ref: {refC:.3f}  " if refC is not None else "|  W-HMT  "
    hw, hh = tsize(d, hud, f_mono); ptxt = f"person: {pmax:.2f}"; pw, _ = tsize(d, ptxt, f_mono)
    pad = int(10 * s) + 4
    d.rectangle([pad, pad, pad + hw + pw + pad * 4, pad + hh + pad * 2], fill=(10, 14, 22, 200), outline=(200, 210, 225, 160), width=max(1, w // 2))
    d.text((pad * 2, pad * 2 - 2), hud, font=f_mono, fill=(220, 228, 240, 255))
    rx = pad * 2 + hw + pad
    d.rectangle([rx - pad // 2, pad + 3, rx + pw + pad // 2, pad + hh + pad * 2 - 3], fill=color + (240,))
    d.text((rx, pad * 2 - 2), ptxt, font=f_mono, fill=(255, 255, 255, 255))
    if opts["title"]: vertical_title(d, opts["title"], f_title, W, H, color)
    im.paste(ov, mask=ov.getchannel("A"))
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = output_stem(path)
    im.save(out_dir / (stem + "_HUD.jpg"), quality=95)
    json.dump({"file": path.name, "model": det.model_name, "conf_threshold": opts["conf"], "person_max_conf": round(pmax, 4),
               "person_threshold": max(person_floor, opts["conf"]),
               "detections": [{"class": n, "conf": round(c, 4), "xyxy": [round(v, 1) for v in b]} for n, c, b in dets],
               "originality": {"method": "wavelet hidden Markov tree statistical complexity (Milovanović & Rajković 2013; Rajković & Milovanović 2015)",
                               "settings": opts.get("orig"), "reference_person_C": refC, "regions": orig} if opts.get("orig") else None},
              open(out_dir / (stem + "_HUD.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    log(f"{path.name}  →  {len(dets)} 个框，person 最高 {pmax:.3f}")

def list_inputs(p):
    p = Path(p)
    if p.is_file(): return [p]
    return sorted(x for x in p.iterdir() if x.suffix.lower() in EXTS and not x.stem.endswith("_HUD"))

@functools.lru_cache(maxsize=32)
def _stem_counts(folder, _mtime_ns):
    return Counter(p.stem.lower() for p in Path(folder).iterdir() if p.suffix.lower() in EXTS)

def output_stem(path):
    """Stem for result files: <stem>, or <stem>_<ext> when the same folder also holds another image with that stem
    (a.jpg + a.png) so the two results do not overwrite each other. Same rule as UrsaMajor's annotated_names."""
    path = Path(path)
    try: counts = _stem_counts(str(path.parent), path.parent.stat().st_mtime_ns)
    except OSError: return path.stem
    return f"{path.stem}_{path.suffix[1:].lower()}" if counts[path.stem.lower()] > 1 else path.stem

HOME_DIR = Path(os.environ.get("DFY_HUD_HOME") or (Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else APP_DIR.parent))

def find_models():
    dirs = (HOME_DIR / "models", HOME_DIR, APP_DIR / "models", APP_DIR)
    models = [p for d in dirs for p in sorted(d.glob("*.onnx"))]
    if os.environ.get("CETUS_MODEL_DIR"):
        models.extend(sorted(Path(os.environ["CETUS_MODEL_DIR"]).glob("yolo*.onnx")))
    models = list(dict.fromkeys(models))
    return sorted(models, key=lambda p: p.name.lower() != "yolo11s.onnx")

def load_labels():
    for p in [HOME_DIR / "label_map.json", APP_DIR / "label_map.json"]:
        if p.exists():
            try: return json.load(open(p, encoding="utf-8"))
            except Exception: pass
    return {}

def process(inp, out, opts, model, log, *, strict=False):
    files = list_inputs(inp)
    if not files:
        if strict: raise ValueError("没有找到图片（支持 jpg/png/webp/tif/bmp）")
        log("没有找到图片（支持 jpg/png/webp/tif/bmp）"); return 0
    det = Detector(model, log); cmap = load_labels()
    out = Path(out) if out else (Path(inp) if Path(inp).is_dir() else Path(inp).parent) / "HUD输出"
    log(f"模型 {det.model_name} · {det.device}，共 {len(files)} 张，输出到：{out}")
    if opts.get("pedestrian_precision"):
        floor, calibrated = pedestrian_threshold(det.model_name)
        log(f"街景行人高精度：person ≥ {floor:.2f}" + ("" if calibrated else f"（{det.model_name} 未校准，沿用 YOLO11s 的值）"))
    n = 0
    for f in files:
        try: annotate(det, f, out, opts, cmap, log); n += 1
        except Exception as e: log(f"{f.name} 处理失败：{e}")
    log(f"完成：{n}/{len(files)} 张")
    if strict and n != len(files):
        raise RuntimeError(f"{len(files) - n} 张处理失败")
    return n

# ---------------- GUI ----------------
def gui():
    try:
        import ctypes; ctypes.windll.shcore.SetProcessDpiAwareness(1)   # sharp text on high-DPI screens
    except Exception: pass
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox
    root = tk.Tk(); root.title("Cetus · AI 识别框工具")
    scale = root.winfo_fpixels("1i") / 96
    width = min(root.winfo_screenwidth() - 40, round(880 * scale))
    height = min(root.winfo_screenheight() - 100, round(600 * scale))
    root.geometry(f"{width}x{height}")
    style = ttk.Style(root)
    style.theme_use("clam")
    style.configure(".", background="#ece9d8", foreground="#17263a")
    style.configure("TButton", padding=(7, 3))
    style.configure("Run.TButton", background="#24733e", foreground="white")
    style.map("Run.TButton", background=[("active", "#31854d"), ("disabled", "#748877")])
    tk.Label(root, text="Cetus  /  离线识别工作站", anchor="w", padx=12, pady=5,
             background="#2159a8", foreground="white", font=("Tahoma", 11, "bold")).pack(fill="x")
    q = queue.Queue()
    v = {k: tk.StringVar(value=d) for k, d in [("inp", ""), ("out", ""), ("scene", "GATE"), ("title", ""), ("conf", "0.25"), ("color", "#E8462E")]}
    sp = tk.BooleanVar(value=False)
    models = find_models(); mv = tk.StringVar(value=models[0].name if models else "")
    frm = ttk.Frame(root, padding=12); frm.pack(fill="both", expand=True)
    def row(r, label, key, btn=None):
        ttk.Label(frm, text=label).grid(row=r, column=0, sticky="w", pady=4)
        ttk.Entry(frm, textvariable=v[key], width=62).grid(row=r, column=1, sticky="we", pady=4)
        if btn: ttk.Button(frm, text=btn[0], command=btn[1]).grid(row=r, column=2, padx=4)
    def pick_dir():
        p = filedialog.askdirectory(title="选择空镜头照片文件夹")
        if p: v["inp"].set(p)
    def pick_file():
        p = filedialog.askopenfilename(title="选择单张照片", filetypes=[("图片", "*.jpg *.jpeg *.png *.webp *.tif *.tiff *.bmp")])
        if p: v["inp"].set(p)
    def pick_out():
        p = filedialog.askdirectory(title="选择输出文件夹")
        if p: v["out"].set(p)
    row(0, "输入文件夹", "inp", ("选文件夹", pick_dir))
    ttk.Button(frm, text="或选单张照片", command=pick_file).grid(row=1, column=2, padx=4, sticky="w")
    row(2, "输出文件夹（可留空）", "out", ("选择", pick_out))
    row(3, "场景名（左上角）", "scene"); row(4, "竖排标题（可留空）", "title")
    row(5, "最低置信度", "conf"); row(6, "HUD 颜色", "color")
    ttk.Label(frm, text="模型").grid(row=7, column=0, sticky="w", pady=4)
    ttk.Combobox(frm, textvariable=mv, values=[m.name for m in models], state="readonly", width=40).grid(row=7, column=1, sticky="w")
    person_row = ttk.Frame(frm); person_row.grid(row=8, column=1, sticky="w", pady=4)
    ttk.Checkbutton(person_row, text="显示行人框", variable=sp).pack(side="left")
    ped = tk.BooleanVar(value=False)
    ttk.Checkbutton(person_row, text="街景行人高精度（person 用校准阈值）", variable=ped,
                    command=lambda: sp.set(True) if ped.get() else None).pack(side="left", padx=8)
    ov_on = tk.BooleanVar(value=False); ov_mode = tk.StringVar(value="快速（亮度）"); ov_reg = tk.StringVar(value="识别框+网格")
    ov_size = tk.StringVar(value="256")
    of = ttk.Frame(frm); of.grid(row=9, column=0, columnspan=3, sticky="w", pady=2)
    ttk.Checkbutton(of, text="原生性分析（小波复杂度）", variable=ov_on).pack(side="left")
    ttk.Combobox(of, textvariable=ov_mode, values=["快速（亮度）", "精确（RGB，论文原法）"], state="readonly", width=18).pack(side="left", padx=4)
    ttk.Combobox(of, textvariable=ov_reg, values=["识别框+网格", "只用识别框", "只用网格"], state="readonly", width=11).pack(side="left", padx=4)
    ttk.Label(of, text="方块").pack(side="left"); ttk.Combobox(of, textvariable=ov_size, values=["256", "512"], state="readonly", width=5).pack(side="left")
    logbox = tk.Text(frm, height=7, wrap="word", background="#101d2e", foreground="#cae7d2",
                     font=("Consolas", 10), padx=8, pady=5)
    logbox.grid(row=11, column=0, columnspan=3, sticky="nsew", pady=(8, 0))
    frm.columnconfigure(1, weight=1); frm.rowconfigure(11, weight=1)
    def log(m): q.put(m)
    def pump():
        while not q.empty():
            msg = q.get()
            if msg is None:
                btn.state(["!disabled"])
            else:
                logbox.insert("end", msg + "\n"); logbox.see("end")
        root.after(150, pump)
    btn = ttk.Button(frm, text="开始识别", style="Run.TButton", command=lambda: start())
    btn.grid(row=10, column=1, sticky="w", pady=8)
    def open_labels():
        p = HOME_DIR / "label_map.json"
        if not p.exists(): p = APP_DIR / "label_map.json"
        try: os.startfile(str(p))
        except Exception as e: messagebox.showinfo("中文标签表", f"标签表位置：{p}\n{e}")
    ttk.Button(frm, text="编辑中文标签表", command=open_labels).grid(row=10, column=2, sticky="w", pady=8)
    def start():
        if not v["inp"].get(): messagebox.showwarning("缺少输入", "请先选择照片文件夹或单张照片"); return
        try:
            conf = float(v["conf"].get()); hex2rgb(v["color"].get())
            if not 0 <= conf <= 1: raise ValueError("conf")
        except Exception: messagebox.showwarning("参数错误", "置信度要是 0–1 的数字，颜色写成 #RRGGBB"); return
        model = next((m for m in models if m.name == mv.get()), None)
        if not model: messagebox.showerror("没有模型", "models 文件夹里没有 .onnx 模型"); return
        opts = {"conf": conf, "color": v["color"].get(), "scene": v["scene"].get() or "GATE", "title": v["title"].get().strip(), "show_person": sp.get()}
        if ov_on.get():
            opts["orig"] = {"mode": "fast" if ov_mode.get().startswith("快速") else "exact",
                            "regions": {"识别框+网格": "both", "只用识别框": "boxes", "只用网格": "grid"}[ov_reg.get()],
                            "size": int(ov_size.get()), "grid": 3}
        opts["pedestrian_precision"] = ped.get()
        inp, out = v["inp"].get(), v["out"].get().strip()
        btn.state(["disabled"])
        def work():
            try: process(inp, out, opts, model, log)
            except Exception: log("出错：\n" + traceback.format_exc())
            finally: q.put(None)
        threading.Thread(target=work, daemon=True).start()
    log("说明：所有框和数字都来自 YOLO11 在你照片上的真实推理；person 显示的是模型给人这一类的最高置信度。")
    log("每张输出图旁会生成同名 JSON 记录。中文标签可改程序旁的 label_map.json。")
    log("本机：" + dfy_runtime.describe())
    pump(); root.mainloop()

def cli(argv):
    ap = argparse.ArgumentParser(prog="AI识别框工具")
    ap.add_argument("src"); ap.add_argument("--out", default="")
    ap.add_argument("--model", default=""); ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--title", default=""); ap.add_argument("--scene", default="GATE")
    ap.add_argument("--color", default="#E8462E"); ap.add_argument("--show-person", action="store_true")
    ap.add_argument("--pedestrian-precision", action="store_true", help="person-only calibrated minimum (YOLO11s: 0.81)")
    ap.add_argument("--orig", choices=["fast", "exact"], help="原生性分析")
    ap.add_argument("--regions", choices=["both", "boxes", "grid"], default="both"); ap.add_argument("--size", type=int, default=256)
    a = ap.parse_args(argv)
    model = a.model or (find_models()[0] if find_models() else "")
    if not model or not Path(model).is_file(): ap.error("未找到 ONNX 模型，请指定 --model 文件路径")
    if not 0 <= a.conf <= 1: ap.error("--conf must be between 0 and 1")
    try: hex2rgb(a.color)
    except ValueError as exc: ap.error(str(exc))
    opts = {"conf": a.conf, "color": a.color, "scene": a.scene, "title": a.title, "show_person": a.show_person,
            "pedestrian_precision": a.pedestrian_precision}
    if a.orig: opts["orig"] = {"mode": a.orig, "regions": a.regions, "size": a.size, "grid": 3}
    try:
        process(a.src, a.out, opts, model, print, strict=True)
    except (OSError, ValueError, RuntimeError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    return 0

def compare(argv):
    """成对比较（论文 2015 的做法）：两张图的全局复杂度表，7 种小波，RGB 各通道。"""
    import wavecomplexity as wc
    ap = argparse.ArgumentParser(prog="AI识别框工具 --compare"); ap.add_argument("a"); ap.add_argument("b")
    ap.add_argument("--size", type=int, default=512); ap.add_argument("--fast", action="store_true")
    a = ap.parse_args(argv)
    rs = []
    for p in (a.a, a.b):
        im = Image.open(p).convert("RGB")
        pr = region_patch(im, [0, 0, im.width, im.height], a.size)
        if pr is None: print(f"{p} 短边小于 {a.size}px"); return 1
        r = wc.analyse(pr[0], size=a.size, channels="Y" if a.fast else (0, 1, 2)); rs.append(r)
    print("wavelet   " + "  ".join(f"{w:>8}" for w in wc.WAVELETS))
    for p, r in zip((a.a, a.b), rs):
        print(f"{Path(p).name[:30]:<30}\n          " + "  ".join(f"{r['table'][w]:8.4f}" for w in wc.WAVELETS) + f"   最优 {r['optimal']} C={r['C']:.4f} τ={r['tau']}")
    hi = 0 if rs[0]["C"] >= rs[1]["C"] else 1
    print(f"按论文判据（全局复杂度较高者为原作）：{Path((a.a, a.b)[hi]).name}")

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--cli":
        sys.exit(cli(sys.argv[2:]))
    elif len(sys.argv) > 1 and sys.argv[1] == "--compare":
        sys.exit(compare(sys.argv[2:]))
    else:
        try:
            gui()
        except Exception:
            import traceback
            msg = traceback.format_exc()
            try: (HOME_DIR / "AI识别框工具_错误日志.txt").write_text(msg, encoding="utf-8")
            except Exception: pass
            try:
                import ctypes; ctypes.windll.user32.MessageBoxW(None, msg[-1500:], "AI 识别框工具 出错", 0x10)
            except Exception: print(msg)

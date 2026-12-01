# -*- coding: utf-8 -*-
"""
参数化渲染器：把 YOLO 识别框、CLIP 鉴别结果、原生性分析结果，按“样式”画到图上。
默认样式 = 原版 AI识别框工具 / AI图像鉴别器 的画法；所有尺寸以 1600px 长边为基准，随图片等比缩放，
所以预览（缩小图）与导出（原图）看起来完全一致。
"""
import os
from PIL import Image, ImageDraw, ImageFont

WIN_FONTS = os.path.join(os.environ.get("WINDIR", "C:/Windows"), "Fonts")
CN_FONTS = {"宋体": "simsun.ttc", "黑体": "simhei.ttf", "微软雅黑": "msyh.ttc", "楷体": "simkai.ttf", "仿宋": "simfang.ttf"}
CN_FALLBACK = ["simsun.ttc", "msmincho.ttc", "simhei.ttf", "msyh.ttc", "mingliub.ttc"]
MONO_FONTS = ["consolab.ttf", "consola.ttf", "courbd.ttf", "cour.ttf"]
DOUBT = -1.30
GRIP_THRESHOLD = -1.1

DEFAULT_STYLE = {
    # 识别框
    "color": "#E8462E", "variant": "corners", "line_w": 3.0, "frame_alpha": 59, "corner_len": 12,
    "corner_alpha": 100, "fill_alpha": 0, "cross": True, "cross_alpha": 86, "box_scale": 100,
    # 标签
    "font_cn": "宋体", "label_size": 26, "mono_size": 20, "label_alpha": 92, "label_pos": "above",
    "text_color": "#FFFFFF", "en_color": "#FFEBE1",
    "show_cn": True, "show_en": True, "show_pmax": True, "show_dims": False,
    # 识别
    "conf": 0.25, "show_person": False, "pedestrian_profile": False,
    # HUD
    "show_hud": True, "scene": "GATE", "hud_alpha": 78, "title": "", "title_size": 64, "master_alpha": 100,
    # AI 鉴别
    "clip_panel": True, "clip_tiles": True, "clip_pos": "bl", "clip_alpha": 82, "tile_alpha": 78,
    "col_ai": "#E8462E", "col_doubt": "#F0B428", "col_real": "#46C88C", "grid": 0, "grip_balanced": False,
    # 原生性
    "orig_show": True,
}

PRESETS = {
    "DFY 橙红（原版）": {},
    "军用绿 HUD": {"color": "#39FF6A", "en_color": "#D8FFE0", "text_color": "#06210E", "label_alpha": 85, "frame_alpha": 45,
                 "variant": "corners", "font_cn": "黑体", "cross": True},
    "赛博青": {"color": "#00E5FF", "en_color": "#E0FBFF", "text_color": "#00222A", "variant": "dashed", "frame_alpha": 70,
             "fill_alpha": 8, "font_cn": "微软雅黑"},
    "琥珀终端": {"color": "#FFB000", "en_color": "#2A1800", "text_color": "#2A1800", "variant": "solid", "line_w": 2.0,
             "frame_alpha": 90, "label_alpha": 96, "cross": False, "font_cn": "黑体"},
    "品红霓虹": {"color": "#FF2BD6", "en_color": "#FFE6FA", "variant": "corners_only", "corner_len": 20, "line_w": 4.0,
             "cross": True, "label_alpha": 70},
    "极简白": {"color": "#FFFFFF", "en_color": "#222222", "text_color": "#111111", "variant": "solid", "line_w": 1.5,
            "frame_alpha": 85, "cross": False, "label_alpha": 88, "font_cn": "微软雅黑", "hud_alpha": 55},
}

_font_cache = {}


def _font(cands, size):
    key = (tuple(cands), size)
    if key in _font_cache: return _font_cache[key]
    f = None
    for p in cands:
        p = p if os.path.isabs(p) else os.path.join(WIN_FONTS, p)
        if os.path.exists(p):
            try: f = ImageFont.truetype(p, size); break
            except OSError: continue
    if f is None:
        try: f = ImageFont.load_default(size)
        except TypeError: f = ImageFont.load_default()
    _font_cache[key] = f
    return f


def hex2rgb(h):
    h = h.strip().lstrip("#")
    if len(h) == 3: h = "".join(c * 2 for c in h)
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def tsize(d, s, f):
    l, t, r, b = d.textbbox((0, 0), s, font=f)
    return r - l, b - t


def verdict(v):
    if v > 0: return "判为AI生成", "AI"
    if v > DOUBT: return "存疑", "?"
    return "判为实拍", "REAL"


def p_ai(v):
    import math
    return 1.0 / (1.0 + math.exp(-v))


def whole_verdict(v, style):
    if style.get("grip_balanced"):
        return ("判为AI生成", "AI") if v > GRIP_THRESHOLD else ("判为实拍", "REAL")
    return verdict(v)


def whole_score_text(v, style):
    if style.get("grip_balanced"):
        return f"GRIP // LLR {v:+.2f}  CUT {GRIP_THRESHOLD:+.2f}"
    return f"LLR {v:+.2f}  P(AI) {p_ai(v)*100:.0f}%"


class Ctx:
    """一次绘制的上下文：k = 绘制图相对原图的缩放；s = 原图长边/1600。"""

    def __init__(self, full_size, k, style):
        self.W0, self.H0 = full_size
        self.k = k
        self.s = max(full_size) / 1600
        self.st = style
        self.W, self.H = int(round(self.W0 * k)), int(round(self.H0 * k))

    def px(self, ref, minimum=1):            # 原版：max(min, int(ref*s))，再缩到预览尺寸
        return max(1, int(round(max(minimum, ref * self.s) * self.k)))

    def a(self, pct):                         # 百分比透明度 × 整体透明度
        return max(0, min(255, int(round(255 * pct / 100 * self.st["master_alpha"] / 100))))

    def box(self, xyxy, scale=True):
        x1, y1, x2, y2 = xyxy
        if scale and self.st["box_scale"] != 100:
            f = self.st["box_scale"] / 100; cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            hw, hh = (x2 - x1) / 2 * f, (y2 - y1) / 2 * f
            x1, x2 = max(0, cx - hw), min(self.W0, cx + hw); y1, y2 = max(0, cy - hh), min(self.H0, cy + hh)
        return [int(round(v * self.k)) for v in (x1, y1, x2, y2)]

    def fonts(self):
        st = self.st
        cn = [CN_FONTS.get(st["font_cn"], "simsun.ttc")] + CN_FALLBACK
        return (_font(cn, self.px(st["label_size"], 14)), _font(MONO_FONTS, self.px(st["mono_size"], 12)),
                _font(cn, self.px(st["title_size"], 24)))


def _dash(d, p0, p1, fill, width, on, off):
    import math
    (x0, y0), (x1, y1) = p0, p1
    L = math.hypot(x1 - x0, y1 - y0)
    if L == 0: return
    ux, uy = (x1 - x0) / L, (y1 - y0) / L; t = 0
    while t < L:
        e = min(t + on, L)
        d.line([x0 + ux * t, y0 + uy * t, x0 + ux * e, y0 + uy * e], fill=fill, width=width); t = e + off


def draw_box(d, c, xyxy, cn, en, highlight=False):
    st = c.st; color = hex2rgb(st["color"])
    x1, y1, x2, y2 = c.box(xyxy)
    w = c.px(st["line_w"], 2) if st["line_w"] >= 2 else max(1, int(round(st["line_w"] * c.s * c.k)))
    thin = max(1, w // 2)
    if st["fill_alpha"] > 0:
        d.rectangle([x1, y1, x2, y2], fill=color + (c.a(st["fill_alpha"]),))
    v = st["variant"]
    if v == "corners":
        d.rectangle([x1, y1, x2, y2], outline=color + (c.a(st["frame_alpha"]),), width=thin)
    elif v == "solid":
        d.rectangle([x1, y1, x2, y2], outline=color + (c.a(st["frame_alpha"]),), width=w)
    elif v == "dashed":
        on, off = max(4, w * 4), max(3, w * 3); f = color + (c.a(st["frame_alpha"]),)
        for p0, p1 in [((x1, y1), (x2, y1)), ((x2, y1), (x2, y2)), ((x2, y2), (x1, y2)), ((x1, y2), (x1, y1))]:
            _dash(d, p0, p1, f, thin if thin > 1 else w, on, off)
    if v in ("corners", "corners_only", "dashed"):
        L = max(int(12 * c.k), int(min(x2 - x1, y2 - y1) * st["corner_len"] / 100))
        f = color + (c.a(st["corner_alpha"]),)
        for cx, cy, dx, dy in [(x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)]:
            d.line([cx, cy, cx + dx * L, cy], fill=f, width=w)
            d.line([cx, cy, cx, cy + dy * L], fill=f, width=w)
    else:
        L = max(int(12 * c.k), int(min(x2 - x1, y2 - y1) * 0.12))
    if st["cross"]:
        mx, my = (x1 + x2) // 2, (y1 + y2) // 2; cc = max(int(8 * c.k), L // 2)
        f = color + (c.a(st["cross_alpha"]),)
        d.line([mx - cc, my, mx + cc, my], fill=f, width=thin)
        d.line([mx, my - cc, mx, my + cc], fill=f, width=thin)
    if highlight:
        hl = (255, 255, 255, 255)
        for i in range(2):
            _dash(d, (x1 - 3 - i * 3, y1 - 3 - i * 3), (x2 + 3 + i * 3, y1 - 3 - i * 3), hl, 1, 6, 4)
            _dash(d, (x2 + 3 + i * 3, y1 - 3 - i * 3), (x2 + 3 + i * 3, y2 + 3 + i * 3), hl, 1, 6, 4)
            _dash(d, (x2 + 3 + i * 3, y2 + 3 + i * 3), (x1 - 3 - i * 3, y2 + 3 + i * 3), hl, 1, 6, 4)
            _dash(d, (x1 - 3 - i * 3, y2 + 3 + i * 3), (x1 - 3 - i * 3, y1 - 3 - i * 3), hl, 1, 6, 4)
    cn = cn if st["show_cn"] else ""
    if not st["show_en"]: en = ""
    if not cn and not en: return
    f_cn, f_mono, _ = c.fonts()
    pad = max(int(6 * c.k), w * 3)
    cw, ch = tsize(d, cn, f_cn) if cn else (0, 0)
    ew, eh = tsize(d, en, f_mono) if en else (0, 0)
    bh = max(ch, eh) + pad * 2
    bw = (cw + pad * 3 if cn else pad) + ew + (pad if en else 0)
    pos = st["label_pos"]
    if pos == "inside": bx, by = x1 + w, y1 + w
    elif pos == "below":
        bx, by = x1, y2 + w
        if by + bh > c.H: by = y2 - bh - w
    else:
        bx, by = x1, y1 - bh - w
        if by < 0: by = y1 + w
    bx = max(0, min(bx, c.W - bw))
    d.rectangle([bx, by, bx + bw, by + bh], fill=color + (c.a(st["label_alpha"]),))
    x = bx + pad
    if cn:
        d.text((x, by + (bh - ch) // 2 - 2), cn, font=f_cn, fill=hex2rgb(st["text_color"]) + (c.a(100),)); x += cw + pad * 2
    if en:
        d.text((x, by + (bh - eh) // 2 - 2), en, font=f_mono, fill=hex2rgb(st["en_color"]) + (c.a(100),))


def passes_conf(det, st):
    if det.get("manual"):
        return True
    threshold = st["conf"]
    if st.get("pedestrian_profile") and det["name"] == "person":
        threshold = max(threshold, det.get("person_floor", 0.81))     # per-model value set by engines.detect
    return det["conf"] >= threshold


def visible_dets(data, st):
    out = []
    for dt in data.get("dets", []):
        if not dt.get("visible", True): continue
        if not dt.get("manual"):
            if not passes_conf(dt, st): continue
            if dt["name"] == "person" and not st["show_person"]: continue
        out.append(dt)
    return out


def render(base, full_size, k, data, style, highlight=None):
    """base: 已缩放到 k 倍的 RGB 图。返回 RGB 图。"""
    st = dict(DEFAULT_STYLE); st.update(style)
    c = Ctx(full_size, k, st)
    ov = Image.new("RGBA", base.size, (0, 0, 0, 0)); d = ImageDraw.Draw(ov)
    color = hex2rgb(st["color"])
    f_cn, f_mono, f_title = c.fonts()
    pmax = data.get("pmax")
    orig, refC = data.get("orig") or ([], None)
    if not st["orig_show"]: orig, refC = [], None

    def otag(dt):
        for x in orig:
            if x.get("_id") == dt.get("id") and "C" in x:
                t = f" | C {x['C']:.3f} τ{x['tau']}"
                if "delta_vs_person" in x and dt["name"] != "person": t += f" Δ{x['delta_vs_person']:+.3f}"
                return t, x
        return "", None

    def ov_verdict(x):
        if x is None or refC is None or x.get("reference"):
            return "·参照" if x is not None and x.get("reference") else ""
        return "·原" if x["C"] >= refC else "·摹"

    # ---------- AI 鉴别：分块 ----------
    clip = data.get("clip")
    cols = {"AI": hex2rgb(st["col_ai"]), "?": hex2rgb(st["col_doubt"]), "REAL": hex2rgb(st["col_real"])}
    if clip and st["clip_tiles"] and clip.get("tiles"):
        fm = _font(MONO_FONTS, c.px(22, 12))
        for (box, name), v in clip["tiles"]:
            col = cols[verdict(v)[1]]; b = [int(round(q * k)) for q in box]
            d.rectangle(b, outline=col + (c.a(st["tile_alpha"]),), width=c.px(3, 2))
            t = f"{name}  LLR {v:+.2f}"; tw = d.textlength(t, font=fm)
            d.rectangle([b[0] + 4, b[1] + 4, b[0] + 14 + tw, b[1] + 12 + fm.size], fill=(10, 14, 22, c.a(st["tile_alpha"] * 0.85)))
            d.text((b[0] + 9, b[1] + 6), t, font=fm, fill=col + (c.a(100),))

    # ---------- 识别框 ----------
    shown = visible_dets(data, st)
    for dt in shown:
        t, x = otag(dt)
        name, cf = dt["name"], dt["conf"]
        if dt.get("manual"):
            en = dt.get("en") or name
        elif name == "person":
            en = f"person: {cf:.2f}"
        else:
            en = f"{name}: {cf:.2f}" + (f" | person: {pmax:.2f}" if st["show_pmax"] and pmax is not None else "")
        if st["show_dims"]:
            bx = c.box(dt["xyxy"]); en += f" | {int((bx[2]-bx[0])/k)}×{int((bx[3]-bx[1])/k)}"
        en += t
        draw_box(d, c, dt["xyxy"], dt.get("cn", "") + ov_verdict(x), en, highlight=(highlight is not None and dt.get("id") == highlight))

    # ---------- 原生性网格 ----------
    for x in orig:
        if x.get("kind") == "grid" and "C" in x:
            l, t_, r_, b_ = [int(round(q * k)) for q in x["patch"]]
            w = c.px(st["line_w"], 2)
            d.rectangle([l, t_, r_, b_], outline=color + (c.a(43),), width=max(1, w // 2))
            l1 = f"{x['name']} C {x['C']:.3f} τ{x['tau']}"
            l2 = f"Δ{x['delta_vs_person']:+.3f}" if "delta_vs_person" in x else x["optimal"]
            vt = ov_verdict(x).strip("·")
            w1, h1 = tsize(d, l1, f_mono); w2, _ = tsize(d, l2, f_mono); vw = tsize(d, vt, f_cn)[0] + 10 if vt else 0
            bw_ = max(w1, w2 + vw); lh = int(h1 * 1.5)
            tx = max(0, min(l + 4, c.W - bw_ - 8)); ty = t_ + 4
            d.rectangle([tx - 4, ty - 3, tx + bw_ + 4, ty + lh * 2 + 2], fill=(10, 14, 22, c.a(63)))
            d.text((tx, ty), l1, font=f_mono, fill=color + (c.a(100),))
            d.text((tx, ty + lh), l2, font=f_mono, fill=color + (c.a(100),))
            if vt: d.text((tx + w2 + 10, ty + lh - 4), vt, font=f_cn, fill=(255, 255, 255, c.a(100)))

    # ---------- 左上 HUD 条 ----------
    if st["show_hud"] and (pmax is not None or clip):
        hud = f"YOLO11 // {st['scene'] or 'GATE'}  |  OBJ: {len([x for x in shown if x['name'] != 'person'])}  "
        if data.get("orig"): hud += f"|  W-HMT C_ref: {refC:.3f}  " if refC is not None else "|  W-HMT  "
        ptxt = f"person: {pmax:.2f}" if pmax is not None else "person: --"
        hw, hh = tsize(d, hud, f_mono); pw, _ = tsize(d, ptxt, f_mono)
        pad = int((10 * c.s + 4) * k)
        thin = max(1, c.px(st["line_w"], 2) // 2)
        d.rectangle([pad, pad, pad + hw + pw + pad * 4, pad + hh + pad * 2], fill=(10, 14, 22, c.a(st["hud_alpha"])),
                    outline=(200, 210, 225, c.a(st["hud_alpha"] * 0.8)), width=thin)
        d.text((pad * 2, pad * 2 - 2), hud, font=f_mono, fill=(220, 228, 240, c.a(100)))
        rx = pad * 2 + hw + pad
        d.rectangle([rx - pad // 2, pad + 3, rx + pw + pad // 2, pad + hh + pad * 2 - 3], fill=color + (c.a(94),))
        d.text((rx, pad * 2 - 2), ptxt, font=f_mono, fill=(255, 255, 255, c.a(100)))

    # ---------- 竖排标题 ----------
    if st["title"]:
        x = int(c.W * 0.80); y = int(c.H * 0.15); step = int(f_title.size * 1.08)
        d.line([x - int(f_title.size * 0.45), y, x - int(f_title.size * 0.45), y + step * len(st["title"])], fill=color + (c.a(100),), width=max(1, int(3 * k)))
        for ch in st["title"]:
            d.text((x, y), ch, font=f_title, fill=(245, 245, 240, c.a(100))); y += step

    # ---------- AI 鉴别面板 ----------
    if clip and st["clip_panel"]:
        v = clip["llr"]; cn, kk = whole_verdict(v, st); col = cols[kk]
        fc = _font([CN_FONTS["微软雅黑"], "msyh.ttc", "simhei.ttf"], c.px(30, 16)); fm = _font(MONO_FONTS, c.px(22, 12))
        t1 = "CLIP-DET // " + whole_score_text(v, st)
        pad = int((12 * c.s + 4) * k); w1 = d.textlength(t1, font=fm); w2 = d.textlength(cn, font=fc)
        pw_, ph_ = pad * 4 + w1 + w2, pad * 2 + fc.size
        pos = st["clip_pos"]
        x0 = pad if pos in ("bl", "tl") else c.W - pad - pw_
        y0 = c.H - pad * 2 - ph_ if pos in ("bl", "br") else pad * 2 + (fm.size + pad * 3 if st["show_hud"] and pos == "tl" else 0)
        d.rectangle([x0, y0, x0 + pw_, y0 + ph_], fill=(10, 14, 22, c.a(st["clip_alpha"])), outline=col + (c.a(100),), width=c.px(2, 2))
        d.text((x0 + pad, y0 + pad), t1, font=fm, fill=(225, 232, 240, c.a(100)))
        d.text((x0 + pad * 2 + w1, y0 + pad - int(4 * c.s * k)), cn, font=fc, fill=col + (c.a(100),))

    return Image.alpha_composite(base.convert("RGBA"), ov).convert("RGB")

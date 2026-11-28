# -*- coding: utf-8 -*-
"""Windows XP（Luna 蓝）风格的 tkinter 自绘控件。全部用 Canvas + PIL 画，不依赖系统主题。"""
import tkinter as tk
from tkinter import colorchooser
import numpy as np
from PIL import Image, ImageDraw, ImageTk

UI = 1.0
FONT = ("Microsoft YaHei UI", 9)
FONT_B = ("Microsoft YaHei UI", 9, "bold")
FONT_S = ("Microsoft YaHei UI", 8)
TAHOMA = ("Tahoma", 8)
MONO = ("Consolas", 10)

FACE = "#ECE9D8"          # XP 窗口底色
GROUP_BG = "#D6DFF7"      # 任务窗格分组正文
GROUP_TXT = "#215DC6"
BORDER = "#003C74"
LUNA = [(0, "#3D95FF"), (0.08, "#2E7FF5"), (0.45, "#0058EE"), (0.88, "#0052DE"), (1, "#0040B8")]
PANE = [(0, "#7BA2E7"), (1, "#6375D6")]
GREEN = [(0, "#5FBF5F"), (0.45, "#3A9C3A"), (1, "#247A24")]
PHOSPHOR = "#39FF88"
AMBER = "#FFB000"
CRT_BG = "#0B0F14"


def init_scale(root):
    global UI, FONT, FONT_B, FONT_S, TAHOMA, MONO
    try: UI = max(1.0, root.winfo_fpixels("1i") / 96.0)
    except Exception: UI = 1.0
    return UI


def px(n): return int(round(n * UI))


def _rgb(h):
    h = h.lstrip("#"); return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def gradient(w, h, stops, vertical=True):
    n = h if vertical else w
    t = np.linspace(0, 1, max(2, n))
    pos = [p for p, _ in stops]; cols = np.array([_rgb(c) for _, c in stops], float)
    line = np.stack([np.interp(t, pos, cols[:, i]) for i in range(3)], 1).astype(np.uint8)
    if vertical: arr = np.repeat(line[:, None, :], max(1, w), 1)
    else: arr = np.repeat(line[None, :, :], max(1, h), 0)
    return Image.fromarray(arr, "RGB")


def round_img(w, h, r, stops, border=None, inner=None, inner_w=1.5, top_only=False):
    S = 3; W, H = max(2, w) * S, max(2, h) * S
    g = gradient(W, H, stops).convert("RGBA")
    mask = Image.new("L", (W, H), 0); md = ImageDraw.Draw(mask)
    box = [0, 0, W - 1, H - 1 + (r * S if top_only else 0)]
    md.rounded_rectangle(box, r * S, fill=255)
    out = Image.new("RGBA", (W, H), (0, 0, 0, 0)); out.paste(g, mask=mask)
    d = ImageDraw.Draw(out)
    if inner:
        q = int(inner_w * S)
        d.rounded_rectangle([q, q, W - 1 - q, box[3] - q], max(1, r * S - q), outline=inner, width=int(inner_w * S))
    if border:
        d.rounded_rectangle(box, r * S, outline=border, width=S)
    return out.resize((max(2, w), max(2, h)), Image.LANCZOS)


class XPButton(tk.Canvas):
    """XP 按钮。kind: normal / green（开始按钮绿）/ tool（工具栏，平时无边框）"""
    STY = {
        "normal": dict(n=[(0, "#FFFFFF"), (0.55, "#F2F1EC"), (1, "#D9D5C9")], b=BORDER),
        "green": dict(n=GREEN, b="#1C5A1C", fg="#FFFFFF"),
        "tool": dict(n=[(0, "#FFFFFF"), (1, "#ECEAE0")], b="#9C9A8F"),
    }

    def __init__(self, master, text, command=None, kind="normal", width=None, height=None, toggle=False, bg=None, font=None, tip=None):
        self.font = font or (FONT_B if kind == "green" else FONT)
        self.text, self.command, self.kind, self.toggle = text, command, kind, toggle
        bg = bg or master.cget("bg")
        tmp = tk.Label(master, text=text, font=self.font); tw = tmp.winfo_reqwidth(); tmp.destroy()
        self.w = width or (tw + px(18)); self.h = height or px(26 if kind != "tool" else 30)
        super().__init__(master, width=self.w, height=self.h, bg=bg, highlightthickness=0, bd=0, cursor="hand2")
        self.state = "n"; self.on = False; self.enabled = True; self._imgs = {}
        self.bind("<Enter>", lambda e: self._set("h")); self.bind("<Leave>", lambda e: self._set("n"))
        self.bind("<ButtonPress-1>", lambda e: self._set("p")); self.bind("<ButtonRelease-1>", self._release)
        self.bind("<Configure>", lambda e: self._draw())
        self._draw()
        if tip: Tooltip(self, tip)

    def _img(self, key):
        if key in self._imgs: return self._imgs[key]
        s = self.STY[self.kind]; w, h, r = self.w, self.h, px(3)
        if self.kind == "tool" and key == "n":
            im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        elif key in ("p", "on"):
            stops = [(0, "#D6D3C8"), (0.3, "#E3E1D8"), (1, "#EFEDE5")] if self.kind != "green" else [(0, "#1E6A1E"), (1, "#3A9C3A")]
            im = round_img(w, h, r, stops, border=s["b"])
        elif key == "d":
            im = round_img(w, h, r, [(0, "#F4F3EE"), (1, "#F4F3EE")], border="#C9C7BA")
        else:
            inner = "#F8B636" if key == "h" else ("#CEE7FF" if self.kind == "normal" else None)
            if self.kind == "green" and key == "h": inner = "#9BE79B"
            im = round_img(w, h, r, s["n"], border=s["b"], inner=inner)
        self._imgs[key] = ImageTk.PhotoImage(im)
        return self._imgs[key]

    def _draw(self):
        self.delete("all")
        key = "d" if not self.enabled else ("on" if self.on and self.state != "p" else self.state)
        self.create_image(0, 0, anchor="nw", image=self._img(key))
        fg = "#ACA899" if not self.enabled else self.STY[self.kind].get("fg", "#000000")
        dx = 1 if key in ("p", "on") else 0
        self.create_text(self.w // 2 + dx, self.h // 2 + dx, text=self.text, font=self.font, fill=fg)

    def _set(self, s):
        if not self.enabled: return
        self.state = s; self._draw()

    def _release(self, e):
        if not self.enabled: return
        inside = 0 <= e.x < self.w and 0 <= e.y < self.h
        self.state = "h" if inside else "n"
        if inside and self.toggle: self.on = not self.on
        self._draw()
        if inside and self.command: self.command()

    def set_on(self, v): self.on = bool(v); self._draw()

    def set_enabled(self, v): self.enabled = bool(v); self.state = "n"; self._draw()

    def set_text(self, t): self.text = t; self._draw()


class Tooltip:
    def __init__(self, w, text):
        self.w, self.text, self.tw, self.job = w, text, None, None
        w.bind("<Enter>", self._enter, add="+"); w.bind("<Leave>", self._leave, add="+"); w.bind("<ButtonPress>", self._leave, add="+")

    def _enter(self, e): self.job = self.w.after(600, self._show)

    def _leave(self, e):
        if self.job: self.w.after_cancel(self.job); self.job = None
        if self.tw: self.tw.destroy(); self.tw = None

    def _show(self):
        x, y = self.w.winfo_rootx() + px(8), self.w.winfo_rooty() + self.w.winfo_height() + px(4)
        self.tw = tk.Toplevel(self.w); self.tw.wm_overrideredirect(True); self.tw.geometry(f"+{x}+{y}")
        tk.Label(self.tw, text=self.text, font=FONT_S, bg="#FFFFE1", fg="#000", bd=1, relief="solid", padx=6, pady=3, justify="left").pack()


class TaskPane(tk.Frame):
    """XP 资源管理器左侧那种“任务窗格”：蓝色渐变底 + 可折叠的分组。"""

    def __init__(self, master, width):
        super().__init__(master, bg=PANE[0][1], width=width)
        self.cv = tk.Canvas(self, bg=PANE[0][1], highlightthickness=0, width=width)
        self.sb = tk.Scrollbar(self, orient="vertical", command=self.cv.yview)
        self.cv.configure(yscrollcommand=self.sb.set)
        self.cv.pack(side="left", fill="both", expand=True); self.sb.pack(side="right", fill="y")
        self.groups = []; self._bgimg = None; self._bgsize = None
        self.cv.bind("<Configure>", lambda e: self.relayout())

    def wheel(self, e):
        self.cv.yview_scroll(int(-e.delta / 120) * 3, "units")

    def add_group(self, title, glyph="◆", collapsed=False):
        g = PaneGroup(self.cv, self, title, glyph, collapsed)
        g.win = self.cv.create_window(0, 0, anchor="nw", window=g)
        self.groups.append(g)
        return g.body

    def relayout(self):
        self.update_idletasks()
        W = self.cv.winfo_width(); pad = px(10); y = pad
        if W < 50: return
        for g in self.groups:
            self.cv.coords(g.win, pad, y); self.cv.itemconfigure(g.win, width=W - pad * 2)
            g.update_idletasks(); y += g.winfo_reqheight() + pad
        H = max(y, self.cv.winfo_height())
        if self._bgsize != (W, H):
            self._bgimg = ImageTk.PhotoImage(gradient(W, H, PANE)); self._bgsize = (W, H)
            self.cv.delete("bg"); self.cv.create_image(0, 0, anchor="nw", image=self._bgimg, tags="bg"); self.cv.tag_lower("bg")
        self.cv.configure(scrollregion=(0, 0, W, y))


class PaneGroup(tk.Frame):
    def __init__(self, master, pane, title, glyph, collapsed):
        super().__init__(master, bg=PANE[0][1])
        self.pane, self.title, self.glyph, self.collapsed = pane, title, glyph, collapsed
        self.head = tk.Canvas(self, height=px(25), highlightthickness=0, bg=PANE[0][1], cursor="hand2")
        self.head.pack(fill="x")
        self.body = tk.Frame(self, bg=GROUP_BG, highlightthickness=1, highlightbackground="#FFFFFF", padx=px(8), pady=px(6))
        if not collapsed: self.body.pack(fill="x")
        self.head.bind("<Configure>", lambda e: self._draw()); self.head.bind("<Button-1>", lambda e: self.toggle())
        self.head.bind("<Enter>", lambda e: self._draw(True)); self.head.bind("<Leave>", lambda e: self._draw(False))
        self._img = None; self._hover = False

    def _draw(self, hover=None):
        if hover is not None: self._hover = hover
        w, h = self.head.winfo_width(), px(25)
        if w < 10: return
        self._img = ImageTk.PhotoImage(round_img(w, h, px(4), [(0, "#FFFFFF"), (1, "#C6D3F7")], top_only=True))
        c = self.head; c.delete("all"); c.create_image(0, 0, anchor="nw", image=self._img)
        c.create_text(px(10), h // 2, anchor="w", text=f"{self.glyph}  {self.title}", font=FONT_B, fill="#428EFF" if self._hover else GROUP_TXT)
        # 右侧折叠圆钮
        r = px(8); cx, cy = w - px(14), h // 2
        c.create_oval(cx - r, cy - r, cx + r, cy + r, fill="#FFFFFF", outline="#B5C5EA")
        a = px(3); col = "#428EFF" if self._hover else GROUP_TXT
        for off in (-px(2), px(2)):
            if self.collapsed: c.create_line(cx - a, cy - a // 2 + off, cx, cy + a // 2 + off, cx + a, cy - a // 2 + off, fill=col, width=2)
            else: c.create_line(cx - a, cy + a // 2 + off, cx, cy - a // 2 + off, cx + a, cy + a // 2 + off, fill=col, width=2)

    def toggle(self):
        self.collapsed = not self.collapsed
        if self.collapsed: self.body.pack_forget()
        else: self.body.pack(fill="x")
        self._draw(); self.pane.relayout()


class XPSlider(tk.Canvas):
    """XP 滑块：标题 + 数值 + 凹槽 + 尖头滑钮。双击恢复默认。"""

    def __init__(self, master, label, lo, hi, value, command=None, step=1, fmt="{:.0f}", unit="", default=None):
        self.lo, self.hi, self.step, self.fmt, self.unit = lo, hi, step, fmt, unit
        self.label, self.command = label, command
        self.value = value; self.default = value if default is None else default
        super().__init__(master, height=px(38), bg=master.cget("bg"), highlightthickness=0, cursor="hand2")
        self.bind("<Configure>", lambda e: self._draw())
        self.bind("<ButtonPress-1>", self._drag); self.bind("<B1-Motion>", self._drag)
        self.bind("<Double-Button-1>", lambda e: self.set(self.default, True))
        self.bind("<Left>", lambda e: self.set(self.value - self.step, True)); self.bind("<Right>", lambda e: self.set(self.value + self.step, True))
        self.bind("<Button-1>", lambda e: self.focus_set(), add="+")

    def _x(self, v):
        w = self.winfo_width(); m = px(8)
        return m + (w - 2 * m) * (v - self.lo) / (self.hi - self.lo)

    def _draw(self):
        self.delete("all"); w = self.winfo_width()
        if w < 20: return
        self.create_text(px(1), px(9), anchor="w", text=self.label, font=FONT, fill="#000")
        self.create_text(w - px(1), px(9), anchor="e", text=self.fmt.format(self.value) + self.unit, font=("Tahoma", 8, "bold"), fill=GROUP_TXT)
        y = px(27); m = px(8)
        self.create_rectangle(m, y - 2, w - m, y + 2, fill="#FFFFFF", outline="#9D9D9D")
        x = self._x(self.value)
        self.create_rectangle(m + 1, y - 1, x, y + 1, fill="#316AC5", outline="")
        for i in range(11):
            tx = m + (w - 2 * m) * i / 10
            self.create_line(tx, y + px(9), tx, y + px(11), fill="#8E8E8E")
        a, b = px(5), px(7)
        pts = [x - a, y - b, x + a, y - b, x + a, y + px(4), x, y + px(8), x - a, y + px(4)]
        self.create_polygon(pts, fill="#F3F3EF", outline="#7A7A7A")
        self.create_line(x - a + 1, y + px(4), x, y + px(7), x + a - 1, y + px(4), fill="#21A121", width=2)
        self.create_line(x - a + 1, y - b + 1, x + a - 1, y - b + 1, fill="#21A121", width=1)

    def _drag(self, e):
        w = self.winfo_width(); m = px(8)
        v = self.lo + (self.hi - self.lo) * (e.x - m) / max(1, (w - 2 * m))
        self.set(v, True)

    def set(self, v, fire=False):
        v = max(self.lo, min(self.hi, round(round((v - self.lo) / self.step) * self.step + self.lo, 6)))
        if v == self.value and fire: return
        self.value = v; self._draw()
        if fire and self.command: self.command(v)


class XPCheck(tk.Canvas):
    def __init__(self, master, text, value=False, command=None):
        self.text, self.command, self.value = text, command, bool(value)
        tmp = tk.Label(master, text=text, font=FONT); tw = tmp.winfo_reqwidth(); tmp.destroy()
        super().__init__(master, width=tw + px(22), height=px(20), bg=master.cget("bg"), highlightthickness=0, cursor="hand2")
        self.hover = False
        self.bind("<Button-1>", lambda e: self.set(not self.value, True))
        self.bind("<Enter>", lambda e: self._h(True)); self.bind("<Leave>", lambda e: self._h(False))
        self._draw()

    def _h(self, v): self.hover = v; self._draw()

    def _draw(self):
        self.delete("all"); s = px(13); y0 = (px(20) - s) // 2
        self.create_rectangle(1, y0, 1 + s, y0 + s, fill="#FFFFFF", outline="#1C5180")
        self.create_rectangle(2, y0 + 1, s, y0 + s - 1, fill="#F1EFE2" if not self.hover else "#FFF0CF", outline="")
        if self.hover: self.create_rectangle(2, y0 + 1, s, y0 + s - 1, outline="#F8B636")
        if self.value:
            self.create_line(px(4), y0 + px(6), px(6), y0 + px(9), px(11), y0 + px(3), fill="#21A121", width=max(2, px(2)))
        self.create_text(s + px(7), px(10), anchor="w", text=self.text, font=FONT, fill="#000")

    def set(self, v, fire=False):
        self.value = bool(v); self._draw()
        if fire and self.command: self.command(self.value)


class XPSeg(tk.Frame):
    """一排互斥小按钮（代替下拉框，更直观）。options = [(值, 显示文字), ...]"""

    def __init__(self, master, options, value, command=None, label=None, cols=None):
        super().__init__(master, bg=master.cget("bg"))
        self.command, self.value, self.btns = command, value, {}
        r = 0
        if label:
            tk.Label(self, text=label, font=FONT, bg=self.cget("bg")).grid(row=0, column=0, columnspan=8, sticky="w"); r = 1
        cols = cols or len(options)
        for i, (v, t) in enumerate(options):
            b = XPButton(self, t, command=lambda v=v: self.set(v, True), height=px(22), font=FONT_S)
            b.grid(row=r + i // cols, column=i % cols, padx=(0, px(3)), pady=(px(2), 0), sticky="w")
            self.btns[v] = b
        self.set(value)

    def set(self, v, fire=False):
        self.value = v
        for k, b in self.btns.items(): b.set_on(k == v)
        if fire and self.command: self.command(v)


class ColorPick(tk.Frame):
    SW = ["#E8462E", "#FF2BD6", "#FFB000", "#F5E23B", "#39FF6A", "#00E5FF", "#3D7BFF", "#FFFFFF", "#111111"]

    def __init__(self, master, label, value, command=None, swatches=None):
        super().__init__(master, bg=master.cget("bg"))
        self.command, self.value = command, value
        tk.Label(self, text=label, font=FONT, bg=self.cget("bg")).pack(side="left")
        self.big = tk.Canvas(self, width=px(34), height=px(20), bg=self.cget("bg"), highlightthickness=0, cursor="hand2")
        self.big.pack(side="right"); self.big.bind("<Button-1>", self._pick)
        Tooltip(self.big, "点击打开调色板")
        sw = tk.Frame(self, bg=self.cget("bg")); sw.pack(side="right", padx=px(4))
        for c in (swatches or self.SW):
            k = tk.Canvas(sw, width=px(12), height=px(12), bg=c, highlightthickness=1, highlightbackground="#7F9DB9", cursor="hand2")
            k.pack(side="left", padx=1); k.bind("<Button-1>", lambda e, c=c: self.set(c, True))
        self._draw()

    def _draw(self):
        c = self.big; c.delete("all")
        c.create_rectangle(0, 0, px(34) - 1, px(20) - 1, fill="#FFFFFF", outline="#003C74")
        c.create_rectangle(px(3), px(3), px(34) - 4, px(20) - 4, fill=self.value, outline="#7F9DB9")

    def _pick(self, e):
        r = colorchooser.askcolor(color=self.value, title="选择颜色")
        if r and r[1]: self.set(r[1].upper(), True)

    def set(self, v, fire=False):
        self.value = v; self._draw()
        if fire and self.command: self.command(v)


class XPEntry(tk.Entry):
    def __init__(self, master, value="", command=None, width=18):
        self.var = tk.StringVar(value=value)
        super().__init__(master, textvariable=self.var, font=FONT, relief="flat", bd=2, width=width,
                         highlightthickness=1, highlightbackground="#7F9DB9", highlightcolor="#316AC5", bg="#FFFFFF")
        if command: self.var.trace_add("write", lambda *a: command(self.var.get()))

    def set(self, v, fire=False): self.var.set(v)


class XPProgress(tk.Canvas):
    """XP 经典的绿色方块进度条（跑马灯模式）。"""

    def __init__(self, master, width=160):
        super().__init__(master, width=px(width), height=px(15), bg=master.cget("bg"), highlightthickness=0)
        self.pos = 0; self.job = None; self._draw()

    def _draw(self):
        self.delete("all"); w, h = int(self.cget("width")), int(self.cget("height"))
        self.create_rectangle(0, 0, w - 1, h - 1, fill="#FFFFFF", outline="#686868")
        if self.job is None: return
        bw, gap = px(7), px(2); n = 4
        for i in range(n):
            x = (self.pos + i * (bw + gap)) % (w + bw * n) - bw * n // 2
            if 2 <= x <= w - bw - 2:
                self.create_rectangle(x, 3, x + bw, h - 4, fill="#2ACF2A", outline="#1EA01E")

    def start(self):
        if self.job: return
        def step():
            self.pos += px(5); self._draw(); self.job = self.after(45, step)
        self.job = self.after(0, step)

    def stop(self):
        if self.job: self.after_cancel(self.job)
        self.job = None; self._draw()

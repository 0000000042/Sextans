# -*- coding: utf-8 -*-
"""
AI 视觉工作站 · DFY VISION STATION
整合「AI 识别框工具」(YOLO11 + 小波原生性) 与「AI 图像鉴别器」(CLIP LLR)，
主要用途：实时预览识别框的效果——大小、尺寸、颜色、透明度、字体、位置——再导出原图分辨率的成品。
"""
import os, sys, json, queue, threading, traceback, math
from copy import deepcopy
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog
from PIL import Image, ImageTk, ImageDraw

import engines, render, xpui
from xpui import px, XPButton, XPSlider, XPCheck, XPSeg, ColorPick, XPEntry, XPProgress, TaskPane, Tooltip

APP_NAME = "AI 视觉工作站"
VERSION = "1.2"
SETTINGS = engines.HOME_DIR / "工作站设置.json"
WORK_MAX = 1600          # 预览限制只影响显示；识别和导出使用原图


class App:
    def __init__(self, root):
        self.root = root
        xpui.init_scale(root)
        root.title(f"{APP_NAME}  ·  SEXTANS")
        root.configure(bg=xpui.FACE)
        sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
        root.geometry(f"{min(px(1360), sw - 20)}x{min(px(860), sh - 90)}+0+0"); root.minsize(min(px(1000), sw - 40), min(px(600), sh - 120))
        if sw < px(1400) or sh < px(900):
            try: root.state("zoomed")              # 小屏幕直接最大化
            except Exception: pass
        self._set_icon()
        self.q = queue.Queue(); self.busy = 0
        self.pending_jobs = {}
        self.clip_requested_for = None
        self.eng = engines.Engines()
        self.cmap, self.cmap_path = engines.load_labels()
        self.style = dict(render.DEFAULT_STYLE)
        self.opts = {"auto_yolo": True, "auto_clip": False, "orig_mode": "fast", "orig_regions": "both", "orig_size": 256,
                     "out_dir": "", "b_yolo": True, "b_clip": True, "b_orig": False, "scan": True, "manual_label": "手动框"}
        self._load_settings()
        self.path = None; self.full = None; self.work = None; self.k = 1.0
        self.data = {"dets": []}; self.rendered = None; self.sel = None
        self.zoom = None; self.center = None; self.compare = False; self.mode = "select"
        self._drag = None; self._render_job = None; self._view_img = None; self._scan_cache = {}
        self.ctrls = {}; self._man_n = 0

        self._menu(); self._banner(); self._toolbar(); self._statusbar(); self._body()
        root.bind_all("<MouseWheel>", self._wheel)
        root.bind("<KeyPress-space>", self._space_down); root.bind("<KeyRelease-space>", self._space_up)
        root.bind("<Left>", lambda e: self._nav_key(-1)); root.bind("<Right>", lambda e: self._nav_key(1))
        root.bind("<Control-o>", lambda e: self.open_image()); root.bind("<Control-s>", lambda e: self.export_current())
        root.bind("<Escape>", lambda e: self._set_mode("select"))
        root.protocol("WM_DELETE_WINDOW", self.quit)
        self._pump()
        root.after(200, self.update_view)
        self.status("就绪。文件 → 打开图片（Ctrl+O）。所有框和数字都来自模型在你照片上的真实推理。")

    # ------------------------------------------------------------------ 基础
    def _set_icon(self):
        im = Image.new("RGBA", (64, 64), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
        d.rounded_rectangle([2, 2, 61, 61], 12, fill=(0, 88, 238, 255), outline=(0, 40, 140, 255), width=3)
        c = (232, 70, 46, 255); L = 16
        for x, y, dx, dy in [(12, 12, 1, 1), (51, 12, -1, 1), (12, 51, 1, -1), (51, 51, -1, -1)]:
            d.line([x, y, x + dx * L, y], fill=c, width=5); d.line([x, y, x, y + dy * L], fill=c, width=5)
        d.ellipse([26, 26, 37, 37], fill=(57, 255, 136, 255))
        self._icon = ImageTk.PhotoImage(im); self.root.iconphoto(True, self._icon)

    def _load_settings(self):
        try:
            s = json.load(open(SETTINGS, encoding="utf-8"))
            self.style.update({k: v for k, v in s.get("style", {}).items() if k in self.style})
            self.opts.update({k: v for k, v in s.get("opts", {}).items() if k in self.opts})
        except Exception: pass

    def _save_settings(self):
        try: json.dump({"style": self.style, "opts": self.opts}, open(SETTINGS, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        except Exception: pass

    def quit(self):
        self._save_settings(); self.root.destroy()

    def status(self, msg): self.sb_msg.configure(text=msg)

    def _pump(self):
        try:
            while True: self.q.get_nowait()()
        except queue.Empty: pass
        self.root.after(40, self._pump)

    def job(self, label, fn, done=None, preview=False):
        """One worker for preview, batch and export. Keep the latest queued preview of each type."""
        key = label if preview else object()
        self.pending_jobs[key] = (label, fn, done)
        if not self.busy:
            self._next_job()

    def _next_job(self):
        if not self.pending_jobs:
            self.busy = 0
            self.prog.stop()
            self.led_busy(False)
            return
        label, fn, done = self.pending_jobs.pop(next(iter(self.pending_jobs)))
        self.busy = 1; self.prog.start(); self.status(label + " …"); self.led_busy(True)
        def log(m): self.q.put(lambda: self.status(m))
        def work():
            try:
                r = fn(log); self.q.put(lambda: done and done(r))
            except Exception as e:
                detail = f"{e}\n\n{traceback.format_exc()[-1200:]}"
                self.q.put(lambda text=detail: (self.status("操作失败"), messagebox.showerror(APP_NAME, text)))
            finally:
                self.q.put(self._next_job)
        threading.Thread(target=work, daemon=True).start()

    # ------------------------------------------------------------------ 菜单 / 标题 / 工具栏 / 状态栏
    def _menu(self):
        m = tk.Menu(self.root)
        f = tk.Menu(m, tearoff=0)
        f.add_command(label="打开图片…", accelerator="Ctrl+O", command=self.open_image)
        f.add_command(label="上一张", accelerator="←", command=lambda: self.nav(-1))
        f.add_command(label="下一张", accelerator="→", command=lambda: self.nav(1))
        f.add_separator()
        f.add_command(label="导出当前效果图…", accelerator="Ctrl+S", command=self.export_current)
        f.add_command(label="批量处理文件夹…", command=self.batch_dialog)
        f.add_command(label="打开输出文件夹", command=self.open_out_dir)
        f.add_separator()
        f.add_command(label="保存样式预设…", command=self.save_preset); f.add_command(label="载入样式预设…", command=self.load_preset)
        f.add_separator(); f.add_command(label="退出", command=self.quit)
        r = tk.Menu(m, tearoff=0)
        r.add_command(label="识别框（YOLO11）", command=self.run_yolo)
        r.add_command(label="AI 图像鉴别（CLIP）", command=self.run_clip)
        r.add_command(label="原生 32×32 鉴别（CIFAKE）", command=self.run_thumbnail)
        r.add_command(label="原生性分析（小波，较慢）", command=self.run_orig)
        r.add_separator(); r.add_command(label="全部运行", command=self.run_all)
        v = tk.Menu(m, tearoff=0)
        v.add_command(label="适应窗口", command=self.fit); v.add_command(label="实际像素 100%", command=self.zoom_1to1)
        v.add_command(label="切换 CRT 扫描线", command=self.toggle_scan)
        v.add_command(label="对比原图（按住空格）", command=lambda: None, state="disabled")
        v.add_separator()
        pm = tk.Menu(v, tearoff=0)
        for n in render.PRESETS: pm.add_command(label=n, command=lambda n=n: self.apply_preset(n))
        v.add_cascade(label="样式预设", menu=pm)
        v.add_command(label="恢复默认样式", command=lambda: self.apply_preset("DFY 橙红（原版）"))
        h = tk.Menu(m, tearoff=0)
        h.add_command(label="使用说明", command=self.show_help); h.add_command(label="编辑中文标签表", command=self.edit_labels)
        h.add_separator(); h.add_command(label=f"关于 {APP_NAME}", command=self.about)
        for t, mm in [("文件(F)", f), ("运行(R)", r), ("查看(V)", v), ("帮助(H)", h)]: m.add_cascade(label=t, menu=mm)
        self.root.config(menu=m)

    def _banner(self):
        self.ban = tk.Canvas(self.root, height=px(50), highlightthickness=0, bg="#0058EE")
        self.ban.pack(fill="x"); self.ban.bind("<Configure>", lambda e: self._draw_banner()); self._ban_img = None

    def _draw_banner(self):
        c = self.ban; w, h = c.winfo_width(), px(50)
        if w < 10: return
        g = xpui.gradient(w, h, xpui.LUNA).convert("RGBA"); d = ImageDraw.Draw(g)
        # 复古未来：右侧透视网格地平线
        hz = int(h * 0.62); x0 = int(w * 0.55)
        for i in range(0, 14):
            y = hz + int((h - hz) * (i / 13) ** 1.8); d.line([x0, y, w, y], fill=(120, 190, 255, 70))
        vx = (x0 + w) // 2
        for i in range(-14, 15):
            d.line([vx + i * 6, hz, vx + i * 70, h], fill=(120, 190, 255, 60))
        g.alpha_composite(synth_sun(px(56), 235), (int(vx - px(28)), hz - px(28)), (0, 0, px(56), px(28)))
        d.rectangle([x0, hz - 1, w, hz], fill=(255, 200, 120, 140))
        # 左侧绿色“开始”球
        r = px(17); cx, cy = px(30), h // 2
        orb = xpui.round_img(2 * r, 2 * r, r, xpui.GREEN, border="#1C5A1C", inner="#9BE79B")
        g.alpha_composite(orb, (cx - r, cy - r))
        self._ban_img = ImageTk.PhotoImage(g)
        c.delete("all"); c.create_image(0, 0, anchor="nw", image=self._ban_img)
        c.create_text(cx, cy, text="◉", font=("Segoe UI Symbol", 14, "bold"), fill="#FFFFFF")
        c.create_text(px(58), cy - px(8), anchor="w", text=APP_NAME, font=("Microsoft YaHei UI", 15, "bold"), fill="#0A246A")
        c.create_text(px(57), cy - px(9), anchor="w", text=APP_NAME, font=("Microsoft YaHei UI", 15, "bold"), fill="#FFFFFF")
        c.create_text(px(59), cy + px(13), anchor="w", text="SEXTANS  //  DFY VISION STATION  //  识别框 × 图像鉴别  //  OFFLINE · CPU",
                      font=("Tahoma", 8, "bold"), fill="#CFE3FF")
        c.create_text(w - px(16), cy + px(13), anchor="e", text=f"BUILD {VERSION} · 2026", font=("Consolas", 8), fill="#DCEBFF")

    def _toolbar(self):
        tb = tk.Frame(self.root, bg=xpui.FACE, highlightthickness=0); tb.pack(fill="x")
        tk.Frame(self.root, bg="#FFFFFF", height=1).pack(fill="x"); tk.Frame(self.root, bg="#ACA899", height=1).pack(fill="x")
        def sep(): tk.Frame(tb, bg="#ACA899", width=1, height=px(24)).pack(side="left", padx=px(5), pady=px(4))
        def B(t, cmd, tip, **kw):
            b = XPButton(tb, t, cmd, kind=kw.pop("kind", "tool"), tip=tip, **kw); b.pack(side="left", padx=1, pady=px(3)); return b
        B("≡  打开图片", self.open_image, "打开一张照片（Ctrl+O）")
        B("◀", lambda: self.nav(-1), "同文件夹上一张（←）"); B("▶", lambda: self.nav(1), "同文件夹下一张（→）")
        sep()
        B("▣  识别框", self.run_yolo, "YOLO11 识别（约 0.3 秒）")
        B("◎  AI 鉴别", self.run_clip, "CLIP 鉴别是否 AI 生成（首次加载十几秒）")
        B("≋  原生性", self.run_orig, "小波统计复杂度（每个区域半分钟以上）")
        B("⚡  全部运行", self.run_all, "识别框 + AI 鉴别", kind="green")
        sep()
        self.b_draw = B("✚  手动画框", lambda: self._set_mode("draw" if self.b_draw.on else "select"), "在预览上拖出一个自定义框（Esc 退出）", toggle=True)
        self.b_cmp = B("⇆  对比原图", self._cmp_toggle, "显示不带标注的原图（也可按住空格）", toggle=True)
        self.b_scan = B("▤  扫描线", self.toggle_scan, "CRT 扫描线（只影响预览，不进成品）", toggle=True); self.b_scan.set_on(self.opts["scan"])
        sep()
        B("⤢  适应", self.fit, "适应窗口（双击预览也可以）"); B("1:1", self.zoom_1to1, "实际像素（有选中框时跳到该框）")
        sep()
        B("💾  导出", self.export_current, "按原图分辨率导出效果图 + JSON（Ctrl+S）")
        B("▦  批量", self.batch_dialog, "用当前样式批量处理整个文件夹")

    def _statusbar(self):
        sb = tk.Frame(self.root, bg=xpui.FACE); sb.pack(side="bottom", fill="x")
        tk.Frame(sb, bg="#ACA899", height=1).pack(fill="x", side="top")
        def pane(w=None, expand=False):
            f = tk.Label(sb, text="", font=xpui.FONT_S, bg=xpui.FACE, anchor="w", relief="sunken", bd=1, padx=px(5), width=w or 0)
            f.pack(side="left", fill="x", expand=expand, padx=1, pady=px(2)); return f
        self.sb_msg = pane(expand=True); self.sb_img = pane(18); self.sb_zoom = pane(10); self.sb_xy = pane(16)
        self.prog = XPProgress(sb, 140); self.prog.pack(side="left", padx=px(6))

    # ------------------------------------------------------------------ 主体：CRT 监视器 + LCD 读数 + 任务窗格
    def _body(self):
        body = tk.Frame(self.root, bg=xpui.FACE); body.pack(fill="both", expand=True)
        self.pane = TaskPane(body, px(348)); self.pane.pack(side="right", fill="y")
        self.pane.pack_propagate(False)
        left = tk.Frame(body, bg=xpui.FACE); left.pack(side="left", fill="both", expand=True, padx=px(8), pady=px(8))
        # 显示器外壳
        bez = tk.Frame(left, bg="#2A2E35", padx=px(10), pady=px(10), highlightthickness=2, highlightbackground="#5A606B")
        bez.pack(fill="both", expand=True)
        self.cv = tk.Canvas(bez, bg=xpui.CRT_BG, highlightthickness=1, highlightbackground="#000", cursor="crosshair")
        self.cv.pack(fill="both", expand=True)
        foot = tk.Canvas(bez, height=px(18), bg="#2A2E35", highlightthickness=0); foot.pack(fill="x", pady=(px(6), 0))
        self.foot = foot; foot.bind("<Configure>", lambda e: self._draw_foot())
        self.cv.bind("<Configure>", lambda e: self.update_view())
        self.cv.bind("<ButtonPress-1>", self._down); self.cv.bind("<B1-Motion>", self._move); self.cv.bind("<ButtonRelease-1>", self._up)
        self.cv.bind("<Motion>", self._hover); self.cv.bind("<Double-Button-1>", lambda e: self.fit())
        self.cv.bind("<ButtonPress-3>", self._pan_start); self.cv.bind("<B3-Motion>", self._pan_move)
        # LCD 读数
        self.lcd = tk.Canvas(left, height=px(86), bg="#05080A", highlightthickness=2, highlightbackground="#5A606B")
        self.lcd.pack(fill="x", pady=(px(8), 0)); self.lcd.bind("<Configure>", lambda e: self.draw_lcd())
        self._build_pane()

    def _draw_foot(self, busy=False):
        c = self.foot; c.delete("all"); w = c.winfo_width()
        c.create_text(px(4), px(9), anchor="w", text="VS-2001  PHOSPHOR MONITOR", font=("Tahoma", 7, "bold"), fill="#8E96A3")
        col = "#FFB000" if busy else "#39FF88"
        c.create_oval(w - px(16), px(4), w - px(6), px(14), fill=col, outline="#111")
        c.create_text(w - px(22), px(9), anchor="e", text="BUSY" if busy else "READY", font=("Tahoma", 7, "bold"), fill=col)

    def led_busy(self, v): self._draw_foot(v)

    # ------------------------------------------------------------------ 任务窗格（所有样式控件）
    def _ctl(self, key, w): self.ctrls[key] = w; return w

    def _sl(self, parent, key, label, lo, hi, step=1, fmt="{:.0f}", unit=""):
        s = XPSlider(parent, label, lo, hi, self.style[key], command=lambda v: self.set_style(key, v), step=step, fmt=fmt, unit=unit,
                     default=render.DEFAULT_STYLE[key])
        s.pack(fill="x", pady=(0, px(1))); return self._ctl(key, s)

    def _ck(self, parent, key, label, side=None):
        c = XPCheck(parent, label, self.style[key], command=lambda v: self.set_style(key, v))
        c.pack(anchor="w", side=side or "top"); return self._ctl(key, c)

    def _seg(self, parent, key, opts, label=None, cols=None):
        s = XPSeg(parent, opts, self.style[key], command=lambda v: self.set_style(key, v), label=label, cols=cols)
        s.pack(anchor="w", pady=(px(2), px(4))); return self._ctl(key, s)

    def _col(self, parent, key, label):
        c = ColorPick(parent, label, self.style[key], command=lambda v: self.set_style(key, v))
        c.pack(fill="x", pady=px(2)); return self._ctl(key, c)

    def _lbl(self, parent, t, small=False):
        tk.Label(parent, text=t, font=xpui.FONT_S if small else xpui.FONT, bg=xpui.GROUP_BG, fg="#4A5A7A" if small else "#000",
                 justify="left", anchor="w", wraplength=px(300)).pack(fill="x", pady=(px(2), 0))

    def _ok(self, parent, key, label):
        c = XPCheck(parent, label, self.opts[key], command=lambda v: self.opts.__setitem__(key, v)); c.pack(anchor="w"); return c

    def _build_pane(self):
        P = self.pane
        g = P.add_group("样式预设", "★")
        grid = tk.Frame(g, bg=xpui.GROUP_BG); grid.pack(fill="x")
        for i, n in enumerate(render.PRESETS):
            XPButton(grid, n, lambda n=n: self.apply_preset(n), width=px(150), height=px(24), font=xpui.FONT_S).grid(row=i // 2, column=i % 2, padx=(0, px(4)), pady=px(2))
        row = tk.Frame(g, bg=xpui.GROUP_BG); row.pack(fill="x", pady=(px(4), 0))
        XPButton(row, "保存预设…", self.save_preset, font=xpui.FONT_S, height=px(22)).pack(side="left")
        XPButton(row, "载入预设…", self.load_preset, font=xpui.FONT_S, height=px(22)).pack(side="left", padx=px(4))

        g = P.add_group("识别框外观", "▣")
        self._col(g, "color", "框颜色")
        self._seg(g, "variant", [("corners", "角标+细框"), ("corners_only", "仅角标"), ("solid", "实线框"), ("dashed", "虚线框")], "框型")
        self._sl(g, "line_w", "线宽（以 1600px 长边为基准）", 0.5, 12, 0.5, "{:.1f}", " px")
        self._sl(g, "corner_len", "角标长度（占框短边）", 4, 50, 1, "{:.0f}", " %")
        self._sl(g, "box_scale", "框体尺寸（以中心缩放）", 70, 140, 1, "{:.0f}", " %")
        self._ck(g, "cross", "中心十字准星")

        g = P.add_group("透明度", "◐")
        self._sl(g, "master_alpha", "整体不透明度", 0, 100, 1, unit=" %")
        self._sl(g, "frame_alpha", "细框", 0, 100, 1, unit=" %")
        self._sl(g, "corner_alpha", "角标", 0, 100, 1, unit=" %")
        self._sl(g, "fill_alpha", "框内填充", 0, 60, 1, unit=" %")
        self._sl(g, "cross_alpha", "十字准星", 0, 100, 1, unit=" %")
        self._sl(g, "label_alpha", "标签底色", 0, 100, 1, unit=" %")
        self._sl(g, "hud_alpha", "左上 HUD 条", 0, 100, 1, unit=" %")

        g = P.add_group("标签文字", "A")
        self._seg(g, "font_cn", [(k, k) for k in render.CN_FONTS], "中文字体")
        self._sl(g, "label_size", "中文字号", 10, 90, 1, unit=" pt")
        self._sl(g, "mono_size", "英文/数字字号", 8, 70, 1, unit=" pt")
        self._seg(g, "label_pos", [("above", "框上方"), ("inside", "框内左上"), ("below", "框下方")], "标签位置")
        self._col(g, "text_color", "中文颜色"); self._col(g, "en_color", "英文颜色")
        r = tk.Frame(g, bg=xpui.GROUP_BG); r.pack(fill="x")
        self._ck(r, "show_cn", "中文标签", "left"); self._ck(r, "show_en", "英文/置信度", "left")
        r = tk.Frame(g, bg=xpui.GROUP_BG); r.pack(fill="x")
        self._ck(r, "show_pmax", "附 person 值", "left"); self._ck(r, "show_dims", "显示框尺寸 W×H", "left")

        g = P.add_group("识别设置", "◇")
        self._sl(g, "conf", "最低置信度（拖动即时预览）", 0.05, 0.95, 0.01, "{:.2f}")
        self._ck(g, "show_person", "也画出 person 框（默认只画物体＝空镜头模式）")
        self._ck(g, "pedestrian_profile", "行人精度优先（person 用按模型校准的阈值，YOLO11s 为 0.81）")
        self._ck(g, "show_hud", "左上 HUD 条")
        self._lbl(g, "场景名（HUD 左上）")
        e = XPEntry(g, self.style["scene"], command=lambda v: self.set_style("scene", v)); e.pack(fill="x"); self._ctl("scene", e)
        self._lbl(g, "竖排标题（可留空）")
        e = XPEntry(g, self.style["title"], command=lambda v: self.set_style("title", v)); e.pack(fill="x"); self._ctl("title", e)
        self._sl(g, "title_size", "标题字号", 24, 180, 1, unit=" pt")
        XPButton(g, "编辑中文标签表…", self.edit_labels, font=xpui.FONT_S, height=px(22)).pack(side="left", pady=(px(4), 0))
        XPButton(g, "重新载入标签", self.reload_labels, font=xpui.FONT_S, height=px(22)).pack(side="left", padx=px(4), pady=(px(4), 0))

        g = P.add_group("识别结果 / 手动框", "☰")
        lf = tk.Frame(g, bg="#7F9DB9", padx=1, pady=1); lf.pack(fill="x")
        self.lst = tk.Listbox(lf, height=7, font=("Consolas", 9), relief="flat", bd=0, activestyle="none",
                              selectbackground="#316AC5", selectforeground="#FFF", exportselection=False)
        self.lst.pack(fill="x"); self.lst.bind("<<ListboxSelect>>", self._list_sel); self.lst.bind("<Double-Button-1>", lambda e: self.toggle_vis())
        self._lst_ids = []
        r = tk.Frame(g, bg=xpui.GROUP_BG); r.pack(fill="x", pady=(px(4), 0))
        for t, cmd in [("显示/隐藏", self.toggle_vis), ("改标签…", self.edit_label), ("删除", self.delete_box), ("全部显示", self.show_all)]:
            XPButton(r, t, cmd, font=xpui.FONT_S, height=px(22)).pack(side="left", padx=(0, px(3)))
        self._lbl(g, "手动框默认中文标签")
        e = XPEntry(g, self.opts["manual_label"], command=lambda v: self.opts.__setitem__("manual_label", v)); e.pack(fill="x")
        self._lbl(g, "点“手动画框”后在预览上拖动；单击框可选中查看尺寸；双击列表项显示/隐藏。", True)

        g = P.add_group("AI 图像鉴别（CLIP）", "◎")
        self._seg(g, "grid", [(0, "不分块"), (2, "2×2"), (3, "3×3"), (4, "4×4")], "分块检测（照片里只有一部分是 AI 图时用）")
        r = tk.Frame(g, bg=xpui.GROUP_BG); r.pack(fill="x")
        self._ck(r, "clip_panel", "鉴别面板", "left"); self._ck(r, "clip_tiles", "分块框", "left")
        self._seg(g, "clip_pos", [("bl", "左下"), ("br", "右下"), ("tl", "左上")], "面板位置")
        self._sl(g, "clip_alpha", "面板底色不透明度", 0, 100, 1, unit=" %")
        self._sl(g, "tile_alpha", "分块框不透明度", 0, 100, 1, unit=" %")
        self._col(g, "col_ai", "AI 生成"); self._col(g, "col_doubt", "存疑"); self._col(g, "col_real", "实拍")
        self._lbl(g, "LLR > 0 判为 AI；-1.30 ~ 0 存疑；< -1.30 判为实拍。参考数值，不是鉴定结论。", True)
        self._ck(g, "grip_balanced", "整图 GRIP 均衡（LLR > −1.1 判为 AI）")
        XPButton(g, "◎  运行 AI 鉴别", self.run_clip, kind="green").pack(anchor="w", pady=(px(4), 0))
        XPButton(g, "原生 32×32 鉴别（CIFAKE）", self.run_thumbnail).pack(anchor="w", pady=(px(4), 0))

        g = P.add_group("原生性分析（小波复杂度）", "≋", collapsed=True)
        self.s_om = XPSeg(g, [("fast", "快速（亮度）"), ("exact", "精确（RGB）")], self.opts["orig_mode"], lambda v: self.opts.__setitem__("orig_mode", v), "模式"); self.s_om.pack(anchor="w")
        self.s_or = XPSeg(g, [("both", "识别框+网格"), ("boxes", "只用识别框"), ("grid", "只用网格")], self.opts["orig_regions"], lambda v: self.opts.__setitem__("orig_regions", v), "区域"); self.s_or.pack(anchor="w")
        self.s_os = XPSeg(g, [(256, "256"), (512, "512")], self.opts["orig_size"], lambda v: self.opts.__setitem__("orig_size", v), "方块边长 px"); self.s_os.pack(anchor="w")
        self._ck(g, "orig_show", "在图上显示原生性结果")
        self._lbl(g, "Milovanović–Rajković 小波隐马尔可夫树统计复杂度；以模特本人（person 框）为参照，C 高者判“原”，低者判“摹”。每个区域约半分钟到一分钟。", True)
        XPButton(g, "≋  运行原生性分析", self.run_orig, kind="green").pack(anchor="w", pady=(px(4), 0))

        g = P.add_group("运行与导出", "💾")
        self._ok(g, "auto_yolo", "打开图片后自动识别框"); self._ok(g, "auto_clip", "打开图片后自动 AI 鉴别")
        self._lbl(g, "输出文件夹（留空＝图片旁的“工作站输出”）")
        r = tk.Frame(g, bg=xpui.GROUP_BG); r.pack(fill="x")
        self.e_out = XPEntry(r, self.opts["out_dir"], command=lambda v: self.opts.__setitem__("out_dir", v.strip()), width=26); self.e_out.pack(side="left", fill="x", expand=True)
        XPButton(r, "…", self._pick_out, width=px(26), height=px(22)).pack(side="left", padx=(px(3), 0))
        r = tk.Frame(g, bg=xpui.GROUP_BG); r.pack(fill="x", pady=(px(5), 0))
        XPButton(r, "💾  导出当前", self.export_current, kind="green").pack(side="left")
        XPButton(r, "打开输出文件夹", self.open_out_dir, font=xpui.FONT_S).pack(side="left", padx=px(4))
        self._lbl(g, "批量处理包含：")
        r = tk.Frame(g, bg=xpui.GROUP_BG); r.pack(fill="x")
        for k, t in [("b_yolo", "识别框"), ("b_clip", "AI 鉴别"), ("b_orig", "原生性")]:
            c = XPCheck(r, t, self.opts[k], command=lambda v, k=k: self.opts.__setitem__(k, v)); c.pack(side="left")
        XPButton(g, "▦  批量处理文件夹…", self.batch_dialog).pack(anchor="w", pady=(px(4), 0))
        self.root.after(50, P.relayout)

    # ------------------------------------------------------------------ 样式
    def set_style(self, key, v):
        if key == "grid":
            v = int(v)
            if self.style.get("grid") != v:
                self.style[key] = v
                if self.full is not None and self.clip_requested_for is self.full: self.run_clip()
            return
        self.style[key] = v; self.schedule_render()
        if key == "pedestrian_profile" and v:
            self.style["show_person"] = True
            self.ctrls["show_person"].set(True)

    def apply_preset(self, name):
        st = dict(render.DEFAULT_STYLE)
        for k in ("scene", "title", "conf", "show_person", "grid", "pedestrian_profile", "grip_balanced"): st[k] = self.style[k]
        st.update(render.PRESETS.get(name, {}))
        self._apply_style(st); self.status(f"已应用预设：{name}")

    def _apply_style(self, st):
        grid_changed = st.get("grid") != self.style.get("grid")
        self.style.update({k: v for k, v in st.items() if k in render.DEFAULT_STYLE})
        for k, w in self.ctrls.items():
            if k in self.style: w.set(self.style[k])
        self.schedule_render()
        if grid_changed and self.full is not None and self.clip_requested_for is self.full: self.run_clip()

    def save_preset(self):
        p = filedialog.asksaveasfilename(title="保存样式预设", defaultextension=".json", initialdir=str(engines.HOME_DIR),
                                         initialfile="我的识别框样式.json", filetypes=[("样式预设", "*.json")])
        if p: json.dump(self.style, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1); self.status(f"已保存：{p}")

    def load_preset(self):
        p = filedialog.askopenfilename(title="载入样式预设", initialdir=str(engines.HOME_DIR), filetypes=[("样式预设", "*.json")])
        if not p: return
        try:
            s = json.load(open(p, encoding="utf-8")); s = s.get("style", s)
            st = dict(self.style); st.update({k: v for k, v in s.items() if k in render.DEFAULT_STYLE}); self._apply_style(st)
            self.status(f"已载入：{p}")
        except Exception as e: messagebox.showerror(APP_NAME, f"读不了这个预设：{e}")

    # ------------------------------------------------------------------ 打开 / 浏览
    def open_image(self, p=None):
        p = p or filedialog.askopenfilename(title="打开图片", filetypes=[("图片", " ".join("*" + e for e in engines.EXTS)), ("所有文件", "*.*")])
        if not p: return
        try: im = engines.open_image(p)
        except Exception as e: messagebox.showerror(APP_NAME, f"打不开这张图：{e}"); return
        for key in list(self.pending_jobs):
            if isinstance(key, str):
                del self.pending_jobs[key]
        self.path = Path(p); self.full = im
        self.clip_requested_for = None
        W, H = im.size; self.k = min(1.0, WORK_MAX / max(W, H))
        self.work = im if self.k == 1.0 else im.resize((max(1, round(W * self.k)), max(1, round(H * self.k))), Image.LANCZOS)
        self.data = {"dets": []}; self.sel = None; self._man_n = 0; self.zoom = None; self.center = None
        self.sb_img.configure(text=f"{W} × {H} px")
        self.root.title(f"{self.path.name} — {APP_NAME}")
        self.refresh_list(); self.schedule_render(0)
        self.status(f"已打开 {self.path.name}")
        if self.opts["auto_yolo"]: self.run_yolo()
        if self.opts["auto_clip"]: self.run_clip()

    def _siblings(self):
        if not self.path: return []
        return sorted(x for x in self.path.parent.iterdir() if x.suffix.lower() in engines.EXTS)

    def nav(self, d):
        s = self._siblings()
        if not s: return
        try: i = s.index(self.path)
        except ValueError: i = 0
        self.open_image(str(s[(i + d) % len(s)]))

    def _nav_key(self, d):
        if isinstance(self.root.focus_get(), (tk.Entry, tk.Listbox, XPSlider)): return
        self.nav(d)

    # ------------------------------------------------------------------ 运行模型
    def _need_img(self):
        if self.full is None: messagebox.showinfo(APP_NAME, "请先打开一张图片。"); return False
        return True

    def run_yolo(self):
        if not self._need_img(): return
        im, p = self.full, self.path
        def done(r):
            if im is not self.full: return
            dets, pmax = r
            man = [d for d in self.data["dets"] if d.get("manual")]
            base = max([d["id"] for d in dets], default=-1) + 1
            for i, d in enumerate(man): d["id"] = base + i
            self.data["dets"] = dets + man; self.data["pmax"] = pmax; self.data.pop("orig", None)
            self.data["model"] = self.eng.yolo.model_name
            self.refresh_list(); self.schedule_render(0); self.draw_lcd()
            n = len(render.visible_dets(self.data, self.style))
            self.status(f"识别完成：{len(dets)} 个候选框（≥0.05），当前阈值下显示 {n} 个；person 最高 {pmax:.3f}")
        self.job("YOLO11 识别中", lambda log: self.eng.detect(im, self.cmap, log), done, preview=True)

    def run_clip(self):
        if not self._need_img(): return
        im, p, g = self.full, self.path, self.style["grid"]
        self.clip_requested_for = im
        def done(r):
            if im is not self.full or g != self.style["grid"]: return
            self.data["clip"] = r; self.schedule_render(0); self.draw_lcd()
            v = r["llr"]; self.status(f"AI 鉴别：{render.whole_score_text(v, self.style)}  {render.whole_verdict(v, self.style)[0]}")
        self.job("CLIP 鉴别中", lambda log: self.eng.classify(im, g, log), done, preview=True)

    def run_thumbnail(self):
        if not self._need_img(): return
        try:
            result = engines.classify_thumbnail(self.full)
        except ValueError as exc:
            messagebox.showinfo(APP_NAME, str(exc))
            return
        self.data["cifake32"] = result
        self.status(f"CIFAKE-32 · {result['verdict']} · 模型分数 {result['logit']:+.2f}（随 JSON 导出）")
        self.draw_lcd()

    def run_orig(self):
        if not self._need_img(): return
        if self.data.get("pmax") is None and self.opts["orig_regions"] != "grid":
            messagebox.showinfo(APP_NAME, "原生性分析需要先有识别框（以 person 框为参照）。先点“识别框”，或把区域改成“只用网格”。"); return
        o = {"mode": self.opts["orig_mode"], "regions": self.opts["orig_regions"], "size": int(self.opts["orig_size"]), "grid": 3}
        dets = [d for d in self.data["dets"] if not d.get("manual") and render.passes_conf(d, self.style)]
        im, p = self.full, self.path
        def done(r):
            if im is not self.full: return
            self.data["orig"] = r; self.schedule_render(0)
            self.status("原生性分析完成" + (f"：参照 C = {r[1]:.3f}" if r[1] is not None else "（没有可用的 person 参照）"))
        self.job("原生性分析中（较慢）", lambda log: self.eng.originality(im, dets, p, o, log), done, preview=True)

    def run_all(self):
        if not self._need_img(): return
        self.run_yolo(); self.run_clip()

    # ------------------------------------------------------------------ 渲染 / 视图
    def schedule_render(self, delay=30):
        if self._render_job: self.root.after_cancel(self._render_job)
        self._render_job = self.root.after(delay, self._do_render)

    def _do_render(self):
        self._render_job = None
        if self.work is None: self.update_view(); return
        try:
            self.rendered = render.render(self.work, self.full.size, self.k, self.data, self.style, highlight=self.sel)
        except Exception as e:
            self.status(f"渲染出错：{e}"); return
        self.update_view(); self.refresh_list(keep=True); self.draw_lcd()

    def _fitz(self):
        cw, ch = self.cv.winfo_width(), self.cv.winfo_height(); W, H = self.full.size
        return min(cw / W, ch / H) * 0.97

    def fit(self): self.zoom = None; self.center = None; self.update_view()

    def zoom_1to1(self):
        d = self._sel_det()
        if d and self.full is not None:          # 有选中的框就直接跳到它
            x1, y1, x2, y2 = d["xyxy"]; self.center = ((x1 + x2) / 2, (y1 + y2) / 2); self.zoom = 1.0; self.update_view()
        else: self.set_zoom(1.0)

    def set_zoom(self, z, anchor=None):
        if self.full is None: return
        W, H = self.full.size; old = self.zoom or self._fitz()
        z = max(self._fitz() * 0.5, min(8.0, z))
        cx, cy = self.center or (W / 2, H / 2)
        if anchor:
            ax, ay = anchor                       # 以鼠标位置为中心缩放
            cx = ax - (ax - cx) * old / z; cy = ay - (ay - cy) * old / z
        self.zoom = z; self.center = (cx, cy); self.update_view()

    def _view_params(self):
        W, H = self.full.size; z = self.zoom or self._fitz()
        cx, cy = self.center or (W / 2, H / 2)
        return z, cx, cy

    def c2i(self, x, y):
        cw, ch = self.cv.winfo_width(), self.cv.winfo_height(); z, cx, cy = self._view_params()
        return cx + (x - cw / 2) / z, cy + (y - ch / 2) / z

    def i2c(self, x, y):
        cw, ch = self.cv.winfo_width(), self.cv.winfo_height(); z, cx, cy = self._view_params()
        return (x - cx) * z + cw / 2, (y - cy) * z + ch / 2

    def _scanlines(self, w, h):
        key = (w, h)
        if key not in self._scan_cache:
            import numpy as np
            a = np.zeros((h, w, 4), np.uint8)
            a[::3, :, 3] = 34; a[1::3, :, 3] = 10               # 扫描线
            xx = (np.arange(w, dtype=np.float32) - w / 2) / (w / 2)
            yy = (np.arange(h, dtype=np.float32) - h / 2) / (h / 2)
            radius = np.sqrt(yy[:, None] ** 2 + xx ** 2)
            vig = (np.clip((radius - 0.75) / 0.6, 0, 1) * 150).astype(np.uint8)
            a[..., 3] += vig
            self._scan_cache = {key: Image.fromarray(a, "RGBA")}
        return self._scan_cache[key]

    def update_view(self):
        cw, ch = self.cv.winfo_width(), self.cv.winfo_height()
        if cw < 20 or ch < 20: return
        view = Image.new("RGB", (cw, ch), xpui.CRT_BG)
        if self.full is None:
            self._splash(view)
        else:
            src = self.work if (self.compare or self.rendered is None) else self.rendered
            W, H = self.full.size; z, cx, cy = self._view_params()
            x0, y0 = cx - cw / 2 / z, cy - ch / 2 / z; x1, y1 = cx + cw / 2 / z, cy + ch / 2 / z
            rx0, ry0, rx1, ry1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
            if rx1 > rx0 and ry1 > ry0:
                k = self.k
                crop = src.crop((int(rx0 * k), int(ry0 * k), max(int(rx0 * k) + 1, int(math.ceil(rx1 * k))), max(int(ry0 * k) + 1, int(math.ceil(ry1 * k)))))
                dw, dh = max(1, int(round((rx1 - rx0) * z))), max(1, int(round((ry1 - ry0) * z)))
                crop = crop.resize((dw, dh), Image.NEAREST if z / k >= 2 else Image.BILINEAR)
                view.paste(crop, (int(round((rx0 - x0) * z)), int(round((ry0 - y0) * z))))
            self.sb_zoom.configure(text=f"缩放 {z*100:.0f}%")
            if self.compare:
                d = ImageDraw.Draw(view); d.rectangle([8, 8, 128, 30], fill=(0, 0, 0)); d.text((16, 12), "ORIGINAL / 原图", fill=(255, 176, 0))
        if self.opts["scan"]:
            view = Image.alpha_composite(view.convert("RGBA"), self._scanlines(cw, ch)).convert("RGB")
        self._view_img = ImageTk.PhotoImage(view)
        self.cv.delete("img"); self.cv.create_image(0, 0, anchor="nw", image=self._view_img, tags="img"); self.cv.tag_lower("img")

    def _splash(self, view):
        d = ImageDraw.Draw(view); w, h = view.size; g = (24, 90, 54)
        hz = int(h * 0.58)
        for i in range(18):
            y = hz + int((h - hz) * (i / 17) ** 1.9); d.line([0, y, w, y], fill=g)
        for i in range(-24, 25): d.line([w / 2 + i * 8, hz, w / 2 + i * 110, h], fill=g)
        R = max(60, min(w, h) // 5)
        sun = synth_sun(2 * R, 255).crop((0, 0, 2 * R, R))
        view.paste(sun, (int(w / 2 - R), hz - R), sun)
        d.rectangle([0, hz - 1, w, hz + 1], fill=(57, 255, 136))
        try:
            from PIL import ImageFont
            fb = ImageFont.truetype(os.path.join(render.WIN_FONTS, "consolab.ttf"), max(18, w // 22))
            fs = ImageFont.truetype(os.path.join(render.WIN_FONTS, "msyh.ttc"), max(12, w // 70))
        except Exception:
            fb = fs = None
        t = "VISION // STATION"
        tw = d.textlength(t, font=fb)
        d.text(((w - tw) / 2 + 2, h * 0.18 + 2), t, font=fb, fill=(10, 60, 30))
        d.text(((w - tw) / 2, h * 0.18), t, font=fb, fill=(57, 255, 136))
        for i, s in enumerate(["文件 → 打开图片（Ctrl+O）开始预览", "识别框 · AI 鉴别 · 原生性分析  —  全部离线运行"]):
            sw = d.textlength(s, font=fs); d.text(((w - sw) / 2, h * 0.18 + (fb.size if fb else 20) * 1.5 + i * (fs.size if fs else 14) * 1.7), s, font=fs, fill=(255, 176, 0) if i == 0 else (120, 170, 140))

    # ------------------------------------------------------------------ LCD 读数
    def draw_lcd(self):
        c = self.lcd; c.delete("all"); w, h = c.winfo_width(), c.winfo_height()
        if w < 50: return
        G, A, D = xpui.PHOSPHOR, xpui.AMBER, "#1B4A33"
        for y in range(0, h, 3): c.create_line(0, y, w, y, fill="#0A1210")
        col = w // 3
        def glow(x, y, t, font, fill, anchor="w"):
            c.create_text(x + 1, y + 1, text=t, font=font, fill=D, anchor=anchor); c.create_text(x, y, text=t, font=font, fill=fill, anchor=anchor)
        big, sm = ("Consolas", 15, "bold"), ("Consolas", 9)
        # 1. YOLO
        x = px(12)
        glow(x, px(13), "[ YOLO11 · 识别框 ]", sm, A)
        if self.data.get("pmax") is not None:
            n = len([d for d in render.visible_dets(self.data, self.style) if d["name"] != "person"])
            glow(x, px(40), f"OBJ {n:02d}", big, G)
            glow(x + px(110), px(40), f"PERSON {self.data['pmax']:.2f}", ("Consolas", 11, "bold"), G)
            glow(x, px(68), f"CONF ≥ {self.style['conf']:.2f}   候选 {len([d for d in self.data['dets'] if not d.get('manual')])}", sm, "#7FD9A8")
        else:
            glow(x, px(42), "-- NO DATA --", big, D if False else "#2C6E4B")
        c.create_line(col, px(8), col, h - px(8), fill="#1F3A2C")
        # 2. CLIP 仪表
        x = col + px(12)
        thumbnail = self.data.get("cifake32")
        if thumbnail and not self.data.get("clip"):
            glow(x, px(13), "[ CIFAKE-32 · 缩略图 ]", sm, A)
            glow(x, px(34), f"{thumbnail['verdict']}   {thumbnail['logit']:+.2f}", sm, G)
        else:
            glow(x, px(13), "[ CLIP-DET · AI 鉴别 ]", sm, A)
        gx0, gx1, gy = x, col * 2 - px(14), px(52)
        zones = [(-6, render.DOUBT, self.style["col_real"]), (render.DOUBT, 0, self.style["col_doubt"]), (0, 6, self.style["col_ai"])]
        if self.style["grip_balanced"]:
            zones = [(-6, render.GRIP_THRESHOLD, self.style["col_real"]), (render.GRIP_THRESHOLD, 6, self.style["col_ai"])]
        def gxv(v): return gx0 + (gx1 - gx0) * (max(-6, min(6, v)) + 6) / 12
        if not thumbnail or self.data.get("clip"):
            for a, b, cc in zones: c.create_rectangle(gxv(a), gy - px(5), gxv(b), gy + px(5), fill=cc, outline="")
            for v in range(-6, 7, 2):
                c.create_line(gxv(v), gy + px(6), gxv(v), gy + px(10), fill="#4F8F6E"); c.create_text(gxv(v), gy + px(17), text=f"{v:+d}" if v else "0", font=("Consolas", 7), fill="#4F8F6E")
        clip = self.data.get("clip")
        if clip:
            v = clip["llr"]; nx = gxv(v)
            c.create_polygon(nx - px(6), gy - px(14), nx + px(6), gy - px(14), nx, gy - px(4), fill="#FFFFFF", outline="#000")
            vt, code = render.whole_verdict(v, self.style)
            glow(gx1, px(29), f"{render.whole_score_text(v, self.style)}   {vt}", ("Microsoft YaHei UI", 9, "bold"),
                 {"AI": self.style["col_ai"], "?": self.style["col_doubt"], "REAL": self.style["col_real"]}[code], anchor="e")
        c.create_line(col * 2, px(8), col * 2, h - px(8), fill="#1F3A2C")
        # 3. 选中框
        x = col * 2 + px(12)
        glow(x, px(13), "[ SELECT · 框尺寸 ]", sm, A)
        d = self._sel_det()
        if d:
            x1, y1, x2, y2 = d["xyxy"]; W, H = self.full.size
            st = dict(render.DEFAULT_STYLE); st.update(self.style)
            cb = render.Ctx(self.full.size, 1.0, st).box(d["xyxy"])
            glow(x, px(38), f"{d['name'][:14]}  {int(x2-x1)}×{int(y2-y1)}", ("Consolas", 12, "bold"), G)
            glow(x, px(58), f"@({int(x1)},{int(y1)})  占画面 {(x2-x1)*(y2-y1)/(W*H)*100:.1f}%", sm, "#7FD9A8")
            glow(x, px(74), f"显示尺寸 {cb[2]-cb[0]}×{cb[3]-cb[1]}  conf {d['conf']:.2f}" if not d.get("manual") else f"显示尺寸 {cb[2]-cb[0]}×{cb[3]-cb[1]}  手动框", sm, "#7FD9A8")
        else:
            glow(x, px(42), "单击预览里的框", ("Microsoft YaHei UI", 10), "#2C6E4B")

    # ------------------------------------------------------------------ 列表 / 选择
    def _sel_det(self):
        for d in self.data.get("dets", []):
            if d["id"] == self.sel: return d
        return None

    def _list_items(self):
        st = self.style
        return [d for d in self.data.get("dets", []) if d.get("manual") or (render.passes_conf(d, st) and (d["name"] != "person" or st["show_person"]))]

    def refresh_list(self, keep=False):
        items = self._list_items(); ids = [d["id"] for d in items]
        rows = []
        for d in items:
            x1, y1, x2, y2 = d["xyxy"]
            vis = "■" if d.get("visible", True) else "□"
            cf = " 手动" if d.get("manual") else f"{d['conf']:.2f}"
            rows.append(f"{vis} {d['name'][:12]:<12} {cf:>5} {int(x2-x1):>4}×{int(y2-y1):<4} {d.get('cn','')}")
        if keep and ids == self._lst_ids and rows == list(self.lst.get(0, "end")): return
        self.lst.delete(0, "end")
        for r in rows: self.lst.insert("end", r)
        self._lst_ids = ids
        if self.sel in ids: self.lst.selection_set(ids.index(self.sel)); self.lst.see(ids.index(self.sel))

    def _list_sel(self, e=None):
        s = self.lst.curselection()
        if s: self.select(self._lst_ids[s[0]], from_list=True)

    def select(self, did, from_list=False):
        self.sel = did; self.schedule_render(0)
        if not from_list:
            self.lst.selection_clear(0, "end")
            if did in self._lst_ids: i = self._lst_ids.index(did); self.lst.selection_set(i); self.lst.see(i)

    def toggle_vis(self):
        d = self._sel_det()
        if d: d["visible"] = not d.get("visible", True); self.refresh_list(); self.schedule_render(0)

    def show_all(self):
        for d in self.data.get("dets", []): d["visible"] = True
        self.refresh_list(); self.schedule_render(0)

    def edit_label(self):
        d = self._sel_det()
        if not d: messagebox.showinfo(APP_NAME, "先在列表或预览里选中一个框。"); return
        t = simpledialog.askstring("改标签", "中文标签（只改这张图的这个框；要全局改请编辑中文标签表）：", initialvalue=d.get("cn", ""), parent=self.root)
        if t is not None: d["cn"] = t; self.refresh_list(); self.schedule_render(0)
        if d.get("manual"):
            e = simpledialog.askstring("改标签", "英文/说明文字：", initialvalue=d.get("en", d["name"]), parent=self.root)
            if e is not None: d["en"] = e; self.schedule_render(0)

    def delete_box(self):
        d = self._sel_det()
        if not d: return
        if not d.get("manual"):
            d["visible"] = False; self.status("模型识别出的框只能隐藏（双击列表可恢复）。")
        else:
            self.data["dets"].remove(d); self.sel = None
        self.refresh_list(); self.schedule_render(0)

    def hit(self, ix, iy):
        best = None
        for d in render.visible_dets(self.data, self.style):
            x1, y1, x2, y2 = d["xyxy"]
            if x1 <= ix <= x2 and y1 <= iy <= y2:
                a = (x2 - x1) * (y2 - y1)
                if best is None or a < best[0]: best = (a, d)
        return best[1] if best else None

    # ------------------------------------------------------------------ 鼠标
    def _set_mode(self, m):
        self.mode = m; self.b_draw.set_on(m == "draw")
        self.cv.configure(cursor="tcross" if m == "draw" else "crosshair")
        if m == "draw": self.status("手动画框：在预览上按住左键拖动。Esc 退出。")

    def _down(self, e):
        if self.full is None: self.open_image(); return
        self.cv.focus_set()
        if self.mode == "draw":
            self._drag = ("draw", e.x, e.y); return
        d = self.hit(*self.c2i(e.x, e.y))
        if d: self.select(d["id"]); self._drag = None
        else: self._drag = ("pan", e.x, e.y, self._view_params())

    def _move(self, e):
        if not self._drag: return
        if self._drag[0] == "draw":
            self.cv.delete("rb"); _, x0, y0 = self._drag
            self.cv.create_rectangle(x0, y0, e.x, e.y, outline=self.style["color"], dash=(4, 3), width=2, tags="rb")
            ix0, iy0 = self.c2i(x0, y0); ix1, iy1 = self.c2i(e.x, e.y)
            self.sb_xy.configure(text=f"{abs(int(ix1-ix0))} × {abs(int(iy1-iy0))} px")
        else:
            _, x0, y0, (z, cx, cy) = self._drag
            if self.zoom is None: self.zoom = z
            self.center = (cx - (e.x - x0) / z, cy - (e.y - y0) / z); self.update_view()

    def _up(self, e):
        if self._drag and self._drag[0] == "draw":
            self.cv.delete("rb"); _, x0, y0 = self._drag
            W, H = self.full.size
            a, b = self.c2i(x0, y0), self.c2i(e.x, e.y)
            x1, x2 = sorted([max(0, min(W, a[0])), max(0, min(W, b[0]))]); y1, y2 = sorted([max(0, min(H, a[1])), max(0, min(H, b[1]))])
            if x2 - x1 > 6 and y2 - y1 > 6:
                self._man_n += 1
                nid = max([d["id"] for d in self.data["dets"]], default=-1) + 1
                d = {"id": nid, "name": f"manual{self._man_n}", "en": f"manual-{self._man_n:02d}", "conf": 1.0, "xyxy": [x1, y1, x2, y2],
                     "cn": self.opts["manual_label"], "visible": True, "manual": True}
                self.data["dets"].append(d); self.sel = nid; self.refresh_list(); self.schedule_render(0)
                self.status(f"已添加手动框 {int(x2-x1)}×{int(y2-y1)} px。可在列表里改标签。")
        self._drag = None

    def _pan_start(self, e):
        if self.full is not None: self._drag = ("pan", e.x, e.y, self._view_params())

    def _pan_move(self, e): self._move(e)

    def _hover(self, e):
        if self.full is None: return
        ix, iy = self.c2i(e.x, e.y); W, H = self.full.size
        if 0 <= ix < W and 0 <= iy < H: self.sb_xy.configure(text=f"x {int(ix)}  y {int(iy)}")
        if self.mode == "select": self.cv.configure(cursor="hand2" if self.hit(ix, iy) else "crosshair")

    def _wheel(self, e):
        w = self.root.winfo_containing(e.x_root, e.y_root)
        while w is not None:
            if w is self.pane: self.pane.wheel(e); return
            if w is self.cv:
                if self.full is not None:
                    z = (self.zoom or self._fitz()) * (1.2 if e.delta > 0 else 1 / 1.2)
                    self.set_zoom(z, anchor=self.c2i(e.x_root - self.cv.winfo_rootx(), e.y_root - self.cv.winfo_rooty()))
                return
            w = w.master

    def _space_down(self, e):
        if isinstance(self.root.focus_get(), tk.Entry) or self.compare: return
        self.compare = True; self.update_view()

    def _space_up(self, e):
        if isinstance(self.root.focus_get(), tk.Entry): return
        self.compare = self.b_cmp.on; self.update_view()

    def _cmp_toggle(self): self.compare = self.b_cmp.on; self.update_view()

    def toggle_scan(self):
        self.opts["scan"] = not self.opts["scan"]; self.b_scan.set_on(self.opts["scan"]); self.update_view()

    # ------------------------------------------------------------------ 导出 / 批量
    def _out_dir(self, base=None):
        if self.opts["out_dir"]: return Path(self.opts["out_dir"])
        b = base or (self.path.parent if self.path else engines.HOME_DIR)
        return Path(b) / "工作站输出"

    def _pick_out(self):
        p = filedialog.askdirectory(title="选择输出文件夹")
        if p: self.e_out.set(p); self.opts["out_dir"] = p

    def export_current(self):
        if not self._need_img(): return
        im, p, data, st, out = self.full, self.path, deepcopy(self.data), dict(self.style), self._out_dir()
        self.job("导出原图分辨率效果图", lambda log: engines.export(im, p, data, st, out),
                 lambda r: self.status(f"已导出：{r}（同名 JSON 记录了所有框、数值和样式）"))

    def open_out_dir(self):
        d = self._out_dir()
        if not d.exists(): messagebox.showinfo(APP_NAME, f"还没有输出：{d}"); return
        os.startfile(str(d))

    def batch_dialog(self):
        src = filedialog.askdirectory(title="选择要批量处理的照片文件夹")
        if not src: return
        out = Path(self.opts["out_dir"]) if self.opts["out_dir"] else Path(src) / "工作站输出"
        oo = {"mode": self.opts["orig_mode"], "regions": self.opts["orig_regions"], "size": int(self.opts["orig_size"]), "grid": 3} if self.opts["b_orig"] else None
        if not (self.opts["b_yolo"] or self.opts["b_clip"]):
            messagebox.showinfo(APP_NAME, "批量处理至少要勾选“识别框”或“AI 鉴别”其中一项（在“运行与导出”分组里）。"); return
        LogWindow(self, src, out, dict(self.style), self.opts["b_yolo"], self.opts["b_clip"], oo)

    # ------------------------------------------------------------------ 其它
    def edit_labels(self):
        p = self.cmap_path
        if not p.exists(): json.dump(self.cmap or {}, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        try: os.startfile(str(p))
        except Exception as e: messagebox.showinfo(APP_NAME, f"标签表位置：{p}\n{e}")
        self.status("改完标签表保存后，点“重新载入标签”。")

    def reload_labels(self):
        self.cmap, self.cmap_path = engines.load_labels()
        for d in self.data.get("dets", []):
            if not d.get("manual"): d["cn"] = self.cmap.get(d["name"], "")
        self.refresh_list(); self.schedule_render(0); self.status(f"已重新载入 {len(self.cmap)} 条中文标签")

    def show_help(self):
        HelpWindow(self.root)

    def about(self):
        messagebox.showinfo(f"关于 {APP_NAME}",
            f"{APP_NAME} {VERSION}  ·  DFY VISION STATION\n\n"
            "整合：AI 识别框工具（YOLO11 + 小波原生性）与 AI 图像鉴别器（CLIP）。\n全部离线、CPU 运行。\n\n"
            "YOLO11：Ultralytics（AGPL-3.0，商用需另购许可）\n"
            "CLIP 鉴别：Cozzolino 等 CVPR-W 2024，github.com/grip-unina（Apache-2.0）\n"
            "原生性：Milovanović & Rajković 2013 / 2015")


HELP_TEXT = """【这是什么】
把「AI 识别框工具」和「AI 图像鉴别器」合成一个 CPU 工作台。
重点是：在导出之前，实时预览识别框的样子——大小、尺寸、颜色、透明度、字体、位置。

【基本流程】
1. 文件 → 打开图片（Ctrl+O）。默认自动识别框；点击「AI 鉴别」按需加载 CLIP。
2. 在右侧任务窗格里调样式，预览立刻变化。所有尺寸以“1600px 长边”为基准，导出原图时等比放大，所见即所得。
3. Ctrl+S 导出：原图分辨率的效果图 + 同名 JSON（所有框、数值、样式）。或“批量”用同一套样式处理整个文件夹。

【预览操作】
滚轮：以鼠标为中心缩放　　左键拖空白处 / 右键拖：平移　　双击：适应窗口
单击框：选中，底部读数显示它的像素尺寸、位置、占画面比例
按住空格：临时看原图　　← →：同文件夹上一张 / 下一张
手动画框：工具栏“✚ 手动画框”，在预览上拖动；可在“识别结果”里改标签、隐藏、删除。

【几个关键设置】
最低置信度：识别时一次性取到 0.05，拖滑块就能即时看到不同阈值下会出现哪些框（与按该阈值重新识别结果一致）。
行人精度优先：person 下限按模型在 Penn-Fudan 标注上拟合（YOLO11s 为 0.81），只作用于 person。误报减少，漏检增加。
框体尺寸：以框中心等比放大/缩小，只改画法，不改 JSON 里记录的模型原始坐标。
整体不透明度：同时调所有元素；下面各项可以分别调。
双击任一滑块：恢复默认值。

【怎么看 AI 鉴别】
LLR > 0 判为 AI 生成；-1.30 ~ 0 存疑；< -1.30 判为实拍。P(AI) 是假设先验各 50% 时的换算。
分块检测：照片里只有一部分是 AI 图（比如摆在模特旁边的打印件）时用。
原生 32×32：仅对 CIFAKE 同类型的缩略图使用「运行 → 原生 32×32 鉴别」。模型分数写入导出的 JSON。
对 Midjourney、Firefly、SDXL 等较新生成器命中率低；翻拍、截图、重压缩都会变差。参考数值，不是鉴定结论。

【文件】
models\\yolo11s.onnx　识别框模型
模型\\clipdet.onnx + 25 个 .bin　鉴别模型（找不到时会自动使用桌面“AI图像鉴别器\\模型”）
label_map.json　中文标签表　　工作站设置.json　关闭时自动保存的样式
"""


def synth_sun(D, alpha=255):
    """复古未来的“合成波落日”：橙→品红渐变圆，下半部分横向切条。"""
    g = xpui.gradient(D, D, [(0, "#FFD34E"), (0.5, "#FF7A3D"), (1, "#E8248A")]).convert("RGBA")
    m = Image.new("L", (D, D), 0); md = ImageDraw.Draw(m); md.ellipse([0, 0, D - 1, D - 1], fill=alpha)
    for j in range(7):
        y = int(D * (0.42 + j * 0.085)); md.rectangle([0, y, D, y + max(1, int(D * 0.012 * (j + 1)))], fill=0)
    g.putalpha(m); return g


class HelpWindow(tk.Toplevel):
    def __init__(self, root):
        super().__init__(root); self.title("使用说明"); self.configure(bg=xpui.FACE); self.geometry(f"{px(720)}x{px(620)}")
        t = tk.Text(self, wrap="word", font=xpui.FONT, bg="#FFFFFF", relief="flat", padx=px(14), pady=px(10),
                    highlightthickness=1, highlightbackground="#7F9DB9")
        t.pack(fill="both", expand=True, padx=px(8), pady=px(8)); t.insert("1.0", HELP_TEXT); t.configure(state="disabled")
        XPButton(self, "确定", self.destroy, width=px(80)).pack(pady=(0, px(8)))


class LogWindow(tk.Toplevel):
    """批量处理：复古终端风格日志窗口。"""

    def __init__(self, app, src, out, style, do_yolo, do_clip, orig):
        super().__init__(app.root); self.app = app; self.stop_flag = False
        self.title("批量处理"); self.configure(bg=xpui.FACE); self.geometry(f"{px(760)}x{px(460)}")
        top = tk.Frame(self, bg=xpui.FACE); top.pack(fill="x", padx=px(8), pady=px(6))
        tk.Label(top, text=f"输入：{src}\n输出：{out}", font=xpui.FONT_S, bg=xpui.FACE, justify="left").pack(side="left")
        self.bstop = XPButton(top, "■ 停止", self._stop); self.bstop.pack(side="right")
        XPButton(top, "打开输出文件夹", lambda: out.exists() and os.startfile(str(out))).pack(side="right", padx=px(4))
        self.t = tk.Text(self, bg="#05080A", fg=xpui.PHOSPHOR, insertbackground=xpui.PHOSPHOR, font=("Consolas", 10), relief="flat",
                         highlightthickness=2, highlightbackground="#5A606B", padx=px(8), pady=px(6))
        self.t.pack(fill="both", expand=True, padx=px(8), pady=(0, px(8)))
        self.p = XPProgress(self, 200); self.p.pack(pady=(0, px(8))); self.p.start()
        self.log("C:\\VISION> batch --style current"); self.protocol("WM_DELETE_WINDOW", self._close)
        q = app.q
        def lg(m): q.put(lambda: self.log(m))
        def work(_log):
            try: engines.batch(app.eng, src, out, style, do_yolo, do_clip, orig, lg, stop=lambda: self.stop_flag)
            except Exception: lg("出错：\n" + traceback.format_exc())
            finally: q.put(self._done)
        app.job("批量处理", work)

    def log(self, m):
        if not self.winfo_exists(): return
        self.t.insert("end", m + "\n"); self.t.see("end")

    def _stop(self): self.stop_flag = True; self.log("正在停止（当前这张做完后停）…")

    def _done(self):
        if self.winfo_exists(): self.p.stop(); self.bstop.set_enabled(False); self.log("C:\\VISION> _")

    def _close(self): self.stop_flag = True; self.destroy()


def cli(argv):
    """命令行批量：AI视觉工作站.exe --cli <图片或文件夹> [--out DIR] [--style 预设.json] [--no-yolo] [--no-clip] [--orig fast|exact]"""
    import argparse
    ap = argparse.ArgumentParser(prog="AI视觉工作站 --cli"); ap.add_argument("src"); ap.add_argument("--out", default="")
    ap.add_argument("--style", default=""); ap.add_argument("--no-yolo", action="store_true"); ap.add_argument("--no-clip", action="store_true")
    ap.add_argument("--orig", choices=["fast", "exact"]); ap.add_argument("--regions", choices=["both", "boxes", "grid"], default="both")
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--pedestrian-profile", action="store_true", help="person 最低置信度提高到按模型校准的值（YOLO11s 0.81）并显示行人框")
    ap.add_argument("--cifake32", action="store_true", help="另外对原生 32×32 图片运行 CIFAKE 专用鉴别并写入 JSON")
    ap.add_argument("--grip-balanced", action="store_true", help="整图 CLIP 结果应用 GRIP 二分类阈值")
    a = ap.parse_args(argv)
    try: sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception: pass
    st = {}
    if a.style:
        s = json.load(open(a.style, encoding="utf-8")); st = s.get("style", s)
    elif SETTINGS.exists():
        try: st = json.load(open(SETTINGS, encoding="utf-8")).get("style", {})
        except Exception: pass
    out = a.out or (Path(a.src) if Path(a.src).is_dir() else Path(a.src).parent) / "工作站输出"
    if a.pedestrian_profile:
        st.update(pedestrian_profile=True, show_person=True)
    if a.grip_balanced:
        st["grip_balanced"] = True
    logf = open(Path(out).parent / "工作站_命令行日志.txt", "w", encoding="utf-8") if not sys.stdout else None
    def log(m):
        if logf: logf.write(m + "\n"); logf.flush()
        else:
            try: print(m)
            except Exception:                           # 控制台编码不支持中文时也不能崩
                try: print(m.encode("ascii", "replace").decode())
                except Exception: pass
    oo = {"mode": a.orig, "regions": a.regions, "size": a.size, "grid": 3} if a.orig else None
    expected = len(engines.list_inputs(a.src))
    count = engines.batch(engines.Engines(), a.src, out, st, not a.no_yolo, not a.no_clip, oo, log, cifake32=a.cifake32)
    if logf: logf.close()
    return 0 if count and count == expected else 1


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--cli":
        return cli(sys.argv[2:])
    try:
        import ctypes; ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception: pass
    root = tk.Tk()
    try:
        app = App(root)
        if len(sys.argv) > 1 and os.path.isfile(sys.argv[1]):      # 支持把图片拖到 exe 图标上打开
            root.after(300, lambda: app.open_image(sys.argv[1]))
        root.mainloop()
    except Exception:
        msg = traceback.format_exc()
        try: (engines.HOME_DIR / "工作站_错误日志.txt").write_text(msg, encoding="utf-8")
        except Exception: pass
        try:
            import ctypes; ctypes.windll.user32.MessageBoxW(None, msg[-1500:], f"{APP_NAME} 出错", 0x10)
        except Exception: print(msg)


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()     # 原生性分析用 spawn 进程池；打包成 exe 后必须有这一行，否则子进程会重新打开主窗口
    sys.exit(main())

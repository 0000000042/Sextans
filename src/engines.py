# -*- coding: utf-8 -*-
"""引擎封装：YOLO11 识别框（hud_app）、CLIP 鉴别（clipdet_app）、小波原生性（wavecomplexity），原版算法原样调用。"""
import os, sys, json, csv, time
from pathlib import Path
from PIL import Image, ImageOps

FROZEN = getattr(sys, "frozen", False)
APP_DIR = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
HOME_DIR = Path(sys.executable).resolve().parent if FROZEN else Path(__file__).resolve().parent.parent
os.environ.setdefault("DFY_HUD_HOME", str(HOME_DIR))

import hud_app, clipdet_app            # noqa: E402  原版引擎
import dfy_runtime                     # noqa: E402  设备 / 线程自适应
import render                          # noqa: E402

EXTS = (".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".bmp")
DESKTOP = Path(os.path.expanduser("~")) / "Desktop"


def find_yolo():
    if os.getenv("SEXTANS_YOLO_MODEL"):
        return Path(os.environ["SEXTANS_YOLO_MODEL"])
    for p in [HOME_DIR / "models", APP_DIR / "models", HOME_DIR]:
        ms = sorted(p.glob("*.onnx")) if p.exists() else []
        ms = [m for m in ms if not m.name.startswith("clipdet")]
        if ms: return ms[0]
    return None


def find_clip():
    if os.getenv("SEXTANS_CLIP_MODEL"):
        return Path(os.environ["SEXTANS_CLIP_MODEL"])
    for d in [HOME_DIR / "模型", HOME_DIR / "models", dfy_runtime.shared_model_dir(clipdet_app.CLIP_MODEL_STORE),
              HOME_DIR.parent / "UrsaMajor" / "模型",
              DESKTOP / "AI图像鉴别器" / "模型", HOME_DIR.parent / "AI图像鉴别器" / "模型"]:
        p = d / "clipdet.onnx"
        if p.exists(): return p
    return None


def load_labels():
    for p in [HOME_DIR / "label_map.json", APP_DIR / "label_map.json"]:
        if p.exists():
            try: return json.load(open(p, encoding="utf-8")), p
            except Exception: pass
    return {}, HOME_DIR / "label_map.json"


def open_image(path):
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def classify_thumbnail(image):
    if image.size != (32, 32):
        raise ValueError("CIFAKE 模式仅支持原生 32×32 缩略图。一般照片请使用 CLIP。")
    from thumbnail32 import score
    logit = score(image)
    return {"method": "CIFAKE-32 texture MLP", "logit": logit,
            "verdict": "FAKE" if logit > 0 else "REAL"}


class Engines:
    def __init__(self):
        self.yolo = None; self.clip = None

    def get_yolo(self, log=print):
        if self.yolo is None:
            m = find_yolo()
            if not m: raise RuntimeError("找不到 YOLO 模型：请把 yolo11s.onnx 放进程序旁的 models 文件夹")
            log(f"加载 YOLO 模型 {m.name} …"); self.yolo = hud_app.Detector(m, log)
            log(f"YOLO 推理设备：{self.yolo.device}")
        return self.yolo

    def get_clip(self, log=print):
        if self.clip is None:
            m = find_clip()
            if not m: raise RuntimeError("找不到 CLIP 鉴别模型（clipdet.onnx + 25 个 .bin）：请运行一键部署自动下载，或把“模型”文件夹放在程序旁边")
            log("加载 CLIP 鉴别模型（约 1.2 GB，首次十几秒）…"); self.clip = clipdet_app.Detector(m, log)
            log(f"CLIP 推理设备：{self.clip.device}")
        return self.clip

    # ---- 识别：一次用 0.05 的低阈值跑完，界面里拖动阈值即可实时预览（NMS 结果与按阈值重跑一致）
    def detect(self, im, cmap, log=print):
        det = self.get_yolo(log)
        dets, pmax = det.run(im, conf=0.05)
        floor = hud_app.pedestrian_threshold(det.model_name)[0]           # 行人精度优先：按模型校准的 person 下限
        out = [{"id": i, "name": n, "conf": c, "xyxy": b, "cn": cmap.get(n, ""), "visible": True,
                **({"person_floor": floor} if n == "person" else {})} for i, (n, c, b) in enumerate(dets)]
        return out, pmax

    def classify(self, im, grid, log=print):
        det = self.get_clip(log)
        v = float(det.llr([im])[0]); tr = []
        if grid:
            if grid > min(im.size):
                raise ValueError("图片尺寸小于分块数，请减少分块。")
            grid_tiles = clipdet_app.tiles(im, grid)                          # 显卡上一次算完整个网格
            tr = list(zip(grid_tiles, (float(x) for x in det.llr([im.crop(b) for b, _ in grid_tiles]))))
        return {"llr": v, "tiles": tr, "grid": grid}

    def originality(self, im, dets, path, o, log=print):
        tup = [(d["name"], d["conf"], d["xyxy"]) for d in dets]
        res, refC = hud_app.originality(im, tup, Path(path), o, log)
        # 给结果标上对应的识别框 id，供渲染时匹配
        for x in res:
            if x.get("kind") == "det":
                for d in dets:
                    if d["name"] == x["name"] and d["xyxy"] == x["xyxy"]: x["_id"] = d["id"]; break
        return res, refC


def export(im, path, data, style, out_dir, model_name="yolo11s.onnx"):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    path = Path(path)
    res = render.render(im, im.size, 1.0, data, style)
    stem = hud_app.output_stem(path)          # a.jpg + a.png in one folder → a_jpg_工作站 / a_png_工作站
    jp = out_dir / (stem + "_工作站.jpg"); res.save(jp, quality=95)
    st = dict(render.DEFAULT_STYLE); st.update(style)
    clip = data.get("clip"); orig = data.get("orig")
    rec = {"file": path.name, "model": data.get("model", model_name) if data.get("pmax") is not None else None,
           "conf_threshold": st["conf"], "person_max_conf": round(data["pmax"], 4) if data.get("pmax") is not None else None,
           "detections": [{"class": d["name"], "conf": round(d["conf"], 4), "xyxy": [round(v, 1) for v in d["xyxy"]],
                           **({"manual": True, "label": d.get("cn", "")} if d.get("manual") else {})}
                          for d in data.get("dets", []) if render.passes_conf(d, st)],
           "ai_detect": ({"method": "CLIP ViT-L/14 + linear (Cozzolino et al., CVPR-W 2024)", "llr": round(clip["llr"], 4),
                          "p_ai": round(render.p_ai(clip["llr"]), 4), "verdict": render.whole_verdict(clip["llr"], st)[0],
                          "tiles": {n: round(v, 4) for (b, n), v in clip.get("tiles", [])}} if clip else None),
           "originality": ({"method": "wavelet hidden Markov tree statistical complexity (Milovanović & Rajković 2013; 2015)",
                            "reference_person_C": orig[1], "regions": [{k: v for k, v in x.items() if k != "_id"} for x in orig[0]]} if orig else None),
           "style": st}
    if data.get("cifake32"):
        rec["cifake32"] = data["cifake32"]
    if clip and st.get("grip_balanced"):
        rec["ai_detect"].update(profile="grip-balanced", threshold=render.GRIP_THRESHOLD,
                                original_verdict=render.verdict(clip["llr"])[0])
    with (out_dir / (stem + "_工作站.json")).open("w", encoding="utf-8") as file:
        json.dump(rec, file, ensure_ascii=False, indent=1)
    return jp


def list_inputs(p):
    p = Path(p)
    if p.is_file(): return [p]
    return sorted(x for x in p.iterdir() if x.suffix.lower() in EXTS and not x.stem.endswith(("_HUD", "_鉴别", "_工作站")))


def batch(eng, inp, out_dir, style, do_yolo, do_clip, orig_opts, log, stop=lambda: False, cifake32=False):
    files = list_inputs(inp)
    if not files: log("没有找到图片（支持 jpg/png/webp/tif/bmp）"); return 0
    out_dir = Path(out_dir) if out_dir else (Path(inp) if Path(inp).is_dir() else Path(inp).parent) / "工作站输出"
    cmap, _ = load_labels(); st = dict(render.DEFAULT_STYLE); st.update(style)
    log(f"共 {len(files)} 张，输出到：{out_dir}")
    rows, n, t0 = [], 0, time.time()
    for f in files:
        if stop(): log("已停止。"); break
        try:
            im = open_image(f); data = {"dets": []}
            if cifake32: data["cifake32"] = classify_thumbnail(im)
            if do_yolo:
                data["dets"], data["pmax"] = eng.detect(im, cmap, log)
                data["model"] = eng.yolo.model_name
            if do_clip: data["clip"] = eng.classify(im, st["grid"], log)
            if orig_opts and do_yolo:
                data["orig"] = eng.originality(im, [d for d in data["dets"] if render.passes_conf(d, st)], f, orig_opts, log)
            export(im, f, data, style, out_dir)
            msg = f"{f.name}"
            if cifake32: msg += f"  CIFAKE-32 {data['cifake32']['verdict']}"
            if do_yolo: msg += f"  框 {len(render.visible_dets(data, st))}  person {data['pmax']:.2f}"
            if do_clip:
                v = data["clip"]["llr"]; msg += f"  LLR {v:+.2f} {render.whole_verdict(v, st)[0]}"
                rows.append([str(f), round(v, 4), round(render.p_ai(v), 4), render.whole_verdict(v, st)[0],
                             json.dumps({nm: round(x, 4) for (b, nm), x in data["clip"]["tiles"]}, ensure_ascii=False) if data["clip"]["tiles"] else ""])
            log(msg); n += 1
        except Exception as e:
            log(f"{f.name} 失败：{e}")
    if rows:
        with open(Path(out_dir) / "鉴别结果.csv", "w", newline="", encoding="utf-8-sig") as fh:
            heading = "GRIP均衡判定" if st.get("grip_balanced") else "判定"
            w = csv.writer(fh); w.writerow(["文件", "LLR", "P(AI)", heading, "分块LLR"]); w.writerows(rows)
    log(f"完成 {n}/{len(files)} 张，用时 {time.time()-t0:.0f} 秒。")
    return n

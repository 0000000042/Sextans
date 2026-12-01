"""Fit detection thresholds with the project's ONNX postprocessing. See README."""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def predict_with(model):
    from hud_app import Detector, NAMES
    detector = Detector(model)
    return lambda image: detector.run(image, conf=0.05)[0], NAMES


def overlap(a, b):
    area = lambda r: max(0, r[2]-r[0]) * max(0, r[3]-r[1])
    inter = area([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])])
    return inter / max(1e-9, area(a) + area(b) - inter)


def matches(predictions, labels):
    remaining = list(labels)
    result = []
    for name, score, box in sorted(predictions, key=lambda row: -row[1]):
        choices = [(overlap(box, target), i) for i, (cls, target) in enumerate(remaining) if cls == name]
        iou, i = max(choices, default=(0, -1))
        if iou >= 0.5:
            remaining.pop(i)
        result.append((score, iou >= 0.5))
    return result, len(labels)


def metrics(rows, threshold):
    total = sum(count for _, count in rows)
    decisions = [hit for items, _ in rows for score, hit in items if score >= threshold]
    tp = sum(decisions)
    return {"images": len(rows), "labels": total, "tp": tp, "fp": len(decisions)-tp,
            "fn": total-tp, "f1": 2*tp / max(1, total+len(decisions))}


def samples(args, names):
    if args.penn:
        paths = sorted((args.penn / "PNGImages").glob("*.png"))
        if not paths:
            raise ValueError(f"No PNGImages in {args.penn}")
        for path in paths:
            annotations = (args.penn / "Annotation" / (path.stem + ".txt")).read_text()
            coords = re.findall(r"Bounding box[^\n]*?: \((\d+), (\d+)\) - \((\d+), (\d+)\)", annotations)
            if not coords:
                raise ValueError(f"Missing pedestrian boxes for {path.name}")
            labels = [("person", [int(x)-1, int(y)-1, int(r), int(b)]) for x,y,r,b in coords]
            yield "pedestrian", path.name.startswith("PennPed"), path, labels
    if args.coco:
        paths = sorted((args.coco / "images/train2017").glob("*.jpg"))
        if not paths or not (args.coco / "labels/train2017").is_dir():
            raise ValueError(f"Missing COCO images or labels in {args.coco}")
        for path in paths:
            with Image.open(path) as image:
                w,h = image.size
            label = args.coco / "labels/train2017" / (path.stem + ".txt")
            boxes = []
            for line in label.read_text().splitlines() if label.exists() else []:
                cls, x, y, bw, bh = map(float, line.split())
                boxes.append((names[int(cls)], [(x-bw/2)*w,(y-bh/2)*h,(x+bw/2)*w,(y+bh/2)*h]))
            held_out = int(hashlib.sha256(path.name.encode()).hexdigest(), 16) % 3 == 0
            yield "coco128", held_out, path, boxes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--penn", type=Path)
    parser.add_argument("--coco", type=Path)
    args = parser.parse_args()
    if not (args.penn or args.coco):
        parser.error("Provide --penn or --coco")
    predict, names = predict_with(args.model)
    groups = {}
    for domain, held_out, path, labels in samples(args, names):
        with Image.open(path) as image:
            predictions = predict(image.convert("RGB"))
        if domain == "pedestrian":
            predictions = [p for p in predictions if p[0] == "person"]
        groups.setdefault(domain, [[], []])[held_out].append(matches(predictions, labels))
    if not groups:
        parser.error("No dataset images found")
    for domain, (train, test) in groups.items():
        if not train or not test:
            parser.error("Both fitting and evaluation splits must contain images")
        threshold = max((i/100 for i in range(5, 96)), key=lambda t: (metrics(train,t)["f1"], -abs(t-0.25)))
        print(json.dumps({"domain":domain,"model":args.model.name,"fit_images":len(train),"threshold":threshold,
                          "baseline":metrics(test,0.25),"fitted":metrics(test,threshold)}),flush=True)


if __name__ == "__main__":
    main()

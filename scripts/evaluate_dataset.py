"""Self-contained YOLO-format detection benchmark script.

Evaluates any Ultralytics detector (pretrained or fine-tuned) on a folder of
images and YOLO-format label files, reporting Precision, Recall, F1, FDR, and
mean per-image latency.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from parking_engine import (
    DEFAULT_DETECTOR,
    detect_vehicles_v2,
    overlap,
    read_image,
    resolve_device,
    resolve_weight,
    save_json,
)


def load_yolo_labels(label_path: Path) -> list[list[float]]:
    """Read normalized [x1, y1, x2, y2] boxes from a YOLO .txt annotation file."""
    if not label_path.exists():
        return []
    boxes: list[list[float]] = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cx, cy, bw, bh = map(float, parts[1:5])
        boxes.append([cx - bw / 2.0, cy - bh / 2.0, cx + bw / 2.0, cy + bh / 2.0])
    return boxes


def evaluate_predictions(
    preds: dict[str, list[tuple[float, list[float]]]],
    truths: dict[str, list[list[float]]],
    iou_thresh: float = 0.50,
) -> dict:
    """Compute greedy IoU-matched TP / FP / FN / Precision / Recall / F1 / FDR."""
    tp = fp = fn = 0
    for name, gt_boxes in truths.items():
        used = [False] * len(gt_boxes)
        det_list = sorted(preds.get(name, []), key=lambda item: -item[0])
        for _, box in det_list:
            best_i, best_iou = -1, 0.0
            for idx, gt in enumerate(gt_boxes):
                if used[idx]:
                    continue
                score = overlap(box, gt)
                if score > best_iou:
                    best_i, best_iou = idx, score
            if best_i >= 0 and best_iou >= iou_thresh:
                used[best_i] = True
                tp += 1
            else:
                fp += 1
        fn += sum(not u for u in used)

    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2.0 * precision * recall / max(1e-9, precision + recall)
    fdr = 1.0 - precision
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "fdr": round(fdr, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True, help="Directory containing evaluation images")
    parser.add_argument("--labels", type=Path, required=True, help="Directory containing matching YOLO .txt labels")
    parser.add_argument("--pattern", default="*.jpg", help="Image glob pattern (default: *.jpg)")
    parser.add_argument("--detector", type=Path, default=DEFAULT_DETECTOR, help="Detector weight path")
    parser.add_argument("--conf", type=float, default=0.35, help="Detection confidence threshold")
    parser.add_argument("--imgsz", type=int, default=1280, help="Inference resolution")
    parser.add_argument("--iou", type=float, default=0.50, help="IoU matching threshold")
    parser.add_argument("--device", default="auto", help="Device: auto, cpu, or CUDA index")
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON report path")
    args = parser.parse_args()

    image_paths = sorted(args.images.glob(args.pattern))
    if not image_paths:
        raise FileNotFoundError(f"No images matched {args.pattern!r} in {args.images}")

    det_weight = resolve_weight(args.detector, "yolo26m.pt")
    dev = resolve_device(args.device)
    model = YOLO(det_weight)

    truths = {p.name: load_yolo_labels(args.labels / f"{p.stem}.txt") for p in image_paths}
    preds: dict[str, list[tuple[float, list[float]]]] = {}

    t0 = perf_counter()
    for path in image_paths:
        img = read_image(path)
        h, w = img.shape[:2]
        dets = detect_vehicles_v2(model, img, conf=args.conf, imgsz=args.imgsz, device=dev)
        preds[path.name] = [
            (d["confidence"], [d["bbox"][0] / w, d["bbox"][1] / h, d["bbox"][2] / w, d["bbox"][3] / h])
            for d in dets
        ]
    mean_ms = round((perf_counter() - t0) * 1000.0 / len(image_paths), 1)

    metrics = evaluate_predictions(preds, truths, iou_thresh=args.iou)
    report = {
        "detector": det_weight,
        "images": len(image_paths),
        "conf": args.conf,
        "imgsz": args.imgsz,
        "iou_thresh": args.iou,
        "mean_ms": mean_ms,
        **metrics,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.output is not None:
        save_json(args.output, report)


if __name__ == "__main__":
    main()

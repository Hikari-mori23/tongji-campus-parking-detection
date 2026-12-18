"""Campus Two-Wheeler Illegal Parking Detection Engine (V2).

A fixed-camera illegal parking detection system for campus bicycles and
e-bikes combining YOLO26m detection, near-line YOLO26m-seg ground-contact
wheel-band segmentation, and occlusion-resilient temporal video tracking.

Key technical components:
1. Single-pass full-frame detection (1280px) with class-agnostic NMS and
   containment fragment suppression to merge duplicate bicycle/motorcycle boxes.
2. Dual-path spatial positioning:
   - Fast path (far from boundary): direct bottom-midpoint polygon test.
   - Precision path (near boundary): crop + YOLO26m-seg instance mask, discard
     the upper 70% of the vehicle body to eliminate perspective bias from
     elevated baskets/handlebars, and measure signed boundary distances from
     left/right wheel ground-contact points in the lower 30% wheel band.
3. Smart border-clipping handling: separates bottom-edge wheel occlusion
   (routed to manual review) from harmless left/right side clipping.
4. Video temporal logic: frame-strided Hungarian tracking with 3.5s stationary
   occlusion memory, a 2.5s stationary confirmation window to separate passing
   riders from parked vehicles, and 1.65s weighted multi-frame voting (>=82%).
"""

from __future__ import annotations

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
import json
import math
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.optimize import linear_sum_assignment
import torch
from ultralytics import YOLO


HERE = Path(__file__).resolve().parent
DEFAULT_DETECTOR = HERE / "model_weights" / "yolo26m.pt"
DEFAULT_SEGMENTER = HERE / "model_weights" / "yolo26m-seg.pt"

PHOTO_COLORS = {
    "inside": (56, 200, 57),
    "outside": (65, 57, 240),
    "review": (25, 222, 255),
}
PHOTO_LABELS = {"inside": "IN ZONE", "outside": "OUTSIDE", "review": "REVIEW"}

VIDEO_COLORS = {
    "outside": (73, 68, 246),
    "inside": (96, 215, 66),
    "review": (26, 225, 253),
    "moving": (26, 225, 253),
}
VIDEO_NAMES = {
    "outside": "违停",
    "inside": "合规停放",
    "review": "待复核",
    "moving": "路过／移动",
}

SUPPORT_SECONDS = 2.5
MAX_LOST_MOVING_SECONDS = 0.60
MAX_LOST_STATIONARY_SECONDS = 3.50


# ---------------------------------------------------------------------------
# Runtime, I/O, and geometry helpers
# ---------------------------------------------------------------------------

def resolve_device(device: str | int = "auto") -> str | int:
    """Resolve 'auto' to GPU 0 if CUDA is available, otherwise 'cpu'."""
    if isinstance(device, int):
        return device
    if str(device).lower() == "auto":
        return 0 if torch.cuda.is_available() else "cpu"
    return int(device) if str(device).isdigit() else str(device)


def resolve_weight(weight: Path | str, fallback_name: str) -> str:
    """Return local weight path if present, otherwise fallback to Ultralytics hub name."""
    p = Path(weight)
    if p.exists():
        return str(p)
    return fallback_name


def read_image(path: Path) -> np.ndarray:
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot open image: {path}")
    return image


def save_json(path: Path, data: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def save_image(path: Path, image: np.ndarray, quality: int = 95) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix or ".jpg"
    params = [cv2.IMWRITE_JPEG_QUALITY, quality] if ext.lower() in (".jpg", ".jpeg") else []
    ok, encoded = cv2.imencode(ext, image, params)
    if not ok:
        raise RuntimeError(f"Could not encode image: {path}")
    encoded.tofile(path)


def overlap(a: list[float] | np.ndarray, b: list[float] | np.ndarray) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(0.0, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / max(area_a + area_b - inter, 1.0)


def containment(inner: list[float], outer: list[float]) -> float:
    x1, y1 = max(inner[0], outer[0]), max(inner[1], outer[1])
    x2, y2 = min(inner[2], outer[2]), min(inner[3], outer[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_in = max(1.0, (inner[2] - inner[0]) * (inner[3] - inner[1]))
    return inter / area_in


def load_camera_zone(path: Path, shape: tuple[int, ...]) -> tuple[np.ndarray, float]:
    """Load parking polygon from either custom JSON or Labelme JSON format."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if "parking_polygon" in data:
        ref_w, ref_h = data["frame_size"]
        pts = data["parking_polygon"]
    else:
        (pts,) = [item["points"] for item in data["shapes"] if item["label"] == "parking_allowed"]
        ref_w, ref_h = data["imageWidth"], data["imageHeight"]
    h, w = shape[:2]
    if abs(w / h - ref_w / ref_h) > 0.02:
        raise ValueError("Image and zone reference aspect ratios differ")
    polygon = np.array(pts, dtype=np.float32) * np.array((w / ref_w, h / ref_h), dtype=np.float32)
    return polygon, 20.0 * w / ref_w


def actual_boundary(polygon: np.ndarray, width: int) -> np.ndarray:
    """Keep real curb/parking lines and exclude synthetic left/right image-border edges."""
    pairs = zip(polygon, np.roll(polygon, -1, axis=0))
    segments = [
        (p, q)
        for p, q in pairs
        if not (max(p[0], q[0]) <= 0.005 * width or min(p[0], q[0]) >= 0.995 * width)
    ]
    return np.asarray(segments, dtype=np.float32)


def signed_distances(points: list[list[float]], polygon: np.ndarray, segments: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    start, end = segments[:, 0], segments[:, 1]
    delta = end - start
    relative = pts[:, None, :] - start
    denom = np.maximum((delta ** 2).sum(axis=1), 1e-6)
    fraction = np.clip((relative * delta).sum(axis=2) / denom, 0.0, 1.0)
    lengths = np.linalg.norm(relative - fraction[:, :, None] * delta, axis=2).min(axis=1)
    signs = np.array(
        [1.0 if cv2.pointPolygonTest(polygon, (float(p[0]), float(p[1])), False) >= 0 else -1.0 for p in pts],
        dtype=np.float32,
    )
    return lengths * signs


def boundary_near_box_bottom(segment: np.ndarray, box: list[float], padding: float) -> bool:
    x1, y1, x2, y2 = box
    left = math.floor(x1 - padding)
    top = math.floor(y2 - 0.35 * (y2 - y1) - padding)
    right = math.ceil(x2 + padding)
    bottom = math.ceil(y2 + padding)
    rect = (left, top, right - left + 1, bottom - top + 1)
    a = tuple(np.rint(segment[0]).astype(int).tolist())
    b = tuple(np.rint(segment[1]).astype(int).tolist())
    return bool(cv2.clipLine(rect, a, b)[0])


def box_context(vehicle: dict, shape: tuple[int, ...]) -> tuple[float, float, bool, bool]:
    x1, y1, x2, y2 = vehicle["bbox"]
    h, w = shape[:2]
    margin = 20.0 * w / 4096.0
    tolerance = max(margin / 4.0, 0.04 * (y2 - y1))
    edge_tol = 5.0 * w / 4096.0
    bottom_clipped = (h - 1 - y2) <= edge_tol
    side_clipped = min(x1, w - 1 - x2) <= edge_tol
    return margin, tolerance, bottom_clipped, side_clipped


# ---------------------------------------------------------------------------
# Detection & Near-line Ground-Contact Segmentation
# ---------------------------------------------------------------------------

def allowed_classes(model: YOLO) -> list[int]:
    names = model.names
    allowed = {"bicycle", "motorcycle", "ebike", "two_wheeler"}
    if isinstance(names, dict):
        return [int(i) for i, n in names.items() if n in allowed]
    return [i for i, n in enumerate(names) if n in allowed]


def detect_vehicles_v2(
    model: YOLO,
    image: np.ndarray,
    conf: float = 0.25,
    imgsz: int = 1280,
    device: str | int = "auto",
    monitored_polygon: np.ndarray | None = None,
) -> list[dict]:
    """Single-pass full-frame detection with class-agnostic NMS & fragment suppression."""
    dev = resolve_device(device)
    classes = allowed_classes(model)
    res = model.predict(
        image, classes=classes, conf=conf, imgsz=imgsz, device=dev, verbose=False
    )[0]
    boxes = res.boxes.xyxy.cpu().numpy()
    scores = res.boxes.conf.cpu().numpy()
    clss = res.boxes.cls.cpu().numpy()

    candidates = []
    for box, score, cid in zip(boxes, scores, clss):
        x1, y1, x2, y2 = box.tolist()
        if monitored_polygon is not None:
            if cv2.pointPolygonTest(monitored_polygon, ((x1 + x2) / 2.0, y2), False) < 0:
                continue
        candidates.append({
            "bbox": [x1, y1, x2, y2],
            "confidence": float(score),
            "model_class": model.names[int(cid)],
        })

    kept: list[dict] = []
    for cand in sorted(candidates, key=lambda c: -c["confidence"]):
        if any(
            overlap(cand["bbox"], old["bbox"]) >= 0.45
            or containment(cand["bbox"], old["bbox"]) >= 0.85
            for old in kept
        ):
            continue
        kept.append(cand)
    return kept


def ground_contact_points(
    image: np.ndarray,
    vehicle: dict,
    seg_model: YOLO,
    device: str | int = "auto",
) -> tuple[list[list[float]], float | None]:
    """Extract lowest-band ground contact points from left/right wheel halves."""
    dev = resolve_device(device)
    h, w = image.shape[:2]
    x1, y1, x2, y2 = vehicle["bbox"]
    dx, dy = (x2 - x1) * 0.20, (y2 - y1) * 0.20
    cx1, cy1 = max(0, int(x1 - dx)), max(0, int(y1 - dy))
    cx2, cy2 = min(w, int(math.ceil(x2 + dx))), min(h, int(math.ceil(y2 + dy)))
    crop = image[cy1:cy2, cx1:cx2]
    if crop.size == 0:
        return [], None

    classes = allowed_classes(seg_model)
    res = seg_model.predict(
        crop, classes=classes, conf=0.20, imgsz=640,
        device=dev, retina_masks=True, verbose=False,
    )[0]
    if res.masks is None or len(res.boxes) == 0:
        return [], None

    offsets = np.array([cx1, cy1, cx1, cy1], dtype=np.float32)
    matches = [overlap(vehicle["bbox"], b.tolist()) for b in (res.boxes.xyxy.cpu().numpy() + offsets)]
    idx = int(np.argmax(matches))
    if matches[idx] < 0.45:
        return [], None

    mask = res.masks.data[idx].cpu().numpy() > 0.5
    ys, xs = np.where(mask)
    if ys.size < 20:
        return [], float(matches[idx])

    y_min, y_max = float(ys.min()), float(ys.max())
    x_min, x_max = float(xs.min()), float(xs.max())
    mh = max(1.0, y_max - y_min)
    mw = max(1.0, x_max - x_min)

    # Restrict to the lower 30% of the mask so elevated handlebars/baskets/pedals
    # never pull contact estimates upward across the parking boundary.
    low_band_y = y_max - 0.30 * mh
    n_parts = 2 if (mw / mh) >= 0.75 else 1
    edges_x = np.linspace(x_min, x_max + 1.0, n_parts + 1)
    points: list[list[float]] = []
    for part in range(n_parts):
        sel = (xs >= edges_x[part]) & (xs < edges_x[part + 1]) & (ys >= low_band_y)
        py, px = ys[sel], xs[sel]
        if py.size < 8:
            continue
        lower = float(np.percentile(py, 96))
        rim = py >= lower - 2.5
        points.append([float(np.median(px[rim])) + cx1, lower + cy1])

    if not points:
        lower = float(np.percentile(ys, 97))
        rim = ys >= lower - 2.5
        points.append([float(np.median(xs[rim])) + cx1, lower + cy1])
    return points, float(matches[idx])


def classify_vehicles_v2(
    image: np.ndarray,
    vehicles: list[dict],
    polygon: np.ndarray,
    seg_model: YOLO,
    *,
    near_padding_4096: float = 40.0,
    conf_far: float = 0.35,
    conf_near: float = 0.45,
    device: str | int = "auto",
) -> tuple[np.ndarray, list[dict]]:
    """Classify each detected vehicle into inside / outside / review."""
    dev = resolve_device(device)
    h, w = image.shape[:2]
    edges = actual_boundary(polygon, w)
    padding = near_padding_4096 * w / 4096.0
    records = []

    for v in vehicles:
        margin, tol, bottom_clipped, side_clipped = box_context(v, image.shape)
        is_near = any(boundary_near_box_bottom(seg, v["bbox"], padding) for seg in edges)
        method = "segmentation" if is_near else "midpoint"
        contact_pts: list[list[float]] = []
        contact_dists: list[float] = []

        if bottom_clipped:
            status = "review"
        elif not is_near:
            x1, _, x2, y2 = v["bbox"]
            d = float(cv2.pointPolygonTest(polygon, ((x1 + x2) / 2.0, y2), True))
            contact_pts = [[(x1 + x2) / 2.0, y2]]
            contact_dists = [round(d, 1)]
            if v["confidence"] < conf_far or abs(d) <= margin:
                status = "review"
            elif side_clipped and d < 0:
                status = "review"
            else:
                status = "inside" if d > 0 else "outside"
        else:
            if v["confidence"] < conf_near:
                status = "review"
            else:
                pts, _ = ground_contact_points(image, v, seg_model, device=dev)
                contact_pts = [[round(p[0], 1), round(p[1], 1)] for p in pts]
                if not pts:
                    status = "review"
                else:
                    md = signed_distances(pts, polygon, edges).tolist()
                    contact_dists = [round(x, 1) for x in md]
                    if min(md) > tol and not (side_clipped and min(md) < 2.0 * tol):
                        status = "inside"
                    elif max(md) < -max(tol, margin) and not side_clipped:
                        status = "outside"
                    else:
                        status = "review"

        records.append({
            **v,
            "near_boundary": is_near,
            "method": method,
            "status": status,
            "contact_points": contact_pts,
            "contact_distances": contact_dists,
        })
    return edges, records


# ---------------------------------------------------------------------------
# Still Photo Pipeline
# ---------------------------------------------------------------------------

def annotate_photo(image: np.ndarray, edges: np.ndarray, records: list[dict]) -> np.ndarray:
    display = image.copy()
    text_scale = max(0.65, image.shape[1] / 3700.0)
    thickness = max(2, round(image.shape[1] / 950.0))
    for first, second in np.rint(edges).astype(int):
        cv2.line(display, tuple(first), tuple(second), (235, 210, 40), thickness, cv2.LINE_AA)
    for rec in records:
        x1, y1, x2, y2 = np.rint(rec["bbox"]).astype(int)
        status = rec["status"]
        color = PHOTO_COLORS[status]
        cv2.rectangle(display, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)
        for pt in rec.get("contact_points", []):
            cv2.circle(display, (round(pt[0]), round(pt[1])), thickness + 4, color, -1, cv2.LINE_AA)
        label = f"{rec['model_class']} {rec['confidence']:.2f} {PHOTO_LABELS[status]}"
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, text_scale, thickness)
        left = min(x1, max(0, image.shape[1] - tw - 14))
        top = max(y1 - th - baseline - 12, 0)
        cv2.rectangle(display, (left, top), (left + tw + 14, top + th + baseline + 12), color, -1)
        cv2.putText(
            display, label, (left + 7, top + th + 5),
            cv2.FONT_HERSHEY_SIMPLEX, text_scale, (25, 25, 25), thickness, cv2.LINE_AA,
        )
    return display


def run_photo(
    image_path: Path,
    zone_path: Path,
    output_path: Path,
    detector_path: Path | str = DEFAULT_DETECTOR,
    segmenter_path: Path | str = DEFAULT_SEGMENTER,
    conf_far: float = 0.35,
    conf_near: float = 0.45,
    device: str | int = "auto",
) -> dict:
    dev = resolve_device(device)
    det_weight = resolve_weight(detector_path, "yolo26m.pt")
    seg_weight = resolve_weight(segmenter_path, "yolo26m-seg.pt")

    image = read_image(image_path)
    polygon, _ = load_camera_zone(zone_path, image.shape)
    detector = YOLO(det_weight)
    segmenter = YOLO(seg_weight)

    t0 = perf_counter()
    vehicles = detect_vehicles_v2(detector, image, conf=0.25, imgsz=1280, device=dev)
    edges, records = classify_vehicles_v2(
        image, vehicles, polygon, segmenter, conf_far=conf_far, conf_near=conf_near, device=dev
    )
    elapsed_ms = round((perf_counter() - t0) * 1000.0, 1)
    display = annotate_photo(image, edges, records)
    save_image(output_path, display)
    summary = {
        "image": str(image_path),
        "zone": str(zone_path),
        "detector": det_weight,
        "segmenter": seg_weight,
        "device": str(dev),
        "elapsed_ms": elapsed_ms,
        "counts": dict(Counter(r["status"] for r in records)),
        "vehicles": records,
    }
    save_json(output_path.with_suffix(".json"), summary)
    return summary


# ---------------------------------------------------------------------------
# Video Pipeline with Occlusion-Resilient Stationary Tracking
# ---------------------------------------------------------------------------

@dataclass
class Observation:
    frame: int
    bbox: np.ndarray
    class_name: str
    confidence: float
    weighted_location: str = "review"
    location_weight: float = 0.0
    bottom_clipped: bool = False
    decision: str = "review"


@dataclass
class Track:
    id: int
    observations: list[Observation] = field(default_factory=list)

    def predicted_box(self, frame: int) -> np.ndarray:
        last = self.observations[-1]
        if len(self.observations) == 1:
            return last.bbox
        if self.is_likely_stationary():
            return last.bbox
        prev = self.observations[-2]
        dt = max(1, last.frame - prev.frame)
        speed = (_center(last.bbox) - _center(prev.bbox)) / dt
        disp = speed * (frame - last.frame)
        max_shift = 0.85 * _diag(last.bbox)
        norm = float(np.linalg.norm(disp))
        if norm > max_shift and norm > 0:
            disp = disp * (max_shift / norm)
        return last.bbox + np.tile(disp, 2)

    def is_likely_stationary(self) -> bool:
        if len(self.observations) < 6:
            return False
        recent = self.observations[-6:]
        pts = np.array([_center(o.bbox) for o in recent])
        spread = float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0)))
        return spread <= 0.14 * _diag(recent[-1].bbox)


def _center(box: np.ndarray) -> np.ndarray:
    return (box[:2] + box[2:]) / 2.0


def _diag(box: np.ndarray) -> float:
    return float(np.linalg.norm(box[2:] - box[:2]))


def _locate_video_frame(
    vehicles: list[dict],
    frame: np.ndarray,
    polygon: np.ndarray,
    seg_model: YOLO,
    device: str | int = "auto",
) -> list[tuple[str, float, bool]]:
    dev = resolve_device(device)
    h, w = frame.shape[:2]
    edges = actual_boundary(polygon, w)
    padding = 40.0 * w / 4096.0
    outcomes: list[tuple[str, float, bool]] = []

    for v in vehicles:
        margin, tol, bottom_clipped, side_clipped = box_context(v, frame.shape)
        if bottom_clipped:
            outcomes.append(("review", 0.0, True))
            continue

        is_near = any(boundary_near_box_bottom(seg, v["bbox"], padding) for seg in edges)
        weighted = "review"
        weight = 0.0

        if is_near:
            if v["confidence"] >= 0.42:
                pts, _ = ground_contact_points(frame, v, seg_model, device=dev)
                if pts:
                    md = signed_distances(pts, polygon, edges).tolist()
                    if min(md) > tol and not (side_clipped and min(md) < 2.0 * tol):
                        weighted, weight = "inside", 1.35
                    elif max(md) < -max(tol, margin) and not side_clipped:
                        weighted, weight = "outside", 1.35
        else:
            x1, _, x2, y2 = v["bbox"]
            d = float(cv2.pointPolygonTest(polygon, ((x1 + x2) / 2.0, y2), True))
            if abs(d) > margin:
                if v["confidence"] >= 0.45:
                    if not (side_clipped and d < 0):
                        weighted = "inside" if d > 0 else "outside"
                        weight = 1.0
                elif v["confidence"] >= 0.28 and abs(d) >= 22.0 * w / 1280.0:
                    if not (side_clipped and d < 0):
                        weighted = "inside" if d > 0 else "outside"
                        weight = 0.70
        outcomes.append((weighted, weight, False))
    return outcomes


def _associate_tracks(
    tracks: list[Track],
    observations: list[Observation],
    frame: int,
    fps: float,
) -> None:
    active = []
    for t in tracks:
        age = (frame - t.observations[-1].frame) / fps
        max_lost = MAX_LOST_STATIONARY_SECONDS if t.is_likely_stationary() else MAX_LOST_MOVING_SECONDS
        if age <= max_lost:
            active.append(t)

    if active and observations:
        cost = np.full((len(active), len(observations)), 100.0)
        for i, track in enumerate(active):
            age = (frame - track.observations[-1].frame) / fps
            pred = track.predicted_box(frame)
            last = track.observations[-1]
            long_gap = age > MAX_LOST_MOVING_SECONDS
            for j, obs in enumerate(observations):
                size = max(25.0, _diag(obs.bbox), _diag(pred))
                ratio = _diag(obs.bbox) / max(1.0, _diag(last.bbox))
                disp = float(np.linalg.norm(_center(obs.bbox) - _center(pred))) / size
                iou = max(overlap(pred, obs.bbox), 0.9 * overlap(last.bbox, obs.bbox))
                if long_gap:
                    if 0.65 <= ratio <= 1.55 and (iou >= 0.42 or disp <= 0.25):
                        cost[i, j] = 1.0 - iou + 0.5 * disp
                else:
                    if 0.47 <= ratio <= 2.12 and (disp < 0.51 or iou > 0.23):
                        cost[i, j] = 1.0 - iou + 0.65 * disp + 0.10 * (last.class_name != obs.class_name)

        assigned: set[int] = set()
        for i, j in zip(*linear_sum_assignment(cost)):
            if cost[i, j] < 1.35:
                active[i].observations.append(observations[j])
                assigned.add(j)
    else:
        assigned = set()

    for j, obs in enumerate(observations):
        if j not in assigned:
            tracks.append(Track(len(tracks) + 1, [obs]))


def _weighted_consensus(items: list[Observation], frame: int, fps: float) -> str:
    supporting = {"inside": [], "outside": []}
    for item in items:
        if item.weighted_location in supporting:
            supporting[item.weighted_location].append(item)
    totals = {s: sum(it.location_weight for it in ms) for s, ms in supporting.items()}
    total = sum(totals.values())
    for status, matches in supporting.items():
        if (
            len(matches) >= 4
            and totals[status] >= 2.8
            and totals[status] >= 0.82 * total
            and (matches[-1].frame - matches[0].frame) >= 0.35 * fps
            and (frame - matches[-1].frame) <= 0.80 * fps
        ):
            return status
    return "review"


def _decide_track(track: Track, fps: float, image_width: int) -> None:
    items = track.observations
    samples = [it.frame for it in items]
    centers = np.array(
        [[_center(it.bbox)[0], 0.8 * it.bbox[3] + 0.2 * _center(it.bbox)[1]] for it in items]
    )
    for i, obs in enumerate(items):
        obs.decision = "review"
        local = centers[bisect_left(samples, obs.frame - 0.55 * fps) : i + 1]
        tol = max(8.0 * image_width / 1280.0, 0.105 * _diag(obs.bbox))
        if len(local) >= 3 and np.linalg.norm(local[-1] - local[0]) > 1.6 * tol:
            obs.decision = "moving"
            continue

        left = bisect_left(samples, obs.frame - SUPPORT_SECONDS * fps)
        points = centers[left : i + 1]
        elapsed = (obs.frame - samples[left]) / fps
        if elapsed < 2.25 or len(points) < 8:
            wide_left = bisect_left(samples, obs.frame - (SUPPORT_SECONDS + MAX_LOST_STATIONARY_SECONDS) * fps)
            wide_pts = centers[wide_left : i + 1]
            wide_elapsed = (obs.frame - samples[wide_left]) / fps
            if wide_elapsed < 2.30 or len(wide_pts) < 10:
                continue
            points = wide_pts

        spread = float(np.linalg.norm(np.quantile(points, 0.90, axis=0) - np.quantile(points, 0.10, axis=0)))
        if spread > tol:
            if np.linalg.norm(points[-1] - points[0]) > 1.75 * tol:
                obs.decision = "moving"
            continue

        future = bisect_right(samples, obs.frame + 0.65 * fps)
        if future - i >= 4 and np.linalg.norm(centers[future - 1] - centers[i]) > 1.7 * tol:
            obs.decision = "moving"
            continue

        if not obs.bottom_clipped:
            vote_start = bisect_left(samples, obs.frame - 1.65 * fps)
            obs.decision = _weighted_consensus(items[vote_start : i + 1], obs.frame, fps)


def _build_overlays(tracks: list[Track], count: int, fps: float) -> list[list[tuple]]:
    frames: list[list[tuple]] = [[] for _ in range(count)]
    for track in tracks:
        items = track.observations
        if len(items) < 3:
            continue
        classes = Counter()
        for obs in items:
            classes[obs.class_name] += obs.confidence
        class_name = classes.most_common(1)[0][0]
        for i, obs in enumerate(items):
            nxt = items[i + 1] if i + 1 < len(items) else None
            gap = (nxt.frame - obs.frame) if nxt else 0
            interpolate = 0 < gap <= 0.35 * fps
            for step in range(gap if interpolate else 1):
                bbox = obs.bbox + (step / gap) * (nxt.bbox - obs.bbox) if interpolate else obs.bbox
                frames[obs.frame + step].append((track.id, bbox, class_name, obs.decision))
    return frames


def _load_cjk_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/simhei.ttf",
        "/System/Library/Fonts/PingFang.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    ]
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                continue
    return ImageFont.load_default()


@lru_cache(maxsize=192)
def _label_tile(text: str, size: int, background: tuple[int, int, int]) -> np.ndarray:
    font = _load_cjk_font(size)
    lx, ly, hx, hy = font.getbbox(text)
    rgb = tuple(reversed(background))
    pil = Image.new("RGB", (hx - lx + 14, hy - ly + 10), rgb)
    text_color = (14, 18, 22) if sum(background) > 420 else (255, 255, 255)
    ImageDraw.Draw(pil).text((7 - lx, 5 - ly), text, font=font, fill=text_color)
    return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


def _paste(image: np.ndarray, tile: np.ndarray, x: int, y: int) -> None:
    x = min(max(0, x), image.shape[1] - tile.shape[1])
    y = min(max(0, y), image.shape[0] - tile.shape[0])
    if min(x, y) >= 0:
        image[y : y + tile.shape[0], x : x + tile.shape[1]] = tile


def _annotate_video_frame(image: np.ndarray, vehicles: list[tuple], polygon: np.ndarray) -> None:
    for start, end in actual_boundary(polygon, image.shape[1]):
        cv2.line(
            image,
            tuple(np.rint(start).astype(int)),
            tuple(np.rint(end).astype(int)),
            (230, 205, 35),
            1,
            cv2.LINE_AA,
        )
    for track_id, box, class_name, status in sorted(
        vehicles, key=lambda it: it[-1] not in {"review", "moving"}
    ):
        x1, y1, x2, y2 = np.rint(box).astype(int)
        color = VIDEO_COLORS[status]
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
        name = "自行车" if class_name == "bicycle" else ("二轮车" if class_name == "two_wheeler" else "电动车类")
        tile = _label_tile(f"{name} #{track_id}  {VIDEO_NAMES[status]}", 15, color)
        label_y = y1 - tile.shape[0] if y1 >= tile.shape[0] else y2
        _paste(image, tile, x1, label_y)
    left = 12
    for status, text in (("outside", "违停"), ("review", "待复核／路过"), ("inside", "合规停放")):
        tile = _label_tile(text, 19, VIDEO_COLORS[status])
        _paste(image, tile, left, 10)
        left += tile.shape[1] + 7


def run_video(
    source: Path,
    zones_path: Path,
    output_dir: Path,
    stride: int = 3,
    detector_path: Path | str = DEFAULT_DETECTOR,
    segmenter_path: Path | str = DEFAULT_SEGMENTER,
    device: str | int = "auto",
) -> dict:
    dev = resolve_device(device)
    det_weight = resolve_weight(detector_path, "yolo26m.pt")
    seg_weight = resolve_weight(segmenter_path, "yolo26m-seg.pt")

    config = json.loads(zones_path.read_text(encoding="utf-8"))
    cap = cv2.VideoCapture(str(source))
    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if not cap.isOpened() or fps <= 0 or [w, h] != config["frame_size"]:
        raise ValueError("Source video dimensions do not match zones config")

    polygon = np.asarray(config["parking_polygon"], np.float32)
    monitored = np.asarray(config["monitoring_polygon"], np.float32)
    detector = YOLO(det_weight)
    segmenter = YOLO(seg_weight)

    tracks: list[Track] = []
    count = 0
    t0 = perf_counter()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            idx = count
            count += 1
            if idx % stride != 0:
                continue
            vehicles = detect_vehicles_v2(
                detector, frame, conf=0.25, imgsz=1280, device=dev, monitored_polygon=monitored
            )
            locs = _locate_video_frame(vehicles, frame, polygon, segmenter, device=dev)
            obs_list = [
                Observation(
                    idx,
                    np.asarray(v["bbox"], dtype=np.float32),
                    v["model_class"],
                    v["confidence"],
                    weighted_location=wloc,
                    location_weight=wt,
                    bottom_clipped=bclip,
                )
                for v, (wloc, wt, bclip) in zip(vehicles, locs)
            ]
            _associate_tracks(tracks, obs_list, idx, fps)
    finally:
        cap.release()

    for track in tracks:
        _decide_track(track, fps, w)
    overlays = _build_overlays(tracks, count, fps)

    output_dir.mkdir(parents=True, exist_ok=True)
    dest = output_dir / "parking_detection.mp4"
    reader = cv2.VideoCapture(str(source))
    writer = cv2.VideoWriter(str(dest), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not writer.isOpened():
        writer = cv2.VideoWriter(str(dest), cv2.VideoWriter_fourcc(*"avc1"), fps, (w, h))
    if not writer.isOpened():
        reader.release()
        raise RuntimeError("Could not open MP4 VideoWriter")

    visuals = []
    preview_frames = {round(fps * 3), round(fps * 10), round(fps * 14.3), round(fps * 21)}
    try:
        for fid, frame_vehs in enumerate(overlays):
            ok, frame = reader.read()
            if not ok:
                break
            _annotate_video_frame(frame, frame_vehs, polygon)
            writer.write(frame)
            if fid in preview_frames:
                visuals.append(cv2.resize(frame, (800, 450), interpolation=cv2.INTER_AREA))
    finally:
        writer.release()
        reader.release()

    if len(visuals) == 4:
        preview = np.vstack([np.hstack(visuals[:2]), np.hstack(visuals[2:])])
        save_image(output_dir / "preview.jpg", preview)

    overlay_counts = dict(Counter(entry[-1] for fr in overlays for entry in fr))
    total_boxes = sum(overlay_counts.values())
    summary = {
        "source": str(source),
        "video": str(dest),
        "detector": det_weight,
        "segmenter": seg_weight,
        "device": str(dev),
        "fps": fps,
        "frames": count,
        "frame_stride": stride,
        "elapsed_seconds": round(perf_counter() - t0, 2),
        "bbox_overlays": overlay_counts,
        "review_ratio": round(overlay_counts.get("review", 0) / max(1, total_boxes), 4),
        "tracks": [
            {
                "id": t.id,
                "first_frame": t.observations[0].frame,
                "last_frame": t.observations[-1].frame,
                "observations": len(t.observations),
                "decisions": dict(Counter(o.decision for o in t.observations)),
            }
            for t in tracks
            if len(t.observations) >= 3
        ],
    }
    save_json(output_dir / "summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_photo = sub.add_parser("photo", help="Run illegal parking detection on a still photo")
    p_photo.add_argument("image", type=Path, help="Input image path")
    p_photo.add_argument("--zone", type=Path, required=True, help="Parking zone polygon JSON path")
    p_photo.add_argument("--output", type=Path, default=HERE / "outputs/photo_result.jpg", help="Output image path")
    p_photo.add_argument("--detector", type=Path, default=DEFAULT_DETECTOR, help="Detector weight path")
    p_photo.add_argument("--segmenter", type=Path, default=DEFAULT_SEGMENTER, help="Segmenter weight path")
    p_photo.add_argument("--device", default="auto", help="Inference device: auto, cpu, or CUDA index (e.g. 0)")

    p_vid = sub.add_parser("video", help="Run illegal parking detection on a fixed-camera video")
    p_vid.add_argument("source", type=Path, help="Input MP4 video path")
    p_vid.add_argument("zones", type=Path, help="Video parking/monitoring zones JSON path")
    p_vid.add_argument("--output", type=Path, default=HERE / "outputs/video_result", help="Output directory")
    p_vid.add_argument("--stride", type=int, default=3, help="Detection frame stride (default: 3)")
    p_vid.add_argument("--detector", type=Path, default=DEFAULT_DETECTOR, help="Detector weight path")
    p_vid.add_argument("--segmenter", type=Path, default=DEFAULT_SEGMENTER, help="Segmenter weight path")
    p_vid.add_argument("--device", default="auto", help="Inference device: auto, cpu, or CUDA index (e.g. 0)")

    args = parser.parse_args()
    if args.cmd == "photo":
        res = run_photo(
            args.image, args.zone, args.output, args.detector, args.segmenter, device=args.device
        )
        print(f"Counts: {res['counts']}  ({res['elapsed_ms']} ms) -> {args.output}")
    else:
        res = run_video(
            args.source, args.zones, args.output, args.stride, args.detector, args.segmenter, device=args.device
        )
        print(json.dumps({k: v for k, v in res.items() if k != "tracks"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

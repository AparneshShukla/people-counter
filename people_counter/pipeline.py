"""Video in, counted events, annotated video and heatmap out."""

import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np

from .line import LineCounter
from .tracker import Tracker

IN_COLOUR = (80, 200, 80)
OUT_COLOUR = (60, 120, 255)
LINE_COLOUR = (0, 215, 255)
FIELDS = ["time_s", "frame", "person_id", "direction", "total_in", "total_out"]


def foot_point(box):
    return (box[0] + box[2]) / 2, box[3]


def centre_point(box):
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


ANCHORS = {"foot": foot_point, "centre": centre_point}


def id_colour(track_id):
    hue = np.uint8([[[(track_id * 47) % 180, 170, 240]]])
    return tuple(int(c) for c in cv2.cvtColor(hue, cv2.COLOR_HSV2BGR)[0, 0])


def draw(frame, tracks, trails, line, anchor):
    thick = max(1, round(frame.shape[0] / 400))
    font = cv2.FONT_HERSHEY_SIMPLEX
    size = frame.shape[0] / 900
    a, b = (tuple(int(v) for v in p) for p in (line.start, line.end))
    cv2.line(frame, a, b, LINE_COLOUR, thick * 2, cv2.LINE_AA)
    for track in tracks:
        colour = id_colour(track.id)
        x1, y1, x2, y2 = (int(v) for v in track.box)
        cv2.rectangle(frame, (x1, y1), (x2, y2), colour, thick, cv2.LINE_AA)
        cv2.putText(frame, f"#{track.id}", (x1, max(12, y1 - 5)), font, size, colour,
                    thick, cv2.LINE_AA)
        trail = np.array(trails[track.id], dtype=np.int32)
        cv2.polylines(frame, [trail], False, colour, thick, cv2.LINE_AA)
        cv2.circle(frame, tuple(int(v) for v in anchor(track.box)), thick * 2, colour, -1)

    height, width = int(70 * size) + 8, int(430 * size) + 8
    frame[:height, :width] = (frame[:height, :width] * 0.3).astype(np.uint8)
    base = int(height * 0.7)
    cv2.putText(frame, f"IN {line.total_in}", (10, base), font, size * 1.6, IN_COLOUR,
                thick * 2, cv2.LINE_AA)
    cv2.putText(frame, f"OUT {line.total_out}", (width // 2, base), font, size * 1.6,
                OUT_COLOUR, thick * 2, cv2.LINE_AA)
    return frame


def save_heatmap(heat, background, path):
    blurred = cv2.GaussianBlur(heat, (0, 0), max(3, heat.shape[0] / 40))
    if blurred.max() > 0:
        blurred = blurred / blurred.max()
    colour = cv2.applyColorMap((blurred * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    weight = np.clip(blurred * 2, 0, 0.7)[..., None]
    cv2.imwrite(str(path), (background * (1 - weight) + colour * weight).astype(np.uint8))


def open_source(source):
    capture = cv2.VideoCapture(int(source) if str(source).isdigit() else str(source))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open video source: {source}")
    return capture


def run(source, detector, line_points, output, *, flip=False, anchor="foot", margin=None,
        every=1, max_frames=None, tracker=None, on_progress=None):
    """Process one video or stream and write the results to the output folder.

    line_points are fractions of the frame (x1, y1, x2, y2), so the same line
    works at any resolution.
    """
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    capture = open_source(source)
    is_file = Path(str(source)).is_file()
    fps = capture.get(cv2.CAP_PROP_FPS)
    fps = fps if 0 < fps < 240 else 25.0
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) if is_file else 0

    tracker = tracker or Tracker()
    point_of = ANCHORS[anchor]
    line = writer = heat = background = None
    trails = {}
    index = processed = 0
    started = time.perf_counter()

    with open(output / "events.csv", "w", newline="", encoding="utf-8") as handle:
        log = csv.DictWriter(handle, FIELDS)
        log.writeheader()
        try:
            while max_frames is None or index < max_frames:
                ok, frame = capture.read()
                if not ok:
                    break
                index += 1
                if (index - 1) % every:
                    continue

                h, w = frame.shape[:2]
                if line is None:
                    x1, y1, x2, y2 = line_points
                    line = LineCounter((x1 * w, y1 * h), (x2 * w, y2 * h),
                                       h * 0.015 if margin is None else margin, flip)
                    heat = np.zeros((h, w), dtype=np.float32)
                    background = frame.copy()
                    writer = cv2.VideoWriter(str(output / "annotated.webm"),
                                             cv2.VideoWriter_fourcc(*"VP80"), fps / every, (w, h))
                    if not writer.isOpened():
                        raise RuntimeError("Cannot write the annotated video")

                now = (index - 1) / fps if is_file else time.perf_counter() - started
                tracks = tracker.update(detector(frame))
                for track in tracks:
                    x, y = point_of(track.box)
                    trails.setdefault(track.id, []).append((x, y))
                    trails[track.id] = trails[track.id][-40:]
                    heat[min(h - 1, int(y)), min(w - 1, int(x))] += 1
                    direction = line.update(track.id, (x, y))
                    if direction:
                        log.writerow({"time_s": f"{now:.2f}", "frame": index - 1,
                                      "person_id": track.id, "direction": direction,
                                      "total_in": line.total_in, "total_out": line.total_out})
                        handle.flush()

                line.forget(tracker.active_ids)
                trails = {k: v for k, v in trails.items() if k in tracker.active_ids}
                writer.write(draw(frame, tracks, trails, line, point_of))
                processed += 1
                if on_progress:
                    on_progress(index, total)
        except KeyboardInterrupt:
            pass  # stop a live stream cleanly and keep the results
        finally:
            capture.release()
            if writer is not None:
                writer.release()

    if line is None:
        raise RuntimeError(f"No frames could be read from: {source}")

    save_heatmap(heat, background, output / "heatmap.png")
    elapsed = time.perf_counter() - started
    summary = {
        "source": Path(str(source)).name if is_file else "live stream",
        "in": line.total_in,
        "out": line.total_out,
        "video_seconds": round(index / fps, 2) if is_file else round(elapsed, 2),
        "frames_read": index,
        "frames_processed": processed,
        "processing_fps": round(processed / elapsed, 1),
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary

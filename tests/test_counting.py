import csv

import cv2
import numpy as np
import pytest

from people_counter.line import LineCounter
from people_counter.pipeline import run
from people_counter.tracker import Tracker, greedy_match, iou_matrix


def walk(counter, points, track_id=1):
    return [r for r in (counter.update(track_id, p) for p in points) if r]


def horizontal(**kwargs):
    return LineCounter((0, 100), (200, 100), margin=10, **kwargs)


def test_crossing_down_is_in_and_up_is_out():
    counter = horizontal()
    assert walk(counter, [(50, 60), (50, 140)]) == ["in"]
    assert walk(counter, [(50, 60)]) == ["out"]
    assert (counter.total_in, counter.total_out) == (1, 1)


def test_flip_swaps_directions():
    assert walk(horizontal(flip=True), [(50, 60), (50, 140)]) == ["out"]


def test_pausing_on_the_line_counts_once():
    path = [(50, 60), (50, 95), (50, 105), (50, 97), (50, 104), (50, 140)]
    assert walk(horizontal(), path) == ["in"]


def test_turning_back_at_the_line_is_not_counted():
    assert walk(horizontal(), [(50, 60), (50, 95), (50, 105), (50, 60)]) == []


def test_passing_beyond_the_end_is_not_counted():
    assert walk(horizontal(), [(260, 60), (260, 140)]) == []


def test_people_are_counted_separately():
    counter = horizontal()
    for y in (60, 140):
        counter.update(1, (50, y))
        counter.update(2, (90, y))
    assert counter.total_in == 2


def test_zero_length_line_is_rejected():
    with pytest.raises(ValueError):
        LineCounter((5, 5), (5, 5))


def test_iou_and_matching():
    a = np.array([[0, 0, 10, 10], [20, 20, 30, 30]])
    b = np.array([[20, 20, 30, 30], [0, 0, 10, 5]])
    scores = iou_matrix(a, b)
    assert scores[1, 0] == pytest.approx(1)
    assert scores[0, 1] == pytest.approx(0.5)
    assert sorted(greedy_match(scores, 0.3)) == [(0, 1), (1, 0)]


def detection(x, y, score=0.9):
    return [x, y, x + 40, y + 100, score]


def test_id_survives_a_gap_and_weak_detections():
    tracker, ids = Tracker(), set()
    for frame in range(30):
        found = [] if 10 <= frame < 16 else [detection(frame * 4, 50, 0.2 if frame == 20 else 0.9)]
        ids |= {t.id for t in tracker.update(np.array(found).reshape(-1, 5))}
    assert ids == {1}


def test_single_frame_noise_is_not_a_person():
    tracker = Tracker()
    assert tracker.update(np.array([detection(10, 10)])) == []
    assert tracker.update(np.empty((0, 5))) == []


def test_whole_pipeline_on_a_made_up_video(tmp_path):
    """Two people walk down and one walks up; an empty stretch adds nothing."""
    video = tmp_path / "input.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10, (320, 240))
    for _ in range(60):
        writer.write(np.zeros((240, 320, 3), np.uint8))
    writer.release()

    step = iter(range(1000))

    def fake_detector(_):
        i = next(step)
        if i >= 40:
            return np.empty((0, 5), np.float32)
        down, up = i * 3.0, 120 - i * 3.0
        return np.array([detection(20, down), detection(100, down), detection(220, up)])

    summary = run(video, fake_detector, (0, 0.65, 1, 0.65), tmp_path / "out")
    assert (summary["in"], summary["out"]) == (2, 1)
    with open(tmp_path / "out" / "events.csv", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert sorted(r["direction"] for r in rows) == ["in", "in", "out"]
    assert (tmp_path / "out" / "annotated.webm").stat().st_size > 0
    assert (tmp_path / "out" / "heatmap.png").exists()


def test_missing_video_gives_a_clear_error(tmp_path):
    with pytest.raises(RuntimeError, match="Cannot open"):
        run(tmp_path / "nope.mp4", None, (0, 0.5, 1, 0.5), tmp_path)

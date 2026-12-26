"""Count people crossing a line in a video file, webcam or RTSP stream."""

import argparse
import json
from pathlib import Path

from people_counter.detector import PersonDetector
from people_counter.pipeline import ANCHORS, run

ROOT = Path(__file__).parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="video file, webcam number or rtsp:// address")
    parser.add_argument("--line", type=float, nargs=4, default=[0, 0.5, 1, 0.5],
                        metavar=("X1", "Y1", "X2", "Y2"),
                        help="counting line as fractions of the frame (default: across the middle)")
    parser.add_argument("--flip", action="store_true", help="swap in and out")
    parser.add_argument("--anchor", choices=ANCHORS, default="foot",
                        help="body point that must cross the line")
    parser.add_argument("--model", default=ROOT / "models" / "yolox_tiny.onnx")
    parser.add_argument("--every", type=int, default=1, help="process every Nth frame")
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--output", help="results folder (default: results/<video name>)")
    args = parser.parse_args()
    if args.every < 1:
        parser.error("--every must be 1 or more")

    name = Path(args.source).stem if Path(args.source).is_file() else "live"
    output = Path(args.output) if args.output else ROOT / "results" / name
    summary = run(args.source, PersonDetector(args.model), args.line, output, flip=args.flip,
                  anchor=args.anchor, every=args.every, max_frames=args.max_frames)
    print(json.dumps(summary, indent=2))
    print(f"Results: {output}")


if __name__ == "__main__":
    main()

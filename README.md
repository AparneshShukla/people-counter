# People counter

Counts people crossing a line in a video, in both directions. Python, YOLOX (ONNX Runtime) and OpenCV. Video is processed on your own computer.

![Two people being tracked as they cross the counting line](docs/example.png)

## What you get

- `events.csv`: time, person ID and direction of every crossing
- `annotated.webm`: the video with boxes, paths and live totals
- `heatmap.png`: where people spend time
- `summary.json`: totals
- A Streamlit dashboard showing all of it

## Results

Crossings compared with a manual count of the raw footage:

| Video | Manual | Counted correctly | False counts |
|---|---|---|---|
| people-detection (indoor, groups) | 4 | 4 | 0 |
| one-by-one-person-detection (indoor, every 2nd frame) | 6 | 6 | 0 |
| vtest (outdoor, people crossing and turning back) | 32 | 31 | 0 |

The missed crossing is a person walking directly behind another. YOLOX-Tiny and YOLOX-S gave the same totals. These are three short daytime clips, so check accuracy on your own camera before relying on it.

Speed on a laptop CPU (Ryzen 5 5500U, no GPU) with YOLOX-Tiny: about 13 detections per second, or 6 frames per second including the annotated video. Use `--every 2` for live streams on similar hardware.

## Setup

Windows PowerShell, Python 3.11 or newer. Use a folder with a short path.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
mkdir models
curl.exe -L -o models/yolox_tiny.onnx https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_tiny.onnx
```

## Use

```powershell
.\.venv\Scripts\python.exe count.py video.mp4 --line 0.2 0 0.2 1
.\.venv\Scripts\python.exe -m streamlit run dashboard.py
```

`--line` is the start and end of the counting line as fractions of the frame: `0.2 0 0.2 1` is a vertical line 20% from the left. Add `--flip` to swap in and out. The source can also be a webcam number (`0`) or an `rtsp://` address. Live sources have not been tested yet. Stop one with Ctrl+C and the results are kept.

## How it works

1. YOLOX finds people in each frame.
2. A small tracker based on the ByteTrack idea keeps each person's ID, using weak detections to survive short occlusions.
3. A crossing counts once the person's feet are clearly past the line, so pausing on it does not count twice.

Tests: `.\.venv\Scripts\python.exe -m pytest`

## Credits

- [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) pretrained model, Apache 2.0
- Indoor videos and the image above: [Intel sample videos](https://github.com/intel-iot-devkit/sample-videos), CC BY 4.0, annotations added
- Outdoor video: `vtest.avi` from the [OpenCV samples](https://github.com/opencv/opencv/tree/4.x/samples/data)

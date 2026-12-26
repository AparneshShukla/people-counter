"""Person detection with a YOLOX model through ONNX Runtime."""

import cv2
import numpy as np
import onnxruntime as ort

PERSON_CLASS = 0  # COCO class index
STRIDES = (8, 16, 32)


def letterbox(image, size):
    """Resize keeping the aspect ratio and pad the right and bottom edges."""
    h, w = image.shape[:2]
    scale = min(size[0] / h, size[1] / w)
    resized = cv2.resize(image, (int(w * scale), int(h * scale)))
    canvas = np.full((size[0], size[1], 3), 114, dtype=np.uint8)
    canvas[: resized.shape[0], : resized.shape[1]] = resized
    return canvas, scale


def make_grid(size):
    """Cell offsets and strides for every YOLOX prediction."""
    grids, strides = [], []
    for stride in STRIDES:
        gh, gw = size[0] // stride, size[1] // stride
        xv, yv = np.meshgrid(np.arange(gw), np.arange(gh))
        grid = np.stack((xv, yv), axis=2).reshape(-1, 2)
        grids.append(grid)
        strides.append(np.full((len(grid), 1), stride))
    return np.concatenate(grids), np.concatenate(strides)


class PersonDetector:
    def __init__(self, model_path, min_score=0.1, nms_iou=0.6, threads=0):
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        # Use the GPU when the installed ONNX Runtime supports it, always locally.
        available = ort.get_available_providers()
        wanted = ("CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider")
        providers = [p for p in wanted if p in available]
        self.session = ort.InferenceSession(str(model_path), options, providers=providers)
        model_input = self.session.get_inputs()[0]
        self.input_name = model_input.name
        self.size = tuple(model_input.shape[2:])
        self.min_score = min_score
        self.nms_iou = nms_iou
        self.grid, self.strides = make_grid(self.size)

    def __call__(self, frame):
        """Return an (N, 5) array of x1, y1, x2, y2, score."""
        padded, scale = letterbox(frame, self.size)
        blob = padded.transpose(2, 0, 1)[None].astype(np.float32)
        raw = self.session.run(None, {self.input_name: blob})[0][0]

        scores = raw[:, 4] * raw[:, 5 + PERSON_CLASS]
        keep = scores >= self.min_score
        if not keep.any():
            return np.empty((0, 5), dtype=np.float32)

        raw, scores = raw[keep], scores[keep]
        centre = (raw[:, :2] + self.grid[keep]) * self.strides[keep]
        wh = np.exp(raw[:, 2:4]) * self.strides[keep]
        top_left = centre - wh / 2

        xywh = np.concatenate((top_left, wh), axis=1)
        chosen = cv2.dnn.NMSBoxes(
            xywh.tolist(), scores.tolist(), self.min_score, self.nms_iou
        )
        chosen = np.asarray(chosen, dtype=int).reshape(-1)
        boxes = np.concatenate((top_left, top_left + wh), axis=1)[chosen] / scale
        h, w = frame.shape[:2]
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w - 1)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h - 1)
        return np.concatenate((boxes, scores[chosen, None]), axis=1).astype(np.float32)

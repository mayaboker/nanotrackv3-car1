"""Run the fixed 640x384 VisDrone YOLO ONNX model on a local car search area."""
import cv2
import numpy as np
import onnxruntime as ort


class VisDrone:
    def __init__(self, path, provider="CPUExecutionProvider"):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), options, providers=[provider])
        if self.session.get_providers()[0] != provider:
            raise RuntimeError(f"VisDrone could not initialize {provider}.")
        self.session.disable_fallback()
        print(f"VisDrone execution provider: {provider}")
        self.input_name = self.session.get_inputs()[0].name

    def find_car(self, frame, anchor, misses):
        anchor = np.asarray(anchor)
        center = anchor[:2] + anchor[2:] / 2
        radius = np.minimum(np.maximum(anchor[2:] * 2, 48) + 4 * (misses - 1), 192)
        bounds = np.asarray(frame.shape[1::-1])
        left, top = np.clip(center - radius, 0, bounds).astype(int)
        right, bottom = np.clip(center + radius, 0, bounds).astype(int)
        crop = frame[top:bottom, left:right]
        if not crop.size:
            return None

        scale = min(640 / crop.shape[1], 384 / crop.shape[0])
        width, height = round(crop.shape[1] * scale), round(crop.shape[0] * scale)
        xpad, ypad = (640 - width) // 2, (384 - height) // 2
        canvas = np.full((384, 640, 3), 114, dtype=np.uint8)
        canvas[ypad:ypad + height, xpad:xpad + width] = cv2.resize(crop, (width, height))
        tensor = np.ascontiguousarray(canvas[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32)
        tensor /= 255
        output, = self.session.run(None, {self.input_name: tensor})
        if output.shape != (1, 14, 5040):
            raise ValueError(f"Unexpected VisDrone output shape: {output.shape}")

        rows = output[0].T
        classes = rows[:, 4:].argmax(axis=1)
        cars = rows[(classes == 3) & (rows[:, 7] >= 0.40)]
        boxes = cars[:, :4].copy()
        boxes[:, :2] -= boxes[:, 2:] / 2
        scores = cars[:, 7]
        indices = cv2.dnn.NMSBoxes(boxes.tolist(), scores.tolist(), 0.40, 0.50)

        candidates = []
        for i in np.asarray(indices).ravel():
            x, y, width, height = boxes[i]
            lo = np.clip((np.array([x, y]) - [xpad, ypad]) / scale, 0, [right - left, bottom - top])
            hi = np.clip((np.array([x + width, y + height]) - [xpad, ypad]) / scale, 0,
                         [right - left, bottom - top])
            size = hi - lo
            if min(size) >= 1:
                position = lo + [left, top]
                distance = np.linalg.norm(position + size / 2 - center)
                candidates.append((distance, -float(scores[i]), (*position, *size)))

        if candidates:
            _, negative_score, box = min(candidates)
            return box, -negative_score
        return None

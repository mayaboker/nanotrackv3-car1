"""Appearance matching for the tracked vehicle."""
import cv2
import numpy as np
import onnxruntime as ort

INPUT_SIZE = 32


def crop_vehicle(frame, box):
    x, y, w, h = box
    left, top = max(0, round(x)), max(0, round(y))
    right, bottom = min(frame.shape[1], round(x + w)), min(frame.shape[0], round(y + h))
    if right - left < 6 or bottom - top < 6:
        return None
    crop = cv2.resize(frame[top:bottom, left:right], (INPUT_SIZE, INPUT_SIZE))
    return np.ascontiguousarray(crop[:, :, ::-1].transpose(2, 0, 1), dtype=np.float32) / 255


class VehicleAppearance:
    def __init__(self, path, provider):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), options, providers=[provider])
        if self.session.get_providers()[0] != provider:
            raise RuntimeError(f"Vehicle appearance could not initialize {provider}.")
        self.session.disable_fallback()
        self.reference = []

    def encode(self, frame, box):
        crop = crop_vehicle(frame, box)
        if crop is None:
            return None
        embedding, = self.session.run(None, {"crop": crop[None]})
        norm = np.linalg.norm(embedding)
        if norm == 0 or not np.isfinite(norm):
            return None
        return embedding[0] / norm

    def remember(self, embedding):
        if embedding is not None:
            self.reference.append(embedding)
            if len(self.reference) > 5:
                del self.reference[1]  # Preserve the initial annotation.

    def similarity(self, embedding):
        if embedding is None or not self.reference:
            return None
        return float(np.clip(max(np.dot(view, embedding) for view in self.reference), -1, 1))

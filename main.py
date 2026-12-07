import argparse
from collections import deque
from math import isfinite
from pathlib import Path
from time import perf_counter

import cv2
import onnxruntime as ort

from appearance import VehicleAppearance
from nanotrack import NanoTrackORT
from visdrone import VisDrone

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "fear_edge_tracker" / "data"
VISDRONE_MODEL = DATA.parent / "models/onnx/visdrone.onnx"
TRACK_THRESHOLD = 0.5
MAX_FAILED_CHECKS = 3
EDGE_APPEARANCE_MIN = 0.70


def overlap(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    width = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    height = max(0, min(ay + ah, by + bh) - max(ay, by))
    intersection = width * height
    return intersection / (aw * ah + bw * bh - intersection)


def near_edge(box, frame):
    x, y, w, h = box
    height, width = frame.shape[:2]
    return min(x, y, width - x - w, height - y - h) <= 24


def main():
    parser = argparse.ArgumentParser(description="Track Car1 from its first annotated box.")
    parser.add_argument("--video", type=Path, default=DATA / "car1.mp4")
    parser.add_argument(
        "--annotations", type=Path, default=DATA / "anno/UAV123_10fps/car1_1.txt"
    )
    parser.add_argument("--show", action="store_true", help="Show tracking live. Press Q or Esc to quit.")
    parser.add_argument("--playback-fps", type=float, help="Target FPS for live playback and video export.")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu", help="ONNX Runtime device.")
    parser.add_argument("--detector", type=Path, default=VISDRONE_MODEL, help="VisDrone YOLO ONNX model.")
    parser.add_argument("--appearance-min", type=float, default=0.45, help="Minimum vehicle cosine similarity.")
    parser.add_argument("--output", type=Path, help="Save the tracked video to this path.")
    args = parser.parse_args()
    if not -1 <= args.appearance_min <= 1:
        parser.error("--appearance-min must be between -1 and 1")
    if args.playback_fps is not None and (
        not isfinite(args.playback_fps) or args.playback_fps <= 0
    ):
        parser.error("--playback-fps must be a positive finite number")
    output = args.output
    if output is None and not args.show:
        output = ROOT / "car1-tracked.mp4"
    if output is not None and output.resolve() == args.video.resolve():
        parser.error("the output must be different from the input video")

    with args.annotations.open() as annotations:
        seed = tuple(map(int, annotations.readline().strip().split(",")))
    if len(seed) != 4 or min(seed[2:]) <= 0:
        raise ValueError(f"Invalid first bounding box in {args.annotations}: {seed}")

    provider = "CUDAExecutionProvider" if args.device == "cuda" else "CPUExecutionProvider"
    if provider not in ort.get_available_providers():
        parser.error(
            f"{provider} is unavailable. For CUDA, run uv with --no-default-groups --group cuda."
        )
    try:
        tracker = NanoTrackORT(
            ROOT / "models/nanotrack_backbone_sim.onnx",
            ROOT / "models/nanotrack_head_sim.onnx",
            providers=[provider],
        )
    except RuntimeError as error:
        parser.exit(1, f"{error}\n")
    tracker.backbone.disable_fallback()
    tracker.head.disable_fallback()
    appearance = VehicleAppearance(ROOT / "models/vehicle_appearance.onnx", provider)
    capture = cv2.VideoCapture(str(args.video))
    writer = cv2.VideoWriter()
    window = None
    try:
        ok, frame = capture.read()
        if not ok:
            raise RuntimeError(f"Cannot read the first frame of {args.video}")
        source_fps = capture.get(cv2.CAP_PROP_FPS)
        fps = args.playback_fps or (source_fps if source_fps > 0 else 30)
        if output is not None and not writer.open(
            str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, frame.shape[1::-1]
        ):
            raise RuntimeError(f"Cannot open output video: {output}")
        if args.show:
            cv2.namedWindow("NanoTrackV3", cv2.WINDOW_NORMAL)
            window = "NanoTrackV3"
            cv2.resizeWindow(window, frame.shape[1], frame.shape[0])

        tracker.init(frame, seed)
        appearance.remember(appearance.encode(frame, seed))
        print(f"First box (x, y, width, height): {seed}", flush=True)
        box = seed
        last_good_box = seed
        detector = None
        misses = 0
        failed_checks = 0
        detector_score = None
        pending_box = None
        recoveries = 0
        label = "Seed"
        color = (0, 255, 0)
        frames = 0
        frame_period = 1 / fps
        frame_started = perf_counter()
        display_times = deque(maxlen=15)
        while ok:
            x, y, width, height = map(round, box if box is not None else last_good_box)
            if box is not None:
                cv2.rectangle(frame, (x, y), (x + width - 1, y + height - 1), color, 2)
            if window is not None or output is not None:
                label_width = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)[0][0]
                label_origin = (max(8, min(x, frame.shape[1] - label_width - 8)), max(24, y - 8))
                cv2.putText(frame, label, label_origin, cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(frame, label, label_origin, cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, color, 1, cv2.LINE_AA)
            frames += 1
            hud = f"Frame: {frames}"
            if window is not None:
                display_times.append(perf_counter())
                fps_label = "FPS: --"
                if len(display_times) > 1:
                    elapsed = display_times[-1] - display_times[0]
                    fps_label = f"FPS: {(len(display_times) - 1) / elapsed:.1f}"
                hud += f"  |  {fps_label}"
            if window is not None or output is not None:
                hud_width = cv2.getTextSize(hud, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)[0][0]
                cv2.rectangle(frame, (8, 8), (24 + hud_width, 36), (0, 0, 0), cv2.FILLED)
                cv2.putText(frame, hud, (16, 28), cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, (255, 255, 255), 1, cv2.LINE_AA)
            if output is not None:
                writer.write(frame)
            if window is not None:
                cv2.imshow(window, frame)
                delay_ms = max(1, round(1000 * (frame_period - (perf_counter() - frame_started))))
                key = cv2.waitKey(delay_ms) & 0xFF
                if key in (ord("q"), ord("Q"), 27) or cv2.getWindowProperty(
                    window, cv2.WND_PROP_VISIBLE
                ) < 1:
                    break
            frame_started = perf_counter()
            ok, frame = capture.read()
            if not ok:
                break
            if not misses:
                _, box, confidence = tracker.update(frame)
                embedding = appearance.encode(frame, box)
                cosine = appearance.similarity(embedding)
                similarity_label = f"{cosine:.2f}" if cosine is not None else "--"
                edge = near_edge(box, frame) or near_edge(last_good_box, frame)
                threshold = (
                    max(args.appearance_min, EDGE_APPEARANCE_MIN)
                    if edge and confidence < 0.95 else args.appearance_min
                )
                identity_ok = cosine is not None and cosine >= threshold
                if confidence >= TRACK_THRESHOLD:
                    failed_checks = 0 if identity_ok else failed_checks + 1
                    if failed_checks < MAX_FAILED_CHECKS:
                        if not failed_checks:
                            last_good_box = box
                            if not edge and frames % 10 == 1 and confidence >= 0.9 and cosine >= 0.85:
                                appearance.remember(embedding)
                        score = min(confidence, max(0.0, cosine or 0.0)) * 0.75 ** failed_checks
                        state = "Verifying" if failed_checks else "Tracking"
                        label = f"{state}: {score:.2f} | Nano: {confidence:.2f} | Cos: {similarity_label}"
                        color = (0, 215, 255) if failed_checks else (0, 255, 0)
                        continue
                reason = "low NanoTrack score" if confidence < TRACK_THRESHOLD else "weak appearance match"
                print(f"Frame {frames + 1}: lost ({reason}, NanoTrack {confidence:.3f}, "
                      f"cosine {similarity_label})", flush=True)

            misses += 1
            if detector is None:
                detector = VisDrone(args.detector, provider)
            anchor = pending_box if pending_box is not None else last_good_box
            detection = detector.find_car(frame, anchor, 1 if pending_box is not None else misses)
            color = (0, 215, 255)
            if detection is None or pending_box is None or overlap(pending_box, detection[0]) < 0.25:
                pending_box = detection[0] if detection is not None else None
                box = None
                state = "Confirming" if pending_box is not None else "Lost"
                label = f"{state}: 0.00 | Last Nano: {confidence:.2f} | Last Cos: {similarity_label}"
                continue
            box, detector_score = detection
            tracker.reseed(frame, box)
            appearance.remember(appearance.encode(frame, box))
            last_good_box = box
            pending_box = None
            misses = 0
            failed_checks = 0
            recoveries += 1
            label = f"Reacquired | YOLO: {detector_score:.3f}"
            print(f"Frame {frames + 1}: reacquired (YOLO {detector_score:.3f})")
    finally:
        writer.release()
        capture.release()
        if window is not None:
            cv2.destroyAllWindows()

    if output is not None:
        print(f"Wrote {frames} frames to {output}")
    else:
        print(f"Displayed {frames} frames")
    print(f"VisDrone recoveries: {recoveries}")


if __name__ == "__main__":
    main()

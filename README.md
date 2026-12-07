# NanoTrackV3 on Car1

Run with uv and Python 3.12 on x86-64 Linux.

```sh
uv run --locked main.py
```

For live playback on a desktop with a graphical display, run
`uv run --locked main.py --show`. The green box updates on each frame with
the tracker confidence beside it. The first frame is labeled **Seed**. Press
**Q** or **Esc** to quit. Add `--output PATH` to save the playback as well.
Add `--playback-fps 60` to target 60 FPS. This plays the 30 FPS Car1 export at
double speed when inference keeps up. Every source frame is still processed.

The overlay shows the tracking score, raw NanoTrack score, and appearance
cosine similarity. The appearance encoder was trained with cosine triplet loss
on UAV123 vehicle clips, with Car1 and its short variant held out. It compares
each tracked crop with the seed and a few high-confidence or recovered views.
Use `--appearance-min` to change the experimental cosine threshold (default
0.45). Near a frame edge the threshold is at least 0.70 when the raw NanoTrack
score is below 0.95.
The tracking score is the lower of the NanoTrack and appearance scores, with
a penalty for consecutive weak appearance matches.

VisDrone runs only in the **Lost** state. A NanoTrack score below 0.5 or three
consecutive weak appearance matches enters that state. The local recovery
search expands around the last accepted box and requires two overlapping car
detections before reseeding. The default
detector is `fear_edge_tracker/models/onnx/visdrone.onnx` in the sibling project.
Use `--detector PATH` to point to another copy.

### NVIDIA CUDA

Use an NVIDIA GPU with a driver compatible with CUDA 13. The CUDA uv group
installs ONNX Runtime GPU and its CUDA and cuDNN runtime dependencies. It
selects the CUDA provider for both NanoTrack models and the VisDrone detector.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run --locked --no-default-groups --group cuda main.py --device cuda --show
```

Omit `--show` for a video export. If CUDA cannot initialize, the application
reports the error. The standard command above the CUDA section uses CPU mode.

The default inputs are `car1.mp4` and `car1_1.txt` in the sibling
`fear_edge_tracker/data` directory. Use `--video`, `--annotations`, and
`--output` to change paths. The first annotation row gives the box
`(623, 476, 69, 89)` in `x, y, width, height` pixels. The tracker uses it on
the first video frame, then predicts a box for every subsequent frame.
The output is `car1-tracked.mp4`.

The tracker and both prepared ONNX models come from
[ohagel/NanoTrackV3](https://github.com/ohagel/NanoTrackV3). The model checksums
match the upstream [provenance file](https://github.com/ohagel/NanoTrackV3/blob/main/models/provenance.json).

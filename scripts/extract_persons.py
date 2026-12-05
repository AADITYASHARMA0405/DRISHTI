"""Phase 2: turn recorded videos into per-person image crops with faces pixelated.

    python scripts/extract_persons.py --videos raw_videos/*.mp4 --out datasets/indic_pedes/crops

For each video: detect people with torchvision's Keypoint R-CNN every --stride frames, link detections into
tracks, and save up to --per-track crops per person (spread over the track). Heads are pixelated in every
saved crop; --keep-raw also saves unblurred crops in a separate folder (internal use only, never released).
Writes <out>/<video>/tracks.json listing each crop with its frame, box and camera.

Runs on CPU by default so it never competes with a training job for the GPU; pass --device cuda when free.
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from drishti.collect import IoUTracker, blur_heads  # noqa: E402


def load_detector(device: str):
    from torchvision.models.detection import KeypointRCNN_ResNet50_FPN_Weights, keypointrcnn_resnet50_fpn
    model = keypointrcnn_resnet50_fpn(weights=KeypointRCNN_ResNet50_FPN_Weights.DEFAULT).eval().to(device)
    return model


@torch.no_grad()
def detect(model, frame_rgb: np.ndarray, device: str, min_score: float):
    x = torch.from_numpy(frame_rgb).permute(2, 0, 1).float().div(255).to(device)
    r = model([x])[0]
    keep = r["scores"] >= min_score          # the model only outputs the "person" class
    return tuple(r[k][keep].cpu().numpy() for k in ("boxes", "scores", "keypoints", "keypoints_scores"))


def process_video(path: Path, out_root: Path, model, a) -> int:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        print(f"[skip] cannot open {path}")
        return 0
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    tracker = IoUTracker(min_iou=0.3, max_age=max(2, int(2 * fps / a.stride)))
    seen: dict[int, list] = {}                   # track id -> [(frame, box, keypoints)]
    all_dets: dict[int, tuple] = {}              # frame -> (all boxes, all keypoints), to blur every face
    idx = 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        if idx % a.stride == 0:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            # Faces are hidden for everyone the detector finds (lower threshold, any size) ...
            boxes, scores, kps, kp_scores = detect(model, rgb, a.device, min(a.min_score, 0.5))
            kpts = [np.concatenate([kp[:, :2], ks[:, None]], 1) for kp, ks in zip(kps, kp_scores)]
            all_dets[idx] = (list(boxes), kpts)
            # ... but only confident, large enough people become dataset crops.
            scores_ok = scores >= a.min_score
            tall = (boxes[:, 3] - boxes[:, 1]) >= a.min_height if len(boxes) else np.zeros(0, bool)
            keep = np.flatnonzero(scores_ok & tall)
            ids = tracker.update([tuple(boxes[i]) for i in keep])
            for tid, i in zip(ids, keep):
                seen.setdefault(tid, []).append((idx, boxes[i], kpts[i]))
        idx += 1
    cap.release()

    # Choose the crops first, then read the video a second time and keep only those frames (low memory).
    wanted: dict[int, list] = {}                 # frame -> [(track, box, keypoints)]
    for tid, dets in seen.items():
        if len(dets) < a.min_track:
            continue
        picks = np.linspace(0, len(dets) - 1, min(a.per_track, len(dets))).round().astype(int)
        for j in sorted(set(picks.tolist())):
            fidx, box, kp = dets[j]
            wanted.setdefault(fidx, []).append((tid, box, kp))

    vid_dir = out_root / path.stem
    records = []
    cap = cv2.VideoCapture(str(path))
    fidx = -1
    while wanted and fidx < max(wanted):
        ok, bgr = cap.read()
        fidx += 1
        if not ok:
            break
        if fidx not in wanted:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        safe = blur_heads(rgb, *all_dets[fidx])           # every detected person's head, not only the target
        for tid, box, kp in wanted[fidx]:
            x1, y1, x2, y2 = [int(v) for v in (max(box[0], 0), max(box[1], 0), min(box[2], w), min(box[3], h))]
            blurred = safe[y1:y2, x1:x2]
            name = f"t{tid:04d}_f{fidx:06d}.jpg"
            (vid_dir / "blurred").mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(vid_dir / "blurred" / name), cv2.cvtColor(blurred, cv2.COLOR_RGB2BGR))
            if a.keep_raw:
                (vid_dir / "raw").mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(vid_dir / "raw" / name), cv2.cvtColor(rgb[y1:y2, x1:x2], cv2.COLOR_RGB2BGR))
            records.append({"file": f"{path.stem}/blurred/{name}", "video": path.name, "camera": a.camera or path.stem,
                            "track": tid, "frame": fidx, "time_s": round(fidx / fps, 2),
                            "box": [x1, y1, x2, y2]})
    cap.release()
    vid_dir.mkdir(parents=True, exist_ok=True)
    (vid_dir / "tracks.json").write_text(json.dumps(records, indent=1), encoding="utf-8")
    print(f"[done] {path.name}: {idx} frames, {len({r['track'] for r in records})} people, {len(records)} crops")
    return len(records)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", nargs="+", required=True, help="video files (globs allowed)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--camera", default=None, help="camera id to record (default: video file name)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--stride", type=int, default=5, help="run the detector on every n-th frame")
    ap.add_argument("--min-score", type=float, default=0.85)
    ap.add_argument("--min-height", type=int, default=128, help="ignore people smaller than this (pixels)")
    ap.add_argument("--min-track", type=int, default=3, help="ignore tracks seen in fewer detections")
    ap.add_argument("--per-track", type=int, default=4, help="crops saved per person")
    ap.add_argument("--keep-raw", action="store_true", help="also save unblurred crops (internal only)")
    a = ap.parse_args(argv)
    paths = [Path(p) for pat in a.videos for p in (sorted(glob.glob(pat)) or [pat])]
    model = load_detector(a.device)
    total = sum(process_video(p, Path(a.out), model, a) for p in paths)
    print(f"{total} crops from {len(paths)} videos -> {a.out}")


if __name__ == "__main__":
    main()

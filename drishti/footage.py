"""Search your own footage: turn CCTV videos or photos into a searchable list of people.

For a video: detect people every `step` seconds (torchvision Faster R-CNN), link detections into tracks
(IoUTracker), pixelate every head, and keep a few crops per person spread over the track. Each person is one
search entry: the average embedding of their crops. Photos: every detected person is one entry.
Nothing leaves the machine and faces are pixelated before anything is encoded or shown.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from drishti.collect import IoUTracker, blur_heads
from drishti.data.pedes import build_transform

os.environ.setdefault("TORCH_HOME", "D:/ANN/.torch-cache")   # detector weights live on D: (downloaded once)


def load_detector(device):
    from torchvision.models.detection import FasterRCNN_ResNet50_FPN_Weights, fasterrcnn_resnet50_fpn
    return fasterrcnn_resnet50_fpn(weights=FasterRCNN_ResNet50_FPN_Weights.DEFAULT).eval().to(device)


@torch.no_grad()
def detect_people(det, rgb: np.ndarray, device, min_score: float = 0.8, min_h: int = 64) -> np.ndarray:
    """Person boxes (N, 4) as x1, y1, x2, y2, tall enough to describe."""
    x = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255).to(device)
    r = det([x])[0]
    keep = (r["labels"] == 1) & (r["scores"] >= min_score)
    b = r["boxes"][keep].cpu().numpy()
    return b[(b[:, 3] - b[:, 1]) >= min_h] if len(b) else np.zeros((0, 4), np.float32)


def crop(rgb: np.ndarray, box, pad: float = 0.06) -> Image.Image:
    h, w = rgb.shape[:2]
    x1, y1, x2, y2 = box
    px, py = pad * (x2 - x1), pad * (y2 - y1) / 2
    return Image.fromarray(rgb[max(0, int(y1 - py)):min(h, int(y2 + py)), max(0, int(x1 - px)):min(w, int(x2 + px))])


@dataclass
class Footage:
    feats: np.ndarray = field(default_factory=lambda: np.zeros((0, 512), np.float32))   # (N, D) normalised
    crops: list = field(default_factory=list)     # PIL image shown for each person (head pixelated)
    labels: list = field(default_factory=list)    # "clip.mp4 · 0:12" or "photo.jpg"

    def __len__(self) -> int:
        return len(self.crops)

    def search(self, q: np.ndarray, k: int = 10):
        q = q / np.linalg.norm(q, axis=-1, keepdims=True)
        s = (q @ self.feats.T)[0]
        idx = np.argsort(-s)[:k]
        return s[idx], idx


class FootageIndexer:
    def __init__(self, model, device, image_size=(384, 128)):
        self.model, self.device = model, device
        self.tf = build_transform(image_size, train=False)
        self.det = load_detector(device)

    @torch.no_grad()
    def embed(self, ims: list[Image.Image]) -> np.ndarray:
        x = torch.stack([self.tf(i.convert("RGB")) for i in ims]).to(self.device)
        with torch.autocast(device_type=self.device.type, enabled=self.device.type == "cuda"):
            f = self.model.encode_image(x).float()
        return torch.nn.functional.normalize(f, dim=-1).cpu().numpy()

    def add_video(self, path: str, out: Footage, step: float = 0.2, per_track: int = 4, min_len: int = 3,
                  progress=None) -> int:
        import cv2
        cap = cv2.VideoCapture(str(path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        stride = max(1, round(step * fps))
        tracker = IoUTracker(min_iou=0.3, max_age=int(1.5 / step))
        seen: dict[int, list] = {}                # track -> [(time, height, pixelated crop)]
        f = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if f % stride == 0:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                boxes = detect_people(self.det, rgb, self.device)
                if len(boxes):
                    safe = blur_heads(rgb, boxes)                   # every person's head, before anything else
                    for tid, b in zip(tracker.update(boxes), boxes):
                        seen.setdefault(tid, []).append((f / fps, b[3] - b[1], crop(safe, b)))
                else:
                    tracker.update([])
                if progress and n:
                    progress(f / n, desc=f"{Path(path).name}: frame {f}/{n}")
            f += 1
        cap.release()
        added = 0
        name = Path(path).name
        for obs in seen.values():
            if len(obs) < min_len:                # flickers and half-seen people
                continue
            pick = [obs[i] for i in np.linspace(0, len(obs) - 1, min(per_track, len(obs))).round().astype(int)]
            feat = self.embed([c for _, _, c in pick]).mean(0)
            best = max(obs, key=lambda o: o[1])   # tallest view of this person is the one shown
            self._append(out, feat, best[2], f"{name} · {int(best[0]) // 60}:{int(best[0]) % 60:02d}")
            added += 1
        return added

    def add_photo(self, path: str, out: Footage) -> int:
        rgb = np.asarray(Image.open(path).convert("RGB"))
        boxes = detect_people(self.det, rgb, self.device, min_h=48)
        if not len(boxes):
            return 0
        safe = blur_heads(rgb, boxes)
        crops = [crop(safe, b) for b in boxes]
        for c, feat in zip(crops, self.embed(crops)):
            self._append(out, feat, c, Path(path).name)
        return len(crops)

    @staticmethod
    def _append(out: Footage, feat: np.ndarray, im: Image.Image, label: str) -> None:
        feat = feat / np.linalg.norm(feat)
        out.feats = np.vstack([out.feats[:, :feat.shape[0]] if len(out) else np.zeros((0, feat.shape[0])), feat[None]])
        out.crops.append(im)
        out.labels.append(label)

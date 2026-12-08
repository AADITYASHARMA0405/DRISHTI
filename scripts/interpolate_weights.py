"""Average two fine-tuned checkpoints of the same architecture (weight interpolation, as in WiSE-FT).

    python scripts/interpolate_weights.py --a outputs/rstp_baseline_seed1/best.pt \
        --b outputs/rstp_robust_v2_seed1/best.pt --alpha 0.5 --out outputs/rstp_interp_seed1/best.pt

theta = (1 - alpha) * theta_a + alpha * theta_b. Both models start from the same CLIP weights, so the
average is a single model of the same size and speed that mixes what each learned (here: the baseline's
accuracy on correct descriptions and the robust model's tolerance of witness mistakes).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch


def interpolate(sd_a: dict, sd_b: dict, alpha: float) -> dict:
    if sd_a.keys() != sd_b.keys():
        raise ValueError("checkpoints have different parameters")
    out = {}
    for k, va in sd_a.items():
        vb = sd_b[k]
        out[k] = ((1 - alpha) * va.float() + alpha * vb.float()).to(va.dtype) if va.is_floating_point() else va
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="first checkpoint (alpha = 0)")
    ap.add_argument("--b", required=True, help="second checkpoint (alpha = 1)")
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    ca = torch.load(a.a, map_location="cpu", weights_only=False)
    cb = torch.load(a.b, map_location="cpu", weights_only=False)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": interpolate(ca["state_dict"], cb["state_dict"], a.alpha), "cfg": cb["cfg"],
                "interpolated": {"a": a.a, "b": a.b, "alpha": a.alpha}}, out)
    print(f"wrote {out} (alpha={a.alpha})")


if __name__ == "__main__":
    main()

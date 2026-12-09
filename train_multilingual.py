"""Distil a multilingual text encoder (MuRIL) into a trained DRISHTI model's text space (Phase 3).

    python train_multilingual.py --teacher outputs/rstp_interp05_seed1/best.pt \
        --config configs/local/rtx4050_rstp_robust_v2.yaml --out outputs/rstp_muril_seed1 --seed 1

Training pairs come from scripts/translate_train_captions.py (train/val captions only, never test): every
English caption, its Hindi or Kannada translation and the romanized form all learn to land on the teacher's
vector for the English caption. Validation each epoch = text-to-image search on the val split with the
Hindi/Kannada (native + romanized) captions against the teacher's image features; the best epoch is saved.
Pauses on battery and resumes from <out>/resume.pt like train.py.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
from tqdm import tqdm

from drishti.config import load_config
from drishti.data import gallery_and_queries, load_records
from drishti.evaluation import encode_gallery, encode_texts, evaluate_queries
from drishti.models import load_model
from drishti.models.multilingual import MultilingualTextEncoder, distill_loss, save_student
from drishti.utils import KeepAwake, get_device, set_seed, wait_for_mains


def build_examples(items: list[dict], split: str) -> list[tuple[str, str]]:
    """(input text, English caption whose teacher vector is the target)."""
    ex = []
    for it in items:
        if it["split"] == split:
            ex += [(it["en"], it["en"]), (it["text"], it["en"]), (it["rom"], it["en"])]
    return ex


def val_queries(items: list[dict]) -> list[dict]:
    q = []
    for it in items:
        if it["split"] == "val":
            q += [{"text": it["text"], "pid": it["pid"]}, {"text": it["rom"], "pid": it["pid"]}]
    return q


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--config", required=True, help="the teacher's config (dataset paths, image size)")
    ap.add_argument("--data", default="datasets/RSTPReid/captions_indic.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--student", default="google/muril-base-cased")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--lr-proj", type=float, default=1e-3)
    ap.add_argument("--temperature", type=float, default=0.05)
    ap.add_argument("--limit", type=int, default=None, help="use only the first N items (quick tests)")
    a = ap.parse_args(argv)

    set_seed(a.seed)
    device = get_device()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(a), indent=2), encoding="utf-8")
    cfg = load_config(a.config)
    items = json.loads(Path(a.data).read_text(encoding="utf-8"))[: a.limit]
    train_ex, vq = build_examples(items, "train"), val_queries(items)

    # Teacher: English text vectors for every caption and image vectors of the val gallery, computed once.
    cache = out / "teacher_cache.pt"
    if cache.exists():
        tc = torch.load(cache, weights_only=False)
    else:
        teacher = load_model(a.teacher, cfg, device)
        caps = sorted({it["en"] for it in items})
        feats = encode_texts(teacher, caps, device, batch_size=256)
        gallery, _ = gallery_and_queries(load_records(cfg["data"]["json"], "val"))
        tc = {"caps": caps, "feats": feats, "g_feats": encode_gallery(teacher, gallery, cfg, device),
              "g_pids": torch.tensor([g["pid"] for g in gallery])}
        torch.save(tc, cache)
        del teacher
        torch.cuda.empty_cache() if device.type == "cuda" else None
    target = {c: i for i, c in enumerate(tc["caps"])}

    model = MultilingualTextEncoder(a.student, embed_dim=tc["feats"].shape[1]).to(device)
    # MuRIL's 197k-word embedding table is ~150M of its 237M weights; training it with AdamW does not fit a
    # 6 GB GPU (spills to system RAM, ~10x slower). Freeze it - the word vectors are already multilingual.
    model.encoder.embeddings.word_embeddings.requires_grad_(False)
    opt = torch.optim.AdamW([{"params": [p for p in model.encoder.parameters() if p.requires_grad], "lr": a.lr},
                             {"params": model.proj.parameters(), "lr": a.lr_proj}], weight_decay=0.01)
    steps_per_epoch = len(train_ex) // a.batch_size
    total, warm = a.epochs * steps_per_epoch, steps_per_epoch // 2
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * min((s - warm) / max(total - warm, 1), 1))))
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    best, start, history = -1.0, 0, []
    resume = out / "resume.pt"
    if resume.exists():
        st = torch.load(resume, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        scaler.load_state_dict(st["scaler"]); best, start, history = st["best"], st["epoch"], st["history"]
        print(f"[ml] resumed after epoch {start} (best val R1 {best:.2f})")

    with KeepAwake():
        for epoch in range(start, a.epochs):
            model.train()
            order = list(range(len(train_ex)))
            random.Random(a.seed * 1000 + epoch).shuffle(order)
            t0, run = time.time(), {"loss": 0.0, "cos": 0.0, "nce": 0.0}
            for s in tqdm(range(steps_per_epoch), desc=f"epoch {epoch + 1}/{a.epochs}"):
                if s % 25 == 0:
                    t0 += wait_for_mains(log=lambda m: print(m, flush=True))
                batch = [train_ex[j] for j in order[s * a.batch_size:(s + 1) * a.batch_size]]
                tgt = tc["feats"][[target[e] for _, e in batch]].to(device)
                with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                    stu = model.encode_text([x for x, _ in batch])
                loss, parts = distill_loss(stu.float(), tgt, a.temperature)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(opt); scaler.update(); sched.step()
                run["loss"] += float(loss.detach()); run["cos"] += parts["cos"]; run["nce"] += parts["nce"]
            model.eval()
            m = evaluate_queries(model, vq, tc["g_feats"], tc["g_pids"], device, progress=False) if vq else {"R1": 0.0}
            rec = {"epoch": epoch + 1, "time_s": round(time.time() - t0, 1),
                   **{f"train_{k}": v / steps_per_epoch for k, v in run.items()},
                   **{f"val_{k}": v for k, v in m.items() if k != "n_queries"}}
            if m["R1"] > best:
                best = m["R1"]
                save_student(model, out / "best.pt", epoch=epoch + 1, val=m, teacher=a.teacher)
            history.append(rec)
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "scaler": scaler.state_dict(), "best": best, "epoch": epoch + 1, "history": history},
                       out / "resume.tmp")
            (out / "resume.tmp").replace(resume)
            with (out / "log.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            print("[ml] " + "  ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in rec.items()),
                  flush=True)
    resume.unlink(missing_ok=True)
    (out / ".done").write_text(json.dumps({"best_val_R1": best}), encoding="utf-8")
    return {"best_val_R1": best, "history": history}


if __name__ == "__main__":
    main()

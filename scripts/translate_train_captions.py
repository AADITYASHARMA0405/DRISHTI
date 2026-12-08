"""Machine-translate RSTPReid training/validation captions into Hindi and Kannada (Phase 3 distillation data).

    python scripts/translate_train_captions.py --splits train val --out datasets/RSTPReid/captions_indic.json

Test captions are never translated here (the test query sets come from scripts/make_indic_queries.py), so
the multilingual encoder never sees a test description. To keep GPU time near one hour, each image gives
one caption to Hindi and the other to Kannada (caption i -> language i % 2). Romanized versions are added
with the same ITRANS romanizer the test sets use. Safe to re-run: finished chunks are kept.

Output: list of {"split", "pid", "en", "lang", "text", "rom"}.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

LANGS = ["hi", "kn"]


def pairs(records: list[dict], splits: list[str]) -> list[dict]:
    out = []
    for r in records:
        if r["split"] in splits:
            for i, cap in enumerate(r["captions"]):
                out.append({"split": r["split"], "pid": r["id"], "en": cap, "lang": LANGS[i % len(LANGS)]})
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="datasets/RSTPReid/data_captions.json")
    ap.add_argument("--splits", nargs="*", default=["train", "val"])
    ap.add_argument("--out", default="datasets/RSTPReid/captions_indic.json")
    ap.add_argument("--chunk", type=int, default=2000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--limit", type=int, default=None, help="only the first N captions (quick tests)")
    a = ap.parse_args(argv)
    if "test" in a.splits:
        raise SystemExit("refusing to translate test captions: they would leak into training")

    items = pairs(json.loads(Path(a.json).read_text(encoding="utf-8")), a.splits)[: a.limit]
    out = Path(a.out)
    done = json.loads(out.read_text(encoding="utf-8")) if out.exists() else []
    if done and [d["en"] for d in done] != [it["en"] for it in items[: len(done)]]:
        raise SystemExit(f"{out} was made from different captions; delete it to start again")
    print(f"{len(items)} captions, {len(done)} already translated")

    from drishti.lang.romanize import Romanizer
    from drishti.lang.translate import get_translator
    tr, rom = get_translator(prefer="nllb"), Romanizer()
    for s in range(len(done), len(items), a.chunk):
        chunk = items[s: s + a.chunk]
        for L in LANGS:
            idx = [i for i, it in enumerate(chunk) if it["lang"] == L]
            for i, t in zip(idx, tr.translate([chunk[i]["en"] for i in idx], "en", L, batch_size=a.batch_size)):
                chunk[i].update(text=t, rom=rom.to_roman(t, L), translator=tr.name)
        done += chunk
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(done, ensure_ascii=False), encoding="utf-8")
        tmp.replace(out)
        print(f"[translate] {len(done)}/{len(items)}", flush=True)


if __name__ == "__main__":
    main()

"""Turn a Label Studio JSON export into the Indic-PEDES dataset file and an agreement report.

    python scripts/build_indic_pedes.py --export label_studio_export.json --out datasets/indic_pedes

Writes:
  <out>/data_captions.json  one entry per image, in the same format as RSTPReid (so train.py / eval.py
                            can load it): file_path, id (volunteer), split, captions (English), plus
                            captions_by_lang and attributes
  <out>/agreement.json      Cohen's kappa per attribute between the first two annotators of each image
                            (the plan's quality bar: kappa >= 0.6 on every attribute)
Split is by volunteer, so no person appears in both train and test.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from drishti.collect import kappa_per_attribute, load_taxonomy  # noqa: E402


def parse_annotation(ann: dict) -> dict:
    """One Label Studio annotation -> {"person_id", "attributes": {...}, "captions": {lang: text}}."""
    out = {"person_id": None, "attributes": {}, "captions": {}}
    for r in ann.get("result", []):
        name, val = r.get("from_name"), r.get("value", {})
        if name == "person_id" and "number" in val:
            out["person_id"] = int(val["number"])
        elif "choices" in val and val["choices"]:
            out["attributes"][name] = val["choices"][0]
        elif name and name.startswith("desc_") and val.get("text"):
            text = " ".join(t.strip() for t in val["text"] if t.strip())
            if text:
                out["captions"][name[5:]] = text
    return out


def build(tasks: list, test_frac: float, seed: int):
    attrs = list(load_taxonomy())
    entries, first, second = [], {}, {}
    for t in tasks:
        anns = [parse_annotation(a) for a in t.get("annotations", []) if not a.get("was_cancelled")]
        anns = [a for a in anns if a["person_id"] is not None]
        if not anns:
            continue
        key = t.get("id", len(entries))
        first[key] = anns[0]["attributes"]
        if len(anns) > 1:
            second[key] = anns[1]["attributes"]
        ids = Counter(a["person_id"] for a in anns).most_common(1)[0][0]
        # Attribute value: majority over annotators (first annotator breaks ties).
        merged = {}
        for attr in attrs:
            votes = [a["attributes"][attr] for a in anns if attr in a["attributes"]]
            if votes:
                merged[attr] = max(votes, key=lambda v: (votes.count(v), -votes.index(v)))
        by_lang: dict[str, list] = {}
        for a in anns:
            for lang, text in a["captions"].items():
                by_lang.setdefault(lang, []).append(text)
        image = t["data"]["image"]
        entries.append({"file_path": image.split("?d=")[-1].split("/data/")[-1], "id": ids,
                        "captions": by_lang.get("en", []), "captions_by_lang": by_lang, "attributes": merged})

    people = sorted({e["id"] for e in entries})
    random.Random(seed).shuffle(people)
    test = set(people[:round(len(people) * test_frac)])
    for e in entries:
        e["split"] = "test" if e["id"] in test else "train"
    agreement = kappa_per_attribute(first, second, attrs)
    return entries, agreement


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", required=True, help="Label Studio export (JSON format)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--test-frac", type=float, default=0.3, help="fraction of volunteers held out for testing")
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args(argv)
    tasks = json.loads(Path(a.export).read_text(encoding="utf-8"))
    entries, agreement = build(tasks, a.test_frac, a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "data_captions.json").write_text(json.dumps(entries, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "agreement.json").write_text(json.dumps(agreement, indent=1), encoding="utf-8")
    n_people = len({e["id"] for e in entries})
    print(f"{len(entries)} images of {n_people} volunteers -> {out / 'data_captions.json'}")
    low = {k: v for k, v in agreement.items() if v["kappa"] < 0.6}
    print("agreement (Cohen's kappa):", ", ".join(f"{k} {v['kappa']:.2f}" for k, v in agreement.items()) or "needs 2 annotators")
    if low:
        print("below 0.6 - revise the guidelines for:", ", ".join(low))


if __name__ == "__main__":
    main()

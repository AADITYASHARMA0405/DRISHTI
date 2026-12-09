"""Inter-annotator agreement (Cohen's kappa) for the Indic-PEDES attribute labels."""
from __future__ import annotations

from collections import Counter


def cohens_kappa(a: list, b: list) -> float:
    """Kappa between two annotators' labels for the same items. 1 = perfect, 0 = chance level."""
    if len(a) != len(b) or not a:
        raise ValueError("need two equally long, non-empty label lists")
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in ca) / (n * n)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def kappa_per_attribute(ann_a: dict, ann_b: dict, attributes: list[str]) -> dict[str, dict]:
    """ann_x: {image_id: {attribute: label}}. Uses images both annotators labelled (skipping "unknown")."""
    out = {}
    for attr in attributes:
        pairs = [(ann_a[i][attr], ann_b[i][attr]) for i in ann_a.keys() & ann_b.keys()
                 if attr in ann_a[i] and attr in ann_b[i] and "unknown" not in (ann_a[i][attr], ann_b[i][attr])]
        if pairs:
            xs, ys = zip(*pairs)
            out[attr] = {"kappa": round(cohens_kappa(list(xs), list(ys)), 3), "n": len(pairs)}
    return out

"""Export real search results for the project website (website/data.js + website/assets/g/*.jpg).

    python scripts/export_site_data.py

Runs every frozen test query set needed by the site through the final models, picks one test example that
shows each idea (witness mistake, Hindi, romanized Kannada), and writes its real top-12 results. The example
is *selected* (the site says so); the aggregate numbers on the site come from the evaluation tables.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402

from drishti.config import load_config  # noqa: E402
from drishti.data import load_query_set  # noqa: E402
from drishti.index import GallerySearcher  # noqa: E402
from drishti.models import load_model  # noqa: E402
from drishti.models.multilingual import load_student  # noqa: E402
from drishti.utils import get_device  # noqa: E402

CFG = "configs/local/rtx4050_rstp_robust_v2.yaml"
OURS, BASE = "outputs/rstp_interp05_seed1", "outputs/rstp_baseline_seed1"
STUDENT = "outputs/rstp_muril_seed1/best.pt"
OUT = ROOT / "website"
TOP = 12


@torch.no_grad()
def encode(enc, texts, bs=128):
    return np.concatenate([enc(texts[i:i + bs]).float().cpu().numpy() for i in range(0, len(texts), bs)])


def ranks(searcher, q, pids):
    _, idx = searcher.search(q, len(searcher))
    hit = searcher.pids[idx] == np.asarray(pids)[:, None]
    return hit.argmax(1) + 1, idx


def main() -> None:
    cfg, dev = load_config(CFG), get_device()
    ours, base = load_model(f"{OURS}/best.pt", cfg, dev), load_model(f"{BASE}/best.pt", cfg, dev)
    stu = load_student(STUDENT, dev)
    g_o, g_b = GallerySearcher(f"{OURS}/gallery.npz"), GallerySearcher(f"{BASE}/gallery.npz")
    qs = {n: load_query_set(f"query_sets/rstpreid/{n}.json")["queries"]
          for n in ["clean", "commission_s2", "hi", "hi_t2s", "kn_rom", "kn_rom_t2s"]}
    pids = [q["pid"] for q in qs["clean"]]
    T = {n: [q["text"] for q in v] for n, v in qs.items()}
    r, ix = {}, {}
    for key, (enc, g, n) in {
        "en_ours": (ours.encode_text, g_o, "clean"), "en_base": (base.encode_text, g_b, "clean"),
        "mis_ours": (ours.encode_text, g_o, "commission_s2"), "mis_base": (base.encode_text, g_b, "commission_s2"),
        "hi_ours": (stu.encode_text, g_o, "hi"), "hi_tr": (ours.encode_text, g_o, "hi_t2s"),
        "kn_ours": (stu.encode_text, g_o, "kn_rom"), "kn_tr": (ours.encode_text, g_o, "kn_rom_t2s"),
    }.items():
        r[key], ix[key] = ranks(g, encode(enc, T[n]), pids)
        print(f"[site] {key}: R1 {100 * (r[key] == 1).mean():.2f}")

    n_cap = np.array([len(t) for t in T["clean"]])
    ok = ((r["en_ours"] == 1) & (r["mis_ours"] <= 3) & (r["mis_base"] >= 4) & (r["hi_ours"] <= 2)
          & (r["hi_tr"] >= 3) & (r["kn_ours"] <= 3) & (n_cap < 220))
    cand = np.flatnonzero(ok)
    print(f"[site] {len(cand)} candidate examples")
    i = int(cand[np.argmin(n_cap[cand])]) if len(cand) else int(np.argmin(r["mis_ours"] - r["mis_base"]))

    assets = OUT / "assets" / "g"
    if assets.exists():
        shutil.rmtree(assets)
    assets.mkdir(parents=True)

    def shots(key, g):
        out = []
        for j in ix[key][i][:TOP]:
            src = Path(g.image_path(int(j)))
            name = f"{int(j):04d}.jpg"
            if not (assets / name).exists():
                shutil.copyfile(src, assets / name)
            out.append({"img": f"assets/g/{name}", "hit": bool(int(g.pids[j]) == pids[i])})
        return out

    mis = qs["commission_s2"][i]
    data = {
        "pid": pids[i],
        "en": {"text": T["clean"][i], "ours": shots("en_ours", g_o), "base": shots("en_base", g_b),
               "rank": {"ours": int(r["en_ours"][i]), "base": int(r["en_base"][i])}},
        "mistake": {"text": mis["text"], "clean": mis.get("clean", T["clean"][i]),
                    "ours": shots("mis_ours", g_o), "base": shots("mis_base", g_b),
                    "rank": {"ours": int(r["mis_ours"][i]), "base": int(r["mis_base"][i])}},
        "hi": {"text": T["hi"][i], "via": T["hi_t2s"][i], "ours": shots("hi_ours", g_o), "tr": shots("hi_tr", g_o),
               "rank": {"ours": int(r["hi_ours"][i]), "tr": int(r["hi_tr"][i])}},
        "kn": {"text": T["kn_rom"][i], "via": T["kn_rom_t2s"][i], "ours": shots("kn_ours", g_o),
               "tr": shots("kn_tr", g_o), "rank": {"ours": int(r["kn_ours"][i]), "tr": int(r["kn_tr"][i])}},
    }
    # A wall of other gallery people for the hero backdrop.
    rng = np.random.default_rng(7)
    wall = []
    for j in rng.choice(len(g_o), 48, replace=False):
        name = f"{int(j):04d}.jpg"
        if not (assets / name).exists():
            shutil.copyfile(g_o.image_path(int(j)), assets / name)
        wall.append(f"assets/g/{name}")
    data["wall"] = wall
    (OUT / "data.js").write_text("window.DRISHTI = " + json.dumps(data, ensure_ascii=False, indent=1) + ";\n",
                                 encoding="utf-8")
    print(f"[site] example query #{i} (pid {pids[i]}) -> website/data.js, {len(list(assets.iterdir()))} images")


if __name__ == "__main__":
    main()

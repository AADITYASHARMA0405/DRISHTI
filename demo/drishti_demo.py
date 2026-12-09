"""DRISHTI final demo: witness-robust, multilingual person search, ours vs the baseline side by side.

    python demo/drishti_demo.py            (or double-click start_demo.bat)

* Type a description - or press "Random test example" to load a real test description whose correct person
  is known, so the correct matches get a green tick and each model's rank of the right person is shown.
* "Witness mistakes" damages an English description live (leave out / make vague / get wrong) to show
  how each model copes.
* Hindi and Kannada (native script or Roman letters): our model reads them directly with the MuRIL encoder
  when it is trained (outputs/rstp_muril_seed1/best.pt); the baseline translates to English first.
Runs offline from the local model cache. Results are a shortlist for human review, not an identification.
"""
from __future__ import annotations

import os
import random
import sys
import time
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
from drishti.lang import LANGUAGES, QueryNormaliser  # noqa: E402
from drishti.models import load_model  # noqa: E402
from drishti.noise import WitnessNoiseSimulator  # noqa: E402
from drishti.utils import get_device  # noqa: E402
from demo.theme import HEADER, card, css, theme  # noqa: E402

CFG = "configs/local/rtx4050_rstp_robust_v2.yaml"
OURS = "outputs/rstp_interp05_seed1"      # averaged baseline + robust model (Phase 3)
BASE = "outputs/rstp_baseline_seed1"
STUDENT = "outputs/rstp_muril_seed1/best.pt"
K = 10
MISTAKES = {"None": None, "Leave details out": "omission", "Make details vague": "vagueness",
            "Get details wrong": "commission", "Mix of all three": "mixed"}


class Model:
    def __init__(self, name, ckpt, gallery, cfg, device):
        self.name, self.device = name, device
        self.model = load_model(ckpt, cfg, device)
        self.searcher = GallerySearcher(gallery)

    @torch.no_grad()
    def rank(self, q: np.ndarray):
        scores, idx = self.searcher.search(q, len(self.searcher))
        return scores[0], idx[0]

    @torch.no_grad()
    def encode(self, text: str) -> np.ndarray:
        return self.model.encode_text([text]).float().cpu().numpy()


def results(m: Model, scores, idx, pid):
    out, first = [], None
    for r, (s, i) in enumerate(zip(scores, idx)):
        hit = pid is not None and int(m.searcher.pids[i]) == pid
        if hit and first is None:
            first = r + 1
        if r < K:
            out.append((card(m.searcher.image_path(int(i)), hit), f"#{r + 1} ✓" if hit else f"#{r + 1}"))
    return out, first


def main() -> None:
    import gradio as gr

    cfg = load_config(CFG)
    device = get_device()
    print(f"[demo] loading models on {device} ...")
    ours = Model("DRISHTI (ours)", f"{OURS}/best.pt", f"{OURS}/gallery.npz", cfg, device)
    base = Model("Baseline", f"{BASE}/best.pt", f"{BASE}/gallery.npz", cfg, device)
    student = None
    if Path(STUDENT).exists():
        from drishti.models.multilingual import load_student
        student = load_student(STUDENT, device)
    print(f"[demo] Hindi/Kannada: {'direct (MuRIL)' if student else 'translate to English first'}")
    norm, sim = QueryNormaliser(), WitnessNoiseSimulator()
    sets = {L: load_query_set(f"query_sets/rstpreid/{'clean' if L == 'en' else L}.json")["queries"]
            for L in LANGUAGES}
    print("[demo] warming up (translator, encoders) ...")          # so the first live search is fast
    for L in LANGUAGES:
        q = sets[L][0]["text"]
        base.rank(base.encode(norm.to_english(q, L) if L != "en" else q))
        if student is not None:
            with torch.no_grad():
                student.encode_text([q])

    def pick(lang):
        i = random.randrange(len(sets["en"]))
        return sets[lang][i]["text"], i, sets["en"][i]["pid"]

    def switch(lang, i):                                    # same test example, other language
        return sets[lang][i]["text"] if i is not None else gr.update()

    def run(text, lang, mistake, severity, pid):
        if not text.strip():
            return "Type a description first.", [], [], text
        notes, used = [], text
        op = MISTAKES.get(mistake)
        if op:
            if lang != "en":
                notes.append("Witness mistakes are only simulated for English descriptions.")
            else:
                r = sim.corrupt(text, op=op, severity=int(severity), rng=random.Random(hash(text) % 10_000))
                used = r.text
                notes.append(f"**{r.k} mistake(s) added.**")
        t0 = time.perf_counter()
        en = norm.to_english(used, lang) if lang != "en" else used
        t_tr = time.perf_counter() - t0
        t0 = time.perf_counter()
        if lang != "en" and student is not None:
            with torch.no_grad():
                q_ours = student.encode_text([used]).float().cpu().numpy()
            how = "reads the Hindi/Kannada directly (MuRIL encoder, no translation)"
        else:
            q_ours = ours.encode(en)
            how = "searches the English text" if lang == "en" else "translates to English first"
        s_o, i_o = ours.rank(q_ours)
        t_ours = time.perf_counter() - t0
        s_b, i_b = base.rank(base.encode(en))
        res_o, r_o = results(ours, s_o, i_o, pid)
        res_b, r_b = results(base, s_b, i_b, pid)
        lines = [f"**Description searched:** {used}"]
        if lang != "en":
            lines.append(f"**English translation (used by the baseline):** {en}  ·  translation {1000 * t_tr:.0f} ms")
        lines.append(f"DRISHTI {how} · search {1000 * t_ours:.0f} ms over {len(ours.searcher)} images")
        if pid is not None:
            lines.append(f"**Rank of the correct person** – DRISHTI: **#{r_o}** · Baseline: **#{r_b}** "
                         "(cream frame = correct person)")
        return "  \n".join(lines + notes), res_o, res_b, used

    with gr.Blocks(title="DRISHTI person search") as ui:
        gr.HTML(HEADER)
        pid, idx = gr.State(None), gr.State(None)
        with gr.Row():
            text = gr.Textbox(label="Witness description (press Enter to search)", lines=2, scale=4)
            with gr.Column(scale=1):
                lang = gr.Dropdown(choices=[(v, k) for k, v in LANGUAGES.items()], value="en", label="Language")
                ex = gr.Button("Random test example")
        with gr.Row():
            mistake = gr.Radio(list(MISTAKES), value="None", label="Witness mistakes (English)")
            severity = gr.Slider(1, 3, value=2, step=1, label="How many mistakes")
        btn = gr.Button("Search", variant="primary")
        info = gr.Markdown(elem_classes="info")
        g_ours = gr.Gallery(label="DRISHTI (ours) – top 10", columns=10, rows=1, height="auto", object_fit="contain",
                            elem_classes="results", allow_preview=True)
        g_base = gr.Gallery(label="Baseline – top 10", columns=10, rows=1, height="auto", object_fit="contain",
                            elem_classes="results", allow_preview=True)
        used = gr.Textbox(visible=False)

        ex.click(pick, [lang], [text, idx, pid]).then(
            run, [text, lang, mistake, severity, pid], [info, g_ours, g_base, used])
        lang.change(switch, [lang, idx], [text])
        text.input(lambda: (None, None), None, [pid, idx])   # typed by hand: correct person unknown
        for trig in (btn.click, text.submit):
            trig(run, [text, lang, mistake, severity, pid], [info, g_ours, g_base, used])
    ui.launch(inbrowser=True, allowed_paths=[str(Path(cfg["data"]["image_root"]).resolve())],
              theme=theme(), css=css())


if __name__ == "__main__":
    main()

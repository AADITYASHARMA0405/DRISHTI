# DRISHTI – project context

A single document for anyone (a teammate, an examiner, or an AI assistant) picking up this project cold.
It says what DRISHTI is, how it is built, what the numbers are, where everything lives, and how to run it.
Detailed per-phase records are in [`docs/PHASE_REPORTS.md`](docs/PHASE_REPORTS.md); the plain-English
version is [`docs/PROGRESS_SUMMARY.md`](docs/PROGRESS_SUMMARY.md).

*Last updated: 10 December 2026, the day before the live demo (Friday 11 December 2026).*

---

## 1. What DRISHTI is

**DRISHTI – witness-robust multilingual person search.** RV College of Engineering, course AI253IA
(Artificial Neural Networks and Deep Learning). Team: Aaditya Sharma, Dia Arora, Kathan Gajera.

A witness describes a person in words – *"a man in a black jacket and blue jeans carrying a backpack"* –
and DRISHTI ranks CCTV images of people by how well they match. It is built around two things standard
text-to-person search ignores:

1. **Witnesses make mistakes.** They leave details out (*omission*), blur them (*vagueness*: "navy" →
   "dark"), or state them wrongly (*commission*: "blue jeans" → "grey jeans"). DRISHTI is trained on
   simulated mistakes so it degrades less.
2. **Indian witnesses use Indian languages.** Descriptions come in Hindi or Kannada, often typed in Roman
   letters. DRISHTI reads them directly with a distilled MuRIL encoder instead of translating to English.

**Principles stated everywhere (website, demo, script):** results are a shortlist for human review, never
an identification; faces are never used (pixelated before anything is encoded or shown); everything runs
offline on the laptop.

**Deliverable:** the live demo on Friday 11 December 2026 is the only deliverable. Everything after that
(Indic-PEDES recording, Indian-attire adaptation) is future work.

---

## 2. How it works

```
witness text ──► text encoder ──► 512-d vector ─┐
 (en / hi / kn,      English: CLIP text tower   │  cosine similarity
  native or roman)   Hindi/Kannada: MuRIL student│ ──► ranked shortlist
                                                 │      (FAISS / NumPy)
CCTV person crop ──► CLIP image tower ──► 512-d vector ─┘  (gallery precomputed)
```

| Part | What it is | Where |
|---|---|---|
| Backbone | OpenAI CLIP ViT-B/16, fine-tuned dual encoder, images 384×128 | `drishti/models/backbones.py`, `dual_encoder.py` |
| Loss | SDM (similarity distribution matching) + soft-margin triplet with margin `m0·(1 − k/A)` | `drishti/models/losses.py` |
| Witness-mistake simulator | Omission / vagueness / commission, severity 1–3, attribute-aware | `drishti/noise/` |
| Robust training | 15% attribute masking, curriculum (2 clean epochs, then corrupted captions 10% → 50%), clean anchor (extra SDM term on the uncorrupted caption) | `train.py`, `configs/local/rtx4050_rstp_robust_v2.yaml` |
| Final English model | **Weight interpolation** (WiSE-FT style): θ = 0.5·θ_baseline + 0.5·θ_robust-v2 | `scripts/interpolate_weights.py`, `outputs/rstp_interp05_seed1` |
| Hindi/Kannada encoder | MuRIL (`google/muril-base-cased`) student, mean-pooled, Linear 768→512, distilled to the final model's English text vectors; word-embedding table frozen | `drishti/models/multilingual.py`, `train_multilingual.py`, `outputs/rstp_muril_seed1/best.pt` |
| Translation (baseline path) | IndicTrans2 if accessible, else NLLB-200 distilled 600M | `drishti/lang/translate.py` |
| Romanisation | ITRANS | `drishti/lang/romanize.py` |
| Search | FAISS inner product over normalised vectors (NumPy fallback) | `drishti/index/search.py` |
| Own-footage search | Faster R-CNN person detector → IoU tracker → head pixelation → CLIP image vectors per person | `drishti/footage.py`, `drishti/collect/` |

---

## 3. Data

* **RSTPReid** (used instead of CUHK-PEDES, which needs the authors' permission): 20,505 images of 4,101
  people from 15 cameras, 2 English captions each. **Test split: 1,000 images, 2,000 captions, 200
  people never seen in training.** Lives in `datasets/RSTPReid/` (not in git).
* **Frozen query sets** in `query_sets/rstpreid/`: `clean`, `{omission,vagueness,commission,mixed}_s{1,2,3}`
  (deterministic, checksummed), and `hi`, `kn`, `hi_rom`, `kn_rom` plus their translate-to-English versions
  (`*_t2s`). Hindi/Kannada test sets are NLLB machine translations of the English test captions.
* **Own-footage samples:** three public MOTChallenge clips (MOT17-02 shopping street, MOT17-04 pedestrian
  street at night from above, MOT20-01 railway station), in `D:\ANN\test_footage\` with a cached index
  `sample_index.pkl`. Not in git; licence CC BY-NC-SA 3.0 (non-commercial, fine for a college demo).
* **Indic-PEDES** (our own Indian dataset): tools are ready on branch `phase-2-dataset-tools` (recording
  extraction, tracking, head pixelation, annotation taxonomy, annotator agreement). Recording needs ethics
  approval – not done.

---

## 4. Results

Metric: **Rank-1 (R1)** = % of descriptions whose top result is the right person. Mean ± std over 3 seeds
unless noted. Full tables: `outputs/summary_rstpreid.md`, `outputs/summary_rstpreid_indic.md`.

### English, with and without witness mistakes

| Query set | Zero-shot CLIP | Baseline | Robust v2 | **DRISHTI (interp 0.5)** |
|---|---|---|---|---|
| Correct description | 14.15 | 59.37 ± 0.58 | 57.58 ± 0.36 | **61.50 ± 0.23** |
| 3 details wrong (commission s3) | 7.05 | 25.35 | 29.48 | **29.45** |
| 3 details left out (omission s3) | 8.65 | 27.30 | 30.97 | **31.78** |
| Vague, s3 | 11.90 | 46.80 | 47.02 | **50.47** |
| Mixed mistakes, s3 | 8.40 | 29.07 | 32.83 | **33.27** |

The final model beats the baseline on all 13 English sets. Published R1 on RSTPReid is about 60%.

**Honest control:** averaging two *baseline* seeds (same compute) gives clean 62.78 and commission s3
26.63, so most of the clean gain comes from averaging itself. The robust ingredient adds +2.8
(commission s3), +1.9 (omission s3), +1.0 (mixed s3) over that control and costs 1.3 on clean.
The website and the demo script say this openly.

### Hindi and Kannada (seed 1)

| Query set | Baseline, translate first | DRISHTI translate first | **DRISHTI MuRIL, direct** |
|---|---|---|---|
| Hindi | 52.8 | 55.55 | **62.40** |
| Kannada | 49.8 | 53.10 | **58.40** |
| Hindi, Roman letters | 52.9 | 55.65 | **61.60** |
| Kannada, Roman letters | 48.6 | 52.10 | **56.35** |

Reading directly is better and much faster (~70 ms vs ~2.5–3 s for translation). Caveat: one seed, and
test queries are machine translations; real witness Hindi/Kannada (Indic-PEDES) is the true test.
Translation also loses clothing words (*kurta* → "robe", *dupatta* → "sweater").

### Real CCTV (own-footage tab, 9 Dec 2026)

227 people indexed from the three MOTChallenge clips at about real time (20 s clip → 20 s). On 12
witness-style descriptions written from the footage (English, Hindi, Kannada, one with a wrong detail, one
vague), **the right person was #1 in 11 of 12**; the miss was a generic description (#9). Search ~60 ms.
Qualitative check by hand, not a benchmark.

### Speed

Search over 1,000 images: tens of ms. Hindi/Kannada via MuRIL: ~70 ms. Translation (baseline path): ~3 s.

---

## 5. The demo kit

Start: double-click **`start_demo.bat`** (sets `HF_HOME=D:\ANN\.hf-cache`, offline flags, UTF-8). It opens
the website, then loads the models (~1½–2 min warm-up) and opens the demo at **http://127.0.0.1:7860**.
Script with exact words, timings and fallbacks: [`docs/DEMO_SCRIPT.md`](docs/DEMO_SCRIPT.md) (~7 minutes).

### Website (`website/`)
Static HTML/CSS/JS, no build step, fonts bundled, works from `file://` or `python -m http.server 8765
--directory website`. Black-and-cream theme (`#0b0a09` background, `#efe4cf` cream accent), Playfair
Display headings with an italic accent word, Inter body, Noto Sans Devanagari. Chapters: hero (animated
live search re-rank over real result crops) → problem story → how it works → witness mistakes → languages
→ evidence (bars, honest check, FAQ) → close. Data comes from real model outputs via
`scripts/export_site_data.py` (`website/data.js`, crops in `website/assets/g/`). Design decisions:
`PRODUCT.md`, `DESIGN.md`, `.impeccable/`. The stylesheet link is versioned (`style.css?v=4`) to beat
browser caching – bump it after CSS changes.

### Live demo (`demo/drishti_demo.py`, Gradio 6.32)
Theme in `demo/theme.py` matches the website (fonts inlined; theme/css passed to `launch()`, not `Blocks`).

* **Tab 1 – Benchmark: known answers.** Type a description or press *Random test example* (a real test
  caption whose correct person is known). DRISHTI (top row) and the baseline (bottom row) each show their
  top 10 as whole-person cards; the correct person gets a cream frame and each model's rank of the right
  person is shown. *Witness mistakes* damages an English description live (leave out / vague / wrong /
  mix, 1–3 mistakes). *Language* switches the same example to Hindi/Kannada (native or Roman); DRISHTI
  reads it with MuRIL, the baseline translates first, both times are shown.
* **Tab 2 – Search your own footage.** Upload videos (mp4/avi/webm/mov) or photos → *Index uploaded
  footage* (detector loads on first use; ~1 s per second of video) or *Load sample CCTV clips* (instant,
  cached). Then describe a person in any supported language; top 10 people with clip and time seen.

API endpoints (gradio_client): `/pick`, `/run`, `/switch`, `/index_files`, `/load_samples`,
`/search_footage`.

### Known behaviour to explain if asked
* The 1,000 benchmark images are winter street footage, mostly coats. *"A girl in a red kurta"* returns
  women in long red coats – the closest match, correct behaviour (a note in the demo header says so).
* On a single random example either model can win; over 2,000 descriptions DRISHTI wins.
* In own footage the same person can appear twice (tracker loses them in crowds), labelled with different
  times.

---

## 6. Repository and environment

| Item | Value |
|---|---|
| Local path | `D:\ANN\drishti` (keep project files on D:) |
| Branches | `main`, `phase-1-mvp`, `phase-2-dataset-tools` (unmerged dataset tools), **`phase-3-model`** (current, everything for the demo, pushed) |
| Python env | `.venv` (Python 3.13, torch CUDA build, transformers, gradio 6.32, faiss, opencv) |
| Caches | Hugging Face `D:\ANN\.hf-cache`; torchvision detector `D:\ANN\.torch-cache` |
| Hardware | Laptop RTX 4050 6 GB; batch 64 with gradient checkpointing (~3 GB). One GPU job at a time. |
| Tests | `python -m pytest -q` (`tests/`: noise, metrics/losses, curriculum workers, resume, power, interpolation, multilingual, translation fallback, pipeline smoke) |

### Layout
```
drishti/        library: config, data, models, noise, lang, index, evaluation, metrics, collect, footage
train.py        CLIP fine-tuning (baseline / robust)          eval.py   evaluate + save gallery.npz
train_multilingual.py   MuRIL student distillation
scripts/        query-set builders, interpolation, translation of train captions, site export,
                detached launchers for long runs (survive sleep/battery), summaries
configs/        base + local RTX 4050 configs (rtx4050_rstp_*.yaml)
query_sets/     frozen test query sets
outputs/        checkpoints, galleries, result CSVs and summaries (not all in git)
demo/           Gradio demo + theme          website/   project website
docs/           DEMO_SCRIPT, PHASE_REPORTS, PROGRESS_SUMMARY
```

### Reproduce
```powershell
python scripts/make_noisy_sets.py ...          # frozen query sets
bash scripts/run_phase1.sh 1 2 3               # baseline + robust, 3 seeds (10 epochs each)
bash scripts/run_interp.sh                     # interpolated model + evaluation
bash scripts/run_multilingual.sh               # MuRIL student
python scripts/summarise_results.py            # tables
```

---

## 7. Timeline

| Phase | Status | Outcome |
|---|---|---|
| 0 – Foundations | done | Code, CLIP backbone, mistake simulator, Gradio + FAISS search, tests, 6 GB GPU setup |
| 1 – MVP on RSTPReid | done (6 Dec 2026) | Baseline vs robust, 3 seeds; Hindi/Kannada translate-then-search |
| 2 – Indic-PEDES tools | tools done, recording pending ethics approval | Branch `phase-2-dataset-tools` |
| 3 step 1 – close clean gap | done (8 Dec) | Clean anchor + weight interpolation: beats baseline everywhere |
| 3 step 2 – Hindi/Kannada encoder | done (9 Dec) | MuRIL reads directly: +4 to +7 points, 40× faster |
| Demo kit | done (9–10 Dec) | Website, restyled demo, own-footage tab, CCTV test, script |
| Future | – | Indic-PEDES recording, Indian-attire adaptation (IndoFashion), attribute head, live camera streams |

---

## 8. Working rules for this project

* Commits: humanised, imperative subject; end with the `Co-Authored-By` line. Push only DRISHTI files;
  never synopsis/docx files.
* Credentials: the user enters their own Hugging Face token and accepts model licences; never commit tokens.
* Before Friday: no risky model changes; remaining work is rehearsal.
* After each phase: a plain-English summary report in `docs/PROGRESS_SUMMARY.md`.

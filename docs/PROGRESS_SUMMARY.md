# DRISHTI – progress summary in plain English

*Updated after each phase. Technical details, exact commands and every number are in
[`PHASE_REPORTS.md`](PHASE_REPORTS.md).*

**Last updated:** 5 December 2026 – Phase 2 software done (Phase 1 final training results still running).

---

## What DRISHTI does, in one paragraph

A witness describes a person in words – *"a man in a black jacket, blue jeans, carrying a backpack"* – and
DRISHTI searches CCTV images for the people who best match that description. Real witnesses make mistakes:
they forget details, say "dark" instead of "navy", or confidently get a colour wrong. In India they may also
describe someone in Hindi or Kannada, typed in Roman letters on a phone, wearing a saree or kurta that
Western-trained AI has rarely seen. DRISHTI is built to keep working under all of these conditions.

## How we measure success

* **Rank-1 (R1):** for what percentage of descriptions is the very first result the right person?
  Higher is better. Example: R1 = 40 means the top result is correct 40 times out of 100.
* **mAP:** an overall score of how high *all* the correct photos of that person appear in the list
  (0–100, higher is better).
* We always test on people the model has **never seen** during training.

---

## Phase 0 – Foundations ✅ done

**Goal:** set up everything needed before real experiments.

What was built:
1. **The project code** (`drishti/` folder, on GitHub under branch `phase-1-mvp`): loading datasets,
   the AI model, training, testing and a search demo.
2. **The AI model:** OpenAI's **CLIP** (ViT-B/16), a model that already understands images and English
   text together. We fine-tune it for describing people.
3. **A "witness mistake" simulator:** a program that takes a correct description and damages it the way
   real witnesses do:
   * **Omission** – leaves details out ("black jacket, blue jeans" → "black jacket")
   * **Vagueness** – makes them less exact ("navy" → "dark")
   * **Commission** – states something wrong with confidence ("blue jeans" → "grey jeans")
   * each at three severity levels (1, 2 or 3 mistakes).
4. **The search demo:** a web page (Gradio) where you type a description and see the top matching people;
   search uses FAISS, a fast similarity-search library.
5. **Automatic checks:** 35 tests that confirm each part works; they all pass, also on a fresh download of
   the code.
6. **Setup on the laptop's RTX 4050 GPU (6 GB):** a memory-saving trick (gradient checkpointing) lets us
   train with 64 examples at a time using about 3 GB of GPU memory instead of 7.8 GB.

---

## Phase 1 – MVP (minimum viable product) ✅ code done, ⏳ final training results running

**Goal:** prove the whole idea works end to end on a real dataset, and measure how much witness mistakes
and Indian languages hurt.

### 1. Dataset
The plan said CUHK-PEDES, but it is only available by emailing its authors. We used **RSTPReid**
instead, which is officially downloadable: 20,505 photos of 4,101 people from 15 cameras, two English
descriptions per photo. The test part has 1,000 photos and 2,000 descriptions of 200 people no model
sees in training.

### 2. Witness-mistake test sets (done, frozen)
* We improved the simulator after finding it missed words like "**down** jacket" or "**leather** shoes".
* It now creates **12 test sets** (3 mistake types + a mix, × 3 severities) of 2,000 descriptions each.
* They are **frozen**: generating them again always gives exactly the same files (checked with a
  fingerprint, `cfa305ad54858e86`), so every model is tested on identical questions.

### 3. The "before" score – CLIP with no training
| Descriptions | Rank-1 |
|---|---|
| Correct descriptions | 14.2% |
| 3 confident mistakes per description | 7.1% |

**What this means:** untrained CLIP is poor at this task, and three wrong details **halve** its accuracy.
Vague words hurt least, wrong words hurt most.

### 4. Training two models (running now)
* **Baseline model:** standard training on correct descriptions.
* **Robust model (our method):** during training it also sees descriptions with simulated witness mistakes,
  starting easy (no mistakes) and getting harder, sometimes hides details on purpose, and uses a loss that
  forgives descriptions with more errors.
* Each is trained **3 times with different random seeds** (6 runs total, ~2 h each) so the results are
  trustworthy, not luck.
* **Progress so far:** the first baseline already reaches **43.1% Rank-1** on validation people after
  3 rounds (epochs) of training – three times the untrained 14.2%.
* **Open question:** published methods reach about **60%** on this dataset. Ours peaks early and then gets
  slightly worse (it starts memorising the training people). We keep the settings identical for all six
  runs so the baseline-vs-robust comparison is fair, and we will close this gap in Phase 3 (see below).

### 5. Hindi and Kannada (done; scores per model come with the training results)
* All 2,000 test descriptions were machine-translated into **Hindi** and **Kannada**, in their own scripts
  and in **Roman letters** (how people type on phones) – 8 new test sets.
* The planned translator (IndicTrans2) needs a licence approval on Hugging Face, so we used Meta's
  **NLLB-200**, which is open.
* The MVP searches by **translating back to English first**. We measured how much survives that:

  | Language | Clothing words kept | Colours kept |
  |---|---|---|
  | Hindi | 75% | 81% |
  | Kannada | 70% | 77% |

* **Key finding:** about a quarter to a third of clothing words are **lost in translation before the
  search even starts**, and Indian garments suffer most: *kurta → "robe"*, *dupatta → "sweater"*,
  *saree → "dressed in red"*, even *trousers → "panties"*.
  This is strong evidence for the paper that "just translate it" is not good enough for India, and it
  motivates our own multilingual text encoder in Phase 3.
* Typing in Roman letters costs almost nothing extra: 91% of Hindi descriptions come back identical.

### 6. Making 15-hour training runs survive a laptop
Training kept dying for reasons unrelated to the AI. Every one is now handled:
| What went wrong | Fix |
|---|---|
| Laptop went to sleep overnight | Training keeps the laptop awake while it runs |
| Unplugged → Windows forced sleep to save battery | Training **pauses on battery** and continues when the charger is back |
| Crash / restart lost hours of work | Training saves a full checkpoint every epoch and **resumes exactly** where it stopped |
| Closing the chat or a window killed the job | Training runs as a hidden background job, independent of any window |
| Running a second GPU job made training 10× slower | Rule: only one GPU job at a time |

The laptop also hard-crashed once (3 Dec, power button during a freeze); training lost only the epoch in
progress and resumed automatically.

### Phase 1 checklist (from the MVP specification)
| # | Requirement | Status |
|---|---|---|
| AC1 | Baseline trained and evaluated | ⏳ training (seed 1 of 3) |
| AC2 | Frozen, reproducible witness-mistake test sets | ✅ |
| AC3 / AC4 | Robust model beats baseline on mistaken descriptions, without losing on correct ones | ⏳ needs the 6 runs |
| AC5 | Hindi / Kannada queries work through the pipeline | ✅ sets + translation analysis; scores pending |
| AC6 | Demo answers a query fast on the real gallery | ⏳ timed after the first run |
| AC7 | Anyone can reproduce it from a fresh download | ✅ |

---

## Phase 2 – Indic-PEDES, our own Indian dataset — ✅ software ready, ⏳ recording needs you

**Goal:** a test set of real Indian people in Indian clothing, described in English, Hindi and Kannada –
something no existing dataset has.

What was built (branch `phase-2-dataset-tools`), all tested:
1. **Video → person photos** (`scripts/extract_persons.py`): finds every person in a recorded video,
   follows them as they walk, and saves 4 photos of each.
2. **Automatic face hiding:** every face in every saved photo is pixelated (pixelation cannot be reversed,
   unlike blur). Checked on real photos: faces hidden, clothing details untouched.
3. **Labelling setup** for Label Studio (free labelling tool): for each photo the annotator picks the
   volunteer's ID, clothing type (saree, kurta, dhoti, dupatta …), colours, footwear, carried items, and
   writes witness-style descriptions in English, Hindi and Kannada.
4. **Dataset builder** (`scripts/build_indic_pedes.py`): turns the labels into the same file format as
   RSTPReid, so the existing training and testing code works on it unchanged; keeps test volunteers
   completely separate from training volunteers; and measures **how much the two annotators agree**
   (Cohen's kappa; target ≥ 0.6) so unclear labelling rules are caught early.
5. **A step-by-step guide** ([`DATA_COLLECTION_GUIDE.md`](DATA_COLLECTION_GUIDE.md)): ethics approval and
   consent, where to put cameras, why volunteers must not wear visible number badges, and how to run every
   tool.

**What only you can do:** get ethics approval, find volunteers and record on an ethnic / festival day,
then label. Everything after the recording is automated.

---

## What comes next

**Phase 3 – the full model:** a text encoder that understands Hindi and Kannada directly instead of
translating, an image encoder adapted to Indian clothing (IndoFashion dataset), a clothing-attribute
matching part, and closing the gap to the published ~60% Rank-1.

**Later phases:** video (4), paper-quality experiments and comparisons (5), writing and submission (6).

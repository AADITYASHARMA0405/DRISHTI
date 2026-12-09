# DRISHTI – progress summary in plain English

*Updated after each phase. Technical details, exact commands and every number are in
[`PHASE_REPORTS.md`](PHASE_REPORTS.md).*

**Last updated:** 8 December 2026 – Phase 3 step 1 done (robust model now beats the baseline everywhere).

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

## Phase 1 – MVP (minimum viable product) ✅ done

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

### 4. Training two models – final results (6 runs finished 6 Dec 2026)
* **Baseline model:** standard training on correct descriptions.
* **Robust model (our method):** during training it also sees descriptions with simulated witness mistakes,
  starting easy and getting harder, sometimes hides details on purpose, and uses a loss that forgives
  descriptions with more errors.
* Each was trained **3 times with different random seeds**; numbers are the average of the three.

| Description given to the search | Untrained CLIP | Baseline | Robust (ours) |
|---|---|---|---|
| Correct description | 14.2 | **59.4** | 57.2 |
| 3 wrong details | 7.1 | 25.4 | **30.6** |
| 3 details left out | 8.7 | 27.3 | **30.9** |
| 3 vague details | 11.9 | 46.8 | 47.2 |
| Severe mix of mistakes | 8.4 | 29.1 | **33.3** |

**What this means:**
* Training works: the baseline reaches **59.4%**, matching the ~60% published for this dataset.
* Witness mistakes hurt a lot: 3 wrong details cut the baseline from 59% to 25%.
* **Our robust model keeps more of its accuracy under every kind of mistake** (all 12 test sets), up to
  **+5 points** with 3 wrong details – but it is **2 points worse on correct descriptions** and less
  consistent between runs. Fixing that is the first task of Phase 3.
* The demo finds the top 10 matches in about **10 milliseconds** per search.

### 5. Hindi and Kannada (done)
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
* **Search scores:** translated Hindi queries reach 52.8% and Kannada 49.8% (English: 59.4%). Without
  translation every model scores about 1% – CLIP cannot read Indian scripts at all.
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
| AC1 | Baseline trained and evaluated (near published ~60%) | ✅ 59.4% |
| AC2 | Frozen, reproducible witness-mistake test sets | ✅ |
| AC3 | Measure how much mistakes hurt the baseline | ✅ 59.4 → 25.4 |
| AC4 | Robust model holds up better, without losing on correct descriptions | ◐ in Phase 1 (−2.2 on correct); ✅ met in Phase 3 by the averaged model |
| AC5 | Hindi / Kannada queries work through the pipeline | ✅ |
| AC6 | Demo answers a query fast on the real gallery | ✅ 10 ms |
| AC7 | Anyone can reproduce it from a fresh download | ✅ |

---

## Phase 3 – the full model — ✅ steps 1 and 2 done

**Step 1 goal:** make the robust model as good as the baseline on *correct* descriptions while keeping its
advantage on mistaken ones (the one Phase 1 requirement only partly met).

**Try 1 – "clean anchor" (3 new training runs):** the robust model also learns from the original, correct
description of every photo. Result: much more consistent between runs, but still 1.8 points behind on
correct descriptions. Useful finding, not the fix.

**Try 2 – average the two models (no extra training):** take the baseline and the robust model and average
their internal weights 50/50. The result is one model, same size and speed, that is **better than the
baseline on everything**:

| Description | Baseline | Averaged model |
|---|---|---|
| Correct | 59.4 | **61.5** |
| 3 wrong details | 25.4 | **29.5** |
| 3 details left out | 27.3 | **31.8** |
| Severe mix of mistakes | 29.1 | **33.3** |
| Hindi / Kannada (translated) | 52.8 / 49.8 | **55.5 / 53.0** |

**Honest check:** averaging two *baseline* models (no robust training) also helps – it is even slightly
better on correct descriptions (62.8) – but it is clearly worse on mistaken ones (26.6 with 3 wrong details).
So: averaging gives the general boost, and our robust training adds the extra tolerance of witness
mistakes. Both facts go into the paper.

**Step 2 – reading Hindi and Kannada directly.** Before, a Hindi or Kannada description was first
machine-translated to English, which loses clothing words (*kurta* → *robe*). We taught an Indian-language
model from Google (MuRIL) to turn a Hindi, Kannada or Roman-letter description into the same "meaning
vector" our English model makes for the English description. It learned from 37,000 training descriptions
that we machine-translated (never the test ones). It takes about 70 milliseconds instead of ~3 seconds of
translation, and it finds the right person first more often:

| Description in | Translate to English, then search | **Read directly (ours)** |
|---|---|---|
| Hindi | 55.6 | **62.4** |
| Kannada | 53.1 | **58.4** |
| Hindi in English letters | 55.7 | **61.6** |
| Kannada in English letters | 52.1 | **56.4** |

Hindi now works almost as well as English (61.6). One training run only; the test descriptions are machine
translations, so real witness statements in Hindi/Kannada are the true test (needs Phase 2 data).

## Presentation kit (for the Friday demo)

* **Project website** (`website/index.html`, works offline, fonts bundled): the DRISHTI story in seven chapters,
  a live-search animation built from the final model's real results, the witness-mistake and Hindi/Kannada
  examples, the results bars and the honest control. `scripts/export_site_data.py` regenerates its data.
* **Live demo** (`demo/drishti_demo.py`): ours vs baseline side by side, random test examples, simulated
  witness mistakes, five language modes. Tested on 9 December: every language × mistake mode works; search
  takes tens of milliseconds, the baseline's translation ~2.5–3 s.
* **One double-click** (`start_demo.bat`) opens the website and starts the demo; `docs/DEMO_SCRIPT.md` is the
  6-minute script with numbers and fallbacks.

## What comes next

**Phase 2 – Indic-PEDES, our own Indian dataset** (needs real-world work):
cameras at 4–6 spots on ethnic / festival days with volunteers' consent, then cropping each person out of
the video, blurring faces, labelling clothing and colours (two people label each image), and collecting real
Hindi / Kannada descriptions from native speakers. The software for this (person cropping, face blurring,
labelling setup) is the next thing built; the recording itself needs you, ethics approval and volunteers.

**Phase 3 – remaining steps (future work):** an image encoder adapted to Indian clothing (IndoFashion
dataset) and a clothing-attribute matching part.

**Later phases:** video (4), paper-quality experiments and comparisons (5), writing and submission (6).

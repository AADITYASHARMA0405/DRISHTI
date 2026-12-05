# Indic-PEDES – how to collect the dataset (Phase 2)

A step-by-step guide in plain English. The software for steps 4–7 is ready and tested; steps 1–3 need you.

**Goal:** about **300–500 volunteers**, each filmed by **at least 2 different cameras**, mostly in Indian
clothing (saree, kurta, salwar kameez, dhoti, dupatta …), with descriptions in English, Hindi and Kannada.
For comparison, RSTPReid has 4,101 people; a few hundred well-labelled Indian people is already a new,
publishable test set.

---

## 1. Before anything is recorded – permissions (must be done first)
* **Institutional ethics approval** from RVCE (ask the faculty guide which committee). Recording people
  without it can make the whole dataset unusable for a paper.
* **Written consent from every volunteer** – what is recorded, that faces are blurred before release, that
  the data is for research only, and that they may withdraw later. Keep the signed forms.
* Only adults, only volunteers. Never film the general public who have not signed.
* **Camera permission** from the venue (college, event organisers).

## 2. Plan the recording day
* Best days: ethnic day, festival days (Diwali, Ugadi, Onam, Dasara events), cultural fests – many people
  in Indian clothing at once.
* **4–6 cameras** (phones on tripods are fine) at different spots a person naturally walks past
  (gate, corridor, staircase, canteen). Different angles and lighting make the task realistic.
* Camera settings: 1080p, 25–30 fps, landscape, fixed on a tripod at roughly CCTV height (2–3 m),
  pointing slightly down, people should appear **at least 150 pixels tall**.
* Note each camera's name and position (cam1 = main gate, …).

## 3. Registration desk (for matching people across cameras)
* Each volunteer gets a **registration number** and one **full-body reference photo** at the desk
  (front view, as dressed that day).
* **No visible numbers or badges** on the volunteer while filming – the model must not be able to
  "read the answer" off a badge.
* Ask each volunteer to walk the route past all cameras (once or twice).

## 4. Cut the videos into person images (software ready)
```
python scripts/extract_persons.py --videos raw_videos/cam1_*.mp4 --out datasets/indic_pedes/crops --camera cam1
```
* Finds every person, follows them through the video, and saves 4 images per person.
* **Faces are pixelated automatically** – for everyone in the picture, not just the main person.
* Runs on the CPU so it does not disturb training; add `--device cuda` when the GPU is free (much faster).
* `--keep-raw` also keeps unblurred images in a separate `raw/` folder: internal use only, never shared.

## 5. Labelling in Label Studio (software ready)
1. Install Label Studio (`pip install label-studio`, then `label-studio start`).
2. Create a project → *Settings → Labeling Interface → Code* → paste
   [`annotation/label_studio_config.xml`](../annotation/label_studio_config.xml).
3. Import the blurred images.
4. For each image the annotator:
   * enters the **volunteer ID** (by comparing with the registration photos),
   * picks the clothing, colours, footwear, carried items, etc. (one choice each; "unknown" if not visible),
   * writes short **witness-style descriptions** – in English, and where possible Hindi and Kannada
     (in the script, or in Roman letters as people type on phones).
* **Two people label every image independently** (the plan asks for this so we can prove label quality).
* The attribute list lives in [`drishti/collect/taxonomy.yaml`](../drishti/collect/taxonomy.yaml); change it
  there and regenerate the config with `python scripts/make_label_config.py`.

**Description tips for annotators:** describe like a witness would – what you notice first, in everyday
words. Two to three sentences. Do not mention the face.

## 6. Build the dataset file and check label quality (software ready)
Export from Label Studio as JSON, then:
```
python scripts/build_indic_pedes.py --export export.json --out datasets/indic_pedes
```
* Writes `data_captions.json` in the same format as RSTPReid, so the existing training and evaluation code
  can use it directly.
* Splits by **person** (30% of volunteers kept only for testing), so no one is in both training and test.
* Writes `agreement.json`: **Cohen's kappa** per attribute – how much the two annotators agree beyond luck.
  1.0 = perfect, 0 = chance. The target is **≥ 0.6** for every attribute; the script lists attributes
  below that, which means the guidelines for them need to be clearer.

## 7. Release (later)
* Only blurred images, gated access (users must agree to non-commercial research use), with a dataset card
  describing how it was collected and its limits (one city, mostly students, specific days).

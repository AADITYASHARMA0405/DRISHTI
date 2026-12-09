# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Stack

Project website: static HTML/CSS/JS in `website/` (no build step, works offline on the demo laptop). Live demo: Gradio app `demo/drishti_demo.py` at http://127.0.0.1:7860.

## Users

Primary: examiners at the RVCE AI253IA (ANN and Deep Learning) project evaluation, watching on the presenter's laptop or a projector. They judge the idea, the method, the honesty of the results, and the live demo within a few minutes.

## Product Purpose

DRISHTI ranks CCTV person images from a witness's spoken-style description, so police can search footage for a suspect or missing person by words. It is a shortlist for human review, never an identification.

## Positioning

Two things standard text-to-person search ignores: witnesses make mistakes (omit, blur, or get details wrong), and Indian witnesses describe people in Hindi or Kannada, often typed in Roman letters. DRISHTI is trained on simulated witness mistakes and reads Hindi/Kannada directly with a distilled MuRIL encoder instead of translating.

## Operating Context

Shown on the presenter's laptop before and during the live demo. The site's main action opens the local Gradio demo. Runs offline.

## Capabilities and Constraints

- Dataset: RSTPReid (1,000 test images, 2,000 test descriptions; test people never seen in training).
- Model: CLIP ViT-B/16 fine-tuned; averaged baseline + robust weights (WiSE-FT style).
- Faces are never used; matching is on clothing and appearance.
- Not done (future work): own Indic-PEDES dataset (tools ready, recording needs ethics approval), video search, IndoFashion adaptation, attribute head.

## Evidence on Hand

Rank-1 (top result correct), RSTPReid test, mean of 3 seeds unless noted:
- Correct descriptions: baseline 59.4, DRISHTI 61.5 (published ~60).
- 3 wrong details: 25.4 vs 29.5. 3 details left out: 27.3 vs 31.8. Severe mix: 29.1 vs 33.3.
- Hindi / Kannada, one seed: translate-then-search 55.6 / 53.1; DRISHTI reads directly 62.4 / 58.4. Romanized 55.7 / 52.1 vs 61.6 / 56.4.
- Search ~10 ms over 1,000 images; reading Hindi/Kannada ~70 ms vs ~5 s for machine translation.
- Honest control: averaging two baseline models also lifts clean accuracy (62.8) but is worse on mistakes (26.6).
- Gallery images: `datasets/RSTPReid/imgs/`. No testimonials, users, or deployments exist; do not invent any.

## Product Principles

1. A shortlist for humans, never an automatic identification.
2. Report results honestly, including controls and caveats.
3. Built for Indian witnesses: their languages and their mistakes.
4. Privacy first: no faces.

## Accessibility & Inclusion

Must respect prefers-reduced-motion; readable on a projector (high contrast, large type).

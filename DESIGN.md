# DRISHTI design system (project website)

Source of truth: `website/style.css`. Style pinned by the user: master_prompt.md "Dark Cinematic".

## World
Night-shift CCTV search in black and cream. Warm near-black surfaces, real pedestrian crops from the RSTPReid
gallery as the only imagery, blurred and desaturated until they match; cream marks a match and the one primary
action. The only other hue is a muted red for a witness's wrong words.

Mark: an almond eye whose cream iris holds a standing person (sight that finds people); favicon = same mark on black.

## Tokens
| Token | Value | Use |
|---|---|---|
| `--bg` / `--bg-2` / `--bg-3` | #0b0a09 / #171512 / #100f0d | page, raised, mid-page |
| `--ink` / `--cream` | #f6efe2 / #e6dccb | headings / body text |
| `--muted` / `--dim` | #b5aa98 / #8d8474 | secondary text / captions |
| `--accent` | #efe4cf | match frames, rank chips, primary button (black text `--on-accent`) |
| `--accent-deep` | #d9c8a6 | italic accent word |
| `--line` / `--line-2` | cream 10% / 18% | hairlines, panel borders |
| Danger ink (diff only) | #ffb4a8 on rgba(255,120,110,.12) | a witness's wrong word |

## Type
Playfair Display (headings 400, one italic sand-cream accent word per heading), Inter 300/400/500 (body, UI),
Noto Sans Devanagari for Hindi. Fluid sizes with `clamp()`; display max ~5.4rem; tracking -0.02 to -0.025em.
Numbers in ranks, tables and bars use tabular numerals.

## Components
- Glass pill nav (blur 20px), solid black after 40px scroll; active section highlighted.
- Buttons: cream pill with black text (primary, the only filled control), translucent ghost pill; press = scale(.97).
- Tile: 2:5 pedestrian crop, 8px radius; states blurred → ranked (sharper, rank chip) → hit (sharp, cream outline + cream chip) → gone (dim).
- Segmented switch with a sliding cream thumb (arrow-key navigable).
- Strip: a row of 12 (6 on phones) ranked tiles with a "Right person at #n" readout.
- Bars: dark taupe standard vs cream DRISHTI, grow on first view.
- FAQ: `<details>` with grid-rows height animation; works without JS.
- Dashed cream aside for the honest-control note.

## Motion
One easing, `cubic-bezier(.2,.8,.2,1)`. Signature: the hero search (typing witness sentence, FLIP re-ranking of
24 real tiles, matches coming into focus). Elsewhere: blur-to-focus reveal once per block, staggered steps,
bar growth. Under `prefers-reduced-motion` the hero shows its final ranked state and nothing animates.

## Layout
Max width 1180px, side padding clamp(20px, 5vw, 56px), sections ~14vh vertical. Hero 5/12 copy + 7/12 scene,
stacking below 1080px; three-step panel and result paths stack below 810px.

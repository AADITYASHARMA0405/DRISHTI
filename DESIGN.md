# DRISHTI design system (project website)

Source of truth: `website/style.css`. Style pinned by the user: master_prompt.md "Dark Cinematic".

## World
Night-shift CCTV search. Deep navy surfaces, real pedestrian crops from the RSTPReid gallery as the only imagery,
blurred and desaturated until they match; emerald marks a match and the one primary action. Nothing else is green.

## Tokens
| Token | Value | Use |
|---|---|---|
| `--bg` / `--bg-2` / `--bg-3` | #0a1628 / #1a2d4a / #10203a | page, raised, mid-page |
| `--cream` | #e8e0d4 | body text |
| `--muted` / `--dim` | #b9c2cf / #8a97a8 | secondary text / captions |
| `--accent` | #4ecb71 | match frames, ranks, italic accent word, primary button |
| `--line` / `--line-2` | white 10% / 18% | hairlines, panel borders |
| Danger ink (diff only) | #ffb4a8 on rgba(255,120,110,.12) | a witness's wrong word |

## Type
Playfair Display (headings 400, one italic emerald accent word per heading), Inter 300/400/500 (body, UI),
Noto Sans Devanagari for Hindi. Fluid sizes with `clamp()`; display max ~5.4rem; tracking -0.02 to -0.025em.
Numbers in ranks, tables and bars use tabular numerals.

## Components
- Glass pill nav (blur 20px), solid navy after 40px scroll; active section highlighted.
- Buttons: emerald pill (primary, the only filled control), translucent ghost pill; press = scale(.97).
- Tile: 2:5 pedestrian crop, 8px radius; states blurred → ranked (sharper, rank chip) → hit (sharp, emerald outline + chip) → gone (dim).
- Segmented switch with a sliding emerald thumb (arrow-key navigable).
- Strip: a row of 12 (6 on phones) ranked tiles with a "Right person at #n" readout.
- Bars: grey standard vs emerald DRISHTI, grow on first view.
- FAQ: `<details>` with grid-rows height animation; works without JS.
- Dashed emerald aside for the honest-control note.

## Motion
One easing, `cubic-bezier(.2,.8,.2,1)`. Signature: the hero search (typing witness sentence, FLIP re-ranking of
24 real tiles, matches coming into focus). Elsewhere: blur-to-focus reveal once per block, staggered steps,
bar growth. Under `prefers-reduced-motion` the hero shows its final ranked state and nothing animates.

## Layout
Max width 1180px, side padding clamp(20px, 5vw, 56px), sections ~14vh vertical. Hero 5/12 copy + 7/12 scene,
stacking below 1080px; three-step panel and result paths stack below 810px.

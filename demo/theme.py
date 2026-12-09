"""Black-and-cream look for the Gradio demo, matching the project website (website/style.css, DESIGN.md).

Fonts are inlined from website/fonts so the demo looks the same offline.
"""
from __future__ import annotations

import base64
from pathlib import Path

from PIL import Image, ImageOps

FONTS = Path(__file__).resolve().parents[1] / "website" / "fonts"
BG, RAISED, INK, CREAM, MUTED, DIM, ACCENT = "#0b0a09", "#171512", "#f6efe2", "#e6dccb", "#b5aa98", "#8d8474", "#efe4cf"
LINE, LINE2 = "rgba(239,228,207,.12)", "rgba(239,228,207,.22)"

MARK = ('<svg viewBox="0 0 32 32" width="30" height="30" aria-hidden="true">'
        f'<path d="M2.6 16C6.1 9.6 10.7 6.6 16 6.6s9.9 3 13.4 9.4c-3.5 6.4-8.1 9.4-13.4 9.4S6.1 22.4 2.6 16Z" '
        f'fill="none" stroke="{ACCENT}" stroke-width="1.9" stroke-linejoin="round"/>'
        f'<circle cx="16" cy="16" r="6.4" fill="{ACCENT}"/><circle cx="16" cy="13.3" r="1.55" fill="{BG}"/>'
        f'<path d="M13.3 20.6v-1.4a2.7 2.7 0 0 1 5.4 0v1.4a5.2 5.2 0 0 1-5.4 0Z" fill="{BG}"/></svg>')

HEADER = f"""
<div class="dh">
  <div class="dh__brand">{MARK}<span>DRISHTI</span></div>
  <h1>Search by what the witness <em>remembers.</em></h1>
  <p>Describe the person in English, Hindi or Kannada. DRISHTI (top row) and a standard model (bottom row) rank
  the same 1,000 camera images. Results are a shortlist for human review, never an identification. Faces are never used.</p>
  <p class="dh__note">The 1,000 images are RSTPReid test footage: winter streets, mostly coats and jackets. A kurta or saree is
  not in this set, so you get the closest match (e.g. a long red coat). Indian clothing comes with our own dataset, Indic-PEDES.</p>
</div>
"""


def _font(file: str, family: str, style: str, weight: str) -> str:
    p = FONTS / file
    if not p.exists():
        return ""
    b64 = base64.b64encode(p.read_bytes()).decode()
    return (f"@font-face{{font-family:'{family}';font-style:{style};font-weight:{weight};font-display:swap;"
            f"src:url(data:font/woff2;base64,{b64}) format('woff2');}}\n")


def css() -> str:
    fonts = (_font("PlayfairDisplay-normal-latin-8.woff2", "Playfair Display", "normal", "400 900")
             + _font("PlayfairDisplay-italic-latin-6.woff2", "Playfair Display", "italic", "400 900")
             + _font("Inter-normal-latin-1.woff2", "Inter", "normal", "100 900"))
    return fonts + f"""
:root, .dark {{ color-scheme: dark; }}
body, gradio-app, .gradio-container {{ background: {BG} !important; }}
.gradio-container {{ max-width: 1240px !important; margin: 0 auto !important; padding: 28px 28px 48px !important; }}
::selection {{ background: {ACCENT}; color: {BG}; }}
footer {{ opacity: .35; }}
.dh {{ padding: 6px 2px 18px; }}
.dh__brand {{ display: flex; align-items: center; gap: 10px; font: 700 1.15rem/1 'Playfair Display', Georgia, serif;
  letter-spacing: .08em; color: {INK}; margin-bottom: 22px; }}
.dh h1 {{ font: 400 clamp(2rem, 3.4vw, 2.9rem)/1.08 'Playfair Display', Georgia, serif !important; letter-spacing: -.02em;
  color: {INK} !important; margin: 0 0 12px !important; }}
.dh h1 em {{ font-style: italic; color: #d9c8a6; }}
.dh p {{ color: {MUTED} !important; max-width: 78ch; margin: 0 !important; font-size: .98rem; line-height: 1.6; }}
.dh__note {{ margin-top: 10px !important; font-size: .86rem !important; color: #8d8474 !important; }}
.info {{ border: 1px solid {LINE}; border-radius: 14px; padding: 14px 18px !important; background: {RAISED}; }}
.info p {{ margin: 3px 0 !important; color: {CREAM} !important; line-height: 1.55; }}
.info strong {{ color: {INK} !important; }}
.info:empty, .info .prose:empty {{ display: none; }}
button.primary, .primary {{ font-weight: 600 !important; letter-spacing: .01em; }}
button.lg {{ border-radius: 999px !important; }}
.results .grid-wrap, .results .grid-wrap.fixed-height {{ height: auto !important; max-height: none !important;
  min-height: 0 !important; overflow: visible !important; }}
.results .gallery-container {{ height: auto !important; }}
.results .grid-container {{ grid-auto-rows: auto !important; }}
.results .gallery-item {{ height: auto !important; }}
.results .thumbnail-item {{ aspect-ratio: 2 / 5 !important; height: auto !important; width: 100% !important;
  background: {BG} !important; border-radius: 8px !important; }}
.results .thumbnail-item img {{ object-fit: contain !important; }}
.results .caption-label {{ font: 600 .72rem/1.2 Inter, sans-serif !important; color: {INK} !important;
  background: rgba(11,10,9,.82) !important; border-radius: 5px !important; white-space: nowrap; }}
"""


def theme():
    import gradio as gr

    t = gr.themes.Base(primary_hue=gr.themes.colors.stone, neutral_hue=gr.themes.colors.stone, radius_size="lg",
                       font=["Inter", "Segoe UI", "system-ui", "sans-serif"])
    v = dict(
        body_background_fill=BG, background_fill_primary=RAISED, background_fill_secondary=BG,
        block_background_fill=RAISED, block_border_color=LINE, border_color_primary=LINE, panel_background_fill=RAISED,
        body_text_color=CREAM, body_text_color_subdued=MUTED, block_title_text_color=MUTED,
        block_label_text_color=MUTED, block_label_background_fill=RAISED, block_info_text_color=DIM,
        input_background_fill=BG, input_border_color=LINE2, input_border_color_focus=ACCENT,
        input_placeholder_color=DIM,
        button_primary_background_fill=ACCENT, button_primary_background_fill_hover="#fbf4e6",
        button_primary_text_color=BG, button_primary_border_color=ACCENT,
        button_secondary_background_fill="transparent", button_secondary_background_fill_hover="rgba(239,228,207,.08)",
        button_secondary_text_color=INK, button_secondary_border_color=LINE2,
        slider_color=ACCENT, color_accent=ACCENT, color_accent_soft="rgba(239,228,207,.12)",
        checkbox_background_color=BG, checkbox_background_color_selected=ACCENT,
        checkbox_border_color=LINE2, checkbox_border_color_selected=ACCENT,
        checkbox_label_background_fill=BG, checkbox_label_background_fill_hover="rgba(239,228,207,.06)",
        checkbox_label_background_fill_selected=ACCENT, checkbox_label_text_color=CREAM,
        checkbox_label_text_color_selected=BG, checkbox_label_border_color=LINE2,
        checkbox_label_border_color_selected=ACCENT,
        link_text_color=ACCENT, link_text_color_hover=INK, link_text_color_visited=ACCENT,
        table_border_color=LINE, shadow_drop="none", block_shadow="none",
    )
    import inspect

    ok = set(inspect.signature(t.set).parameters)
    return t.set(**v, **{k + "_dark": val for k, val in v.items() if k + "_dark" in ok})


def card(path, hit: bool, w: int = 128, h: int = 320) -> Image.Image:
    """Whole person (no cropping) on a fixed-size card; the correct person gets a cream frame."""
    im = (path if isinstance(path, Image.Image) else Image.open(path)).convert("RGB")
    im = ImageOps.contain(im, (w - 12, h - 12))
    out = Image.new("RGB", (w, h), (239, 228, 207) if hit else (23, 21, 18))
    inner = Image.new("RGB", (w - 8, h - 8), (11, 10, 9))
    inner.paste(im, ((w - 8 - im.width) // 2, (h - 8 - im.height) // 2))
    out.paste(inner, (4, 4))
    return out

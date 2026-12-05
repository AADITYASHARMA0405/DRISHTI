"""Write the Label Studio labelling interface for Indic-PEDES from drishti/collect/taxonomy.yaml.

    python scripts/make_label_config.py --out annotation/label_studio_config.xml

In Label Studio: create a project -> Settings -> Labeling Interface -> Code -> paste the file. Import the
crops' tracks.json (one task per image, field "image"). Each image gets one choice per attribute plus free-text
witness descriptions in English, Hindi and Kannada (native script or Roman letters).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from xml.sax.saxutils import quoteattr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from drishti.collect import load_taxonomy  # noqa: E402

LANG_NAMES = {"en": "English", "hi": "Hindi (Devanagari)", "hi_rom": "Hindi (Roman letters)",
              "kn": "Kannada (Kannada script)", "kn_rom": "Kannada (Roman letters)"}


def build(taxonomy: dict, languages: list[str]) -> str:
    lines = ["<View>", '  <Image name="image" value="$image" zoom="true"/>',
             '  <Header value="Volunteer ID (match the person to the registration photos; same person = same ID on every camera)"/>',
             '  <Number name="person_id" toName="image" min="1" required="true"/>',
             '  <View style="display:grid; grid-template-columns:1fr 1fr; gap:8px">']
    for attr, choices in taxonomy.items():
        lines.append(f'    <View><Header value={quoteattr(attr.replace("_", " "))}/>')
        lines.append(f'      <Choices name={quoteattr(attr)} toName="image" choice="single" required="true" layout="inline">')
        lines += [f"        <Choice value={quoteattr(c)}/>" for c in choices]
        lines += ["      </Choices></View>"]
    lines.append("  </View>")
    for lang in languages:
        lines.append(f'  <Header value={quoteattr("Description – " + LANG_NAMES.get(lang, lang))}/>')
        lines.append(f'  <TextArea name={quoteattr("desc_" + lang)} toName="image" rows="2" maxSubmissions="1"/>')
    lines.append("</View>")
    return "\n".join(lines) + "\n"


def main(argv=None) -> None:
    import yaml
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="annotation/label_studio_config.xml")
    a = ap.parse_args(argv)
    tax_file = Path(__file__).resolve().parents[1] / "drishti" / "collect" / "taxonomy.yaml"
    langs = yaml.safe_load(tax_file.read_text(encoding="utf-8"))["description_languages"]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(build(load_taxonomy(), langs), encoding="utf-8")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()

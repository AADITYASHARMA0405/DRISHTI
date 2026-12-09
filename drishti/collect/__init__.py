"""Phase 2 (Indic-PEDES) data-collection tools: person tracking, head blurring, annotator agreement."""
from .agreement import cohens_kappa, kappa_per_attribute
from .privacy import blur_heads, head_box
from .tracking import IoUTracker, iou

__all__ = ["IoUTracker", "blur_heads", "cohens_kappa", "head_box", "iou", "kappa_per_attribute",
           "load_taxonomy"]


def load_taxonomy(path: str | None = None) -> dict:
    """Return {attribute: [choices]} with the shared colour list expanded."""
    from pathlib import Path

    import yaml
    raw = yaml.safe_load(Path(path or Path(__file__).with_name("taxonomy.yaml")).read_text(encoding="utf-8"))
    return {k: (raw["colours"] if v == "colours" else v) + ["unknown"] for k, v in raw["attributes"].items()}

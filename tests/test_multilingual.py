"""Phase 3 multilingual distillation: loss, training pairs, and the no-test-leak rule for translation."""
import pytest
import torch
import torch.nn.functional as F

from drishti.models.multilingual import distill_loss
from scripts.translate_train_captions import main as translate_main, pairs
from train_multilingual import build_examples, val_queries


def test_distill_loss_is_lowest_when_student_matches_teacher():
    t = F.normalize(torch.randn(8, 16, generator=torch.Generator().manual_seed(0)), dim=-1)
    same, p = distill_loss(t, t)
    shuffled, _ = distill_loss(t[torch.randperm(8, generator=torch.Generator().manual_seed(1))], t)
    assert p["cos"] == pytest.approx(0.0, abs=1e-6) and same < shuffled


def test_pairs_alternate_languages_and_skip_other_splits():
    recs = [{"split": "train", "id": 1, "captions": ["a", "b"]}, {"split": "test", "id": 2, "captions": ["c", "d"]}]
    got = pairs(recs, ["train"])
    assert [(g["en"], g["lang"]) for g in got] == [("a", "hi"), ("b", "kn")]


def test_translation_refuses_test_captions():
    with pytest.raises(SystemExit):
        translate_main(["--splits", "train", "test"])


def test_every_language_form_targets_the_english_caption():
    items = [{"split": "train", "pid": 1, "en": "red saree", "text": "लाल साड़ी", "rom": "lAla sADI"},
             {"split": "val", "pid": 2, "en": "blue kurta", "text": "ನೀಲಿ ಕುರ್ತಾ", "rom": "nIli kurtA"}]
    assert build_examples(items, "train") == [("red saree", "red saree"), ("लाल साड़ी", "red saree"),
                                              ("lAla sADI", "red saree")]
    assert val_queries(items) == [{"text": "ನೀಲಿ ಕುರ್ತಾ", "pid": 2}, {"text": "nIli kurtA", "pid": 2}]

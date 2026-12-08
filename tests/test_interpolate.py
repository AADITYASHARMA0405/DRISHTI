"""Weight interpolation between two checkpoints (scripts/interpolate_weights.py)."""
import pytest
import torch

from scripts.interpolate_weights import interpolate, main


def test_interpolate_mixes_float_weights_and_keeps_integer_buffers():
    a = {"w": torch.zeros(3), "n": torch.tensor([7])}
    b = {"w": torch.ones(3) * 4, "n": torch.tensor([9])}
    out = interpolate(a, b, 0.25)
    assert torch.allclose(out["w"], torch.ones(3)) and out["n"].item() == 7
    assert torch.equal(interpolate(a, b, 0.0)["w"], a["w"]) and torch.equal(interpolate(a, b, 1.0)["w"], b["w"])
    with pytest.raises(ValueError):
        interpolate(a, {"w": b["w"]}, 0.5)


def test_main_writes_a_loadable_checkpoint(tmp_path):
    for name, v in (("a", 0.0), ("b", 2.0)):
        torch.save({"state_dict": {"w": torch.full((2,), v)}, "cfg": {"name": name}}, tmp_path / f"{name}.pt")
    main(["--a", str(tmp_path / "a.pt"), "--b", str(tmp_path / "b.pt"), "--alpha", "0.5", "--out", str(tmp_path / "o.pt")])
    ck = torch.load(tmp_path / "o.pt", weights_only=False)
    assert torch.allclose(ck["state_dict"]["w"], torch.ones(2)) and ck["interpolated"]["alpha"] == 0.5

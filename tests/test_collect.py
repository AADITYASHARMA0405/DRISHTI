"""Phase 2 data-collection tools: tracking, face pixelation, annotator agreement, label config, extraction."""
import json
import xml.etree.ElementTree as ET

import cv2
import numpy as np
import pytest

from drishti.collect import IoUTracker, blur_heads, cohens_kappa, head_box, iou, kappa_per_attribute, load_taxonomy


def test_iou():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    assert iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(50 / 150)


def test_tracker_keeps_ids_for_moving_people_and_starts_new_ones():
    t = IoUTracker(min_iou=0.3, max_age=2)
    a, b = t.update([(0, 0, 10, 20), (100, 0, 110, 20)])
    assert t.update([(1, 0, 11, 20), (101, 0, 111, 20)]) == [a, b]
    assert t.update([(102, 0, 112, 20)]) == [b]                  # person a not seen this frame
    c = t.update([(300, 0, 310, 20)])[0]
    assert c not in (a, b)


def test_tracker_forgets_old_tracks():
    t = IoUTracker(max_age=1)
    a = t.update([(0, 0, 10, 20)])[0]
    t.update([]); t.update([])
    assert t.update([(0, 0, 10, 20)])[0] != a


def _kp(head_xy, shoulders=None, score=5.0):
    kp = np.zeros((17, 3))
    for i, (x, y) in enumerate(head_xy):
        kp[i] = (x, y, score)
    if shoulders:
        kp[5] = (*shoulders[0], score); kp[6] = (*shoulders[1], score)
    return kp


def test_head_box_uses_keypoints_and_falls_back_to_top_of_box():
    kp = _kp([(50, 30), (45, 25), (55, 25), (40, 28), (60, 28)], shoulders=[(30, 60), (70, 60)])
    x1, y1, x2, y2 = head_box((20, 10, 80, 210), kp)
    assert x1 < 40 and x2 > 60 and y1 < 25 and y2 > 30          # covers every head keypoint
    fx1, fy1, fx2, fy2 = head_box((20, 10, 80, 210), None)
    assert fy1 == 10 and fy2 == pytest.approx(10 + 0.22 * 200)


def test_blur_heads_hides_the_face_and_leaves_the_rest():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (240, 120, 3), dtype=np.uint8)
    out = blur_heads(img, [(20, 10, 100, 230)], block=8)
    hx1, hy1, hx2, hy2 = (int(v) for v in head_box((20, 10, 100, 230)))
    face = out[hy1:hy1 + 8, hx1:hx1 + 8]
    assert (face == face[0, 0]).all()                             # one flat block: detail is gone
    assert np.array_equal(out[150:, :], img[150:, :])             # body untouched
    assert not np.array_equal(img, out) and img is not out


def test_cohens_kappa_known_values():
    assert cohens_kappa(list("aabb"), list("aabb")) == 1.0
    # Textbook example: 20 items, observed agreement 0.7, chance 0.5 -> kappa 0.4
    a = ["y"] * 10 + ["n"] * 10
    b = ["y"] * 7 + ["n"] * 3 + ["y"] * 3 + ["n"] * 7
    assert cohens_kappa(a, b) == pytest.approx(0.4)
    with pytest.raises(ValueError):
        cohens_kappa(["a"], [])


def test_kappa_per_attribute_skips_unknown_and_unshared_images():
    A = {1: {"upper_garment": "saree"}, 2: {"upper_garment": "kurta"}, 3: {"upper_garment": "unknown"}, 9: {}}
    B = {1: {"upper_garment": "saree"}, 2: {"upper_garment": "kurta"}, 3: {"upper_garment": "shirt"}}
    r = kappa_per_attribute(A, B, ["upper_garment", "footwear"])
    assert r == {"upper_garment": {"kappa": 1.0, "n": 2}}


def test_taxonomy_and_label_studio_config(tmp_path):
    from scripts.make_label_config import main
    tax = load_taxonomy()
    assert "saree" in tax["upper_garment"] and "navy" in tax["upper_colour"]
    assert all(v[-1] == "unknown" for v in tax.values())
    out = tmp_path / "cfg.xml"
    main(["--out", str(out)])
    root = ET.parse(out).getroot()                                 # valid XML
    names = {c.get("name") for c in root.iter("Choices")}
    assert names == set(tax)
    assert {t.get("name") for t in root.iter("TextArea")} >= {"desc_en", "desc_hi", "desc_kn_rom"}


def test_extract_persons_end_to_end_with_a_fake_detector(tmp_path, monkeypatch):
    import scripts.extract_persons as ep
    video = tmp_path / "cam1.avi"
    w = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 25, (320, 240))
    for f in range(40):
        frame = np.full((240, 320, 3), 40, np.uint8)
        x = 20 + 2 * f
        cv2.rectangle(frame, (x, 20), (x + 60, 220), (0, 0, 255), -1)
        w.write(frame)
    w.release()

    def fake_detect(model, rgb, device, min_score):
        f = fake_detect.calls; fake_detect.calls += 5
        x = 20 + 2 * f
        return (np.array([[x, 20, x + 60, 220]], float), np.array([0.99]),
                np.zeros((1, 17, 2)), np.zeros((1, 17)))
    fake_detect.calls = 0
    monkeypatch.setattr(ep, "load_detector", lambda device: None)
    monkeypatch.setattr(ep, "detect", fake_detect)

    out = tmp_path / "crops"
    ep.main(["--videos", str(video), "--out", str(out), "--per-track", "3"])
    recs = json.loads((out / "cam1" / "tracks.json").read_text(encoding="utf-8"))
    assert len(recs) == 3 and len({r["track"] for r in recs}) == 1  # one person, three crops
    for r in recs:
        crop = cv2.imread(str(out / r["file"]))
        assert crop.shape[0] == 200                                 # the person's full height
    assert not (out / "cam1" / "raw").exists()                      # raw crops only with --keep-raw


def _ls_task(tid, image, *annotators):
    anns = []
    for pid, garment, colour, desc in annotators:
        anns.append({"result": [
            {"from_name": "person_id", "type": "number", "value": {"number": pid}},
            {"from_name": "upper_garment", "type": "choices", "value": {"choices": [garment]}},
            {"from_name": "upper_colour", "type": "choices", "value": {"choices": [colour]}},
            {"from_name": "desc_en", "type": "textarea", "value": {"text": [desc]}},
            {"from_name": "desc_hi_rom", "type": "textarea", "value": {"text": ["laal saree"]}}]})
    return {"id": tid, "data": {"image": f"/data/local-files/?d={image}"}, "annotations": anns}


def test_build_indic_pedes_from_label_studio_export(tmp_path):
    from scripts.build_indic_pedes import main
    tasks = [_ls_task(i, f"crops/cam{i % 2}/blurred/t{i}.jpg",
                      (i // 2 + 1, "saree", "red", "a woman in a red saree"),
                      (i // 2 + 1, "saree" if i != 3 else "kurta", "red", "red saree, gold border"))
             for i in range(10)]                                   # 5 volunteers, 2 images each
    export = tmp_path / "export.json"
    export.write_text(json.dumps(tasks), encoding="utf-8")
    main(["--export", str(export), "--out", str(tmp_path / "ds"), "--test-frac", "0.4"])
    data = json.loads((tmp_path / "ds" / "data_captions.json").read_text(encoding="utf-8"))
    assert len(data) == 10 and data[0]["file_path"] == "crops/cam0/blurred/t0.jpg"
    assert data[0]["captions"] == ["a woman in a red saree", "red saree, gold border"]
    assert data[0]["captions_by_lang"]["hi_rom"] == ["laal saree", "laal saree"]
    assert data[3]["attributes"]["upper_garment"] == "saree"     # tie -> first annotator
    test_ids = {d["id"] for d in data if d["split"] == "test"}
    train_ids = {d["id"] for d in data if d["split"] == "train"}
    assert len(test_ids) == 2 and not test_ids & train_ids          # split by person, no overlap
    agr = json.loads((tmp_path / "ds" / "agreement.json").read_text(encoding="utf-8"))
    assert agr["upper_garment"]["n"] == 10 and agr["upper_garment"]["kappa"] < 1.0

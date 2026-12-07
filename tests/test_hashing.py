import sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from src import dataset, exact_duplicate as ED, perceptual_hash as PH


def _loop_reference(hashed, thr=10, agree=2):
    import imagehash
    tr = hashed[hashed.split == "train"].to_dict("records")
    out = set()
    for a in hashed[hashed.split != "train"].to_dict("records"):
        for b in tr:
            v = sum((imagehash.hex_to_hash(a[k]) - imagehash.hex_to_hash(b[k])) <= thr
                    for k in PH.HASH_KEYS)
            if v >= agree:
                out.add((a["image_id"], b["image_id"]))
    return out


def test_vectorised_matches_python_loop():
    d = Path(tempfile.mkdtemp())
    m = dataset.prepare_demo(d, n_train=80, n_val=15, n_test=20)
    h = PH.compute_perceptual_hashes(m, d / "images")
    cands, n = PH.find_perceptual_candidates(h, block=7)
    got = set(zip(cands.image_id_a, cands.image_id_b))
    assert got == _loop_reference(h)
    assert n == (len(m) - (m.split == "train").sum()) * (m.split == "train").sum()
    assert len(got) >= 4          # the exact natural leaks must be found


def test_popcount():
    x = np.array([0, 1, 3, 2**64 - 1], dtype=np.uint64)
    assert PH.popcount64(x).tolist() == [0, 1, 2, 64]


def test_pixel_hash_catches_reencoded_copy():
    from PIL import Image
    d = Path(tempfile.mkdtemp())
    m = dataset.prepare_demo(d, n_train=20, n_val=5, n_test=5, natural_leaks=0)
    src = m[m.split == "train"].iloc[0]
    im = Image.open(d / "images" / src.file_path)
    im.save(d / "images" / "test" / "copy.bmp")           # different container
    import pandas as pd
    extra = pd.DataFrame([dict(image_id="test_x", file_path="test/copy.bmp", split="test",
                               class_id=0, class_name="c", injected=False, source_id="")])
    m2 = pd.concat([m, extra], ignore_index=True)
    hashed, dup = ED.run(m2, d / "images")
    rel = dup[(dup.image_id_a == "test_x") | (dup.image_id_b == "test_x")]
    assert len(rel) == 1 and rel.iloc[0].relation == "exact_pixel_duplicate"

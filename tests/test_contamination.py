import hashlib
import pandas as pd
from src import contamination as C


def _digest(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()


def test_injection_is_non_destructive_and_label_consistent(demo_ds):
    d, m, img = demo_ds
    before = {r.image_id: _digest(img / r.file_path) for r in m.itertuples()}
    rows, gt = C.inject(m, img, 25, "test", seed=3)
    after = {r.image_id: _digest(img / r.file_path) for r in m.itertuples()}
    assert before == after                                   # v8 overwrote these files
    src_label = m.set_index("image_id").class_id
    assert (rows.class_id.to_numpy() == src_label[rows.source_id].to_numpy()).all()   # v8 kept the wrong label
    assert rows.injected.all() and len(gt) == len(rows) == 25
    assert set(gt.difficulty) <= {"exact", "easy", "medium", "hard"}


def test_exact_injections_are_byte_identical(demo_ds):
    d, m, img = demo_ds
    rows, gt = C.inject(m, img, 40, "val", seed=5, mix={"exact": 1, "easy": 0, "medium": 0, "hard": 0})
    for r, g in zip(rows.itertuples(), gt.itertuples()):
        src = m[m.image_id == g.train_id].iloc[0].file_path
        assert _digest(img / r.file_path) == _digest(img / src)


def test_sources_are_disjoint_when_excluded(demo_ds):
    d, m, img = demo_ds
    _, g1 = C.inject(m, img, 30, "val", seed=1, tag="a")
    _, g2 = C.inject(m, img, 30, "test", seed=2, tag="b", exclude_sources=set(g1.train_id))
    assert not set(g1.train_id) & set(g2.train_id)

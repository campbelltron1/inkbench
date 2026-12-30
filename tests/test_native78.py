"""Native 78 keV AUC uses the same score ordering as the float reference, including ties."""
from types import SimpleNamespace

import numpy as np
import pytest

from inkbench import metrics as M, refs, score


def test_nieuwlaar_subsamples_the_combined_selection_before_splitting_classes():
    rng = np.random.default_rng(18)
    q = rng.integers(0, 256, (73, 87), dtype=np.uint8)[:, ::-1]
    labels = rng.integers(0, 3, q.shape)
    ink, noink = labels == 2, labels == 1
    sel = ink | noink
    idx = np.random.default_rng(20260803).choice(sel.sum(), size=317, replace=False)
    y = ink[sel][idx]
    for scores in (q, q + rng.random(q.shape)):
        s = scores[sel][idx]
        assert M.auc_nieuwlaar(ink, noink, scores, max_n=317) == M.auc_rank(s[y], s[~y])
    assert np.isnan(M.auc_nieuwlaar(ink, np.zeros_like(ink), q))


@pytest.mark.parametrize("calibration", ["label_smoothing_0.5", "probability"])
def test_native78_uses_histograms_for_auc_and_controls(monkeypatch, calibration):
    rng = np.random.default_rng(19)
    q = rng.integers(0, 256, (137, 173), dtype=np.uint8)
    teacher = rng.integers(1, 256, q.shape, dtype=np.uint8)
    valid = rng.random(q.shape) > 0.1
    ink, noink, _, _ = M.native78_classes(teacher, valid)
    p = M.nieuwlaar_pred(q) if calibration == "label_smoothing_0.5" else q.astype(np.float32) / 255.0
    expected = M.auc_rank(p[ink], p[noink])
    controls = M.misregistration_auc(p, ink, noink, valid)
    assert all(np.isfinite(v) for v in controls.values())

    bench = SimpleNamespace(protocols=["auc78_exact"], segs=[SimpleNamespace(tag="sample")])
    ref = SimpleNamespace(valid_max=valid, teacher=lambda channel, route: teacher)
    monkeypatch.setattr(refs, "SegmentRefs", lambda path: ref)
    monkeypatch.setattr(score, "local_segment", lambda seg: None)
    monkeypatch.setattr(score, "_input", lambda bench, seg: None)
    monkeypatch.setattr(score, "_map", lambda inp, spec: q)
    monkeypatch.setattr(M, "auc_rank", lambda *args: pytest.fail("unexpected float sort"))
    result, blocks = score.score_native78(bench, SimpleNamespace(calibration=calibration))
    assert result["auc78_exact"]["per_segment"]["sample"] == expected
    assert result["auc78_exact"]["misreg_max"]["sample"] == controls["max"]
    assert blocks["auc78_exact"][0][1].stat() == expected

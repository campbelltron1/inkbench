"""Check all saved prediction settings before starting any workers."""
import json

import numpy as np
import pytest
import tifffile

from inkbench import predict
from inkbench.inputs import Input

tiling = pytest.importorskip("inksweep.tiling")


@pytest.fixture
def surface(tmp_path, monkeypatch):
    monkeypatch.setenv("INKBENCH_PREDS", str(tmp_path / "preds"))
    monkeypatch.setattr(predict, "fetch_checkpoint", lambda key: tmp_path / key)
    return Input("sample/segment", str(tmp_path), 8.0, "forward", ("forward", "reverse"))


def save(surface, reader, side, mode="exact"):
    spec, _ = predict.build_spec(reader)
    raw = predict._done(surface, reader.name, side)
    raw.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(raw, np.ones((8, 8), np.float32))
    marker = surface.pred_dir / "ink" / reader.name / ".done" / f"{side}_{tiling.depth_tag(predict.DEPTH)}.json"
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(json.dumps({"digest": predict._cfg(surface, mode).digest(spec)}))
    return raw


@pytest.mark.parametrize("missing", ["earlier reader", "earlier orientation", "raw TIFF"])
def test_incompatible_marker_stops_before_dispatch(surface, monkeypatch, missing):
    reader = predict.ReaderRef("v8in")
    readers = [reader]
    if missing == "earlier reader":
        readers.insert(0, predict.ReaderRef("readerv3"))
    if missing != "earlier orientation":
        save(surface, reader, "reading")
    raw = save(surface, reader, "blind", mode="fast")
    if missing == "raw TIFF":
        raw.unlink()

    monkeypatch.setattr(predict.mp, "get_context", lambda *_: pytest.fail("reached worker setup"))
    with pytest.raises(RuntimeError, match="blind_.*made with other settings"):
        predict.run([surface], readers, ["cpu"])


def test_matching_settings_resume_only_incomplete_inputs(surface, monkeypatch):
    reader = predict.ReaderRef("v8in")
    save(surface, reader, "reading")
    raw = save(surface, reader, "blind")

    class WorkerSetup(Exception):
        pass

    def dispatch(method):
        assert method == "spawn"
        raise WorkerSetup

    monkeypatch.setattr(predict.mp, "get_context", dispatch)
    assert predict.run([surface], [reader], ["cpu"]) == []
    raw.unlink()
    with pytest.raises(WorkerSetup):
        predict.run([surface], [reader], ["cpu"])

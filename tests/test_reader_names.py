import pytest

from inkbench import cli, inputs, predict


@pytest.mark.parametrize("readers", [
    ["readerv3", "readerv3=plugin.py"],
    ["custom=first.py", "custom=second.py"],
    ["readerv3", "readerv3"],
])
def test_duplicate_names_fail_before_build(monkeypatch, readers):
    built = []
    monkeypatch.setattr(predict, "build_spec", lambda ref: built.append(ref) or (None, []))
    with pytest.raises(ValueError, match="duplicate reader name"):
        predict.run([], [predict.ReaderRef.parse(r) for r in readers], ["cpu"])
    assert not built


def test_prediction_builds_distinct_readers(monkeypatch):
    built = []
    monkeypatch.setattr(predict, "build_spec", lambda ref: built.append(ref) or (None, []))
    readers = [predict.ReaderRef("readerv3"), predict.ReaderRef("custom", "plugin.py")]
    assert predict.run([], readers, ["cpu"]) == []
    assert built == readers


@pytest.mark.parametrize("command, option", [("predict", "--readers"), ("all", "--predict-readers")])
def test_predict_cli_rejects_duplicate_before_setup(monkeypatch, command, option):
    monkeypatch.setattr(cli, "cmd_fetch", lambda _: pytest.fail("unexpected data fetch"))
    monkeypatch.setattr(inputs, "inputs_for", lambda _: pytest.fail("unexpected input loading"))
    monkeypatch.setattr(predict, "devices", lambda _: pytest.fail("unexpected device setup"))
    with pytest.raises(SystemExit, match="duplicate reader name 'readerv3'"):
        cli.main([command, option, "readerv3", "--plugin", "readerv3=plugin.py"])

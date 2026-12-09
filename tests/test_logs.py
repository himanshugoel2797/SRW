from harness.exec import read_head, read_log, read_tail


def _mk(tmp_path):
    p = tmp_path / "a.log"
    p.write_text("\n".join(f"line{i}" for i in range(1, 21)))
    return p


def test_tail_and_head(tmp_path):
    p = _mk(tmp_path)
    assert read_tail(p, 3).splitlines() == ["line18", "line19", "line20"]
    assert read_head(p, 2).splitlines() == ["line1", "line2"]


def test_grep(tmp_path):
    p = _mk(tmp_path)
    assert read_log(p, grep="line1").splitlines() == ["line1", "line10", "line11", "line12", "line13", "line14", "line15", "line16", "line17", "line18", "line19"]


def test_missing(tmp_path):
    assert "missing" in read_log(tmp_path / "nope.log")

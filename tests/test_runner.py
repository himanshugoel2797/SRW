import sys

from harness.exec import run, run_shell


def test_full_log_captured_even_when_tail_is_bounded(tmp_path):
    res = run(
        [sys.executable, "-c", "print('x'*5000); print('FIRST'); print('LAST')"],
        log_dir=tmp_path,
        preview_lines=2,
    )
    assert res.exit_code == 0
    full = res.log_path.read_text()
    assert "FIRST" in full and "LAST" in full  # nothing lost
    assert "LAST" in res.tail  # tail keeps the end
    assert len(res.tail.splitlines()) <= 3


def test_exit_code_is_reported(tmp_path):
    res = run([sys.executable, "-c", "import sys; sys.exit(3)"], log_dir=tmp_path)
    assert res.exit_code == 3
    assert not res.ok


def test_timeout_is_reported(tmp_path):
    res = run([sys.executable, "-c", "import time; time.sleep(5)"], log_dir=tmp_path, timeout=0.5)
    assert res.timed_out and res.exit_code == 124


def test_missing_program(tmp_path):
    res = run(["definitely-not-a-program-xyz"], log_dir=tmp_path)
    assert res.exit_code == 127


def test_shell_reports_real_status(tmp_path):
    # pipefail ensures the failing left-hand command propagates its status
    res = run_shell("false | true", log_dir=tmp_path)
    assert res.exit_code == 1

from harness.selftest import run_selftest


def test_harness_enforces_its_own_discipline():
    results = run_selftest()
    failures = [r for r in results if not r[1]]
    assert not failures, failures

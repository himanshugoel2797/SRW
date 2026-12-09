from harness.config import TestPolicy
from harness.tests_cache import TestCache
from harness.vcs import GitRepo


def test_digest_tracks_content(tmp_path):
    repo = GitRepo(tmp_path)
    repo.init()
    cache = TestCache(tmp_path / "db.sqlite")
    (tmp_path / "f.py").write_text("a")
    k1 = cache.input_digest(repo, ["."], ["pytest"], [])
    (tmp_path / "f.py").write_text("b")
    k2 = cache.input_digest(repo, ["."], ["pytest"], [])
    assert k1 != k2


def test_lifecycle_run_then_cached_then_rerun_on_fail(tmp_path):
    repo = GitRepo(tmp_path)
    repo.init()
    cache = TestCache(tmp_path / "db.sqlite")
    policy = TestPolicy()
    key = "k"
    assert cache.decide(key, policy).action == "run"
    cache.record(key, "pass", 0, "log")
    assert cache.decide(key, policy).action == "cached_pass"
    cache.record(key, "fail", 1, "log")
    assert cache.decide(key, policy).action == "run"


def test_force_bypasses_cache(tmp_path):
    repo = GitRepo(tmp_path)
    repo.init()
    cache = TestCache(tmp_path / "db.sqlite")
    cache.record("k", "pass", 0, "log")
    assert cache.decide("k", TestPolicy(), force=True).action == "run"

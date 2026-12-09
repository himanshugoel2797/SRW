from harness.vcs import GitRepo


def test_init_creates_repo_and_is_clean(tmp_path):
    repo = GitRepo(tmp_path)
    repo.init()
    assert repo.is_repo()
    assert repo.is_clean()
    assert repo.head()


def test_commit_tracks_change(tmp_path):
    repo = GitRepo(tmp_path)
    repo.init()
    (tmp_path / "a.txt").write_text("hello")
    assert not repo.is_clean()
    sha = repo.commit("add a")
    assert sha
    assert repo.is_clean()

from scripts.quad import roots


def test_roots():
    assert roots(1, -3, 2) == (1.0, 2.0)

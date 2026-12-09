from scripts.poly import evaluate


def test_evaluate():
    assert evaluate([1, 0, -1], 2) == 3

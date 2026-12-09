import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from quad import roots


def test_roots_1_neg3_2():
    assert roots(1, -3, 2) == (1.0, 2.0)

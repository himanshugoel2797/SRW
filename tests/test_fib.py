import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from fib import fib


def test_fib_10():
    assert fib(10) == 55


def test_fib_0():
    assert fib(0) == 0

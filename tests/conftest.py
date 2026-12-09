import sys

import pytest

from harness.config import EnvSettings, Settings
from harness.context import Context


@pytest.fixture
def settings(tmp_path):
    s = Settings()
    s.workspace.root = str(tmp_path)
    s.env = EnvSettings(manager="system", python=sys.executable)
    return s


@pytest.fixture
def ctx(settings):
    return Context.build(settings, None)

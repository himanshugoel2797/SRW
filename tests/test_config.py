from pathlib import Path

from harness.config import load_settings

EXAMPLE = Path(__file__).parents[1] / "config.example.toml"


def test_defaults_load():
    s, cfg = load_settings(None)
    assert s.llm.base_url
    assert s.policy.no_chaining is True


def test_example_config_loads():
    s, cfg = load_settings(EXAMPLE)
    assert cfg == EXAMPLE
    assert s.llm.base_url.startswith("http")
    assert s.env.manager == "micromamba"
    assert s.policy.tests.require_change is True


def test_per_role_model_override():
    s, _ = load_settings(None)
    s.llm.model = "big"
    s.llm.roles.verifier = "small"
    assert s.llm.model_for("verifier") == "small"
    assert s.llm.model_for("main") == "big"

from __future__ import annotations

from pathlib import Path

import pytest

from msrnoise import config

REPO_ROOT = Path(__file__).parents[1]
CASE_PATH = REPO_ROOT / "configs" / "cases" / "t1_infinite_medium_1g.yaml"


@pytest.fixture(scope="module")
def case():
    return config.load_case(CASE_PATH)


def test_load_case_valid_and_hashed(case):
    assert case["name"] == "t1_infinite_medium_1g"
    for key in ("material", "geometry", "detector", "noise_case"):
        assert len(case[key]["sha256"]) == 64
    assert len(case["sha256"]) == 64


def test_config_hash_is_order_independent():
    a = config.config_hash({"x": 1, "y": 2})
    b = config.config_hash({"y": 2, "x": 1})
    assert a == b


def test_invalid_material_raises(tmp_path):
    bad = tmp_path / "bad_material.yaml"
    bad.write_text(
        "name: bad\ngroups: 1\nunits: {}\nmedium:\n  D: 1.0\n  v: 1.0\n"
        "  sigma_a: -1.0\n  nu_sigma_f: 1.0\n  u: 0.0\nprecursors: []\n"
    )
    data = config.load_yaml(bad)
    with pytest.raises(config.ConfigError):
        config.validate(data, "material_set")


def test_unknown_key_rejected(tmp_path):
    bad = tmp_path / "bad_material2.yaml"
    bad.write_text(
        "name: bad\ngroups: 1\nunits: {}\nmedium:\n  D: 1.0\n  v: 1.0\n"
        "  sigma_a: 1.0\n  nu_sigma_f: 1.0\n  u: 0.0\nprecursors: []\nextra: 1\n"
    )
    data = config.load_yaml(bad)
    with pytest.raises(config.ConfigError):
        config.validate(data, "material_set")

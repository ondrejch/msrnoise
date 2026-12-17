from __future__ import annotations

import numpy as np
import pytest

from msrnoise import analytical
from msrnoise.workflows import run_case

from test_config import CASE_PATH

TOL = 1e-8


@pytest.fixture(scope="module")
def result():
    return run_case.run(CASE_PATH)


def test_gate_transfer_function_matches_analytical(result):
    assert result["max_rel_err"] < TOL


def test_dc_gain_diverges_like_1_over_omega(result):
    omega = result["omega"]
    g = result["g_num"]
    lo = slice(0, 3)
    magnitudes = np.abs(g[lo])
    scaling = magnitudes[:-1] * omega[lo][:-1] / (magnitudes[1:] * omega[lo][1:])
    assert np.allclose(scaling, 1.0, rtol=1e-6)


def test_high_frequency_asymptote(result):
    case = result["case"]
    medium = case["material"]["config"]["medium"]
    precursors = case["material"]["config"]["precursors"]
    beta_total = sum(p["beta"] for p in precursors)
    omega = result["omega"]
    g = result["g_exact"]
    asymp = analytical.g_zero_precursor(omega[-5:], result["phi0_det"], medium["v"])
    omega_hi = omega[-5:]
    d_asymptotic = (
        1j * omega_hi / medium["v"]
        + beta_total * medium["nu_sigma_f"]
        - medium["nu_sigma_f"] * sum(p["beta"] * p["lambda"] for p in precursors) / (1j * omega_hi)
    )
    predicted_deviation = 1.0 - (omega_hi / medium["v"]) / np.abs(d_asymptotic)
    rel = 1.0 - np.abs(g[-5:] / asymp)
    assert np.allclose(rel, predicted_deviation, rtol=1e-6)


def test_phase_limits(result):
    g_num = result["g_num"]
    g_exact = result["g_exact"]
    phase_diff = np.abs(np.angle(g_num / g_exact))
    assert np.all(phase_diff < 1e-8)
    assert np.all(np.angle(g_num) > np.pi / 2 - 1e-3)
    assert np.all(np.angle(g_num) < np.pi + 1e-9)

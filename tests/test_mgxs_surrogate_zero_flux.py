"""TASK-20261015-01: the D4' non-finite rule of tools/mgxs_surrogate.py and the
corrected provenance labels (REV-fea24a7-01, -02).

Fix under test: a non-finite D4' scatter or D (or standard deviation) is set
to 0 only in a bin whose tracklength flux phi is not > 0 (a bin without flux,
as openmc's tally arithmetic sets it); in a bin with phi > 0 it raises
ValueError (a zero transport cross section, a non-finite rate), never a
silent 0. The references here are this module's own numpy formulas of the
card's D4' rule (scatter = R / phi; D = 1 / (3 (sigma_t - P1 / phi))); no
transport, openmc or h5py is needed (CI default suite).
"""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / 'tools' / 'mgxs_surrogate.py'


def _load_tool():
    spec = importlib.util.spec_from_file_location('_mgxs_surrogate_zero_flux', TOOL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


TM = _load_tool()
INF, NAN = np.inf, np.nan


def _ref_scatter(R, Rs, f, fs):
    f = f[:, None, :]
    fs = fs[:, None, :]
    with np.errstate(all='ignore'):
        s = R / f
        ss = np.sqrt(Rs ** 2 + (s * fs) ** 2) / f
    return np.where(np.isfinite(s), s, 0.0), np.where(np.isfinite(ss), ss, 0.0)


def _ref_diffusion(st, sts, p, ps, f, fs):
    with np.errstate(all='ignore'):
        tr = st - p / f
        trs = np.sqrt(sts ** 2 + (ps ** 2 + (p * fs / f) ** 2) / f ** 2)
        D = 1.0 / (3.0 * tr)
        Ds = D * trs / tr
    return np.where(np.isfinite(D), D, 0.0), np.where(np.isfinite(Ds), Ds, 0.0)


@pytest.fixture
def ordinary():
    """Ordinary D4' inputs at D != 1 (R = 3 regions, G = 4 groups): sparse
    scatter (exact zeros at flux > 0 are ordinary), one region-group bin
    without flux, one with a tiny but finite D, tracklength flux of any scale."""
    rng = np.random.default_rng(20261107)
    R, G = 3, 4
    phi = rng.uniform(0.5, 40.0, (R, G))
    phi[1, 2] = 0.0                                    # a bin without flux
    phi_s = 0.01 * phi
    rate = rng.uniform(0.0, 3.0, (R, G, G))
    rate[rng.uniform(size=(R, G, G)) < 0.4] = 0.0      # exact zeros at flux > 0
    rate_s = 0.02 * rate
    rate[1, :, 2] = 7.0                                # rate at zero flux -> inf, clipped
    rate_s[1, :, 2] = 0.5
    sig = rng.uniform(0.2, 2.5, (R, G))
    sig_s = 0.01 * sig
    p1 = 0.1 * rng.uniform(0.0, 1.0, (R, G))
    p1_s = 0.01 * p1
    sig[0, 1] = 1.0e300                                # D = 1/(3e300) > 0, finite
    sig_s[0, 1] = 0.0
    return dict(rate=rate, rate_s=rate_s, sig=sig, sig_s=sig_s, p1=p1, p1_s=p1_s,
                phi=phi, phi_s=phi_s)


# ---------------------------------------------------------------- ordinary inputs unchanged

def test_ordinary_inputs_are_bitwise_the_plain_formulas(ordinary):
    """Finite results, a bin without flux and exact zeros at flux > 0 give
    bit for bit the formulas with non-finite entries set to 0 (the rule
    before the fix): kills a refusal that judges x == 0 or any zero flux."""
    o = ordinary
    s, ss = TM.d4_scatter(o['rate'], o['rate_s'], o['phi'], o['phi_s'])
    rs, rss = _ref_scatter(o['rate'], o['rate_s'], o['phi'], o['phi_s'])
    np.testing.assert_array_equal(s, rs)
    np.testing.assert_array_equal(ss, rss)
    pos = np.broadcast_to(o['phi'][:, None, :] > 0, s.shape)
    assert np.any(s[pos] == 0.0) and np.any(s[pos] > 0.0)   # exact zeros at flux > 0 are kept
    assert np.all(s[1, :, 2] == 0.0) and np.all(ss[1, :, 2] == 0.0)

    D, Ds = TM.d4_diffusion(o['sig'], o['sig_s'], o['p1'], o['p1_s'], o['phi'], o['phi_s'])
    rD, rDs = _ref_diffusion(o['sig'], o['sig_s'], o['p1'], o['p1_s'], o['phi'], o['phi_s'])
    np.testing.assert_array_equal(D, rD)
    np.testing.assert_array_equal(Ds, rDs)
    assert D[1, 2] == 0.0 and Ds[1, 2] == 0.0          # flux 0: sigma_t - P1/0 = -inf, D = -0
    assert 0.0 < D[0, 1] < 1e-299 and np.isfinite(Ds[0, 1])   # tiny finite D is kept
    assert np.all(D[o['phi'] > 0] > 0.0)


def test_ordinary_condensation_is_bitwise_the_plain_formulas(ordinary):
    """The condensed scatter and D of ordinary inputs, with a coarse group
    holding a zero-flux fine bin (its other fine bins carry the flux), equal
    the formulas with the fine non-finite entries set to 0."""
    o = ordinary
    groups = [[0, 1], [2, 3]]
    D, Ds = TM.d4_diffusion(o['sig'], o['sig_s'], o['p1'], o['p1_s'], o['phi'], o['phi_s'])
    Dc, Dcs = TM.d4_condense_diffusion(D, Ds, o['phi'], o['phi_s'], groups)
    d, f, fs = D, o['phi'], o['phi_s']
    with np.errstate(all='ignore'):
        num = d * f
        nums = np.abs(num) * np.sqrt((Ds / d) ** 2 + (fs / f) ** 2)
        nums = np.where(np.isfinite(nums), nums, 0.0)
        fc = np.stack([f[:, g].sum(axis=1) for g in groups], axis=1)
        fcs = np.stack([np.sqrt((fs[:, g] ** 2).sum(axis=1)) for g in groups], axis=1)
        nc = np.stack([num[:, g].sum(axis=1) for g in groups], axis=1)
        ncs = np.stack([np.sqrt((nums[:, g] ** 2).sum(axis=1)) for g in groups], axis=1)
        rDc = nc / fc
        rDcs = np.abs(rDc) * np.sqrt((ncs / nc) ** 2 + (fcs / fc) ** 2)
    np.testing.assert_allclose(Dc, rDc, rtol=1e-15, atol=0)
    np.testing.assert_allclose(Dcs, rDcs, rtol=1e-15, atol=0)
    assert np.all(Dc > 0) and np.all(np.isfinite(Dcs))

    Rc, Rcs, sc, scs = TM.d4_condense_scatter(o['rate'], o['rate_s'], o['phi'], o['phi_s'],
                                              groups)
    rc = np.stack([np.stack([o['rate'][:, a][:, :, b].sum(axis=(1, 2)) for b in groups],
                            axis=1) for a in groups], axis=1)
    np.testing.assert_allclose(Rc, rc, rtol=1e-14)
    np.testing.assert_allclose(sc, rc / np.stack([f[:, g].sum(axis=1) for g in groups],
                                                 axis=1)[:, None, :], rtol=1e-14)
    assert np.all(np.isfinite(sc)) and np.all(np.isfinite(scs))


# ---------------------------------------------------------------- flux 0 (or not > 0) clips

def test_a_bin_without_positive_flux_clips_every_non_finite_entry_to_zero():
    """Flux 0 (and a flux not > 0 in general): 0/0, x/0, inf and NaN rates,
    cross sections and deviations all give 0 in the bins without flux, in the
    scatter and the D alike, values and standard deviations; kills a refusal
    that also judges phi = 0 (M2)."""
    phi = np.array([[0.0, 2.0, -1.0, NAN]])
    phi_s = np.array([[0.0, 0.1, 0.1, 0.1]])
    rate = np.zeros((1, 4, 4))
    rate[0, :, 0] = (0.0, 3.0, NAN, INF)               # from group 0 (flux 0)
    rate[0, :, 2] = (NAN, 1.0, 2.0, 3.0)               # from group 2 (flux -1): nan at [0, 2]
    rate[0, :, 3] = (NAN, NAN, 1.0, INF)               # from group 3 (flux NaN)
    rate[0, :, 1] = (1.0, 2.0, 3.0, 4.0)               # flux 2: all finite
    s, ss = TM.d4_scatter(rate, 0.1 * np.abs(np.nan_to_num(rate, nan=1.0, posinf=1.0)), phi, phi_s)
    assert np.all(s[0, :, 0] == 0.0) and np.all(ss[0, :, 0] == 0.0)
    assert s[0, 0, 2] == 0.0 and ss[0, 0, 2] == 0.0
    assert np.all(s[0, :, 3] == 0.0) and np.all(ss[0, :, 3] == 0.0)
    np.testing.assert_array_equal(s[0, :, 1], np.array([1.0, 2.0, 3.0, 4.0]) / 2.0)
    assert np.all(np.isfinite(s)) and np.all(np.isfinite(ss))

    z = np.zeros((1, 4))
    # tr = 0 - 0/phi = 0 or NaN: D = inf or NaN; bin 1 (flux 2) would refuse,
    # so judge the three bins whose flux is 0, negative or NaN
    D3, Ds3 = TM.d4_diffusion(z[:, [0, 2, 3]], z[:, [0, 2, 3]], z[:, [0, 2, 3]], z[:, [0, 2, 3]],
                              phi[:, [0, 2, 3]], phi_s[:, [0, 2, 3]])
    assert np.all(D3 == 0.0) and np.all(Ds3 == 0.0)


def test_condensed_group_without_flux_clips_and_with_flux_is_finite():
    groups = [[0, 1], [2, 3]]
    D = np.array([[0.0, 0.0, 1.2, 0.8]])
    Ds = np.array([[0.0, 0.0, 0.01, 0.02]])
    phi = np.array([[0.0, 0.0, 3.0, 5.0]])
    phi_s = 0.01 * phi
    Dc, Dcs = TM.d4_condense_diffusion(D, Ds, phi, phi_s, groups)
    assert Dc[0, 0] == 0.0 and Dcs[0, 0] == 0.0         # 0/0 at a coarse group without flux
    np.testing.assert_allclose(Dc[0, 1], (1.2 * 3.0 + 0.8 * 5.0) / 8.0, rtol=1e-15)
    assert Dcs[0, 1] > 0.0 and np.isfinite(Dcs[0, 1])
    rate = np.zeros((1, 4, 4))
    rate[0, 2, 3] = 1.5
    rate[0, 0, 1] = 2.0                                  # from the coarse group without flux
    Rc, Rcs, sc, scs = TM.d4_condense_scatter(rate, 0.1 * rate, phi, phi_s, groups)
    assert sc[0, 0, 0] == 0.0 and scs[0, 0, 0] == 0.0    # 2.0 / 0 = inf -> 0
    np.testing.assert_allclose(sc[0, 1, 1], 1.5 / 8.0, rtol=1e-15)


# ---------------------------------------------------------------- flux > 0 refuses

def _diff_args(**kw):
    a = dict(st=np.full((2, 3), 1.5), sts=np.full((2, 3), 0.01), p=np.full((2, 3), 0.1),
             ps=np.full((2, 3), 0.001), f=np.full((2, 3), 4.0), fs=np.full((2, 3), 0.04))
    a.update(kw)
    return a


def _call_diff(a):
    return TM.d4_diffusion(a['st'], a['sts'], a['p'], a['ps'], a['f'], a['fs'])


def test_diffusion_baseline_is_accepted():
    D, Ds = _call_diff(_diff_args())
    np.testing.assert_array_equal(D, np.full((2, 3), 1.0 / (3.0 * (1.5 - 0.1 / 4.0))))
    assert np.all(Ds > 0)


@pytest.mark.parametrize('field,idx,value', [
    ('st', (1, 2), 0.0),          # zero transport cross section, P1 = 0 below
    ('st', (0, 0), NAN),
    ('p', (0, 1), NAN),
])
def test_diffusion_value_refuses_at_positive_flux(field, idx, value):
    a = _diff_args()
    a[field] = a[field].copy()
    a[field][idx] = value
    if field == 'st' and value == 0.0:
        a['p'] = a['p'].copy()
        a['p'][idx] = 0.0                                # tr = 0 exactly: D = inf
    with pytest.raises(ValueError, match=r'^d4_diffusion: .*positive tracklength flux'):
        _call_diff(a)


def test_diffusion_zero_transport_cross_section_refuses_the_value_not_only_the_std():
    a = _diff_args()
    a['st'] = a['st'].copy()
    a['p'] = a['p'].copy()
    a['st'][0, 0] = 0.0
    a['p'][0, 0] = 0.0
    with pytest.raises(ValueError) as e:
        _call_diff(a)
    assert str(e.value).startswith('d4_diffusion: 1 non-finite entries')   # the value, not 'std'


@pytest.mark.parametrize('field', ['sts', 'ps', 'fs'])
@pytest.mark.parametrize('value', [INF, NAN])
def test_diffusion_std_refuses_at_positive_flux_when_only_the_std_is_not_finite(field, value):
    """D finite and positive, its deviation not (M3: a refusal on D only)."""
    a = _diff_args()
    a[field] = a[field].copy()
    a[field][1, 1] = value
    D0, _ = _call_diff(_diff_args())
    # the value itself is finite and unchanged: only the deviation is judged
    with np.errstate(all='ignore'):
        tr = a['st'] - a['p'] / a['f']
        assert np.all(np.isfinite(1.0 / (3.0 * tr)))
    with pytest.raises(ValueError, match=r'^d4_diffusion std: .*positive tracklength flux'):
        _call_diff(a)


def test_diffusion_refusal_counts_the_bins_and_ignores_bins_without_flux():
    a = _diff_args()
    for k in ('st', 'p', 'f'):
        a[k] = a[k].copy()
    a['st'][0, 0] = 0.0                                  # D = inf at flux 4
    a['p'][0, 0] = 0.0
    a['st'][1, 1] = 0.0                                  # D = inf, but its flux is 0
    a['p'][1, 1] = 0.0
    a['f'][1, 1] = 0.0                                   # tr = 0 - 0/0 = nan, clipped
    with pytest.raises(ValueError, match=r'1 non-finite entries'):
        _call_diff(a)


def _scat_args():
    R = np.zeros((2, 3, 3))
    R += np.arange(1, 10).reshape(3, 3)
    return dict(rate=R, rate_s=0.05 * R, f=np.array([[2.0, 3.0, 4.0], [5.0, 0.0, 7.0]]),
                fs=np.array([[0.02, 0.03, 0.04], [0.05, 0.0, 0.07]]))


def _call_scat(a):
    return TM.d4_scatter(a['rate'], a['rate_s'], a['f'], a['fs'])


def test_scatter_baseline_is_accepted():
    a = _scat_args()
    s, ss = _call_scat(a)
    rs, rss = _ref_scatter(a['rate'], a['rate_s'], a['f'], a['fs'])
    np.testing.assert_array_equal(s, rs)
    np.testing.assert_array_equal(ss, rss)


@pytest.mark.parametrize('value', [NAN, INF, -INF])
def test_scatter_value_refuses_at_positive_flux(value):
    """A non-finite scatter has a non-finite deviation too, so the value is
    judged first and named by the message ('d4_scatter: ', not '... std')."""
    a = _scat_args()
    a['rate'][1, 0, 2] = value                           # to 0 from 2: flux[1, 2] = 7 > 0
    with pytest.raises(ValueError, match=r'^d4_scatter: .*positive tracklength flux'):
        _call_scat(a)


@pytest.mark.parametrize('value', [NAN, INF])
def test_scatter_std_refuses_at_positive_flux(value):
    a = _scat_args()
    a['rate_s'][0, 1, 1] = value                         # value finite, deviation not
    with pytest.raises(ValueError, match=r'^d4_scatter std: .*positive tracklength flux'):
        _call_scat(a)
    b = _scat_args()
    b['fs'][0, 2] = value
    with pytest.raises(ValueError, match=r'^d4_scatter std: .*positive tracklength flux'):
        _call_scat(b)


def test_scatter_judges_the_flux_of_the_from_group_not_the_to_group():
    """phi is indexed [r, from]: a NaN at [r, to, from] with phi[r, from] = 0
    is clipped even if phi[r, to] > 0, and one with phi[r, from] > 0 refuses
    even if phi[r, to] = 0 (kills a mask on the wrong axis, M5)."""
    a = _scat_args()
    a['rate'][1, 0, 1] = NAN                             # from group 1, flux[1, 1] = 0, flux[1, 0] = 5
    s, ss = _call_scat(a)
    assert s[1, 0, 1] == 0.0 and ss[1, 0, 1] == 0.0
    b = _scat_args()
    b['rate'][1, 1, 0] = NAN                             # to group 1 (flux 0), from group 0 (flux 5)
    with pytest.raises(ValueError, match='^d4_scatter: '):
        _call_scat(b)
    c = _scat_args()
    c['f'][0, 0] = 0.0
    c['rate'][0, 2, 2] = NAN                             # from 2 (flux 4 > 0), to 2; flux[0, 0] = 0
    with pytest.raises(ValueError, match='^d4_scatter: '):
        _call_scat(c)


def test_scatter_per_region_flux_is_matched_to_its_own_region():
    """The regions have different fluxes: a NaN in region 0 is judged by
    region 0's flux (positive), not by region 1's zero flux in the same
    group."""
    a = _scat_args()
    a['f'][1, 2] = 0.0
    a['rate'][0, 1, 2] = NAN
    with pytest.raises(ValueError, match='^d4_scatter: '):
        _call_scat(a)


def test_condensed_diffusion_refuses_a_non_finite_value_at_positive_coarse_flux():
    groups = [[0, 1], [2, 3]]
    D = np.array([[1.0, NAN, 1.2, 0.8]])
    Ds = np.array([[0.01, 0.01, 0.01, 0.02]])
    phi = np.array([[2.0, 3.0, 3.0, 5.0]])
    with pytest.raises(ValueError, match=r'^d4_condense_diffusion: .*positive tracklength flux'):
        TM.d4_condense_diffusion(D, Ds, phi, 0.01 * phi, groups)
    # the same NaN in a fine bin of a coarse group without flux is clipped
    phi0 = np.array([[0.0, 0.0, 3.0, 5.0]])
    Dc, Dcs = TM.d4_condense_diffusion(D, Ds, phi0, 0.01 * phi0, groups)
    assert Dc[0, 0] == 0.0 and Dcs[0, 0] == 0.0


def test_condensed_diffusion_std_refuses_at_positive_coarse_flux():
    groups = [[0, 1], [2, 3]]
    D = np.array([[1.0, 1.1, 1.2, 0.8]])
    Ds = np.array([[0.01, 0.01, 0.01, 0.02]])
    phi = np.array([[2.0, 3.0, 3.0, 5.0]])
    phi_s = 0.01 * phi
    phi_s[0, 3] = NAN                                    # value finite, deviation not
    with pytest.raises(ValueError, match=r'^d4_condense_diffusion std: .*positive tracklength'):
        TM.d4_condense_diffusion(D, Ds, phi, phi_s, groups)


def test_condensed_scatter_refuses_at_positive_coarse_flux():
    groups = [[0, 1], [2, 3]]
    phi = np.array([[2.0, 3.0, 3.0, 5.0]])
    rate = np.ones((1, 4, 4))
    rate[0, 0, 3] = NAN
    with pytest.raises(ValueError, match='^d4_scatter: '):
        TM.d4_condense_scatter(rate, 0.1 * rate, phi, 0.01 * phi, groups)


def test_refusal_reaches_apply_d4_prime(monkeypatch):
    """A zero transport cross section at flux > 0 in a CASMO-8 replica raises
    through apply_d4_prime (the export path), not a stored 0."""
    key, t = 'Z', TM.TALLIED
    G = 8
    R = 2
    f = f'{key}/{t}/'
    rng = np.random.default_rng(3)
    phi = rng.uniform(1.0, 5.0, (R, G))
    arrs = {f + 'flux': phi, f + 'flux_std': 0.01 * phi,
            f + 'sigma_t': np.full((R, G), 1.5), f + 'sigma_t_std': np.full((R, G), 0.01),
            f + 'nu_scatter_rate': rng.uniform(0, 1, (R, G, G)),
            f + 'nu_scatter_rate_std': np.full((R, G, G), 0.01),
            f + 'p1_nu_scatter_rate': np.full((R, G), 0.1),
            f + 'p1_nu_scatter_rate_std': np.full((R, G), 0.001),
            f + 'p1_scatter_rate': np.full((R, G), 0.1),
            f + 'p1_scatter_rate_std': np.full((R, G), 0.001)}
    for s in TM.STRUCTURES:
        n = len(TM.coarse_map(t, s)) if s != t else G
        for q in ('scatter', 'D'):
            for suf in ('', '_std'):
                arrs[f'{key}/{s}/{q}{suf}'] = np.ones((R, n, n) if q == 'scatter' else (R, n))
    bad = dict(arrs)
    bad[f + 'sigma_t'] = arrs[f + 'sigma_t'].copy()
    bad[f + 'p1_nu_scatter_rate'] = arrs[f + 'p1_nu_scatter_rate'].copy()
    bad[f + 'sigma_t'][1, 4] = 0.0
    bad[f + 'p1_nu_scatter_rate'][1, 4] = 0.0
    with pytest.raises(ValueError, match='^d4_diffusion: '):
        TM.apply_d4_prime(bad, key)
    TM.apply_d4_prime(dict(arrs), key)                   # the same arrays, sigma_t > 0: accepted


# ---------------------------------------------------------------- labels

NEW_STD_TAIL = ('sums in quadrature; a non-finite result is 0 only in a bin without '
                'tracklength flux (phi_TL not > 0), else refused')
NEW_VARIANTS = ("variants.npz: <layout>__<structure>__scatter_openmc_mgxs and __D_openmc_mgxs "
                "(openmc.mgxs 'nu-scatter matrix', analog rate over the analog flux, and "
                "'nu-diffusion-coefficient', D = 1 / (3 (total / flux (tracklength) - P1 / "
                "flux (analog)))), __D_diffusion_coefficient (openmc.mgxs "
                "'diffusion-coefficient') and __D_diffusion_coefficient_tl (the D4' rule with "
                "its own non-nu P1), each with _std")


def test_provenance_labels_have_the_corrected_text():
    """ESTIMATORS['std'] ends with the new non-finite rule and
    ESTIMATORS['variants'] names the tracklength total and the analog P1 for
    D_openmc_mgxs and the analog rate over the analog flux for the scatter
    (M7: the old wording, M8: the two swapped)."""
    e = TM.ESTIMATORS
    assert e['std'].endswith(NEW_STD_TAIL) and 'non-finite results 0' not in e['std']
    assert e['std'].startswith('openmc tally arithmetic (uncorrelated): std(scatter) = sqrt('
                               'std(R_an)^2 + (scatter std(phi_TL))^2) / phi_TL; std(D) = D '
                               'std(tr) / tr')
    assert e['variants'] == NEW_VARIANTS
    assert 'analog flux in the denominators' not in e['variants']
    scat = e['variants'].split("'nu-scatter matrix'")[1].split("'nu-diffusion-coefficient'")[0]
    dco = e['variants'].split("'nu-diffusion-coefficient'")[1].split('__D_diffusion_coefficient')[0]
    assert scat == ', analog rate over the analog flux, and '
    assert 'tracklength' in dco and 'analog' in dco and 'rate over' not in dco
    assert e['scatter'].startswith("scatter[r, g', g] = R_an[r, g -> g'] / phi_TL[r, g]:")
    assert e['D'].startswith('D = 1 / (3 (sigma_t - P1 / phi_TL)), sigma_t = total / phi_TL')
    for k, v in e.items():
        assert 'analog flux in the denominators' not in v, k


def test_module_docstring_states_the_corrected_labels():
    doc = re.sub(r'\s+', ' ', TM.__doc__)
    assert 'analog flux in the denominators' not in doc
    assert ('The openmc.mgxs forms stay in the replica arrays (scatter_openmc_mgxs, '
            'D_openmc_mgxs) and in variants.npz: the scatter divides the analog rate by '
            'the analog flux; the diffusion coefficient is 1/(3 Sigma_tr) with Sigma_tr = '
            'total / flux (tracklength) - P1 / flux (analog).') in doc
    assert ('A non-finite result in a bin without tracklength flux (phi_TL not > 0) is 0, '
            "as openmc's tally arithmetic sets it; a non-finite scatter or D (or standard "
            'deviation), e.g. a zero transport cross section, in a bin with tracklength '
            'flux > 0 is refused (ValueError).') in doc

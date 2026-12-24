"""Summary record's ``axial`` key (fix 6bc617c6, REV-5daa296-02, card
TASK-20261201-01 R4b2-1).  ``describe()`` gains ``axial`` (AXIAL_K_CLAUSE)
exactly when some axial face of a per-cell system has both its z widths and
its axial D (D_z if given, else D) different (exact float !=).  Expectations
come from the spec: a loop over (group, column, interior z face), K from the
half-cell series formula, never from the implementation.  Non-firing systems:
the describe() JSON is byte-equal to the base commit's (b784cee2), pinned as
a key set and a transverse string, and compared against the base module when
git and the commit are available (git runs with GIT_* stripped, at test
time only)."""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from msrnoise import fv2d
from msrnoise.mesh import Mesh1D
from test_fv2d_aniso import PRE3
from test_fv2d_cells import BAND, FAM2

BASE = 'b784cee2'
NX = 5
NZ = 5


def _zmesh(graded: bool, H=30.0):
    w = 1.25**np.arange(NZ) if graded else np.ones(NZ)
    e = np.concatenate([[0.0], np.cumsum(w)])*(H/np.sum(w))
    e[-1] = H
    return Mesh1D(0.5*(e[:-1]+e[1:]), np.diff(e), H)


def _grid(geom, graded_z, graded_x=False):
    t = np.linspace(0.0, 1.0, NX+1)
    e = 40.0*(t+0.3*t*(1.0-t)) if graded_x else 40.0*t
    zm = _zmesh(graded_z)
    return (fv2d.grid_xz(40.0, x_edges=e, z_mesh=zm) if geom == 'xz'
            else fv2d.grid_rz(40.0, r_edges=e, z_mesh=zm))


def _system(geom, graded_z, Dfun, Dzfun=None, graded_x=False):
    grid = _grid(geom, graded_z, graded_x)
    ii, kk = np.meshgrid(np.arange(NX), np.arange(NZ), indexing='ij')
    cells = dict(D=np.asarray(Dfun(ii, kk), dtype=float)[None]+0.0*ii,
                 v=np.full((1, NX, NZ), 2.0e5), sigma_a=np.full((1, NX, NZ), 0.011),
                 nu_sigma_f=np.full((1, NX, NZ), 0.0175))
    if Dzfun is not None:
        cells['D_z'] = np.asarray(Dzfun(ii, kk), dtype=float)[None]+0.0*ii
    return fv2d.system_2d(grid, 10.0, 'open', None, [dict(p) for p in PRE3], cells=cells,
                          nu_scale=1.0, verified_band_rad_s=BAND)


def _system_2g(geom, graded_z, D0, D1):
    grid = _grid(geom, graded_z)
    ii, kk = np.meshgrid(np.arange(NX), np.arange(NZ), indexing='ij')

    def pg(a, b):
        return np.broadcast_to(np.array([a, b])[:, None, None], (2, NX, NZ)).copy()
    cells = dict(D=np.stack([np.asarray(D0(ii, kk), float)+0.0*ii,
                             np.asarray(D1(ii, kk), float)+0.0*ii]),
                 v=pg(1.8e7, 3.0e5), sigma_a=pg(2.0e-3, 6.0e-2),
                 nu_sigma_f=pg(3.0e-3, 9.0e-2), chi_prompt=pg(1.0, 0.0))
    cells['scatter'] = np.broadcast_to(
        np.array([[0.0, 1.0e-4], [2.0e-2, 0.0]])[:, :, None, None], (2, 2, NX, NZ)).copy()
    return fv2d.system_2d(grid, 10.0, 'open', None, [dict(p) for p in FAM2], cells=cells,
                          nu_scale=1.0, verified_band_rad_s=BAND)


def _spec_count(s2):
    """Spec loop: firing (group, column, face) with dz and the axial D differing."""
    dz = np.asarray(s2.grid.z_mesh.cell_widths, float)
    D = s2.cell_values('D_z') if s2.anisotropic else s2.cell_values('D')
    return sum(1 for g in range(D.shape[0]) for i in range(D.shape[1])
               for k in range(D.shape[2]-1) if dz[k] != dz[k+1] and D[g, i, k] != D[g, i, k+1])


def _has(s2):
    d = s2.describe()
    if 'axial' in d:
        assert d['axial'] == fv2d.AXIAL_K_CLAUSE
        return True
    return False


GEOMS = ['xz', 'rz']
AXIAL_LITERAL = (
    'column blocks flowing.coupled_block_arrays on the z mesh (flowing.leakage) '
    'with the axial D (D_z when given, else D); where both the axial widths and '
    'the axial D differ (exact float !=) the face conductance is K, K = 2 D_k '
    'D_(k+1)/(dz_k D_(k+1) + dz_(k+1) D_k) (half-cell resistances in series; '
    'card TASK-20261201-01 R4b2-1, REV-5daa296-02)')


@pytest.mark.parametrize('geom', GEOMS)
def test_axial_fires_dz_jump_on_graded_z(geom):
    s = _system(geom, True, lambda i, k: 1.0+0.0*i, lambda i, k: 0.5+0.2*k)
    assert _spec_count(s) == NX*(NZ-1)
    assert _has(s)


@pytest.mark.parametrize('geom', GEOMS)
def test_axial_fires_isotropic_d_jump_along_z(geom):
    s = _system(geom, True, lambda i, k: 1.0+0.15*k)
    assert not s.anisotropic and _spec_count(s) > 0 and _has(s)


@pytest.mark.parametrize('geom', GEOMS)
def test_axial_reads_dz_not_d(geom):
    """D varies along z, D_z flat: no (AM1); D flat, D_z varies: yes."""
    assert not _has(_system(geom, True, lambda i, k: 1.0+0.3*k, lambda i, k: 0.5+0.0*k))
    assert _has(_system(geom, True, lambda i, k: 1.0+0.0*k, lambda i, k: 0.5+0.2*k))


@pytest.mark.parametrize('geom', GEOMS)
def test_axial_one_column_one_face_only(geom):
    """A single jump in column 3 at one face (kills first-column-only, AM6)."""
    s = _system(geom, True, lambda i, k: 1.0+0.0*i, lambda i, k: 0.5+0.3*((i == 3) & (k >= 2)))
    assert _spec_count(s) == 1 and _has(s)


@pytest.mark.parametrize('geom', GEOMS)
def test_axial_two_groups_second_group_only(geom):
    s = _system_2g(geom, True, lambda i, k: 1.4+0.0*k, lambda i, k: 0.4+0.05*k)
    assert _spec_count(s) == NX*(NZ-1) and _has(s)
    s = _system_2g(geom, True, lambda i, k: 1.4+0.1*k, lambda i, k: 0.4+0.0*k)
    assert _has(s)
    s = _system_2g(geom, True, lambda i, k: 1.4+0.0*k, lambda i, k: 0.4+0.0*k)
    assert not _has(s)


@pytest.mark.parametrize('geom', GEOMS)
@pytest.mark.parametrize('face', [0, NZ-2])
def test_axial_single_end_face_fires(geom, face):
    """D_z jumps only across the first (k = 0) or only the last interior face
    (k = n_z-2) of a graded z mesh: exactly one firing face per column."""
    s = _system(geom, True, lambda i, k: 1.0+0.0*i,
                lambda i, k: 0.5+0.4*(k > face))
    assert _spec_count(s) == NX and _has(s)


def test_axial_ulp_wider_z_width_fires():
    """Last-bit different z widths with a D jump still take K (exact !=, AM11)."""
    zw = np.ones(NZ)
    zw[2] = 1.0+2.0**-40            # dyadic: edges stay exact
    e = np.concatenate([[0.0], np.cumsum(zw)])
    zm = Mesh1D(0.5*(e[:-1]+e[1:]), np.diff(e), float(e[-1]))
    assert np.diff(e)[1] != np.diff(e)[2]
    t = np.linspace(0.0, 1.0, NX+1)
    grid = fv2d.grid_xz(40.0, x_edges=40.0*t, z_mesh=zm)
    ii, kk = np.meshgrid(np.arange(NX), np.arange(NZ), indexing='ij')
    cells = dict(D=(1.0+0.2*kk)[None], v=np.full((1, NX, NZ), 2.0e5),
                 sigma_a=np.full((1, NX, NZ), 0.011), nu_sigma_f=np.full((1, NX, NZ), 0.0175))
    s = fv2d.system_2d(grid, 10.0, 'open', None, [dict(p) for p in PRE3], cells=cells,
                       nu_scale=1.0, verified_band_rad_s=BAND)
    assert _spec_count(s) > 0 and _has(s)


# --- non-firing; the record equals the base's -------------------------------
def _nonfiring():
    out = {}
    for geom in GEOMS:
        out[f'D-across-columns-only-{geom}'] = lambda g=geom: _system(
            g, True, lambda i, k: 1.0+0.3*i, graded_x=True)
        out[f'Djump-uniform-z-{geom}'] = lambda g=geom: _system(
            g, False, lambda i, k: 1.0+0.2*k)
        out[f'flat-Dz-D-along-z-{geom}'] = lambda g=geom: _system(
            g, True, lambda i, k: 1.0+0.3*k, lambda i, k: 0.5+0.2*i)
        out[f'Dz-across-columns-uniform-z-{geom}'] = lambda g=geom: _system(
            g, False, lambda i, k: 1.0+0.0*i, lambda i, k: 0.5+0.2*k)
    return out


def _uniform_medium(geom, graded_z):
    grid = _grid(geom, graded_z, True)
    return fv2d.system_2d(grid, 10.0, 'open', dict(D=1.3, v=2.0e5, sigma_a=0.011, u=10.0,
                                                   nu_sigma_f=0.0175),
                          [dict(p) for p in PRE3], nu_scale=1.0, verified_band_rad_s=BAND)


NONFIRING = _nonfiring()


@pytest.mark.parametrize('name', sorted(NONFIRING))
def test_nonfiring_has_no_axial_key(name):
    s = NONFIRING[name]()
    assert _spec_count(s) == 0
    assert 'axial' not in s.describe()


@pytest.mark.parametrize('geom', GEOMS)
def test_uniform_medium_graded_z_has_no_axial_key(geom):
    s = _uniform_medium(geom, True)
    assert 'axial' not in s.describe()
    assert 'axial' not in _uniform_medium(geom, False).describe()


def _base_module():
    env = {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}
    root = Path(fv2d.__file__).resolve().parents[2]
    try:
        src = subprocess.run(['git', '-C', str(root), 'show', f'{BASE}:src/msrnoise/fv2d.py'],
                             env=env, capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip('base commit not available')
    spec = importlib.util.spec_from_loader('msrnoise.fv2d_base', loader=None)
    mod = importlib.util.module_from_spec(spec)
    mod.__package__ = 'msrnoise'
    sys.modules['msrnoise.fv2d_base'] = mod
    try:
        exec(compile(src, 'fv2d_base.py', 'exec'), mod.__dict__)
    finally:
        sys.modules.pop('msrnoise.fv2d_base', None)
    return mod


def _dump(d):
    return json.dumps(d, sort_keys=True, default=repr)


def edges(s):
    return np.concatenate([[0.0], np.cumsum(np.asarray(s.grid.x_mesh.cell_widths, float))])


@pytest.mark.parametrize('geom', GEOMS)
def test_nonfiring_describe_byte_equal_to_base(geom):
    """Graded x, D across columns, graded z with D flat along z: the record
    of the base commit and of the fix are the same bytes.  This runs base
    commit b784cee2's fv2d.py against the current flowing, noise_sim and mesh;
    when describe() or an API the base module calls changes on purpose,
    retarget BASE to the new reference commit."""
    base = _base_module()
    s_new = _system(geom, True, lambda i, k: 1.0+0.3*i, graded_x=True)
    xe = edges(s_new)
    zm = s_new.grid.z_mesh
    grid = (base.grid_xz(40.0, x_edges=xe, z_mesh=zm) if geom == 'xz'
            else base.grid_rz(40.0, r_edges=xe, z_mesh=zm))
    ii, kk = np.meshgrid(np.arange(NX), np.arange(NZ), indexing='ij')
    cells = dict(D=(1.0+0.3*ii)[None]+0.0*kk, v=np.full((1, NX, NZ), 2.0e5),
                 sigma_a=np.full((1, NX, NZ), 0.011), nu_sigma_f=np.full((1, NX, NZ), 0.0175))
    s_old = base.system_2d(grid, 10.0, 'open', None, [dict(p) for p in PRE3], cells=cells,
                           nu_scale=1.0, verified_band_rad_s=BAND)
    assert _dump(s_new.describe()) == _dump(s_old.describe())
    assert 'transverse' in s_old.describe() and fv2d.FACE_K_CLAUSE in s_old.describe()['transverse']


def test_firing_key_is_separate_and_transverse_unchanged():
    """The clause is its own key (AM10); a firing system's transverse string
    carries no axial text and the key set is the base's plus ``axial``."""
    s = _system('xz', True, lambda i, k: 1.0+0.0*i, lambda i, k: 0.5+0.2*k)
    d = s.describe()
    n = _system('xz', False, lambda i, k: 1.0+0.0*i, lambda i, k: 0.5+0.0*k).describe()
    assert set(d) == set(n) | {'axial'}
    ks = list(d)
    assert ks[ks.index('axial')-1] == 'transverse' and ks[ks.index('axial')+1] == 'response'
    assert d['axial'] == AXIAL_LITERAL
    assert json.dumps(d)[json.dumps(d).index('"transverse"'):].count('"axial"') == 1
    assert 'axial' not in n
    assert 'axial widths' not in d['transverse'] and fv2d.AXIAL_K_CLAUSE not in d['transverse']
    assert d['transverse'] == n['transverse']
    assert d['axial'].startswith('column blocks flowing.coupled_block_arrays on the z mesh')
    assert 'axial widths' in d['axial'] and 'column widths' not in d['axial']
    # JSON-serializable string
    json.dumps(d['axial'])


def test_adjudicator_case_block_axial_coupling_is_minus_k_over_dz0():
    """Graded z, D_z jump at face 0: some entry of block(0) in column 0 equals
    -K/dz0 with K = 2 D0 D1/(dz0 D1 + dz1 D0)."""
    s = _system('xz', True, lambda i, k: 1.0+0.0*i, lambda i, k: 0.5+0.5*(k >= 1))
    dz = np.asarray(s.grid.z_mesh.cell_widths, float)
    D0, D1 = 0.5, 1.0
    K = 2*D0*D1/(dz[0]*D1+dz[1]*D0)
    B = np.asarray(s.block(0.0).todense())
    vals = np.real(B[: 4*NZ, : 4*NZ]).ravel()
    assert np.any(np.isclose(vals, -K/dz[0], rtol=1e-12, atol=0.0))
    assert _has(s)

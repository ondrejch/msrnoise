"""TASK-20261201-01 R4b2a: the 'rz' layout of ``msrnoise.surrogate`` (D9 (i)-(iii) of
the R4b2 addendum; criteria B2a-3 and B2a-4 and the library mutants of B2a-7).

Written from the card (the R4b2a section and the addendum's design D1-D9) and the
committed library (7f1143d2); the implementer's drivers, evidence and transcript were
not read, only its mutant list. Every reference is this module's own:

* the region map r = iz N_r + ir, written as explicit loops over (ir, iz, a, b) with
  coefficients that encode (ir, iz, g) in their digits, so a transposed map, a ring cut
  by m_z or a swapped D/D_z is visible entry by entry;
* the ring sub-edges by this module's arithmetic (r_i + a w_i), the ring edges exact;
  the axial mesh against the 'z' layout's ``cell_arrays`` of a 'z' set on the same z
  edges (D9 (ii): "cut as cell_arrays cuts them");
* fv2d as the oracle of the cell route: a uniform 'rz' set gives the medium path's
  blocks bit for bit (R4b1's B1-1 route), D_z = D gives the isotropic blocks bit for
  bit (R4b2-0's B2-0-1 identity), and a heterogeneous anisotropic set's
  ``cell_values`` and production by region are read back against the set;
* the on-disk refusals by this module's own npz and manifest writer (``_tamper``);
* the default paths: the npz sha256 of a 'z' and an 'xz' set pinned as written by
  the base library (master e778d14b, computed once by loading its blob), and the
  member sets of 'z' and 'xz' files (no r_edges_cm, no D_z).

No ``00runs/`` input; every test runs in the default suite (owl and CI). Kill map at
the end of this module.
"""
from __future__ import annotations

import ast
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest

from msrnoise import fv2d
from msrnoise import surrogate as sg

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'src' / 'msrnoise' / 'surrogate.py'

# D9 (i): the shape of the test set (N_r != N_z so a transposed map is visible)
R_EDGES = (0.0, 2.0, 5.0, 9.0)
Z_EDGES = (-10.0, -4.0, 8.0)
NR, NZ = len(R_EDGES) - 1, len(Z_EDGES) - 1
G, C = 2, 2

# The npz sha256 of the 'z' and 'xz' sets below as the base library writes them
# (master e778d14b's src/msrnoise/surrogate.py, sha256 f24c69ac..., loaded from its blob
# on 2026-12-09 in the test author's scratch): a 'z' or 'xz' file keeps its bytes.
BASE_Z_SHA256 = 'c12d1b26ffaa12fd725b520751118ec32f66d5e3f7001333ac1d119c8dc57496'
BASE_XZ_SHA256 = 'b52aad6a85f4cb52cbadcc2545430c80b7275b480552204b14d1710ee2781bf5'


def _hx(tag: str) -> str:
    return hashlib.sha256(tag.encode()).hexdigest()


def _provenance(n_sp: int = 2) -> dict:
    return {
        'generator': 'openmc.mgxs', 'openmc_version': '0.16.1-synthetic',
        'executable_sha256': _hx('exe'), 'libopenmc_sha256': _hx('lib'),
        'openmc_commit': '407ddfefc', 'build_record_sha256': _hx('build'),
        'deck_path': 'synthetic/deck', 'deck_sha256': _hx('deck'),
        'cross_sections': 'synthetic/cross_sections.xml',
        'cross_sections_sha256': _hx('xs'),
        'statepoint_sha256': [_hx(f'sp{i}') for i in range(n_sp)],
        'seeds': [2790 + i for i in range(n_sp)],
        'particles': 20000, 'batches': 60, 'inactive': 20,
        'mgxs': {'types': ['raw RZ tallies'], 'nu_scatter_row_column': 'outin'},
        'tallied_structure': 'CASMO-8', 'condensation': 'CASMO-2',
        'domain': {'mesh': [NR, 1, NZ], 'note': 'synthetic'},
        'truncation': {'dropped_flux_fraction': [1.0e-3, 2.0e-4]},
        'host': 'synthetic-host'}


def _code(ir, iz, g, base):
    """A coefficient whose digits name (ir, iz, g)."""
    return base * (1.0 + 0.1 * ir + 0.01 * iz + 0.001 * g)


def rz_arrays(uniform: bool = False, d_z: str | None = 'distinct', fission_everywhere=False):
    """The arrays of an 'rz' set on R_EDGES x Z_EDGES (R = NR NZ regions, region
    r = iz NR + ir; G = 2, C = 2). uniform: every region the region-0 values;
    d_z: None (isotropic), 'distinct' (D_z = 1.7 D + a code of its own, so a
    swapped direction is visible) or 'equal' (D_z = D, bitwise)."""
    R = NR * NZ
    D = np.empty((R, G))
    v = np.empty((R, G))
    sa = np.empty((R, G))
    nsf = np.empty((R, G))
    S = np.zeros((R, G, G))
    Dz = np.empty((R, G))
    for iz in range(NZ):
        for ir in range(NR):
            r = iz * NR + ir
            a, b = (0, 0) if uniform else (ir, iz)
            for g in range(G):
                D[r, g] = _code(a, b, g, (1.4, 0.8)[g])
                v[r, g] = _code(a, b, g, (1.8e+7, 4.0e+5)[g])
                sa[r, g] = _code(a, b, g, (2.0e-3, 1.7e-2)[g])
                fis = fission_everywhere or uniform or ir < NR - 1
                nsf[r, g] = _code(a, b, g, (1.0e-3, 2.4e-2)[g]) if fis else 0.0
                Dz[r, g] = _code(a, b, g, (2.3, 1.1)[g]) + 0.0123
            S[r, 1, 0] = _code(a, b, 0, 8.3e-3)          # down-scatter [to, from]
            S[r, 0, 1] = _code(a, b, 1, 1.0e-5)          # up-scatter
    fis_r = nsf.sum(axis=1) > 0
    out = dict(
        D=D, v=v, sigma_a=sa, sigma_t=sa + S.sum(axis=1), nu_sigma_f=nsf,
        chi_prompt=np.where(fis_r[:, None], np.array([[0.97, 0.03]]), np.array([[0.96, 0.04]])),
        scatter=S, flux=1.0 + D, fission_production=np.where(fis_r, 0.4, 0.0),
        beta=np.array([[2.1e-4, 1.9e-4], [1.4e-3, 1.2e-3]]),
        chi_delayed=np.array([[0.9, 0.1], [0.8, 0.2]]),
        lambda_=np.array([0.0124, 0.0305]),
        beta_region=np.where(fis_r[:, None, None], np.array([[[2.2e-4, 2.0e-4],
                                                              [1.5e-3, 1.3e-3]]]), 0.0),
        lambda_region=np.where(fis_r[:, None], np.array([[0.0125, 0.0306]]), 0.0),
        chi_fallback=~fis_r,
        group_edges_ev=np.array([2.0e+7, 0.625, 1.0e-5]),
        z_edges_cm=np.array(Z_EDGES), r_edges_cm=np.array(R_EDGES))
    if d_z == 'distinct':
        out['D_z'] = Dz
    elif d_z == 'equal':
        out['D_z'] = D.copy()
    for k in ('D', 'v', 'sigma_a', 'sigma_t', 'nu_sigma_f', 'scatter', 'flux', 'D_z'):
        if k in out:
            out[k + '_std'] = 1e-3 * np.abs(out[k])
    return out


def make(arrays: dict, layout: str = 'rz', module=sg) -> sg.SurrogateSet:
    return module.SurrogateSet(group_structure='CASMO-2', layout=layout,
                               provenance=_provenance(), **arrays)


def rz_set(**kw) -> sg.SurrogateSet:
    return make(rz_arrays(**kw))


def z_arrays() -> dict:
    """A 'z' set (R = 2 slices on Z_EDGES) made of the rz set's first ring."""
    a = rz_arrays(d_z=None)
    keep = [iz * NR for iz in range(NZ)]
    out = {}
    for k, val in a.items():
        if k in ('beta', 'chi_delayed', 'lambda_', 'group_edges_ev', 'z_edges_cm'):
            out[k] = val
        elif k == 'r_edges_cm':
            continue
        else:
            out[k] = val[keep]
    return out


def xz_arrays() -> dict:
    """An 'xz' set on x edges R_EDGES - 9 x Z_EDGES (region iz Nx + ix)."""
    a = rz_arrays(d_z=None)
    a.pop('r_edges_cm')
    a['x_edges_cm'] = np.array(R_EDGES) - 9.0
    return a


def _members(path: Path) -> set:
    with zipfile.ZipFile(path) as zf:
        return {n[:-4] for n in zf.namelist()}


# ======================================================================= D9 (i): layout and V1

def test_layouts_and_the_new_members_are_d9():
    """LAYOUTS gains 'rz'; D_z is appended at the end of the stat arrays as an
    optional ('RG', 'positive') array; r_edges_cm is a meta array."""
    assert sg.LAYOUTS == ('z', 'xz', 'rz')
    assert sg._STAT_ARRAYS[-1] == ('D_z', 'RG', 'positive')
    assert [k for k, _, _ in sg._STAT_ARRAYS[:-1]][-2:] == ['axial_current', 'transverse_leakage']
    assert 'D_z' in sg._OPTIONAL and 'r_edges_cm' in sg._META_ARRAYS


def test_surrogate_imports_no_fv2d():
    """D9 (ii): surrogate.py imports no fv2d (syntax tree of the committed file)."""
    tree = ast.parse(SRC.read_text())
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            names |= {node.module or ''} | {a.name for a in node.names}
    assert not [n for n in names if 'fv2d' in n], names


def _refuse(arrays, match, layout='rz'):
    with pytest.raises(ValueError, match=match):
        make(arrays, layout)


def test_v1_accepts_the_rz_set_with_and_without_d_z():
    for d_z in ('distinct', None, 'equal'):
        s = rz_set(d_z=d_z)
        assert s.layout == 'rz' and s.n_regions == NR * NZ
        assert np.array_equal(s.r_edges_cm, R_EDGES)
        assert (s.D_z is None) == (d_z is None)


@pytest.mark.parametrize('case', ['missing', 'first 1e-12', 'first -1e-300', 'first 0.5',
                                  'nr*nz != R', 'not increasing', 'repeated edge', 'nan edge',
                                  'inf edge', '2-D', 'one entry'])
def test_v1_refuses_bad_r_edges_on_rz(case):
    """V1 on 'rz': r_edges_cm required; r_edges_cm[0] exactly 0.0 (1e-12 is
    not the axis, MB2a-4); finite and strictly increasing (MI-15); N_r N_z =
    R; each with its message."""
    a = rz_arrays()
    re_ = np.array(R_EDGES)
    if case == 'missing':
        a.pop('r_edges_cm')
        match = "'rz' layout needs r_edges_cm"
    elif case.startswith('first'):
        re_[0] = float(case.split()[1])
        a['r_edges_cm'] = re_
        match = r'r_edges_cm\[0\] of the .rz. layout must be exactly 0\.0'
    elif case == 'nr*nz != R':
        a['r_edges_cm'] = np.array([0.0, 2.0, 5.0, 9.0, 12.0])
        match = r'N_r \* N_z = 4 \* 2 = 8 must equal the region count R = 6'
    elif case == 'not increasing':
        a['r_edges_cm'] = np.array([0.0, 5.0, 2.0, 9.0])
        match = 'r_edges_cm must be finite and strictly increasing'
    elif case == 'repeated edge':
        a['r_edges_cm'] = np.array([0.0, 5.0, 5.0, 9.0])
        match = 'r_edges_cm must be finite and strictly increasing'
    elif case == 'nan edge':
        a['r_edges_cm'] = np.array([0.0, 2.0, np.nan, 9.0])
        match = 'r_edges_cm holds NaN'
    elif case == 'inf edge':
        a['r_edges_cm'] = np.array([0.0, 2.0, 5.0, np.inf])
        match = 'r_edges_cm must be finite and strictly increasing'
    elif case == '2-D':
        a['r_edges_cm'] = np.array([R_EDGES])
        match = '1-D r_edges_cm and z_edges_cm'
    else:
        a['r_edges_cm'] = np.array([0.0])
        match = '1-D r_edges_cm and z_edges_cm'
    _refuse(a, match)


@pytest.mark.parametrize('key', ['x_edges_cm', 'axial_current', 'transverse_leakage'])
def test_v1_refuses_the_z_and_xz_members_on_rz(key):
    a = rz_arrays()
    R = NR * NZ
    a[key] = {'x_edges_cm': np.array(R_EDGES), 'axial_current': np.zeros((R + 1, G)),
              'transverse_leakage': np.zeros((R, G))}[key]
    _refuse(a, f"{key} is refused on the 'rz' layout")


@pytest.mark.parametrize('layout', ['z', 'xz'])
@pytest.mark.parametrize('key', ['r_edges_cm', 'D_z'])
def test_v1_refuses_rz_members_on_z_and_xz(layout, key):
    """r_edges_cm and D_z belong to 'rz' only (MB2a-15: D_z in a 'z' set)."""
    a = z_arrays() if layout == 'z' else xz_arrays()
    R = a['D'].shape[0]
    if key == 'r_edges_cm':
        a['r_edges_cm'] = np.array([0.0, 1.0])
        match = "r_edges_cm belongs to the 'rz' layout only"
    else:
        a['D_z'] = np.full((R, G), 1.0)
        match = "D_z \\(the axial diffusion coefficient\\) belongs to the 'rz'"
    make(z_arrays() if layout == 'z' else xz_arrays(), layout)     # valid without it
    _refuse(a, match, layout)


@pytest.mark.parametrize('bad', ['zero', 'negative', 'nan', 'inf', 'shape', 'std without'])
def test_v1_d_z_is_positive_finite_rg(bad):
    a = rz_arrays()
    if bad == 'zero':
        a['D_z'][3, 1] = 0.0
    elif bad == 'negative':
        a['D_z'][0, 0] = -1e-3
    elif bad == 'nan':
        a['D_z'][5, 0] = np.nan
    elif bad == 'inf':
        a['D_z'][2, 1] = np.inf
    elif bad == 'shape':
        a['D_z'] = a['D_z'][:, :1]
        a['D_z_std'] = a['D_z_std'][:, :1]
    else:
        a.pop('D_z')
    with pytest.raises(ValueError):
        make(a)


# ======================================================================= write / read

def test_write_read_round_trip_with_and_without_d_z(tmp_path):
    """write/read bitwise, read(...).sha256 == set.sha256, and the npz holds
    r_edges_cm (MB2a-8) and D_z, D_z_std only when the set has D_z."""
    for d_z in ('distinct', None):
        s = rz_set(d_z=d_z)
        d = tmp_path / f'rz_{d_z}'
        man = s.write(d)
        t = sg.read(d)
        assert t.sha256 == s.sha256 == man['surrogate_sha256']
        assert t.layout == 'rz'
        ta = t.arrays()
        assert set(ta) == set(s.arrays())
        for name, arr in s.arrays().items():
            got = ta[name]
            assert got.dtype == arr.dtype and got.shape == arr.shape
            assert got.tobytes() == arr.tobytes(), name
        mem = _members(d / 'surrogate.npz')
        assert 'r_edges_cm' in mem
        assert ({'D_z', 'D_z_std'} <= mem) == (d_z is not None)
        assert ('D_z' in mem) == (d_z is not None)
        assert np.array_equal(t.r_edges_cm, R_EDGES)
        # a second write of the read set gives the same bytes
        t.write(tmp_path / f'again_{d_z}')
        assert (tmp_path / f'again_{d_z}' / 'surrogate.npz').read_bytes() == (
            d / 'surrogate.npz').read_bytes()


def test_z_and_xz_files_keep_their_bytes_and_members(tmp_path):
    """Every 'z' and 'xz' file stays byte-identical (r_edges_cm and D_z are
    written only when present): the npz sha256 of a 'z' and an 'xz' set equal
    the base library's, and their members name no rz array."""
    z = make(z_arrays(), 'z')
    xz = make(xz_arrays(), 'xz')
    z.write(tmp_path / 'z')
    xz.write(tmp_path / 'xz')
    for d in ('z', 'xz'):
        mem = _members(tmp_path / d / 'surrogate.npz')
        assert not mem & {'r_edges_cm', 'D_z', 'D_z_std'}, mem
    assert z.sha256 == BASE_Z_SHA256
    assert xz.sha256 == BASE_XZ_SHA256


def _tamper(src: Path, dst: Path, *, drop=(), add=None, meta=None) -> Path:
    """Rewrite an artifact with members dropped or added and metadata keys
    changed; the manifest's arrays table, file sha256 and label recomputed
    (this module's own writer), so read() reaches the set's validation."""
    with zipfile.ZipFile(src / 'surrogate.npz') as zf:
        members = {n[:-4]: np.lib.format.read_array(io.BytesIO(zf.read(n)), allow_pickle=False)
                   for n in zf.namelist()}
    md = json.loads(str(members.pop('metadata')[()]))
    for k in drop:
        members.pop(k)
    members.update(add or {})
    md.update(meta or {})
    members['metadata'] = np.array(json.dumps(md))
    dst.mkdir(parents=True)
    np.savez(dst / 'surrogate.npz', **members)
    raw = (dst / 'surrogate.npz').read_bytes()
    man = json.loads((src / 'manifest.json').read_text())
    table = {}
    with zipfile.ZipFile(dst / 'surrogate.npz') as zf:
        for n in zf.namelist():
            data = zf.read(n)
            arr = np.lib.format.read_array(io.BytesIO(data), allow_pickle=False)
            table[n[:-4]] = dict(sha256=hashlib.sha256(data).hexdigest(),
                                 shape=list(arr.shape), dtype=arr.dtype.str)
    sha = hashlib.sha256(raw).hexdigest()
    man.update(surrogate_sha256=sha, arrays=table, metadata=md)
    man['labels']['surrogate_sha256'] = sha
    (dst / 'manifest.json').write_text(json.dumps(man, indent=2))
    return dst


def test_tamper_writer_is_faithful(tmp_path):
    """Control: the tamper writer with no change gives a file that reads."""
    s = rz_set()
    s.write(tmp_path / 'a')
    t = sg.read(_tamper(tmp_path / 'a', tmp_path / 'b'))
    assert np.array_equal(t.D_z, s.D_z) and np.array_equal(t.r_edges_cm, s.r_edges_cm)


@pytest.mark.parametrize('case', ['rz without r_edges_cm', 'z with r_edges_cm',
                                  'rz r_edges_cm[0] != 0', 'rz nr*nz != R', 'z with D_z',
                                  'xz with D_z'])
def test_read_refuses_bad_rz_files(tmp_path, case):
    """B2a-3: read refuses an 'rz' file without r_edges_cm, a 'z' file with
    one, r_edges_cm[0] != 0.0, N_r N_z != R, a 'z' or 'xz' file with D_z;
    each by the set's V1 message."""
    R = NR * NZ
    if case.startswith('rz'):
        rz_set().write(tmp_path / 'src')
        if case == 'rz without r_edges_cm':
            kw, match = dict(drop=('r_edges_cm',)), "'rz' layout needs r_edges_cm"
        elif case == 'rz r_edges_cm[0] != 0':
            kw = dict(add={'r_edges_cm': np.array([1e-12, 2.0, 5.0, 9.0])})
            match = 'must be exactly 0.0'
        else:
            kw = dict(add={'r_edges_cm': np.array([0.0, 2.0, 5.0, 9.0, 12.0])})
            match = 'must equal the region count R = 6'
    elif case == 'z with r_edges_cm':
        make(z_arrays(), 'z').write(tmp_path / 'src')
        kw, match = dict(add={'r_edges_cm': np.array([0.0, 1.0, 2.0])}), \
            "r_edges_cm belongs to the 'rz' layout only"
    else:
        lay = case.split()[0]
        make(z_arrays() if lay == 'z' else xz_arrays(), lay).write(tmp_path / 'src')
        n = NZ if lay == 'z' else R
        kw = dict(add={'D_z': np.ones((n, G)), 'D_z_std': np.zeros((n, G))})
        match = 'D_z \\(the axial diffusion coefficient\\) belongs'
    with pytest.raises(ValueError, match=match):
        sg.read(_tamper(tmp_path / 'src', tmp_path / 'bad', **kw))


# ======================================================================= D9 (iii): z-only methods

def _z_only_calls(s):
    mesh = sg.Mesh1D(np.array([1.0]), np.array([2.0]), 2.0)
    return {
        'regions': lambda: s.regions(0.0),
        'basis_state': lambda: s.basis_state(mesh, np.ones(1), 0.0),
        'static_state': lambda: sg.static_state(s, 4),
        'flowing_state': lambda: sg.flowing_state(s, 4, u=10.0, loop_time_s=5.0),
        'static_comparison': lambda: sg.static_comparison(s, [], 1.0),
        'slab_window': lambda: sg.slab_window(s),
        'default_modes': lambda: sg.default_modes(s, [(0.0, 1.0)]),
        'default_detectors': lambda: sg.default_detectors(s, [(0.0, 1.0)]),
        'noise_kernel': lambda: sg.noise_kernel(s, None, [], [], [1.0]),
        'with_plane_homogenization': lambda: sg.with_plane_homogenization(s, 'nowhere.npz'),
    }


@pytest.mark.parametrize('name', list(_z_only_calls(None)))
def test_every_z_only_method_refuses_an_rz_set(name):
    """D9 (iii): every 'z'-only adapter refuses 'rz' as it refuses 'xz'."""
    s = rz_set()
    with pytest.raises(ValueError, match="defined for the 'z' layout only \\(this set is 'rz'\\)"):
        _z_only_calls(s)[name]()
    x = make(xz_arrays(), 'xz')
    with pytest.raises(ValueError, match="defined for the 'z' layout only \\(this set is 'xz'\\)"):
        _z_only_calls(x)[name]()


def test_cell_arrays_refuses_rz_naming_cell_arrays_rz():
    with pytest.raises(ValueError, match=r"'rz' set gives its fv2d inputs by cell_arrays_rz"):
        rz_set().cell_arrays(4, 0.0)


@pytest.mark.parametrize('layout', ['z', 'xz'])
def test_cell_arrays_rz_refuses_z_and_xz(layout):
    s = make(z_arrays() if layout == 'z' else xz_arrays(), layout)
    with pytest.raises(ValueError, match=f"cell_arrays_rz\\(\\) is defined for the 'rz' layout "
                                         f"only \\(this set is '{layout}'"):
        s.cell_arrays_rz(1, 1)


@pytest.mark.parametrize('m', [0, -1, 1.0, True, '2', None])
def test_cell_arrays_rz_refuses_non_positive_integers(m):
    s = rz_set()
    with pytest.raises(ValueError, match='must be a positive integer'):
        s.cell_arrays_rz(m, 1)
    with pytest.raises(ValueError, match='must be a positive integer'):
        s.cell_arrays_rz(1, m)


def test_material_set_and_yaml_take_an_rz_region_and_name_it():
    """material_set and material_yaml take an 'rz' region; the YAML comment
    names its ring and slice with their r and z bounds (region r = iz N_r +
    ir)."""
    s = rz_set(d_z=None, fission_everywhere=True)
    for iz in range(NZ):
        for ir in range(NR):
            r = iz * NR + ir
            data = s.material_set(r, 0.0)
            assert data['medium']['D'] == s.D[r].tolist()
            text = s.material_yaml(r)
            want = (f"'rz' ring {ir} r = [{sg._yaml_float(R_EDGES[ir])}, "
                    f"{sg._yaml_float(R_EDGES[ir + 1])}] cm, slice {iz} z = "
                    f"[{sg._yaml_float(Z_EDGES[iz])}, {sg._yaml_float(Z_EDGES[iz + 1])}] cm")
            assert want in text, (r, text.splitlines()[:3])


@pytest.mark.parametrize('what', ['material_set', 'material_yaml'])
def test_material_set_and_yaml_refuse_a_set_with_d_z(what):
    s = rz_set(d_z='distinct', fission_everywhere=True)
    with pytest.raises(ValueError, match='cell_arrays_rz'):
        getattr(s, what)(0)
    # the same set without D_z is accepted
    getattr(rz_set(d_z=None, fission_everywhere=True), what)(0)


# ======================================================================= D9 (ii): cell_arrays_rz

@pytest.mark.parametrize('m_r,m_z', [(1, 1), (3, 2), (2, 5)])
def test_cell_arrays_rz_edges_and_axial_mesh(m_r, m_z):
    """r_edges: each ring cut into m_r equal widths (MB2a-3: never by m_z),
    first 0.0, ring edges and the last edge exact; z_mesh: the 'z' layout's
    cell_arrays mesh on the same z edges, bit for bit."""
    s = rz_set()
    out = s.cell_arrays_rz(m_r, m_z)
    re_ = out['r_edges']
    assert re_.shape == (NR * m_r + 1,)
    assert re_[0] == 0.0 and re_[-1] == R_EDGES[-1]
    for i in range(NR + 1):
        assert re_[i * m_r] == R_EDGES[i]
    for i in range(NR):
        w = (R_EDGES[i + 1] - R_EDGES[i]) / m_r
        for a in range(m_r):
            assert re_[i * m_r + a] == R_EDGES[i] + a * w
    assert np.all(np.diff(re_) > 0)
    zm = out['z_mesh']
    ref = make(z_arrays(), 'z').cell_arrays(m_z, 0.0)['mesh']
    assert np.asarray(zm.cell_widths).tobytes() == np.asarray(ref.cell_widths).tobytes()
    assert np.asarray(zm.cell_centers).tobytes() == np.asarray(ref.cell_centers).tobytes()
    assert zm.length == ref.length == Z_EDGES[-1] - Z_EDGES[0]
    assert out['groups'] == G


@pytest.mark.parametrize('m_r,m_z', [(1, 1), (3, 2), (2, 3)])
@pytest.mark.parametrize('d_z', ['distinct', None])
def test_cell_arrays_rz_index_map_bitwise(m_r, m_z, d_z):
    """cells[k][g, ir m_r + a, iz m_z + b] = k[iz N_r + ir, g] bitwise for D,
    v, sigma_a, nu_sigma_f, chi_prompt and D_z (only with D_z; D and D_z
    never swapped, MB2a-12); scatter [to, from, column, axial cell]; region
    (n_r, n_z) = iz N_r + ir (MI-14). Explicit loops, coefficients encoding
    (ir, iz, g)."""
    s = rz_set(d_z=d_z)
    out = s.cell_arrays_rz(m_r, m_z)
    cells = out['cells']
    keys = {'D': s.D, 'v': s.v, 'sigma_a': s.sigma_a, 'nu_sigma_f': s.nu_sigma_f,
            'chi_prompt': s.chi_prompt}
    if d_z is not None:
        keys['D_z'] = s.D_z
    assert set(cells) == set(keys) | {'scatter'}
    n_r, n_z = NR * m_r, NZ * m_z
    assert out['region'].shape == (n_r, n_z)
    for k, src in keys.items():
        assert cells[k].shape == (G, n_r, n_z) and cells[k].dtype == np.float64, k
    assert cells['scatter'].shape == (G, G, n_r, n_z)
    for ir in range(NR):
        for iz in range(NZ):
            r = iz * NR + ir
            for a in range(m_r):
                for b in range(m_z):
                    i, k_ = ir * m_r + a, iz * m_z + b
                    assert out['region'][i, k_] == r
                    for key, src in keys.items():
                        for g in range(G):
                            assert cells[key][g, i, k_] == src[r, g], (key, ir, iz, g)
                    for to in range(G):
                        for fr in range(G):
                            assert cells['scatter'][to, fr, i, k_] == s.scatter[r, to, fr]
    if d_z is not None:
        assert not np.array_equal(cells['D'], cells['D_z'])


# ======================================================================= fv2d through the surrogate

def _grid(out):
    return fv2d.grid_rz(float(out['r_edges'][-1]), r_edges=out['r_edges'],
                        z_mesh=out['z_mesh'])


def _medium(s, r=0, u=20.0):
    return dict(D=s.D[r].tolist(), v=s.v[r].tolist(), sigma_a=s.sigma_a[r].tolist(),
                nu_sigma_f=s.nu_sigma_f[r].tolist(), scatter=s.scatter[r].tolist(),
                chi_prompt=s.chi_prompt[r].tolist(), u=u)


KW = dict(verified_band_rad_s=(0.1, 1e3))


def _dense(A):
    return np.asarray(A.todense())


def _same_blocks(a, b):
    for x, y in ((a.removal_block(), b.removal_block()), (a.fission_block(), b.fission_block()),
                 (a.block(0.7), b.block(0.7)), (a.block(0.7, order=2), b.block(0.7, order=2))):
        assert (_dense(x) == _dense(y)).all()
    assert a.nu_scale == b.nu_scale and a.k1 == b.k1
    assert np.array_equal(a.eigenvalues, b.eigenvalues)


def test_uniform_rz_set_gives_the_medium_path_bitwise():
    """B2a-4: a set without D_z uniform in every cell: system_2d(cells=...)
    of cell_arrays_rz equals the medium path bit for bit (R4b1's B1-1)."""
    s = rz_set(uniform=True, d_z=None)
    out = s.cell_arrays_rz(2, 3)
    grid = _grid(out)
    pre = s.precursors()
    m = fv2d.system_2d(grid, 20.0, 'open', _medium(s), pre, **KW)
    c = fv2d.system_2d(grid, 20.0, 'open', None, pre, cells=out['cells'], **KW)
    assert c.per_cell and not c.anisotropic
    _same_blocks(m, c)


def test_d_z_equal_d_gives_the_isotropic_arrays_bitwise():
    """B2a-4: the same uniform set with D_z = D gives the isotropic system's
    arrays bit for bit (B2-0-1's identity through the surrogate)."""
    s0 = rz_set(uniform=True, d_z=None)
    s1 = rz_set(uniform=True, d_z='equal')
    o0, o1 = s0.cell_arrays_rz(2, 3), s1.cell_arrays_rz(2, 3)
    assert 'D_z' in o1['cells'] and 'D_z' not in o0['cells']
    pre = s0.precursors()
    a = fv2d.system_2d(_grid(o0), 20.0, 'open', None, pre, cells=o0['cells'], **KW)
    b = fv2d.system_2d(_grid(o1), 20.0, 'open', None, pre, cells=o1['cells'], **KW)
    assert b.anisotropic and not a.anisotropic
    _same_blocks(a, b)


def test_heterogeneous_anisotropic_set_through_fv2d():
    """B2a-4: on a heterogeneous anisotropic set the system's cell_values('D')
    and cell_values('D_z') are the set's D and D_z under the index map (D
    radial, D_z axial: a swap is visible), and the production by region
    (subcells summed) sums to System2D.production within 1e-14 relative."""
    s = rz_set(d_z='distinct', fission_everywhere=True)
    m_r, m_z = 2, 3
    out = s.cell_arrays_rz(m_r, m_z)
    sysm = fv2d.system_2d(_grid(out), 1e-8, 'open', None, s.precursors(), cells=out['cells'],
                          **KW)
    Dc, Dzc = sysm.cell_values('D'), sysm.cell_values('D_z')
    for ir in range(NR):
        for iz in range(NZ):
            r = iz * NR + ir
            for g in range(G):
                blk = (g, slice(ir * m_r, (ir + 1) * m_r), slice(iz * m_z, (iz + 1) * m_z))
                assert np.all(Dc[blk] == s.D[r, g]) and np.all(Dzc[blk] == s.D_z[r, g])
    phi = sysm.phi0
    V = sysm.grid.volumes()
    nsf = sysm.critical_nu_sigma_f
    per_region = np.zeros(NR * NZ)
    for i in range(NR * m_r):
        for k in range(NZ * m_z):
            per_region[out['region'][i, k]] += sum(nsf[g, i, k] * phi[g, i, k] * V[i, k]
                                                   for g in range(G))
    total = sysm.production(phi)
    assert abs(per_region.sum() - total) <= 1e-14 * abs(total)
    assert np.all(per_region > 0)


# ======================================================================= kill map
# Library mutants (card B2a-7 and the implementer's MI list), each with the tests
# that kill it in the default suite:
#   MB2a-3  cell_arrays_rz cutting rings by m_z: test_cell_arrays_rz_edges_and_axial_mesh
#           [(3, 2), (2, 5)], test_cell_arrays_rz_index_map_bitwise, the fv2d tests
#   MB2a-4  r_edges_cm[0] = 1e-12 accepted: test_v1_refuses_bad_r_edges_on_rz[first 1e-12],
#           test_read_refuses_bad_rz_files[rz r_edges_cm[0] != 0]
#   MB2a-8  write dropping r_edges_cm: test_write_read_round_trip_with_and_without_d_z
#   MB2a-12 cell_arrays_rz giving D4' as D_z: test_cell_arrays_rz_index_map_bitwise[distinct],
#           test_heterogeneous_anisotropic_set_through_fv2d
#   MB2a-15 D_z written into a 'z' set: test_v1_refuses_rz_members_on_z_and_xz[D_z-z],
#           test_read_refuses_bad_rz_files[z with D_z]; the tool's side:
#           tests/test_mgxs_surrogate_rz.py (the export of the 'z' sets)
#   MI-14   region map ir N_z + iz: test_cell_arrays_rz_index_map_bitwise, the fv2d tests
#   MI-15   strictly-increasing r_edges_cm dropped: test_v1_refuses_bad_r_edges_on_rz
#           [not increasing, repeated edge]
# The test author's own (run on exports of 7f1143d2, 2026-12-09):
#   OM-5    the last ring sub-edge not exactly r_edges_cm[-1]:
#           test_cell_arrays_rz_edges_and_axial_mesh
#   OM-6    V1's N_r N_z == R check dropped: test_v1_refuses_bad_r_edges_on_rz[nr*nz != R],
#           test_read_refuses_bad_rz_files[rz nr*nz != R]

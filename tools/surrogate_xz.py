"""The x-z diffusion surrogate of the TRIGA core from the P4c3 XZ tallies, a confirming test of
the P9d1 attribution -- card TASK-20261015-01, P9d2, as fixed by the card's "Addendum
2026-12-01: P9d" (owner: OQ-90 to OQ-98 defaults, "Accept all defaults").

The 1-D surrogate homogenizes each plane over the whole 180 x 180 cm slice, so its importance is
radially flat. This tool builds the x-z model that resolves x (y stays homogenized, no y-leakage
term) from the five P4c3 replicas' XZ arrays, and its 1-D control from the same data merged over
x, and reads how much of the beta_eff/beta and Lambda gaps to the TFM operator resolving x
removes (f_beta, f_Lambda). A diagnostic of reductions of one CE model, not a validation; the
surrogate of record is unchanged.

Definitions (card D-x1 to D-x9; fixed before any result):
  D-x1  CASMO-4 (judged), CASMO-2 (spectrum control V-x8), CASMO-8 (reported); native 4 cm bins
        ix 2..42 (x [-82, 82] cm), iz 5..34 (z [-60, 60] cm); XZ region r = iz 45 + ix.
  D-x2  ratio of sums over the replicas (and bins when merged), weight the group's tracklength
        flux (scatter[to, from] by its source group), chi_p by chi_denominator, G0 chi_p in a
        bin without fission; a (bin, group) with zero pooled flux from the smallest centred
        window (half-width 1, 2, 4, 8, clipped at the domain) with positive flux.
  D-x3  D = 1/(3 sigma_t,b tau), tau = sum phi/(3 D) / sum sigma_t phi (terms with phi = 0
        dropped), native when tau > 0 and its delete-one jackknife relative se <= 0.05, else the
        first window of half-width 1, 2, 4, 8 that passes; no level passes: stop.
  D-x4  beta, chi_d, lambda of the z set of record of the same structure.
  D-x5  each bin cut into m x m cells, m in 1, 2, 4; per column flowing.coupled_block_arrays (u
        = STAGNANT_U, open inlet, zero-flux z faces), the transverse coupling on the flux rows
        as fv2d's (harmonic-mean D_f, D_f/(c_(i+1) - c_i)/V_i), x faces reflecting; fv2d's
        unknown order (i (G + C) + f) n_z + k.
  D-x6  control: one column per row, every coefficient merged over the row's 41 bins by D-x2,
        D = 1/(3 Sigma_tr), x faces reflecting.
  D-x7  lambda_mode's method on the 2-D blocks (ARPACK nev 3, tol 0, v0 ones on -A0^-1 B; the
        adjoint by the transposed solve, trans='T'); the reduction of surrogate_tfm with V = dx
        dz; gamma = beta_eff / beta_pw.
  D-x8  f_beta = ln(gamma_xz/gamma_ctrl)/ln(gamma_T/gamma_ctrl), f_Lambda = ln(Lambda_ctrl/
        Lambda_xz)/ln(Lambda_ctrl/Lambda_T); se from the delete-one jackknife of the whole build
        over the five replicas at m = 2 (D-x3 levels fixed) and the target part by the delta
        method, in quadrature.
  D-x9  the whole-core relative fission mode and the production detector, forward route,
        theta = (K + direct)/R0 on the P9 run's 61 omegas against the TFM stats mean.

Subcommands:
  run            --output-dir <fresh> (--host-label TEXT | --chunk i/2) [--root ROOT] [--smoke]:
                 chunk 0 is V-x1 to V-x3, the statics (CASMO-4, -2, -8; x-z and control; m = 1,
                 2, 4) and the CASMO-4 jackknife at m = 2; chunk 1 the kernels (CASMO-4 x-z at
                 m = 2 on the 61 omegas and m = 4 on the 12 table omegas, the control at m = 2 on
                 the 61). --host-label runs both chunks in one process. Outputs chunk<i>.npz
                 (every computed value) and chunk<i>.json (no computed float, so it is bitwise
                 on every kernel); chunk-driver.json (chunk mode) or driver.json holds walls,
                 memory, kernel and threads. --smoke sets every m to 1 and the kernels to the 12
                 table omegas: never of record.
  summary        --runs DIR... --chunk-records FILE... [--overlap-runs DIR --overlap-chunk-record
                 FILE] --output-dir <fresh>: judges V-x0 (as recorded) to V-x9 and C-x1 to C-x3
                 and writes the readings (summary.json, summary.npz, manifest.json last).
  tolerance-spec --out <new file>: the overlap's spec for pytest_job gather (V-x9): every
                 chunk-0 npz key, floats {"rel": 1e-9}, integers and flags 'equal'.

Exit codes: 0 done (every judged item passes); 1 a judged item fails or is not evaluated, the
record written; 2 invalid input or any other error (a pin mismatch V-x0, a refusal, a D-x3
window failure, a non-fresh --output-dir included; no manifest written).

Standalone: imports surrogate_tfm (pins, reduction's definitions, tfm_block, locate) and
msrnoise (flowing, perturbations, surrogate, mesh, fv2d for V-x2, tfm.compare), numpy, scipy;
nothing imports this file. No change under src/ (OQ-90).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import scipy
import scipy.sparse as sp
import scipy.sparse.linalg as spla

_TOOLS = Path(__file__).resolve().parent
if str(_TOOLS) not in sys.path:
    sys.path.insert(0, str(_TOOLS))

import surrogate_tfm as T  # noqa: E402  (pins, reduction's definitions, tfm_block, locate)

import msrnoise  # noqa: E402
from msrnoise import flowing, fv2d, perturbations, surrogate as S  # noqa: E402
from msrnoise.mesh import Mesh1D, slab_1d  # noqa: E402
from msrnoise.tfm import compare as C  # noqa: E402

TOOL = 'tools/surrogate_xz.py'
REPO = Path(__file__).resolve().parents[1]
CARD = 'TASK-20261015-01 P9d2 (addendum 2026-12-01)'
EXIT_DONE, EXIT_FAIL, EXIT_INVALID = 0, 1, 2
Refusal = T.Refusal
WORDING = ('the x-z surrogate is a diagnostic: a common-cause comparison of reductions of one '
           'CE model (P4c3 XZ tallies and the TFM-B P3 exports share the deck and the data), not '
           'a validation; the surrogate of record is unchanged')

# ---- pins (V-x0; card facts 4, 7, 8 and the P9d1r record) -------------------------------
P4C3_REPLICAS = T.P4C3_REPLICA_SHA256                       # {seed: sha256}, fact 4
P4C3_EXPORT_DIR = T.P4C3_RECORD + '/export_record'
SET_NAMES = ('casmo-4', 'casmo-2', 'casmo-8')                # judged, control V-x8, reported
STRUCTURE = {'casmo-2': 'CASMO-2', 'casmo-4': 'CASMO-4', 'casmo-8': 'CASMO-8'}
JUDGED, SPECTRUM_CONTROL = 'casmo-4', 'casmo-2'
P9_COMPARE = T.P9_RECORD + '/compare/native/compare.npz'
P9_COMPARE_SHA256 = T.P9_COMPARE_NPZ_SHA256['native']
P9_TFM_MANIFEST = T.P9_RECORD + '/tfm_layers/manifest.json'
P9_TFM_MANIFEST_SHA256 = T.P9_TFM_MANIFEST_SHA256
P9_TFM_NPZ = T.P9_RECORD + '/tfm_layers/tfm_kernel.npz'
P9_TFM_NPZ_SHA256 = T.P9_TFM_NPZ_SHA256
P9C_CF = T.P9C_RECORD + '/' + T.P9C_CF_JSON
P9C_CF_SHA256 = T.P9C_CF_JSON_SHA256
P9D1R_RECORD = '00runs/wp2_surrogate/2026-12-01/p9d1'
P9D1R_MANIFEST_SHA256 = 'd9ef96aae9ce8ded8154d6a5f5aaf617b826d3ef2625fc27c5106289839ec8b2'
P9D1R_ATTR_JSON = 'attribution/native/attribution.json'
P9D1R_ATTR_JSON_SHA256 = '47cae7a9c7727215b09bb7e4085228fb2f4223f8c6d858a6c0f0443090fceee6'
P9D1R_ATTR_NPZ = 'attribution/native/attribution.npz'
P9D1R_ATTR_NPZ_SHA256 = '8ae619655ec552122e2f6ff4c1773b6c18cc80a08ab0491be6259439f2304650'
RECORD_1D_GAMMA, RECORD_1D_LAMBDA_S = 1.03203, 125.382e-6   # the card's V-x6 values (rounded)

# ---- the XZ mesh and the domain (D-x1) --------------------------------------------------
XZ_NX, XZ_NZ = 45, 40
XZ_LOWER = (-90.0, -80.0)
PITCH_CM = 4.0
IX0, IX1 = 2, 42                       # columns ix 2..42: x [-82, 82] cm
IZ0, IZ1 = 5, 34                       # rows iz 5..34: z [-60, 60] cm
NXD, NZD = IX1 - IX0 + 1, IZ1 - IZ0 + 1
WIDTH_CM, HEIGHT_CM = NXD*PITCH_CM, NZD*PITCH_CM
Z_PER_ROW = 2                          # V-x1: two 2 cm Z slices per 4 cm XZ row
N_REP = len(P4C3_REPLICAS)

# ---- rules (D-x2, D-x3) -----------------------------------------------------------------
HALF_WIDTHS = (1, 2, 4, 8)             # window half-widths in bins (level 1..4; level 0 native)
TAU_JK_REL_MAX = 0.05                  # accepted when the jackknife relative se <= this
M_LIST = (1, 2, 4)
M_JUDGED, M_JK, M_KERNEL = 4, 2, 2
M_ORACLE_1D = T.M_CELLS                # V-x3: cell_arrays(8, STAGNANT_U)
U = S.STAGNANT_U
FACES_Z = ('zero_flux', 'zero_flux')
ORACLE_BIN = (22, 20)                  # V-x2: (ix, iz) = x [-2, 2], z [0, 4] cm (judgment call)
ORACLE_GRID = (6, 8)                   # V-x2: nx, nz at m = 1 (4 cm cells)
ORACLE_OMEGAS = (0.0, 10.0)
ORACLE_BAND = (1e-2, 1e3)              # fv2d needs one; unused here
V3_COLUMN_CM = 4.0                     # V-x3: two identical 4 cm columns

# ---- tolerances (card V-x1 to V-x9; edges inclusive) ------------------------------------
VX1_RTOL = 1e-10
VX2_BLOCK_RTOL, VX2_K_RTOL = 1e-14, 1e-10
VX3_K_RTOL, VX3_RED_RTOL, VX3_THETA_RTOL = 1e-10, 1e-9, 1e-8
VX4_N_TOL, VX4_FORM_RTOL = 1e-12, 1e-8
VX5_ADJ_RTOL, VX5_CRIT_MAX = 1e-10, 1e-9
VX6_GAMMA_TOL, VX6_LAMBDA_TOL = 5e-3, 0.05
VX7_F_TOL = 0.03
VX8_LN_TOL = 2e-3
VX9_RTOL = 1e-9
CONFIRM = (0.25, 0.75)
REFUTE_MAX = 0.10
OVERSHOOT_MIN = 1.0
SE_F_MAX = 0.08
CX3_TOL = 1.3e-2
CX3_RANGE = (1e-2, 10**2.5)
CX3_N = 46
assert CX3_TOL == T.CF_TOL and CX3_N == T.CF_N_II   # C-x3 is surrogate_tfm.criterion's C-ii
OMEGA_RTOL = 1e-12
EIG_NEV, IMAG_RTOL = 3, 1e-12
UNITS = ('statics', 'kernels')         # chunk 0, chunk 1
MODELS = ('xz', 'ctrl')

DEFINITIONS = {
    'D-x1': ('structures CASMO-4 (judged), CASMO-2 (control V-x8), CASMO-8 (reported); native bins '
             'ix 2..42 (x [-82, 82] cm, 41 columns), iz 5..34 (z [-60, 60] cm, 30 rows), r = iz 45 '
             '+ ix (x fastest)'),
    'D-x2': ('c = sum c phi / sum phi over the replicas (and bins when merged), phi the group\'s '
             'tracklength flux (scatter[to, from] by phi[from]) for sigma_t, sigma_a, nu_sigma_f, '
             'scatter and 1/v (v = 1/pooled 1/v); chi_p by chi_denominator, G0 chi_p (by its '
             'denominator, same replicas) in a bin without fission; a (bin, group) with zero '
             'pooled flux takes sigma_t, sigma_a, nu_sigma_f, 1/v and scatter[:, g] from the '
             'smallest centred square window (half-width 1, 2, 4, 8 bins, clipped at the '
             'domain) with positive flux'),
    'D-x3': ('tau = sum phi/(3 D) / sum sigma_t phi over replicas (and window bins), terms with '
             'phi = 0 dropped; accepted when finite, > 0 and the delete-one jackknife se, '
             'sqrt((n - 1)/n sum (tau_(-k) - mean)^2), over |tau| <= 0.05; native first, then '
             'half-widths 1, 2, 4, 8 clipped at the domain; D = 1/(3 sigma_t,b tau); levels '
             'held fixed in the jackknife builds'),
    'D-x4': ('beta (C, G), chi_d, lambda of the z set of record of the structure '
             '(surrogate_tfm.SETS)'),
    'D-x5': ('bins cut into m x m cells (x mesh slab_1d(164, 41 m), z mesh slab_1d(120, 30 m)); '
             'per column flowing.coupled_block_arrays (per-cell scatter, u = STAGNANT_U, open '
             'inlet, zero-flux z faces); on the flux rows the transverse term T with D_f = '
             '2.0*D_i*D_(i+1)/(D_i+D_(i+1)), upper = D_f/(c_(i+1) - c_i)/V_i, lower = D_f/(c_(i+1) '
             '- c_i)/V_(i+1), diag[:-1] -= upper, diag[1:] -= lower, A = blocks - T; reflecting x '
             'faces add nothing; order (i (G + C) + f) n_z + k'),
    'D-x6': ('control: one column (164 cm) per z row, every coefficient a ratio of sums over the '
             'replicas and the row\'s 41 bins, D = 1/(3 Sigma_tr), Sigma_tr = sum phi/(3 D) / sum '
             'phi, no window; x faces reflecting; the same assembly'),
    'D-x7': ('k: dominant eigenvalue of -A0^-1 B (ARPACK eigs k = 3, LM, tol 0, v0 ones), B the '
             'part linear in nu_sigma_f (prompt fission and precursor production); adjoint by '
             "splu(A0).solve(., trans='T'); phi0 at unit production sum ns phi0 V = 1; psi0 the "
             'density y/V normalized <psi0, F x0> = 1; reduction: surrogate_tfm.reduction\'s '
             'formulas with V = dx dz; gamma = beta_eff / beta_pw'),
    'D-x8': ('gamma_T = beta_T (P9c targets) / mean s_r (P9d1r); Lambda_T = P9c targets '
             'Lambda_T_s; f_beta = ln(gamma_xz/gamma_ctrl)/ln(gamma_T/gamma_ctrl); f_Lambda = '
             'ln(Lambda_ctrl/Lambda_xz)/ln(Lambda_ctrl/Lambda_T); se_jk: delete-one jackknife of '
             'the x-z and control builds at m = 2 (targets fixed), sqrt((n - 1)/n sum (f_(-k) - '
             'mean)^2); se_target = |f/b| se(ln g_T,r) (beta), |f/b| se(ln Lambda_T,r) (Lambda), '
             'b the denominator logarithm, at m = 4, se = sd(ddof 1)/sqrt 5 of the per-replica '
             'logarithms (g_T,r = beta_T,r/s_r); se_f = sqrt(se_jk^2 + se_target^2)'),
    'D-x9': ('fission mode: perturbations.fission_forcing(ns phi0, 1, 1.0, prec, group=None, '
             'chi_prompt) per column, ns = nu_sigma_f/k; detector r = ns V on every cell; forward '
             'route (splu per omega); R0 = r . x0; direct = sum ns phi0 V; theta = (K + '
             'direct)/R0; r(w) = |theta|/|ref|, ref = P9 compare.npz tfm_mean_own[:, 10, 10]; PK '
             "compare.pk_transfer('production_scaling', 'production') with the state's beta_eff_i, "
             'the set\'s lambda_i and Lambda; self error |theta|/|PK| - 1; removed fraction '
             '(r_ctrl - r_xz)/(r_ctrl - 1) and against the 1-D record'),
    'interpretations': ('V-x2 bin ix 22, iz 20 (x [-2, 2], z [0, 4] cm): the card\'s z [-2, 2] is '
                        'not a bin of the 4 cm XZ mesh; V-x2 block compared at one nu scale (the '
                        'tool assembly with fv2d\'s critical nu_sigma_f), k from each own '
                        'eigen-solve; V-x1 per replica, structure, group and quantity, abs-max '
                        'relative over the 40 rows'),
}


# ---- small helpers ----------------------------------------------------------------------
sha256_file = T.sha256_file
jsonable = T.jsonable


def write_json(path: Path, obj) -> None:
    T.write_json(path, obj)


def _rel(a, b) -> float:
    """max |a - b| / max |b| (abs-max denominator); inf on a shape mismatch."""
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        return math.inf
    den = float(np.abs(b).max()) if b.size else 0.0
    num = float(np.abs(a - b).max()) if b.size else 0.0
    return num/den if den > 0 else (0.0 if num == 0 else math.inf)


def _git(tree: Path, *args):
    env = {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}
    try:
        r = subprocess.run(['git', '-C', str(tree), *args], capture_output=True, text=True,
                           env=env, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout.strip() if r.returncode == 0 else None


def provenance() -> dict:
    """Run provenance without host names or absolute paths."""
    from msrnoise import synthesis
    tree = Path(__file__).resolve().parents[1]
    status = _git(tree, 'status', '--porcelain', '--untracked-files=no')
    src = Path(msrnoise.__file__).resolve().parent
    return dict(tool=TOOL, tool_sha256=sha256_file(__file__),
                surrogate_tfm_sha256=sha256_file(T.__file__),
                head=_git(tree, 'rev-parse', 'HEAD'),
                tree_id=_git(tree, 'rev-parse', 'HEAD^{tree}'),
                dirty=None if status is None else bool(status),
                msrnoise_from_tree_src=bool(src == (tree/'src'/'msrnoise').resolve()),
                msrnoise_version=msrnoise.__version__,
                surrogate_sha256=sha256_file(src/'surrogate.py'),
                flowing_sha256=sha256_file(src/'flowing.py'),
                fv2d_sha256=sha256_file(src/'fv2d.py'),
                python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__,
                blas_kernel=list(synthesis._blas_kernel()),
                threads={k: os.environ.get(k) for k in (
                    'OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
                    'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'BLIS_NUM_THREADS',
                    'OPENBLAS_CORETYPE')},
                utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))


def _peak_rss_bytes() -> int:
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)*1024


# ======================================================================== pins (V-x0)
def _pinned(root: Path, relpath: str, sha: str, what: str) -> Path:
    p = Path(root)/relpath
    if not p.is_file():
        raise Refusal(f'{what}: {relpath} is missing under --root (V-x0)')
    got = sha256_file(p)
    if got != sha:
        raise Refusal(f'{what}: {relpath} sha256 {got} is not the pinned {sha} (V-x0)')
    return p


def pins(root: Path) -> dict:
    """V-x0: the five P4c3 replicas, the z sets, P9's compare.npz, tfm_layers/manifest.json and
    tfm_kernel.npz, P9c's counterfactual.json and P9d1r's manifest, attribution.json and
    attribution.npz. Refusal (exit 2) on any mismatch."""
    root = Path(root)
    reps = [_pinned(root, f'{P4C3_EXPORT_DIR}/replica_{seed}.npz', sha, f'P4c3 replica {seed}')
            for seed, sha in P4C3_REPLICAS.items()]
    sets = {n: T.load_set(root, n) for n in SET_NAMES}
    cmp_p = _pinned(root, P9_COMPARE, P9_COMPARE_SHA256, 'P9 compare.npz')
    tman_p = _pinned(root, P9_TFM_MANIFEST, P9_TFM_MANIFEST_SHA256, 'P9 tfm_layers manifest')
    tnpz_p = _pinned(root, P9_TFM_NPZ, P9_TFM_NPZ_SHA256, 'P9 tfm_kernel.npz')
    if json.loads(tman_p.read_text()).get('artifacts_sha256', {}).get('tfm_kernel.npz') \
            != P9_TFM_NPZ_SHA256:
        raise Refusal('P9 tfm_layers: manifest.json does not list the pinned tfm_kernel.npz (V-x0)')
    cf_p = _pinned(root, P9C_CF, P9C_CF_SHA256, 'P9c counterfactual.json')
    man_p = _pinned(root, P9D1R_RECORD + '/manifest.json', P9D1R_MANIFEST_SHA256, 'P9d1r manifest')
    aj_p = _pinned(root, f'{P9D1R_RECORD}/{P9D1R_ATTR_JSON}', P9D1R_ATTR_JSON_SHA256,
                   'P9d1r attribution.json')
    an_p = _pinned(root, f'{P9D1R_RECORD}/{P9D1R_ATTR_NPZ}', P9D1R_ATTR_NPZ_SHA256,
                   'P9d1r attribution.npz')
    arts = json.loads(man_p.read_text()).get('artifacts_sha256', {})
    if arts.get(P9D1R_ATTR_JSON) != P9D1R_ATTR_JSON_SHA256 \
            or arts.get(P9D1R_ATTR_NPZ) != P9D1R_ATTR_NPZ_SHA256:
        raise Refusal('P9d1r manifest: it does not list the pinned attribution files (V-x0)')
    cf = json.loads(cf_p.read_text())
    if cf.get('leg') != 'native' or cf.get('valid') is not True \
            or cf.get('p9_manifest_sha256') != T.P9_MANIFEST_SHA256:
        raise Refusal('P9c counterfactual.json: not a valid native record of the pinned P9 (V-x0)')
    attr = json.loads(aj_p.read_text())
    if attr.get('leg') != 'native' or attr.get('valid') is not True:
        raise Refusal('P9d1r attribution.json: not a valid native record (V-x0)')
    with np.load(an_p, allow_pickle=False) as z:
        s_r = np.array(z['s'], dtype=float)
        bT_r = np.array(z['beta_T'], dtype=float)
        LT_r = np.array(z['Lambda_T'], dtype=float)
    if s_r.shape != (T.N_REPLICAS,) or bT_r.shape != s_r.shape or LT_r.shape != s_r.shape:
        raise Refusal('P9d1r attribution.npz: s, beta_T, Lambda_T are not per replica (V-x0)')
    if list(attr['replicas']['beta_T']) != bT_r.tolist() \
            or list(attr['replicas']['Lambda_T_s']) != LT_r.tolist():
        raise Refusal('P9d1r: attribution.json and attribution.npz replicas differ (V-x0)')
    rec4 = cf['reported_sets'][JUDGED]
    g1d = float(rec4['beta_eff'])/float(rec4['beta_production_weighted'])
    L1d = float(rec4['Lambda_s'])
    if abs(g1d/RECORD_1D_GAMMA - 1.0) > 1e-5 or abs(L1d/RECORD_1D_LAMBDA_S - 1.0) > 1e-5:
        raise Refusal('P9c reported_sets.casmo-4: gamma or Lambda is not the card\'s 1.03203 and '
                      '125.382 us (V-x0)')
    tg = cf['targets']
    with np.load(tnpz_p, allow_pickle=False) as z:
        omega = np.array(z['omega'], dtype=float)
    with np.load(cmp_p, allow_pickle=False) as z:
        if not np.array_equal(np.asarray(z['omega'], dtype=float), omega):
            raise Refusal('P9 compare.npz omega differs from tfm_kernel.npz omega (V-x0)')
        ref = np.array(z['tfm_mean_own'])[:, T.SLAB, T.SLAB]
        th1d = np.array(z[f'{JUDGED}__theta_own'])[:, T.SLAB, T.SLAB]
    targets = dict(beta_T=float(tg['beta_T']), beta_T_by_family=np.asarray(tg['beta_T_by_family'],
                   dtype=float), lambda_T=np.asarray(tg['lambda_T_per_s'], dtype=float),
                   Lambda_T=float(tg['Lambda_T_s']), s_r=s_r, beta_T_r=bT_r, Lambda_T_r=LT_r,
                   gamma_1d_record=g1d, Lambda_1d_record=L1d,
                   beta_eff_1d_record=float(rec4['beta_eff']),
                   g_op_attribution=float(attr['headline']['beta']['g_op']))
    pin_rec = dict(
        p4c3_replicas={str(k): v for k, v in P4C3_REPLICAS.items()},
        sets={n: dict(path=T.SETS[n][0], sha256=T.SETS[n][1]) for n in SET_NAMES},
        p9_compare=dict(path=P9_COMPARE, sha256=P9_COMPARE_SHA256),
        p9_tfm_manifest=dict(path=P9_TFM_MANIFEST, sha256=P9_TFM_MANIFEST_SHA256),
        p9_tfm_kernel=dict(path=P9_TFM_NPZ, sha256=P9_TFM_NPZ_SHA256),
        p9c_counterfactual=dict(path=P9C_CF, sha256=P9C_CF_SHA256),
        p9d1r=dict(manifest=P9D1R_MANIFEST_SHA256, attribution_json=P9D1R_ATTR_JSON_SHA256,
                   attribution_npz=P9D1R_ATTR_NPZ_SHA256, path=P9D1R_RECORD))
    return dict(replicas=reps, sets=sets, omega=omega, ref=ref, theta_1d=th1d, targets=targets,
                record=pin_rec)


# ======================================================================== data (D-x1, D-x2)
XZ_KEYS = ('flux', 'sigma_t', 'sigma_a', 'nu_sigma_f', 'inverse_velocity', 'D', 'chi_prompt',
           'chi_denominator', 'scatter', 'nu_fission_rate')


def xz_grid(a) -> np.ndarray:
    """(1800, ...) -> (40, 45, ...): row iz (z), column ix (x); r = iz 45 + ix (x fastest)."""
    a = np.asarray(a, dtype=float)
    if a.shape[0] != XZ_NX*XZ_NZ:
        raise Refusal(f'XZ array of shape {a.shape}: {XZ_NX*XZ_NZ} regions expected')
    return a.reshape((XZ_NZ, XZ_NX) + a.shape[1:])


def load_replicas(paths, structure: str) -> dict:
    """The XZ arrays of one structure over the replicas, full grid (R, 40, 45, ...), the Z flux
    and nu_fission_rate (R, 80, G) and the G0 chi_prompt and its denominator."""
    out = {k: [] for k in XZ_KEYS}
    out.update(Z_flux=[], Z_nu_fission_rate=[], G0_chi=[], G0_den=[])
    for p in paths:
        with np.load(p, allow_pickle=False) as z:
            for k in XZ_KEYS:
                out[k].append(xz_grid(z[f'XZ__{structure}__{k}']))
            out['Z_flux'].append(np.array(z[f'Z__{structure}__flux'], dtype=float))
            out['Z_nu_fission_rate'].append(np.array(z[f'Z__{structure}__nu_fission_rate'],
                                                     dtype=float))
            out['G0_chi'].append(np.array(z[f'G0__{structure}__chi_prompt'], dtype=float))
            out['G0_den'].append(float(np.asarray(z[f'G0__{structure}__chi_prompt_denominator'],
                                                  dtype=float).ravel()[0]))
    return {k: np.array(v) for k, v in out.items()}


def v_x1(X: dict) -> np.ndarray:
    """V-x1 values (R, 2, G): per replica, quantity (flux, nu_fission_rate) and group, the XZ
    array summed over the 45 columns of each row against the sum of its two Z slices,
    max |dz| / max |xz| over the 40 rows."""
    R = X['flux'].shape[0]
    G = X['flux'].shape[-1]
    out = np.zeros((R, 2, G))
    for q, (xk, zk) in enumerate((('flux', 'Z_flux'), ('nu_fission_rate', 'Z_nu_fission_rate'))):
        for r in range(R):
            xz = X[xk][r].sum(axis=1)                                   # (40, G)
            zz = X[zk][r].reshape(XZ_NZ, Z_PER_ROW, G).sum(axis=1)      # (40, G)
            for g in range(G):
                out[r, q, g] = _rel(zz[:, g], xz[:, g])
    return out


def domain(X: dict) -> dict:
    """The D-x1 domain of the XZ arrays: (R, 30, 41, ...)."""
    rs, cs = slice(IZ0, IZ1 + 1), slice(IX0, IX1 + 1)
    return {k: X[k][:, rs, cs] for k in XZ_KEYS}


def _box(a, i: int, j: int, h: int):
    """Sum of a (nzD, nxD, ...) over the centred square window of half-width h at (i, j),
    clipped at the domain."""
    return a[max(0, i - h):i + h + 1, max(0, j - h):j + h + 1].sum(axis=(0, 1))


def _box_r(a, i: int, j: int, h: int):
    """Per-replica window sum of a (R, nzD, nxD, ...) -> (R, ...)."""
    return a[:, max(0, i - h):i + h + 1, max(0, j - h):j + h + 1].sum(axis=(1, 2))


def tau_test(s_r, t_r):
    """tau = sum S / sum T over the replicas; delete-one jackknife se; (tau, rel_se, ok) per
    group (s_r, t_r: (R, G))."""
    n = s_r.shape[0]
    with np.errstate(divide='ignore', invalid='ignore'):
        tau = s_r.sum(axis=0)/t_r.sum(axis=0)
        jk = np.array([(s_r.sum(axis=0) - s_r[k])/(t_r.sum(axis=0) - t_r[k]) for k in range(n)])
        se = np.sqrt((n - 1)/n*((jk - jk.mean(axis=0))**2).sum(axis=0))
        rel = se/np.abs(tau)
    ok = np.isfinite(tau) & (tau > 0) & np.isfinite(rel) & (rel <= TAU_JK_REL_MAX)
    return tau, rel, ok


def _sums(Xd: dict, keep) -> dict:
    """Ratio-of-sums numerators and denominators over the kept replicas (bins unmerged)."""
    keep = list(keep)
    phi = Xd['flux'][keep]                                            # (r, a, b, G)
    with np.errstate(divide='ignore', invalid='ignore'):
        s_tr = np.where(phi > 0, phi/(3.0*Xd['D'][keep]), 0.0)        # phi/(3 D), phi = 0 dropped
    den = Xd['chi_denominator'][keep]                                 # (r, a, b)
    return dict(P=phi.sum(axis=0),
                num={k: (Xd[k][keep]*phi).sum(axis=0)
                     for k in ('sigma_t', 'sigma_a', 'nu_sigma_f', 'inverse_velocity')},
                Ssc=(Xd['scatter'][keep]*phi[..., None, :]).sum(axis=0),   # [to, from] by phi[from]
                chi_num=(Xd['chi_prompt'][keep]*den[..., None]).sum(axis=0),
                chi_den=den.sum(axis=0), Str_r=s_tr, T_r=Xd['sigma_t'][keep]*phi)


def _g0_chi(X: dict, keep) -> np.ndarray:
    keep = list(keep)
    d = X['G0_den'][keep]
    return (X['G0_chi'][keep]*d[:, None]).sum(axis=0)/d.sum()


def pool_bins(X: dict, keep, tau_levels=None, zero_levels=None) -> dict:
    """The pooled bin coefficients of the x-z model (D-x2, D-x3) over the kept replicas.
    tau_levels / zero_levels (nzD, nxD, G), from the full pool: held fixed (jackknife builds);
    None: chosen here. Returns arrays (nzD, nxD, G) [scatter (nzD, nxD, G, G) to, from], the
    levels and counts."""
    Xd = domain(X)
    sm = _sums(Xd, keep)
    P, num, Ssc = sm['P'], sm['num'], sm['Ssc']
    nz, nx, G = P.shape
    coef = {}
    with np.errstate(divide='ignore', invalid='ignore'):
        for k, v in num.items():
            coef[k] = v/P
        sc = Ssc/P[..., None, :]
    zl = np.zeros((nz, nx, G), dtype=np.int64)
    refilled = 0
    for i, j, g in zip(*np.nonzero(~(P > 0))):
        fixed = 0 if zero_levels is None else int(zero_levels[i, j, g])
        if zero_levels is not None and fixed == 0:
            refilled += 1                    # positive in the full pool, zero in this pool
        levels = [fixed] if fixed else list(range(1, len(HALF_WIDTHS) + 1))
        for lev in levels:
            h = HALF_WIDTHS[lev - 1]
            pw = float(_box(P[..., g], i, j, h))
            if pw > 0:
                for k, v in num.items():
                    coef[k][i, j, g] = float(_box(v[..., g], i, j, h))/pw
                sc[i, j, :, g] = _box(Ssc[..., :, g], i, j, h)/pw
                zl[i, j, g] = lev
                break
        else:
            raise Refusal(f'D-x2: bin (iz {i + IZ0}, ix {j + IX0}) group {g}: no window '
                          + (f'(fixed level {fixed})' if fixed else
                             f'up to half-width {HALF_WIDTHS[-1]}') + ' has positive flux')
    # chi_p (per bin)
    g0 = _g0_chi(X, keep)
    with np.errstate(divide='ignore', invalid='ignore'):
        chi = sm['chi_num']/sm['chi_den'][..., None]
    nofis = ~(sm['chi_den'] > 0)
    chi[nofis] = g0
    # D-x3
    Sr, Tr = sm['Str_r'], sm['T_r']
    tl = np.full((nz, nx, G), -1, dtype=np.int64)
    tau = np.full((nz, nx, G), np.nan)
    rel = np.full((nz, nx, G), np.nan)
    for i in range(nz):
        for j in range(nx):
            if tau_levels is not None:
                for g in range(G):
                    lev = int(tau_levels[i, j, g])
                    h = 0 if lev == 0 else HALF_WIDTHS[lev - 1]
                    s_ = _box_r(Sr[..., g], i, j, h).sum()
                    t_ = _box_r(Tr[..., g], i, j, h).sum()
                    tau[i, j, g] = s_/t_ if t_ != 0 else np.nan
                    tl[i, j, g] = lev
                continue
            for lev, h in enumerate((0,) + HALF_WIDTHS):
                if h == 0:
                    t5, r5, ok = tau_test(Sr[:, i, j], Tr[:, i, j])
                else:
                    t5, r5, ok = tau_test(_box_r(Sr, i, j, h), _box_r(Tr, i, j, h))
                new = ok & (tl[i, j] < 0)
                tl[i, j][new] = lev
                tau[i, j][new] = t5[new]
                rel[i, j][new] = r5[new]
                if np.all(tl[i, j] >= 0):
                    break
    if np.any(tl < 0):
        i, j, g = (int(x) for x in np.argwhere(tl < 0)[0])
        raise Refusal(f'D-x3: bin (iz {i + IZ0}, ix {j + IX0}) group {g}: no window up to '
                      f'half-width {HALF_WIDTHS[-1]} passes (tau > 0, jackknife relative se <= '
                      f'{TAU_JK_REL_MAX:g}): stop for the owner')
    if not (np.all(np.isfinite(tau)) and np.all(tau > 0)):
        raise Refusal('D-x3: a tau at a fixed level is not finite and positive in this pool')
    D = 1.0/(3.0*coef['sigma_t']*tau)
    out = dict(D=D, sigma_t=coef['sigma_t'], sigma_a=coef['sigma_a'],
               nu_sigma_f=coef['nu_sigma_f'], inverse_velocity=coef['inverse_velocity'],
               v=1.0/coef['inverse_velocity'], scatter=sc, chi_prompt=chi, flux=P, tau=tau,
               tau_rel_se=rel, tau_level=tl, zero_level=zl, no_fission=nofis, g0_chi=g0,
               refilled=refilled)
    _check_coefficients(out, 'x-z bins')
    return out


def pool_rows(X: dict, keep) -> dict:
    """The control's coefficients (D-x6): per z row, ratio of sums over the kept replicas and
    the row's 41 bins; D = 1/(3 Sigma_tr), no window. Arrays (nzD, 1, G)."""
    Xd = domain(X)
    sm = _sums(Xd, keep)
    P = sm['P'].sum(axis=1, keepdims=True)                            # (nzD, 1, G)
    if np.any(~(P > 0)):
        raise Refusal('D-x6: a control row has zero pooled flux in a group')
    coef = {k: v.sum(axis=1, keepdims=True)/P for k, v in sm['num'].items()}
    sc = sm['Ssc'].sum(axis=1, keepdims=True)/P[..., None, :]
    Str = sm['Str_r'].sum(axis=(0, 2))[:, None, :]                    # (nzD, 1, G)
    sig_tr = Str/P
    if np.any(~(sig_tr > 0)):
        raise Refusal('D-x6: a control row has Sigma_tr <= 0')
    D = 1.0/(3.0*sig_tr)
    cd = sm['chi_den'].sum(axis=1, keepdims=True)                     # (nzD, 1)
    with np.errstate(divide='ignore', invalid='ignore'):
        chi = sm['chi_num'].sum(axis=1, keepdims=True)/cd[..., None]
    nofis = ~(cd > 0)
    chi[nofis] = _g0_chi(X, keep)
    out = dict(D=D, sigma_t=coef['sigma_t'], sigma_a=coef['sigma_a'],
               nu_sigma_f=coef['nu_sigma_f'], inverse_velocity=coef['inverse_velocity'],
               v=1.0/coef['inverse_velocity'], scatter=sc, chi_prompt=chi, flux=P,
               no_fission=nofis)
    _check_coefficients(out, 'control rows')
    return out


def _check_coefficients(c: dict, what: str) -> None:
    for k in ('D', 'v'):
        if not (np.all(np.isfinite(c[k])) and np.all(c[k] > 0)):
            raise Refusal(f'{what}: {k} is not finite and positive everywhere')
    for k in ('sigma_a', 'nu_sigma_f', 'scatter', 'chi_prompt'):
        if not (np.all(np.isfinite(c[k])) and np.all(c[k] >= 0)):
            raise Refusal(f'{what}: {k} is not finite and nonnegative everywhere')


# ======================================================================== models (D-x5, D-x6)
def bins_to_cells(b: dict, m: int) -> dict:
    """Bin arrays (nzB, nxB, G) -> cell arrays (G, nx, nz) with each bin cut into m x m cells
    (m in x and m in z; a one-column control is cut in z only)."""
    mx = m if b['D'].shape[1] > 1 else 1
    out = {}
    for k in ('D', 'v', 'sigma_a', 'nu_sigma_f', 'chi_prompt'):
        a = np.repeat(np.repeat(b[k], m, axis=0), mx, axis=1)         # (nz, nx, G)
        out[k] = np.ascontiguousarray(a.transpose(2, 1, 0))          # (G, nx, nz)
    s = np.repeat(np.repeat(b['scatter'], m, axis=0), mx, axis=1)     # (nz, nx, G, G)
    out['scatter'] = np.ascontiguousarray(s.transpose(2, 3, 1, 0))   # (G, G, nx, nz) to, from
    return out


class Model:
    """A 2-D x-z system: meshes, per-cell arrays (G, nx, nz), the set's precursors."""

    def __init__(self, xm: Mesh1D, zm: Mesh1D, cells: dict, prec: list, name: str):
        self.xm, self.zm, self.cells, self.prec, self.name = xm, zm, cells, prec, name
        self.G = int(cells['D'].shape[0])
        self.nx, self.nz = xm.n_cells, zm.n_cells
        self.C = len(prec)
        self.F = self.G + self.C
        self.N = self.nx*self.F*self.nz
        if cells['D'].shape != (self.G, self.nx, self.nz):
            raise Refusal(f'{name}: cell arrays {cells["D"].shape} do not match the meshes')
        self.betas = np.array([p['beta'] for p in prec], dtype=float).reshape(self.C, self.G)
        self.chi_d = np.array([p['chi'] for p in prec], dtype=float).reshape(self.C, self.G)
        self.lam = np.array([p['lambda'] for p in prec], dtype=float)
        self.V = np.asarray(xm.cell_widths, dtype=float)[:, None]*np.asarray(
            zm.cell_widths, dtype=float)[None, :]                     # (nx, nz)

    def flux_index(self) -> np.ndarray:
        i = np.arange(self.nx)[:, None, None]
        g = np.arange(self.G)[None, :, None]
        k = np.arange(self.nz)[None, None, :]
        return ((i*self.F + g)*self.nz + k).ravel()                   # order (i, g, k)

    def unpack(self, x):
        X = np.asarray(x).reshape(self.nx, self.F, self.nz)
        return (np.ascontiguousarray(X[:, :self.G].transpose(1, 0, 2)),
                np.ascontiguousarray(X[:, self.G:].transpose(1, 0, 2)))

    def pack(self, phi, c=None):
        X = np.zeros((self.nx, self.F, self.nz), dtype=np.result_type(phi, float))
        X[:, :self.G] = np.asarray(phi).transpose(1, 0, 2)
        if c is not None:
            X[:, self.G:] = np.asarray(c).transpose(1, 0, 2)
        return X.ravel()


def xz_model(b: dict, s, m: int, name: str) -> Model:
    nzB, nxB = b['D'].shape[:2]
    mx = m if nxB > 1 else 1
    xm = slab_1d(WIDTH_CM, nxB*mx)
    zm = slab_1d(HEIGHT_CM, nzB*m)
    return Model(xm, zm, bins_to_cells(b, m), s.precursors(), name)


def transverse(model: Model) -> sp.csc_matrix:
    """T on the flux rows (fv2d's form with a per-(g, k) D; reflecting x faces add nothing)."""
    nx, nz, G, F = model.nx, model.nz, model.G, model.F
    if nx < 2:
        return sp.csc_matrix((model.N, model.N))
    c = np.diff(np.asarray(model.xm.cell_centers, dtype=float))       # (nx-1,)
    V = np.asarray(model.xm.cell_widths, dtype=float)                 # (nx,) x-z: V_i = dx_i
    rows, cols, vals = [], [], []
    k = np.arange(nz)
    for g in range(G):
        Dg = model.cells['D'][g]                                      # (nx, nz)
        D_f = 2.0*Dg[:-1]*Dg[1:]/(Dg[:-1] + Dg[1:])                  # (nx-1, nz)
        upper = D_f/c[:, None]/V[:-1, None]
        lower = D_f/c[:, None]/V[1:, None]
        diag = np.zeros((nx, nz))
        diag[:-1] -= upper
        diag[1:] -= lower
        for i in range(nx):
            r = (i*F + g)*nz + k
            rows.append(r)
            cols.append(r)
            vals.append(diag[i])
            if i + 1 < nx:
                r1 = ((i + 1)*F + g)*nz + k
                rows += [r, r1]
                cols += [r1, r]
                vals += [upper[i], lower[i]]
    return sp.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                         shape=(model.N, model.N))


def assemble(model: Model, ns, omega: float) -> sp.csc_matrix:
    """The 2-D block at omega with nu_sigma_f = ns (G, nx, nz): per column
    flowing.coupled_block_arrays, minus the transverse term on the flux rows."""
    c = model.cells
    blocks = []
    for i in range(model.nx):
        blocks.append(flowing.coupled_block_arrays(
            model.zm, c['D'][:, i], c['v'][:, i], c['sigma_a'][:, i], np.asarray(ns)[:, i], U,
            model.prec, float(omega), None, 1.0, c['scatter'][:, :, i], FACES_Z[0], FACES_Z[1],
            groups=model.G, chi_prompt=c['chi_prompt'][:, i]))
    A = sp.block_diag(blocks, format='csc')
    A = sp.csc_matrix(A - transverse(model))
    A.sum_duplicates()
    A.sort_indices()
    return A


def fission_B(model: Model) -> sp.csc_matrix:
    """B of A(f) = A0 + f B (lambda_mode's _fission_block per cell): neutron rows (g, h)
    -chi_p,g ns_h + chi_p,g beta_h ns_h; precursor rows (i, h) -beta_ih ns_h."""
    nx, nz, G, C, F = model.nx, model.nz, model.G, model.C, model.F
    ns = model.cells['nu_sigma_f']                                    # (G, nx, nz) unscaled
    chi = model.cells['chi_prompt']
    births = [float(model.betas[:, h].sum()) for h in range(G)]
    k = np.arange(nz)
    rows, cols, vals = [], [], []
    for i in range(nx):
        for g in range(G):
            for h in range(G):
                rows.append((i*F + g)*nz + k)
                cols.append((i*F + h)*nz + k)
                vals.append(-chi[g, i]*ns[h, i] + chi[g, i]*births[h]*ns[h, i])
        for j in range(C):
            for h in range(G):
                rows.append((i*F + G + j)*nz + k)
                cols.append((i*F + h)*nz + k)
                vals.append(-model.betas[j, h]*ns[h, i])
    B = sp.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(model.N, model.N))
    B.eliminate_zeros()
    return B


def _real(A: sp.csc_matrix, what: str) -> sp.csc_matrix:
    if np.iscomplexobj(A.data):
        if np.any(A.data.imag != 0):
            raise Refusal(f'{what}: the steady block is not real')
        A = sp.csc_matrix((np.ascontiguousarray(A.data.real), A.indices.copy(), A.indptr.copy()),
                          shape=A.shape)
    return A


def _dominant(apply, N: int, what: str):
    op = spla.LinearOperator((N, N), matvec=apply, dtype=float)
    try:
        w, V = spla.eigs(op, k=min(EIG_NEV, N - 2), which='LM', tol=0, v0=np.ones(N))
    except Exception as exc:
        raise Refusal(f'{what}: the eigenproblem did not converge ({type(exc).__name__}: '
                      f'{exc})') from exc
    order = np.argsort(-np.abs(w), kind='stable')
    return np.asarray(w)[order], np.asarray(V)[:, order]


def _real_mode(w0, v0, fidx, what: str):
    w0 = complex(w0)
    if not (np.isfinite(w0.real) and w0.real > 0 and abs(w0.imag) <= IMAG_RTOL*abs(w0)):
        raise Refusal(f'{what}: the dominant eigenvalue {w0!r} is not real and positive')
    v = np.asarray(v0, dtype=complex)
    j = int(fidx[np.argmax(np.abs(v[fidx]))])
    v = v/v[j]
    if np.abs(v.imag).max() > IMAG_RTOL*np.abs(v).max():
        raise Refusal(f'{what}: the dominant eigenvector is not real')
    return w0.real, v.real.copy()


def lambda_mode_2d(model: Model) -> dict:
    """lambda_mode's method on the 2-D block (D-x7). Returns the state and its checks."""
    t0 = time.perf_counter()
    A0 = _real(assemble(model, np.zeros_like(model.cells['nu_sigma_f']), 0.0), model.name)
    B = fission_B(model)
    BT = sp.csc_matrix(B.T)
    lu = spla.splu(sp.csc_matrix(A0))
    fill = int(lu.L.nnz + lu.U.nnz)
    t1 = time.perf_counter()
    N = model.N
    fidx = model.flux_index()
    w, Vv = _dominant(lambda x: -lu.solve(B@x), N, f'{model.name} forward')
    k, x = _real_mode(w[0], Vv[:, 0], fidx, f'{model.name} forward')
    t2 = time.perf_counter()
    phi, _ = model.unpack(x)
    ns_crit = model.cells['nu_sigma_f']/k
    prod = float(np.sum(ns_crit*phi*model.V[None]))
    x0 = x/prod
    phi0, C0 = model.unpack(x0)
    wa, Va = _dominant(lambda y: -lu.solve(BT@y, trans='T'), N, f'{model.name} adjoint')
    k_adj, y = _real_mode(wa[0], Va[:, 0], fidx, f'{model.name} adjoint')
    t3 = time.perf_counter()
    Fx0 = -(B@x0)/k
    norm = float(y@Fx0)
    yn = y/norm
    Vc = model.pack(np.broadcast_to(model.V[None], (model.G, model.nx, model.nz)),
                    np.broadcast_to(model.V[None], (model.C, model.nx, model.nz)))
    psi0, psi0_C = model.unpack(yn/Vc)
    r_f = A0@x0 + (B@x0)/k
    r_a = A0.T@yn + (BT@yn)/k
    res_f = float(np.abs(r_f).max()/max(np.abs(A0@x0).max(), 1e-300))
    res_a = float(np.abs(r_a).max()/max(np.abs(A0.T@yn).max(), 1e-300))
    Acrit = assemble(model, ns_crit, 0.0)
    den = float(np.abs(Fx0).max())
    crit = float(np.abs(Acrit@x0).max())/den if den > 0 else math.inf
    G = model.G
    flux_pos = bool(np.all(phi0 > 0))
    adj_pos = bool(np.all(psi0 > 0))
    return dict(model=model, k=k, k_adj=k_adj, eigenvalues=w, eigenvalues_adjoint=wa, x0=x0,
                phi0=phi0, C0=C0, psi0=psi0, psi0_C=psi0_C, ns_crit=ns_crit,
                residual_forward=res_f, residual_adjoint=res_a, critical_residual=crit,
                flux_positive=flux_pos, adjoint_positive=adj_pos,
                flux_min_over_max=np.array([phi0[g].min()/phi0[g].max() for g in range(G)]),
                adjoint_min_over_max=np.array([psi0[g].min()/psi0[g].max() for g in range(G)]),
                production=float(np.sum(ns_crit*phi0*model.V[None])), lu_fill=fill,
                seconds=dict(assemble_lu=t1 - t0, forward=t2 - t1, adjoint=t3 - t2,
                             checks=time.perf_counter() - t3))


def reduction_2d(st: dict) -> dict:
    """surrogate_tfm.reduction's formulas on the 2-D state (V = dx dz)."""
    md = st['model']
    V = md.V[None]
    ns, phi, psi, psi_c = st['ns_crit'], st['phi0'], st['psi0'], st['psi0_C']
    chi_p = md.cells['chi_prompt']
    beta, chi_d = md.betas, md.chi_d
    v = md.cells['v']
    fis = ns*phi
    prompt = chi_p*((1.0 - beta.sum(axis=0))[:, None, None]*fis).sum(axis=0)[None]
    dprod = np.einsum('ig,gxz->ixz', beta, fis)
    num_c = (psi_c*dprod*V).sum(axis=(1, 2))
    num_chi = np.array([(psi*chi_d[i][:, None, None]*dprod[i][None]*V).sum()
                        for i in range(beta.shape[0])])
    N = float((psi*prompt*V).sum()) + float(num_c.sum())
    beff = num_c/N
    beff_chi = num_chi/N
    lam_g = (psi*phi/v*V).sum(axis=(1, 2))
    Lam = float(lam_g.sum())/N
    prod_g = (fis*V).sum(axis=(1, 2))
    beta_pw = (beta@prod_g)/float(prod_g.sum())
    form = float(np.abs(beff - beff_chi).max()/np.abs(beff).max())
    return dict(N=N, beta_eff_by_family=beff, beta_eff=float(beff.sum()),
                beta_eff_chi_by_family=beff_chi, form_rel=form, Lambda_s=Lam,
                Lambda_share_by_group=lam_g/float(lam_g.sum()),
                beta_pw_by_family=beta_pw, beta_pw=float(beta_pw.sum()),
                gamma=float(beff.sum())/float(beta_pw.sum()))


def state_values(st: dict, red: dict) -> dict:
    """Every number of a state and its reduction, for the npz (V-x4, V-x5, the readings)."""
    md = st['model']
    return dict(k=st['k'], k_adj=st['k_adj'], k_adj_rel=abs(st['k_adj'] - st['k'])/st['k'],
                eigenvalues=np.asarray(st['eigenvalues'], dtype=complex),
                residual_forward=st['residual_forward'], residual_adjoint=st['residual_adjoint'],
                critical_residual=st['critical_residual'],
                flux_positive=st['flux_positive'], adjoint_positive=st['adjoint_positive'],
                flux_min_over_max=st['flux_min_over_max'],
                adjoint_min_over_max=st['adjoint_min_over_max'],
                production=st['production'], unknowns=md.N, cells=md.nx*md.nz,
                N=red['N'], beta_eff_by_family=red['beta_eff_by_family'],
                beta_eff=red['beta_eff'], beta_eff_chi_by_family=red['beta_eff_chi_by_family'],
                form_rel=red['form_rel'], Lambda_s=red['Lambda_s'],
                Lambda_share_by_group=red['Lambda_share_by_group'],
                beta_pw_by_family=red['beta_pw_by_family'], beta_pw=red['beta_pw'],
                gamma=red['gamma'])


STATE_FIELDS = (('k', 'f'), ('k_adj', 'f'), ('k_adj_rel', 'f'), ('eigenvalues', 'c'),
                ('residual_forward', 'f'), ('residual_adjoint', 'f'), ('critical_residual', 'f'),
                ('flux_positive', 'b'), ('adjoint_positive', 'b'), ('flux_min_over_max', 'f'),
                ('adjoint_min_over_max', 'f'), ('production', 'f'), ('unknowns', 'i'),
                ('cells', 'i'), ('N', 'f'), ('beta_eff_by_family', 'f'), ('beta_eff', 'f'),
                ('beta_eff_chi_by_family', 'f'), ('form_rel', 'f'), ('Lambda_s', 'f'),
                ('Lambda_share_by_group', 'f'), ('beta_pw_by_family', 'f'), ('beta_pw', 'f'),
                ('gamma', 'f'))


def _store_state(arrays: dict, prefix: str, vals: dict) -> None:
    for f, kind in STATE_FIELDS:
        v = vals[f]
        arrays[prefix + f] = np.asarray(v, dtype={'f': float, 'c': complex, 'b': bool,
                                                  'i': np.int64}[kind])


# ======================================================================== kernels (D-x9)
def _backward_error(a, x, b) -> float:
    den = abs(a)@abs(x) + abs(b)
    res = abs(a@x - b)
    top = float(den.max()) if den.size else 0.0
    if not top > 0:
        return 0.0
    return float(np.max(res/np.maximum(den, np.finfo(float).eps**2*top)))


def kernel_2d(st: dict, omegas) -> dict:
    """The whole-core relative fission mode and production detector, forward route."""
    md = st['model']
    ns, phi0, x0 = st['ns_crit'], st['phi0'], st['x0']
    b = np.zeros((md.nx, md.F, md.nz), dtype=complex)
    for i in range(md.nx):
        bn, bc = perturbations.fission_forcing(ns[:, i]*phi0[:, i], np.ones(md.nz), 1.0, md.prec,
                                               group=None, chi_prompt=md.cells['chi_prompt'][:, i])
        b[i, :md.G] = bn
        b[i, md.G:] = bc
    b = b.ravel()
    r = md.pack(ns*md.V[None]).real.astype(float)
    R0 = float(r@x0)
    direct = float(np.sum(ns*phi0*md.V[None]))
    w = np.asarray(omegas, dtype=float)
    K = np.empty(w.size, dtype=complex)
    be = np.empty(w.size)
    for f, om in enumerate(w):
        A = assemble(md, ns, float(om)).tocsc()
        lu = spla.splu(A)
        x = lu.solve(b)
        be[f] = _backward_error(A, x, b)
        K[f] = r@x
    return dict(omega=w, K=K, R0=R0, direct=direct, theta=(K + direct)/R0, backward_error=be)


# ======================================================================== oracles (V-x2, V-x3)
def oracle_fv2d(b4: dict, s) -> dict:
    """V-x2: a uniform medium (the pooled CASMO-4 coefficients of ORACLE_BIN) on a 6 x 8 grid at
    m = 1, x reflecting, z zero flux: the tool's block against fv2d's at one nu scale, and k."""
    ix, iz = ORACLE_BIN
    i, j = iz - IZ0, ix - IX0
    nx, nz = ORACLE_GRID
    med = dict(D=b4['D'][i, j].tolist(), v=b4['v'][i, j].tolist(),
               sigma_a=b4['sigma_a'][i, j].tolist(), nu_sigma_f=b4['nu_sigma_f'][i, j].tolist(),
               u=U, scatter=b4['scatter'][i, j].tolist(),
               chi_prompt=b4['chi_prompt'][i, j].tolist())
    grid = fv2d.grid_xz(nx*PITCH_CM, nz*PITCH_CM, nx, nz)
    sys2 = fv2d.system_2d(grid, U, 'open', med, s.precursors(),
                          faces_x=('reflecting', 'reflecting'), faces_z=FACES_Z,
                          verified_band_rad_s=ORACLE_BAND, name='V-x2 oracle')
    G = len(med['D'])
    cells = {k: np.broadcast_to(np.asarray(med[k], dtype=float)[:, None, None], (G, nx, nz)).copy()
             for k in ('D', 'v', 'sigma_a', 'nu_sigma_f', 'chi_prompt')}
    cells['scatter'] = np.broadcast_to(np.asarray(med['scatter'], dtype=float)[:, :, None, None],
                                       (G, G, nx, nz)).copy()
    md = Model(grid.x_mesh, grid.z_mesh, cells, s.precursors(), 'V-x2 tool')
    ns = np.broadcast_to(sys2.critical_nu_sigma_f[:, None, None], (G, nx, nz)).copy()
    rel = []
    for om in ORACLE_OMEGAS:
        a = assemble(md, ns, om)
        ref = sp.csc_matrix(sys2.block(om))
        d = (a - ref).tocsc()
        rel.append(float(np.abs(d.data).max()/np.abs(ref.data).max()) if d.nnz else 0.0)
    Bf = fission_B(md)
    Fm = sys2.fission_block()
    dB = (Bf + Fm).tocsc()
    st = lambda_mode_2d(md)
    k1 = float(np.real(sys2.k1))
    return dict(block_rel=np.array(rel), omegas=np.array(ORACLE_OMEGAS), k_tool=st['k'],
                k_fv2d=k1, k_rel=abs(st['k'] - k1)/k1,
                B_plus_F_absmax=float(np.abs(dB.data).max()) if dB.nnz else 0.0,
                medium_D=np.asarray(med['D']), unknowns=md.N)


def oracle_1d(s, omega, t_idx) -> dict:
    """V-x3: the z set on its own cells as two identical columns, x reflecting."""
    ca = s.cell_arrays(M_ORACLE_1D, U)
    st1 = S.static_state(s, M_ORACLE_1D)
    red1 = T.reduction(s, st1)
    cells = {k: np.repeat(np.asarray(ca[k], dtype=float)[:, None, :], 2, axis=1)
             for k in ('D', 'v', 'sigma_a', 'nu_sigma_f', 'chi_prompt')}
    cells['scatter'] = np.repeat(np.asarray(ca['scatter'], dtype=float)[:, :, None, :], 2, axis=2)
    md = Model(slab_1d(2*V3_COLUMN_CM, 2), ca['mesh'], cells, s.precursors(), 'V-x3 two columns')
    st = lambda_mode_2d(md)
    red = reduction_2d(st)
    ker = kernel_2d(st, np.asarray(omega)[t_idx])
    return dict(k=st['k'], k_ref=float(st1.k), k_rel=abs(st['k'] - st1.k)/abs(st1.k),
                N=red['N'], N_ref=red1['N'],
                beta_eff_by_family=red['beta_eff_by_family'],
                beta_eff_by_family_ref=np.asarray(red1['beta_eff_by_family']),
                Lambda_s=red['Lambda_s'], Lambda_ref=red1['Lambda_s'],
                theta=ker['theta'], omega=ker['omega'], state=st, reduction=red)


# ======================================================================== f, se, bands
def f_beta(g_xz, g_ctrl, g_T):
    return math.log(g_xz/g_ctrl)/math.log(g_T/g_ctrl)


def f_lambda(L_xz, L_ctrl, L_T):
    return math.log(L_ctrl/L_xz)/math.log(L_ctrl/L_T)


def pk_xz(beta_f, lam, Lambda, omega, source: str) -> np.ndarray:
    """The point-kinetics form of P9c (compare.pk_transfer('production_scaling', 'production'),
    (1 + s Lambda)/D) with a state's beta_eff_i, the set's lambda_i and Lambda."""
    return T.pk_of(beta_f, lam, Lambda, omega, source)


def jackknife_se(values) -> float:
    a = np.asarray(values, dtype=float)
    n = a.size
    return float(math.sqrt((n - 1)/n*float(((a - a.mean())**2).sum())))


def band(f: float) -> str:
    if not math.isfinite(f):
        return 'undefined'
    if f > OVERSHOOT_MIN:
        return 'overshoot'
    if f <= REFUTE_MAX:
        return 'refuted'
    if CONFIRM[0] <= f <= CONFIRM[1]:
        return 'confirmed'
    return 'partial'


# ======================================================================== run
def chunk_of(arg) -> tuple[int, int]:
    try:
        i, n = (int(x) for x in str(arg).split('/'))
    except ValueError:
        raise Refusal(f'--chunk {arg!r}: give i/N') from None
    if n != len(UNITS) or not 0 <= i < n:
        raise Refusal(f'--chunk {arg!r}: i/{len(UNITS)} with 0 <= i < {len(UNITS)} expected')
    return i, n


def m_list(smoke: bool) -> tuple:
    return (1,) if smoke else M_LIST


def chunk0_keys(smoke: bool = False) -> dict:
    """Every chunk-0 npz key and its kind ('f' float, 'c' complex, 'i' int, 'b' bool): the
    tolerance spec's key list (V-x9) and the run's own check of its npz."""
    keys = {}
    for name in SET_NAMES:
        keys[f'vx1__{name}'] = 'f'
        for q in ('D', 'v', 'sigma_a', 'sigma_t', 'nu_sigma_f', 'scatter', 'chi_prompt', 'flux',
                  'tau', 'tau_rel_se'):
            keys[f'bins__{name}__{q}'] = 'f'
        for q in ('tau_level', 'zero_level'):
            keys[f'bins__{name}__{q}'] = 'i'
        keys[f'bins__{name}__no_fission'] = 'b'
        for q in ('D', 'v', 'sigma_a', 'nu_sigma_f', 'scatter', 'chi_prompt', 'flux'):
            keys[f'rows__{name}__{q}'] = 'f'
        for mdl in MODELS:
            for m in m_list(smoke):
                for f, kind in STATE_FIELDS:
                    keys[f'static__{name}__{mdl}__m{m}__{f}'] = kind
    for f, kind in (('block_rel', 'f'), ('omegas', 'f'), ('k_tool', 'f'), ('k_fv2d', 'f'),
                    ('k_rel', 'f'), ('B_plus_F_absmax', 'f'), ('medium_D', 'f'),
                    ('unknowns', 'i')):
        keys[f'vx2__{f}'] = kind
    for f, kind in (('k', 'f'), ('k_ref', 'f'), ('k_rel', 'f'), ('N', 'f'), ('N_ref', 'f'),
                    ('beta_eff_by_family', 'f'), ('beta_eff_by_family_ref', 'f'),
                    ('Lambda_s', 'f'), ('Lambda_ref', 'f'), ('theta', 'c'), ('theta_ref', 'c'),
                    ('omega', 'f'), ('table_index', 'i')):
        keys[f'vx3__{f}'] = kind
    for f, kind in STATE_FIELDS:
        keys[f'vx3__state__{f}'] = kind
    for mdl in MODELS:
        for f, kind in STATE_FIELDS:
            keys[f'jk__{mdl}__{f}'] = kind
    keys['jk__refilled'] = 'i'
    for f in ('beta_T', 'beta_T_by_family', 'lambda_T', 'Lambda_T', 's_r', 'beta_T_r',
              'Lambda_T_r', 'gamma_1d_record', 'Lambda_1d_record', 'beta_eff_1d_record',
              'g_op_attribution'):
        keys[f'targets__{f}'] = 'f'
    keys['smoke'] = 'b'
    return keys


def chunk1_keys(smoke: bool = False) -> dict:
    keys = {'omega': 'f', 'ref': 'c', 'theta_1d': 'c', 'table_index': 'i', 'smoke': 'b'}
    for lab in kernel_labels(smoke):
        for f, kind in (('omega', 'f'), ('K', 'c'), ('R0', 'f'), ('direct', 'f'),
                        ('theta', 'c'), ('backward_error', 'f')):
            keys[f'kernel__{lab}__{f}'] = kind
        for f, kind in STATE_FIELDS:
            keys[f'kernel__{lab}__state__{f}'] = kind
        keys[f'kernel__{lab}__lambda'] = 'f'
    return keys


def kernel_labels(smoke: bool) -> tuple:
    return ('xz_m1', 'xz_m1_table', 'ctrl_m1') if smoke else ('xz_m2', 'xz_m4', 'ctrl_m2')


def kernel_plan(smoke: bool):
    """(label, model, m, omega set) of chunk 1."""
    if smoke:
        return (('xz_m1', 'xz', 1, 'table'), ('xz_m1_table', 'xz', 1, 'table'),
                ('ctrl_m1', 'ctrl', 1, 'table'))
    return (('xz_m2', 'xz', 2, 'all'), ('xz_m4', 'xz', 4, 'table'), ('ctrl_m2', 'ctrl', 2, 'all'))


def _check_keys(arrays: dict, want: dict, what: str) -> None:
    if set(arrays) != set(want):
        miss, extra = sorted(set(want) - set(arrays)), sorted(set(arrays) - set(want))
        raise Refusal(f'{what}: npz keys differ from the declared list (missing {miss[:5]}, '
                      f'extra {extra[:5]})')
    for k, kind in want.items():
        dk = np.asarray(arrays[k]).dtype.kind
        if {'f': 'f', 'c': 'c', 'i': 'i', 'b': 'b'}[kind] != dk:
            raise Refusal(f'{what}: key {k} has dtype kind {dk}, {kind} declared')


def _targets_arrays(tg: dict) -> dict:
    return {f'targets__{k}': np.asarray(v, dtype=float) for k, v in tg.items()}


def run_chunk0(pn: dict, smoke: bool, log) -> tuple[dict, dict]:
    arrays, walls = {}, {}
    omega = pn['omega']
    t_idx = T.locate(omega, [10.0**x for x in T.TABLE_EXPONENTS])
    data, bins, rows = {}, {}, {}
    t0 = time.perf_counter()
    for name in SET_NAMES:
        X = load_replicas(pn['replicas'], STRUCTURE[name])
        data[name] = X
        arrays[f'vx1__{name}'] = v_x1(X)
        bins[name] = pool_bins(X, range(N_REP))
        rows[name] = pool_rows(X, range(N_REP))
        for q in ('D', 'v', 'sigma_a', 'sigma_t', 'nu_sigma_f', 'scatter', 'chi_prompt', 'flux',
                  'tau', 'tau_rel_se', 'tau_level', 'zero_level', 'no_fission'):
            arrays[f'bins__{name}__{q}'] = np.asarray(bins[name][q])
        for q in ('D', 'v', 'sigma_a', 'nu_sigma_f', 'scatter', 'chi_prompt', 'flux'):
            arrays[f'rows__{name}__{q}'] = np.asarray(rows[name][q])
    walls['data'] = time.perf_counter() - t0
    log(f'data and pooling {walls["data"]:.1f} s')
    t0 = time.perf_counter()
    o2 = oracle_fv2d(bins[JUDGED], pn['sets'][JUDGED])
    for f in ('block_rel', 'omegas', 'k_tool', 'k_fv2d', 'k_rel', 'B_plus_F_absmax', 'medium_D',
              'unknowns'):
        arrays[f'vx2__{f}'] = np.asarray(o2[f], dtype=np.int64 if f == 'unknowns' else float)
    walls['vx2'] = time.perf_counter() - t0
    log(f'V-x2 block {o2["block_rel"].max():.2e}, k {o2["k_rel"]:.2e} ({walls["vx2"]:.1f} s)')
    t0 = time.perf_counter()
    o3 = oracle_1d(pn['sets'][JUDGED], omega, t_idx)
    for f in ('k', 'k_ref', 'k_rel', 'N', 'N_ref', 'beta_eff_by_family', 'beta_eff_by_family_ref',
              'Lambda_s', 'Lambda_ref', 'omega'):
        arrays[f'vx3__{f}'] = np.asarray(o3[f], dtype=float)
    arrays['vx3__theta'] = np.asarray(o3['theta'], dtype=complex)
    arrays['vx3__theta_ref'] = np.asarray(pn['theta_1d'][t_idx], dtype=complex)
    arrays['vx3__table_index'] = np.asarray(t_idx, dtype=np.int64)
    _store_state(arrays, 'vx3__state__', state_values(o3['state'], o3['reduction']))
    walls['vx3'] = time.perf_counter() - t0
    log(f'V-x3 k {o3["k_rel"]:.2e}, theta {_rel(o3["theta"], pn["theta_1d"][t_idx]):.2e} '
        f'({walls["vx3"]:.1f} s)')
    for name in SET_NAMES:
        s = pn['sets'][name]
        for mdl in MODELS:
            for m in m_list(smoke):
                t0 = time.perf_counter()
                md = xz_model(bins[name] if mdl == 'xz' else rows[name], s, m, f'{name} {mdl} m{m}')
                st = lambda_mode_2d(md)
                red = reduction_2d(st)
                _store_state(arrays, f'static__{name}__{mdl}__m{m}__', state_values(st, red))
                key = f'static/{name}/{mdl}/m{m}'
                walls[key] = dict(seconds=time.perf_counter() - t0, unknowns=md.N,
                                  lu_fill=st['lu_fill'], peak_rss_bytes=_peak_rss_bytes(),
                                  **{f'{k}_s': v for k, v in st['seconds'].items()})
                log(f'{key}: k {st["k"]:.8f} gamma {red["gamma"]:.6f} Lambda '
                    f'{red["Lambda_s"]*1e6:.3f} us N-1 {red["N"] - 1:.1e} unknowns {md.N} fill '
                    f'{st["lu_fill"]} ({walls[key]["seconds"]:.1f} s, rss '
                    f'{_peak_rss_bytes()/1e9:.2f} GB)')
    # jackknife (D-x8): CASMO-4 at m = M_JK, levels fixed
    mj = 1 if smoke else M_JK
    X = data[JUDGED]
    full = bins[JUDGED]
    jk = {mdl: [] for mdl in MODELS}
    refilled = []
    t0 = time.perf_counter()
    for drop in range(N_REP):
        keep = [r for r in range(N_REP) if r != drop]
        bj = pool_bins(X, keep, tau_levels=full['tau_level'], zero_levels=full['zero_level'])
        refilled.append(bj['refilled'])
        rj = pool_rows(X, keep)
        for mdl, b in (('xz', bj), ('ctrl', rj)):
            md = xz_model(b, pn['sets'][JUDGED], mj, f'jk-{drop} {mdl} m{mj}')
            st = lambda_mode_2d(md)
            jk[mdl].append(state_values(st, reduction_2d(st)))
        log(f'jackknife drop {drop}: gamma xz {jk["xz"][-1]["gamma"]:.6f} ctrl '
            f'{jk["ctrl"][-1]["gamma"]:.6f}')
    walls['jackknife'] = time.perf_counter() - t0
    for mdl in MODELS:
        for f, kind in STATE_FIELDS:
            arrays[f'jk__{mdl}__{f}'] = np.array([v[f] for v in jk[mdl]],
                                                 dtype={'f': float, 'c': complex, 'b': bool,
                                                        'i': np.int64}[kind])
    arrays['jk__refilled'] = np.asarray(refilled, dtype=np.int64)
    arrays.update(_targets_arrays(pn['targets']))
    arrays['smoke'] = np.asarray(smoke)
    _check_keys(arrays, chunk0_keys(smoke), 'chunk 0')
    return arrays, walls


def run_chunk1(pn: dict, smoke: bool, log) -> tuple[dict, dict]:
    arrays, walls = {}, {}
    omega = pn['omega']
    t_idx = T.locate(omega, [10.0**x for x in T.TABLE_EXPONENTS])
    arrays.update(omega=omega, ref=np.asarray(pn['ref'], dtype=complex),
                  theta_1d=np.asarray(pn['theta_1d'], dtype=complex),
                  table_index=np.asarray(t_idx, dtype=np.int64), smoke=np.asarray(smoke))
    X = load_replicas(pn['replicas'], STRUCTURE[JUDGED])
    built = {'xz': pool_bins(X, range(N_REP)), 'ctrl': pool_rows(X, range(N_REP))}
    s = pn['sets'][JUDGED]
    for lab, mdl, m, which in kernel_plan(smoke):
        t0 = time.perf_counter()
        md = xz_model(built[mdl], s, m, f'kernel {lab}')
        st = lambda_mode_2d(md)
        red = reduction_2d(st)
        w = omega if which == 'all' else omega[t_idx]
        ker = kernel_2d(st, w)
        for f in ('omega', 'K', 'R0', 'direct', 'theta', 'backward_error'):
            arrays[f'kernel__{lab}__{f}'] = np.asarray(
                ker[f], dtype=complex if f in ('K', 'theta') else float)
        _store_state(arrays, f'kernel__{lab}__state__', state_values(st, red))
        arrays[f'kernel__{lab}__lambda'] = np.asarray(md.lam, dtype=float)
        walls[f'kernel/{lab}'] = dict(seconds=time.perf_counter() - t0, unknowns=md.N,
                                      omegas=int(w.size), peak_rss_bytes=_peak_rss_bytes())
        log(f'kernel {lab}: {w.size} omegas, unknowns {md.N} '
            f'({walls[f"kernel/{lab}"]["seconds"]:.1f} s)')
    _check_keys(arrays, chunk1_keys(smoke), 'chunk 1')
    return arrays, walls


def chunk_validity(i: int, arrays: dict, smoke: bool) -> dict:
    """The chunk's own checks (V-x1 to V-x5 where evaluated), for the exit code and the log;
    the summary judges again from the values."""
    if i == 0:
        v = dict(vx1=judge_vx1(arrays), vx2=judge_vx2(arrays), vx3=judge_vx3(arrays))
        states = [p for p in _state_prefixes(arrays)]
    else:
        v = {}
        states = [f'kernel__{lab}__state__' for lab in kernel_labels(smoke)]
    v['vx4'] = judge_vx4(arrays, states)
    v['vx5'] = judge_vx5(arrays, states)
    return v


def _state_prefixes(arrays: dict) -> list:
    out = sorted({k[:-len('k_adj_rel')] for k in arrays if k.endswith('__k_adj_rel')})
    return out


def cmd_run(a, argv) -> int:
    root = Path(a.root)
    chunk_mode = a.chunk is not None
    if chunk_mode == bool(a.host_label):
        raise Refusal('give exactly one of --host-label (a local run) and --chunk i/2 (a gateway '
                      'chunk)')
    if chunk_mode:
        i, n = chunk_of(a.chunk)
        todo = [i]
        label = os.environ.get('NOISEDT_GW_WORKER_LABEL')
        if not label:
            raise Refusal('--chunk needs NOISEDT_GW_WORKER_LABEL (the gateway sets it)')
        out = Path(a.output_dir)
        if out.exists() and (not out.is_dir() or any(out.iterdir())):
            raise Refusal('the chunk output directory exists and is not empty')
    else:
        todo = list(range(len(UNITS)))
        label = a.host_label
        out = Path(a.output_dir)
        if out.exists():
            raise Refusal(f'--output-dir {out} exists: outputs are append-only, give a fresh one')
    t_all = time.perf_counter()
    pn = pins(root)                                                  # V-x0 (exit 2)
    out.mkdir(parents=True, exist_ok=chunk_mode)
    lines = []

    def log(msg):
        line = f'[{time.perf_counter() - t_all:8.1f} s] {msg}'
        lines.append(line)
        print(line, flush=True)
    code = EXIT_DONE
    walls_all, validity = {}, {}
    for i in todo:
        t0 = time.perf_counter()
        arrays, walls = (run_chunk0 if i == 0 else run_chunk1)(pn, a.smoke, log)
        val = chunk_validity(i, arrays, a.smoke)
        validity[i] = {k: v['passed'] for k, v in val.items()}
        if not all(validity[i].values()):
            code = EXIT_FAIL
        np.savez(out/f'chunk{i}.npz', **arrays)
        keys = chunk0_keys(a.smoke) if i == 0 else chunk1_keys(a.smoke)
        rec = dict(card=CARD, wording=WORDING, chunk=f'{i}/{len(UNITS)}', unit=UNITS[i],
                   smoke=bool(a.smoke), definitions=DEFINITIONS, pins=pn['record'],
                   structures=list(SET_NAMES), models=list(MODELS),
                   m_list=list(m_list(a.smoke)), m_judged=M_JUDGED, m_jackknife=M_JK,
                   kernel_plan=[list(p) for p in kernel_plan(a.smoke)] if i == 1 else None,
                   domain=dict(ix=[IX0, IX1], iz=[IZ0, IZ1], width_cm=WIDTH_CM,
                               height_cm=HEIGHT_CM, pitch_cm=PITCH_CM),
                   npz_keys={k: [keys[k], list(np.asarray(arrays[k]).shape)] for k in sorted(keys)},
                   note=('every computed value is in the npz; this file holds no computed float, '
                         'so it is bitwise across kernels'))
        write_json(out/f'chunk{i}.json', rec)
        walls_all[UNITS[i]] = dict(seconds=time.perf_counter() - t0, steps=walls)
        log(f'chunk {i} done: ' + ', '.join(f'{k} {v}' for k, v in validity[i].items()))
    driver = dict(record='surrogate_xz run driver', card=CARD, chunk=a.chunk,
                  units=[UNITS[i] for i in todo], unit_count=len(UNITS), host_label=label,
                  smoke=bool(a.smoke), provenance=provenance(),
                  blas_kernel=provenance()['blas_kernel'][0],
                  wall_seconds=time.perf_counter() - t_all, walls=walls_all,
                  peak_rss_bytes=_peak_rss_bytes(), validity=validity, exit_code=code, log=lines)
    text = json.dumps(jsonable(driver), sort_keys=True, separators=(',', ':')) + '\n'
    (out/('chunk-driver.json' if chunk_mode else 'driver.json')).write_text(text)
    return code


# ======================================================================== judging
def _pass(x: bool) -> bool:
    return bool(x)


def judge_vx1(a: dict) -> dict:
    per = {n: float(np.max(a[f'vx1__{n}'])) for n in SET_NAMES}
    worst = max(per.values())
    return dict(rule=(f'V-x1: per replica, structure, group, quantity (flux, nu_fission_rate), XZ '
                      f'summed over the 45 columns against the two Z slices, abs-max relative over '
                      f'the 40 rows <= {VX1_RTOL:g}'), per_structure=per, worst=worst,
                bound=VX1_RTOL, passed=_pass(worst <= VX1_RTOL))


def judge_vx2(a: dict) -> dict:
    blk = float(np.max(a['vx2__block_rel']))
    kr = float(a['vx2__k_rel'])
    return dict(rule=(f'V-x2: uniform medium (bin ix {ORACLE_BIN[0]}, iz {ORACLE_BIN[1]}), 6 x 8 '
                      f'grid, m = 1, x reflecting, z zero flux: block at omega 0 and 10 rad/s '
                      f'within {VX2_BLOCK_RTOL:g} of fv2d\'s abs max (same nu scale); k within '
                      f'{VX2_K_RTOL:g} relative of fv2d k1'),
                block_rel=a['vx2__block_rel'], block_rel_max=blk, k_rel=kr,
                k_tool=float(a['vx2__k_tool']), k_fv2d=float(a['vx2__k_fv2d']),
                passed=_pass(blk <= VX2_BLOCK_RTOL and kr <= VX2_K_RTOL))


def judge_vx3(a: dict) -> dict:
    kr = float(a['vx3__k_rel'])
    nr = abs(float(a['vx3__N']) - float(a['vx3__N_ref']))/abs(float(a['vx3__N_ref']))
    br = _rel(a['vx3__beta_eff_by_family'], a['vx3__beta_eff_by_family_ref'])
    bs = abs(float(np.sum(a['vx3__beta_eff_by_family'])) - float(np.sum(
        a['vx3__beta_eff_by_family_ref'])))/float(np.sum(a['vx3__beta_eff_by_family_ref']))
    lr = abs(float(a['vx3__Lambda_s']) - float(a['vx3__Lambda_ref']))/float(a['vx3__Lambda_ref'])
    tr = _rel(a['vx3__theta'], a['vx3__theta_ref'])
    ok = kr <= VX3_K_RTOL and max(nr, br, bs, lr) <= VX3_RED_RTOL and tr <= VX3_THETA_RTOL
    return dict(rule=(f'V-x3: the CASMO-4 z set on its own cells as two identical columns, x '
                      f'reflecting: k within {VX3_K_RTOL:g} of static_state(set, 8).k; N, beta_eff '
                      f'(by family abs-max and total), Lambda within {VX3_RED_RTOL:g} of '
                      f'reduction; theta at the 12 table omegas within {VX3_THETA_RTOL:g} '
                      f'(abs-max relative) of P9 casmo-4__theta_own[:, 10, 10]'),
                k_rel=kr, N_rel=nr, beta_eff_by_family_rel=br, beta_eff_rel=bs, Lambda_rel=lr,
                theta_rel=tr, passed=_pass(ok))


def judge_vx4(a: dict, prefixes) -> dict:
    nm = max(abs(float(a[p + 'N'].ravel()[j]) - 1.0) for p in prefixes
             for j in range(a[p + 'N'].size))
    fm = max(float(np.max(a[p + 'form_rel'])) for p in prefixes)
    return dict(rule=(f'V-x4: |N - 1| <= {VX4_N_TOL:g} and the operator and chi_d forms of '
                      f'beta_eff within {VX4_FORM_RTOL:g}, every x-z and control state'),
                n_states=sum(int(a[p + 'N'].size) for p in prefixes), N_minus_1_max=nm,
                form_rel_max=fm, passed=_pass(nm <= VX4_N_TOL and fm <= VX4_FORM_RTOL))


def judge_vx5(a: dict, prefixes) -> dict:
    pos = all(bool(np.all(a[p + 'flux_positive'])) and bool(np.all(a[p + 'adjoint_positive']))
              for p in prefixes)
    adj = max(float(np.max(a[p + 'k_adj_rel'])) for p in prefixes)
    crit = max(float(np.max(a[p + 'critical_residual'])) for p in prefixes)
    return dict(rule=(f'V-x5: phi0 and psi0 positive, |k_adj - k| <= {VX5_ADJ_RTOL:g} k, critical '
                      f'residual ||A(0) x0|| / ||F x0|| <= {VX5_CRIT_MAX:g}, every state'),
                positive=pos, k_adj_rel_max=adj, critical_residual_max=crit,
                passed=_pass(pos and adj <= VX5_ADJ_RTOL and crit <= VX5_CRIT_MAX))


def f_values(a: dict, name: str, m: int) -> dict:
    g = {mdl: float(a[f'static__{name}__{mdl}__m{m}__gamma']) for mdl in MODELS}
    L = {mdl: float(a[f'static__{name}__{mdl}__m{m}__Lambda_s']) for mdl in MODELS}
    gT = float(a['targets__beta_T'])/float(np.mean(a['targets__s_r']))
    LT = float(a['targets__Lambda_T'])
    return dict(gamma_xz=g['xz'], gamma_ctrl=g['ctrl'], Lambda_xz=L['xz'], Lambda_ctrl=L['ctrl'],
                gamma_T=gT, Lambda_T=LT, f_beta=f_beta(g['xz'], g['ctrl'], gT),
                f_Lambda=f_lambda(L['xz'], L['ctrl'], LT),
                b_beta=math.log(gT/g['ctrl']), b_Lambda=math.log(L['ctrl']/LT))


def uncertainty(a: dict, fv4: dict) -> dict:
    gT, LT = fv4['gamma_T'], fv4['Lambda_T']
    fb = [f_beta(x, c, gT) for x, c in zip(a['jk__xz__gamma'], a['jk__ctrl__gamma'])]
    fl = [f_lambda(x, c, LT) for x, c in zip(a['jk__xz__Lambda_s'], a['jk__ctrl__Lambda_s'])]
    ln_g = np.log(np.asarray(a['targets__beta_T_r'])/np.asarray(a['targets__s_r']))
    ln_L = np.log(np.asarray(a['targets__Lambda_T_r']))
    sq = math.sqrt(ln_g.size)
    se_lng = float(np.std(ln_g, ddof=1))/sq
    se_lnL = float(np.std(ln_L, ddof=1))/sq
    out = {}
    for key, f_jk, se_ln, b in (('f_beta', fb, se_lng, fv4['b_beta']),
                                ('f_Lambda', fl, se_lnL, fv4['b_Lambda'])):
        se_jk = jackknife_se(f_jk)
        se_t = abs(fv4[key]/b)*se_ln
        out[key] = dict(f_jackknife=np.asarray(f_jk), se_jk=se_jk, se_target=se_t,
                        se_ln_target=se_ln, se_f=math.sqrt(se_jk**2 + se_t**2))
    return out


def cmd_tolerance_spec(a, argv) -> int:
    out = Path(a.out)
    if out.exists():
        raise Refusal(f'--out {out} exists (fresh files only)')
    keys = {k: ('equal' if kind in ('i', 'b') else {'rel': VX9_RTOL})
            for k, kind in sorted(chunk0_keys(False).items())}
    spec = dict(format=1, record='surrogate_xz P9d2r overlap tolerance spec (V-x9)',
                note=(f'{CARD}: the owl overlap of chunk 0 (OPENBLAS_CORETYPE=Haswell) within '
                      f'{VX9_RTOL:g} relative (abs-max per array) of the cluster chunk 0 for every '
                      'recorded float; integers and flags equal; chunk0.json bitwise'),
                default='equal', keys=keys)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(spec, indent=1, sort_keys=True) + '\n')
    print(f'tolerance-spec: {len(keys)} keys -> {out} (sha256 {sha256_file(out)})')
    return EXIT_DONE


def _find(dirs, name: str) -> Path:
    hits = [Path(d)/name for d in dirs if (Path(d)/name).is_file()]
    if len(hits) != 1:
        raise Refusal(f'--runs: {name} found {len(hits)} times (one expected)')
    return hits[0]


def _load_npz(p: Path) -> dict:
    with np.load(p, allow_pickle=False) as z:
        return {k: np.array(z[k]) for k in z.files}


def _chunk_records(files, found: dict) -> dict:
    """Read gateway chunk manifests (record 'farm-chunk-manifest') or the tool's driver
    records; check every chunk 0..1 appears once, one commit and kernel, and each chunk's
    output sha256 against the files read."""
    per, heads = {}, []
    for f in files:
        d = json.loads(Path(f).read_text())
        if d.get('record') == 'farm-chunk-manifest':
            drv = d.get('driver') or {}
            idx = int(d['chunk_index'])
            outs = {o['path'] if isinstance(o, dict) else None: o.get('sha256')
                    for o in d.get('outputs') or [] if isinstance(o, dict)}
            heads.append(dict(source='gateway chunk manifest', chunk=d.get('chunk'),
                              commit=d.get('sha'), tree=d.get('tree'), worker=d.get('worker'),
                              kernel_probed=d.get('kernel_probed'), env_h8=d.get('env_h8'),
                              wall_s=d.get('wall_s'), driver_exit=d.get('driver_exit'),
                              smoke=drv.get('smoke'), outputs=outs,
                              driver_wall_s=drv.get('wall_seconds'),
                              peak_rss_bytes=drv.get('peak_rss_bytes'),
                              gateway_job_id=d.get('gateway_job_id'), run=d.get('run'),
                              map_sha256=d.get('map_sha256'),
                              inputs_sha256=(d.get('inputs_check') or {}).get('sha256')))
        elif d.get('record') == 'surrogate_xz run driver':
            idx = None if d.get('chunk') is None else int(str(d['chunk']).split('/')[0])
            heads.append(dict(source='tool driver record', chunk=d.get('chunk'),
                              commit=d['provenance'].get('head'),
                              tree=d['provenance'].get('tree_id'), worker=d.get('host_label'),
                              kernel_probed=d.get('blas_kernel'), smoke=d.get('smoke'),
                              outputs=None, driver_wall_s=d.get('wall_seconds'),
                              peak_rss_bytes=d.get('peak_rss_bytes'), units=d.get('units')))
        else:
            raise Refusal(f'--chunk-records {f}: neither a gateway chunk manifest nor a '
                          'surrogate_xz driver record')
        h = heads[-1]
        idxs = [idx] if idx is not None else list(range(len(UNITS)))
        for i in idxs:
            if i in per:
                raise Refusal(f'--chunk-records: chunk {i} appears twice')
            per[i] = h
    if sorted(per) != list(range(len(UNITS))):
        raise Refusal(f'--chunk-records: chunks {sorted(per)}, 0..{len(UNITS) - 1} expected')
    commits = {h['commit'] for h in heads}
    kernels = {str(h['kernel_probed']).lower() for h in heads}
    if len(commits) != 1 or None in commits:
        raise Refusal(f'--chunk-records: the chunks name commits {sorted(map(str, commits))}')
    if len(kernels) != 1:
        raise Refusal(f'--chunk-records: the chunks ran on kernels {sorted(kernels)}')
    for i, h in per.items():
        if h['outputs'] is not None:
            for name in (f'chunk{i}.npz', f'chunk{i}.json'):
                if h['outputs'].get(name) != sha256_file(found[name]):
                    raise Refusal(f'--chunk-records: {name} does not match chunk {i}\'s manifest '
                                  'sha256')
    return dict(per_chunk={str(i): {k: v for k, v in h.items() if k != 'outputs'}
                           for i, h in sorted(per.items())},
                commit=commits.pop(), kernel=kernels.pop())


def overlap_binding(path, recs: dict, ov_dir, runs, ov_files: dict) -> dict:
    """V-x9's overlap record (REV-04b6847-01): a gateway overlap-run chunk manifest (record
    farm-chunk-manifest with overlap_of) of chunk 0, bound to the cluster chunk 0's gateway
    manifest: the same run, map, commit, tree and inputs digest; overlap_of its job id; forced
    Haswell (kernel_set and kernel_probed Haswell, the driver's OPENBLAS_CORETYPE Haswell);
    another worker and another directory; its outputs' sha256 those of the overlap files.
    Refusal (exit 2) otherwise: an unbound overlap is invalid input, as an unbound chunk record
    is in _chunk_records."""
    d = json.loads(Path(path).read_text())
    c0 = recs['per_chunk']['0']
    if c0.get('source') != 'gateway chunk manifest' or not c0.get('gateway_job_id'):
        raise Refusal('V-x9: the cluster chunk 0 record is not a gateway chunk manifest (no job '
                      'id to bind an overlap to)')
    if d.get('record') != 'farm-chunk-manifest' or not d.get('overlap_of'):
        raise Refusal('--overlap-chunk-record: not a pytest_job overlap-run chunk manifest '
                      '(record farm-chunk-manifest with overlap_of)')
    drv = d.get('driver') or {}
    core = ((drv.get('provenance') or {}).get('threads') or {}).get('OPENBLAS_CORETYPE')
    outs = {o.get('path'): o.get('sha256') for o in d.get('outputs') or [] if isinstance(o, dict)}
    checks = dict(
        chunk_0=d.get('chunk_index') == 0, accepted=d.get('accepted') is True,
        overlap_of_chunk0_job=d.get('overlap_of') == c0['gateway_job_id'],
        run=d.get('run') == c0.get('run'), map_sha256=d.get('map_sha256') == c0.get('map_sha256'),
        commit=d.get('sha') == recs['commit'], tree=d.get('tree') == c0.get('tree'),
        inputs_sha256=bool(d.get('inputs_check')) and
        (d.get('inputs_check') or {}).get('sha256') == c0.get('inputs_sha256'),
        kernel_forced_haswell=(d.get('kernel_set') == 'Haswell'
                               and d.get('kernel_probed') == 'Haswell' and core == 'Haswell'),
        another_worker=d.get('worker') != c0.get('worker'),
        another_directory=Path(ov_dir).resolve() not in {Path(r).resolve() for r in runs},
        outputs_sha256=all(outs.get(n) == sha256_file(f) for n, f in ov_files.items()))
    bad = [k for k, v in checks.items() if not v]
    if bad:
        raise Refusal(f'V-x9: the overlap is not bound to the cluster chunk 0 ({", ".join(bad)})')
    return dict(checks=checks, overlap_of=d['overlap_of'], worker=d.get('worker'),
                kernel_set=d.get('kernel_set'), kernel_probed=d.get('kernel_probed'),
                commit=d.get('sha'), run=d.get('run'))


def judge_vx9(c0: dict, ov: dict) -> dict:
    keys = chunk0_keys(bool(c0['smoke']))
    per, bad = {}, []
    for k, kind in keys.items():
        a, b = np.asarray(ov[k]), np.asarray(c0[k])
        if a.shape != b.shape or a.dtype != b.dtype:
            per[k] = math.inf
        elif kind in ('i', 'b'):
            per[k] = 0.0 if np.array_equal(a, b) else math.inf
        else:
            per[k] = _rel(a, b)
        if not per[k] <= VX9_RTOL:
            bad.append(k)
    worst = max(per.items(), key=lambda kv: kv[1])
    return dict(rule=(f'V-x9: the owl overlap of chunk 0 (Haswell forced) within {VX9_RTOL:g} '
                      'relative (abs-max per array) of the cluster chunk 0, every recorded float; '
                      'integers and flags equal'),
                n_keys=len(per), worst_key=worst[0], worst_rel=worst[1], failing=bad,
                passed=not bad)


def cmd_summary(a, argv) -> int:
    out = Path(a.output_dir)
    if out.exists():
        raise Refusal(f'--output-dir {out} exists: outputs are append-only, give a fresh one')
    found = {n: _find(a.runs, n) for n in ('chunk0.npz', 'chunk0.json', 'chunk1.npz',
                                            'chunk1.json')}
    c0, c1 = _load_npz(found['chunk0.npz']), _load_npz(found['chunk1.npz'])
    j0 = json.loads(found['chunk0.json'].read_text())
    j1 = json.loads(found['chunk1.json'].read_text())
    smoke = bool(c0['smoke'])
    if bool(c1['smoke']) != smoke or j0.get('smoke') != smoke or j1.get('smoke') != smoke:
        raise Refusal('the chunks disagree on --smoke')
    for j in (j0, j1):
        if j.get('card') != CARD:
            raise Refusal('a chunk record is not of this card phase')
    pin_ok = j0['pins'] == j1['pins']
    _check_keys(c0, chunk0_keys(smoke), 'chunk0.npz')
    _check_keys(c1, chunk1_keys(smoke), 'chunk1.npz')
    recs = _chunk_records(a.chunk_records, found)
    if bool(a.overlap_runs) != bool(a.overlap_chunk_record):
        raise Refusal('--overlap-runs and --overlap-chunk-record go together')
    ms = (1,) if smoke else M_LIST
    mj = 1 if smoke else M_JUDGED
    # validity
    pref0 = _state_prefixes(c0)
    pref1 = [f'kernel__{lab}__state__' for lab in kernel_labels(smoke)]
    V = {'V-x0': dict(rule=('V-x0: pins, checked by run (exit 2 on a mismatch); the chunks record '
                           'the same pins'), pins=j0['pins'], passed=bool(pin_ok)),
         'V-x1': judge_vx1(c0), 'V-x2': judge_vx2(c0), 'V-x3': judge_vx3(c0)}
    v4a, v4b = judge_vx4(c0, pref0), judge_vx4(c1, pref1)
    v5a, v5b = judge_vx5(c0, pref0), judge_vx5(c1, pref1)
    V['V-x4'] = dict(rule=v4a['rule'], chunk0=v4a, chunk1=v4b,
                     passed=v4a['passed'] and v4b['passed'])
    V['V-x5'] = dict(rule=v5a['rule'], chunk0=v5a, chunk1=v5b,
                     passed=v5a['passed'] and v5b['passed'])
    g6 = float(c0[f'static__{JUDGED}__ctrl__m{mj}__gamma'])
    L6 = float(c0[f'static__{JUDGED}__ctrl__m{mj}__Lambda_s'])
    e_g, e_L = abs(g6/RECORD_1D_GAMMA - 1.0), abs(L6/RECORD_1D_LAMBDA_S - 1.0)
    V['V-x6'] = dict(rule=(f'V-x6: |gamma_ctrl/1.03203 - 1| <= {VX6_GAMMA_TOL:g} and '
                           f'|Lambda_ctrl/125.382 us - 1| <= {VX6_LAMBDA_TOL:g} (CASMO-4, m = '
                           f'{M_JUDGED})'), gamma_ctrl=g6, Lambda_ctrl_s=L6, gamma_dev=e_g,
                     Lambda_dev=e_L, passed=bool(e_g <= VX6_GAMMA_TOL and e_L <= VX6_LAMBDA_TOL))
    fv = {m: f_values(c0, JUDGED, m) for m in ms}
    if smoke:
        d7 = dict(f_beta=0.0, f_Lambda=0.0)
    else:
        d7 = {k: abs(fv[M_JUDGED][k] - fv[M_JK][k]) for k in ('f_beta', 'f_Lambda')}
    V['V-x7'] = dict(rule=(f'V-x7: |f(m = 4) - f(m = 2)| <= {VX7_F_TOL:g} for f_beta and f_Lambda'),
                     **{f'{k}_diff': v for k, v in d7.items()}, evaluated=not smoke,
                     passed=bool(not smoke and max(d7.values()) <= VX7_F_TOL))
    lnx = math.log(float(c0[f'static__{SPECTRUM_CONTROL}__xz__m{mj}__gamma'])
                   / float(c0[f'static__{SPECTRUM_CONTROL}__ctrl__m{mj}__gamma']))
    V['V-x8'] = dict(rule=(f'V-x8: CASMO-2 (chi_d = chi_p = [1, 0]) |ln(gamma_xz/gamma_ctrl)| <= '
                           f'{VX8_LN_TOL:g} at m = {M_JUDGED}'), structure=SPECTRUM_CONTROL,
                     ln_ratio=lnx, passed=bool(abs(lnx) <= VX8_LN_TOL))
    ov_rec = None
    if a.overlap_runs:
        ovn = _find([a.overlap_runs], 'chunk0.npz')
        ovj = _find([a.overlap_runs], 'chunk0.json')
        binding = overlap_binding(a.overlap_chunk_record, recs, a.overlap_runs, a.runs,
                                  {'chunk0.npz': ovn, 'chunk0.json': ovj})
        ov = _load_npz(ovn)
        _check_keys(ov, chunk0_keys(smoke), 'overlap chunk0.npz')
        ov_rec = json.loads(Path(a.overlap_chunk_record).read_text())
        v9 = judge_vx9(c0, ov)
        v9['chunk0_json_bitwise'] = sha256_file(ovj) == sha256_file(found['chunk0.json'])
        # judged on the parsed JSON (no computed float, no provenance in it): the gateway
        # rewrites fetched JSON (indent 2, sorted keys), so the bytes test only formatting
        v9['chunk0_json_equal'] = (json.loads(Path(ovj).read_text())
                                   == json.loads(found['chunk0.json'].read_text()))
        v9['overlap_kernel'] = ov_rec.get('kernel_probed') or ov_rec.get('blas_kernel')
        v9['overlap_worker'] = ov_rec.get('worker') or ov_rec.get('host_label')
        v9['overlap_binding'] = binding
        v9['passed'] = bool(v9['passed'] and v9['chunk0_json_equal'])
        V['V-x9'] = v9
    else:
        V['V-x9'] = dict(rule='V-x9: the owl overlap of chunk 0 within 1e-9', evaluated=False,
                         passed=False, note='no overlap given: not evaluated')
    # acceptance
    f4 = fv[mj]
    unc = uncertainty(c0, f4)
    C1 = dict(rule=f'C-x1: f_beta in [{CONFIRM[0]}, {CONFIRM[1]}] (CASMO-4, m = {M_JUDGED})',
              f=f4['f_beta'], band=band(f4['f_beta']), **unc['f_beta'],
              passed=bool(band(f4['f_beta']) == 'confirmed'))
    C2 = dict(rule=f'C-x2: f_Lambda in [{CONFIRM[0]}, {CONFIRM[1]}] (CASMO-4, m = {M_JUDGED})',
              f=f4['f_Lambda'], band=band(f4['f_Lambda']), **unc['f_Lambda'],
              passed=bool(band(f4['f_Lambda']) == 'confirmed'))
    lab2 = 'xz_m1' if smoke else 'xz_m2'
    om = c1['omega']
    k2 = f'kernel__{lab2}__'
    w2 = c1[k2 + 'omega']
    pk2 = pk_xz(c1[k2 + 'state__beta_eff_by_family'], c1[k2 + 'lambda'],
                  float(c1[k2 + 'state__Lambda_s']), w2, 'x-z m = 2')
    self2 = np.abs(c1[k2 + 'theta'])/np.abs(pk2) - 1.0
    if smoke:
        C3 = dict(rule='C-x3 (smoke: table omegas only, not judged)', evaluated=False,
                  max_abs_dev=float(np.max(np.abs(self2))), passed=False)
    else:
        C3 = T.criterion(np.abs(c1[k2 + 'theta'])/np.abs(pk2), w2, CX3_RANGE, CX3_N, 'C-x3')
        C3['rule'] = (f'C-x3: ||theta_xz|/|PK_xz| - 1| <= {CX3_TOL:g} at every grid omega in '
                      f'[0.01, 316.2] rad/s ({CX3_N} points), x-z m = 2')
    se_ok = max(C1['se_f'], C2['se_f']) <= SE_F_MAX
    # readings: the kernel table
    t_idx = [int(x) for x in c1['table_index']]
    ref = c1['ref']
    r1d = np.abs(c1['theta_1d'])/np.abs(ref)
    tf = C.PKParameters(c0['targets__beta_T_by_family'], c0['targets__lambda_T'],
                        float(c0['targets__Lambda_T']), 'TFM')
    pk_tfm = C.pk_transfer(T.PK_FORM[0], T.PK_FORM[1], om, tf)
    table = []
    kern = {}
    for lab in kernel_labels(smoke):
        k = f'kernel__{lab}__'
        w = c1[k + 'omega']
        idx = T.locate(om, list(w))
        pk = pk_xz(c1[k + 'state__beta_eff_by_family'], c1[k + 'lambda'],
                     float(c1[k + 'state__Lambda_s']), w, lab)
        kern[lab] = dict(idx=idx, r=np.abs(c1[k + 'theta'])/np.abs(ref[idx]),
                         phase=np.angle(c1[k + 'theta']/ref[idx]),
                         self_err=np.abs(c1[k + 'theta'])/np.abs(pk) - 1.0,
                         pk_over_tfm=np.abs(pk)/np.abs(pk_tfm[idx]))
    xz_lab, ctrl_lab = (('xz_m1', 'ctrl_m1') if smoke else ('xz_m2', 'ctrl_m2'))
    m4_lab = 'xz_m1_table' if smoke else 'xz_m4'
    for x, i in zip(T.TABLE_EXPONENTS, t_idx):
        row = dict(log10_omega=x, omega=float(om[i]), r_1d=float(r1d[i]),
                   self_err_tfm=float(np.abs(ref[i])/np.abs(pk_tfm[i]) - 1.0))
        for lab in kernel_labels(smoke):
            kk = kern[lab]
            if i in kk['idx']:
                j = kk['idx'].index(i)
                row[f'r_{lab}'] = float(kk['r'][j])
                row[f'phase_{lab}'] = float(kk['phase'][j])
                row[f'self_err_{lab}'] = float(kk['self_err'][j])
                row[f'pk_over_tfm_{lab}'] = float(kk['pk_over_tfm'][j])
        rx, rc = row[f'r_{xz_lab}'], row[f'r_{ctrl_lab}']
        row['removed_vs_ctrl'] = (rc - rx)/(rc - 1.0) if rc != 1.0 else math.nan
        row['removed_vs_1d'] = (row['r_1d'] - rx)/(row['r_1d'] - 1.0) if row['r_1d'] != 1.0 \
            else math.nan
        if f'r_{m4_lab}' in row:
            row['r_m4_over_m2'] = row[f'r_{m4_lab}']/rx
        table.append(row)
    readings = dict(
        statics={n: {mdl: {f'm{m}': dict(k=float(c0[f'static__{n}__{mdl}__m{m}__k']),
                                         gamma=float(c0[f'static__{n}__{mdl}__m{m}__gamma']),
                                         beta_eff=float(c0[f'static__{n}__{mdl}__m{m}__beta_eff']),
                                         beta_pw=float(c0[f'static__{n}__{mdl}__m{m}__beta_pw']),
                                         Lambda_s=float(c0[f'static__{n}__{mdl}__m{m}__Lambda_s']),
                                         Lambda_share_by_group=c0[
                                             f'static__{n}__{mdl}__m{m}__Lambda_share_by_group'])
                                 for m in ms} for mdl in MODELS} for n in SET_NAMES},
        f_by_m={f'm{m}': fv[m] for m in ms}, uncertainty=unc,
        y_residual=dict(gamma_T_over_gamma_xz=f4['gamma_T']/f4['gamma_xz'],
                        Lambda_xz_over_Lambda_T=f4['Lambda_xz']/f4['Lambda_T']),
        d_x3_levels={n: {str(lv): int((c0[f'bins__{n}__tau_level'] == lv).sum())
                         for lv in range(len(HALF_WIDTHS) + 1)} for n in SET_NAMES},
        d_x2_zero_flux={n: int((c0[f'bins__{n}__zero_level'] > 0).sum()) for n in SET_NAMES},
        jackknife_refilled=c0['jk__refilled'], kernel_table=table,
        gamma_T_vs_attribution_g_op=f4['gamma_T']/float(c0['targets__g_op_attribution']) - 1.0)
    judged = dict(V, **{'C-x1': C1, 'C-x2': C2, 'C-x3': C3})
    passed = all(bool(v.get('passed')) for v in judged.values()) and se_ok and not smoke
    stops = []
    for nm, c in (('C-x1', C1), ('C-x2', C2)):
        if c['band'] in ('refuted', 'overshoot', 'partial', 'undefined'):
            stops.append(f'{nm} {c["band"]}')
    if not se_ok:
        stops.append(f'se_f > {SE_F_MAX:g}')
    for nm in ('V-x0', 'V-x1', 'V-x2', 'V-x3', 'V-x4', 'V-x5', 'V-x6', 'V-x7', 'V-x8', 'V-x9',
               'C-x3'):
        if not judged[nm].get('passed'):
            stops.append(f'{nm} failed or not evaluated')
    rec = dict(card=CARD, wording=WORDING, smoke=smoke, definitions=DEFINITIONS,
               chunk_records=recs, of_record=bool(passed and a.overlap_runs is not None),
               judged=judged, se_f_ok=bool(se_ok), readings=readings, passed=bool(passed),
               stop_for_owner=stops,
               outcome=('confirmed: C-x1, C-x2 confirmed and C-x3 passes' if passed else
                        'no verdict or not confirmed: stop for the owner (card, Reading the '
                        'outcome)'))
    out.mkdir(parents=True)
    arrays = dict(omega=om, self_err_xz_m2=self2, r_1d=r1d)
    for lab, kk in kern.items():
        arrays[f'r_{lab}'] = kk['r']
        arrays[f'phase_{lab}'] = kk['phase']
        arrays[f'self_err_{lab}'] = kk['self_err']
    np.savez(out/'summary.npz', **arrays)
    write_json(out/'summary.json', rec)
    code = EXIT_DONE if passed else EXIT_FAIL
    files = sorted(p for p in out.rglob('*') if p.is_file())
    man = dict(kind='surrogate_xz summary record', card=CARD, verdict=dict(passed=bool(passed),
               exit_code=code), artifacts_sha256={str(p.relative_to(out)): sha256_file(p)
                                                  for p in files},
               inputs_sha256={str(Path(p).name): sha256_file(p) for p in found.values()},
               provenance=provenance(), argv=list(argv))
    write_json(out/'manifest.json', man)
    print('summary: ' + ', '.join(f'{k} {bool(v.get("passed"))}' for k, v in judged.items())
          + f'; f_beta {C1["f"]:.4f} +- {C1["se_f"]:.4f} ({C1["band"]}), f_Lambda '
          f'{C2["f"]:.4f} +- {C2["se_f"]:.4f} ({C2["band"]})')
    return code


# ======================================================================== main
def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog='surrogate_xz.py', description=__doc__.split('\n\n')[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog='Exit codes: 0 done, 1 a judged item failed (record '
                                        'written), 2 invalid input or other error.')
    sub = ap.add_subparsers(dest='cmd', required=True)
    root_help = ('repository root holding the pinned 00runs/ records (default: this tool\'s '
                 'tree; from a worktree give the main checkout; a gateway job gives its staged '
                 'inputs)')
    r = sub.add_parser('run', help='chunk 0 (validity oracles, statics, jackknife) and chunk 1 '
                                   '(kernels)',
                       description=('Card ' + CARD + ': the x-z surrogate and its control from the '
                                    'P4c3 XZ tallies. Chunk 0: V-x1 to V-x3, the statics of '
                                    'CASMO-4, -2, -8 (x-z and control, m = 1, 2, 4) and the '
                                    'CASMO-4 jackknife at m = 2; chunk 1: the kernels. Writes '
                                    'chunk<i>.npz, chunk<i>.json, and chunk-driver.json (--chunk) '
                                    'or driver.json.'),
                       epilog=('Exit codes: 0 the chunk\'s checks (V-x1 to V-x5) pass; 1 one '
                               'fails, the record written; 2 invalid input, a pin mismatch (V-x0), '
                               'a D-x3 window failure or a non-fresh --output-dir.'))
    r.add_argument('--output-dir', required=True,
                   help='fresh directory (with --chunk: the gateway\'s empty {out})')
    g = r.add_mutually_exclusive_group(required=True)
    g.add_argument('--host-label', default=None,
                   help='label of the host (a local run of both chunks); never a hostname')
    g.add_argument('--chunk', default=None, metavar='i/2',
                   help='one gateway chunk (label from NOISEDT_GW_WORKER_LABEL)')
    r.add_argument('--root', default=str(REPO), help=root_help)
    r.add_argument('--smoke', action='store_true',
                   help='every m = 1, kernels on the 12 table omegas only: never of record')
    s = sub.add_parser('summary', help='judge V-x0 to V-x9 and C-x1 to C-x3; the readings',
                       description=('Card ' + CARD + ': judges the chunk records and writes '
                                    'summary.json, summary.npz and manifest.json last.'),
                       epilog=('Exit codes: 0 every judged item passes and the outcome is '
                               'confirmed; 1 a judged item fails or is not evaluated (V-x9 '
                               'without an overlap), the record written; 2 invalid input.'))
    s.add_argument('--runs', nargs='+', required=True,
                   help='directories holding chunk0.{npz,json} and chunk1.{npz,json}')
    s.add_argument('--chunk-records', nargs='+', required=True,
                   help='gateway chunk-manifest.json files (or the tool\'s driver records)')
    s.add_argument('--overlap-runs', default=None, help='the owl overlap of chunk 0 (outputs)')
    s.add_argument('--overlap-chunk-record', default=None,
                   help='the overlap\'s chunk manifest (or driver record)')
    s.add_argument('--output-dir', required=True, help='fresh directory (append-only)')
    t = sub.add_parser('tolerance-spec', help='the overlap tolerance spec (V-x9)')
    t.add_argument('--out', required=True, help='a new file')
    return ap


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    try:
        a = parser().parse_args(argv)
    except SystemExit as exc:
        return EXIT_INVALID if exc.code else EXIT_DONE
    fn = {'run': cmd_run, 'summary': cmd_summary, 'tolerance-spec': cmd_tolerance_spec}[a.cmd]
    try:
        return fn(a, argv)
    except Refusal as exc:
        print(f'surrogate_xz {a.cmd}: refused: {exc}', file=sys.stderr)
        return EXIT_INVALID
    except Exception as exc:                        # any other error: exit 2, no manifest
        print(f'surrogate_xz {a.cmd}: error: {type(exc).__name__}: {exc}', file=sys.stderr)
        return EXIT_INVALID


if __name__ == '__main__':
    sys.exit(main())

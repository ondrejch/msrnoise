"""TASK-20261012-04 P7a (card P7 and the P7 addendum 2026-10-22): the MSRE
delayed-column kernels (``tools/tfm_msre.py delayed-columns
banks|generate|run|export|merge|compare``), the D10 producer ``('TFM-MSRE P7',
'ce delayed-column kernel', 1)`` in ``msrnoise.tfm.readers`` and its
validator checks (``validate._check_msre_dc_chain``,
``delayed_column_identities``).

References are the test author's own:

- the card: the source of addendum 3.2 (one material-11 term per fueled C2
  bin and a material-32 term in each basket bin, strength 1/n per bin split
  V11 : phi_32 V32, CylindricalIndependent r PowerLaw(n = 1), phi
  Uniform(0, 2 pi), z Uniform, origin 0, resample,
  source_rejection_fraction 1e-5, Discrete energies with p = w / sum w);
  BK1-BK3 (3.3); DC3's column totals and the rerun rule (3.4: seed s + 10,
  the failing bins only, ceil(4 x 1e5 x |F| / 298) particles, per-birth
  values of each run kept); DC4 as amended (3.5); DC6a's reading (3.6);
  CP1-CP3 (3.7); SC1-SC2 (3.8); the necluster build of fact U2 (Z1);
- a synthetic world of this module: two nested cylindrical meshes with one
  azimuthal bin (C2 4 x 3, C1 3 x 2), salt in 8 C2 bins (one of them a
  head bin with 3e-4 of its volume), the basket in 2 of them, every array
  of the kernel built here in the card's orientation and laid out in the
  OpenMC flat order with this module's index formula
  (``test_tfm_msre_p2.openmc_flat``);
- DC1-DC4 and DC6a of the records of record re-derived with numpy from the
  kernels, the P3 exports and the P1 volume record; SC1-SC2 from the
  generated settings.xml by this module's XML reading.

What is checked:

1. The registry and the constants: the D10 producer (role
   ``delayed_columns``, run tool, spec name, file names), the tool's copies
   of the reader strings, the card's numbers (seeds, budgets, the rerun
   rule, 1e-5, 2000, 3 %, 1e-12, 1e-10, 200, 1e7, CP1-CP3), the P3 bank pins
   against the card's prefixes (U6) and the necluster build (Z1).
2. The source table (SC1, SC2) on the synthetic volumes with this module's
   arithmetic; the rerun budget (3.4) at 298 bins.
3. ``generate`` (synthetic volume record, deck c2): the settings.xml read
   back here (terms, materials, edges, strengths, the split, the energies
   and probabilities bitwise with weights other than 1, the run settings,
   the opt-in line), the spec (SC1, SC2, tallies with the collision
   estimator, of_record per budget, build and bank record), the rerun and
   the refusals; the OpenMC XML of a term (needs openmc).
4. ``banks`` on synthetic state points (needs h5py): pins checked before the
   file is opened (a mismatch exit 2 with nothing written), read-only access,
   delayed_group >= 1 with family 1, the pooled order, BK1 refusals, BK3 at
   its boundary (pooled, inclusive), of_record, the necluster site on a
   fake identity; the bank record loader.
5. ``run``: the CP2 cap gate at equality and one double below (exit 3), its
   projection (histories / the smoke's active rate + its initialization
   time), the threads, the site and tree rules.
6. ``export`` on raw tallies in the OpenMC flat layout (statepoint reader
   stubbed): every tallied array equals the model bitwise, the derived
   arrays this module's recomputation, DC1-DC4 (exit 1 on a DC1, DC2 or DC4
   failure), DC3 at its boundary; refusals; then the validator on the
   kernel (all checks pass) and one-at-a-time refusals of the chain, the
   source table, DC1, DC2 (column totals per born bin, moment 0 per element,
   nesting of the column totals), DC4 and transposition.
7. ``merge`` (DC3's seed<s>m): per-birth values of the rerun in its bins,
   the original elsewhere, the C1 slices recomputed, born_histories, the
   validator's merge chain; refusals.
8. ``compare`` (DC6a as amended 2026-10-22, owner after the results: "Amend
   to per birth": the eigen column per delayed-born birth, B_r the birth
   fractions; the preregistered sum_M x births beside it as 'original'; the
   inverse-variance mean, not preregistered) on stand-in datasets against
   this module's formula, the inverse-variance mean's bins (se_r finite
   and > 0; TASK-20261124-03 M6), the cut H_b >= 200 at the doubles
   nearest 200 (at 1e7 histories H_b never equals 200.0; the inclusive
   rule at a budget where it can), and the CLI with its summary.
9. Real data (skip without ``00runs/``; probes through
   ``tests/path_probe.py``): the bank record (BK1-BK3) against the P3 run
   records and SHA256SUMS; SC1-SC2 from the generated settings.xml and the
   P1 volume record; DC1-DC4 per kernel; DC5 on owl (strict, the chain
   relinked to the owl copies, and the check CLI); DC6a re-derived from the
   five P3 exports (the first record, the preregistered form; the amended
   per-birth record with its 'original' block, which equals the first
   record bit for bit; the compare CLI reproduces it, opt-in
   ``MSRNOISE_MSRE_P7A_FULL=1``); CP1-CP3 from the
   recorded logs; the run tree's SHA256SUMS against the owl copies
   (settings.xml against the generated copies, owner 2026-10-22 PB2 "Verify
   by checksum") and the code tree against the commit's blobs.

The default tests need numpy. The bank tests run on h5py files where h5py
is importable and always on this module's stand-in for h5py.File (the CI
venv has no h5py). The term-XML and tally-XML tests need openmc (without
it, ``generate`` runs with this module's stand-in for the OpenMC source
element and tally objects, so the PowerLaw and Uniform parameters of the
OpenMC source element are checked only where openmc is importable).
"""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import math
import os
import shutil
import stat
import subprocess
import sys
import xml.etree.ElementTree as ET
from argparse import Namespace
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from msrnoise import tfm
from msrnoise.tfm import readers
from msrnoise.tfm import validate as V

import test_tfm_msre_p2 as P2T
from path_probe import readable_dir, readable_file

TM = P2T.TM                 # tools/tfm_msre.py as test_tfm_msre_p2 loads it (one instance)
ROOT = Path(__file__).resolve().parents[1]
C2_DECK = ROOT / 'reactors' / 'MSRE-OpenMC_c2'
HAVE_H5PY = importlib.util.find_spec('h5py') is not None
HAVE_OPENMC = importlib.util.find_spec('openmc') is not None
needs_openmc = pytest.mark.skipif(not HAVE_OPENMC, reason='openmc is not importable (CI venv)')
pytestmark = pytest.mark.filterwarnings('ignore:Another .* instance already exists with id')

write_json, sha256, load_npz = P2T.write_json, P2T.sha256, P2T.load_npz
TWO_PI = 2.0 * math.pi


@pytest.fixture(autouse=True)
def _no_git_environ(monkeypatch):
    """The code under test runs git (tool records, code snapshots): no
    inherited GIT_* variable may reach it."""
    for k in [k for k in os.environ if k.startswith('GIT_')]:
        monkeypatch.delenv(k)


def _clean_env() -> dict:
    return {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}


# ------------------------------------------------------------------ card values

PRODUCER = ('TFM-MSRE P7', 'ce delayed-column kernel', 1)        # def. D10 (P7a)
DC_NPZ = 'tfm_msre_delayed_columns.npz'
SPEC_KIND, RUN_KIND = 'msre delayed-column run spec', 'msre delayed-column run record'
BANK_KIND = 'msre delayed-born bank record'
TASK = 'TASK-20261012-04'
# fact U2 / Z1: the necluster build of record (three values; no build record)
NB = {'executable_sha256': '290fa04ad9cbb45af1f169a679784c05e91d3b991dd5444bc560d836c3e52528',
      'libopenmc_sha256': '1fa00279dd8c7f391e51a507e09a40d2efeaf5a3e8f9a397c4f8fae2ebfd55e0',
      'commit_hash_printed': '407ddfefce3481d4d01a5942cf485b054f4d7978'}
XS = '2789cb61537a56a14b555ca97f439ed14896bd6db9bfe6460e066db3c96843db'   # D1 data of record
PHI_32 = 0.1292957219416082        # basket salt volume fraction (U3)
TAU = 1e-9                         # def. D2 as amended: fueled = V > 1e-9 V_bin
SRF = 1e-5                         # Q31: source_rejection_fraction
SEEDS, SMOKE_SEED, RERUN_OFFSET, RERUN_FACTOR = (801, 802), 899, 10, 4     # P7, 3.4, 3.7
PROD = {'particles': 100000, 'batches': 100}                     # card P7
SMOKE = {'particles': 10000, 'batches': 10}                      # addendum 3.7
N_SOURCE_REAL, N_BASKET_REAL, N_C1_SOURCE_REAL = 298, 40, 84    # U3, DC1
BK3_MIN, P3_SITES = 2000, 100000                                 # BK3, BK1
DC2_RTOL, DC3_MAX, DC4_RTOL = 1e-12, 0.03, 1e-10                 # DC2, DC3, DC4 (3.5)
SC1_SUM, SC1_SPLIT = 1e-13, 1e-14                                # SC1
DC6_H_MIN, DC6_HIST = 200.0, 1e7                                 # DC6a (U8)
CP1_S, CP2_FACTOR, CP2_MAX_S, CP3_S = 2 * 3600.0, 1.25, 2.5 * 3600.0, 8 * 3600.0
# U6: prefixes of the five P3 final banks' sha256 (seed 1..5)
P3_PIN_PREFIX = {1: 'a26bffc1', 2: '399e3a89', 3: '3c7e3789', 4: 'bbf01a94', 5: 'f4377152'}
P3_SUMS_SHA = '9d5d2ba7'           # U6: the P3 run tree's SHA256SUMS
P3_SUMS_LINES = (179, 189, 199, 209, 219)
N_FAM = 6
# the card's orientation (readers.TFM_MSRE_DC_ORIENTATION): exported axes of each stem
STEM_AXES = {'nu_fission': ('d', 'b'), 'prompt_nu_fission': ('d', 'b'),
             'absorption': ('d', 'b'), 'delayed_nu_fission': ('d', 'b', 'f'),
             'nu_fission_mom': ('m', 'd', 'b'), 'prompt_nu_fission_mom': ('m', 'd', 'b'),
             'absorption_mom': ('m', 'd', 'b'), 'delayed_nu_fission_mom': ('m', 'd', 'b', 'f'),
             'column_nu_fission': ('b',)}
MOMENT_OF = (('nu_fission_mom', 'nu_fission'), ('prompt_nu_fission_mom', 'prompt_nu_fission'),
             ('absorption_mom', 'absorption'), ('delayed_nu_fission_mom', 'delayed_nu_fission'))
# the P7 tallies (card P7 text, addendum 3.4): per tally suffix, filters and score -> stem
TALLY_SET = {
    'dc_plain': (('MeshBorn', 'Mesh'), {'nu-fission': 'nu_fission',
                                        'prompt-nu-fission': 'prompt_nu_fission',
                                        'absorption': 'absorption'}),
    'dc_del': (('MeshBorn', 'Mesh', 'DelayedGroup'), {'delayed-nu-fission': 'delayed_nu_fission'}),
    'dc_mom': (('MeshBorn', 'Mesh', 'LifetimeMoment'),
               {'nu-fission': 'nu_fission_mom', 'prompt-nu-fission': 'prompt_nu_fission_mom',
                'absorption': 'absorption_mom'}),
    'dc_del_mom': (('MeshBorn', 'Mesh', 'DelayedGroup', 'LifetimeMoment'),
                   {'delayed-nu-fission': 'delayed_nu_fission_mom'}),
    'dc_col': (('MeshBorn',), {'nu-fission': 'column_nu_fission'}),
    'dc_glob': ((), {'nu-fission': 'nu_fission_global'})}


def own_sha_array(a) -> str:
    """sha256 of an array's little-endian C-order bytes."""
    a = np.asarray(a)
    return hashlib.sha256(np.ascontiguousarray(a, dtype=a.dtype.newbyteorder('<'))
                          .tobytes()).hexdigest()


def own_table_sha(terms) -> str:
    """The source table's identity: canonical JSON (sorted keys, no spaces)."""
    return hashlib.sha256(json.dumps(terms, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def floats(text) -> np.ndarray:
    return np.array([float(x) for x in (text or '').split()], dtype=float)


# ================================================================ the synthetic world

# C2 (fine) and C1 (coarse), one azimuthal bin each (as the MSRE meshes),
# nested exactly; ring 2 of C2 = ring 1 of C1 is salt-free (the can)
F2 = P2T.Cyl('C2', [0.0, 1.0, 2.0, 2.5, 3.0], [0.0, TWO_PI], [-1.0, 0.0, 1.0, 2.0], mid=1)
F1 = P2T.Cyl('C1', [0.0, 2.0, 2.5, 3.0], [0.0, TWO_PI], [-1.0, 1.0, 2.0], mid=2)
NM = P2T.own_nesting(F2, F1)
F11 = {(0, 0): 0.9, (0, 1): 0.9, (0, 2): 3e-4, (1, 0): 0.8, (1, 1): 0.8, (1, 2): 0.8,
       (3, 0): 0.5, (3, 1): 0.5}                        # salt fraction V11 / V_bin
F32 = {(0, 1): 0.05, (1, 1): 0.05}                       # the basket (material 32)
VB2 = F2.volumes()
V11_2 = np.array([F11.get((d % F2.nr, d // F2.nr), 0.0) for d in range(F2.n)]) * VB2
V32_2 = np.array([F32.get((d % F2.nr, d // F2.nr), 0.0) for d in range(F2.n)]) * VB2
VEQ2 = V11_2 + PHI_32 * V32_2
VB1 = F1.volumes()
V11_1 = P2T.aggregate(V11_2, [0], NM, F1.n)
V32_1 = P2T.aggregate(V32_2, [0], NM, F1.n)
VEQ1 = V11_1 + PHI_32 * V32_1
FUELED2 = [d for d in range(F2.n) if V11_2[d] > TAU * VB2[d]]
BASKET2 = [d for d in range(F2.n) if V32_2[d] > 0]
SRC1 = sorted({int(NM[b]) for b in FUELED2})
N_SRC, N_BASKET = len(FUELED2), len(BASKET2)
assert (FUELED2, BASKET2, SRC1) == ([0, 1, 3, 4, 5, 7, 8, 9], [4, 5], [0, 2, 3])
HEAD_BIN = 8                       # ring 0 at iz 2: 3e-4 of its volume is salt (bin 6 in U3)


def descs() -> dict:
    return {'C2': F2.descriptor(), 'C1': F1.descriptor()}


def own_terms(bins=None) -> list:
    """The source table of addendum 3.2 on the synthetic volumes: per source
    bin, in bin order, a material-11 term and in a basket bin a material-32
    term; 1/n per bin, split V11 : phi_32 V32; edges the bin's doubles."""
    bins = FUELED2 if bins is None else sorted(set(int(b) for b in bins))
    w = 1.0 / len(bins)
    out = []
    for b in bins:
        ir, iz = b % F2.nr, b // F2.nr
        v11, v32, veq, vb = (float(x[b]) for x in (V11_2, V32_2, VEQ2, VB2))
        parts = ([(11, v11, w * v11 / veq), (32, v32, w * (PHI_32 * v32) / veq)] if v32 > 0
                 else [(11, v11, w)])
        for mat, vm, s in parts:
            out.append({'bin': b, 'ir': ir, 'iz': iz, 'material': mat, 'r_lo': F2.r[ir],
                        'r_hi': F2.r[ir + 1], 'z_lo': F2.z[iz], 'z_hi': F2.z[iz + 1],
                        'strength': s, 'volume_cm3': vm, 'f': vm / vb, 'expected_trials': vb / vm})
    return out


def write_volume_record(d: Path, monkeypatch) -> Path:
    """A P1-style volume record of the synthetic meshes, made the record of
    record (the tool's pins patched)."""
    d.mkdir(parents=True)
    z = {}
    for k, M, vb, v11, v32, veq in (('C2', F2, VB2, V11_2, V32_2, VEQ2),
                                    ('C1', F1, VB1, V11_1, V32_1, VEQ1)):
        z.update({f'{k}_r_edges': np.array(M.r), f'{k}_phi_edges': np.array(M.phi),
                  f'{k}_z_edges': np.array(M.z), f'{k}_bin_volume': vb, f'{k}_V11': v11,
                  f'{k}_V32': v32, f'{k}_V_salt_eq': veq, f'{k}_fueled': v11 > TAU * vb})
    np.savez(d / TM.VOLUME_NPZ, **z)
    write_json(d / TM.VOLUME_JSON, {'kind': 'msre volume record', 'phase': 'TFM-MSRE P1',
                                    'pass': True})
    monkeypatch.setattr(TM, 'VOLUME_PINS', {TM.VOLUME_JSON: sha256(d / TM.VOLUME_JSON),
                                            TM.VOLUME_NPZ: sha256(d / TM.VOLUME_NPZ)})
    return d


def bank_arrays(n=2000, weights=None):
    """Delayed-born bank energies (eV), weights and families of this module."""
    i = np.arange(n)
    E = 2.0e3 + 1.7e6 * ((i * 0.6180339887498949) % 1.0) ** 2 + 0.123456789 * i
    w = np.ones(n) if weights is None else np.asarray(weights, dtype=float)
    g = (1 + i % N_FAM).astype(np.int32)
    return E, w, g


def write_bank_record(d: Path, E, w, g, *, of_record=True, bk3=None) -> tuple[Path, str]:
    """bank_energies.npz + bank_energies.json as BK2 writes them (the fields
    generate reads)."""
    d.mkdir(parents=True)
    np.savez(d / 'bank_energies.npz', E=E, wgt=w, delayed_group=g,
             seeds=np.arange(1, 6, dtype=np.int64))
    n = int(E.size)
    rec = {'kind': BANK_KIND, 'phase': 'TFM-MSRE P7', 'task': TASK, 'of_record': of_record,
           'BK3': {'pass': n >= BK3_MIN if bk3 is None else bk3,
                   'pooled_delayed_born_sites': n, 'min': BK3_MIN},
           'bank_npz': {'name': 'bank_energies.npz', 'sha256': sha256(d / 'bank_energies.npz')},
           'pooled': {'delayed_born_sites': n, 'energy_sha256': own_sha_array(E),
                      'weight_sha256': own_sha_array(w)},
           'statepoints_sha256': {str(s): hashlib.sha256(f'sp{s}'.encode()).hexdigest()
                                  for s in range(1, 6)}}
    return d, write_json(d / 'bank_energies.json', rec)


def stub_source_element(t, energies, probs):
    """Stand-in for the OpenMC XML of one term (openmc absent): the element
    the .venv openmc writes for an IndependentSource (format of the records
    of record)."""
    el = ET.Element('source', {'type': 'independent', 'strength': repr(float(t['strength'])),
                               'particle': 'neutron'})
    sp = ET.SubElement(el, 'space', {'type': 'cylindrical'})
    ET.SubElement(sp, 'r', {'type': 'powerlaw', 'parameters': f"{t['r_lo']!r} {t['r_hi']!r} 1"})
    ET.SubElement(sp, 'phi', {'type': 'uniform', 'parameters': f'0.0 {TWO_PI!r}'})
    ET.SubElement(sp, 'z', {'type': 'uniform', 'parameters': f"{t['z_lo']!r} {t['z_hi']!r}"})
    ET.SubElement(sp, 'origin').text = '0.0 0.0 0.0'
    ET.SubElement(el, 'angle', {'type': 'isotropic'})
    en = ET.SubElement(el, 'energy', {'type': 'discrete'})
    ET.SubElement(en, 'parameters').text = ' '.join(repr(float(x)) for x in (*energies, *probs))
    c = ET.SubElement(el, 'constraints')
    ET.SubElement(c, 'domain_type').text = 'material'
    ET.SubElement(c, 'domain_ids').text = str(int(t['material']))
    ET.SubElement(c, 'rejection_strategy').text = 'resample'
    return el


class World:
    """The synthetic world: the tool's meshes, edges, counts and volume
    pins patched to this module's; a bank record; and, without openmc, the
    stand-ins for the OpenMC source element and tally objects."""

    def __init__(self, tmp: Path, mp, *, stub_openmc=None):
        self.tmp, self.mp = Path(tmp), mp
        self.desc = descs()
        mp.setattr(TM, 'eigen_mesh_specs', descs)
        mp.setattr(TM, 'c2_edges', lambda: (list(F2.r), list(F2.z)))
        mp.setattr(TM, 'DC_N_SOURCE_BINS', N_SRC)
        mp.setattr(TM, 'DC_N_BASKET_BINS', N_BASKET)
        self.vol = write_volume_record(self.tmp / 'volumes', mp)
        self.E, self.w, self.g = bank_arrays()
        self.bank = write_bank_record(self.tmp / 'banks', self.E, self.w, self.g)
        stub = (not HAVE_OPENMC) if stub_openmc is None else stub_openmc
        if stub:
            mp.setattr(TM, '_source_element', stub_source_element)
            mp.setattr(TM, 'build_eigen_tallies', lambda spec: (None, P2T._StubTallies()))
        self.stubbed = stub

    def vol_record(self) -> dict:
        return {'path': str(self.vol / TM.VOLUME_JSON), 'sha256': sha256(self.vol / TM.VOLUME_JSON),
                'npz': {'path': str(self.vol / TM.VOLUME_NPZ),
                        'sha256': sha256(self.vol / TM.VOLUME_NPZ)}, 'fueled_tau': TAU}


@pytest.fixture
def world(tmp_path, monkeypatch):
    return World(tmp_path, monkeypatch)


# ------------------------------------------------------------------ the kernel model

def shares_of(terms) -> np.ndarray:
    s = np.zeros(F2.n)
    for t in terms:
        s[t['bin']] += t['strength']
    return s / s.sum()


def c2_model(terms, *, scale=1.0) -> dict:
    """The C2 means of a fixed-source run with this source table, per
    source neutron, in the card's orientation: production only into fueled
    bins and from source bins, mostly into bin 1 (so that births taken as
    rowsum(M0)/sum(M0) give production per birth > 3 in most columns, the
    'transposed matrix?' rule), the head bin's column 1e-4 of the others,
    absorption in every bin, moments M1 = M0 t1 and M2 = 2 M0 t1^2
    (M1^2 = M0 M2 / 2)."""
    share = shares_of(terms)
    n = F2.n
    src = share > 0
    g = np.zeros(n)
    g[FUELED2] = 0.02
    g[1] = 1.0 - 0.02 * (N_SRC - 1)
    d_, b_ = np.meshgrid(np.arange(n), np.arange(n), indexing='ij')
    cb = np.ones(n)
    cb[HEAD_BIN] = 1e-4
    per_birth = (0.9 * scale * g[:, None] * (1.0 + 0.05 * ((3 * d_ + b_) % 7)) * src[None, :]
                 * cb[None, :])
    nu = per_birth * share[None, :]
    beta = P2T.FAM_BETA
    de = nu[..., None] * beta[None, None, :]
    pr = nu * (1.0 - beta.sum())
    a = (np.arange(n) + 1.0) / np.sum(np.arange(n) + 1.0)
    ab = 0.7 * a[:, None] * (1.0 + 0.02 * (b_ % 3)) * src[None, :] * share[None, :]
    t1 = 1e-3 * (1.0 + 0.3 * (d_ % 3) + 0.1 * (b_ % 4))

    def mom(m0, t):
        return np.stack([m0, m0 * t, 2.0 * m0 * t * t])
    tf = t1[..., None] * (1.0 + 0.01 * np.arange(N_FAM))[None, None, :]
    return {'nu_fission': nu, 'prompt_nu_fission': pr, 'absorption': ab,
            'delayed_nu_fission': de, 'nu_fission_mom': mom(nu, t1),
            'prompt_nu_fission_mom': mom(pr, t1), 'absorption_mom': mom(ab, t1),
            'delayed_nu_fission_mom': mom(de, tf), 'column_nu_fission': nu.sum(axis=0)}


def assemble(c2: dict, *, col_std=None, global_factor=1.0 + 3e-15) -> dict:
    """npz-style truth: C2 means and stds (1 % of the mean; the column
    totals' std per born bin from ``col_std`` (relative), when given), C1 by
    this module's aggregation over dest and born, the global nu-fission."""
    out = {}
    for stem, ax in STEM_AXES.items():
        mean = np.asarray(c2[stem], dtype=float)
        std = 0.01 * np.abs(mean)
        if stem == 'column_nu_fission' and col_std is not None:
            std = np.asarray(col_std, dtype=float) * np.abs(mean)
        axes = [i for i, c in enumerate(ax) if c in 'db']
        out[f'C2_{stem}_mean'], out[f'C2_{stem}_std'] = mean, std
        out[f'C1_{stem}_mean'] = P2T.aggregate(mean, axes, NM, F1.n)
        out[f'C1_{stem}_std'] = P2T.aggregate(std, axes, NM, F1.n)
    g = float(c2['nu_fission'].sum()) * global_factor
    out['nu_fission_global_mean'], out['nu_fission_global_std'] = np.array(g), np.array(0.01 * g)
    return out


def raw_tallies(full: dict, tallies: dict) -> dict:
    """raw[tally][score][stat]: flat OpenMC vectors (first filter slowest)."""
    raw = {}
    for name, t in tallies.items():
        sizes = {'f': N_FAM, 'm': 3}
        if t['mesh'] is not None:
            sizes['d'] = sizes['b'] = {'C2': F2.n, 'C1': F1.n}[t['mesh']]
        _, scores = TALLY_SET[t['suffix']]
        raw[name] = {}
        for score, stem in scores.items():
            p = f'{t["mesh"]}_' if t['mesh'] is not None else ''
            axes = STEM_AXES[stem] if t['mesh'] is not None else ()
            raw[name][score] = {s: P2T.openmc_flat(full[f'{p}{stem}_{s}'], axes, t['filters'],
                                                   sizes) for s in ('mean', 'std')}
    return raw


def bin_rec(build: dict) -> dict:
    return {'sha256': build['executable_sha256'],
            'libopenmc': {'sha256': build['libopenmc_sha256']},
            'commit_hash_printed': build['commit_hash_printed'],
            'path': '/opt/fake/openmc/bin/openmc', 'version': [0, 0, 0]}


_RUNS: dict = {}


def _stub_read(sp_path, spec):
    r = _RUNS[str(Path(sp_path).resolve())]
    return (copy.deepcopy(r.meta), copy.deepcopy(r.raw), {n: 0.0 for n in r.raw},
            {'n_sites': 0})


class DCRun:
    """A synthetic delayed-column run directory for ``delayed-columns
    export``: inputs, a stand-in statepoint with the opt-in attribute, the
    spec, run_info and run record, and the raw tallies the stubbed reader
    returns."""

    def __init__(self, world: World, *, name='seed801', seed=801, terms=None, rerun=None,
                 particles=1000, batches=10, binary=None, opt_in=1, scale=1.0, col_std=None,
                 edit_c2=None, edit_full=None, site='tnas', budget_name='production',
                 spec_edit=None, run_edit=None, meta_edit=None):
        mp = world.mp
        self.world, self.seed = world, seed
        self.terms = own_terms() if terms is None else terms
        base = world.tmp / name
        self.run, self.out = base / 'run', base / 'export'
        self.run.mkdir(parents=True)
        for n in TM.P.RUN_INPUTS:
            (self.run / n).write_text(f'<{n.split(".")[0]} synthetic="{name}"/>\n')
        inputs = {n: sha256(self.run / n) for n in TM.P.RUN_INPUTS}
        sp = self.run / f'statepoint.{batches}.h5'
        P2T.write_fake_statepoint(sp, opt_in, seed)
        if not HAVE_H5PY:
            att = None if opt_in is None else {'value': int(opt_in), 'dtype': 'int8',
                                               'on': int(opt_in) > 0}
            mp.setattr(TM.C, 'statepoint_opt_in', lambda p: att)
            orig = TM.B._save_arrays
            mp.setattr(TM.B, '_save_arrays', lambda out, a, h5, **kw: orig(out, a, False, **kw))
        c2 = c2_model(self.terms, scale=scale)
        if edit_c2:
            edit_c2(c2)
        self.full = assemble(c2, col_std=col_std)
        if edit_full:
            edit_full(self.full)
        self.tallies = TM.dc_tallies(world.desc)
        bdir, bsha = world.bank
        bj = json.loads((bdir / 'bank_energies.json').read_text())
        probs = world.w / world.w.sum()
        self.spec = {
            'kind': SPEC_KIND, 'task': TASK, 'phase': 'TFM-MSRE P7', 'artifact_schema_version': 1,
            'budget_name': budget_name, 'budget': {'particles': particles, 'batches': batches},
            'of_record': False, 'rerun': rerun,
            'settings': {'run_mode': 'fixed source', 'energy_mode': 'continuous-energy',
                         'particles': particles, 'batches': batches, 'seed': seed,
                         'create_fission_neutrons': False, 'time': 0.0, 'angle': 'isotropic'},
            'source': {'mesh': 'C2', 'terms': self.terms, 'n_terms': len(self.terms),
                       'n_bins': len({t['bin'] for t in self.terms}),
                       'table_sha256': own_table_sha(self.terms), 'rejection_strategy': 'resample',
                       'source_rejection_fraction': SRF,
                       'energy': 'Discrete over the pooled delayed-born bank sites (BK2)',
                       'energy_sha256': bj['pooled']['energy_sha256'],
                       'probability_sha256': own_sha_array(probs), 'n_energies': int(world.E.size),
                       'phi_32': PHI_32},
            'banks': {'path': str(bdir / 'bank_energies.json'), 'sha256': bsha,
                      'npz_sha256': bj['bank_npz']['sha256'], 'of_record': True,
                      'n_sites': int(world.E.size), 'energy_sha256': bj['pooled']['energy_sha256'],
                      'weight_sha256': bj['pooled']['weight_sha256'],
                      'statepoints_sha256': bj['statepoints_sha256']},
            'delayed_families': N_FAM, 'meshes': world.desc, 'tallies': self.tallies,
            'mesh_bin_order': P2T.CYL_FLAT, 'score_semantics': TM.C.SCORE_SEMANTICS,
            'deck_dir': str(base / 'deck'), 'deck_sha256': P2T.DECK_SHA,
            'deck_sha256_definition': 'synthetic',
            'deck': {'path': str(base / 'deck'), 'sha256_equal_pins': True,
                     'files': {n: {'sha256': hashlib.sha256(n.encode()).hexdigest()}
                               for n in TM.DECK_FILES}},
            'build_name': 'necluster', 'expected_build': dict(NB), 'build_record': None,
            'volume_record': world.vol_record(), 'inputs_sha256': inputs,
            'tally_memory': TM.C.tally_layout({'meshes': world.desc, 'tallies': self.tallies})}
        if spec_edit:
            spec_edit(self.spec)
        write_json(self.run / TM.DC_SPEC_JSON, self.spec)
        write_json(self.run / 'run_info.json', {
            'tool': 'tfm_b run', 'returncode': 0, 'inputs_sha256': inputs,
            'statepoints_sha256': {sp.name: sha256(sp)},
            'openmc_binary': bin_rec(binary or NB), 'cross_sections': {'sha256': XS,
                                                                       'path': '/x.xml'},
            'OMP_NUM_THREADS': '12', 'wall_time_s': 100.0})
        rr = {'kind': RUN_KIND, 'task': TASK, 'phase': 'TFM-MSRE P7', 'budget_name': budget_name,
              'of_record': False, 'site': site, 'site_label': site,
              'prerun_check': {'pass': True, 'build_of_record': {'name': 'necluster',
                                                                 'expected': dict(NB),
                                                                 'equal': True}},
              'preflight': {'pass': True}, 'error': None, 'host': {'hostname': 'synthetic'},
              'peak_rss_children_bytes': 1.0e9,
              'log': {'rates_particles_per_s': {'active': 1.0e4}}}
        if run_edit:
            run_edit(rr)
        write_json(self.run / TM.DC_RUN_JSON, rr)
        self.raw = raw_tallies(self.full, self.tallies)
        self.meta = {'seed': seed, 'n_particles': particles, 'n_batches': batches,
                     'n_realizations': batches, 'run_mode': 'fixed source',
                     'openmc_version': [0, 0, 0], 'energy_mode': 'continuous-energy'}
        if meta_edit:
            meta_edit(self.meta)
        self.histories = particles * batches
        _RUNS[str(sp.resolve())] = self
        mp.setattr(TM, 'read_statepoint_cyl', _stub_read)

    def export(self, out=None) -> int:
        return TM.main(['delayed-columns', 'export', '--run-dir', str(self.run), '--out-dir',
                        str(out or self.out), '--volumes', str(self.world.vol)])

    def kernel(self) -> 'Kernel':
        return Kernel(self.out)


class Kernel:
    """An exported (or merged) kernel directory: manifest and npz edits
    with their sha256 recorded, run-file edits re-pinned in the manifest."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.manifest = self.root / 'manifest.json'
        self.npz = self.root / DC_NPZ

    def m(self) -> dict:
        return json.loads(self.manifest.read_text())

    def a(self) -> dict:
        return load_npz(self.npz)

    def edit(self, fn) -> None:
        m = self.m()
        fn(m)
        write_json(self.manifest, m)

    def rewrite(self, fn) -> None:
        a = self.a()
        fn(a)
        np.savez(self.npz, **a)
        self.edit(lambda m: m['artifacts_sha256'].update({DC_NPZ: sha256(self.npz)}))

    def edit_file(self, link: str, fn) -> None:
        """Edit the JSON file the manifest names under ``link`` (spec,
        run_info, run_record) and record its new sha256."""
        p = Path(self.m()[link]['path'])
        d = json.loads(p.read_text())
        fn(d)
        sha = write_json(p, d)
        self.edit(lambda m: m[link].update(sha256=sha))

    def record(self):
        return tfm.open_artifact(self.root, strict=False).checks

    def open(self):
        return tfm.open_artifact(self.root)


def refusals(rec) -> list:
    return rec.refusals


def detail(rec, name) -> str:
    return rec.checks.get(name, {}).get('detail', '')


def exported(world, **kw) -> tuple[DCRun, Kernel]:
    r = DCRun(world, **kw)
    assert r.export() == 0
    return r, r.kernel()


# ================================================================ 1. registry, constants

def test_producer_registry_entry():
    """D10 (P7a): the producer is registered with its own role (a kernel
    input on cylindrical meshes: neither an eigenvalue export nor a
    fixed-source kernel with time edges), time moments, no born types, the
    run tool tools/tfm_b.py run and the spec msre_dc_spec.json (V1)."""
    p = readers.PRODUCERS[PRODUCER]
    assert tfm.lookup_producer({'phase': PRODUCER[0], 'kind': PRODUCER[1],
                                'artifact_schema_version': 1}) is p
    assert (p.role, p.time_moments, p.born_type) == ('delayed_columns', True, False)
    assert (p.manifest_name, p.npz_name, p.h5_name, p.std_suffix) == (
        'manifest.json', DC_NPZ, None, '_std')
    assert (p.run_tool, p.spec_name) == ('tfm_b run', 'msre_dc_spec.json')
    assert readers.DC_PRODUCERS == (p,) and p not in readers.CYL_PRODUCERS
    assert readers.mesh_prefix(p, 'C2') == 'C2_' and readers.mesh_prefix(p, 'C1') == 'C1_'
    assert (TM.PHASE_P7, TM.KIND_DC_EXPORT, TM.ARTIFACT_SCHEMA_VERSION) == PRODUCER
    assert (TM.KIND_DC_SPEC, TM.KIND_DC_RUN, TM.KIND_BANKS) == (SPEC_KIND, RUN_KIND, BANK_KIND)
    assert (V.DC_SPEC_KIND, V.DC_RUN_KIND, V.DC_PHASE) == (SPEC_KIND, RUN_KIND, 'TFM-MSRE P7')
    assert TM.DC_NPZ == DC_NPZ and TM.DC_SPEC_JSON == 'msre_dc_spec.json'
    assert V.DC_CHECKS == ('cylindrical_mesh', 'delayed_column_identities')


def test_tool_strings_equal_the_readers_copies():
    """What the exporter writes is what the validator expects."""
    assert TM.DC_NORMALIZATION == readers.TFM_MSRE_DC_NORMALIZATION
    assert TM.DC_ORIENTATION == readers.TFM_MSRE_DC_ORIENTATION
    assert TM.DC_UNITS == readers.TFM_MSRE_DC_UNITS
    assert readers.TFM_MSRE_DC_ORIENTATION['matrices'] == '(dest, born)'
    assert readers.TFM_MSRE_DC_ORIENTATION['moment_matrices'].startswith('(moment n = 0..2, dest, '
                                                                         'born)')
    assert TM.DC_STEM_AXES == STEM_AXES
    assert TM.DC_PLAIN_OF_MOMENT == MOMENT_OF == V.DC_PLAIN_OF_MOMENT


def test_card_numbers():
    """The card's numbers in the tool and the validator (P7, addendum 3.2-3.8)."""
    assert TM.DC_SEEDS == SEEDS and TM.DC_SMOKE_SEED == SMOKE_SEED
    assert TM.DC_BUDGETS == {'production': PROD, 'smoke': SMOKE}
    assert (TM.DC_RERUN_SEED_OFFSET, TM.DC_RERUN_FACTOR, TM.DC_RERUN_BATCHES) == (10, 4, 100)
    assert TM.DC_SOURCE_REJECTION_FRACTION == SRF == readers.TFM_MSRE_DC_SOURCE_REJECTION_FRACTION
    assert TM.DC_REJECTION_STRATEGY == 'resample'
    assert (TM.DC_N_SOURCE_BINS, TM.DC_N_BASKET_BINS) == (N_SOURCE_REAL, N_BASKET_REAL)
    assert (TM.BK3_MIN_SITES, TM.P3_BANK_SITES) == (BK3_MIN, P3_SITES)
    assert TM.DC_IDENTITY_RTOL == V.DC_IDENTITY_RTOL == DC2_RTOL
    assert TM.DC4_CS_RTOL == V.DC4_CS_RTOL == DC4_RTOL
    assert TM.DC3_REL_SE_MAX == DC3_MAX
    assert (TM.SC1_STRENGTH_SUM_RTOL, TM.SC1_SPLIT_RTOL) == (SC1_SUM, SC1_SPLIT)
    assert readers.TFM_MSRE_DC_STRENGTH_SUM_RTOL == SC1_SUM
    assert (TM.DC6_H_MIN, TM.DC6_HIST_PER_REPLICA) == (DC6_H_MIN, DC6_HIST)
    assert (TM.CP1_LIMIT_S, TM.CP2_FACTOR, TM.CP2_MAX_S, TM.CP3_LIMIT_S) == (
        CP1_S, CP2_FACTOR, CP2_MAX_S, CP3_S)
    assert TM.PHI_32 == PHI_32 and (TM.SALT, TM.BASKET) == (11, 32)
    assert readers.TFM_MSRE_DC_MATERIALS == (11, 32) and readers.TFM_MSRE_DC_SOURCE_MESH == 'C2'
    assert TM.DC_SOURCE_MESH == 'C2' and TM.DC_ORIGIN == (0.0, 0.0, 0.0)


def test_p3_bank_pins_and_the_build():
    """U6: the five P3 pins (seed 1..5) carry the card's prefixes; Z1: the
    necluster build in the readers and the tool."""
    pins = TM.P3_STATEPOINT_SHA256
    assert sorted(pins) == [1, 2, 3, 4, 5]
    for s, pre in P3_PIN_PREFIX.items():
        assert len(pins[s]) == 64 and pins[s].startswith(pre)
    assert readers.TFM_MSRE_BUILDS['necluster']['build'] == NB
    assert readers.TFM_MSRE_BUILDS['necluster']['build_record_sha256'] is None
    assert TM.NAMED_BUILDS['necluster'] == NB and readers.TFM_MSRE_XS_SHA256 == XS


def test_tally_set_is_the_cards():
    """Card P7 and addendum 3.4: per mesh [MeshBorn, Mesh] x [nu-fission,
    prompt-nu-fission, absorption], [MeshBorn, Mesh, DelayedGroup] x
    delayed-nu-fission, both with LifetimeMoment(2), [MeshBorn] x nu-fission;
    the global nu-fission; every tally with the collision estimator set
    explicitly (M15); ids unique."""
    tallies = TM.dc_tallies(descs())
    want = {f'{k}_{s}' for k in ('C2', 'C1') for s in TALLY_SET if s != 'dc_glob'} | {'dc_glob'}
    assert set(tallies) == want
    for name, t in tallies.items():
        kinds, scores = TALLY_SET[t['suffix']]
        assert tuple(f['type'] for f in t['filters']) == kinds, name
        assert t['scores'] == list(scores), name
        assert t['estimator_xml'] == 'collision' and t['estimator_expected'] == 'collision', name
        for f in t['filters']:
            if f['type'] in ('MeshBorn', 'Mesh'):
                assert f['mesh'] == t['mesh']
            if f['type'] == 'LifetimeMoment':
                assert f['order'] == 2
            if f['type'] == 'DelayedGroup':
                assert f['bins'] == [1, 2, 3, 4, 5, 6]
    assert len({t['id'] for t in tallies.values()}) == len(tallies)


# ================================================================ 2. source table (SC1, SC2)

def own_volumes() -> dict:
    return {'V11': V11_2, 'V32': V32_2, 'V_salt_eq': VEQ2, 'V_bin': VB2,
            'fueled': V11_2 > TAU * VB2}


def check_table(terms, bins):
    """SC1 by this module's arithmetic: one material-11 term per bin and a
    material-32 term in each basket bin, in bin order; edges the bins'
    doubles; 1/n per bin (exactly where unsplit), strengths summing to 1
    within 1e-13, split V11 : phi_32 V32 within 1e-14 relative."""
    want = []
    for b in bins:
        want.append((b, 11))
        if V32_2[b] > 0:
            want.append((b, 32))
    assert [(t['bin'], t['material']) for t in terms] == want
    w = 1.0 / len(bins)
    for t in terms:
        ir, iz = t['bin'] % F2.nr, t['bin'] // F2.nr
        assert (t['r_lo'], t['r_hi'], t['z_lo'], t['z_hi']) == (F2.r[ir], F2.r[ir + 1],
                                                                F2.z[iz], F2.z[iz + 1])
        vm = V11_2[t['bin']] if t['material'] == 11 else V32_2[t['bin']]
        assert t['f'] == vm / VB2[t['bin']]
        if V32_2[t['bin']] == 0:
            assert t['strength'] == w
    s = np.array([t['strength'] for t in terms])
    assert abs(math.fsum(s) - 1.0) <= SC1_SUM
    for b in bins:
        if V32_2[b] > 0:
            s11, s32 = (t['strength'] for t in terms if t['bin'] == b)
            ratio = (s11 / s32) / (V11_2[b] / (PHI_32 * V32_2[b]))
            assert abs(ratio - 1.0) <= SC1_SPLIT
            assert abs((s11 + s32) / w - 1.0) <= 2.3e-16


def test_source_table_on_the_synthetic_volumes(world):
    """dc_source_table: every fueled bin, the basket split with phi_32, 1/n
    per bin (M1, M2, M3)."""
    terms = TM.dc_source_table(own_volumes())
    check_table(terms, FUELED2)
    assert len(terms) == N_SRC + N_BASKET == 10
    for t in terms:
        vm = t['volume_cm3']
        assert t['expected_trials'] == VB2[t['bin']] / vm


def test_rerun_source_table_holds_the_failing_bins_only(world):
    """3.4: the rerun's terms are those of F only, equal strength per bin
    among them (M20: not all bins); a bin that is not fueled is refused."""
    F = [9, 5]
    terms = TM.dc_source_table(own_volumes(), F)
    check_table(terms, [5, 9])
    with pytest.raises(ValueError, match='not fueled'):
        TM.dc_source_table(own_volumes(), [2])


def test_sc2_record_by_hand():
    """SC2: E[trials] = sum_t (s_t / sum s) / f_t, accepted/rejected
    1 / (E - 1), the largest trial count at the term of smallest f."""
    terms = own_terms()
    rec = TM.sc2_record(terms)
    s = [t['strength'] for t in terms]
    tot = math.fsum(s)
    et = math.fsum((t['strength'] / tot) / t['f'] for t in terms)
    assert math.isclose(rec['expected_trials_per_sample'], et, rel_tol=1e-14)
    assert math.isclose(rec['accepted_over_rejected'], 1.0 / (et - 1.0), rel_tol=1e-13)
    worst = min(terms, key=lambda t: t['f'])
    assert worst['bin'] == HEAD_BIN
    assert rec['largest_expected_trials']['bin'] == HEAD_BIN
    assert math.isclose(rec['largest_expected_trials']['trials'], 1.0 / worst['f'], rel_tol=1e-15)
    assert rec['source_rejection_fraction'] == SRF and rec['per_sample_limit'] == 1_000_000


@pytest.mark.parametrize('n_bins,want', [(3, 4027), (1, 1343), (298, 400000), (149, 200000),
                                         (40, 53692)])
def test_rerun_budget_at_298_bins(n_bins, want):
    """3.4: 100 batches of ceil(4 x 1e5 x |F| / 298) particles, seed s + 10
    (M20: floor, factor 2, seed s + 1)."""
    assert want == math.ceil(4 * 100000 * n_bins / 298)
    bins = ','.join(str(b) for b in range(n_bins))
    args = Namespace(seed=811, budget='rerun', rerun_of=801, rerun_bins=bins, particles=None,
                     batches=None)
    name, budget, seed, got_bins = TM._dc_budget(args)
    assert (name, budget, seed) == ('rerun', {'particles': want, 'batches': 100}, 811)
    assert got_bins == list(range(n_bins))
    for bad in (802, 812, 801):
        with pytest.raises(ValueError, match='rerun of seed 801'):
            TM._dc_budget(Namespace(seed=bad, budget='rerun', rerun_of=801, rerun_bins=bins,
                                    particles=None, batches=None))
    with pytest.raises(ValueError, match='needs --rerun-of'):
        TM._dc_budget(Namespace(seed=811, budget='rerun', rerun_of=None, rerun_bins=bins,
                                particles=None, batches=None))
    with pytest.raises(ValueError, match='belong to the rerun budget'):
        TM._dc_budget(Namespace(seed=801, budget='production', rerun_of=801, rerun_bins=None,
                                particles=None, batches=None))


# ================================================================ 3. generate

def gen(world, out, *, budget='production', seed=801, bank=None, extra=(), build='necluster'):
    bdir, bsha = bank or world.bank
    return TM.main(['delayed-columns', 'generate', '--budget', budget, '--seed', str(seed),
                    '--banks', str(bdir), '--banks-sha256', bsha, '--deck', str(C2_DECK),
                    '--volumes', str(world.vol), '--out-dir', str(out), '--build', build,
                    *extra])


def parse_settings(path: Path):
    """This module's reading of a delayed-column settings.xml: the root and
    per <source> its type, strength, space distributions, origin, angle,
    energy parameters, constraints."""
    root = ET.parse(path).getroot()
    out = []
    for el in root.findall('source'):
        sp = el.find('space')
        en = el.find('energy')
        par = en.findtext('parameters') if en.find('parameters') is not None else en.get(
            'parameters')
        vals = np.array(par.split(), dtype=float)
        c = el.find('constraints')
        out.append({'type': el.get('type'), 'particle': el.get('particle'),
                    'strength': float(el.get('strength')), 'space': sp.get('type'),
                    'r': (sp.find('r').get('type'), floats(sp.find('r').get('parameters'))),
                    'phi': (sp.find('phi').get('type'), floats(sp.find('phi').get('parameters'))),
                    'z': (sp.find('z').get('type'), floats(sp.find('z').get('parameters'))),
                    'origin': floats(sp.findtext('origin')),
                    'angle': el.find('angle').get('type') if el.find('angle') is not None
                    else None, 'energy_type': en.get('type'),
                    'E': vals[:vals.size // 2], 'p': vals[vals.size // 2:],
                    'domain_type': c.findtext('domain_type'),
                    'domain_ids': floats(c.findtext('domain_ids')),
                    'rejection_strategy': c.findtext('rejection_strategy')})
    return root, out


def check_sources(srcs, terms, E, p, r_edges, z_edges):
    """SC1 on parsed sources: exactly the terms (bins by their edges as
    doubles, materials, strengths), the space laws, isotropic, discrete
    energies and probabilities bitwise, material domains with resample."""
    assert len(srcs) == len(terms)
    nr = len(r_edges) - 1
    for s, t in zip(srcs, terms):
        assert (s['type'], s['particle'], s['space']) == ('independent', 'neutron', 'cylindrical')
        assert s['r'][0] == 'powerlaw' and s['r'][1].tolist() == [t['r_lo'], t['r_hi'], 1.0]
        assert s['phi'][0] == 'uniform' and s['phi'][1].tolist() == [0.0, TWO_PI]
        assert s['z'][0] == 'uniform' and s['z'][1].tolist() == [t['z_lo'], t['z_hi']]
        assert s['origin'].tolist() == [0.0, 0.0, 0.0]
        ir, iz = r_edges.index(s['r'][1][0]), z_edges.index(s['z'][1][0])
        assert (r_edges[ir + 1], z_edges[iz + 1]) == (s['r'][1][1], s['z'][1][1])
        assert ir + nr * iz == t['bin']
        assert s['strength'] == t['strength']
        assert s['angle'] == 'isotropic' and s['energy_type'] == 'discrete'
        assert np.array_equal(s['E'], E) and np.array_equal(s['p'], p)
        assert (s['domain_type'], s['domain_ids'].tolist(), s['rejection_strategy']) == (
            'material', [float(t['material'])], 'resample')


def test_generate_production_run_directory(world, tmp_path):
    """generate (production, seed 801): deck c2's geometry and materials
    byte for byte; settings.xml read back here holds the 10 terms of the
    source table with weights other than 1 carried into p = w / sum w
    bitwise (M7, M12), source_rejection_fraction 1e-5 (M6),
    create_fission_neutrons false (M13), fixed source, the budget, the
    seed, no inactive and no deck source, the opt-in line once (M14); the
    spec records SC1 pass, SC2, the source table and its canonical sha256,
    the bank record, the meshes and the collision tallies, of_record."""
    w = 0.5 + 0.75 * (np.arange(world.E.size) % 3)
    world.bank = write_bank_record(tmp_path / 'banks_w', world.E, w, world.g)
    out = tmp_path / 'gen801'
    assert gen(world, out) == 0
    for n in ('geometry.xml', 'materials.xml'):
        assert (out / n).read_bytes() == (C2_DECK / n).read_bytes()
    root, srcs = parse_settings(out / 'settings.xml')
    terms = own_terms()
    check_sources(srcs, terms, world.E, w / w.sum(), list(F2.r), list(F2.z))
    assert not np.array_equal(w / w.sum(), np.full(w.size, 1.0 / w.size))
    got = {t: root.findtext(t) for t in ('run_mode', 'particles', 'batches', 'seed',
                                         'create_fission_neutrons', 'inactive',
                                         'secondary_birth_inheritance')}
    assert got == {'run_mode': 'fixed source', 'particles': '100000', 'batches': '100',
                   'seed': '801', 'create_fission_neutrons': 'false', 'inactive': None,
                   'secondary_birth_inheritance': 'true'}
    assert float(root.findtext('source_rejection_fraction')) == SRF
    assert len(root.findall('secondary_birth_inheritance')) == 1
    assert list(root)[-1].tag == 'secondary_birth_inheritance'
    assert root.findtext('output/tallies') == 'false'
    assert root.find('uniform_source_sampling') is None
    spec = json.loads((out / TM.DC_SPEC_JSON).read_text())
    assert (spec['kind'], spec['phase'], spec['budget_name']) == (SPEC_KIND, 'TFM-MSRE P7',
                                                                   'production')
    assert spec['budget'] == PROD and spec['of_record'] is True and spec['rerun'] is None
    assert spec['settings']['create_fission_neutrons'] is False
    assert spec['settings']['run_mode'] == 'fixed source' and spec['settings']['seed'] == 801
    src = spec['source']
    assert src['terms'] == terms and src['n_terms'] == 10 and src['n_bins'] == N_SRC
    assert src['table_sha256'] == own_table_sha(terms)
    assert src['source_rejection_fraction'] == SRF and src['rejection_strategy'] == 'resample'
    assert src['energy_sha256'] == own_sha_array(world.E)
    assert src['probability_sha256'] == own_sha_array(w / w.sum())
    assert src['n_energies'] == world.E.size and src['phi_32'] == PHI_32
    assert spec['SC1']['pass'] is True
    assert spec['SC1']['values']['n_basket_bins'] == N_BASKET
    sc2 = spec['SC2']
    et = math.fsum((t['strength'] / math.fsum(x['strength'] for x in terms)) / t['f']
                   for t in terms)
    assert math.isclose(sc2['expected_trials_per_sample'], et, rel_tol=1e-14)
    assert spec['banks']['sha256'] == world.bank[1] and spec['banks']['of_record'] is True
    assert spec['meshes'] == world.desc and spec['tallies'] == TM.dc_tallies(world.desc)
    assert all(t['estimator_xml'] == 'collision' for t in spec['tallies'].values())
    assert (spec['build_name'], spec['expected_build'], spec['build_record']) == (
        'necluster', NB, None)
    assert spec['inputs_sha256'] == {n: sha256(out / n) for n in TM.P.RUN_INPUTS}
    assert spec['volume_record']['sha256'] == sha256(world.vol / TM.VOLUME_JSON)


@pytest.mark.parametrize('args,bank_of_record,of_record', [
    (['--budget', 'production', '--seed', '801'], True, True),
    (['--budget', 'production', '--seed', '802'], True, True),
    (['--budget', 'production', '--seed', '803'], True, False),
    (['--budget', 'production', '--seed', '801'], False, False),
    (['--budget', 'production', '--seed', '801', '--particles', '50000'], True, False),
    (['--budget', 'production', '--seed', '801', '--batches', '99'], True, False),
    (['--budget', 'smoke', '--seed', '899'], True, False),
    (['--budget', 'rerun', '--seed', '811', '--rerun-of', '801', '--rerun-bins', '9'], True,
     True),
    (['--budget', 'rerun', '--seed', '813', '--rerun-of', '803', '--rerun-bins', '9'], True,
     False)])
def test_generate_of_record(world, tmp_path, args, bank_of_record, of_record):
    """of_record only on the necluster build, a bank record of record and a
    budget of record: production seeds 801 and 802 at 1e5 x 100, a rerun of
    one of them; never the smoke (M28)."""
    if not bank_of_record:
        world.bank = write_bank_record(tmp_path / 'banks_nr', world.E, world.w, world.g,
                                       of_record=False)
    out = tmp_path / 'run'
    budget, seed = args[1], int(args[3])
    assert gen(world, out, budget=budget, seed=seed, extra=args[4:]) == 0
    spec = json.loads((out / TM.DC_SPEC_JSON).read_text())
    assert spec['of_record'] is of_record


def test_generate_p7b2_is_not_of_record(world, tmp_path, monkeypatch):
    """The p7b2 build (its build record stubbed) generates but is not of
    record (M28); its spec names the build record."""
    monkeypatch.setattr(TM.C, 'build_record_pins', lambda p: dict(
        P2T.BUILD, build_record={'path': str(p), 'sha256': P2T.BUILD_RECORD_SHA}))
    out = tmp_path / 'p7b2'
    assert gen(world, out, build='p7b2', extra=['--build-record', str(tmp_path / 'br.json')]) == 0
    spec = json.loads((out / TM.DC_SPEC_JSON).read_text())
    assert spec['of_record'] is False and spec['build_name'] == 'p7b2'
    assert spec['expected_build'] == P2T.BUILD and spec['build_record'] is not None


def test_generate_smoke_and_rerun(world, tmp_path):
    """The smoke budget (1e4 x 10) and a rerun (seed s + 10; the failing
    bins only, 1/|F| per bin; 100 batches of ceil(4 x 1e5 x |F| / n) with
    the synthetic n = 8)."""
    out = tmp_path / 'smoke'
    assert gen(world, out, budget='smoke', seed=899) == 0
    spec = json.loads((out / TM.DC_SPEC_JSON).read_text())
    assert spec['budget'] == SMOKE and spec['source']['terms'] == own_terms()
    root, _ = parse_settings(out / 'settings.xml')
    assert (root.findtext('particles'), root.findtext('batches'), root.findtext('seed')) == (
        '10000', '10', '899')
    out = tmp_path / 'rerun'
    assert gen(world, out, budget='rerun', seed=811, extra=['--rerun-of', '801',
                                                             '--rerun-bins', '9,4']) == 0
    spec = json.loads((out / TM.DC_SPEC_JSON).read_text())
    assert spec['budget'] == {'particles': math.ceil(4 * 100000 * 2 / N_SRC), 'batches': 100}
    assert spec['rerun']['of_seed'] == 801 and spec['rerun']['bins'] == [4, 9]
    assert spec['source']['terms'] == own_terms([4, 9])
    _, srcs = parse_settings(out / 'settings.xml')
    check_sources(srcs, own_terms([4, 9]), world.E, world.w / world.w.sum(), list(F2.r),
                  list(F2.z))


def test_generate_refusals(world, tmp_path, capsys):
    """Refused (exit 2, nothing written): another deck, a bank record of
    another sha256, a bank record whose BK3 failed, a volume record not of
    record, a rerun seed other than s + 10, rerun bins outside the fueled
    bins, rerun arguments with another budget."""
    out = tmp_path / 'r'
    deck = tmp_path / 'deck'
    shutil.copytree(C2_DECK, deck)
    (deck / 'settings.xml').write_text((deck / 'settings.xml').read_text() + '\n')
    assert TM.main(['delayed-columns', 'generate', '--budget', 'production', '--seed', '801',
                    '--banks', str(world.bank[0]), '--banks-sha256', world.bank[1], '--deck',
                    str(deck), '--volumes', str(world.vol), '--out-dir', str(out)]) == 2
    assert 'not the deck of record' in capsys.readouterr().err and not out.exists()
    assert gen(world, out, bank=(world.bank[0], 'f' * 64)) == 2
    assert 'not the bank record' in capsys.readouterr().err and not out.exists()
    bad = write_bank_record(tmp_path / 'b3', world.E[:1999], world.w[:1999], world.g[:1999])
    assert gen(world, out, bank=bad) == 2
    assert 'BK3 failed' in capsys.readouterr().err and not out.exists()
    TM.VOLUME_PINS[TM.VOLUME_JSON] = '0' * 64
    assert gen(world, out) == 2
    assert 'not the volume record of record' in capsys.readouterr().err and not out.exists()
    write_volume_record(tmp_path / 'vol2', world.mp)
    world.vol = tmp_path / 'vol2'
    assert gen(world, out, budget='rerun', seed=812, extra=['--rerun-of', '801',
                                                             '--rerun-bins', '9']) == 2
    assert 'is seed 811' in capsys.readouterr().err and not out.exists()
    assert gen(world, out, budget='rerun', seed=811, extra=['--rerun-of', '801',
                                                             '--rerun-bins', '2']) == 2
    assert 'not fueled' in capsys.readouterr().err and not out.exists()
    assert gen(world, out, extra=['--rerun-of', '801']) == 2
    assert 'belong to the rerun budget' in capsys.readouterr().err and not out.exists()


def test_generate_refuses_a_volume_record_without_the_cards_counts(world, tmp_path, monkeypatch,
                                                                   capsys):
    """_dc_volumes: the volume record must hold the counts of U3 (here the
    synthetic 8 fueled and 2 basket bins)."""
    monkeypatch.setattr(TM, 'DC_N_BASKET_BINS', 3)
    out = tmp_path / 'r'
    assert gen(world, out) == 2
    assert 'basket bins' in capsys.readouterr().err and not out.exists()


def test_bank_record_loader(world, tmp_path):
    """load_bank_record: the json by its sha256, kind and phase, BK3, the npz
    by the record's sha256, the pooled arrays by their canonical sha256."""
    d, sha = world.bank
    got = TM.load_bank_record(d, sha)
    assert np.array_equal(got['E'], world.E) and np.array_equal(got['wgt'], world.w)
    assert got['n_sites'] == world.E.size and got['of_record'] is True
    with pytest.raises(ValueError, match='not the bank record'):
        TM.load_bank_record(d, '0' * 64)
    d2 = tmp_path / 'b2'
    shutil.copytree(d, d2)
    np.savez(d2 / 'bank_energies.npz', E=world.E * 2, wgt=world.w, delayed_group=world.g)
    with pytest.raises(ValueError, match='differs from the bank record'):
        TM.load_bank_record(d2, sha)
    d3 = tmp_path / 'b3'
    E3 = world.E.copy()
    E3[0] = -1.0
    _, sha3 = write_bank_record(d3, E3, world.w, world.g)
    with pytest.raises(ValueError, match='not usable'):
        TM.load_bank_record(d3, sha3)
    d4 = tmp_path / 'b4'
    _, sha4 = write_bank_record(d4, world.E, world.w, world.g)
    rec = json.loads((d4 / 'bank_energies.json').read_text())
    rec['kind'] = 'msre eigen run spec'
    sha4 = write_json(d4 / 'bank_energies.json', rec)
    with pytest.raises(ValueError, match='kind'):
        TM.load_bank_record(d4, sha4)


def _xml_with(path: Path, fn) -> Path:
    tree = ET.parse(path)
    fn(tree.getroot())
    out = path.with_name('mutated_settings.xml')
    tree.write(out)
    return out


def test_sc1_check_refusals(world, tmp_path):
    """sc1_check on the written settings.xml passes, and fails on each of
    these edits: a strength, the split of a basket bin (a term moved by 1e-13
    relative inside a sum that still closes), source_rejection_fraction,
    create_fission_neutrons, an energy, a probability, the opt-in, an
    inactive count, a material, a term dropped, the phi law."""
    out = tmp_path / 'g'
    assert gen(world, out) == 0
    terms = own_terms()
    E, p = world.E, world.w / world.w.sum()
    args = (terms, E, p, own_volumes(), PROD, 801)
    assert TM.sc1_check(out / 'settings.xml', *args)['pass'] is True

    def src(root, i):
        return root.findall('source')[i]

    def set_strength(i, factor):
        def fn(root):
            el = src(root, i)
            el.set('strength', repr(float(el.get('strength')) * factor))
        return fn

    def set_text(tag, text):
        def fn(root):
            node = root.find(tag)
            if node is None:
                node = ET.SubElement(root, tag)
            node.text = text
        return fn

    def energy(i, k, which):
        def fn(root):
            en = src(root, 0).find('energy/parameters')
            v = en.text.split()
            j = k if which == 'E' else len(v) // 2 + k
            v[j] = repr(float(v[j]) * (1 + 1e-15))
            en.text = ' '.join(v)
        return fn

    def drop(i):
        def fn(root):
            root.remove(src(root, i))
        return fn

    def material(i, m):
        def fn(root):
            src(root, i).find('constraints/domain_ids').text = str(m)
        return fn

    def phi(root):
        src(root, 2).find('space/phi').set('parameters', f'0.0 {math.pi!r}')

    def opt_out(root):
        root.remove(root.find('secondary_birth_inheritance'))
    i11 = [i for i, t in enumerate(terms) if t['bin'] == 4 and t['material'] == 11][0]
    for name, fn in (('strength', set_strength(0, 1.001)),
                     ('split', set_strength(i11, 1 + 1e-13)),
                     ('srf', set_text('source_rejection_fraction', '0.05')),
                     ('cfn', set_text('create_fission_neutrons', 'true')),
                     ('energy', energy(0, 5, 'E')), ('prob', energy(0, 5, 'p')),
                     ('opt-in', opt_out), ('inactive', set_text('inactive', '10')),
                     ('material', material(0, 32)), ('drop', drop(3)), ('phi', phi)):
        bad = _xml_with(out / 'settings.xml', fn)
        assert TM.sc1_check(bad, *args)['pass'] is False, name


@needs_openmc
def test_generate_source_xml_of_the_openmc_package(tmp_path, monkeypatch):
    """With openmc: each term's XML is the .venv openmc's IndependentSource
    (r PowerLaw(r_lo, r_hi, 1) (M4), phi Uniform(0, 2 pi) (M5), z
    Uniform(z_lo, z_hi), origin (0, 0, 0), Isotropic, Discrete energies and
    probabilities, the material domain with resample) and the tallies.xml
    tallies carry the collision estimator (M15)."""
    w = World(tmp_path, monkeypatch, stub_openmc=False)
    out = tmp_path / 'g'
    assert gen(w, out) == 0
    _, srcs = parse_settings(out / 'settings.xml')
    check_sources(srcs, own_terms(), w.E, w.w / w.w.sum(), list(F2.r), list(F2.z))
    root = ET.parse(out / 'tallies.xml').getroot()
    tallies = {int(t.get('id')): t for t in root.findall('tally')}
    want = TM.dc_tallies(descs())
    assert set(tallies) == {t['id'] for t in want.values()}
    for name, t in want.items():
        x = tallies[t['id']]
        assert x.findtext('estimator') == 'collision', name
        assert x.findtext('scores').split() == t['scores'], name
    meshes = {m.get('id'): m for m in root.findall('mesh')}
    assert [float(x) for x in meshes['1'].findtext('r_grid').split()] == F2.r


@needs_openmc
def test_source_element_xml_directly(monkeypatch):
    """_source_element of one basket term: the parameters as written."""
    t = [t for t in own_terms() if t['material'] == 32][0]
    el = TM._source_element(t, np.array([1.0e5, 2.0e6]), np.array([0.25, 0.75]))
    sp = el.find('space')
    assert sp.get('type') == 'cylindrical'
    assert floats(sp.find('r').get('parameters')).tolist() == [t['r_lo'], t['r_hi'], 1.0]
    assert floats(sp.find('phi').get('parameters')).tolist() == [0.0, TWO_PI]
    assert floats(sp.find('z').get('parameters')).tolist() == [t['z_lo'], t['z_hi']]
    assert floats(sp.findtext('origin')).tolist() == [0.0, 0.0, 0.0]
    assert float(el.get('strength')) == t['strength']
    c = el.find('constraints')
    assert (c.findtext('domain_type'), c.findtext('domain_ids'),
            c.findtext('rejection_strategy')) == ('material', '32', 'resample')
    en = el.find('energy')
    par = en.findtext('parameters') if en.find('parameters') is not None else en.get('parameters')
    assert floats(par).tolist() == [1.0e5, 2.0e6, 0.25, 0.75]


# ================================================================ 4. banks (BK1-BK3)

BANK_DTYPE = np.dtype([('r', '<f8', (3,)), ('u', '<f8', (3,)), ('E', '<f8'), ('time', '<f8'),
                       ('wgt', '<f8'), ('delayed_group', '<i4'), ('surf_id', '<i4'),
                       ('particle', '<i4')])


class _StandInFile:
    """h5py.File's stand-in (see stand_in_h5py): the attributes as JSON and
    the datasets in an npz written into the file; opened with h5py's modes,
    so a read-only file cannot be opened 'r+' or 'a'."""

    def __init__(self, name, mode='r', *a, **k):
        self.name, self.mode = str(name), mode
        self._fh = open(name, {'r': 'rb', 'r+': 'r+b', 'a': 'a+b', 'w': 'wb'}[mode])
        if mode == 'w':
            self.attrs, self._data = {}, {}
        else:
            self._fh.seek(0)
            z = np.load(self._fh, allow_pickle=False)
            self.attrs = json.loads(str(z['attrs']))
            self._data = {k: z[k] for k in z.files if k != 'attrs'}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        if self.mode == 'w':
            attrs = {k: int(v) for k, v in self.attrs.items()}
            np.savez(self._fh, attrs=np.array(json.dumps(attrs)), **self._data)
        self._fh.close()

    def __contains__(self, key):
        return key in self._data

    def __getitem__(self, key):
        return self._data[key]

    def create_dataset(self, key, data):
        self._data[key] = np.asarray(data)


def stand_in_h5py():
    """A module named h5py with File only, for the bank tests where h5py is
    not importable (the CI venv): the tool's bank reader uses File(path,
    'r'), attrs, membership and [()] alone."""
    import types
    mod = types.ModuleType('h5py')
    mod.File = _StandInFile
    return mod


@pytest.fixture(params=['h5py', 'stand-in'])
def h5(request, monkeypatch):
    """The bank tests run on h5py files (skipped without h5py) and on the
    stand-in (always; installed as sys.modules['h5py'] for the test)."""
    if request.param == 'h5py':
        if not HAVE_H5PY:
            pytest.skip('h5py is not importable (CI venv)')
        import h5py
        return h5py
    mod = stand_in_h5py()
    monkeypatch.setitem(sys.modules, 'h5py', mod)
    return mod


def write_bank_sp(path: Path, seed: int, *, n_sites, n_delayed, source_present=1, opt_in=1,
                  weight=1.0, families=None):
    """A stand-in P3 final bank: an h5 file (or the stand-in's file) with
    source_present, the opt-in attribute and a source_bank of n_sites sites,
    n_delayed of them delayed-born (families cycle 1..6 unless given), the
    rest prompt (0)."""
    import h5py
    b = np.zeros(n_sites, dtype=BANK_DTYPE)
    i = np.arange(n_sites)
    b['E'] = 1.0e6 * (1.0 + ((seed * 7 + i * 0.6180339887498949) % 1.0))
    b['wgt'] = weight
    dg = np.zeros(n_sites, dtype=np.int32)
    pos = np.linspace(0, n_sites - 1, n_delayed).astype(int) if n_delayed else np.array([], int)
    fam = (np.arange(n_delayed) % N_FAM + 1) if families is None else np.asarray(families)
    dg[pos] = fam
    b['delayed_group'] = dg
    with h5py.File(path, 'w') as f:
        if source_present is not None:
            f.attrs['source_present'] = np.int32(source_present)
        if opt_in is not None:
            f.attrs['secondary_birth_inheritance'] = np.int8(opt_in)
        f.create_dataset('source_bank', data=b)
    return b


def bank_args(items) -> list:
    out = []
    for seed, path, pin in items:
        out += ['--bank', str(seed), str(path), pin]
    return out


class Banks:
    """Five stand-in P3 banks of 1000 sites (P3_BANK_SITES patched) and the
    banks command."""

    def __init__(self, tmp: Path, mp, n_delayed=(500, 400, 450, 420, 430), n_sites=1000, **kw):
        mp.setattr(TM, 'P3_BANK_SITES', n_sites)
        self.dir = tmp / 'p3'
        self.dir.mkdir()
        self.items, self.banks = [], {}
        for s, nd in zip(range(1, 6), n_delayed):
            p = self.dir / f'seed{s}' / 'statepoint.150.h5'
            p.parent.mkdir()
            self.banks[s] = write_bank_sp(p, s, n_sites=n_sites, n_delayed=nd, **kw)
            self.items.append((s, p, sha256(p)))

    def run(self, out, items=None, site=('--site', 'local'), extra=()):
        return TM.main(['delayed-columns', 'banks', *bank_args(items or self.items), '--out-dir',
                        str(out), *site, *extra])


def test_banks_pooled_delayed_born_sites(h5, tmp_path, monkeypatch):
    """BK2: per seed and pooled in seed order (whatever the argument order;
    own mutant: the sort dropped), the sites with delayed_group >= 1, family
    1 included (M8, M9), with E, wgt and delayed_group as in the bank; the
    record's counts by family, pooled count, pins, BK3; exit 0."""
    bk = Banks(tmp_path, monkeypatch)
    out = tmp_path / 'out'
    assert bk.run(out, items=bk.items[::-1]) == 0
    z = load_npz(out / 'bank_energies.npz')
    rec = json.loads((out / 'bank_energies.json').read_text())
    E, W, G = [], [], []
    for s in range(1, 6):
        b = bk.banks[s]
        sel = b['delayed_group'] >= 1
        assert np.array_equal(z[f'E_seed{s}'], b['E'][sel])
        assert np.array_equal(z[f'wgt_seed{s}'], b['wgt'][sel])
        assert np.array_equal(z[f'delayed_group_seed{s}'], b['delayed_group'][sel])
        E.append(b['E'][sel])
        W.append(b['wgt'][sel])
        G.append(b['delayed_group'][sel])
        ps = rec['per_seed'][s - 1]
        assert ps['seed'] == s and ps['delayed_born_sites'] == int(sel.sum())
        assert ps['by_family'] == {str(f): int(np.sum(b['delayed_group'] == f))
                                   for f in range(1, 7)}
        assert ps['sites'] == 1000 and ps['sha256'] == bk.items[s - 1][2]
    assert np.array_equal(z['E'], np.concatenate(E)) and np.array_equal(z['wgt'],
                                                                         np.concatenate(W))
    assert np.array_equal(z['delayed_group'], np.concatenate(G))
    assert z['seeds'].tolist() == [1, 2, 3, 4, 5]
    n = sum(len(e) for e in E)
    assert n == 2200 and rec['pooled']['delayed_born_sites'] == n
    assert rec['BK3']['pass'] is True and rec['BK3']['pooled_delayed_born_sites'] == n
    assert rec['pooled']['energy_sha256'] == own_sha_array(np.concatenate(E))
    assert rec['bank_npz']['sha256'] == sha256(out / 'bank_energies.npz')
    assert rec['statepoints_sha256'] == {str(s): p for s, _, p in bk.items}
    assert (rec['kind'], rec['phase']) == (BANK_KIND, 'TFM-MSRE P7')
    assert rec['of_record'] is False and rec['site'] == 'local'
    # the pooled record loads (generate's reader)
    got = TM.load_bank_record(out, sha256(out / 'bank_energies.json'))
    assert got['n_sites'] == n


@pytest.mark.parametrize('n_delayed,rc', [((400, 400, 400, 400, 400), 0),
                                          ((400, 400, 400, 400, 399), 1),
                                          ((2000, 0, 0, 0, 0), 0),
                                          ((1999, 0, 0, 0, 0), 1)])
def test_banks_bk3_boundary_pooled(h5, tmp_path, monkeypatch, n_delayed, rc):
    """BK3: at least 2000 POOLED delayed-born sites (inclusive; M11): 2000
    passes (400 per seed: a per-seed rule would fail), 1999 exits 1 with
    the record written (pass false)."""
    bk = Banks(tmp_path, monkeypatch, n_delayed=n_delayed, n_sites=2500)
    out = tmp_path / 'out'
    assert bk.run(out) == rc
    rec = json.loads((out / 'bank_energies.json').read_text())
    assert rec['BK3']['pooled_delayed_born_sites'] == sum(n_delayed)
    assert rec['BK3']['pass'] is (rc == 0)
    if rc:
        with pytest.raises(ValueError, match='BK3 failed'):
            TM.load_bank_record(out, sha256(out / 'bank_energies.json'))


def test_banks_pin_checked_before_the_file_is_opened(h5, tmp_path, monkeypatch, capsys):
    """BK1: a pin mismatch exits 2 before the file is opened (M10) and
    nothing is written; the banks are opened read-only (M29): made
    read-only on disk they are read, their bytes unchanged."""
    h5py = h5
    bk = Banks(tmp_path, monkeypatch)
    opened = []
    real = h5py.File

    def spy(name, mode='r', *a, **k):
        opened.append((str(name), mode))
        return real(name, mode, *a, **k)
    monkeypatch.setattr(h5py, 'File', spy)
    items = list(bk.items)
    items[2] = (3, items[2][1], 'e' * 64)
    out = tmp_path / 'out'
    assert bk.run(out, items=items) == 2
    assert 'is not the pin' in capsys.readouterr().err and not out.exists()
    assert str(items[2][1]) not in [p for p, _ in opened]
    opened.clear()
    for _, p, _ in bk.items:
        os.chmod(p, stat.S_IRUSR | stat.S_IRGRP)
    try:
        before = {str(p): (sha256(p), p.stat().st_mtime_ns) for _, p, _ in bk.items}
        assert bk.run(out) == 0
        assert {str(p): (sha256(p), p.stat().st_mtime_ns) for _, p, _ in bk.items} == before
        assert sorted(p for p, _ in opened) == sorted(str(p) for _, p, _ in bk.items)
        assert all(m == 'r' for _, m in opened)
    finally:
        for _, p, _ in bk.items:
            os.chmod(p, stat.S_IRUSR | stat.S_IWUSR)


@pytest.mark.parametrize('what,kw,why', [
    ('source_present', {'source_present': 0}, 'BK1 fails'),
    ('source_present missing', {'source_present': None}, 'BK1 fails'),
    ('opt-in off', {'opt_in': 0}, 'BK1 fails'),
    ('opt-in missing', {'opt_in': None}, 'BK1 fails'),
    ('sites', {'n_sites': 999}, 'BK1 fails')])
def test_banks_bk1_refusals(h5, tmp_path, monkeypatch, capsys, what, kw, why):
    """BK1: source_present 1, the opt-in attribute 1 and 1e5 (here the
    patched 1000) sites in each bank; otherwise exit 2."""
    bk = Banks(tmp_path, monkeypatch)
    p = bk.items[1][1]
    kw = dict(kw)
    n_sites = kw.pop('n_sites', 1000)
    write_bank_sp(p, 2, n_sites=n_sites, n_delayed=400, **kw)
    items = list(bk.items)
    items[1] = (2, p, sha256(p))
    out = tmp_path / 'out'
    assert bk.run(out, items=items) == 2
    assert why in capsys.readouterr().err


def test_banks_refusals_of_arguments(h5, tmp_path, monkeypatch, capsys):
    """A missing file, a pin that is not a sha256, a repeated seed, and the
    necluster site without the tree record: exit 2."""
    bk = Banks(tmp_path, monkeypatch)
    out = tmp_path / 'out'
    items = list(bk.items)
    items[0] = (1, tmp_path / 'nope.h5', bk.items[0][2])
    assert bk.run(out, items=items) == 2
    assert 'missing' in capsys.readouterr().err
    items = list(bk.items)
    items[0] = (1, items[0][1], 'xyz')
    assert bk.run(out, items=items) == 2
    assert 'not a sha256' in capsys.readouterr().err
    items = list(bk.items)
    items[1] = (1, items[1][1], items[1][2])
    assert bk.run(out, items=items) == 2
    assert 'repeat' in capsys.readouterr().err
    assert not out.exists()


def test_banks_on_the_necluster_site(h5, tmp_path, monkeypatch, capsys):
    """--site necluster (a fake identity: host, account and home of this
    test): of record with seeds 1-5 and the pins of record (patched to the
    stand-ins), the site label, no host name or home in the record; without
    --tree-commit and --tree-archive-sha256 exit 2."""
    import test_tfm_msre_p3a as P3A
    fake = P3A.Fake(tmp_path, monkeypatch)
    bk = Banks(tmp_path, monkeypatch)
    monkeypatch.setattr(TM, 'P3_STATEPOINT_SHA256', {s: p for s, _, p in bk.items})
    env = tmp_path / 'env.json'
    write_json(env, {'host': P3A.FAKE_HOST, 'gate': {'pass': True}})
    site = ('--site', 'necluster', '--worker-index', '2', '--env-record', str(env))
    out = tmp_path / 'out'
    assert bk.run(out, site=site) == 2
    assert 'tree-commit' in capsys.readouterr().err and not out.exists()
    assert bk.run(out, site=site, extra=['--tree-commit', 'c' * 40,
                                         '--tree-archive-sha256', 'a' * 64]) == 0
    rec = json.loads((out / 'bank_energies.json').read_text())
    assert rec['of_record'] is True and rec['site'] == 'necluster'
    assert rec['site_label'] == 'necluster worker 2' and rec['worker_index'] == 2
    assert rec['tree']['commit'] == 'c' * 40 and rec['tree']['archive_sha256'] == 'a' * 64
    assert fake.scan(out) == {}
    out2 = tmp_path / 'out2'
    monkeypatch.setattr(TM, 'P3_STATEPOINT_SHA256', {**TM.P3_STATEPOINT_SHA256, 3: 'f' * 64})
    assert bk.run(out2, site=site, extra=['--tree-commit', 'c' * 40,
                                          '--tree-archive-sha256', 'a' * 64]) == 0
    assert json.loads((out2 / 'bank_energies.json').read_text())['of_record'] is False
    capsys.readouterr()


# ================================================================ 5. run (CP2)

def dc_run_dir(tmp: Path, *, budget=None, expected=None, build_name='necluster') -> Path:
    d = tmp / 'dcrun'
    d.mkdir(parents=True)
    for n in TM.P.RUN_INPUTS:
        (d / n).write_text(f'<{n.split(".")[0]}/>\n')
    write_json(d / TM.DC_SPEC_JSON, {
        'kind': SPEC_KIND, 'phase': 'TFM-MSRE P7', 'budget_name': 'production',
        'budget': dict(budget or PROD), 'of_record': True, 'build_name': build_name,
        'expected_build': dict(expected or NB),
        'inputs_sha256': {n: sha256(d / n) for n in TM.P.RUN_INPUTS}})
    return d


def smoke_dir(tmp: Path, rate=10232.2, init=13.067, inactive=None) -> Path:
    d = tmp / 'smoke'
    d.mkdir()
    lines = [f' Total time for initialization     = {init:.4e} seconds']
    if inactive is not None:
        lines.append(f' Calculation Rate (inactive)       = {inactive} particles/second')
    lines.append(f' Calculation Rate (active)         = {rate} particles/second')
    (d / TM.B.RUN_LOG).write_text('\n'.join(lines) + '\n')
    return d


def run_harness(tmp, monkeypatch, *, binary=None, expected=None, blas='12', pf_pass=True,
                extra=(), site=('--site', 'tnas'), budget=None):
    d = dc_run_dir(tmp, budget=budget, expected=expected)
    calls = {'preflight': 0, 'cluster_preflight': 0, 'run': 0}
    monkeypatch.setenv('OMP_NUM_THREADS', '12')
    monkeypatch.setenv('OPENBLAS_NUM_THREADS', blas)
    monkeypatch.setattr(TM.C.B, 'binary_provenance', lambda b: bin_rec(binary or NB))
    monkeypatch.setattr(TM.C.P, 'cross_section_library', lambda path, run_dir=None: {
        'path': '/opt/fake/cross_sections.xml', 'resolved': '/opt/fake/cross_sections.xml',
        'sha256': XS})
    monkeypatch.setattr(TM, 'runtime_libraries', lambda exe: copy.deepcopy(P2T.STUB_LIBS))

    def pf(*a, **k):
        calls['preflight'] += 1
        return {'pass': pf_pass}

    def cpf(*a, **k):
        calls['cluster_preflight'] += 1
        return {'pass': pf_pass}
    monkeypatch.setattr(TM, 'preflight', pf)
    monkeypatch.setattr(TM, 'preflight_cluster', cpf)
    monkeypatch.setattr(TM, 'data_files_hash', lambda *a: {'files_sha256': {}})
    monkeypatch.setattr(TM, '_finalize_log', lambda p, label: {'replaced': 0})
    monkeypatch.setattr(TM.B, 'run', lambda *a, **k: calls.__setitem__('run', calls['run'] + 1))
    rc = TM.main(['delayed-columns', 'run', '--run-dir', str(d), '--openmc-binary',
                  '/opt/fake/openmc/bin/openmc', '--preflight-wait-s', '0', *site, *extra])
    rec = json.loads((d / TM.DC_RUN_JSON).read_text()) if (d / TM.DC_RUN_JSON).is_file() else None
    return rc, calls, rec, sorted(d.glob('refused-*.json')), d


def test_run_on_tnas(tmp_path, monkeypatch, capsys):
    """A run directory with the necluster build passes the pre-run check
    and runs once after the preflight; its record."""
    rc, calls, rec, refused, _ = run_harness(tmp_path, monkeypatch)
    assert rc == 0, capsys.readouterr().err
    assert calls == {'preflight': 1, 'cluster_preflight': 0, 'run': 1} and refused == []
    assert (rec['kind'], rec['phase'], rec['build_name']) == (RUN_KIND, 'TFM-MSRE P7', 'necluster')
    assert rec['prerun_check']['build_of_record'] == {'name': 'necluster', 'expected': NB,
                                                      'equal': True}
    assert rec['error'] is None and 'cap_gate' not in rec


def cp2_projection(rate=10232.2, init=13.067, budget=None):
    b = budget or PROD
    return b['particles'] * b['batches'] / rate + float(f'{init:.4e}')


@pytest.mark.parametrize('delta,ok', [(0, True), (-1, False), (1, True)])
def test_run_cp2_cap_gate_at_its_boundary(tmp_path, monkeypatch, capsys, delta, ok):
    """CP2: projection = histories / the smoke's active rate + its
    initialization time (an inactive rate in the log is not used; M27); not
    started (exit 3, a refusal record, no preflight and no run) when the
    worker time so far plus the projection exceeds the cap; at equality it
    runs (own mutant: '<')."""
    proj = cp2_projection()
    cap = proj if delta == 0 else float(np.nextafter(proj, np.inf if delta > 0 else 0.0))
    sm = smoke_dir(tmp_path, inactive=50000.0)
    rc, calls, rec, refused, _ = run_harness(
        tmp_path, monkeypatch, extra=['--cap-s', repr(cap), '--prior-wall-s', '0',
                                      '--project-from', str(sm)])
    if ok:
        assert rc == 0 and calls['run'] == 1
        g = rec['cap_gate']
    else:
        assert rc == 3 and calls == {'preflight': 0, 'cluster_preflight': 0, 'run': 0}
        assert len(refused) == 1 and rec is None
        r = json.loads(refused[0].read_text())
        assert r['refused'] == 'cap gate'
        g = r['cap_gate']
    assert g['projection_s'] == proj and g['pass'] is ok
    assert g['histories'] == 10_000_000 and g['rate_active_per_s'] == 10232.2
    assert g['initialization_s'] == 13.067 and g['cap_s'] == cap
    capsys.readouterr()


def test_run_cp2_counts_the_prior_wall(tmp_path, monkeypatch, capsys):
    proj = cp2_projection()
    sm = smoke_dir(tmp_path)
    rc, calls, rec, refused, _ = run_harness(
        tmp_path, monkeypatch, extra=['--cap-s', repr(proj + 10.0), '--prior-wall-s', '10.5',
                                      '--project-from', str(sm)])
    assert rc == 3 and calls['run'] == 0 and len(refused) == 1
    capsys.readouterr()


def test_run_refusals(tmp_path, monkeypatch, capsys):
    """Exit 2 before the preflight and the run: --cap-s without
    --project-from, a smoke log without a rate, OpenBLAS threads other than
    12, a binary of another build, a spec of another named build; --site
    local is not a run site (argparse)."""
    (tmp_path / 'a').mkdir()
    sm = smoke_dir(tmp_path / 'a')
    rc, calls, *_ = run_harness(tmp_path / 'b', monkeypatch, extra=['--cap-s', '100'])
    assert rc == 2 and calls['run'] == 0
    assert 'needs --project-from' in capsys.readouterr().err
    (sm / TM.B.RUN_LOG).write_text('nothing\n')
    rc, calls, *_ = run_harness(tmp_path / 'c', monkeypatch, extra=[
        '--cap-s', '100', '--project-from', str(sm)])
    assert rc == 2 and calls['run'] == 0
    assert 'no active rate' in capsys.readouterr().err
    rc, calls, *_ = run_harness(tmp_path / 'd', monkeypatch, blas='6')
    assert rc == 2 and calls['run'] == 0
    assert 'OPENBLAS_NUM_THREADS' in capsys.readouterr().err
    rc, calls, *_ = run_harness(tmp_path / 'e', monkeypatch, binary=P2T.BUILD)
    assert rc == 2 and calls['run'] == 0
    rc, calls, *_ = run_harness(tmp_path / 'f', monkeypatch, expected=P2T.BUILD)
    assert rc == 2 and calls['run'] == 0
    assert 'not the named build' in capsys.readouterr().err
    with pytest.raises(SystemExit) as exc:
        TM.main(['delayed-columns', 'run', '--run-dir', str(tmp_path), '--openmc-binary',
                 '/x/openmc', '--site', 'local'])
    assert exc.value.code == 2
    capsys.readouterr()


def test_site_local_is_for_banks_and_export_only():
    """_dc_site: 'local' (owl and tests, not of record) is accepted where the
    caller allows it (banks) and refused otherwise (run), and takes no
    necluster arguments."""
    ns = dict(site='local', worker_index=None, env_record=None, site_config_sha256=None)
    assert TM._dc_site(Namespace(**ns), local_ok=True) == {
        'site': 'local', 'site_label': 'local', 'worker_index': None, 'env_record': None}
    with pytest.raises(ValueError, match='for banks and export only'):
        TM._dc_site(Namespace(**ns), local_ok=False)
    with pytest.raises(ValueError, match='belong to --site necluster'):
        TM._dc_site(Namespace(**dict(ns, worker_index=0)), local_ok=True)
    assert TM._dc_site(Namespace(site='tnas', worker_index=None, env_record=None,
                                 site_config_sha256=None), local_ok=False)['site'] == 'tnas'


def test_run_preflight_not_clear_is_exit_3(tmp_path, monkeypatch, capsys):
    rc, calls, rec, refused, _ = run_harness(tmp_path, monkeypatch, pf_pass=False)
    assert rc == 3 and calls['run'] == 0 and len(refused) == 1
    assert json.loads(refused[0].read_text())['refused'] == 'preflight'
    capsys.readouterr()


def test_run_on_the_necluster_site(tmp_path, monkeypatch, capsys):
    """--site necluster: the tree record (commit, archive sha256, msrnoise
    under the tool's tree), the cluster preflight, the site label; msrnoise
    imported from elsewhere is refused, and so is a run without the tree
    record."""
    import msrnoise
    import test_tfm_msre_p3a as P3A
    P3A.Fake(tmp_path, monkeypatch)
    env = tmp_path / 'env.json'
    write_json(env, {'host': P3A.FAKE_HOST})
    site = ('--site', 'necluster', '--worker-index', '1', '--env-record', str(env))
    tree = ['--tree-commit', 'c' * 40, '--tree-archive-sha256', 'a' * 64]
    monkeypatch.setattr(msrnoise, '__file__', str(TM.ROOT / 'src' / 'msrnoise' / '__init__.py'))
    rc, calls, rec, refused, _ = run_harness(tmp_path / 'a', monkeypatch, site=site, extra=tree)
    assert rc == 0, capsys.readouterr().err
    assert calls == {'preflight': 0, 'cluster_preflight': 1, 'run': 1}
    assert rec['site_label'] == 'necluster worker 1' and rec['tree']['msrnoise_under_tree']
    assert rec['tree']['commit'] == 'c' * 40
    monkeypatch.setattr(msrnoise, '__file__', str(tmp_path / 'elsewhere' / 'msrnoise' /
                                                   '__init__.py'))
    rc, calls, *_ = run_harness(tmp_path / 'b', monkeypatch, site=site, extra=tree)
    assert rc == 2 and calls['run'] == 0
    assert 'not from this tree' in capsys.readouterr().err
    rc, calls, *_ = run_harness(tmp_path / 'c', monkeypatch, site=site)
    assert rc == 2 and calls['run'] == 0
    assert 'tree-commit' in capsys.readouterr().err


# ================================================================ 6. export and the validator

def own_derived(full_terms, histories, hist_override=None) -> dict:
    """source_share, born_histories, source_bins and column_rel_error by this
    module's arithmetic (C1: sums over its C2 bins)."""
    s2 = shares_of(full_terms)
    h2 = s2 * histories
    for b, v in (hist_override or {}).items():
        h2[b] = v
    out = {'C2_source_share': s2, 'C1_source_share': P2T.aggregate(s2, [0], NM, F1.n),
           'C2_born_histories': h2, 'C1_born_histories': P2T.aggregate(h2, [0], NM, F1.n)}
    for k in ('C2', 'C1'):
        out[f'{k}_source_bins'] = (out[f'{k}_source_share'] > 0).astype(np.int8)
    return out


def test_export_on_raw_tallies_equals_the_model(world, capsys):
    """export on raw tallies in the OpenMC flat layout (statepoint reader
    stubbed): every tallied array equals the model in the card's orientation
    bitwise; source_share, born_histories and the source mask this module's
    recomputation (C1 shares the sums of the C2 strengths, M24); the column
    relative error; the volume vectors the record's; DC1-DC4 pass and DC3's
    failing set is empty; the manifest names the producer, the source table,
    the bank record, the build and the opt-in."""
    r, k = exported(world)
    a = k.a()
    for key, v in r.full.items():
        assert a[key].shape == np.shape(v) and np.array_equal(a[key], v), key
    want = own_derived(r.terms, r.histories)
    for key, v in want.items():
        g = a[key]
        if v.dtype.kind == 'i':
            assert np.array_equal(g, v) and g.dtype == np.int8, key
        else:
            assert float(np.max(np.abs(g - v))) <= 1e-15 * float(np.max(np.abs(v))), key
    assert np.array_equal(a['C2_source_bins'].nonzero()[0], FUELED2)
    assert np.array_equal(a['C1_source_bins'].nonzero()[0], SRC1)
    for p in ('C2', 'C1'):
        col, sd = r.full[f'{p}_column_nu_fission_mean'], r.full[f'{p}_column_nu_fission_std']
        want_rel = np.where(col > 0, sd / np.where(col > 0, col, 1.0), -1.0)
        assert np.array_equal(a[f'{p}_column_rel_error'], want_rel)
    assert np.array_equal(a['C2_salt_volume_cm3'], V11_2) and np.array_equal(
        a['C2_salt_eq_volume_cm3'], VEQ2)
    assert np.array_equal(a['C1_salt_eq_volume_cm3'], VEQ1)
    assert np.array_equal(a['C2_bin_volume_cm3'], VB2)
    assert np.array_equal(a['C2_fueled_bins'], (V11_2 > TAU * VB2).astype(np.int8))
    m = k.m()
    assert (m['phase'], m['kind'], m['artifact_schema_version']) == PRODUCER
    assert m['source']['terms'] == r.terms and m['source']['table_sha256'] == own_table_sha(r.terms)
    assert m['source']['source_rejection_fraction'] == SRF and m['source']['mesh'] == 'C2'
    assert m['settings'] == {'run_mode': 'fixed source', 'create_fission_neutrons': False,
                             'particles': 1000, 'batches': 10, 'seed': 801}
    assert m['banks']['sha256'] == world.bank[1] and m['histories'] == 10000
    assert (m['build_name'], m['build_record']) == ('necluster', None)
    assert m['statepoint_opt_in_attribute']['on'] is True and m['merge'] is None
    dc = m['dc_checks']
    assert dc['pass'] == {'DC1': True, 'DC2': True, 'DC3': True, 'DC4': True}
    assert dc['failing_set_F'] == []
    assert dc['DC1']['C2']['n_support'] == N_SRC and dc['DC1']['C1']['n_support'] == len(SRC1)
    assert math.isclose(dc['DC3']['C2']['max_rel_se'], 0.01, rel_tol=1e-12)
    assert dc['DC3']['C2']['judged'] is True and dc['DC3']['C1']['judged'] is False
    capsys.readouterr()


def test_the_validator_accepts_the_kernel(world, capsys):
    """DC5 on the synthetic kernel: every check passes (the chain verified),
    the record holds CHECK_ORDER and DC_CHECKS and no msre_identities (V8,
    V12, V14: a correct kernel is accepted); births are the source shares
    (production per birth 0.9 x weights < 3 in every column, while
    rowsum(M0)/sum(M0) births would put most columns above 3)."""
    r, k = exported(world)
    ds = k.open()
    rec = ds.checks
    assert rec.refused is False and rec.warnings == [] and rec.subject['chain_verified']
    assert list(rec.checks) == list(V.CHECK_ORDER) + list(V.DC_CHECKS)
    for name in ('provenance_chain', 'derived_consistency', 'transposition', 'cylindrical_mesh',
                 'delayed_column_identities', 'fixed_strings', 'values', 'layout'):
        assert rec.status(name) == 'pass', name
    assert rec.status('stationarity') == 'skip' and rec.status('kernel_containment') == 'skip'
    # the transposition rule with rowsum births would refuse this kernel
    nu = r.full['C2_nu_fission_mean']
    rows = nu.sum(axis=1) / nu.sum()
    act = rows > 0
    ppb_rowsum = nu.sum(axis=0)[act] / rows[act]
    assert np.mean(ppb_rowsum > 3.0) > 0.5
    share = shares_of(r.terms)
    assert np.max(nu.sum(axis=0)[share > 0] / share[share > 0]) < 1.5
    # the dataset reads per mesh with the card's orientation
    assert ds.load('nu_fission', 'C2').shape == (F2.n, F2.n)
    assert ds.load('delayed_nu_fission_mom', 'C1').shape == (3, F1.n, F1.n, N_FAM)
    assert ds.key == PRODUCER
    capsys.readouterr()


def test_other_producers_records_carry_no_dc_checks(tmp_path):
    """V14: a TFM-MSRE P2 export's record holds MSRE_CHECKS and no DC
    check; V15: the P2 chain still wants a P2 full-tally eigen spec and an
    eigen run record (the default kinds)."""
    e = P2T.make_export(tmp_path)
    rec = e.record()
    assert rec.refused is False
    assert list(rec.checks) == list(V.CHECK_ORDER) + list(V.MSRE_CHECKS)
    assert 'delayed_column_identities' not in rec.checks
    e2 = P2T.make_export(tmp_path, name='kind')
    e2.edit_run_file('msre_eigen_spec.json',
                     lambda d: d.update(kind=SPEC_KIND, phase='TFM-MSRE P7'), 'spec')
    rec = e2.record()
    assert 'provenance_chain' in rec.refusals
    assert 'not a TFM-MSRE P2 full-tally spec' in detail(rec, 'provenance_chain')
    e3 = P2T.make_export(tmp_path, name='rr')
    e3.edit_run_file('msre_eigen_run.json', lambda d: d.update(kind=RUN_KIND), 'run_record')
    rec = e3.record()
    assert 'not a passing eigen run record' in detail(rec, 'provenance_chain')
    e4 = P2T.make_export(tmp_path, name='ts')
    e4.edit_run_file('msre_eigen_spec.json', lambda d: d.update(tally_set='ifp'), 'spec')
    assert 'provenance_chain' in e4.record().refusals


def test_dc_export_npz_layout_through_the_readers(world):
    """The D10 field list: every npz key the export writes is a field of the
    producer, with the card's dims and the cylindrical meshes."""
    _, k = exported(world)
    m = k.m()
    fields = readers.field_specs(readers.PRODUCERS[PRODUCER], m)
    keys = {key for f in fields for _, key in f.keys}
    assert keys == set(k.a())
    dims = {(f.name, f.mesh): f.dims for f in fields}
    for stem, ax in STEM_AXES.items():
        want = tuple({'d': 'dest', 'b': 'born', 'f': 'family', 'm': 'moment'}[c] for c in ax)
        assert dims[(stem, 'C2')] == want and dims[(stem, 'C1')] == want, stem
    meshes = readers.manifest_meshes(readers.PRODUCERS[PRODUCER], m)
    assert set(meshes) == {'C2', 'C1'} and meshes['C2'].n_bins == F2.n


# ---------------------------------------------------------------- DC1-DC4 through both

def _absorption_only(full):
    """An absorption-only born column in bin 2 (the can: no source there)."""
    for k in ('C2_absorption_mean', 'C2_absorption_mom_mean'):
        a = full[k]
        if a.ndim == 2:
            a[:, 2] = 1e-4
        else:
            a[:, :, 2] = 1e-4 * np.array([1.0, 1e-3, 2e-6])[:, None]
    for stem in ('absorption', 'absorption_mom'):
        ax = STEM_AXES[stem]
        axes = [i for i, c in enumerate(ax) if c in 'db']
        full[f'C1_{stem}_mean'] = P2T.aggregate(full[f'C2_{stem}_mean'], axes, NM, F1.n)


def test_dc1_an_absorption_only_column_outside_the_source(world, capsys):
    """DC1: a born column with absorption only, in a bin without source:
    the export exits 1 (DC1 false; own mutant: support from nu-fission only)
    and the validator refuses it (V7)."""
    r = DCRun(world, edit_full=_absorption_only)
    assert r.export() == 1
    m = r.kernel().m()
    assert m['dc_checks']['pass']['DC1'] is False
    assert m['dc_checks']['DC1']['C2']['support_not_source'] == [2]
    rec = r.kernel().record()
    assert rec.refusals == ['delayed_column_identities']
    assert 'DC1 C2' in detail(rec, 'delayed_column_identities')
    capsys.readouterr()


def test_dc1_a_source_bin_without_births(world, capsys):
    """DC1 the other way: a source bin whose columns are all zero."""
    def kill9(full):
        for k, v in full.items():
            if k.startswith('C2_') and k.endswith(('_mean', '_std')):
                stem = k[3:].rsplit('_', 1)[0]
                if stem in STEM_AXES:
                    ax = STEM_AXES[stem]
                    sl = [slice(None)] * v.ndim
                    sl[ax.index('b')] = 9
                    v[tuple(sl)] = 0.0
        for stem, ax in STEM_AXES.items():
            axes = [i for i, c in enumerate(ax) if c in 'db']
            for st in ('mean', 'std'):
                full[f'C1_{stem}_{st}'] = P2T.aggregate(full[f'C2_{stem}_{st}'], axes, NM, F1.n)
        full['nu_fission_global_mean'] = np.array(float(full['C2_nu_fission_mean'].sum()))
    r = DCRun(world, edit_full=kill9)
    assert r.export() == 1
    m = r.kernel().m()
    assert m['dc_checks']['DC1']['C2']['source_not_support'] == [9]
    assert r.kernel().record().refusals == ['delayed_column_identities']
    capsys.readouterr()


def test_dc1_a_source_term_outside_the_fueled_bins(world, capsys):
    """DC1: a source term in a bin without salt (bin 2, the can; its born
    column then has births, so the support is the source bins) is refused
    as outside the fueled bins (export exit 1, the validator)."""
    terms = [dict(t, strength=t['strength'] * 8.0 / 9.0) for t in own_terms()]
    terms.append({'bin': 2, 'ir': 2, 'iz': 0, 'material': 11, 'r_lo': F2.r[2], 'r_hi': F2.r[3],
                  'z_lo': F2.z[0], 'z_hi': F2.z[1], 'strength': 1.0 / 9.0, 'volume_cm3': 0.0,
                  'f': 0.0, 'expected_trials': None})
    terms.sort(key=lambda t: (t['bin'], t['material']))
    assert abs(math.fsum(t['strength'] for t in terms) - 1.0) < 1e-15
    r = DCRun(world, terms=terms)
    assert r.export() == 1
    d1 = r.kernel().m()['dc_checks']['DC1']['C2']
    assert d1['support_equals_source_bins'] is True and d1['source_bins_in_fueled'] is False
    rec = r.kernel().record()
    assert rec.refusals == ['delayed_column_identities']
    assert 'outside the fueled bins' in detail(rec, 'delayed_column_identities')
    capsys.readouterr()


def test_dc2_column_total_judged_per_born_bin(world, capsys):
    """DC2 (3.4): the column total of the head bin (1e-4 of the largest
    column) moved by 1e-9 relative: per born bin 1e-9 > 1e-12 is a failure,
    which an abs-max denominator (1e-13 < 1e-12) would not see (M16 and its
    validator twin)."""
    def bump(full):
        full['C2_column_nu_fission_mean'][HEAD_BIN] *= 1.0 + 1e-9
    r = DCRun(world, edit_full=bump)
    col = r.full['C2_column_nu_fission_mean']
    nu = r.full['C2_nu_fission_mean']
    absmax = abs(nu.sum(axis=0)[HEAD_BIN] - col[HEAD_BIN]) / np.max(np.abs(col))
    assert absmax < 0.2 * DC2_RTOL
    assert r.export() == 1
    m = r.kernel().m()
    assert m['dc_checks']['pass']['DC2'] is False
    assert m['dc_checks']['DC2']['column_total']['C2']['max_rel'] > 0.9e-9
    rec = r.kernel().record()
    assert rec.refusals == ['delayed_column_identities']
    assert 'MeshBorn] total' in detail(rec, 'delayed_column_identities')
    capsys.readouterr()


def test_dc2_moment0_judged_per_element(world, capsys):
    """DC2 (3.5): one small element of the moment-0 bin (1e-6 of the
    largest) moved by 1e-9 relative: per element a failure, abs-max not
    (M17 and its validator twin)."""
    def bump(full):
        m = full['C2_prompt_nu_fission_mom_mean']
        nz = np.argwhere(m[0] > 0)
        small = min(map(tuple, nz), key=lambda i: m[0][i])
        m[(0,) + small] *= 1.0 + 1e-9
        assert m[(0,) + small] / np.max(m[0]) < 1e-4
    r = DCRun(world, edit_full=bump)
    assert r.export() == 1
    m = r.kernel().m()
    assert m['dc_checks']['pass']['DC2'] is False
    assert m['dc_checks']['DC2']['moment0_vs_plain']['C2.prompt_nu_fission_mom']['max_rel'] > 0.9e-9
    rec = r.kernel().record()
    assert rec.refusals == ['delayed_column_identities']
    capsys.readouterr()


def test_dc2_nesting_of_the_column_totals(world, capsys):
    """DC2 nesting includes the born-only column totals (V9): C2's totals
    up 5e-13 and C1's down 7e-13 relative pass both meshes' column-total
    checks (margins 5e-13 and 3e-13, about 1e3 times the roundoff) and the
    other nestings, but C1 against the aggregated C2 totals differ by 1.2e-12
    > 1e-12."""
    def shift(full):
        full['C2_column_nu_fission_mean'] = full['C2_column_nu_fission_mean'] * (1 + 5e-13)
        full['C1_column_nu_fission_mean'] = (full['C1_nu_fission_mean'].sum(axis=0)
                                             * (1 - 7e-13))
    r = DCRun(world, edit_full=shift)
    assert r.export() == 1
    dc = r.kernel().m()['dc_checks']['DC2']
    assert dc['column_total']['C2']['max_rel'] < 0.6e-12
    assert dc['column_total']['C1']['max_rel'] < 0.8e-12
    assert 1.1e-12 < dc['nesting']['C1_in_C2.column_nu_fission'] < 1.3e-12
    assert all(v < 1e-14 for key, v in dc['nesting'].items() if 'column' not in key)
    rec = r.kernel().record()
    assert rec.refusals == ['delayed_column_identities']
    assert 'column_nu_fission: C2 aggregated' in detail(rec, 'delayed_column_identities')
    capsys.readouterr()


def test_dc2_sum_against_the_global(world, capsys):
    """DC2 (a): the global nu-fission 1e-10 off the mesh sum."""
    r = DCRun(world, edit_full=lambda f: f.update(nu_fission_global_mean=np.array(
        float(f['C2_nu_fission_mean'].sum()) * (1 + 1e-10))))
    assert r.export() == 1
    assert r.kernel().record().refusals == ['delayed_column_identities']
    capsys.readouterr()


def _set_moment(full, stem, idx, m0, m1, m2):
    a = full[f'C2_{stem}_mean']
    a[(0,) + idx], a[(1,) + idx], a[(2,) + idx] = m0, m1, m2
    plain = dict((m, p) for m, p in MOMENT_OF)[stem]
    full[f'C2_{plain}_mean'][idx] = m0
    if stem == 'nu_fission_mom':
        full['C2_column_nu_fission_mean'] = full['C2_nu_fission_mean'].sum(axis=0)
    ax = STEM_AXES[stem]
    axes = [i for i, c in enumerate(ax) if c in 'db']
    full[f'C1_{stem}_mean'] = P2T.aggregate(a, axes, NM, F1.n)
    pax = STEM_AXES[plain]
    full[f'C1_{plain}_mean'] = P2T.aggregate(full[f'C2_{plain}_mean'],
                                             [i for i, c in enumerate(pax) if c in 'db'], NM, F1.n)


@pytest.mark.parametrize('case,dc4', [
    ('cs_1e-8', False), ('cs_1e-12', True), ('cs_equal', True), ('m2_where_m0_0', False),
    ('m1_negative', False), ('all_zero', True)])
def test_dc4_moment_inequalities(world, capsys, case, dc4):
    """DC4 as amended (3.5): M1^2 <= M0 M2 (1 + 1e-10): 1 + 1e-8 fails (a
    1e-6 tolerance would pass; M18), 1 + 1e-12 and equality pass (a reversed
    rule would fail); M1 = M2 = 0 where M0 = 0 (M0 = M1 = 0 with M2 > 0
    fails: Cauchy-Schwarz holds there; M18, V10); a negative moment fails
    (-1e-14 x max passes the values rule; own mutant); all three zero
    passes. On a production element of a source column (absorption for the
    zero cases, whose plain element is then 0 as well)."""
    idx = (3, 4)                          # dest 3, born 4: production and absorption > 0
    stem = 'absorption_mom' if case in ('m2_where_m0_0', 'all_zero') else 'nu_fission_mom'

    def edit(full):
        a = full[f'C2_{stem}_mean']
        m0 = float(a[(0,) + idx])
        top = float(np.max(np.abs(a)))
        m2 = float(a[(2,) + idx])
        if case == 'cs_1e-8':
            _set_moment(full, stem, idx, m0, math.sqrt(m0 * m2 * (1 + 1e-8)), m2)
        elif case == 'cs_1e-12':
            _set_moment(full, stem, idx, m0, math.sqrt(m0 * m2 * (1 + 1e-12)), m2)
        elif case == 'cs_equal':
            m1 = 3.0 * m0
            _set_moment(full, stem, idx, m0, m1, 9.0 * m0)
        elif case == 'm2_where_m0_0':
            _set_moment(full, stem, idx, 0.0, 0.0, 1e-9)
        elif case == 'm1_negative':
            _set_moment(full, stem, idx, m0, -1e-14 * top, m2)
        else:
            _set_moment(full, stem, idx, 0.0, 0.0, 0.0)
    r = DCRun(world, edit_full=edit)
    assert r.export() == (0 if dc4 else 1)
    m = r.kernel().m()
    assert m['dc_checks']['pass']['DC4'] is dc4
    assert m['dc_checks']['pass']['DC2'] is True and m['dc_checks']['pass']['DC1'] is True
    rec = r.kernel().record()
    assert rec.refusals == ([] if dc4 else ['delayed_column_identities'])
    if not dc4:
        assert 'DC4 C2' in detail(rec, 'delayed_column_identities')
    capsys.readouterr()


@pytest.mark.parametrize('rel,fails', [(0.03, False), ('next', True), (0.02, False),
                                       (0.05, True), (0.29, True)])
def test_dc3_rel_se_at_its_boundary(rel, fails):
    """DC3 on C2 (3.4): relative se = std / mean of the column total <= 3 %
    inclusive (0.015 / 0.5 is exactly 0.03; the next double fails); 5 % and
    29 % fail (a 0.3 limit would pass them, a 3e-4 limit fail 2 %; M19);
    the failing set F lists the bin."""
    meshes = descs()
    terms = own_terms()
    full = assemble(c2_model(terms))
    arrays = dict(full)
    arrays.update(own_derived(terms, 1000))
    for k in ('C2', 'C1'):
        arrays[f'{k}_fueled_bins'] = (
            (V11_2 > TAU * VB2) if k == 'C2' else (V11_1 > TAU * VB1)).astype(np.int8)
    col, sd = arrays['C2_column_nu_fission_mean'].copy(), arrays['C2_column_nu_fission_std'].copy()
    col[5] = 0.5
    sd[5] = 0.015 if rel in (0.03, 'next') else 0.5 * rel
    if rel == 'next':
        sd[5] = float(np.nextafter(0.015, 1.0))
    arrays['C2_column_nu_fission_mean'], arrays['C2_column_nu_fission_std'] = col, sd
    out = TM.dc_identities(arrays, meshes, terms)
    assert out['pass']['DC3'] is (not fails)
    assert out['failing_set_F'] == ([5] if fails else [])
    if rel == 0.03:
        assert out['DC3']['C2']['max_rel_se'] == 0.03


def test_dc3_judged_on_c2_reported_on_c1():
    """DC3 is judged on C2 only: C1 above 3 % with C2 at 1 % passes; C2 above
    with C1 at 1 % fails (M19: judged on C1)."""
    meshes, terms = descs(), own_terms()
    base = assemble(c2_model(terms))
    base.update(own_derived(terms, 1000))
    for k, vb, v11 in (('C2', VB2, V11_2), ('C1', VB1, V11_1)):
        base[f'{k}_fueled_bins'] = (v11 > TAU * vb).astype(np.int8)
    a = dict(base)
    a['C1_column_nu_fission_std'] = 0.2 * a['C1_column_nu_fission_mean']
    out = TM.dc_identities(a, meshes, terms)
    assert out['pass']['DC3'] is True and out['DC3']['C1']['n_above'] == len(SRC1)
    assert out['failing_set_F'] == [] and out['DC3']['C1']['judged'] is False
    a = dict(base)
    a['C2_column_nu_fission_std'] = 0.04 * a['C2_column_nu_fission_mean']
    out = TM.dc_identities(a, meshes, terms)
    assert out['pass']['DC3'] is False and out['failing_set_F'] == FUELED2
    assert out['DC3']['C1']['n_above'] == 0


def test_export_failing_set_is_recorded(world, capsys):
    """export records DC3 per seed with the failing set; DC3 alone does not
    change the exit (0)."""
    cs = np.full(F2.n, 0.01)
    cs[9] = 0.05
    r = DCRun(world, col_std=cs)
    assert r.export() == 0
    dc = r.kernel().m()['dc_checks']
    assert dc['pass']['DC3'] is False and dc['failing_set_F'] == [9]
    assert r.kernel().record().refused is False
    capsys.readouterr()


# ---------------------------------------------------------------- export refusals

@pytest.mark.parametrize('what,kw,why', [
    ('opt-in off', {'opt_in': 0}, 'missing or off'),
    ('opt-in missing', {'opt_in': None}, 'missing or off'),
    ('another build', {'binary': P2T.BUILD}, 'not the build of record'),
    ('another run mode', {'meta_edit': lambda m: m.update(run_mode='eigenvalue')}, 'run mode'),
    ('another seed', {'meta_edit': lambda m: m.update(seed=802)}, 'seed differs'),
    ('a failed run record', {'run_edit': lambda r: r.update(error='boom')},
     'not a passing delayed-column run record'),
    ('a pre-run check on another build',
     {'run_edit': lambda r: r['prerun_check']['build_of_record'].update(name='p7b2')},
     'pre-run check'),
    ('a spec with a build record', {'spec_edit': lambda s: s.update(build_record={'path': 'x'})},
     'build record'),
    ('another volume record',
     {'spec_edit': lambda s: s['volume_record'].update(sha256='0' * 64)}, 'volume record')])
def test_export_refusals(world, capsys, what, kw, why):
    r = DCRun(world, **kw)
    assert r.export() == 2, what
    err = capsys.readouterr().err
    assert why in err, (what, err)
    assert not (r.out / 'manifest.json').exists()


def test_export_is_append_only(world, capsys):
    r, _ = exported(world)
    assert r.export() == 2
    assert 'append-only' in capsys.readouterr().err


# ---------------------------------------------------------------- validator chain mutants

def _edit_source(k: Kernel, fn, *, sha=True, spec=True):
    """Apply fn to the manifest's source (and the spec's, re-pinned), the
    table sha256 recomputed by this module unless sha is False."""
    def man(m):
        fn(m['source'])
        if sha:
            m['source']['table_sha256'] = own_table_sha(m['source']['terms'])
    k.edit(man)
    if spec:
        new = k.m()['source']
        k.edit_file('spec', lambda s: s['source'].update(
            {x: new[x] for x in ('terms', 'table_sha256', 'n_terms', 'source_rejection_fraction',
                                 'mesh', 'energy_sha256')}))


def test_chain_term_edges_of_another_bin(world):
    """V2: a term whose edges are not its bin's (z of the next layer) is
    refused, with the table sha256 recomputed and the spec equal."""
    _, k = exported(world)
    _edit_source(k, lambda s: s['terms'][0].update(z_lo=F2.z[1], z_hi=F2.z[2]))
    rec = k.record()
    assert rec.refusals == ['provenance_chain']
    assert 'edges differ from bin 0' in detail(rec, 'provenance_chain')


def test_chain_strength_sum_1_plus_1e10(world):
    """V3: strengths summing to 1 + 1e-10 (the derived shares rewritten to
    match) are refused at 1e-13 (a 1e-6 tolerance would accept)."""
    r, k = exported(world)
    terms = copy.deepcopy(r.terms)
    terms[0]['strength'] += 1e-10
    s2 = shares_of(terms)
    _edit_source(k, lambda s: s.update(terms=terms))

    def derived(a):
        a['C2_source_share'] = s2
        a['C1_source_share'] = V._aggregate(s2, [0], NM, F1.n)
        h = s2 * r.histories
        a['C2_born_histories'] = h
        a['C1_born_histories'] = V._aggregate(h, [0], NM, F1.n)
    k.rewrite(derived)
    rec = k.record()
    assert rec.refusals == ['provenance_chain']
    assert 'strengths sum to' in detail(rec, 'provenance_chain')
    assert abs(math.fsum(t['strength'] for t in terms) - 1.0 - 1e-10) < 1e-15


def test_chain_table_sha256_is_recomputed(world):
    """V4: a term edited (its recorded volume) under the recorded table
    sha256 (manifest and spec alike) is refused."""
    _, k = exported(world)
    _edit_source(k, lambda s: s['terms'][3].update(volume_cm3=1.0), sha=False)
    rec = k.record()
    assert rec.refusals == ['provenance_chain']
    assert 'source table sha256' in detail(rec, 'provenance_chain')


@pytest.mark.parametrize('srf', [0.05, 1e-3, 1e-4])
def test_chain_source_rejection_fraction(world, srf):
    """V5: source_rejection_fraction other than 1e-5 (manifest and spec
    alike) is refused by the fixed string and the chain."""
    _, k = exported(world)
    _edit_source(k, lambda s: s.update(source_rejection_fraction=srf))
    rec = k.record()
    assert set(rec.refusals) == {'provenance_chain', 'fixed_strings'}
    assert 'source_rejection_fraction' in detail(rec, 'provenance_chain')


@pytest.mark.parametrize('value', [0, None, 'false', True])
def test_chain_create_fission_neutrons_is_false(world, value):
    """V6: create_fission_neutrons must be the boolean False (0, None, the
    string and True refused; the spec equal to the manifest)."""
    _, k = exported(world)
    k.edit(lambda m: m['settings'].update(create_fission_neutrons=value))
    k.edit_file('spec', lambda s: s['settings'].update(create_fission_neutrons=value))
    rec = k.record()
    assert rec.refusals == ['provenance_chain']
    assert 'create_fission_neutrons' in detail(rec, 'provenance_chain')


@pytest.mark.parametrize('what', ['run_mode', 'material', 'duplicate', 'bin', 'strength',
                                  'terms', 'build', 'build_record', 'opt-in', 'opt-in attr',
                                  'xs', 'spec kind', 'spec settings', 'spec source',
                                  'spec banks', 'run record', 'spec build', 'source mesh',
                                  'mesh key'])
def test_chain_refusals_one_at_a_time(world, what):
    """The P7 chain (3.2, D1): another run mode, a material other than 11
    or 32, a (bin, material) twice, a bin outside C2, a non-positive
    strength, no terms, another build, a build record beside necluster, the
    opt-in off (flag and attribute), another library, another spec kind,
    spec settings/source/banks differing from the manifest, a failed run
    record, a spec of another build, another source mesh, the source mesh
    missing (another mesh)."""
    _, k = exported(world)
    if what == 'run_mode':
        k.edit(lambda m: m['settings'].update(run_mode='eigenvalue'))
        k.edit_file('spec', lambda s: s['settings'].update(run_mode='eigenvalue'))
    elif what == 'material':
        _edit_source(k, lambda s: s['terms'][0].update(material=26))
    elif what == 'duplicate':
        _edit_source(k, lambda s: s['terms'].append(dict(s['terms'][0], strength=1e-300)))
    elif what == 'bin':
        _edit_source(k, lambda s: s['terms'][0].update(bin=F2.n))
    elif what == 'strength':
        _edit_source(k, lambda s: s['terms'][0].update(strength=-0.125))
    elif what == 'terms':
        _edit_source(k, lambda s: s.update(terms=[]), sha=False)
    elif what == 'build':
        k.edit(lambda m: m['openmc_run_binary'].update(sha256='e' * 64))
    elif what == 'build_record':
        k.edit(lambda m: m.update(build_record={'path': 'x', 'sha256': 'y'}))
    elif what == 'opt-in':
        k.edit(lambda m: m.update(secondary_birth_inheritance=False))
    elif what == 'opt-in attr':
        k.edit(lambda m: m['statepoint_opt_in_attribute'].update(value=0, on=False))
    elif what == 'xs':
        k.edit(lambda m: m['cross_sections'].update(sha256='f' * 64))
    elif what == 'spec kind':
        k.edit_file('spec', lambda s: s.update(kind='msre eigen run spec'))
    elif what == 'spec settings':
        k.edit_file('spec', lambda s: s['settings'].update(particles=999))
    elif what == 'spec source':
        k.edit_file('spec', lambda s: s['source'].update(energy_sha256='0' * 64))
    elif what == 'spec banks':
        k.edit_file('spec', lambda s: s['banks'].update(sha256='0' * 64))
    elif what == 'run record':
        k.edit_file('run_record', lambda r: r['prerun_check'].update({'pass': False}))
    elif what == 'spec build':
        k.edit_file('spec', lambda s: s.update(build_name='p7b2'))
    elif what == 'source mesh':
        k.edit(lambda m: m['source'].update(mesh='C1'))
    elif what == 'mesh key':
        def rename(m):
            m['meshes']['C3'] = m['meshes'].pop('C2')
        k.edit(rename)
    rec = k.record()
    assert rec.refused, what
    if what == 'source mesh':
        assert 'fixed_strings' in rec.refusals and 'provenance_chain' in rec.refusals
    elif what == 'mesh key':
        assert rec.checks['layout']['status'] == 'fail' or rec.refused
    else:
        assert 'provenance_chain' in rec.refusals, (what, rec.refusals)


def test_chain_missing_run_files_warn(world, tmp_path):
    """Missing run files (the owl reading of a cluster kernel): a warning,
    'missing (chain not verified)', no refusal."""
    r, k = exported(world)
    shutil.move(str(r.run), str(tmp_path / 'moved_run'))
    rec = k.record()
    assert rec.refused is False and rec.warnings == ['provenance_chain']
    assert detail(rec, 'provenance_chain').count('missing (chain not verified)') == 3
    assert rec.subject['chain_verified'] is False


def test_derived_consistency_refusals(world):
    """derived_consistency: source_share, born_histories (share x
    histories), the source mask and the column relative error against the
    recomputation; a C1 share by salt volume (M24) is refused."""
    _, k = exported(world)

    def c1_by_volume(a):
        v = V11_1 * (a['C1_source_share'] > 0)
        a['C1_source_share'] = v / v.sum()
    for fn in (c1_by_volume,
               lambda a: a.update(C2_born_histories=a['C2_born_histories'] * (1 + 1e-12)),
               lambda a: a['C2_source_bins'].__setitem__(2, 1),
               lambda a: a.update(C1_column_rel_error=a['C1_column_rel_error'] * 1.001)):
        k2 = Kernel(k.root.parent / 'k2')
        shutil.rmtree(k2.root, ignore_errors=True)
        shutil.copytree(k.root, k2.root)
        k2.rewrite(fn)
        rec = k2.record()
        assert 'derived_consistency' in rec.refusals, rec.refusals


def test_transposition_refuses_a_transposed_kernel(world, capsys):
    """transposition with the source shares as births: the kernel with dest
    and born swapped puts production per birth above 3 in most columns."""
    def transpose(full):
        for stem, ax in STEM_AXES.items():
            if stem == 'column_nu_fission':
                continue
            for p in ('C2', 'C1'):
                for st in ('mean', 'std'):
                    a = full[f'{p}_{stem}_{st}']
                    i, j = ax.index('d'), ax.index('b')
                    full[f'{p}_{stem}_{st}'] = np.swapaxes(a, i, j).copy()
        for p in ('C2', 'C1'):
            full[f'{p}_column_nu_fission_mean'] = full[f'{p}_nu_fission_mean'].sum(axis=0)
    r = DCRun(world, edit_full=transpose)
    r.export()
    rec = r.kernel().record()
    assert 'transposition' in rec.refusals
    capsys.readouterr()


# ================================================================ 7. merge (DC3 rerun)

class Merge:
    """An original kernel (seed 801) whose bin 9 has a 5 % column se, its
    rerun (seed 811; bin 9 only, strength 1, per-birth production 2 % higher)
    and the merge command."""

    def __init__(self, world, *, rerun_seed=811, rerun_of=801, rerun_bins=(9,), rerun_kw=None,
                 high=(9,), orig_kw=None):
        cs = np.full(F2.n, 0.01)
        cs[list(high)] = 0.05
        self.world = world
        self.o = DCRun(world, name='orig', seed=801, col_std=cs, **(orig_kw or {}))
        assert self.o.export() == 0
        F = list(rerun_bins)
        self.F = F
        self.r = DCRun(world, name='rerun', seed=rerun_seed, terms=own_terms(F), particles=4000,
                       rerun={'of_seed': rerun_of, 'bins': F}, scale=1.02,
                       budget_name='rerun', **(rerun_kw or {}))
        assert self.r.export() == 0
        self.out = world.tmp / 'merged'

    def run(self) -> int:
        return TM.main(['delayed-columns', 'merge', '--original', str(self.o.out), '--rerun',
                        str(self.r.out), '--out-dir', str(self.out), '--volumes',
                        str(self.world.vol)])


def test_merge_keeps_each_runs_per_birth_values(world, capsys):
    """3.4: the merged kernel takes the born slices of F from the rerun,
    rescaled by s_orig / s_rerun so that every per-birth value (array /
    source_share) is the rerun's (M21), the rest bitwise from the original;
    the C1 born bins holding a bin of F are the aggregation of the merged
    C2 means (M22); born_histories of F are the rerun's share x histories
    (M23); DC1-DC4 again, DC3 now passing; the validator accepts it (its
    born_histories with the merge override: V11) and its merge chain."""
    mg = Merge(world)
    assert mg.run() == 0, capsys.readouterr().err
    a = Kernel(mg.out).a()
    o, r = mg.o.full, mg.r.full
    so, sr = shares_of(mg.o.terms), shares_of(mg.r.terms)
    assert sr[9] == 1.0
    for stem, ax in STEM_AXES.items():
        b = ax.index('b')
        for st in ('mean', 'std'):
            got = np.moveaxis(a[f'C2_{stem}_{st}'], b, -1)
            oo = np.moveaxis(o[f'C2_{stem}_{st}'], b, -1)
            rr = np.moveaxis(r[f'C2_{stem}_{st}'], b, -1)
            keep = [x for x in range(F2.n) if x not in mg.F]
            assert np.array_equal(got[..., keep], oo[..., keep]), stem
            per_birth = got[..., 9] / so[9]
            want = rr[..., 9] / sr[9]
            den = float(np.max(np.abs(want)))
            assert float(np.max(np.abs(per_birth - want))) <= 4e-16 * den, (stem, st)
    for stem, ax in STEM_AXES.items():
        axes = [i for i, c in enumerate(ax) if c in 'db']
        agg = P2T.aggregate(a[f'C2_{stem}_mean'], axes, NM, F1.n)
        got = a[f'C1_{stem}_mean']
        den = float(np.max(np.abs(agg)))
        assert float(np.max(np.abs(got - agg))) <= 1e-15 * den, stem
        b = ax.index('b')
        assert np.array_equal(np.take(got, [0, 2], axis=b),
                              np.take(o[f'C1_{stem}_mean'], [0, 2], axis=b)), stem
    h = own_derived(mg.o.terms, mg.o.histories, {9: sr[9] * mg.r.histories})
    assert a['C2_born_histories'][9] == 40000.0
    assert np.array_equal(a['C2_born_histories'], h['C2_born_histories'])
    m = Kernel(mg.out).m()
    assert m['merge']['bins'] == [9] and m['merge']['rerun']['seed'] == 811
    assert m['merge']['factor_s_orig_over_s_rerun'] == {'9': so[9] / sr[9]}
    assert m['merge']['c1_born_bins_recomputed'] == {'C1': [3]}
    assert m['dc_checks']['pass'] == {'DC1': True, 'DC2': True, 'DC3': True, 'DC4': True}
    g = float(o['nu_fission_global_mean']) - o['C2_nu_fission_mean'][:, 9].sum() \
        + a['C2_nu_fission_mean'][:, 9].sum()
    assert math.isclose(float(a['nu_fission_global_mean']), g, rel_tol=1e-15)
    rec = Kernel(mg.out).record()
    # the one warning: the global nu-fission std is NaN by the merge (readers.NAN_ALLOWED)
    assert rec.refused is False and rec.warnings == ['values'], rec.to_dict()['refusals']
    assert list(rec.checks['values']['values']['nan_accepted']) == ['nu_fission_global_std']
    assert rec.checks['provenance_chain']['values']['merge_rerun_spec']['present'] is True


def _merged_nan_note():
    return readers.TFM_MSRE_DC_GLOBAL_STD_NAN


@pytest.mark.parametrize('bins', [(9,), (5, 9), (0, 5, 9)])
def test_merge_global_nu_fission_std_is_not_available(world, capsys, bins):
    """Owner ruling 2026-11-07 (REV-fea24a7-01): a nonempty failing set F makes the
    merge store the global nu-fission std as NaN (no patched or root-sum-square
    variance: the columns are correlated). The npz scalar is NaN (a float64, the
    mean stays a finite number), the manifest says merge.nu_fission_global_std
    null with the note ``merge.nu_fission_global_std_note``, and the rule text
    names the std as not recomputed. Checked for F of 1, 2 and 3 bins."""
    mg = Merge(world, high=bins, rerun_bins=bins)
    assert mg.run() == 0, capsys.readouterr().err
    k = Kernel(mg.out)
    a, m = k.a(), k.m()
    assert math.isnan(float(a['nu_fission_global_std']))
    assert a['nu_fission_global_std'].dtype == np.float64 and a['nu_fission_global_std'].shape == ()
    assert math.isfinite(float(a['nu_fission_global_mean']))
    assert 'nu_fission_global_std' in m['merge'] and m['merge']['nu_fission_global_std'] is None
    assert m['merge']['nu_fission_global_std_note'] == 'not recomputed after a merge; rerun the kernel for it'
    assert 'not recomputed' in m['merge']['rule']
    assert m['merge']['bins'] == list(bins)
    # no other scalar or column std became NaN
    for key, v in a.items():
        if key != 'nu_fission_global_std' and np.asarray(v).dtype.kind == 'f':
            assert np.isfinite(v).all(), key
    capsys.readouterr()


def test_merge_global_std_has_no_negative_variance_refusal(world, capsys):
    """The old refusal (a merged global variance below zero) is gone: a global std
    1e-4 of itself, below the F column's own std, merges (exit 0, NaN stored)."""
    mg = Merge(world, orig_kw=dict(edit_full=lambda f: f.update(
        nu_fission_global_std=np.array(1e-4 * float(f['nu_fission_global_std'])))))
    assert float(mg.o.full['nu_fission_global_std']) ** 2 < float(
        mg.o.full['C2_column_nu_fission_std'][9]) ** 2
    assert mg.run() == 0, capsys.readouterr().err
    assert math.isnan(float(Kernel(mg.out).a()['nu_fission_global_std']))
    assert (mg.out / 'manifest.json').exists()
    capsys.readouterr()


def test_merge_empty_failing_set_keeps_the_original_global_std(world, capsys):
    """An empty F (the original has no failing bin, the rerun names none) returns the
    original global nu-fission std bit for bit (an empty integer index array: the
    float default of ``np.asarray([])`` would be an index error), the mean too, the
    manifest records the number (not null) with the empty-F note, and the kernel
    opens with no NaN warning. The rerun's manifest is edited to name no bin: the
    fixture cannot build a rerun of none."""
    mg = Merge(world, high=(), rerun_bins=(9,))
    assert mg.o.kernel().m()['dc_checks']['failing_set_F'] == []
    mg.r.kernel().edit(lambda m: m['rerun'].update(bins=[]))
    assert mg.run() == 0, capsys.readouterr().err
    k = Kernel(mg.out)
    a, m, o = k.a(), k.m(), mg.o.kernel().a()
    g0 = float(o['nu_fission_global_std'])
    assert g0 > 0.0 and float(a['nu_fission_global_std']) == g0
    assert a['nu_fission_global_std'].tobytes() == o['nu_fission_global_std'].tobytes()
    assert float(a['nu_fission_global_mean']) == float(o['nu_fission_global_mean'])
    assert m['merge']['bins'] == []
    assert m['merge']['nu_fission_global_std'] == g0
    assert m['merge']['nu_fission_global_std_note'] == 'the original value (F is empty)'
    rec = k.record()
    # only the provenance chain objects (the edited rerun manifest no longer matches the pinned
    # hash); the values check passes with no NaN allowance used
    assert rec.refusals == ['provenance_chain'], rec.to_dict()['refusals']
    assert rec.checks['values']['status'] == 'pass' and rec.warnings == []
    assert 'nan_accepted' not in rec.checks['values']['values']
    capsys.readouterr()


def test_merged_kernel_with_nan_global_std_validates_and_opens(world, capsys):
    """The merged kernel (NaN std, manifest null) opens through msrnoise.tfm: not
    refused, exactly one non-refusing ``values`` warning that carries the registry
    reason and ``nan_accepted`` for the key (one NaN, the manifest record
    merge.nu_fission_global_std), no ``nan_allowance_not_met``; the chain stays
    verified; the NaN loads; the ordinary rules still run on the other arrays."""
    mg = Merge(world)
    assert mg.run() == 0, capsys.readouterr().err
    ds = Kernel(mg.out).open()
    rec = ds.checks
    assert rec.refusals == [] and rec.warnings == ['values'], rec.to_dict()
    v = rec.checks['values']
    assert v['status'] == 'warn' and v['refusal'] is False
    assert v['values']['nan_accepted'] == {'nu_fission_global_std': {
        'n_nan': 1, 'manifest_record': 'merge.nu_fission_global_std',
        'reason': _merged_nan_note()}}
    assert 'nan_allowance_not_met' not in v['values'] and 'nonfinite_keys' not in v['values']
    assert _merged_nan_note() in v['detail']
    assert ds.provenance['chain_verified'] is True
    capsys.readouterr()


@pytest.mark.parametrize('record', [0.01, 'nan', 'NaN', 0.0, [None]])
def test_merged_kernel_without_the_manifest_null_is_refused(world, capsys, record):
    """The NaN is accepted only with its manifest record null: a merged kernel whose
    merge.nu_fission_global_std holds a number (even 0), the string 'nan' or a list is
    refused (a ``values`` refusal naming the allowance not met), and so is one with the
    key deleted (``missing``)."""
    mg = Merge(world)
    assert mg.run() == 0, capsys.readouterr().err
    k = Kernel(mg.out)
    k.edit(lambda m: m['merge'].update(nu_fission_global_std=record))
    rec = k.record()
    assert 'values' in rec.refusals, rec.to_dict()
    nm = rec.checks['values']['values']['nan_allowance_not_met']
    assert set(nm) == {'nu_fission_global_std'}
    assert nm['nu_fission_global_std'].startswith('manifest merge.nu_fission_global_std: ')
    assert 'nan_accepted' not in rec.checks['values']['values']
    with pytest.raises(Exception):
        k.open()
    capsys.readouterr()


def test_merged_kernel_without_the_manifest_key_is_refused(world, capsys):
    mg = Merge(world)
    assert mg.run() == 0, capsys.readouterr().err
    k = Kernel(mg.out)
    k.edit(lambda m: m['merge'].pop('nu_fission_global_std'))
    rec = k.record()
    assert 'values' in rec.refusals, rec.to_dict()
    assert rec.checks['values']['values']['nan_allowance_not_met'] == {
        'nu_fission_global_std': 'manifest merge.nu_fission_global_std: missing'}
    capsys.readouterr()


@pytest.mark.parametrize('key', ['nu_fission_global_std', 'nu_fission_global_mean',
                                 'C2_column_nu_fission_std'])
def test_unmerged_kernel_with_a_nan_std_is_refused(world, capsys, key):
    """The allowance is for the one key of a merged kernel only. An unmerged export (merge null
    ``merge`` block) whose global std is NaN is refused (``missing`` record); so is a
    NaN in the global mean or in a column std array, merged or not."""
    r, k = exported(world)
    assert k.m()['merge'] is None

    def nan(a):
        a[key] = np.array(math.nan) if a[key].shape == () else np.full_like(a[key], math.nan)
    k.rewrite(nan)
    rec = k.record()
    assert 'values' in rec.refusals, rec.to_dict()
    if key == 'nu_fission_global_std':
        assert rec.checks['values']['values']['nan_allowance_not_met'] == {
            key: 'manifest merge.nu_fission_global_std: missing'}
    assert 'nan_accepted' not in rec.checks['values']['values']
    with pytest.raises(Exception):
        k.open()
    capsys.readouterr()


def test_merged_kernel_with_a_nan_elsewhere_is_refused(world, capsys):
    """A merged kernel keeps the ordinary rules: a NaN in the global mean (or in a column
    std) beside the allowed std NaN is a refusal."""
    mg = Merge(world)
    assert mg.run() == 0, capsys.readouterr().err
    k = Kernel(mg.out)
    k.rewrite(lambda a: a.update(nu_fission_global_mean=np.array(math.nan)))
    rec = k.record()
    assert 'values' in rec.refusals, rec.to_dict()
    capsys.readouterr()


def test_merged_kernel_with_an_inf_global_std_is_refused(world, capsys):
    mg = Merge(world)
    assert mg.run() == 0, capsys.readouterr().err
    k = Kernel(mg.out)
    k.rewrite(lambda a: a.update(nu_fission_global_std=np.array(math.inf)))
    assert 'values' in k.record().refusals
    capsys.readouterr()


def test_merge_chain_rerun_seed_plus_one_refused(world, capsys):
    """V13: the merged kernel's rerun seed must be the seed + 10: 802 (with
    its spec agreeing) is refused; the merged kernel's rerun files are
    verified by sha256."""
    mg = Merge(world)
    assert mg.run() == 0
    k = Kernel(mg.out)
    spec = json.loads(Path(k.m()['merge']['rerun']['spec']['path']).read_text())
    spec['settings']['seed'] = 802
    p = world.tmp / 'rerun_spec_802.json'
    sha = write_json(p, spec)
    k.edit(lambda m: m['merge']['rerun'].update(seed=802, spec={'path': str(p), 'sha256': sha}))
    rec = k.record()
    assert rec.refusals == ['provenance_chain']
    assert 'is not the seed + 10' in detail(rec, 'provenance_chain')
    k2 = Kernel(mg.out)
    k2.edit(lambda m: m['merge']['rerun'].update(seed=811, spec={'path': str(p),
                                                                 'sha256': '0' * 64}))
    assert 'provenance_chain' in k2.record().refusals
    capsys.readouterr()


def test_merge_chain_rerun_of_another_build_refused(world, capsys):
    """The merged kernel's rerun must be of the kernel's build, its spec the
    rerun of the merged bins and its record a passing run record."""
    mg = Merge(world)
    assert mg.run() == 0
    k = Kernel(mg.out)
    good = k.m()
    k.edit(lambda m: m['merge']['rerun'].update(build_name='p7b2'))
    rec = k.record()
    assert rec.refusals == ['provenance_chain']
    assert 'rerun build differs' in detail(rec, 'provenance_chain')
    k.edit(lambda m: m.update(merge=good['merge']))
    k.edit(lambda m: m['merge'].update(bins=[5]))
    rec = k.record()
    assert 'provenance_chain' in rec.refusals
    assert 'not the rerun of the merged bins' in detail(rec, 'provenance_chain')
    k.edit(lambda m: m.update(merge=good['merge']))
    rr = json.loads(Path(good['merge']['rerun']['run_record']['path']).read_text())
    rr['error'] = 'boom'
    p = world.tmp / 'rerun_run_failed.json'
    sha = write_json(p, rr)
    k.edit(lambda m: m['merge']['rerun'].update(run_record={'path': str(p), 'sha256': sha}))
    rec = k.record()
    assert rec.refusals == ['provenance_chain']
    assert 'not a passing delayed-column run record' in detail(rec, 'provenance_chain')
    capsys.readouterr()


def test_merge_derived_needs_the_override(world, capsys):
    """V11/M23: without the merge record the merged born_histories are not
    share x histories: refused by derived_consistency."""
    mg = Merge(world)
    assert mg.run() == 0
    k = Kernel(mg.out)
    k.edit(lambda m: m.update(merge=None))
    rec = k.record()
    assert 'derived_consistency' in rec.refusals
    capsys.readouterr()


@pytest.mark.parametrize('what,kw,why', [
    ('seed + 1', {'rerun_seed': 802}, 'is not 801 + 10'),
    ('rerun of another seed', {'rerun_of': 802}, 'not a rerun of seed 801'),
    ('other bins', {'rerun_bins': (5,)}, "failing set"),
    ('other energies', {'rerun_kw': {'spec_edit': lambda s: s['source'].update(
        energy_sha256='0' * 64)}}, 'energies differ')])
def test_merge_refusals(world, capsys, what, kw, why):
    mg = Merge(world, **kw)
    assert mg.run() == 2, what
    assert why in capsys.readouterr().err, what
    assert not (mg.out / 'manifest.json').exists()


# ================================================================ 8. compare (DC6a)

class FakeDS:
    """A stand-in dataset for dc6a: load(name, mesh, which) from a dict."""

    def __init__(self, arrays, manifest, root, seed=None):
        self.arrays, self.manifest, self.root = arrays, manifest, Path(root)
        self.manifest_sha256 = hashlib.sha256(root.encode()).hexdigest()
        self.seed = seed

    def load(self, name, key=None, which='mean'):
        return self.arrays[(name, key, which)]


def fake_exports(n=4, R=5):
    """Five P3-like exports on 4 bins: born-type production with delayed
    types 1..6, birth fractions as the operator forms them (rows / sum_M).
    The delayed production into bin d carries q[d] (bin 2 so small that
    H_b < 200, bins 0 and 1 with H_b of 1e3, which 1e5 histories per replica
    would put below 200; bin 3 not fueled) and a replica factor (1 + 0.3 r),
    the production by delayed-born births (1 + 0.1 r): the replicas' ratios
    differ, so a mean of ratios is not the ratio of sums."""
    rng = np.random.default_rng(20261022)
    q = np.array([0.02, 0.012, 1e-3, 1.0])
    out = []
    for r in range(R):
        nu = np.zeros((7, n, n))
        nu[0] = 0.3 + 0.1 * rng.random((n, n))
        for t in range(1, 7):
            nu[t] = 1e-4 * (0.4 + 0.2 * rng.random((n, n))) * (1 + 0.1 * r)
        de = (nu[..., None] * 1e-3 * (1 + 0.5 * rng.random(N_FAM))[None, None, None, :]
              * q[None, :, None, None] * (1 + 0.3 * r))
        prompt = np.clip(nu - de.sum(axis=3), 0.0, None)
        rows = np.vstack([prompt.sum(axis=(0, 2))[None, :], de.sum(axis=(0, 2)).T])
        s = rows / rows.sum()
        arrays = {('bt_nu_fission', 'C2', 'mean'): nu, ('bt_delayed_nu_fission', 'C2', 'mean'): de,
                  ('bt_birth_fraction', 'C2', 'value'): s,
                  ('fueled_bins', 'C2', 'value'): np.array([1, 1, 1, 0], dtype=np.int8)}
        out.append(FakeDS(arrays, {'histories_active': 1e7}, f'/fake/p3/seed{r + 1}', r + 1))
    return out


def own_iv(r, q, se7, p7, se_e, p_e):
    """The inverse-variance mean of r_b (reported with the amendment, not
    preregistered): var(r_b) the delta-method variance of the ratio q_b =
    P_P7/P_eig, q^2 ((se_P7/P_P7)^2 + (se_eig/P_eig)^2), weights its
    inverse; (mean, se = (sum w)^-1/2) over the bins whose variance is
    finite and > 0, (None, None) when there is none (TASK-20261124-03 M6;
    until then None unless every variance was finite and > 0)."""
    with np.errstate(divide='ignore', invalid='ignore'):
        var = np.square(q) * (np.square(se7 / p7) + np.square(se_e / p_e))
    ok = np.isfinite(var) & (var > 0)
    if r.size == 0 or not bool(ok.any()):
        return None, None
    w = 1.0 / var[ok]
    return float(np.average(r[ok], weights=w)), float(1.0 / np.sqrt(w.sum()))


def own_dc6a(kernels, exports):
    """DC6a (3.6 as amended 2026-10-22, owner after the results: "Amend to
    per birth") by this module. N_r[b] the production by delayed-born births
    in b (born types 1..6 of bt_nu_fission, summed over dest). Two eigen
    denominators B_r[b]:

    - per birth (the primary): the delayed-born births in b per source
      neutron, sum_{t>=1} s_r[t, b] (in an eigenvalue run the source
      neutrons are the births, so the birth fraction is that number);
    - original (preregistered, kept as history): the delayed production
      INTO b, the sum over born type, born bin and family of
      bt_delayed_nu_fission[:, b] (= sum_M,r x the birth fractions).

    H_b = 1e7 sum_r sum_{t>=1} s_r[t, b]; per form P_eig = sum N / sum B, se
    the replica sd of N/B (ddof 1) over sqrt(R); P_P7 the mean over the
    kernels of column / share (one P_P7 for both forms); r_b, the signed
    median, the 95th percentile of |r_b|, the mean and the inverse-variance
    mean on the selected bins."""
    N = np.array([e.load('bt_nu_fission', 'C2')[1:].sum(axis=(0, 1)) for e in exports])
    S = np.array([e.load('bt_birth_fraction', 'C2', 'value')[1:].sum(axis=0) for e in exports])
    D = np.array([e.load('bt_delayed_nu_fission', 'C2').sum(axis=(0, 2, 3)) for e in exports])
    H = DC6_HIST * S.sum(axis=0)
    fu = exports[0].load('fueled_bins', 'C2', 'value') == 1
    sel = np.flatnonzero(fu & (H >= DC6_H_MIN))
    out = {'sel': sel, 'H': H, 'N': N, 'S': S, 'D': D, 'fu': fu}
    for name, B in (('per_birth', S), ('original', D)):
        with np.errstate(divide='ignore', invalid='ignore'):
            p_e = N.sum(axis=0) / B.sum(axis=0)
            se_e = (N / B).std(axis=0, ddof=1) / math.sqrt(len(exports))
        out[name] = {'p_eig': p_e, 'se_eig': se_e}
    if not kernels:
        return out
    cols, sds = [], []
    for k in kernels:
        s = k.load('source_share', 'C2', 'value')
        with np.errstate(divide='ignore', invalid='ignore'):
            cols.append(np.where(s > 0, k.load('column_nu_fission', 'C2') / s, np.nan))
            sds.append(np.where(s > 0, k.load('column_nu_fission', 'C2', 'std') / s, np.nan))
    p7 = np.mean(cols, axis=0)
    se7 = np.sqrt(np.sum(np.square(sds), axis=0)) / len(kernels)
    out.update(p7=p7, se7=se7)
    for name in ('per_birth', 'original'):
        f = out[name]
        q = p7[sel] / f['p_eig'][sel]
        r = q - 1.0
        iv, iv_se = own_iv(r, q, se7[sel], p7[sel], f['se_eig'][sel], f['p_eig'][sel])
        f.update(r=r, q=q, median=float(np.median(r)), p95=float(np.percentile(np.abs(r), 95)),
                 mean=float(np.mean(r)), iv=iv, iv_se=iv_se)
    return out


def fake_kernels(exports, deltas=((0.03, -0.02), (0.01, -0.04)),
                 shares=((0.25, 0.25, 0.5, 0.0), (0.3, 0.2, 0.5, 0.0)), rel_std=(0.01, 0.02)):
    """Two kernels whose per-birth column totals are the per-birth eigen
    columns of the stand-in exports times (1 + delta) in bins 0 and 1 (r_b
    of both signs), shares that differ between the kernels (so the mean of
    column / share is not mean column / mean share) and no source in bin
    3."""
    p_eig = own_dc6a([], exports)['per_birth']['p_eig']
    out = []
    for i, d in enumerate(deltas):
        share = np.array(shares[i])
        f = np.array([1 + d[0], 1 + d[1], 1.0, 0.0])
        col = share * np.nan_to_num(p_eig) * f
        arrays = {('source_share', 'C2', 'value'): share, ('column_nu_fission', 'C2', 'mean'): col,
                  ('column_nu_fission', 'C2', 'std'): rel_std[i] * col}
        out.append(FakeDS(arrays, {'settings': {'seed': 801 + i}, 'merge': None},
                          f'/fake/p7/seed{801 + i}'))
    return out


def _close(a, b, rel, abs_=0.0):
    return a is not None and b is not None and math.isclose(a, b, rel_tol=rel, abs_tol=abs_)


def test_dc6a_on_stand_in_datasets():
    """DC6a (3.6 as amended 2026-10-22): bins fueled with H_b >= 200 at 1e7
    histories per replica (M25: 1e5 selects none); the primary eigen column
    per delayed-born birth (B_r the birth fractions, A1/A2: sum_M x them
    differs here by the factor sum_M), a ratio of sums (M25/A8: the mean of
    the replicas' ratios differs here by more than 1e-3); the P7 column the
    mean over the kernels of column / source share on C2 (M26); r_b of both
    signs, the signed median and the 95th percentile of |r_b| (numpy
    linear), the mean and the inverse-variance mean with its se; per bin
    both ses (eigen: replica sd, ddof 1, over sqrt(5))."""
    ex = fake_exports()
    ks = fake_kernels(ex)
    rec = TM.dc6a(ks, ex)
    o = own_dc6a(ks, ex)
    f = o['per_birth']
    sel, r = o['sel'], f['r']
    assert sel.tolist() == [0, 1] and rec['n_bins'] == 2 and rec['n_fueled'] == 3
    assert [b['bin'] for b in rec['per_bin']] == [0, 1]
    H = o['H']
    assert H[2] < DC6_H_MIN <= min(H[0], H[1]) and 1e-2 * max(H[0], H[1]) < DC6_H_MIN
    for b, row in zip(sel, rec['per_bin']):
        assert math.isclose(row['P_eig'], f['p_eig'][b], rel_tol=1e-13)
        assert math.isclose(row['P_P7'], o['p7'][b], rel_tol=1e-15)
        assert math.isclose(row['se_eig'], f['se_eig'][b], rel_tol=1e-10)
        assert math.isclose(row['se_P7'], o['se7'][b], rel_tol=1e-15)
        assert math.isclose(row['H_b'], H[b], rel_tol=1e-14)
        assert math.isclose(row['r'], float(o['p7'][b] / f['p_eig'][b] - 1.0), rel_tol=1e-11)
    assert math.isclose(rec['median_r'], f['median'], rel_tol=1e-11)
    assert math.isclose(rec['p95_abs_r'], f['p95'], rel_tol=1e-11)
    assert math.isclose(rec['mean_r'], f['mean'], rel_tol=1e-11)
    assert _close(rec['inverse_variance_mean_r'], f['iv'], 1e-11)
    assert _close(rec['inverse_variance_se'], f['iv_se'], 1e-11)
    assert rec['denominator'] == TM.DC6A_PER_BIRTH and rec['inverse_variance'] == TM.DC6A_IV_NOTE
    assert rec['amendment']['primary'] == 'per birth' and rec['amendment']['kept'] == 'original'
    assert rec['amendment']['finding'] == 'REV-c36161c-01'
    sum_m = [e['sum_M'] for e in rec['exports']]
    own_m = [float(np.clip(e.load('bt_nu_fission', 'C2')
                           - e.load('bt_delayed_nu_fission', 'C2').sum(axis=3), 0.0, None).sum()
                   + e.load('bt_delayed_nu_fission', 'C2').sum()) for e in ex]
    assert all(math.isclose(a, b, rel_tol=1e-14) for a, b in zip(sum_m, own_m))
    # the stand-ins discriminate the mutants of the reading
    N, S = o['N'], o['S']
    assert np.all(np.abs((N / S).mean(axis=0)[:2] / f['p_eig'][:2] - 1.0) > 1e-3)      # A8
    assert np.all(np.abs(o['original']['p_eig'][:2] / f['p_eig'][:2] - 1.0) > 0.5)     # A1-A3
    pooled7 = (np.mean([k.load('column_nu_fission', 'C2') for k in ks], axis=0)[:2]
               / np.mean([k.load('source_share', 'C2', 'value') for k in ks], axis=0)[:2])
    assert np.all(np.abs(pooled7 / o['p7'][:2] - 1.0) > 5e-4)                            # A9
    assert r.min() < 0 < r.max()
    assert abs(float(np.median(np.abs(r))) - rec['median_r']) > 1e-3
    assert abs(float(np.percentile(r, 95)) - rec['p95_abs_r']) > 1e-3
    assert [k['seed'] for k in rec['kernels']] == [801, 802]
    assert [e['seed'] for e in rec['exports']] == [1, 2, 3, 4, 5]


def test_dc6a_original_block_on_stand_in_datasets():
    """The preregistered form beside the primary ('original'): B_r the
    delayed production into b (sum_M,r x the birth fractions, per replica:
    A5 pools sum_M, which the replicas' sum_M spread makes visible), its own
    replica se (A4: the per-birth ratios' se differs), the same P_P7, se_P7
    and bins as the primary (A9), r_b per bin and its statistics, the
    inverse-variance mean included."""
    ex = fake_exports()
    ks = fake_kernels(ex)
    rec = TM.dc6a(ks, ex)
    o = own_dc6a(ks, ex)
    g, sel = o['original'], o['sel']
    org = rec['original']
    assert org['denominator'] == TM.DC6A_ORIGINAL
    assert [row['bin'] for row in org['per_bin']] == sel.tolist()
    for b, row in zip(sel, org['per_bin']):
        assert math.isclose(row['P_eig'], g['p_eig'][b], rel_tol=1e-13)
        assert math.isclose(row['se_eig'], g['se_eig'][b], rel_tol=1e-10)
        assert math.isclose(row['r'], float(o['p7'][b] / g['p_eig'][b] - 1.0), rel_tol=1e-11)
    assert math.isclose(org['median_r'], g['median'], rel_tol=1e-11)
    assert math.isclose(org['p95_abs_r'], g['p95'], rel_tol=1e-11)
    assert math.isclose(org['mean_r'], g['mean'], rel_tol=1e-11)
    assert _close(org['inverse_variance_mean_r'], g['iv'], 1e-11)
    assert _close(org['inverse_variance_se'], g['iv_se'], 1e-11)
    # the stand-ins discriminate the mutants of the original block
    N, S = o['N'], o['S']
    sm = np.array([e['sum_M'] for e in rec['exports']])
    assert float(sm.max() / sm.min() - 1.0) > 1e-2
    pooled = N.sum(axis=0) / (sm.mean() * S.sum(axis=0))                               # A5
    assert np.all(np.abs(pooled[sel] / g['p_eig'][sel] - 1.0) > 1e-4)
    se_pb = o['per_birth']['se_eig']                                                    # A4
    assert np.all(np.abs(se_pb[sel] / g['se_eig'][sel] - 1.0) > 0.5)


def iv_variants(f, o):
    """The inverse-variance mutants (A6, A7) on the primary of own_dc6a:
    each differs from the right value by more than 1e-6 of its scale."""
    sel = o['sel']
    q, r = f['q'], f['r']
    rel2 = (o['se7'][sel] / o['p7'][sel]) ** 2 + (f['se_eig'][sel] / f['p_eig'][sel]) ** 2
    se_r = q * np.sqrt(rel2)
    w1 = 1.0 / se_r                                         # weights 1/se
    no_q = 1.0 / rel2                                       # se_r without the q factor
    p7_only = 1.0 / (q * o['se7'][sel] / o['p7'][sel]) ** 2  # se_r from se_P7 only
    allfu = np.flatnonzero(o['fu'])                          # every fueled bin
    qa = o['p7'][allfu] / f['p_eig'][allfu]
    va = qa ** 2 * ((o['se7'][allfu] / o['p7'][allfu]) ** 2
                    + (f['se_eig'][allfu] / f['p_eig'][allfu]) ** 2)
    return {'w=1/se': float((w1 * r).sum() / w1.sum()),
            'no q': float((no_q * r).sum() / no_q.sum()),
            'se_P7 only': float((p7_only * r).sum() / p7_only.sum()),
            'all fueled': float(((qa - 1.0) / va).sum() / (1.0 / va).sum()),
            'se 1/sum w': float(1.0 / (1.0 / se_r ** 2).sum())}


def test_dc6a_inverse_variance_mean_discriminates():
    """A6/A7 visible on the stand-ins: weights 1/se, se_r without the
    P_P7/P_eig factor, se_r from se_P7 only, the mean over every fueled bin
    (bin 2 has H_b < 200) and se = 1/sum w all differ from the record's
    inverse-variance mean (or its se) by more than 1e-3 of it."""
    ex = fake_exports()
    ks = fake_kernels(ex)
    rec = TM.dc6a(ks, ex)
    o = own_dc6a(ks, ex)
    f = o['per_birth']
    iv, se = rec['inverse_variance_mean_r'], rec['inverse_variance_se']
    assert iv is not None and se is not None and abs(iv) > 1e-3
    var = iv_variants(f, o)
    for k in ('w=1/se', 'no q', 'se_P7 only', 'all fueled'):
        assert abs(var[k] - iv) > 1e-3 * abs(iv), k
    assert abs(var['se 1/sum w'] - se) > 1e-3 * se


def test_dc6a_inverse_variance_over_bins_with_a_positive_se():
    """The inverse-variance mean is over the selected bins whose se_r is
    finite and > 0, None when there is none (TASK-20261124-03 M6; this test
    pinned "None unless every se_r is finite and > 0" before, retargeted):
    two identical replicas give se_eig = 0 exactly, so with kernel stds 0
    every se_r is 0 (None in both forms, every bin counted as dropped), with
    stds > 0 it is finite (nothing dropped, no key); a kernel column of 0 in
    selected bin 0 makes its se_r 0/0: that bin is dropped and counted, the
    mean is over the others. Median, percentile and mean are reported in
    every case."""
    one = fake_exports()[0]
    two = FakeDS(copy.deepcopy(one.arrays), dict(one.manifest), '/fake/p3/copy', 2)
    ex = [one, two]
    o = own_dc6a([], ex)
    assert o['sel'].size >= 1
    assert np.all(o['per_birth']['se_eig'][o['sel']] == 0.0)
    assert np.all(o['original']['se_eig'][o['sel']] == 0.0)
    rec = TM.dc6a(fake_kernels(ex, rel_std=(0.0, 0.0)), ex)
    for blk in (rec, rec['original']):
        assert blk['inverse_variance_mean_r'] is None and blk['inverse_variance_se'] is None
        assert blk['inverse_variance_bins_dropped'] == o['sel'].size
        assert blk['median_r'] is not None and math.isfinite(blk['mean_r'])
    ks = fake_kernels(ex)
    rec = TM.dc6a(ks, ex)
    o = own_dc6a(ks, ex)
    for blk, name in ((rec, 'per_birth'), (rec['original'], 'original')):
        assert _close(blk['inverse_variance_mean_r'], o[name]['iv'], 1e-11)
        assert _close(blk['inverse_variance_se'], o[name]['iv_se'], 1e-11)
        assert 'inverse_variance_bins_dropped' not in blk
    ks = fake_kernels(ex)
    ks[0].arrays[('column_nu_fission', 'C2', 'mean')][0] = 0.0
    ks[0].arrays[('column_nu_fission', 'C2', 'std')][0] = 0.0
    ks[1].arrays[('column_nu_fission', 'C2', 'mean')][0] = 0.0
    ks[1].arrays[('column_nu_fission', 'C2', 'std')][0] = 0.0
    rec = TM.dc6a(ks, ex)
    o = own_dc6a(ks, ex)
    assert rec['per_bin'][0]['r'] == -1.0 and 0 in o['sel'].tolist() and o['sel'].size >= 2
    for blk, name in ((rec, 'per_birth'), (rec['original'], 'original')):
        assert blk['inverse_variance_bins_dropped'] == 1
        assert o[name]['iv'] is not None
        assert _close(blk['inverse_variance_mean_r'], o[name]['iv'], 1e-11)
        assert _close(blk['inverse_variance_se'], o[name]['iv_se'], 1e-11)


def test_dc6a_sum_m_clips_a_negative_prompt_part():
    """sum_M as the operator forms it clips the prompt part nu - delayed at
    0 per element: one export with delayed production above nu in the
    unfueled bin 3 (birth fractions re-formed with the clip) records the
    clipped sum_M, and the original block's eigen column is the delayed
    production into b; the unclipped sum differs here by more than 1 %
    (on the P3 exports of record no element is negative, so only this
    stand-in sees the clip)."""
    ex = fake_exports()
    e = ex[0]
    nu = e.arrays[('bt_nu_fission', 'C2', 'mean')]
    de = e.arrays[('bt_delayed_nu_fission', 'C2', 'mean')]
    de[0, 3, 3, 0] = 3.0 * nu[0, 3, 3]
    prompt = np.clip(nu - de.sum(axis=3), 0.0, None)
    rows = np.vstack([prompt.sum(axis=(0, 2))[None, :], de.sum(axis=(0, 2)).T])
    e.arrays[('bt_birth_fraction', 'C2', 'value')] = rows / rows.sum()
    ks = fake_kernels(ex)
    rec = TM.dc6a(ks, ex)
    o = own_dc6a(ks, ex)
    clipped = float(np.where(nu > de.sum(axis=3), nu - de.sum(axis=3), 0.0).sum() + de.sum())
    raw = float((nu - de.sum(axis=3)).sum() + de.sum())
    assert abs(raw / clipped - 1.0) > 1e-2
    assert math.isclose(rec['exports'][0]['sum_M'], clipped, rel_tol=1e-14)
    assert o['sel'].tolist() == [0, 1]
    for b, row in zip(o['sel'], rec['original']['per_bin']):
        assert math.isclose(row['P_eig'], o['original']['p_eig'][b], rel_tol=1e-13)
        assert math.isclose(row['se_eig'], o['original']['se_eig'][b], rel_tol=1e-10)
    for b, row in zip(o['sel'], rec['per_bin']):
        assert math.isclose(row['P_eig'], o['per_birth']['p_eig'][b], rel_tol=1e-13)


def test_dc6a_refuses_exports_of_another_budget():
    ex = fake_exports()
    ks = fake_kernels(ex)
    ex[2].manifest['histories_active'] = 1e5
    with pytest.raises(ValueError, match='histories_active'):
        TM.dc6a(ks, ex)


PREV_200, NEXT_200 = math.nextafter(DC6_H_MIN, 0.0), math.nextafter(DC6_H_MIN, math.inf)


def _h_of(s, hist):
    """H_b = hist x S rounded once to a double (S the exact sum of the
    birth fractions), by exact rationals."""
    return float(Fraction(hist) * Fraction(s))


def _sum_for(target, hist):
    """The double S with hist x S rounding to the target H_b, or None when
    no double does (H_b is monotonic in S: walk S one ulp at a time)."""
    s = target / hist
    while _h_of(s, hist) > target:
        s = math.nextafter(s, 0.0)
    while _h_of(s, hist) < target:
        s = math.nextafter(s, math.inf)
    return s if _h_of(s, hist) == target else None


def _split_exact(s, parts, rng):
    """s as `parts` positive doubles, integer multiples of one power of 2
    (s = M 2^q, M < 2^53): every partial sum is such a multiple below s, so
    any order of summation returns s bitwise."""
    m, e = math.frexp(s)
    M, q = int(m * 2 ** 53), e - 53
    w = 0.5 + rng.random(parts)
    c = [int(M * wi / w.sum()) for wi in w[:-1]]
    c.append(M - sum(c))
    assert min(c) > 0 and sum(c) == M
    return [math.ldexp(ci, q) for ci in c]


def boundary_exports(targets, fueled, hist, R=2):
    """R stand-in exports at `hist` histories per replica whose bins have
    H_b = hist x sum_r sum_{t=1..6} s_r[t, b] equal to the targets bitwise:
    each bin's sum S_b split exactly over the replicas and the six delayed
    types (the prompt row 0.9, not counted); production arbitrary and > 0.
    The birth fractions are set directly, not formed from the production:
    only the selection is pinned here."""
    rng = np.random.default_rng(20261023)
    n = len(targets)
    S = [_sum_for(t, hist) for t in targets]
    assert None not in S
    parts = np.array([_split_exact(sb, R * N_FAM, rng) for sb in S]).reshape(n, R, N_FAM)
    out = []
    for r in range(R):
        s = np.vstack([np.full((1, n), 0.9), parts[:, r, :].T])                # (i, d)
        nu = 0.3 + 0.1 * rng.random((7, n, n))
        de = nu[..., None] * 1e-3 * (1.0 + rng.random(N_FAM))[None, None, None, :]
        arrays = {('bt_nu_fission', 'C2', 'mean'): nu, ('bt_delayed_nu_fission', 'C2', 'mean'): de,
                  ('bt_birth_fraction', 'C2', 'value'): s,
                  ('fueled_bins', 'C2', 'value'): np.array(fueled, dtype=np.int8)}
        out.append(FakeDS(arrays, {'histories_active': hist}, f'/fake/p3h/seed{r + 1}', r + 1))
    own = [_h_of(math.fsum(float(e.load('bt_birth_fraction', 'C2', 'value')[1:, b].sum())
                           for e in out), hist) for b in range(n)]
    assert own == list(targets)
    return out


def boundary_kernels(n):
    out = []
    for i in range(2):
        share = np.full(n, 1.0 / n)
        col = share * (1.0 + 0.01 * (i + 1) * np.arange(1, n + 1))
        arrays = {('source_share', 'C2', 'value'): share, ('column_nu_fission', 'C2', 'mean'): col,
                  ('column_nu_fission', 'C2', 'std'): 0.01 * col}
        out.append(FakeDS(arrays, {'settings': {'seed': 801 + i}, 'merge': None},
                          f'/fake/p7h/seed{801 + i}'))
    return out


def test_dc6a_h_min_boundary_at_the_budget_of_record():
    """DC6a's cut H_b >= 200 at 1e7 histories per replica (U8), at the
    doubles nearest 200 that H_b can take (REV-92e7fff-01): 199.5 and the
    double below 200 are excluded, the double above 200, 200.5 and 1e3
    included; the unfueled bin at 1e3 is excluded. H_b = 1e7 x S never
    equals 200.0: the neighbouring sums S = 2e-5 and the double below it
    give the doubles either side of 200, so at this budget '>' and '>='
    select alike (the inclusive rule: next test). Kills a threshold of 201
    (constant or literal), 199.5, 200 (1 - 1e-15), a rounded H_b, the mean
    over the replicas in place of the sum, H_b from types 2..6 only, and a
    cut without the fueled mask."""
    s_hi = _sum_for(NEXT_200, DC6_HIST)
    assert s_hi == 2e-5 and _h_of(math.nextafter(s_hi, 0.0), DC6_HIST) == PREV_200
    assert _sum_for(DC6_H_MIN, DC6_HIST) is None
    targets = [199.5, PREV_200, NEXT_200, 200.5, 1e3, 1e3]
    fueled = [1, 1, 1, 1, 1, 0]
    ex = boundary_exports(targets, fueled, DC6_HIST)
    rec = TM.dc6a(boundary_kernels(len(targets)), ex)
    assert rec['H_min'] == DC6_H_MIN and rec['n_fueled'] == 5
    assert [row['bin'] for row in rec['per_bin']] == [2, 3, 4] and rec['n_bins'] == 3
    assert [row['H_b'] for row in rec['per_bin']] == [NEXT_200, 200.5, 1e3]
    assert own_dc6a([], ex)['sel'].tolist() == [2, 3, 4]
    assert all(math.isfinite(row['r']) for row in rec['per_bin'])


def test_dc6a_h_min_is_inclusive(monkeypatch):
    """The cut is inclusive (U8, 3.6: H_b >= 200), pinned at a budget where
    H_b = 200.0 is a value of 1e6 x S (the budget constant replaced, the
    exports declaring it): the bin at exactly 200 is selected with 200.5
    and the double above 200; 199.5 and the double below 200 are not.
    Kills '>' (Y2) and a threshold of 201."""
    hist = 1e6
    monkeypatch.setattr(TM, 'DC6_HIST_PER_REPLICA', hist)
    targets = [199.5, PREV_200, DC6_H_MIN, NEXT_200, 200.5, 1e3]
    fueled = [1, 1, 1, 1, 1, 0]
    ex = boundary_exports(targets, fueled, hist)
    rec = TM.dc6a(boundary_kernels(len(targets)), ex)
    assert [row['bin'] for row in rec['per_bin']] == [2, 3, 4] and rec['n_bins'] == 3
    assert [row['H_b'] for row in rec['per_bin']] == [DC6_H_MIN, NEXT_200, 200.5]


def test_compare_cli_on_stand_in_datasets(tmp_path, monkeypatch, capsys):
    """compare through the CLI on the stand-ins (open_artifact replaced by
    a map of paths to them): dc6a.json is TM.dc6a's record plus the kind,
    task and phase, the manifest holds its sha256, and the printed summary
    gives the primary's count and statistics with the original's beside
    them (exit 0)."""
    ex = fake_exports()
    ks = fake_kernels(ex)
    for k in ks:
        k.key = (TM.PHASE_P7, TM.KIND_DC_EXPORT, TM.ARTIFACT_SCHEMA_VERSION)
    for e in ex:
        e.key = ('TFM-MSRE P2', TM.KIND_EIGEN_EXPORT, TM.ARTIFACT_SCHEMA_VERSION)
    by_path = {str(d.root): d for d in ks + ex}
    monkeypatch.setattr(tfm, 'open_artifact', lambda p: by_path[str(p)])
    out = tmp_path / 'cmp'
    argv = ['delayed-columns', 'compare', '--kernels', *(str(k.root) for k in ks),
            '--exports', *(str(e.root) for e in ex), '--out-dir', str(out)]
    assert TM.main(argv) == 0
    summary = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    rec = json.loads((out / TM.DC6_JSON).read_text())
    man = json.loads((out / 'manifest.json').read_text())
    assert man['files_sha256'] == {TM.DC6_JSON: sha256(out / TM.DC6_JSON)}
    assert man['kind'] == TM.KIND_DC_COMPARE + ' manifest' and man['phase'] == TM.PHASE_P7
    assert (rec['kind'], rec['task'], rec['phase']) == (TM.KIND_DC_COMPARE, TASK, TM.PHASE_P7)
    own = TM.dc6a(ks, ex)
    for key in ('n_bins', 'median_r', 'p95_abs_r', 'mean_r', 'inverse_variance_mean_r',
                'inverse_variance_se', 'per_bin', 'original', 'denominator', 'amendment'):
        assert rec[key] == own[key], key
    keys = ('median_r', 'p95_abs_r', 'mean_r', 'inverse_variance_mean_r', 'inverse_variance_se')
    assert summary == dict({k: own[k] for k in ('n_bins',) + keys},
                           original={k: own['original'][k] for k in keys})
    assert TM.main(argv) == 2                                   # append-only


def test_compare_cli_on_synthetic_kernels(world, tmp_path, capsys):
    """compare: a P2-producer check of the exports (another producer exit
    2); dc6a.json + manifest (exit 0) on a stand-in export through
    open_artifact."""
    _, k = exported(world)
    out = tmp_path / 'cmp'
    assert TM.main(['delayed-columns', 'compare', '--kernels', str(k.root), '--exports',
                    str(k.root), '--out-dir', str(out)]) == 2
    assert 'is not the MSRE eigenvalue export' in capsys.readouterr().err


# ================================================================ 9. CLI help

def test_delayed_columns_help(capsys):
    for sub in ('banks', 'generate', 'run', 'export', 'merge', 'compare'):
        with pytest.raises(SystemExit) as exc:
            TM.main(['delayed-columns', sub, '--help'])
        assert exc.value.code == 0
        out = capsys.readouterr().out
        assert 'usage' in out
    with pytest.raises(SystemExit) as exc:
        TM.main(['delayed-columns', '--help'])
    assert exc.value.code == 0
    assert '{banks,generate,run,export,merge,compare}' in capsys.readouterr().out


# ================================================================ 10. real data (00runs)

RUNS_ENV = 'MSRNOISE_MSRE_P7A_RUNS'


def _runs_root():
    env = os.environ.get(RUNS_ENV)
    for p in ([Path(env)] if env else []) + [ROOT / '00runs']:
        if readable_dir(p / 'msre-p7a-r1-exports'):
            return p
    return None


RUNS = _runs_root()
needs_records = pytest.mark.skipif(RUNS is None, reason='the P7a records of record '
                                   '(00runs/msre-p7a-r1-*) are absent')
KERNELS = ('msre-p7a-r1-exports/seed801', 'msre-p7a-r1-exports/seed802',
           'msre-p7a-smoke-r1-exports/smoke899')
OWL = 'tfm_msre/2026-10-22/p7a-r1'
VOLUME_REC = 'tfm_msre/2026-10-14/p1-r2/volumes'


def _rp(rel) -> Path:
    return RUNS / rel


def _need(*rels):
    for rel in rels:
        if not (readable_file(_rp(rel)) or readable_dir(_rp(rel))):
            pytest.skip(f'{rel} is absent')


def _real_volumes():
    _need(f'{VOLUME_REC}/volumes.npz', f'{VOLUME_REC}/volume_record.json')
    assert sha256(_rp(f'{VOLUME_REC}/volume_record.json')).startswith('42bc9860')
    assert sha256(_rp(f'{VOLUME_REC}/volumes.npz')).startswith('ace9bbc0')
    return load_npz(_rp(f'{VOLUME_REC}/volumes.npz'))


def real_terms(z, bins=None) -> list:
    """The source table of record by this module (3.2) from the P1 record."""
    r = [float(x) for x in z['C2_r_edges']]
    zz = [float(x) for x in z['C2_z_edges']]
    nr = len(r) - 1
    V11, V32, Vb = z['C2_V11'], z['C2_V32'], z['C2_bin_volume']
    Veq = V11 + PHI_32 * V32
    fu = [d for d in range(V11.size) if Veq[d] > TAU * Vb[d]]
    bins = fu if bins is None else bins
    w = 1.0 / len(bins)
    out = []
    for b in bins:
        ir, iz = b % nr, b // nr
        if V32[b] > 0:
            parts = [(11, V11[b], w * V11[b] / Veq[b]),
                     (32, V32[b], w * (PHI_32 * V32[b]) / Veq[b])]
        else:
            parts = [(11, V11[b], w)]
        for mat, vm, s in parts:
            out.append({'bin': b, 'material': mat, 'r_lo': r[ir], 'r_hi': r[ir + 1],
                        'z_lo': zz[iz], 'z_hi': zz[iz + 1], 'strength': float(s),
                        'f': float(vm / Vb[b])})
    return out


@needs_records
def test_real_volume_record_facts():
    """U3: 298 fueled C2 bins (V_salt_eq and V11 masks equal), the 40 basket
    bins all fueled, V_salt_eq = V11 + phi_32 V32 bitwise, C1's 84 fueled
    bins the parents of the 298."""
    z = _real_volumes()
    V11, V32, Veq, Vb = z['C2_V11'], z['C2_V32'], z['C2_V_salt_eq'], z['C2_bin_volume']
    assert np.array_equal(Veq, V11 + PHI_32 * V32)
    fu = Veq > TAU * Vb
    assert np.array_equal(fu, V11 > TAU * Vb) and int(fu.sum()) == N_SOURCE_REAL
    assert int(np.sum(V32 > 0)) == N_BASKET_REAL and bool(np.all(fu[V32 > 0]))
    r2, z2 = list(z['C2_r_edges']), list(z['C2_z_edges'])
    r1, z1 = list(z['C1_r_edges']), list(z['C1_z_edges'])
    ir = np.searchsorted(r1, r2[:-1], side='right') - 1
    iz = np.searchsorted(z1, z2[:-1], side='right') - 1
    nm = (ir[None, :] + (len(r1) - 1) * iz[:, None]).ravel()
    parents = sorted(set(nm[np.flatnonzero(fu)].tolist()))
    fu1 = z['C1_V11'] > TAU * z['C1_bin_volume']
    assert parents == np.flatnonzero(fu1).tolist() and len(parents) == N_C1_SOURCE_REAL
    assert math.isclose(math.fsum(V11[fu]), 1293535.7, rel_tol=1e-7)


def _real_bank():
    _need('msre-p7a-r1-banks/bank_energies.json', 'msre-p7a-r1-banks/bank_energies.npz')
    return (json.loads(_rp('msre-p7a-r1-banks/bank_energies.json').read_text()),
            load_npz(_rp('msre-p7a-r1-banks/bank_energies.npz')))


@needs_records
def test_real_bank_record_bk1_bk3():
    """BK1-BK3 of record: the five banks by the pins of owl's P3 run records
    (statepoints_sha256 of statepoint.150.h5) and of the P3 SHA256SUMS
    (sha256 9d5d2ba7..., lines 179-219), 1e5 sites each, source_present and
    the opt-in 1; the pooled arrays are the per-seed arrays in seed order,
    family 1..6 counts and weights 1 as recorded; 3392 >= 2000; of record
    on the cluster."""
    rec, z = _real_bank()
    assert (rec['kind'], rec['phase'], rec['of_record'], rec['site']) == (
        BANK_KIND, 'TFM-MSRE P7', True, 'necluster')
    assert rec['site_label'].startswith('necluster worker ')
    _need('msre-p3-r1-meta/checks/SHA256SUMS')
    sums_path = _rp('msre-p3-r1-meta/checks/SHA256SUMS')
    assert sha256(sums_path).startswith(P3_SUMS_SHA)
    lines = sums_path.read_text().splitlines()
    for s, ln in zip(range(1, 6), P3_SUMS_LINES):
        sha, path = lines[ln - 1].split()
        assert path == f'runs/seed{s}/statepoint.150.h5'
        info = json.loads(_rp(f'msre-p3-r1-runs/seed{s}/run_info.json').read_text())
        assert info['statepoints_sha256']['statepoint.150.h5'] == sha
        assert rec['statepoints_sha256'][str(s)] == sha == TM.P3_STATEPOINT_SHA256[s]
        assert sha.startswith(P3_PIN_PREFIX[s])
    E, W, G = [], [], []
    for ps in rec['per_seed']:
        s = ps['seed']
        assert ps['sha256'] == ps['pin'] == rec['statepoints_sha256'][str(s)]
        assert (ps['sites'], ps['source_present'], ps['secondary_birth_inheritance']) == (
            P3_SITES, 1, 1)
        e, w, g = z[f'E_seed{s}'], z[f'wgt_seed{s}'], z[f'delayed_group_seed{s}']
        assert e.size == w.size == g.size == ps['delayed_born_sites']
        assert ps['by_family'] == {str(f): int(np.sum(g == f)) for f in range(1, 7)}
        assert int(np.min(g)) >= 1 and int(np.max(g)) <= 6
        assert np.all(w == 1.0) and np.all(np.isfinite(e)) and np.all(e > 0)
        E.append(e)
        W.append(w)
        G.append(g)
    assert [ps['seed'] for ps in rec['per_seed']] == [1, 2, 3, 4, 5]
    assert np.array_equal(z['E'], np.concatenate(E)) and np.array_equal(z['wgt'],
                                                                         np.concatenate(W))
    assert np.array_equal(z['delayed_group'], np.concatenate(G))
    n = int(z['E'].size)
    assert n == rec['pooled']['delayed_born_sites'] == rec['BK3']['pooled_delayed_born_sites']
    assert n == 3392 and n >= BK3_MIN and rec['BK3']['pass'] is True
    assert rec['pooled']['energy_sha256'] == own_sha_array(z['E'])
    assert rec['pooled']['weight_sha256'] == own_sha_array(z['wgt'])
    assert rec['bank_npz']['sha256'] == sha256(_rp('msre-p7a-r1-banks/bank_energies.npz'))
    # U7's planning value, not a criterion: about 3260 expected
    assert abs(n - 3260) < 0.1 * 3260


def _parse_real_settings(path: Path):
    """Read the 47 MB settings.xml once per call (ElementTree)."""
    return parse_settings(path)


@needs_records
def test_real_sc1_sc2_from_the_generated_settings():
    """SC1 of record (generated/seed801/settings.xml, this module's XML
    reading): exactly the 338 terms of the source table derived here from
    the P1 volume record (bins by edges of c2_edges' doubles, materials,
    strengths equal to this module's arithmetic, summing to 1 within 1e-13,
    the 40 basket splits within 1e-14), source_rejection_fraction 1e-5, the
    Discrete energies the bank's pooled E and p = w / sum w bitwise, the
    settings; SC2 by hand (planner 26.38 and 0.0394); seed802 and the smoke
    differ from it only in their seed and budget lines."""
    z = _real_volumes()
    _need(f'{OWL}/generated/seed801/settings.xml', f'{OWL}/generated/seed801/msre_dc_spec.json')
    _, bz = _real_bank()
    terms = real_terms(z)
    assert len(terms) == 338 and len({t['bin'] for t in terms}) == N_SOURCE_REAL
    path = _rp(f'{OWL}/generated/seed801/settings.xml')
    root, srcs = _parse_real_settings(path)
    r_edges, z_edges = TM.c2_edges()
    assert r_edges == [float(x) for x in z['C2_r_edges']]
    assert z_edges == [float(x) for x in z['C2_z_edges']]
    p = bz['wgt'] / bz['wgt'].sum()
    assert len(srcs) == 338
    nr = len(r_edges) - 1
    for s, t in zip(srcs, terms):
        ir, iz = r_edges.index(s['r'][1][0]), z_edges.index(s['z'][1][0])
        assert ir + nr * iz == t['bin']
        assert s['r'][1].tolist() == [t['r_lo'], t['r_hi'], 1.0]
        assert s['z'][1].tolist() == [t['z_lo'], t['z_hi']]
        assert s['phi'][1].tolist() == [0.0, TWO_PI] and s['origin'].tolist() == [0.0, 0.0, 0.0]
        assert s['domain_ids'].tolist() == [float(t['material'])]
        assert (s['domain_type'], s['rejection_strategy'], s['angle'], s['energy_type']) == (
            'material', 'resample', 'isotropic', 'discrete')
        assert abs(s['strength'] / t['strength'] - 1.0) <= 2.3e-16
        assert np.array_equal(s['E'], bz['E']) and np.array_equal(s['p'], p)
    st = np.array([s['strength'] for s in srcs])
    assert abs(math.fsum(st) - 1.0) <= SC1_SUM
    split = []
    for b in sorted({t['bin'] for t in terms if t['material'] == 32}):
        s11, s32 = (s['strength'] for s, t in zip(srcs, terms) if t['bin'] == b)
        split.append(abs((s11 / s32) / (z['C2_V11'][b] / (PHI_32 * z['C2_V32'][b])) - 1.0))
    assert len(split) == N_BASKET_REAL and max(split) <= SC1_SPLIT
    got = {t: root.findtext(t) for t in ('run_mode', 'particles', 'batches', 'seed',
                                         'create_fission_neutrons', 'inactive',
                                         'secondary_birth_inheritance')}
    assert got == {'run_mode': 'fixed source', 'particles': '100000', 'batches': '100',
                   'seed': '801', 'create_fission_neutrons': 'false', 'inactive': None,
                   'secondary_birth_inheritance': 'true'}
    assert float(root.findtext('source_rejection_fraction')) == SRF
    # SC2 by hand
    tot = math.fsum(t['strength'] for t in terms)
    et = math.fsum((t['strength'] / tot) / t['f'] for t in terms)
    ar = 1.0 / (et - 1.0)
    assert round(et, 2) == 26.38 and round(ar, 4) == 0.0394
    spec = json.loads(_rp(f'{OWL}/generated/seed801/msre_dc_spec.json').read_text())
    assert math.isclose(spec['SC2']['expected_trials_per_sample'], et, rel_tol=1e-13)
    assert math.isclose(spec['SC2']['accepted_over_rejected'], ar, rel_tol=1e-12)
    assert spec['SC2']['largest_expected_trials']['bin'] == 6
    assert spec['SC1']['pass'] is True
    assert spec['source']['table_sha256'] == own_table_sha(spec['source']['terms'])
    assert [(t['bin'], t['material']) for t in spec['source']['terms']] == [
        (t['bin'], t['material']) for t in terms]
    # seed802 and the smoke: the same file but for the seed and budget lines
    base = path.read_text().splitlines()
    for other, diffs in (('seed802', {'<seed>802</seed>'}),
                         ('smoke899', {'<seed>899</seed>', '<particles>10000</particles>',
                                       '<batches>10</batches>'})):
        _need(f'{OWL}/generated/{other}/settings.xml')
        lines = _rp(f'{OWL}/generated/{other}/settings.xml').read_text().splitlines()
        assert len(lines) == len(base)
        changed = {b.strip() for a, b in zip(base, lines) if a != b}
        assert changed == diffs, other


def _real_kernel(rel):
    _need(f'{rel}/manifest.json', f'{rel}/{DC_NPZ}')
    return json.loads(_rp(f'{rel}/manifest.json').read_text()), np.load(_rp(f'{rel}/{DC_NPZ}'))


def _real_nesting(m):
    c2, c1 = m['meshes']['C2'], m['meshes']['C1']
    ir = np.searchsorted(c1['r_edges'], c2['r_edges'][:-1], side='right') - 1
    iz = np.searchsorted(c1['z_edges'], c2['z_edges'][:-1], side='right') - 1
    return (ir[None, :] + c1['nr'] * iz[:, None]).ravel(), c1['n_bins']


@needs_records
@pytest.mark.parametrize('rel', KERNELS)
def test_real_dc1_to_dc4(rel):
    """DC1-DC4 of each kernel of record by this module's numpy: the born
    support (every born-indexed array) is the 298 C2 and 84 C1 source bins;
    DC2: the global, the column totals per born bin, moment 0 per element,
    every array of C2 aggregated over C1 (abs-max), each <= 1e-12; DC3 on
    C2 per seed <= 3 % (record of record: 2.37 % and 2.36 %); DC4: moments
    >= 0, M1 = M2 = 0 where M0 = 0, M1^2 <= M0 M2 (1 + 1e-10)."""
    m, z = _real_kernel(rel)
    nm, n1 = _real_nesting(m)
    terms = m['source']['terms']
    src2 = sorted({t['bin'] for t in terms})
    src = {'C2': src2, 'C1': sorted(set(nm[src2].tolist()))}
    assert len(src['C2']) == N_SOURCE_REAL and len(src['C1']) == N_C1_SOURCE_REAL
    worst = {'global': 0.0, 'column': 0.0, 'm0': 0.0, 'nest': 0.0, 'cs': 0.0}
    for k in ('C2', 'C1'):
        n = m['meshes'][k]['n_bins']
        sup = np.zeros(n, dtype=bool)
        for stem, ax in STEM_AXES.items():
            a = np.moveaxis(z[f'{k}_{stem}_mean'], ax.index('b'), -1)
            sup |= np.any(a.reshape(-1, n) != 0, axis=0)
        assert np.flatnonzero(sup).tolist() == src[k], k
        assert np.all(z[f'{k}_fueled_bins'][src[k]] == 1)
        nu = z[f'{k}_nu_fission_mean']
        glob = float(z['nu_fission_global_mean'])
        worst['global'] = max(worst['global'], abs(math.fsum(nu.ravel()) - glob) / glob)
        col = z[f'{k}_column_nu_fission_mean']
        s = nu.sum(axis=0)
        nzc = col != 0
        assert not np.any(~nzc & (s != 0))
        worst['column'] = max(worst['column'], float(np.max(np.abs(s[nzc] - col[nzc])
                                                            / np.abs(col[nzc]))))
        for mom, plain in MOMENT_OF:
            mm = z[f'{k}_{mom}_mean']
            pl = z[f'{k}_{plain}_mean']
            nz = pl != 0
            assert not np.any(~nz & (mm[0] != 0)), (k, mom)
            worst['m0'] = max(worst['m0'], float(np.max(np.abs(mm[0][nz] - pl[nz])
                                                         / np.abs(pl[nz]))))
            m0, m1, m2 = mm
            assert min(m0.min(), m1.min(), m2.min()) >= 0.0, (k, mom)
            assert not np.any((m0 == 0) & ((m1 != 0) | (m2 != 0))), (k, mom)
            pos = m0 * m2 > 0
            ratio = m1[pos] ** 2 / (m0[pos] * m2[pos])
            worst['cs'] = max(worst['cs'], float(ratio.max()))
            assert not np.any(m1 * m1 > m0 * m2 * (1.0 + DC4_RTOL)), (k, mom)
    for stem, ax in STEM_AXES.items():
        axes = [i for i, c in enumerate(ax) if c in 'db']
        agg = V._aggregate(z[f'C2_{stem}_mean'], axes, nm, n1)
        c1 = z[f'C1_{stem}_mean']
        worst['nest'] = max(worst['nest'], float(np.max(np.abs(agg - c1)) / np.max(np.abs(c1))))
    # records of record: global <= 4.6e-15, column totals 2.5e-15, moment 0 3.4e-16,
    # nesting 2.0e-15 (200 x below 1e-12); M1^2 / (M0 M2) - 1 <= 1.1e-15 (5 ulp at
    # the about 2e4 elements of one scoring event, 1e5 x below 1e-10)
    for key in ('global', 'column', 'm0', 'nest'):
        assert worst[key] <= DC2_RTOL, (key, worst[key])
    assert worst['cs'] <= 1.0 + DC4_RTOL
    col, sd = z['C2_column_nu_fission_mean'], z['C2_column_nu_fission_std']
    rse = sd[src2] / col[src2]
    if 'smoke' not in rel:
        assert float(rse.max()) <= DC3_MAX
        assert float(rse.max()) <= 0.025          # record of record: 2.37 % / 2.36 %
        assert m['dc_checks']['failing_set_F'] == []
        assert math.isclose(m['dc_checks']['DC3']['C2']['max_rel_se'], float(rse.max()),
                            rel_tol=1e-14)
    assert m['dc_checks']['pass']['DC1'] and m['dc_checks']['pass']['DC2']
    assert m['dc_checks']['pass']['DC4']


@needs_records
@pytest.mark.parametrize('rel', KERNELS)
def test_real_kernel_of_record_fields(rel):
    """The kernels of record: producer, the cluster build (Z1) at workers
    by index only, the opt-in, the source table (338 terms on 298 bins, its
    canonical sha256, 1e-5), the bank record's sha256 and 3392 energies, the
    budget (1e5 x 100 seeds 801/802 of record; the smoke 1e4 x 10 not of
    record), source shares and histories by hand."""
    m, z = _real_kernel(rel)
    rec, _ = _real_bank()
    assert (m['phase'], m['kind'], m['artifact_schema_version']) == PRODUCER
    assert m['build_name'] == 'necluster' and m['build_record'] is None
    b = m['openmc_run_binary']
    assert (b['sha256'], b['libopenmc']['sha256'], b['commit_hash_printed']) == tuple(NB.values())
    assert m['cross_sections']['sha256'] == XS
    assert m['run_site'] == 'necluster' and m['run_site_label'] in ('necluster worker 0',
                                                                    'necluster worker 1')
    assert m['statepoint_opt_in_attribute'] == {'dtype': 'int8', 'on': True, 'value': 1}
    src = m['source']
    assert src['n_terms'] == 338 and src['n_bins'] == N_SOURCE_REAL
    assert src['source_rejection_fraction'] == SRF and src['mesh'] == 'C2'
    assert src['table_sha256'] == own_table_sha(src['terms'])
    assert m['banks']['sha256'] == sha256(_rp('msre-p7a-r1-banks/bank_energies.json'))
    assert m['banks']['n_sites'] == src['n_energies'] == 3392
    assert m['banks']['energy_sha256'] == rec['pooled']['energy_sha256'] == src['energy_sha256']
    assert m['settings']['create_fission_neutrons'] is False
    smoke = 'smoke' in rel
    seed = m['settings']['seed']
    assert seed == (SMOKE_SEED if smoke else int(rel[-3:]))
    want_budget = SMOKE if smoke else PROD
    assert (m['budget']['n_particles'], m['budget']['n_batches']) == (want_budget['particles'],
                                                                      want_budget['batches'])
    assert m['of_record'] is (not smoke) and m['merge'] is None
    share = np.zeros(z['C2_source_share'].size)
    for t in src['terms']:
        share[t['bin']] += t['strength']
    share /= share.sum()
    assert float(np.max(np.abs(z['C2_source_share'] - share))) <= 1e-16
    nm, n1 = _real_nesting(m)
    assert float(np.max(np.abs(z['C1_source_share'] - P2T.aggregate(share, [0], nm, n1)))) \
        <= 1e-15
    hist = want_budget['particles'] * want_budget['batches']
    assert m['histories'] == hist
    assert float(np.max(np.abs(z['C2_born_histories'] - share * hist))) <= 1e-9
    assert np.all(z['C2_source_share'][sorted({t['bin'] for t in src['terms']})] > 0)


def _relinked(tmp: Path, rel: str, run_rel: str) -> Path:
    """A copy of a kernel's manifest whose chain points at the owl copies of
    its run files; the npz linked."""
    m = json.loads(_rp(f'{rel}/manifest.json').read_text())
    d = tmp / Path(rel).name
    d.mkdir()
    for link, name in (('run_info', 'run_info.json'), ('spec', 'msre_dc_spec.json'),
                       ('run_record', 'msre_dc_run.json')):
        m[link]['path'] = str(_rp(f'{run_rel}/{name}'))
    (d / 'manifest.json').write_text(json.dumps(m))
    os.symlink(_rp(f'{rel}/{DC_NPZ}'), d / DC_NPZ)
    return d


@needs_records
@pytest.mark.parametrize('rel,run_rel', [
    ('msre-p7a-r1-exports/seed801', 'msre-p7a-r1-runs/seed801'),
    ('msre-p7a-r1-exports/seed802', 'msre-p7a-r1-runs/seed802'),
    ('msre-p7a-smoke-r1-exports/smoke899', 'msre-p7a-smoke-r1-runs/smoke899')])
def test_real_dc5_on_owl(tmp_path, rel, run_rel):
    """DC5 on owl: open_artifact accepts each kernel of record; the only
    warning is the chain's three cluster paths 'missing (chain not
    verified)' (P3 R1's reading); with the chain relinked to the owl copies
    of the run files it is verified and nothing is refused or warned."""
    _need(f'{run_rel}/run_info.json', f'{run_rel}/msre_dc_spec.json',
          f'{run_rel}/msre_dc_run.json')
    ds = tfm.open_artifact(_rp(rel))
    rec = ds.checks
    assert rec.refused is False and rec.warnings == ['provenance_chain']
    d = detail(rec, 'provenance_chain')
    assert d.count('missing (chain not verified)') == 3 and d.count(';') == 2
    for name in ('delayed_column_identities', 'cylindrical_mesh', 'derived_consistency',
                 'transposition', 'fixed_strings', 'values', 'layout', 'integrity'):
        assert rec.status(name) == 'pass', name
    ds2 = tfm.open_artifact(_relinked(tmp_path, rel, run_rel))
    assert ds2.checks.refused is False and ds2.checks.warnings == []
    assert ds2.checks.subject['chain_verified'] is True


@needs_records
def test_real_dc5_check_cli(tmp_path):
    """DC5: python -m msrnoise.tfm on each kernel of record exits 0 (a
    fresh output directory; this tree's src first on the path)."""
    env = _clean_env()
    env['PYTHONPATH'] = os.pathsep.join([str(ROOT / 'src'), env.get('PYTHONPATH', '')])
    env['TMPDIR'] = str(tmp_path)
    for i, rel in enumerate(KERNELS):
        _need(f'{rel}/manifest.json')
        out = tmp_path / f'chk{i}'
        p = subprocess.run([sys.executable, '-m', 'msrnoise.tfm', str(_rp(rel)), '--output-dir',
                            str(out)], env=env, capture_output=True, text=True, timeout=600)
        assert p.returncode == 0, (rel, p.stderr[-2000:])


P3_EXPORTS = tuple(f'msre-p3-r1-exports-full/seed{s}' for s in range(1, 6))


PERBIRTH = 'tfm_msre/2026-10-22/p7a-r1-dc6a-perbirth'   # DC6a as amended (owner 2026-10-22)
DC6A_FIRST = f'{OWL}/dc6a'                               # the preregistered form's record


_DC6A_CACHE: dict = {}


def _real_dc6a_inputs() -> dict:
    """This module's DC6a inputs from the five P3 exports (npz read
    directly) and the two kernels of record: per replica N_r (production by
    delayed-born births in b), S_r (sum_{t>=1} birth fraction: births per
    source neutron), D_r (delayed production into b) and sum_M,r (prompt
    clipped at 0 plus delayed production, as the operator forms it);
    H_b = 1e7 sum_r S_r; the 252 bins; P_P7 and se_P7. Read once."""
    if _DC6A_CACHE:
        return _DC6A_CACHE
    _need(*(f'{e}/tfm_msre_matrices.npz' for e in P3_EXPORTS),
          *(f'{e}/manifest.json' for e in P3_EXPORTS))
    N, S, D, SM, man = [], [], [], [], []
    fu = None
    for e in P3_EXPORTS:
        m = json.loads(_rp(f'{e}/manifest.json').read_text())
        assert m['histories_active'] == DC6_HIST
        man.append(sha256(_rp(f'{e}/manifest.json')))
        with np.load(_rp(f'{e}/tfm_msre_matrices.npz')) as z:
            nu = z['C2_bt_nu_fission_mean']
            de = z['C2_bt_delayed_nu_fission_mean']
            s = z['C2_bt_birth_fraction']
            fu = z['C2_fueled_bins'] == 1
        N.append(nu[1:].sum(axis=(0, 1)))
        S.append(s[1:].sum(axis=0))
        D.append(de.sum(axis=(0, 2, 3)))
        SM.append(float(np.clip(nu - de.sum(axis=3), 0.0, None).sum() + de.sum()))
        del nu, de
    N, S, D, SM = np.array(N), np.array(S), np.array(D), np.array(SM)
    H = DC6_HIST * S.sum(axis=0)
    sel = np.flatnonzero(fu & (H >= DC6_H_MIN))
    cols, sds = [], []
    for rel in KERNELS[:2]:
        _, z = _real_kernel(rel)
        share = z['C2_source_share']
        ok = share > 0
        cols.append(np.where(ok, z['C2_column_nu_fission_mean'] / np.where(ok, share, 1), np.nan))
        sds.append(np.where(ok, z['C2_column_nu_fission_std'] / np.where(ok, share, 1), np.nan))
    p7 = np.mean(cols, axis=0)
    se7 = np.sqrt(np.sum(np.square(sds), axis=0)) / 2
    _DC6A_CACHE.update(N=N, S=S, D=D, SM=SM, H=H, fu=fu, sel=sel, p7=p7, se7=se7,
                       export_manifests=man)
    return _DC6A_CACHE


def _real_form(inp, B) -> dict:
    """P_eig = sum N / sum B, se the replica sd of N/B (ddof 1) over
    sqrt(5), r_b on the bins, its statistics and the inverse-variance mean."""
    N, sel, p7, se7 = inp['N'], inp['sel'], inp['p7'], inp['se7']
    Bs = B.sum(axis=0)
    with np.errstate(divide='ignore', invalid='ignore'):
        p_e = N.sum(axis=0) / np.where(Bs > 0, Bs, np.nan)
        se_e = (N / np.where(B > 0, B, np.nan)).std(axis=0, ddof=1) / math.sqrt(len(B))
    q = p7[sel] / p_e[sel]
    r = q - 1.0
    iv, iv_se = own_iv(r, q, se7[sel], p7[sel], se_e[sel], p_e[sel])
    return {'p_eig': p_e, 'se_eig': se_e, 'r': r, 'median': float(np.median(r)),
            'p95': float(np.percentile(np.abs(r), 95)), 'mean': float(np.mean(r)),
            'iv': iv, 'iv_se': iv_se}


def _check_block(blk, f, sel, *, p7=None, se7=None, H=None):
    assert [row['bin'] for row in blk['per_bin']] == sel.tolist()
    for i, (b, row) in enumerate(zip(sel, blk['per_bin'])):
        assert math.isclose(row['P_eig'], f['p_eig'][b], rel_tol=1e-12)
        assert math.isclose(row['se_eig'], f['se_eig'][b], rel_tol=1e-9)
        assert math.isclose(row['r'], f['r'][i], rel_tol=1e-10, abs_tol=1e-12)
        if p7 is not None:
            assert math.isclose(row['P_P7'], p7[b], rel_tol=1e-14)
            assert math.isclose(row['se_P7'], se7[b], rel_tol=1e-13)
            assert math.isclose(row['H_b'], H[b], rel_tol=1e-13)
    assert math.isclose(blk['median_r'], f['median'], rel_tol=1e-10)
    assert math.isclose(blk['p95_abs_r'], f['p95'], rel_tol=1e-10)
    assert math.isclose(blk['mean_r'], f['mean'], rel_tol=1e-9, abs_tol=1e-13)
    assert f['iv'] is not None and f['iv_se'] is not None
    assert math.isclose(blk['inverse_variance_mean_r'], f['iv'], rel_tol=1e-9, abs_tol=1e-13)
    assert math.isclose(blk['inverse_variance_se'], f['iv_se'], rel_tol=1e-10)


@needs_records
def test_real_dc6a_re_derived():
    """The first DC6a record (owl, p7a-r1/dc6a, the preregistered form:
    B_r = sum_M,r x the birth fractions = the delayed production into b),
    kept as history since the amendment of 2026-10-22, re-derived here from
    the five P3 exports and the two kernels: H_b = 1e7 sum_r sum_{t>=1}
    birth fraction; 252 bins with H_b >= 200; r_b, the signed median and the
    95th percentile of |r_b|, per bin with both ses. (Retargeted with the
    amendment: the per-birth record of record is checked below.)"""
    _need(f'{DC6A_FIRST}/dc6a.json')
    inp = _real_dc6a_inputs()
    rec = json.loads(_rp(f'{DC6A_FIRST}/dc6a.json').read_text())
    assert sha256(_rp(f'{DC6A_FIRST}/dc6a.json')).startswith('219af264')
    N, S, D, SM, sel = inp['N'], inp['S'], inp['D'], inp['SM'], inp['sel']
    # the birth fractions are the delayed production into b over sum_M
    for r in range(len(P3_EXPORTS)):
        assert float(np.max(np.abs(S[r] * SM[r] - D[r]))) <= 1e-12 * float(D[r].max())
    assert sel.size == 252 == rec['n_bins'] and int(inp['fu'].sum()) == rec['n_fueled'] == 298
    # the selection is not at its threshold
    assert float(np.min(np.abs(inp['H'][inp['fu']] - DC6_H_MIN))) / DC6_H_MIN > 1e-6
    f = _real_form(inp, D)
    assert [row['bin'] for row in rec['per_bin']] == sel.tolist()
    for i, (b, row) in enumerate(zip(sel, rec['per_bin'])):
        assert math.isclose(row['P_eig'], f['p_eig'][b], rel_tol=1e-12)
        assert math.isclose(row['P_P7'], inp['p7'][b], rel_tol=1e-14)
        assert math.isclose(row['r'], f['r'][i], rel_tol=1e-10, abs_tol=1e-12)
        assert math.isclose(row['se_eig'], f['se_eig'][b], rel_tol=1e-9)
        assert math.isclose(row['se_P7'], inp['se7'][b], rel_tol=1e-13)
        assert math.isclose(row['H_b'], inp['H'][b], rel_tol=1e-13)
    assert math.isclose(rec['median_r'], f['median'], rel_tol=1e-10)
    assert math.isclose(rec['p95_abs_r'], f['p95'], rel_tol=1e-10)
    assert [k['seed'] for k in rec['kernels']] == list(SEEDS)
    assert [k['merged'] for k in rec['kernels']] == [False, False]


def _per_birth_record() -> dict:
    _need(f'{PERBIRTH}/dc6a.json', f'{PERBIRTH}/manifest.json')
    man = json.loads(_rp(f'{PERBIRTH}/manifest.json').read_text())
    assert man['files_sha256'] == {'dc6a.json': sha256(_rp(f'{PERBIRTH}/dc6a.json'))}
    assert man['kind'] == 'msre delayed-column comparison manifest'
    return json.loads(_rp(f'{PERBIRTH}/dc6a.json').read_text())


@needs_records
def test_real_dc6a_per_birth_re_derived():
    """DC6a of record as amended (owl, p7a-r1-dc6a-perbirth; owner
    2026-10-22, after the results: "Amend to per birth"), re-derived here
    with numpy from the P3 exports and the kernels: the primary with
    B_r = sum_{t>=1} birth fraction (births per source neutron), the
    'original' block with B_r the delayed production into b (the
    preregistered sum_M x births), one P_P7 for both; per bin, the median,
    the 95th percentile of |r|, the mean and the inverse-variance mean (not
    preregistered) with its se; the recorded sum_M per export. The two
    eigen columns differ per bin by sum(D)/sum(S), a sum_M-weighted mean
    inside the replicas' sum_M range (< 1), so every per-birth r_b exceeds
    its original."""
    inp = _real_dc6a_inputs()
    rec = _per_birth_record()
    assert sha256(_rp(f'{PERBIRTH}/dc6a.json')).startswith('a44140a3')
    assert rec['tool']['sha256_at_import'].startswith('c8fcd6b3')      # tools/tfm_msre.py, dc018c1
    sel = inp['sel']
    assert sel.size == 252 == rec['n_bins'] and int(inp['fu'].sum()) == rec['n_fueled'] == 298
    assert rec['mesh'] == 'C2' and rec['H_min'] == DC6_H_MIN
    pb = _real_form(inp, inp['S'])
    og = _real_form(inp, inp['D'])
    _check_block(rec, pb, sel, p7=inp['p7'], se7=inp['se7'], H=inp['H'])
    _check_block(rec['original'], og, sel)
    # the reported values of record (no threshold, no stop; addendum 3.6)
    assert (rec['median_r'], rec['p95_abs_r'], rec['mean_r']) == (
        -0.0036189163543362546, 0.13877702877884934, -0.0008103408846409273)
    assert (rec['inverse_variance_mean_r'], rec['inverse_variance_se']) == (
        0.0006316611689525726, 0.0021340268759205585)
    org = rec['original']
    assert (org['median_r'], org['p95_abs_r'], org['mean_r']) == (
        -0.012934543768282347, 0.13627112442260822, -0.010153726512395262)
    assert (org['inverse_variance_mean_r'], org['inverse_variance_se']) == (
        -0.008785477025299934, 0.002113377290953877)
    # the recorded sum_M, and the factor between the forms
    SM = inp['SM']
    assert [e['seed'] for e in rec['exports']] == [1, 2, 3, 4, 5]
    assert [e['manifest_sha256'] for e in rec['exports']] == inp['export_manifests']
    for e, m in zip(rec['exports'], SM):
        assert math.isclose(e['sum_M'], m, rel_tol=1e-13)
    fac = np.array([row['P_eig'] / o['P_eig'] for row, o in zip(rec['per_bin'],
                                                                 org['per_bin'])])
    assert float(SM.min()) * (1 - 1e-12) <= fac.min() and fac.max() <= float(SM.max()) * (1 + 1e-12)
    assert 0.99 < SM.min() and SM.max() < 0.992
    assert all(row['r'] > o['r'] for row, o in zip(rec['per_bin'], org['per_bin']))
    # the inverse-variance mean uses the H_b >= 200 bins, and every se_r is finite and > 0
    assert rec['inverse_variance'] == TM.DC6A_IV_NOTE
    assert rec['denominator'] == TM.DC6A_PER_BIRTH and org['denominator'] == TM.DC6A_ORIGINAL
    assert rec['amendment'] == {'finding': 'REV-c36161c-01', 'kept': 'original',
                                'owner': '2026-10-22, after the results: "Amend to per birth"',
                                'primary': 'per birth'}
    assert [k['seed'] for k in rec['kernels']] == list(SEEDS)
    assert [k['merged'] for k in rec['kernels']] == [False, False]


@needs_records
def test_real_dc6a_original_block_is_the_first_record():
    """The 'original' block of the amended record equals the first DC6a
    record (p7a-r1/dc6a, the preregistered form) bit for bit: per bin r,
    P_eig and se_eig, the median, the 95th percentile and the mean; the
    primary's bins, P_P7, se_P7 and H_b are the first record's; the kernels
    and exports are the same files."""
    _need(f'{DC6A_FIRST}/dc6a.json')
    rec = _per_birth_record()
    first = json.loads(_rp(f'{DC6A_FIRST}/dc6a.json').read_text())
    org = rec['original']
    for k in ('median_r', 'p95_abs_r', 'mean_r'):
        assert org[k] == first[k], k
    for k in ('n_bins', 'n_fueled', 'H_min', 'mesh'):
        assert rec[k] == first[k], k
    assert [{k: row[k] for k in ('bin', 'r', 'P_eig', 'se_eig')} for row in org['per_bin']] == [
        {k: row[k] for k in ('bin', 'r', 'P_eig', 'se_eig')} for row in first['per_bin']]
    assert [{k: row[k] for k in ('bin', 'P_P7', 'se_P7', 'H_b')} for row in rec['per_bin']] == [
        {k: row[k] for k in ('bin', 'P_P7', 'se_P7', 'H_b')} for row in first['per_bin']]
    assert [{k: e[k] for k in ('manifest_sha256', 'seed')} for e in rec['exports']] == [
        {k: e[k] for k in ('manifest_sha256', 'seed')} for e in first['exports']]
    assert rec['kernels'] == first['kernels']
    # the primary is not the first record (the amendment moved every bin)
    assert all(a['r'] != b['r'] for a, b in zip(rec['per_bin'], first['per_bin']))


def _same_record(a, b, path=''):
    """a == b, floats to 1e-13 relative, skipping the run-specific keys and
    the definition text (the tool's docstring)."""
    if isinstance(a, dict):
        assert isinstance(b, dict) and set(a) == set(b), path
        for k in a:
            if k in ('written', 'tool', 'path', 'definition'):
                continue
            _same_record(a[k], b[k], f'{path}/{k}')
    elif isinstance(a, list):
        assert isinstance(b, list) and len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            _same_record(x, y, f'{path}[{i}]')
    elif isinstance(a, float) and not isinstance(b, bool):
        assert isinstance(b, (int, float)) and math.isclose(a, b, rel_tol=1e-13), (path, a, b)
    else:
        assert a == b, (path, a, b)


FULL = os.environ.get('MSRNOISE_MSRE_P7A_FULL') == '1'


@needs_records
@pytest.mark.skipif(not FULL, reason='opt-in: MSRNOISE_MSRE_P7A_FULL=1 (15-60 s: the CLI '
                    'opens and checks the five P3 exports)')
def test_real_dc6a_compare_cli_reproduces_the_record(tmp_path, capsys):
    """delayed-columns compare on the two kernels and the five P3 exports
    of record writes the amended record again (every key but written, tool,
    the paths and the definition text; floats to 1e-13) and prints its
    summary (exit 0). Opt-in: the numpy re-derivations above and the
    stand-in CLI test kill the same mutants in less than a second."""
    rec = _per_birth_record()
    _need(*(f'{rel}/manifest.json' for rel in KERNELS[:2]),
          *(f'{e}/manifest.json' for e in P3_EXPORTS))
    out = tmp_path / 'cmp'
    rc = TM.main(['delayed-columns', 'compare', '--kernels',
                  *(str(_rp(r)) for r in KERNELS[:2]), '--exports',
                  *(str(_rp(e)) for e in P3_EXPORTS), '--out-dir', str(out)])
    assert rc == 0
    summary = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    new = json.loads((out / TM.DC6_JSON).read_text())
    _same_record(rec, new)
    assert summary['n_bins'] == 252
    assert summary['median_r'] == new['median_r']
    assert summary['original']['median_r'] == new['original']['median_r']


@needs_records
def test_real_cp1_to_cp3():
    """CP1: P_seed = 1e7 / r_s + the smoke's initialization time from its log
    (this module's reading) <= 2 h; CP2: each seed's recorded gate has that
    projection, C = min(1.25 P_seed, 2.5 h), prior wall 0, and passed; CP3:
    the recorded walls of the smoke and the two seeds far below 8
    worker-hours."""
    _need('msre-p7a-smoke-r1-runs/smoke899/run_stdout.log')
    rate = init = None
    for ln in _rp('msre-p7a-smoke-r1-runs/smoke899/run_stdout.log').read_text().splitlines():
        if 'Calculation Rate (active)' in ln:
            rate = float(ln.split('=')[1].split()[0])
        if 'Total time for initialization' in ln:
            init = float(ln.split('=')[1].split()[0])
    assert rate is not None and init is not None
    p_seed = 1e7 / rate + init
    assert p_seed <= CP1_S
    cap = min(CP2_FACTOR * p_seed, CP2_MAX_S)
    walls = []
    for rel in ('msre-p7a-r1-runs/seed801', 'msre-p7a-r1-runs/seed802'):
        rr = json.loads(_rp(f'{rel}/msre_dc_run.json').read_text())
        g = rr['cap_gate']
        assert math.isclose(g['projection_s'], p_seed, rel_tol=1e-15)
        assert math.isclose(g['cap_s'], cap, rel_tol=1e-15)
        assert g['prior_wall_s'] == 0.0 and g['pass'] is True and g['histories'] == 10_000_000
        assert g['projection_s'] <= g['cap_s']
        assert rr['error'] is None and rr['preflight']['pass'] is True
        walls.append(rr['wall_time_s_wrapper'])
    sm = json.loads(_rp('msre-p7a-smoke-r1-runs/smoke899/msre_dc_run.json').read_text())
    walls.append(sm['wall_time_s_wrapper'])
    assert sum(walls) < 0.25 * CP3_S


SUMS_MAP = (('banks/', 'msre-p7a-r1-banks/'), ('exports/', 'msre-p7a-r1-exports/'),
            ('runs/', 'msre-p7a-r1-runs/'), ('meta/', 'msre-p7a-r1-meta/'),
            ('smoke/runs/', 'msre-p7a-smoke-r1-runs/'), ('smoke/meta/', 'msre-p7a-smoke-r1-meta/'),
            ('smoke/exports/', 'msre-p7a-smoke-r1-exports/'))
STAY_ON_CLUSTER = ('statepoint.100.h5', 'statepoint.10.h5', 'summary.h5')


@needs_records
def test_real_sha256sums_against_the_owl_copies():
    """Records (3.8, PB1-PB4): every file of the run tree's SHA256SUMS that
    owl holds has its sha256; settings.xml, above PB2's 3 MB cap, equals
    the generated copies on owl (owner 2026-10-22, PB2: 'Verify by
    checksum'); not on owl: only the state points and summary.h5 (PB4), the
    code tree (tree/, compared with the commit below), the archive of that
    tree and the sums file itself."""
    _need('msre-p7a-r1-meta/checks/SHA256SUMS')
    lines = _rp('msre-p7a-r1-meta/checks/SHA256SUMS').read_text().splitlines()
    gen = {'runs/seed801/settings.xml': f'{OWL}/generated/seed801/settings.xml',
           'runs/seed802/settings.xml': f'{OWL}/generated/seed802/settings.xml',
           'smoke/runs/smoke899/settings.xml': f'{OWL}/generated/smoke899/settings.xml'}
    checked, absent = 0, []
    for ln in lines:
        sha, path = ln.split(None, 1)
        if path.startswith('tree/'):
            continue
        if path in gen:
            _need(gen[path])
            assert sha256(_rp(gen[path])) == sha, path
            checked += 1
            continue
        local = None
        for pre, dst in SUMS_MAP:
            if path.startswith(pre):
                local = _rp(dst + path[len(pre):])
                break
        assert local is not None, path
        if readable_file(local):
            assert sha256(local) == sha, path
            checked += 1
        else:
            absent.append(path)
    # owl holds no file of these trees that the sums do not list (bar the sums file)
    listed = {ln.split(None, 1)[1] for ln in lines}
    extra = []
    for pre, dst in SUMS_MAP:
        for f in sorted(_rp(dst).rglob('*')):
            if f.is_file():
                rel = pre + str(f.relative_to(_rp(dst)))
                if rel not in listed and rel != 'meta/checks/SHA256SUMS':
                    extra.append(rel)
    assert extra == [], extra
    assert all(Path(p).name in STAY_ON_CLUSTER or p.endswith('.tar') for p in absent), absent
    assert sum(Path(p).name in STAY_ON_CLUSTER for p in absent) == 6
    assert checked >= 100
    # the seeds' specs name the settings.xml of the generated copies
    for s in SEEDS:
        spec = json.loads(_rp(f'msre-p7a-r1-runs/seed{s}/msre_dc_spec.json').read_text())
        assert spec['inputs_sha256']['settings.xml'] == sha256(
            _rp(f'{OWL}/generated/seed{s}/settings.xml'))


def _git_ok(*args) -> subprocess.CompletedProcess:
    return subprocess.run(['git', '-C', str(ROOT), *args], env=_clean_env(), capture_output=True)


@needs_records
def test_real_code_tree_is_the_commit():
    """The tree that ran (addendum 2: a git archive of the committed P7a
    code): every tree/ entry of SHA256SUMS but __pycache__ is a blob of the
    commit the run records name, with that sha256."""
    _need('msre-p7a-r1-meta/checks/SHA256SUMS', 'msre-p7a-r1-runs/seed801/msre_dc_run.json')
    commit = json.loads(_rp('msre-p7a-r1-runs/seed801/msre_dc_run.json').read_text())['tree'][
        'commit']
    top = _git_ok('rev-parse', '--show-toplevel')
    if top.returncode != 0 or Path(top.stdout.decode().strip()).resolve() != ROOT.resolve():
        pytest.skip('this tree is not a git checkout of its own')
    if _git_ok('cat-file', '-e', f'{commit}^{{commit}}').returncode != 0:
        pytest.skip(f'commit {commit} is not in this clone')
    p = subprocess.run(['git', '-C', str(ROOT), 'archive', '--format=tar', commit],
                       env=_clean_env(), capture_output=True, check=True)
    import io
    import tarfile
    blobs = {}
    with tarfile.open(fileobj=io.BytesIO(p.stdout)) as tf:
        for mem in tf.getmembers():
            if mem.isfile():
                blobs[mem.name] = hashlib.sha256(tf.extractfile(mem).read()).hexdigest()
    n = 0
    for ln in _rp('msre-p7a-r1-meta/checks/SHA256SUMS').read_text().splitlines():
        sha, path = ln.split(None, 1)
        if not path.startswith('tree/') or '__pycache__' in path:
            continue
        rel = path[len('tree/'):]
        assert blobs.get(rel) == sha, rel
        n += 1
    assert n == len(blobs), (n, len(blobs))


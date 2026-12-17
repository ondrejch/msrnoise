"""TASK-20261015-01 P1: the diffusion-surrogate contract (msrnoise.surrogate).

Card criteria C1.1-C1.6 on synthetic artifacts only (no OpenMC, no deck
data, no 00runs/ input). Every reference is built here: the synthetic sets,
the npz re-packer that makes the mutated artifacts of C1.2 (np.savez, not
the module's writer, with the manifest hashes recomputed so that each
refusal comes from the validation and not from a hash check), the sha256
checks (hashlib over the file and over each zip member), the card's D1
provenance key list and D13 approximation items, the cell-to-region map by
cell centre, and the directly built flowing medium and mpact.BasisState of
``configs/materials/msr_2g_flowing.yaml``.

* C1.1 round trip: write then read, every array bitwise, every sha256
  re-derived; a second write is refused (ArtifactExistsError, a
  FileExistsError and a ValueError) and leaves the first artifact intact;
  the manifest is the completion marker (a failed npz write leaves none).
* C1.2 refusals: V1-V10 (plus the implementer's extra refusals, card call
  6), each in memory, and the first of each rule (V1 .. V10, x) on a
  re-packed artifact (read() ends in the same validation; TASK-20261130-01
  P3); the message names the rule (e.g. ``V3``), so a refusal by another
  rule does not count.
* C1.3 adapter identity: A1's medium dict equals the YAML medium key by key
  and bitwise after ``flowing._group_arrays``; ``flowing.coupled_block`` on
  ``slab_1d(100, 20)`` at omega = 10 rad/s is bitwise equal (dense).
* C1.4 YAML round trip: ``config.validate(..., 'material_set')``, bitwise
  reload, no ``[0-9]e[0-9]`` anywhere in the text (the header's sha256 is
  upper-case hex, card call 1).
* C1.5 basis: A4 equals a directly built BasisState (arrays bitwise) and
  ``mpact.noise_kernel`` from both is bitwise equal on 10 cells at
  omega in {1, 100} rad/s.
* C1.6 orientation: downscatter stays at scatter[1, 0] in A1 and A2,
  increasing group edges are refused, upscatter is accepted.
* read() hardening (REV-a524815-01, -03; REV-be57262-01): the manifest's
  labels block (each key, an extra key, missing, not a mapping), false
  shape and dtype entries, the npz name and the format checks, the
  manifest metadata key by key, duplicate and non-.npy members, zip faults
  (CRC-32, compression method 99, the encryption flag; patched by the
  test author's own zip header parser) and deep JSON, each a ValueError
  with the cause chained; provenance key and value types.
* The YAML header (REV-a524815-02, -04): the D13 normalization and the
  set's approximation list, free text on one line (YAML line breaks
  collapsed) with signed exponents, and no "MPACT" in any case.
* read() strictness (REV-b18da95-01, REV-39ad896-01): an extra null label,
  the metadata member's own sha256, every digit of the file sha256; the
  integer fields by type (no bool or float); the manifest metadata copy as
  JSON text (1, 1.0, true and -0.0 differ; key order does not); member
  dtypes exactly as write() writes them; .npy headers (written here from
  the format's layout) checked against the data length before any array
  is made (tracemalloc bounds the traced peak), format versions, deeply
  nested headers; unknown members refused before they are inflated;
  provenance nested 64 levels accepted, 65 and deeper a ValueError in
  memory, after write and on a re-packed artifact.
* read() at REV-fd272a8-01 and REV-69e7df1-01 (04334bd): the manifest
  metadata block missing or not a mapping; a code point above U+10FFFF at
  any position; a Fortran-order member read with the same values into an
  F-contiguous array; header dimensions that are bools (each position)
  and, beside a 0 dimension, 2**63 - 1 (numpy's largest), 2**63, 2**64 and
  negative, each a ValueError with nothing allocated, a spy on numpy's
  read_array telling which refusals come before it.

Opt-in (``MSRNOISE_WP2_P1_FULL=1``): a 2.1 s wall-clock determinism check
(two writes in different DOS seconds give equal bytes; the default suite
uses a patched clock and the member times instead) and a 20016-double YAML
round trip (default: 600 doubles).
"""
from __future__ import annotations

import dataclasses
import enum
import hashlib
import io
import json
import os
import re
import struct
import time
import tracemalloc
import warnings
import zipfile
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pytest
import yaml

from msrnoise import config, flowing, mpact
from msrnoise import surrogate as sg
from msrnoise.mesh import Mesh1D, slab_1d

ROOT = Path(__file__).resolve().parents[1]
MSR_2G = ROOT / 'configs' / 'materials' / 'msr_2g_flowing.yaml'
FULL = os.environ.get('MSRNOISE_WP2_P1_FULL') == '1'
full_only = pytest.mark.skipif(not FULL, reason='opt-in: MSRNOISE_WP2_P1_FULL=1')

# Card D1, provenance, transcribed here (not read from the module): generator
# 'openmc.mgxs' and the OpenMC python version, executable and libopenmc
# sha256, printed commit, build record sha256, deck path and deck_sha256,
# cross-section file and sha256, state point sha256 per replica, seeds,
# particles, batches, inactive, the MGXS types and options, the tallied
# structure and the condensation, the domain definition, the truncation
# record, host.
CARD_PROVENANCE_KEYS = (
    'generator', 'openmc_version', 'executable_sha256', 'libopenmc_sha256',
    'openmc_commit', 'build_record_sha256', 'deck_path', 'deck_sha256',
    'cross_sections', 'cross_sections_sha256', 'statepoint_sha256', 'seeds',
    'particles', 'batches', 'inactive', 'mgxs', 'tallied_structure',
    'condensation', 'domain', 'truncation', 'host')
CARD_SHA_KEYS = ('executable_sha256', 'libopenmc_sha256', 'build_record_sha256',
                 'deck_sha256', 'cross_sections_sha256')
# Card D13, one keyword set per approximation (1)-(9).
CARD_D13_KEYWORDS = (
    ('homogenization', 'slice'), ("Fick", '3 sigma_tr'), ('P0', 'reduced absorption'),
    ('one precursor set',), ('condensation', 'static CE spectrum'),
    ('1e-8', 'open inlet'), ('truncated', 'zero-flux'), ('transverse',),
    ('zero power', 'feedback'))
MY_APPROXIMATIONS = [
    '(1) flux-weighted homogenization per slice', '(2) Fick law, D = 1/(3 sigma_tr)',
    '(3) P0 scattering, reduced absorption', '(4) one precursor set',
    '(5) static CE spectrum condensation', '(6) u = 1e-8 cm/s, open inlet',
    '(7) truncated slab, zero-flux faces', '(8) no transverse leakage',
    '(9) zero power, no feedback']
LABEL = 'diffusion_surrogate'
STD_KEYS = ('D', 'v', 'sigma_a', 'sigma_t', 'nu_sigma_f', 'chi_prompt', 'scatter', 'flux',
            'fission_production', 'beta', 'chi_delayed', 'lambda', 'beta_region',
            'lambda_region', 'axial_current')


# -- helpers -------------------------------------------------------------------
def _hx(tag: str) -> str:
    return hashlib.sha256(tag.encode()).hexdigest()


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _bits(a) -> tuple:
    a = np.asarray(a)
    return (a.shape, a.dtype.str, a.tobytes())


def _same(a, b) -> bool:
    """Shape, dtype and bytes equal (bitwise; -0.0 differs from 0.0)."""
    return _bits(a) == _bits(b)


def _same_tree(a, b, where='$'):
    """Nested dict/list data equal with float BITS, types and keys equal."""
    assert type(a) is type(b), f'{where}: {type(a).__name__} vs {type(b).__name__}'
    if isinstance(a, dict):
        assert set(a) == set(b), f'{where}: keys {sorted(set(a) ^ set(b))}'
        for k in a:
            _same_tree(a[k], b[k], f'{where}.{k}')
    elif isinstance(a, list):
        assert len(a) == len(b), f'{where}: lengths {len(a)} vs {len(b)}'
        for i, (x, y) in enumerate(zip(a, b)):
            _same_tree(x, y, f'{where}[{i}]')
    elif isinstance(a, float):
        assert struct.pack('<d', a) == struct.pack('<d', b), f'{where}: {a!r} vs {b!r}'
    else:
        assert a == b, f'{where}: {a!r} vs {b!r}'


def _attr(key: str) -> str:
    return 'lambda_' if key == 'lambda' else key


def _provenance(n_sp: int = 2) -> dict:
    return {
        'generator': 'openmc.mgxs', 'openmc_version': '0.15.3-dev-synthetic',
        'executable_sha256': _hx('exe'), 'libopenmc_sha256': _hx('lib'),
        'openmc_commit': '407ddfefc', 'build_record_sha256': _hx('build'),
        'deck_path': 'synthetic/deck', 'deck_sha256': _hx('deck'),
        'cross_sections': 'synthetic/cross_sections.xml',
        'cross_sections_sha256': _hx('xs'),
        'statepoint_sha256': [_hx(f'sp{i}') for i in range(n_sp)],
        'seeds': [2101 + i for i in range(n_sp)],
        'particles': 100000, 'batches': 200, 'inactive': 50,
        'mgxs': {'types': ['nu-diffusion-coefficient', 'reduced absorption'],
                 'nu_scatter_row_column': 'outin'},
        'tallied_structure': 'CASMO-8', 'condensation': 'CASMO-2',
        'domain': {'mesh': [1, 1, 3], 'note': 'synthetic'},
        'truncation': {'dropped_flux_fraction': [1.25e-3, 2.5e-4]},
        'host': 'synthetic-host'}


def _with_std(arrays: dict) -> dict:
    for k in STD_KEYS:
        if k in arrays:
            arrays[k + '_std'] = 1e-3*np.abs(arrays[k]) + (k == 'axial_current')*1e-4
    return arrays


def base_parts(uniform_scatter: bool = False, axial: bool = True) -> dict:
    """R = 3 regions (z = [-40, -34, -22, 4] cm: z_lo != 0, widths 6, 12,
    26), G = 2, C = 2; region 1 a reflector (no fission, fallback chi);
    chi_prompt differs from chi_delayed[0]; beta[i, 0] != beta[i, 1];
    lambda_region != lambda; region 2 has an upscatter entry unless
    uniform_scatter."""
    D = np.array([[1.40, 0.80], [1.30, 0.70], [1.20, 0.60]])
    v = np.array([[1.8e+7, 4.0e+5], [1.7e+7, 3.9e+5], [1.6e+7, 3.8e+5]])
    sigma_a = np.array([[2.0e-3, 1.7e-2], [2.1e-3, 1.8e-2], [2.2e-3, 1.9e-2]])
    nu_sigma_f = np.array([[1.0e-3, 2.0e-2], [0.0, 0.0], [1.1e-3, 2.1e-2]])
    if uniform_scatter:
        scatter = np.array([[[0.0, 0.0], [8.3e-3, 0.0]]]*3)
    else:
        scatter = np.array([[[0.0, 0.0], [8.3e-3, 0.0]],
                            [[0.0, 0.0], [9.1e-3, 0.0]],
                            [[0.0, 1.0e-5], [7.7e-3, 0.0]]])
    sigma_t = sigma_a + scatter.sum(axis=1)      # B1: sigma_a[g] + sum_to S[to, g]
    arrays = dict(
        D=D, v=v, sigma_a=sigma_a, sigma_t=sigma_t, nu_sigma_f=nu_sigma_f,
        chi_prompt=np.array([[0.97, 0.03], [0.97, 0.03], [0.96, 0.04]]),
        scatter=scatter,
        flux=np.array([[3.1, 1.2], [0.8, 0.9], [2.9, 1.1]]),
        fission_production=np.array([0.41, 0.0, 0.39]),
        beta=np.array([[2.1e-4, 1.9e-4], [1.4e-3, 1.2e-3]]),
        chi_delayed=np.array([[0.9, 0.1], [0.8, 0.2]]),
        **{'lambda': np.array([0.0124, 0.0305])},
        beta_region=np.array([[[2.2e-4, 2.0e-4], [1.5e-3, 1.3e-3]],
                              [[0.0, 0.0], [0.0, 0.0]],
                              [[2.0e-4, 1.8e-4], [1.3e-3, 1.1e-3]]]),
        lambda_region=np.array([[0.0125, 0.0306], [0.0, 0.0], [0.0123, 0.0304]]),
        chi_fallback=np.array([False, True, False]),
        group_edges_ev=np.array([2.0e+7, 0.625, 1.0e-5]),
        z_edges_cm=np.array([-40.0, -34.0, -22.0, 4.0]))
    if axial:
        arrays['axial_current'] = np.array([[-0.1, -0.05], [0.02, 0.01],
                                            [-0.03, 0.0], [0.11, 0.04]])
    _with_std(arrays)
    meta = dict(group_structure='CASMO-2', layout='z',
                approximations=list(MY_APPROXIMATIONS), provenance=_provenance(),
                model_fidelity=LABEL)
    return dict(arrays=arrays, meta=meta)


def yaml_parts() -> tuple[dict, dict]:
    """A one-region set made from configs/materials/msr_2g_flowing.yaml
    (z = [-50, 50] cm, a 100 cm slab); returns (parts, the YAML data)."""
    mat = config.load_yaml(MSR_2G)
    med, prec = mat['medium'], mat['precursors']
    G, C = mat['groups'], len(prec)
    sa = np.array([med['sigma_a']])
    S = np.array([med['scatter']])
    arrays = dict(
        D=np.array([med['D']]), v=np.array([med['v']]), sigma_a=sa,
        sigma_t=sa + S.sum(axis=1), nu_sigma_f=np.array([med['nu_sigma_f']]),
        chi_prompt=np.array([med['chi_prompt']]), scatter=S,
        flux=np.full((1, G), 0.5), fission_production=np.array([1.0]),
        beta=np.array([p['beta'] for p in prec]),
        chi_delayed=np.array([p['chi'] for p in prec]),
        **{'lambda': np.array([p['lambda'] for p in prec])},
        beta_region=np.array([[p['beta'] for p in prec]]),
        lambda_region=np.array([[p['lambda'] for p in prec]]),
        chi_fallback=np.array([False]),
        group_edges_ev=np.array([2.0e+7, 0.625, 1.0e-5]),
        z_edges_cm=np.array([-50.0, 50.0]))
    assert arrays['beta'].shape == (C, G)
    meta = dict(group_structure='CASMO-2', layout='z',
                approximations=list(MY_APPROXIMATIONS), provenance=_provenance(),
                model_fidelity=LABEL)
    return dict(arrays=arrays, meta=meta), mat


def build(parts: dict) -> sg.SurrogateSet:
    kw = {_attr(k): v for k, v in parts['arrays'].items()}
    kw.update(parts['meta'])
    return sg.SurrogateSet(**kw)


def _zip_members(path: Path) -> dict:
    """Member key -> raw .npy bytes, by zipfile (not the module's reader)."""
    with zipfile.ZipFile(path) as zf:
        return {n[:-4]: zf.read(n) for n in zf.namelist()}


def _npy(data: bytes) -> np.ndarray:
    return np.lib.format.read_array(io.BytesIO(data), allow_pickle=False)


def _d13_labels(md: dict, base_labels: dict, file_sha: str) -> dict:
    """The card's D13 labels of a packed artifact, derived here: the
    generator from the provenance, the label and the approximation list
    from the metadata, the sha256 of the npz file itself (hashlib), and the
    base artifact's normalization."""
    lab = dict(base_labels)
    lab['surrogate_sha256'] = file_sha
    prov = md.get('provenance')
    if isinstance(prov, dict) and 'generator' in prov:
        lab['generator'] = prov['generator']
    for k in ('model_fidelity', 'approximations'):
        if k in md:
            lab[k] = md[k]
    return lab


def pack(parts: dict, dst: Path, base_manifest: dict, *, edit_manifest=None,
         extra_members: dict | None = None, metadata_member=None, indent: int | None = 2,
         ensure_ascii: bool = True) -> Path:
    """The test author's artifact writer: np.savez of parts' arrays and the
    metadata (base metadata updated with parts['meta']; ``metadata_member``
    replaces the member), then a manifest with recomputed hashes (file
    sha256, sha256 of each member's .npy bytes) and the D13 labels of
    ``_d13_labels`` (labels.surrogate_sha256 the new file's sha256). Not
    canonical bytes (card call 3). ``indent=None`` writes the manifest with
    json's C encoder (deep data); ``ensure_ascii=False`` keeps non-ASCII
    code points raw in the metadata member."""
    md = json.loads(json.dumps(base_manifest['metadata']))
    md.update(json.loads(json.dumps(parts['meta'], allow_nan=True)))
    members = {k: np.asarray(v) for k, v in parts['arrays'].items()}
    members.update(extra_members or {})
    members['metadata'] = (np.array(json.dumps(md, allow_nan=True, ensure_ascii=ensure_ascii))
                           if metadata_member is None else metadata_member)
    dst.mkdir(parents=True)
    np.savez(dst / 'surrogate.npz', **members)
    raw = (dst / 'surrogate.npz').read_bytes()
    table = {}
    for k, data in _zip_members(dst / 'surrogate.npz').items():
        arr = _npy(data)
        table[k] = dict(sha256=_sha(data), shape=list(arr.shape), dtype=arr.dtype.str)
    man = json.loads(json.dumps(base_manifest))
    man.update(surrogate_sha256=_sha(raw), arrays=table, metadata=md,
               labels=_d13_labels(md, base_manifest['labels'], _sha(raw)))
    if edit_manifest is not None:
        edit_manifest(man)
    (dst / 'manifest.json').write_text(json.dumps(man, indent=indent, allow_nan=True))
    return dst


@pytest.fixture(scope='module')
def base_artifact(tmp_path_factory):
    d = tmp_path_factory.mktemp('base') / 'art'
    s = build(base_parts())
    man = s.write(d)
    return d, man, s


# -- C1.1 round trip ---------------------------------------------------------
def test_c11_round_trip_bitwise_and_every_sha256(tmp_path):
    parts = base_parts()
    s = build(parts)
    d = tmp_path / 'art'
    man = s.write(d)
    assert sorted(p.name for p in d.iterdir()) == ['manifest.json', 'surrogate.npz']
    on_disk = json.loads((d / 'manifest.json').read_text())
    assert on_disk == json.loads(json.dumps(man))
    raw = (d / 'surrogate.npz').read_bytes()
    # npz sha256, re-derived
    assert on_disk['surrogate_sha256'] == _sha(raw) == s.sha256
    members = _zip_members(d / 'surrogate.npz')
    assert set(members) == set(on_disk['arrays'])
    for k, data in members.items():
        entry = on_disk['arrays'][k]
        arr = _npy(data)
        assert entry['sha256'] == _sha(data), k
        assert entry['shape'] == list(arr.shape) and entry['dtype'] == arr.dtype.str, k
    # every array of the parts is in the npz, bitwise (the independent reader)
    for k, v in parts['arrays'].items():
        want = np.asarray(v, dtype=bool if k == 'chi_fallback' else np.float64)
        assert _same(_npy(members[k]), want), k
    # metadata member == manifest metadata
    assert json.loads(str(_npy(members['metadata'])[()])) == on_disk['metadata']
    # read: every array bitwise, metadata equal
    r = sg.read(d)
    assert isinstance(r, sg.SurrogateSet)
    assert r.sha256 == _sha(raw)
    assert set(r.arrays()) == set(s.arrays()) == set(members) - {'metadata'}
    for k, a in s.arrays().items():
        assert _same(r.arrays()[k], a), k
        assert _same(getattr(r, _attr(k)), a), k
    assert r.metadata() == s.metadata()
    assert r.provenance == s.provenance
    assert tuple(r.approximations) == tuple(MY_APPROXIMATIONS)
    assert (r.group_structure, r.layout, r.model_fidelity) == ('CASMO-2', 'z', LABEL)
    assert r.labels() == s.labels()
    # the class method and the module function agree
    assert _same(sg.SurrogateSet.read(d).scatter, s.scatter)


def test_c11_second_write_refused_first_artifact_intact(tmp_path):
    s = build(base_parts())
    d = tmp_path / 'art'
    s.write(d)
    before = {p.name: p.read_bytes() for p in d.iterdir()}
    other = build(yaml_parts()[0])
    for obj in (s, other):
        with pytest.raises(sg.ArtifactExistsError) as exc:
            obj.write(d)
        assert isinstance(exc.value, FileExistsError)
        assert isinstance(exc.value, ValueError)
    assert {p.name: p.read_bytes() for p in d.iterdir()} == before
    # any file makes a directory non-empty (not only a manifest)
    stray = tmp_path / 'stray'
    stray.mkdir()
    (stray / 'notes.txt').write_text('x')
    with pytest.raises(ValueError):
        s.write(stray)
    assert sorted(p.name for p in stray.iterdir()) == ['notes.txt']
    # a path that is a file is refused
    f = tmp_path / 'file'
    f.write_text('x')
    with pytest.raises(ValueError):
        s.write(f)
    # card call 5: an empty existing directory is accepted
    empty = tmp_path / 'empty'
    empty.mkdir()
    s.write(empty)
    assert sg.read(empty).sha256 == s.sha256


def test_c11_manifest_is_the_completion_marker(tmp_path):
    s = build(base_parts())
    real_replace = os.replace

    def failing_replace(src, dst, *a, **k):
        if Path(dst).name == 'surrogate.npz':
            raise OSError('synthetic npz write failure')
        return real_replace(src, dst, *a, **k)

    d = tmp_path / 'art'
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(os, 'replace', failing_replace)
        with pytest.raises(OSError, match='synthetic npz write failure'):
            s.write(d)
    assert not (d / 'manifest.json').exists()
    with pytest.raises(ValueError, match='manifest'):
        sg.read(d)
    # no manifest at all: refused
    e = tmp_path / 'none'
    e.mkdir()
    with pytest.raises(ValueError):
        sg.read(e)


def test_c11_tampering_refused(tmp_path, base_artifact):
    src, man, s = base_artifact

    def copy(name):
        d = tmp_path / name
        d.mkdir()
        for p in src.iterdir():
            (d / p.name).write_bytes(p.read_bytes())
        return d

    # M9: one member hash in the manifest (file sha256 unchanged)
    d = copy('member')
    m = json.loads((d / 'manifest.json').read_text())
    m['arrays']['scatter']['sha256'] = _hx('tampered')
    (d / 'manifest.json').write_text(json.dumps(m))
    with pytest.raises(ValueError, match='scatter'):
        sg.read(d)
    # M10: the file sha256 in the manifest
    d = copy('file')
    m = json.loads((d / 'manifest.json').read_text())
    m['surrogate_sha256'] = _hx('tampered')
    (d / 'manifest.json').write_text(json.dumps(m))
    with pytest.raises(ValueError, match='sha256'):
        sg.read(d)
    # npz bytes changed, manifest unchanged
    d = copy('bytes')
    raw = bytearray((d / 'surrogate.npz').read_bytes())
    raw[len(raw)//2] ^= 0x01
    (d / 'surrogate.npz').write_bytes(bytes(raw))
    with pytest.raises(ValueError):
        sg.read(d)
    # M32: provenance edited in the manifest only
    d = copy('meta')
    m = json.loads((d / 'manifest.json').read_text())
    m['metadata']['provenance']['host'] = 'elsewhere'
    (d / 'manifest.json').write_text(json.dumps(m))
    with pytest.raises(ValueError, match='metadata'):
        sg.read(d)
    # manifest top-level label changed
    d = copy('label')
    m = json.loads((d / 'manifest.json').read_text())
    m['model_fidelity'] = 'mpact'
    (d / 'manifest.json').write_text(json.dumps(m))
    with pytest.raises(ValueError, match='V6'):
        sg.read(d)


def test_c11_member_set_must_match(tmp_path, base_artifact):
    _, man, _ = base_artifact
    # control: the test author's (non-canonical) writer is read back bitwise;
    # its labels carry the FILE sha256, which differs from the sha256 of the
    # module's canonical bytes of the same set (M36)
    parts = base_parts()
    d = pack(parts, tmp_path / 'control', man)
    file_sha = _sha((d / 'surrogate.npz').read_bytes())
    assert file_sha != build(parts).sha256 == man['surrogate_sha256']
    assert json.loads((d / 'manifest.json').read_text())['labels']['surrogate_sha256'] == file_sha
    r = sg.read(d)
    for k, v in parts['arrays'].items():
        assert _same(r.arrays()[k], np.asarray(v, dtype=bool if k == 'chi_fallback'
                                               else np.float64)), k
    assert r.sha256 == file_sha
    assert r.labels()['surrogate_sha256'] == file_sha
    # the same artifact labeled with the canonical sha256 is refused (M36)

    def canonical_label(m):
        m['labels']['surrogate_sha256'] = man['surrogate_sha256']
    with pytest.raises(ValueError, match=r'labels.*surrogate_sha256'):
        sg.read(pack(parts, tmp_path / 'canonical-label', man, edit_manifest=canonical_label))
    # M33: an extra member, listed in the manifest
    with pytest.raises(ValueError, match='extra'):
        sg.read(pack(base_parts(), tmp_path / 'extra', man,
                     extra_members={'extra': np.zeros(3)}))
    # a missing std member (absent from npz and manifest)
    p = base_parts()
    del p['arrays']['D_std']
    with pytest.raises(ValueError, match='D_std'):
        sg.read(pack(p, tmp_path / 'missing', man))
    # in the npz but not in the manifest table, and the reverse

    def drop(m):
        del m['arrays']['flux_std']
    with pytest.raises(ValueError, match='flux_std'):
        sg.read(pack(base_parts(), tmp_path / 'unlisted', man, edit_manifest=drop))

    def ghost(m):
        m['arrays']['ghost'] = dict(m['arrays']['D'])
    with pytest.raises(ValueError, match='ghost'):
        sg.read(pack(base_parts(), tmp_path / 'ghost', man, edit_manifest=ghost))
    # metadata counts must agree with the arrays (own mutant)
    p = base_parts()
    p['meta']['regions'] = 4
    with pytest.raises(ValueError, match='regions'):
        sg.read(pack(p, tmp_path / 'count', man))


def test_c11_deterministic_npz_patched_clock(tmp_path):
    """Two writes of one set under clocks a day apart give equal bytes, and
    the in-memory sha256 equals the file's (M26). The opt-in variant below
    uses the real clock."""
    s = build(base_parts())
    t0 = time.time()
    real_localtime = time.localtime
    shas = []
    for i, shift in enumerate((0.0, 86400.0 + 3.0)):
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(time, 'time', lambda: t0 + shift)
            mp.setattr(time, 'localtime',
                       lambda secs=None: real_localtime(t0 + shift if secs is None else secs))
            s2 = build(base_parts())
            s2.write(tmp_path / f'w{i}')
            shas.append((s2.sha256, _sha((tmp_path / f'w{i}' / 'surrogate.npz').read_bytes())))
    assert shas[0][0] == shas[0][1] == shas[1][0] == shas[1][1] == s.sha256
    # a member time read from any clock (time, datetime) would sit at the
    # write time; a fixed member time lies more than a day away from it
    d = tmp_path / 'clock'
    t_write = time.time()
    s.write(d)
    with zipfile.ZipFile(d / 'surrogate.npz') as zf:
        for info in zf.infolist():
            stamp = time.mktime(info.date_time + (0, 0, -1))
            assert abs(stamp - t_write) > 86400.0, (info.filename, info.date_time)


@full_only
def test_c11_deterministic_npz_real_clock(tmp_path):
    s = build(base_parts())
    s.write(tmp_path / 'a')
    time.sleep(2.1)               # zip times have a 2 s resolution
    build(base_parts()).write(tmp_path / 'b')
    a = (tmp_path / 'a' / 'surrogate.npz').read_bytes()
    assert a == (tmp_path / 'b' / 'surrogate.npz').read_bytes()
    assert _sha(a) == s.sha256


def test_c11_immutable_and_copied():
    parts = base_parts()
    s = build(parts)
    with pytest.raises(dataclasses.FrozenInstanceError):
        s.D = parts['arrays']['D']
    for k, a in s.arrays().items():
        with pytest.raises(ValueError):
            a.flat[0] = a.flat[0]
    keep = s.scatter.copy()
    parts['arrays']['scatter'][0, 1, 0] = 1.0     # the caller's array, after construction
    assert _same(s.scatter, keep)
    with pytest.raises(TypeError):
        s.provenance['host'] = 'x'


def test_c11_std_defaults_to_zeros_and_axial_optional(tmp_path):
    parts = base_parts(axial=False)
    for k in list(parts['arrays']):
        if k.endswith('_std'):
            del parts['arrays'][k]
    s = build(parts)
    arrs = s.arrays()
    assert 'axial_current' not in arrs and 'axial_current_std' not in arrs
    for k in STD_KEYS[:-1]:
        assert _same(arrs[k + '_std'], np.zeros_like(np.asarray(parts['arrays'][k], float))), k
    s.write(tmp_path / 'a')
    r = sg.read(tmp_path / 'a')
    assert r.axial_current is None
    assert _same(r.D_std, np.zeros((3, 2)))


# -- labels (A5, D13) ----------------------------------------------------------
def test_labels_d13(tmp_path):
    s = build(base_parts())
    lab = s.labels()
    assert {'generator', 'model_fidelity', 'surrogate_sha256', 'normalization',
            'approximations'} <= set(lab)
    assert lab['generator'] == 'openmc.mgxs'
    assert lab['model_fidelity'] == LABEL == sg.MODEL_FIDELITY
    assert lab['approximations'] == MY_APPROXIMATIONS
    assert isinstance(lab['normalization'], str) and lab['normalization']
    assert s.labels(normalization='unit production')['normalization'] == 'unit production'
    man = s.write(tmp_path / 'a')
    sha = _sha((tmp_path / 'a' / 'surrogate.npz').read_bytes())
    assert lab['surrogate_sha256'] == sha == man['labels']['surrogate_sha256']
    on_disk = json.loads((tmp_path / 'a' / 'manifest.json').read_text())
    assert on_disk['model_fidelity'] == on_disk['metadata']['model_fidelity'] == LABEL
    assert on_disk['labels']['model_fidelity'] == LABEL
    assert on_disk['labels']['approximations'] == MY_APPROXIMATIONS
    assert sg.read(tmp_path / 'a').labels()['surrogate_sha256'] == sha


def test_default_label_and_approximations_are_d13():
    parts = base_parts()
    del parts['meta']['model_fidelity'], parts['meta']['approximations']
    s = build(parts)
    assert s.model_fidelity == LABEL
    approx = list(s.approximations)
    assert len(approx) == 9
    for i, (text, words) in enumerate(zip(approx, CARD_D13_KEYWORDS), start=1):
        assert text.startswith(f'({i})'), text
        for w in words:
            assert w in text, (i, w, text)
    assert s.labels()['approximations'] == approx


# -- C1.2 refusals ----------------------------------------------------------------
def _a(key, fn):
    def mut(p):
        p['arrays'][key] = fn(np.array(p['arrays'][key], copy=True))
    return mut


def _set(key, idx, val):
    def f(a):
        a = a.astype(type(val)) if isinstance(val, complex) else a
        a[idx] = val
        return a
    return _a(key, f)


def _meta(key, val):
    def mut(p):
        p['meta'][key] = val
    return mut


def _prov_set(key, val):
    def mut(p):
        p['meta']['provenance'][key] = val
    return mut


def _prov_del(key):
    def mut(p):
        del p['meta']['provenance'][key]
    return mut


def _both(*fns):
    def mut(p):
        for f in fns:
            f(p)
    return mut


def _xz(nx_edges, keep_axial=False):
    def mut(p):
        p['meta']['layout'] = 'xz'
        p['arrays']['x_edges_cm'] = np.array(nx_edges)
        if not keep_axial:
            del p['arrays']['axial_current'], p['arrays']['axial_current_std']
    return mut


NAN, INF = float('nan'), float('inf')
REFUSALS = [
    # V1 shapes
    ('V1-D-1d', r'\bV1\b', _a('D', lambda a: a[0])),
    ('V1-sigma_a-cols', r'\bV1\b', _a('sigma_a', lambda a: np.hstack([a, a[:, :1]]))),
    ('V1-scatter-2d', r'\bV1\b', _a('scatter', lambda a: a[:, :, 0])),
    ('V1-scatter-GGR', r'\bV1\b', _a('scatter', lambda a: a.transpose(1, 2, 0))),
    ('V1-beta-cols', r'\bV1\b', _a('beta', lambda a: np.hstack([a, a[:, :1]]))),
    ('V1-chi_delayed-rows', r'\bV1\b', _a('chi_delayed', lambda a: np.vstack([a, a[:1]]))),
    ('V1-beta_region', r'\bV1\b', _a('beta_region', lambda a: a[:, :, 0])),
    ('V1-lambda_region', r'\bV1\b', _a('lambda_region', lambda a: np.hstack([a, a[:, :1]]))),
    ('V1-flux', r'\bV1\b', _a('flux', lambda a: a[:, 0])),
    ('V1-fission_production', r'\bV1\b', _a('fission_production', lambda a: a[:2])),
    ('V1-chi_fallback', r'\bV1\b', _a('chi_fallback', lambda a: np.append(a, False))),
    ('V1-z_edges', r'\bV1\b', _a('z_edges_cm', lambda a: a[:-1])),
    ('V1-group_edges-count', r'\bV1\b', _a('group_edges_ev', lambda a: a[:-1])),
    ('V1-axial_current', r'\bV1\b', _a('axial_current', lambda a: a[:-1])),
    ('V1-lambda-2d', r'\bV1\b', _a('lambda', lambda a: a[:, None])),
    ('V1-xz-count', r'\bV1\b', _xz([0.0, 5.0, 10.0])),
    ('V1-xz-axial', r'\bV1\b', _both(_xz([0.0, 5.0]), lambda p: p['arrays'].update(
        axial_current=np.zeros((4, 2)), axial_current_std=np.zeros((4, 2))))),
    ('V1-z-with-x_edges', r'\bV1\b',
     lambda p: p['arrays'].update(x_edges_cm=np.array([0.0, 1.0]))),
    ('V1-layout', r'layout', _meta('layout', 'y')),
    # V2
    ('V2-D-zero', r'\bV2\b', _set('D', (1, 0), 0.0)),
    ('V2-D-neg', r'\bV2\b', _set('D', (2, 1), -0.6)),
    ('V2-D-inf', r'\bV2\b', _set('D', (0, 1), INF)),
    ('V2-v-zero', r'\bV2\b', _set('v', (2, 1), 0.0)),
    ('V2-v-inf', r'\bV2\b', _set('v', (0, 0), INF)),
    ('V2-sigma_a-neg', r'\bV2\b', _set('sigma_a', (2, 1), -1e-3)),
    ('V2-sigma_a-inf', r'\bV2\b', _set('sigma_a', (1, 0), INF)),
    ('V2-nu_sigma_f-neg', r'\bV2\b', _set('nu_sigma_f', (1, 1), -1e-9)),
    ('V2-nu_sigma_f-inf', r'\bV2\b', _set('nu_sigma_f', (0, 0), INF)),
    ('V2-scatter-neg', r'\bV2\b', _set('scatter', (2, 0, 1), -1e-12)),
    ('V2-scatter-inf', r'\bV2\b', _set('scatter', (1, 1, 0), INF)),
    # V3 (1e-12, never renormalized): 1e-10 is 100x outside, 1e-11 10x
    ('V3-chi_prompt+1e-10', r'\bV3\b', _set('chi_prompt', 2, [0.5, 0.5 + 1e-10])),
    ('V3-chi_prompt-1e-11', r'\bV3\b', _set('chi_prompt', 2, [0.5, 0.5 - 1e-11])),
    ('V3-chi_prompt+1e-6', r'\bV3\b', _set('chi_prompt', 0, [0.97, 0.03 + 1e-6])),
    ('V3-chi_prompt-neg', r'\bV3\b', _set('chi_prompt', 1, [1.25, -0.25])),
    ('V3-chi_delayed+1e-10', r'\bV3\b', _set('chi_delayed', 1, [0.8, 0.2 + 1e-10])),
    ('V3-chi_delayed-neg', r'\bV3\b', _set('chi_delayed', 0, [-0.5, 1.5])),
    # V4
    ('V4-beta-neg', r'\bV4\b', _set('beta', (1, 0), -1e-6)),
    ('V4-beta-inf', r'\bV[24]\b', _set('beta', (0, 1), INF)),
    ('V4-beta-group-sum', r'less than one in every group',
     _set('beta', (slice(None), 0), [0.5, 0.5])),
    ('V4-lambda-zero', r'\bV4\b', _set('lambda', 0, 0.0)),
    ('V4-lambda-neg', r'\bV4\b', _set('lambda', 0, -0.0124)),
    ('V4-lambda-inf', r'\bV[24]\b', _set('lambda', 1, INF)),
    ('V4-lambda-equal', r'\bV4\b', _set('lambda', 1, 0.0124)),
    ('V4-lambda-decreasing', r'\bV4\b', _a('lambda', lambda a: a[::-1].copy())),
    # V5
    ('V5-increasing', r'\bV5\b', _a('group_edges_ev', lambda a: a[::-1].copy())),
    ('V5-equal', r'\bV5\b', _set('group_edges_ev', 1, 2.0e+7)),
    ('V5-negative', r'\bV5\b', _set('group_edges_ev', 2, -1.0)),
    ('V5-inf', r'\bV5\b', _set('group_edges_ev', 0, INF)),
    # V6
    *[(f'V6-{i}', r'\bV6\b', _meta('model_fidelity', val)) for i, val in enumerate((
        'diffusion surrogate', 'Diffusion_Surrogate', 'diffusion_surrogate ',
        ' diffusion_surrogate', 'diffusion_surrogate_v2', 'mpact', 'MPACT',
        'multigroup_transport_random_ray', 'continuous_energy_monte_carlo', '', None))],
    # V7
    *[(f'V7-missing-{k}', r'\bV7\b', _prov_del(k)) for k in CARD_PROVENANCE_KEYS],
    *[(f'V7-{k}-{j}', r'\bV7\b', _prov_set(k, bad)) for k in CARD_SHA_KEYS
      for j, bad in enumerate((_hx(k).upper(), _hx(k)[:63], _hx(k) + '0',
                               'g' + _hx(k)[1:], ' ' + _hx(k)[1:], 12345))],
    ('V7-statepoint-empty', r'\bV7\b', _both(_prov_set('statepoint_sha256', []),
                                             _prov_set('seeds', []))),
    ('V7-statepoint-upper', r'\bV7\b', _prov_set('statepoint_sha256',
                                                 [_hx('sp0'), _hx('sp1').upper()])),
    ('V7-statepoint-short', r'\bV7\b', _prov_set('statepoint_sha256',
                                                 [_hx('sp0'), _hx('sp1')[:-1]])),
    ('V7-statepoint-str', r'\bV7\b', _prov_set('statepoint_sha256', _hx('sp0'))),
    ('V7-seeds-count', r'\bV7\b', _prov_set('seeds', [2101])),
    ('V7-seeds-float', r'\bV7\b', _prov_set('seeds', [2101, 2102.0])),
    ('V7-seeds-bool', r'\bV7\b', _prov_set('seeds', [2101, True])),
    ('V7-generator-empty', r'\bV7\b', _prov_set('generator', '')),
    # V8
    ('V8-D_std-neg', r'\bV8\b', _set('D_std', (0, 0), -1e-9)),
    ('V8-D_std-inf', r'\bV8\b', _set('D_std', (2, 1), INF)),
    ('V8-D_std-shape-G', r'\bV8\b', _a('D_std', lambda a: a[0])),
    ('V8-D_std-shape-G+1', r'\bV8\b', _a('D_std', lambda a: np.hstack([a, a[:, :1]]))),
    ('V8-scatter_std-shape', r'\bV8\b', _a('scatter_std', lambda a: a[:, :, 0])),
    ('V8-lambda_std-neg', r'\bV8\b', _set('lambda_std', 1, -1e-6)),
    ('V8-beta_region_std-inf', r'\bV8\b', _set('beta_region_std', (1, 1, 1), INF)),
    ('V8-axial_current_std-neg', r'\bV8\b', _set('axial_current_std', (3, 0), -1e-6)),
    ('V8-fission_production_std-shape', r'\bV8\b',
     _a('fission_production_std', lambda a: a[:, None])),
    # V9
    ('V9-no-fission', r'\bV9\b', _a('nu_sigma_f', lambda a: np.zeros_like(a))),
    # V10: any NaN, std arrays included
    *[(f'V10-{k}', r'\bV10\b', _set(k, (0,)*np.ndim(base_parts()['arrays'][k]), NAN))
      for k in ('D', 'v', 'sigma_a', 'sigma_t', 'nu_sigma_f', 'chi_prompt', 'scatter',
                'flux', 'fission_production', 'beta', 'chi_delayed', 'lambda',
                'beta_region', 'lambda_region', 'axial_current', 'group_edges_ev',
                'z_edges_cm', 'D_std', 'scatter_std', 'flux_std', 'lambda_std',
                'axial_current_std')],
    # card call 6: the implementer's further refusals
    *[(f'x-{k}-{j}', re.escape(k), _set(k, (1,)*np.ndim(base_parts()['arrays'][k]), bad))
      for k in ('sigma_t', 'flux', 'fission_production', 'beta_region', 'lambda_region')
      for j, bad in enumerate((-1e-9, INF))],
    ('x-axial_current-inf', r'axial_current', _set('axial_current', (1, 1), -INF)),
    ('x-z_edges-equal', r'z_edges_cm', _set('z_edges_cm', 2, -34.0)),
    ('x-z_edges-decreasing', r'z_edges_cm', _a('z_edges_cm', lambda a: a[::-1].copy())),
    ('x-z_edges-inf', r'z_edges_cm', _set('z_edges_cm', 3, INF)),
    ('x-x_edges-decreasing', r'x_edges_cm', _xz([1.0, 0.0])),
    ('x-D-complex', r'real', _set('D', (0, 0), 1.4 + 0j)),
    ('x-chi_fallback-int', r'bool', _a('chi_fallback', lambda a: a.astype(np.int64))),
    ('x-group_structure-empty', r'group_structure', _meta('group_structure', '')),
    ('x-approximations-empty', r'approximations', _meta('approximations', [])),
    ('x-provenance-nan', r'NaN', lambda p: p['meta']['provenance']['truncation'].update(
        dropped_flux_fraction=[NAN, 2.5e-4])),
]


@pytest.mark.parametrize('case', REFUSALS, ids=[c[0] for c in REFUSALS])
def test_c12_refusal_in_memory(case):
    _, pattern, mutate = case
    p = base_parts()
    mutate(p)
    with pytest.raises(ValueError, match=pattern):
        build(p)


def _refusal_class(cid: str) -> str:
    """The rule of a ``REFUSALS`` row: ``V1`` .. ``V10``, or ``x`` (card call
    6, the implementer's further refusals)."""
    return cid.split('-')[0]


# TASK-20261130-01 P3: read() ends in the same validation as build() (the
# SurrogateSet constructor), so on disk runs the first row of each class; in
# memory runs every row.
REFUSALS_BY_CLASS = [c for i, c in enumerate(REFUSALS)
                     if _refusal_class(c[0]) not in {_refusal_class(d[0]) for d in REFUSALS[:i]}]


def test_c12_every_refusal_class_on_disk():
    """The on-disk grid holds one row of every class, the first."""
    assert [_refusal_class(c[0]) for c in REFUSALS_BY_CLASS] == [
        'V1', 'V2', 'V3', 'V4', 'V5', 'V6', 'V7', 'V8', 'V9', 'V10', 'x']
    assert {_refusal_class(c[0]) for c in REFUSALS} == {_refusal_class(c[0])
                                                        for c in REFUSALS_BY_CLASS}


@pytest.mark.parametrize('case', REFUSALS_BY_CLASS, ids=[c[0] for c in REFUSALS_BY_CLASS])
def test_c12_refusal_on_disk(case, tmp_path, base_artifact):
    """The same mutation on an artifact the test author packs (hashes
    recomputed, so only the validation can refuse), once per class."""
    _, pattern, mutate = case
    _, man, _ = base_artifact
    p = base_parts()
    mutate(p)
    d = pack(p, tmp_path / 'm', man)
    with pytest.raises(ValueError, match=pattern):
        sg.read(d)


def test_c12_one_group_chi_prompt_exactly_one(tmp_path, base_artifact):
    """G = 1: chi_prompt exactly 1.0 (flowing's rule, card call 6); 1 - 1e-13
    lies inside the 1e-12 sum rule and is refused all the same."""
    def one_group(chi):
        p = base_parts(axial=False)
        a = p['arrays']
        for k in ('D', 'v', 'sigma_a', 'sigma_t', 'nu_sigma_f', 'flux'):
            a[k] = a[k][:, :1].copy()
        a['chi_prompt'] = np.full((3, 1), chi)
        a['scatter'] = np.zeros((3, 1, 1))
        a['beta'] = a['beta'][:, :1].copy()
        a['chi_delayed'] = np.ones((2, 1))
        a['beta_region'] = a['beta_region'][:, :, :1].copy()
        a['group_edges_ev'] = np.array([2.0e+7, 1.0e-5])
        for k in list(a):
            if k.endswith('_std'):
                del a[k]
        return p
    build(one_group(1.0))
    for bad in (1.0 - 1e-13, 1.0 + 2.0**-52):
        p = one_group(bad)
        with pytest.raises(ValueError, match=r'\bV3\b'):
            build(p)
        _, man, _ = base_artifact
        d = pack(p, tmp_path / f'g1-{bad!r}', man)
        with pytest.raises(ValueError, match=r'\bV3\b'):
            sg.read(d)


def test_c12_acceptances_far_inside_the_rules(tmp_path):
    """Valid edge data constructs, round trips and is stored unrenormalized:
    a reflector beside fuel (V9 needs one fissile region), per-group beta
    0.4 + 0.4 in each group (V4 is per group, not over groups), chi sums
    off by 1e-13 (V3, 10x inside), upscatter, zero lambda_region where a
    region has no fission, the label given literally."""
    p = base_parts()
    p['arrays']['beta'] = np.array([[0.4, 0.4], [0.4, 0.4]])
    p['arrays']['beta_std'] = np.zeros((2, 2))
    p['arrays']['chi_prompt'][2] = [0.5, 0.5 + 1e-13]
    p['arrays']['chi_delayed'][1] = [0.8 - 1e-13, 0.2]
    p['meta']['model_fidelity'] = 'diffusion_surrogate'
    s = build(p)
    assert np.all(s.nu_sigma_f[1] == 0) and np.any(s.nu_sigma_f > 0)
    assert s.scatter[2, 0, 1] == 1.0e-5
    for k in ('chi_prompt', 'chi_delayed', 'beta', 'lambda_region'):
        assert _same(s.arrays()[k], p['arrays'][k]), k
    s.write(tmp_path / 'a')
    r = sg.read(tmp_path / 'a')
    assert _same(r.chi_prompt, p['arrays']['chi_prompt'])
    assert _same(r.chi_delayed, p['arrays']['chi_delayed'])
    # one family, beta = [0.6, 0.6]: 1.2 over the groups, 0.6 per group
    q = base_parts()
    q['arrays']['beta'] = np.array([[0.6, 0.6], [1e-3, 1e-3]])
    build(q)


def test_c12_xz_layout_valid_and_adapters_refuse():
    p = base_parts()
    _xz([0.0, 5.0])(p)                 # Nx = 1, Nz = 3 = R
    s = build(p)
    assert s.layout == 'xz' and _same(s.x_edges_cm, np.array([0.0, 5.0]))
    for call in (lambda: s.regions(1.0), lambda: s.cell_arrays(2, 1.0),
                 lambda: s.basis_state(slab_1d(44.0, 4), np.ones((2, 4)), 1.0)):
        with pytest.raises(ValueError, match='z'):
            call()


# -- C1.3 adapter identity (msr_2g_flowing.yaml) -------------------------------------
def test_c13_medium_dict_key_by_key_and_group_arrays():
    parts, mat = yaml_parts()
    s = build(parts)
    med = mat['medium']
    reg = s.regions(med['u'])
    assert len(reg) == 1
    assert (reg[0]['x0'], reg[0]['x1']) == (0.0, 100.0)
    a1 = reg[0]['medium']
    assert set(a1) == set(med)
    for k in med:
        _same_tree(a1[k], med[k], k)
    ga, gy = flowing._group_arrays(a1), flowing._group_arrays(med)
    assert set(ga) == set(gy)
    for k in gy:
        if isinstance(gy[k], np.ndarray):
            assert _same(ga[k], gy[k]), k
        else:
            assert type(ga[k]) is type(gy[k]) and ga[k] == gy[k], k
    _same_tree(s.precursors(), mat['precursors'], 'precursors')


@pytest.mark.parametrize('kw', [
    dict(omega=10.0),
    dict(omega=0.0),
    dict(omega=10.0, loop_time_s=8.0, loop_transfer_ratio=0.9, left='zero_flux',
         right='vacuum'),
], ids=['omega10-reflecting', 'steady', 'omega10-loop-zero_flux-vacuum'])
def test_c13_coupled_block_bitwise(kw):
    parts, mat = yaml_parts()
    s = build(parts)
    u = mat['medium']['u']
    mesh = slab_1d(100, 20)
    A_s = np.asarray(flowing.coupled_block(mesh, s.regions(u)[0]['medium'], s.precursors(),
                                           **kw).todense())
    A_y = np.asarray(flowing.coupled_block(mesh, mat['medium'], mat['precursors'],
                                           **kw).todense())
    assert A_s.shape == (20*(2 + 1),)*2
    assert _same(A_s, A_y)
    # A2 on the same slab: cell_arrays(20, u) + uniform_scatter() through
    # coupled_block_arrays gives the same block, bitwise
    c = s.cell_arrays(20, u)
    assert _same(c['mesh'].cell_centers, mesh.cell_centers)
    assert _same(c['mesh'].cell_widths, mesh.cell_widths)
    assert c['mesh'].length == mesh.length
    A_c = np.asarray(flowing.coupled_block_arrays(
        c['mesh'], c['D'], c['v'], c['sigma_a'], c['nu_sigma_f'], c['u'], s.precursors(),
        scatter=s.uniform_scatter(), groups=c['groups'], chi_prompt=c['chi_prompt'],
        **kw).todense())
    assert _same(A_c, A_y)


# -- C1.4 YAML round trip -------------------------------------------------------------
_UNSIGNED = re.compile(r'[0-9]e[0-9]')


def _yaml_round_trip(s, r, u, tmp_path):
    text = s.material_yaml(r, u=u)
    assert _UNSIGNED.search(text) is None, _UNSIGNED.search(text)
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / f'r{r}.yaml'
    path.write_text(text)
    loaded = config.load_yaml(path)
    config.validate(loaded, 'material_set')
    want = s.material_set(r, u=u)
    config.validate(want, 'material_set')
    _same_tree(loaded, want)
    return text, loaded


def test_c14_yaml_of_msr_2g_set(tmp_path):
    parts, mat = yaml_parts()
    s = build(parts)
    text, loaded = _yaml_round_trip(s, 0, mat['medium']['u'], tmp_path)
    for k in ('groups', 'units', 'medium', 'precursors'):
        _same_tree(loaded[k], mat[k], k)
    header = [ln for ln in text.splitlines() if ln.startswith('#')]
    head = '\n'.join(header)
    assert LABEL in head and 'openmc.mgxs' in head
    m = re.search(r'\b([0-9A-F]{64})\b', head)
    assert m is not None and m.group(1) == m.group(1).upper()
    s.write(tmp_path / 'art')
    assert m.group(1).lower() == _sha((tmp_path / 'art' / 'surrogate.npz').read_bytes())
    # card call 2: u defaults to 0.0
    assert s.material_set(0)['medium']['u'] == 0.0
    t0 = config.load_yaml(_write(tmp_path / 'u0.yaml', s.material_yaml(0)))
    _same_tree(t0['medium']['u'], 0.0)


def _write(path, text):
    path.write_text(text)
    return path


def _tricky_set(values, G=12, n_prec=2):
    """One region, G groups, D, v, sigma_a and nu_sigma_f taken from values
    (positive finite doubles)."""
    vals = np.asarray(values, dtype=float).reshape(4, G)
    p = base_parts(axial=False)
    a = p['arrays']
    a.clear()
    a.update(D=vals[0:1], v=vals[1:2], sigma_a=vals[2:3], sigma_t=np.ones((1, G)),
             nu_sigma_f=vals[3:4], chi_prompt=np.eye(1, G), scatter=np.zeros((1, G, G)),
             flux=np.ones((1, G)), fission_production=np.ones(1),
             beta=np.full((n_prec, G), 6.5e-5), chi_delayed=np.tile(np.eye(1, G), (n_prec, 1)),
             **{'lambda': np.array([1e-05, 3.0e+16][:n_prec])},
             beta_region=np.full((1, n_prec, G), 1e-05), lambda_region=np.full((1, n_prec), 0.1),
             chi_fallback=np.array([False]), group_edges_ev=np.geomspace(2e7, 1e-5, G + 1),
             z_edges_cm=np.array([1.0e-05, 1.8e+16]))
    a['scatter'][0, 1, 0] = 1e-05
    a['scatter'][0, 0, G - 1] = 1.0/3.0
    return build(p)


TRICKY = [1e-05, 1.8e+16, 1e+16, 1e+22, 1.0/3.0, 0.1 + 0.2, 5e-324, 2.0**-1022,
          1.7976931348623157e+308, 123456789012345678.0, 6.5e-05, 20.0, 1.0, 3.0e-7,
          9.999999999999999e+15, 1e+15]


def test_c14_signed_exponents_and_bitwise_doubles(tmp_path):
    vals = (TRICKY*4)[:48]
    s = _tricky_set(vals)
    for u in (0.0, 1e-08, 2.5e+16):
        text, loaded = _yaml_round_trip(s, 0, u, tmp_path / f'u{u!r}')
        for k, row in zip(('D', 'v', 'sigma_a', 'nu_sigma_f'), np.reshape(vals, (4, 12))):
            assert _same(np.array(loaded['medium'][k]), row), k
    assert 'e+16' in text and 'e-05' in text      # exponents present, and signed


def test_c14_multiregion_set_regions(tmp_path):
    s = build(base_parts())
    for r in (0, 2):                             # region 2 carries upscatter
        _, loaded = _yaml_round_trip(s, r, 1e-08, tmp_path / f'r{r}')
        _same_tree(loaded['medium']['scatter'], base_parts()['arrays']['scatter'][r].tolist())
        _same_tree(loaded['medium']['chi_prompt'],
                   base_parts()['arrays']['chi_prompt'][r].tolist())
        _same_tree(loaded['precursors'], s.precursors())


def test_c14_no_precursors(tmp_path):
    p = base_parts(axial=False)
    a = p['arrays']
    for k in ('beta', 'chi_delayed', 'beta_std', 'chi_delayed_std'):
        a[k] = np.zeros((0, 2))
    a['lambda'], a['lambda_std'] = np.zeros(0), np.zeros(0)
    a['beta_region'], a['beta_region_std'] = np.zeros((3, 0, 2)), np.zeros((3, 0, 2))
    a['lambda_region'], a['lambda_region_std'] = np.zeros((3, 0)), np.zeros((3, 0))
    s = build(p)
    assert s.precursors() == []
    _, loaded = _yaml_round_trip(s, 0, 20.0, tmp_path)
    assert loaded['precursors'] == []


def _random_doubles(n, seed):
    rng = np.random.default_rng(seed)
    bits = rng.integers(1, 0x7FF0000000000000, size=n, dtype=np.uint64)
    return bits.view(np.float64)


@pytest.mark.parametrize('n', [pytest.param(600, id='default'),
                               pytest.param(20016, id='full', marks=full_only)])
def test_c14_random_doubles_round_trip(n, tmp_path):
    vals = _random_doubles(n, 20261015)
    for i in range(0, n, 48):
        chunk = vals[i:i+48]
        if chunk.size < 48:
            break
        s = _tricky_set(chunk)
        text = s.material_yaml(0, u=float(chunk[0]))
        assert _UNSIGNED.search(text) is None
        loaded = config.load_yaml(_write(tmp_path / 'r.yaml', text))
        config.validate(loaded, 'material_set')
        _same_tree(loaded, s.material_set(0, u=float(chunk[0])))


def test_c14_material_set_refusals_name_the_schema_rule():
    s = build(base_parts())
    with pytest.raises(ValueError, match='exclusiveMinimum'):
        s.material_set(1)                  # the reflector: nu_sigma_f = 0
    with pytest.raises(ValueError, match='exclusiveMinimum'):
        s.material_yaml(1)
    p = base_parts()
    p['arrays']['sigma_a'][0, 1] = 0.0
    with pytest.raises(ValueError, match='exclusiveMinimum'):
        build(p).material_set(0)
    s.material_set(0)
    s.material_set(2)
    for bad in (3, -1, 1.0, True):
        with pytest.raises(ValueError):
            s.material_set(bad)
    # G = 13: the schema's groups maximum 12
    s13 = _tricky_set(np.full(52, 0.5), G=13)
    with pytest.raises(ValueError, match=r'maximum 12'):
        s13.material_set(0)
    _tricky_set(np.full(48, 0.5), G=12).material_set(0)
    # 13 families: precursors maxItems 12
    p = base_parts(axial=False)
    a = p['arrays']
    a['beta'], a['chi_delayed'] = np.full((13, 2), 1e-4), np.tile([0.9, 0.1], (13, 1))
    a['lambda'] = np.arange(1, 14)*0.01
    a['beta_region'], a['lambda_region'] = np.full((3, 13, 2), 1e-4), np.full((3, 13), 0.01)
    for k in ('beta', 'chi_delayed', 'lambda', 'beta_region', 'lambda_region'):
        a[k + '_std'] = np.zeros_like(a[k])
    with pytest.raises(ValueError, match='maxItems 12'):
        build(p).material_set(0)


# -- C1.5 basis ------------------------------------------------------------------------
def _phi0(G, n):
    x = (np.arange(n) + 0.5)/n
    return np.vstack([np.sin(np.pi*x)*(1.0 + 0.3*g) + 0.05 for g in range(G)])


def _assert_basis_equal(b, ref):
    for k in ('D', 'v', 'sigma_a', 'nu_sigma_f', 'scatter', 'phi0', 'chi_prompt'):
        assert _same(getattr(b, k), getattr(ref, k)), k
    assert type(b.u) is float and _same(b.u, ref.u)
    assert b.G == ref.G
    _same_tree([dict(p) for p in b.precursors], [dict(p) for p in ref.precursors])
    for k in ('cell_centers', 'cell_widths'):
        assert _same(getattr(b.mesh, k), getattr(ref.mesh, k)), k
    assert b.mesh.length == ref.mesh.length


def test_c15_basis_state_bitwise_and_noise_kernel():
    parts, mat = yaml_parts()
    s = build(parts)
    med, G, n = mat['medium'], mat['groups'], 10
    mesh = slab_1d(100, n)
    phi0 = _phi0(G, n)
    u = med['u']
    b = s.basis_state(mesh, phi0, u)
    cells = {k: np.repeat(np.array(med[k], dtype=float)[:, None], n, axis=1)
             for k in ('D', 'v', 'sigma_a', 'nu_sigma_f', 'chi_prompt')}
    ref = mpact.BasisState(mesh, cells['D'], cells['v'], cells['sigma_a'],
                           cells['nu_sigma_f'], u, np.array(med['scatter']), phi0,
                           mat['precursors'], chi_prompt=cells['chi_prompt'])
    _assert_basis_equal(b, ref)
    for pg, rg in ((0, 0), (1, 1), (1, 0)):
        kb = mpact.noise_kernel(b, [1.0, 100.0], pert_group=pg, response_group=rg)
        kr = mpact.noise_kernel(ref, [1.0, 100.0], pert_group=pg, response_group=rg)
        assert kb['kernel'].shape == (2, n, n)
        assert np.all(np.isfinite(kb['kernel'])) and np.abs(kb['kernel']).max() > 0
        assert _same(kb['kernel'], kr['kernel']), (pg, rg)
        assert _same(kb['omega'], kr['omega'])


def _region_of(x_edges, centers):
    """Region of each cell by its centre: the number of interior region
    edges below the centre."""
    return np.array([int(np.sum(x_edges[1:-1] < c)) for c in centers])


def test_c15_basis_state_multiregion_cell_map():
    s = build(base_parts(uniform_scatter=True))
    x = np.array([0.0, 6.0, 18.0, 44.0])
    mesh = slab_1d(44.0, 22)                      # 2 cm cells: 3, 6 and 13 per region
    reg = _region_of(x, mesh.cell_centers)
    assert np.bincount(reg).tolist() == [3, 6, 13]
    phi0 = _phi0(2, 22)
    b = s.basis_state(mesh, phi0, 1e-8)
    P = base_parts(uniform_scatter=True)['arrays']
    for k in ('D', 'v', 'sigma_a', 'nu_sigma_f', 'chi_prompt'):
        assert _same(getattr(b, k), np.ascontiguousarray(P[k][reg].T)), k
    assert _same(b.scatter, P['scatter'][0])
    assert b.u == 1e-8
    _same_tree(b.precursors, s.precursors())
    # a non-uniform mesh whose faces are on the region edges
    w = np.array([1.5, 4.5, 4.0, 8.0, 26.0])
    m2 = Mesh1D(np.cumsum(w) - w/2, w, 44.0)
    b2 = s.basis_state(m2, _phi0(2, 5), 1.0)
    assert _same(b2.D, np.ascontiguousarray(P['D'][[0, 0, 1, 1, 2]].T))


def test_c15_basis_state_refusals():
    s = build(base_parts(uniform_scatter=True))
    # a cell straddling a region edge (x = 6 cm inside [5.5, 11])
    with pytest.raises(ValueError, match='straddles'):
        s.basis_state(slab_1d(44.0, 8), _phi0(2, 8), 1.0)
    # card call 7: faces within 1e-9 L of an edge count as on it (L = 44 cm);
    # pinned at 0.1x (accepted) and 10x (refused) that tolerance
    for d, ok in ((0.1e-9*44.0, True), (10e-9*44.0, False)):
        w = np.array([6.0 + d, 12.0 - d, 26.0])
        m = Mesh1D(np.cumsum(w) - w/2, w, 44.0)
        if ok:
            b = s.basis_state(m, _phi0(2, 3), 1.0)
            assert _same(b.D, np.ascontiguousarray(base_parts()['arrays']['D'].T))
        else:
            with pytest.raises(ValueError, match='straddles'):
                s.basis_state(m, _phi0(2, 3), 1.0)
    # the mesh must span the slab
    with pytest.raises(ValueError):
        s.basis_state(slab_1d(40.0, 20), _phi0(2, 20), 1.0)
    with pytest.raises(ValueError):
        s.basis_state(object(), _phi0(2, 20), 1.0)
    # regions with different scatter: no uniform scatter, no basis (M20)
    t = build(base_parts())
    with pytest.raises(ValueError, match='scatter'):
        t.uniform_scatter()
    with pytest.raises(ValueError, match='scatter'):
        t.basis_state(slab_1d(44.0, 22), _phi0(2, 22), 1.0)
    # one region differing in one entry only, the last region
    p = base_parts(uniform_scatter=True)
    p['arrays']['scatter'][2, 1, 0] = np.nextafter(8.3e-3, 1.0)
    with pytest.raises(ValueError):
        build(p).uniform_scatter()
    assert _same(s.uniform_scatter(), base_parts(uniform_scatter=True)['arrays']['scatter'][0])


# -- C1.6 orientation, and the A1/A2 adapters ------------------------------------------
def test_c16_downscatter_kept_at_1_0():
    p = base_parts(axial=False)
    a = p['arrays']
    a['scatter'] = np.array([[[0.0, 0.0], [8.3e-3, 0.0]], [[0.0, 0.0], [9.1e-3, 0.0]],
                             [[0.0, 0.0], [7.7e-3, 0.0]]])
    a['scatter_std'] = np.zeros((3, 2, 2))
    s = build(p)
    for r, reg in enumerate(s.regions(1.0)):
        S = reg['medium']['scatter']
        assert S[1][0] == a['scatter'][r, 1, 0] > 0 and S[0][1] == 0.0, r
    c = s.cell_arrays(4, 1.0)
    assert c['scatter'].shape == (2, 2, 12)
    assert _same(c['scatter'][1, 0], np.repeat(a['scatter'][:, 1, 0], 4))
    assert np.all(c['scatter'][0, 1] == 0.0)
    # upscatter is accepted and stays at [0, 1]
    p['arrays']['scatter'][1, 0, 1] = 2.0e-4
    s2 = build(p)
    assert s2.regions(1.0)[1]['medium']['scatter'][0][1] == 2.0e-4
    assert _same(s2.cell_arrays(1, 1.0)['scatter'][0, 1], np.array([0.0, 2.0e-4, 0.0]))
    # increasing group edges are refused
    p['arrays']['group_edges_ev'] = np.array([1.0e-5, 0.625, 2.0e+7])
    with pytest.raises(ValueError, match=r'\bV5\b'):
        build(p)


def test_a1_regions_and_precursors():
    P = base_parts()['arrays']
    s = build(base_parts())
    regs = s.regions(2.5)
    x = [0.0, 6.0, 18.0, 44.0]                 # x = z - z_lo, z_lo = -40 cm
    assert [(r['x0'], r['x1']) for r in regs] == list(zip(x[:-1], x[1:]))
    assert all(type(r['x0']) is float and type(r['x1']) is float for r in regs)
    for i, r in enumerate(regs):
        med = r['medium']
        assert set(med) == {'D', 'v', 'sigma_a', 'nu_sigma_f', 'u', 'scatter', 'chi_prompt'}
        for k in ('D', 'v', 'sigma_a', 'nu_sigma_f', 'chi_prompt', 'scatter'):
            _same_tree(med[k], P[k][i].tolist(), f'{i}.{k}')
        _same_tree(med['u'], 2.5)
        flowing._group_arrays(med)
    assert regs[0]['medium']['chi_prompt'] != P['chi_delayed'][0].tolist()
    prec = s.precursors()
    assert len(prec) == 2
    for i, q in enumerate(prec):
        assert set(q) == {'beta', 'chi', 'lambda'}
        _same_tree(q['beta'], P['beta'][i].tolist(), f'beta{i}')     # fissioning group
        _same_tree(q['chi'], P['chi_delayed'][i].tolist(), f'chi{i}')
        _same_tree(q['lambda'], float(P['lambda'][i]), f'lambda{i}')  # not lambda_region
    for bad in (-1.0, INF, NAN):
        with pytest.raises(ValueError):
            s.regions(bad)


def test_a2_cell_arrays():
    P = base_parts()['arrays']
    s = build(base_parts())
    m = 2
    c = s.cell_arrays(m, 3.0)
    reg = np.repeat(np.arange(3), m)
    mesh = c['mesh']
    assert mesh.n_cells == 6 and mesh.length == 44.0
    assert _same(mesh.cell_widths, np.array([3.0, 3.0, 6.0, 6.0, 13.0, 13.0]))
    assert _same(mesh.cell_centers, np.array([1.5, 4.5, 9.0, 15.0, 24.5, 37.5]))
    assert _same(_region_of(np.array([0.0, 6.0, 18.0, 44.0]), mesh.cell_centers), reg)
    for k in ('D', 'v', 'sigma_a', 'nu_sigma_f', 'chi_prompt'):
        assert _same(c[k], np.ascontiguousarray(P[k][reg].T)), k
    want = np.stack([P['scatter'][r] for r in reg], axis=-1)     # [to, from, cell]
    assert _same(c['scatter'], want)
    assert c['scatter'][1, 0, 3] == 9.1e-3 and c['scatter'][0, 1, 5] == 1.0e-5
    assert c['u'] == 3.0 and c['groups'] == 2
    assert _same(np.asarray(c['region']), reg)
    # every m of D6
    for mm in (1, 4, 8):
        cm = s.cell_arrays(mm, 0.0)
        assert cm['mesh'].n_cells == 3*mm
        assert _same(cm['mesh'].cell_widths, np.repeat(np.array([6.0, 12.0, 26.0])/mm, mm))
    for bad in (0, -1, 2.0, True):
        with pytest.raises(ValueError):
            s.cell_arrays(bad, 1.0)


# -- read() hardening (REV-a524815-01, -03; REV-be57262-01) ------------------------------
MISSING = object()


@pytest.fixture(scope='module')
def yaml_artifact(tmp_path_factory):
    """A one-region artifact (R = 1: D has shape (1, 2), so a bool or float
    1 in a shape entry compares equal to the member's dimension)."""
    d = tmp_path_factory.mktemp('yaml') / 'art'
    s = build(yaml_parts()[0])
    man = s.write(d)
    return d, man, s


def _copy_art(src: Path, dst: Path) -> Path:
    dst.mkdir(parents=True)
    for p in src.iterdir():
        (dst / p.name).write_bytes(p.read_bytes())
    return dst


def _edit(d: Path, fn) -> Path:
    m = json.loads((d / 'manifest.json').read_text())
    fn(m)
    (d / 'manifest.json').write_text(json.dumps(m, indent=2))
    return d


def _rehash(d: Path) -> Path:
    """The manifest's file sha256 and labels.surrogate_sha256 set to the npz
    file's sha256 (hashlib), so that only the check under test can refuse."""
    sha = _sha((d / 'surrogate.npz').read_bytes())

    def fn(m):
        m['surrogate_sha256'] = sha
        m['labels']['surrogate_sha256'] = sha
    return _edit(d, fn)


def _msg(exc) -> str:
    """The message from its last artifact path on (pytest's tmp directory
    names hold the test ids, so a key could match inside the path)."""
    msg = str(exc.value)
    cut = max(msg.rfind('manifest.json'), msg.rfind('surrogate.npz'))
    return msg[cut:] if cut >= 0 else msg


def _rezip(src: Path, dst: Path, entries, edit_manifest=None) -> Path:
    """A copy of the artifact src whose npz holds entries [(name, bytes)],
    zipped by zipfile (stored), the file sha256 and labels re-hashed."""
    dst.mkdir(parents=True)
    buf = io.BytesIO()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)       # zipfile: duplicate name
        with zipfile.ZipFile(buf, 'w', compression=zipfile.ZIP_STORED) as zf:
            for name, data in entries:
                zf.writestr(name, data)
    (dst / 'surrogate.npz').write_bytes(buf.getvalue())
    (dst / 'manifest.json').write_bytes((src / 'manifest.json').read_bytes())
    if edit_manifest is not None:
        _edit(dst, edit_manifest)
    return _rehash(dst)


def _zip_patch(raw: bytes, member: str, *, crc_xor: int = 0, method: int | None = None,
               flag_or: int = 0) -> bytes:
    """One member's CRC-32 (xor), compression method or general-purpose flag
    bits patched in its central-directory entry and its local header (own
    parser of the zip layout: end record PK\\5\\6, central entries PK\\1\\2,
    local headers PK\\3\\4)."""
    b = bytearray(raw)
    eocd = raw.rfind(b'PK\x05\x06')
    n_entries, = struct.unpack_from('<H', raw, eocd + 10)
    pos, = struct.unpack_from('<I', raw, eocd + 16)
    hits = 0
    for _ in range(n_entries):
        assert raw[pos:pos+4] == b'PK\x01\x02'
        fnlen, xlen, clen = struct.unpack_from('<HHH', raw, pos + 28)
        local, = struct.unpack_from('<I', raw, pos + 42)
        if raw[pos+46:pos+46+fnlen].decode() == member:
            assert raw[local:local+4] == b'PK\x03\x04'
            for flag_at, method_at, crc_at in ((pos + 8, pos + 10, pos + 16),
                                               (local + 6, local + 8, local + 14)):
                flag, = struct.unpack_from('<H', b, flag_at)
                struct.pack_into('<H', b, flag_at, flag | flag_or)
                if method is not None:
                    struct.pack_into('<H', b, method_at, method)
                crc, = struct.unpack_from('<I', b, crc_at)
                struct.pack_into('<I', b, crc_at, crc ^ crc_xor)
            hits += 1
        pos += 46 + fnlen + xlen + clen
    assert hits == 1
    return bytes(b)


def test_read_accepts_untouched_copies(tmp_path, base_artifact, yaml_artifact):
    """Controls for the tamper tests: a byte copy, a copy with the manifest
    re-serialized and re-hashed, a no-op zip patch and the members
    re-zipped by zipfile are each read back with the same arrays."""
    def reorder_labels(m):
        m['labels'] = dict(reversed(list(m['labels'].items())))
    for i, (src, man, s) in enumerate((base_artifact, yaml_artifact)):
        entries = [(k + '.npy', v) for k, v in _zip_members(src / 'surrogate.npz').items()]
        variants = [_copy_art(src, tmp_path / f'copy{i}'),
                    _rehash(_edit(_copy_art(src, tmp_path / f'edit{i}'), reorder_labels)),
                    _rezip(src, tmp_path / f'rezip{i}', entries)]
        d = _copy_art(src, tmp_path / f'patch{i}')
        raw = (d / 'surrogate.npz').read_bytes()
        assert _zip_patch(raw, 'D.npy', crc_xor=0, method=0, flag_or=0) == raw
        variants.append(d)
        for d in variants:
            r = sg.read(d)
            for k, a in s.arrays().items():
                assert _same(r.arrays()[k], a), (d.name, k)
            assert r.sha256 == _sha((d / 'surrogate.npz').read_bytes())


LABEL_TAMPERS = [
    ('generator-space', 'generator', lambda L: L.update(generator='openmc.mgxs ')),
    ('generator-mpact', 'generator', lambda L: L.update(generator='mpact')),
    ('model_fidelity-mpact', 'model_fidelity', lambda L: L.update(model_fidelity='mpact')),
    ('model_fidelity-ce', 'model_fidelity',
     lambda L: L.update(model_fidelity='continuous_energy_monte_carlo')),
    ('sha-zero', 'surrogate_sha256', lambda L: L.update(surrogate_sha256='0'*64)),
    ('sha-upper', 'surrogate_sha256',
     lambda L: L.update(surrogate_sha256=L['surrogate_sha256'].upper())),
    ('normalization', 'normalization', lambda L: L.update(normalization='unit production')),
    ('approx-none', 'approximations', lambda L: L.update(approximations=['none'])),
    ('approx-dropped', 'approximations', lambda L: L['approximations'].pop()),
    ('approx-reordered', 'approximations', lambda L: L['approximations'].reverse()),
    ('approx-joined', 'approximations',
     lambda L: L.update(approximations='; '.join(L['approximations']))),
    ('extra-key', 'reviewed_by', lambda L: L.update(reviewed_by='x')),
    ('extra-key-null', 'reviewed_by', lambda L: L.update(reviewed_by=None)),     # V57
    *[(f'missing-{k}', k, (lambda k: lambda L: L.pop(k))(k))
      for k in ('generator', 'model_fidelity', 'surrogate_sha256', 'normalization',
                'approximations')],
]


@pytest.mark.parametrize('case', LABEL_TAMPERS, ids=[c[0] for c in LABEL_TAMPERS])
def test_read_refuses_tampered_labels(case, tmp_path, base_artifact):
    """M34, M35: each D13 label of the manifest, alone; the message names it."""
    _, key, fn = case
    src, _, _ = base_artifact
    d = _edit(_copy_art(src, tmp_path / 'a'), lambda m: fn(m['labels']))
    with pytest.raises(ValueError) as exc:
        sg.read(d)
    tail = _msg(exc)
    assert 'labels' in tail and re.search(rf'\b{key}\b', tail), tail


@pytest.mark.parametrize('block', [MISSING, None, [], 'diffusion_surrogate', 5,
                                   ['generator', 'model_fidelity']],
                         ids=['missing', 'null', 'list', 'string', 'int', 'key-list'])
def test_read_refuses_missing_or_non_mapping_labels(block, tmp_path, base_artifact):
    src, _, _ = base_artifact

    def fn(m):
        if block is MISSING:
            del m['labels']
        else:
            m['labels'] = block
    with pytest.raises(ValueError, match='labels'):
        sg.read(_edit(_copy_art(src, tmp_path / 'a'), fn))


def test_labels_generator_from_provenance(tmp_path):
    """V32: labels()['generator'] is the provenance generator (the fixtures
    elsewhere use 'openmc.mgxs'), in memory, in the manifest, after read
    and in the YAML header; a manifest naming 'openmc.mgxs' is refused."""
    gen = 'synthetic.condenser 2'
    p = base_parts()
    p['meta']['provenance']['generator'] = gen
    s = build(p)
    assert s.labels()['generator'] == gen
    man = s.write(tmp_path / 'a')
    assert man['labels']['generator'] == gen
    assert json.loads((tmp_path / 'a' / 'manifest.json').read_text())['labels']['generator'] == gen
    assert sg.read(tmp_path / 'a').labels()['generator'] == gen
    head = [ln for ln in s.material_yaml(0).splitlines() if ln.startswith('#')]
    assert any(ln.endswith(f'generator: {gen}') for ln in head)
    assert not any('openmc.mgxs' in ln for ln in head)
    d = _edit(_copy_art(tmp_path / 'a', tmp_path / 'b'),
              lambda m: m['labels'].update(generator='openmc.mgxs'))
    with pytest.raises(ValueError, match='generator'):
        sg.read(d)


def test_labels_normalization_argument():
    """V09: the normalization override must be a non-empty string."""
    s = build(base_parts())
    assert s.labels()['normalization'] == sg.DEFAULT_NORMALIZATION
    assert s.labels(normalization='per unit production')['normalization'] == \
        'per unit production'
    assert s.labels(normalization=None) == s.labels()
    for bad in ('', 5, 1.0, True, b'unit production', ['unit production'],
                {'n': 'unit production'}):
        with pytest.raises(ValueError, match='normalization'):
            s.labels(normalization=bad)


SHAPE_TAMPERS = [
    ('D-99x99', 'base', 'D', [99, 99]),
    ('D-transposed', 'base', 'D', [2, 3]),
    ('D-flat', 'base', 'D', [6]),
    ('D-extra-axis', 'base', 'D', [3, 2, 1]),
    ('D-floats', 'base', 'D', [3.0, 2.0]),
    ('D-one-float', 'base', 'D', [3, 2.0]),
    ('D-string', 'base', 'D', '[3, 2]'),
    ('D-string-items', 'base', 'D', ['3', '2']),
    ('D-null', 'base', 'D', None),
    ('D-missing', 'base', 'D', MISSING),
    ('D-mapping', 'base', 'D', {'0': 3, '1': 2}),
    ('scatter-GGR', 'base', 'scatter', [2, 2, 3]),
    ('fission_production-column', 'base', 'fission_production', [3, 1]),
    ('metadata-1', 'base', 'metadata', [1]),
    ('R1-D-bool', 'yaml', 'D', [True, 2]),
    ('R1-D-float', 'yaml', 'D', [1.0, 2]),
    ('R1-fission_production-bool', 'yaml', 'fission_production', [True]),
    ('R1-scatter-bool', 'yaml', 'scatter', [True, 2, 2]),
]
DTYPE_TAMPERS = [
    ('D-i8', 'D', '<i8'), ('D-big-endian', 'D', '>f8'), ('D-f4', 'D', '<f4'),
    ('D-name', 'D', 'float64'), ('D-f8', 'D', 'f8'), ('D-native', 'D', '=f8'),
    ('D-bool', 'D', '|b1'), ('D-null', 'D', None), ('D-int', 'D', 8),
    ('D-missing', 'D', MISSING), ('chi_fallback-f8', 'chi_fallback', '<f8'),
    ('chi_fallback-name', 'chi_fallback', 'bool'), ('metadata-U1', 'metadata', '<U1'),
]


@pytest.mark.parametrize('case', SHAPE_TAMPERS, ids=[c[0] for c in SHAPE_TAMPERS])
def test_read_refuses_false_shape_entry(case, tmp_path, base_artifact, yaml_artifact):
    """M37, M39: the arrays entry's shape is a list of ints equal to the
    member's (a bool or float 1 compares equal in Python and is refused)."""
    _, which, key, val = case
    src = (base_artifact if which == 'base' else yaml_artifact)[0]

    def fn(m):
        if val is MISSING:
            del m['arrays'][key]['shape']
        else:
            m['arrays'][key]['shape'] = val
    with pytest.raises(ValueError) as exc:
        sg.read(_edit(_copy_art(src, tmp_path / 'a'), fn))
    tail = _msg(exc)
    assert re.search(rf'\b{key}\b', tail) and 'shape' in tail, tail


@pytest.mark.parametrize('case', DTYPE_TAMPERS, ids=[c[0] for c in DTYPE_TAMPERS])
def test_read_refuses_false_dtype_entry(case, tmp_path, base_artifact):
    """M38: the arrays entry's dtype is the member's dtype.str exactly
    (an equivalent spelling such as 'float64' or '=f8' is refused too)."""
    _, key, val = case
    src = base_artifact[0]

    def fn(m):
        if val is MISSING:
            del m['arrays'][key]['dtype']
        else:
            m['arrays'][key]['dtype'] = val
    with pytest.raises(ValueError) as exc:
        sg.read(_edit(_copy_art(src, tmp_path / 'a'), fn))
    tail = _msg(exc)
    assert re.search(rf'\b{key}\b', tail) and 'dtype' in tail, tail


@pytest.mark.parametrize('name', [5, None, True, 0.0, ['surrogate.npz'], {'name': 'surrogate.npz'},
                                  'other.npz', './surrogate.npz', 'surrogate.npz ',
                                  'SURROGATE.NPZ', MISSING],
                         ids=['int', 'null', 'bool', 'float', 'list', 'mapping', 'other',
                              'dot-slash', 'trailing-space', 'upper', 'missing'])
def test_read_refuses_npz_name(name, tmp_path, base_artifact):
    """V04, M40: the manifest's npz name is checked before any path is
    joined (a ValueError, not a TypeError), and a file under the other name
    beside surrogate.npz does not help."""
    src, _, _ = base_artifact
    d = _copy_art(src, tmp_path / 'a')
    (d / 'other.npz').write_bytes((d / 'surrogate.npz').read_bytes())

    def fn(m):
        if name is MISSING:
            del m['npz']
        else:
            m['npz'] = name
    with pytest.raises(ValueError, match=r'\bnpz\b'):
        sg.read(_edit(d, fn))


@pytest.mark.parametrize('key,val', [
    ('format_version', 2), ('format_version', 0), ('format_version', '1'),
    ('format_version', None), ('format_version', MISSING), ('format_version', True),
    ('format_version', 1.0), ('format_version', [1]), ('format', 'msrnoise.surrogate2'),
    ('format', 'msrnoise.tfm'), ('format', None), ('format', MISSING)],
    ids=['fv-2', 'fv-0', 'fv-str', 'fv-null', 'fv-missing', 'fv-true', 'fv-float', 'fv-list',
         'format-2', 'format-tfm', 'format-null', 'format-missing'])
def test_read_refuses_manifest_format(key, val, tmp_path, base_artifact):
    """V05, M50: the manifest's own format and format_version, an integer
    (JSON true and 1.0 equal 1 in Python and are refused); the npz metadata
    keeps its own, only the manifest's top level is edited."""
    src, _, _ = base_artifact

    def fn(m):
        if val is MISSING:
            del m[key]
        else:
            m[key] = val
    with pytest.raises(ValueError, match='format'):
        sg.read(_edit(_copy_art(src, tmp_path / 'a'), fn))


@pytest.mark.parametrize('text', ['[1, 2]', '"msrnoise.surrogate"', 'null', '{"format": ',
                                  '[' * 100000 + ']' * 100000],
                         ids=['list', 'string', 'null', 'truncated', 'deep'])
def test_read_refuses_malformed_manifest(text, tmp_path, base_artifact):
    """M43: a manifest that is not a JSON mapping, including valid JSON
    nested beyond the recursion limit (RecursionError chained)."""
    src, _, _ = base_artifact
    d = _copy_art(src, tmp_path / 'a')
    (d / 'manifest.json').write_text(text)
    with pytest.raises(ValueError) as exc:
        sg.read(d)
    if text.startswith('[['):
        assert isinstance(exc.value.__cause__, RecursionError)


META_TAMPERS = [
    ('format', 'msrnoise.other'), ('format_version', 2), ('model_fidelity', 'mpact'),
    ('group_structure', 'CASMO-4'), ('layout', 'xz'), ('approximations', ['none']),
    ('regions', 4), ('groups', 3), ('families', 1), ('extra', 'x'),
    ('group_structure', MISSING), ('approximations', MISSING), ('families', MISSING),
]


@pytest.mark.parametrize('key,val', META_TAMPERS,
                         ids=[f'{k}-{"missing" if v is MISSING else i}'
                              for i, (k, v) in enumerate(META_TAMPERS)])
def test_read_refuses_manifest_metadata_key_by_key(key, val, tmp_path, base_artifact):
    """V43: the manifest metadata equals the npz metadata in every key, not
    only in the provenance."""
    src, _, _ = base_artifact

    def fn(m):
        if val is MISSING:
            del m['metadata'][key]
        else:
            m['metadata'][key] = val
    with pytest.raises(ValueError, match='metadata'):
        sg.read(_edit(_copy_art(src, tmp_path / 'a'), fn))


def test_read_refuses_duplicate_and_non_npy_members(tmp_path, base_artifact):
    """V45: duplicate member names and members that are not .npy."""
    src, _, s = base_artifact
    members = _zip_members(src / 'surrogate.npz')
    entries = [(k + '.npy', v) for k, v in members.items()]
    buf = io.BytesIO()
    np.lib.format.write_array(buf, 2.0*np.asarray(s.D), allow_pickle=False)
    # a hidden first copy of D.npy; zipfile reads the last, which the manifest describes
    d = _rezip(src, tmp_path / 'dup', [('D.npy', buf.getvalue())] + entries)
    with zipfile.ZipFile(d / 'surrogate.npz') as zf:
        assert zf.namelist().count('D.npy') == 2 and zf.read('D.npy') == members['D']
    with pytest.raises(ValueError, match='duplicate'):
        sg.read(d)
    # a .txt member listed in the manifest under its stem
    note = b'free text, not an array'

    def list_note(m):
        m['arrays']['notes'] = dict(sha256=_sha(note), shape=[], dtype='|S23')
    d = _rezip(src, tmp_path / 'txt-listed', entries + [('notes.txt', note)], list_note)
    with pytest.raises(ValueError, match='npy'):
        sg.read(d)
    # the same member unlisted
    with pytest.raises(ValueError):
        sg.read(_rezip(src, tmp_path / 'txt', entries + [('notes.txt', note)]))
    # a member in a subdirectory
    with pytest.raises(ValueError):
        sg.read(_rezip(src, tmp_path / 'subdir', entries[1:] + [('x/D.npy', members['D'])]))


@pytest.mark.parametrize('kw,cause', [
    (dict(crc_xor=0x1), zipfile.BadZipFile),
    (dict(crc_xor=0x80000000), zipfile.BadZipFile),
    (dict(method=99), NotImplementedError),
    (dict(flag_or=0x1), RuntimeError),
], ids=['crc-bit0', 'crc-bit31', 'method-99', 'encrypted'])
def test_read_zip_faults_are_valueerrors(kw, cause, tmp_path, base_artifact):
    """M41, M42: a corrupted CRC-32, compression method 99 and the
    encryption flag on member D.npy, the file sha256 re-hashed: zipfile's
    error (checked here without the module) is chained under a ValueError."""
    src, _, _ = base_artifact
    d = _copy_art(src, tmp_path / 'a')
    raw = (d / 'surrogate.npz').read_bytes()
    (d / 'surrogate.npz').write_bytes(_zip_patch(raw, 'D.npy', **kw))
    _rehash(d)
    with zipfile.ZipFile(d / 'surrogate.npz') as zf:
        info = zf.getinfo('D.npy')
        if 'method' in kw:
            assert info.compress_type == 99
        if 'flag_or' in kw:
            assert info.flag_bits & 0x1
        with pytest.raises(cause):
            zf.read('D.npy')
    with pytest.raises(ValueError) as exc:
        sg.read(d)
    assert isinstance(exc.value.__cause__, cause), repr(exc.value.__cause__)
    assert re.search(r'\bD\b', _msg(exc)), _msg(exc)


@pytest.mark.parametrize('data', [b'', b'PK\x03\x04 not a zip', 'half'],
                         ids=['empty', 'garbage', 'truncated'])
def test_read_not_a_zip_is_valueerror(data, tmp_path, base_artifact):
    src, _, _ = base_artifact
    d = _copy_art(src, tmp_path / 'a')
    raw = (d / 'surrogate.npz').read_bytes()
    (d / 'surrogate.npz').write_bytes(raw[:len(raw)//2] if data == 'half' else data)
    with pytest.raises(ValueError) as exc:
        sg.read(_rehash(d))
    assert isinstance(exc.value.__cause__, zipfile.BadZipFile)


def test_read_member_not_npy_is_valueerror(tmp_path, base_artifact):
    """A member whose bytes are not a .npy array, its sha256 consistent."""
    src, _, _ = base_artifact
    entries = [(k + '.npy', v) for k, v in _zip_members(src / 'surrogate.npz').items()]
    bad = b'\x93NUMPY not really'
    entries = [(n, bad if n == 'D.npy' else v) for n, v in entries]
    d = _rezip(src, tmp_path / 'a', entries,
               lambda m: m['arrays']['D'].update(sha256=_sha(bad)))
    with pytest.raises(ValueError, match=r'\bD\b'):
        sg.read(d)


@pytest.mark.parametrize('kind', ['shape-1', 'bytes', 'shape-1x1', 'deep'])
def test_read_refuses_metadata_member(kind, tmp_path, base_artifact):
    """M43, M44: the metadata member is a 0-d str array holding JSON (deep
    JSON chains its RecursionError); re-packed with consistent hashes."""
    _, man, _ = base_artifact
    text = json.dumps(man['metadata'])
    mm = {'shape-1': np.array([text]), 'bytes': np.array(text.encode()),
          'shape-1x1': np.array([[text]]), 'deep': np.array('[' * 100000 + ']' * 100000)}[kind]
    d = pack(base_parts(), tmp_path / 'a', man, metadata_member=mm)
    with pytest.raises(ValueError) as exc:
        sg.read(d)
    if kind == 'deep':
        assert isinstance(exc.value.__cause__, RecursionError)
        assert 'metadata' in _msg(exc)
    else:
        assert '0-d' in _msg(exc) and 'metadata' in _msg(exc), _msg(exc)
    # control: the same member as a 0-d str array is accepted
    if kind == 'shape-1':
        sg.read(pack(base_parts(), tmp_path / 'ok', man, metadata_member=np.array(text)))


# -- provenance key and value types (REV-be57262-01: V26, V27, V44) ------------------------
@pytest.mark.parametrize('where', ['top', 'nested', 'in-list'])
@pytest.mark.parametrize('key', [1, None, (1, 2), b'host', 2.5, True],
                         ids=['int', 'None', 'tuple', 'bytes', 'float', 'bool'])
def test_provenance_keys_must_be_strings(where, key):
    p = base_parts()
    prov = p['meta']['provenance']
    if where == 'top':
        prov[key] = 'x'
    elif where == 'nested':
        prov['mgxs'][key] = 'x'
    else:
        prov['domain']['parts'] = [{'ok': 1}, {key: 'x'}]
    with pytest.raises(ValueError, match='strings'):
        build(p)


INF_PROVENANCE = [
    ('particles', INF), ('particles', -INF), ('batches', np.float64(-INF)),
    ('truncation', {'dropped_flux_fraction': [INF, 2.5e-4]}),
    ('mgxs', {'options': [{'eps': -INF}]}),
]


@pytest.mark.parametrize('key,val', INF_PROVENANCE,
                         ids=[f'{k}-{i}' for i, (k, _) in enumerate(INF_PROVENANCE)])
def test_provenance_infinite_floats_refused(key, val, tmp_path, base_artifact):
    """V27: infinite floats, in memory and on a re-packed artifact (JSON
    Infinity equals itself, so only the validation refuses)."""
    p = base_parts()
    p['meta']['provenance'][key] = val
    with pytest.raises(ValueError, match='non-finite'):
        build(p)
    _, man, _ = base_artifact
    with pytest.raises(ValueError, match='non-finite'):
        sg.read(pack(p, tmp_path / 'a', man))


def test_provenance_numpy_scalars_converted(tmp_path):
    """V44: numpy integer, float and bool scalars are stored as Python int,
    float and bool, and the set equals (sha256 included) the one built from
    the plain values; numpy values that are not JSON scalars are refused."""
    def with_values(conv):
        p = base_parts()
        prov = p['meta']['provenance']
        prov.update(particles=conv('i8', 100000), batches=conv('i4', 200),
                    inactive=conv('u2', 50), seeds=[conv('i8', 2101), conv('i8', 2102)])
        prov['truncation'] = {'dropped_flux_fraction': [conv('f8', 1.25e-3), conv('f4', 0.5)]}
        prov['domain'] = {'mesh': [conv('i1', 1), 1, 3], 'note': 'synthetic',
                          'flag': conv('?', True)}
        return p
    plain = {'i8': int, 'i4': int, 'u2': int, 'i1': int, 'f8': float, 'f4': float, '?': bool}
    s = build(with_values(lambda t, v: np.array(v, dtype=t)[()]))
    q = build(with_values(lambda t, v: plain[t](v)))
    P = s.provenance
    assert type(P['particles']) is int and P['particles'] == 100000
    assert [type(x) for x in P['seeds']] == [int, int]
    assert type(P['truncation']['dropped_flux_fraction'][1]) is float
    assert P['truncation']['dropped_flux_fraction'][1] == 0.5
    assert P['domain']['flag'] is True and type(P['domain']['mesh'][0]) is int
    assert s.metadata() == q.metadata() and s.sha256 == q.sha256
    s.write(tmp_path / 'a')
    assert sg.read(tmp_path / 'a').provenance == q.provenance
    for bad in (np.complex128(1.0), np.datetime64('2026-10-16'), np.array([1, 2]),
                np.array(3), object()):
        p = base_parts()
        p['meta']['provenance']['particles'] = bad
        with pytest.raises(ValueError, match='JSON'):
            build(p)


# -- the YAML header (REV-a524815-02, -04) -------------------------------------------------
_FREE_EXP = re.compile(r'[0-9.][eE][0-9]')
_YAML_BREAKS = '\r\x85  '


def _own_comment_text(text: str) -> str:
    """Free text as the card's C1.4 rule needs it, re-derived: whitespace
    runs (YAML line breaks included) collapsed to one space, unsigned
    exponents signed."""
    return re.sub(r'(?<=[0-9.])([eE])(?=[0-9])', r'\1+', ' '.join(text.split()))


def _comments(text: str) -> list[str]:
    return [ln.lstrip('#').strip() for ln in text.split('\n') if ln.startswith('#')]


@pytest.mark.parametrize('default_list', [False, True], ids=['set-list', 'D13-default'])
def test_yaml_header_carries_d13_labels(default_list):
    """M45, M46, M49: the header holds the label, the generator, the sha256,
    the normalization and every approximation of the SET (not the default
    list unless the set has it), each on its own line, in order; no
    'MPACT' in any case anywhere in the text."""
    p = base_parts()
    if default_list:
        del p['meta']['approximations']
    s = build(p)
    lab = s.labels()
    other = [a for a in (MY_APPROXIMATIONS if default_list else sg.APPROXIMATIONS)
             if a not in s.approximations]          # item (9) is common to both lists
    assert len(other) == 8
    for r in (0, 2):
        text = s.material_yaml(r)
        com = _comments(text)
        assert any(c.endswith(_own_comment_text(lab['normalization'])) and 'normalization' in c
                   for c in com)
        at = [com.index(_own_comment_text(a)) for a in s.approximations]
        assert at == sorted(at) and len(set(at)) == len(at) == len(s.approximations)
        assert not any(_own_comment_text(a) in com for a in other)
        assert any(LABEL in c for c in com)
        assert any('diffusion surrogate' in c.lower() for c in com)
        assert any(c.endswith(lab['generator']) for c in com)
        assert any(lab['surrogate_sha256'].upper() in c for c in com)
        assert 'mpact' not in text.lower()
        assert _UNSIGNED.search(text) is None
        assert not any(_FREE_EXP.search(c) for c in com if 'sha256' not in c)


@pytest.mark.parametrize('br', ['\n', '\r', '\r\n', '\x85', ' ', ' ', '\n\n  \t'],
                         ids=['LF', 'CR', 'CRLF', 'NEL', 'LS', 'PS', 'LF-LF-indent'])
def test_yaml_header_free_text_on_one_line(br, tmp_path):
    """M47: a YAML line break in an approximation, the group structure or
    the generator cannot start a YAML line: the text loads to
    material_set(r) bitwise (no injected key) and has as many lines as the
    same set with spaces."""
    def parts(sep):
        p = base_parts()
        p['meta']['approximations'] = MY_APPROXIMATIONS[:-1] + [f'(9) zero power,{sep}zzz_a: 1']
        p['meta']['group_structure'] = f'CASMO-2{sep}zzz_g: 2'
        p['meta']['provenance']['generator'] = f'openmc.mgxs{sep}zzz_p: 3'
        return p
    s, clean = build(parts(br)), build(parts(' '))
    text = s.material_yaml(0)
    assert not any(c in text for c in _YAML_BREAKS)
    assert len(text.split('\n')) == len(clean.material_yaml(0).split('\n'))
    assert '(9) zero power, zzz_a: 1' in _comments(text)
    _same_tree(yaml.safe_load(text), s.material_set(0))
    _same_tree(config.load_yaml(_write(tmp_path / 'r.yaml', text)), s.material_set(0))
    # the labels keep the text as given (only the header collapses it)
    assert s.labels()['approximations'][-1] == f'(9) zero power,{br}zzz_a: 1'


def test_yaml_header_free_text_exponents_signed(tmp_path):
    """M48: unsigned exponents in free text (either case, after a digit or a
    dot) are written signed in the header; signed ones are kept."""
    p = base_parts()
    p['meta']['approximations'] = MY_APPROXIMATIONS[:-3] + [
        '(7) u = 1e5 cm/s', '(8) 2.5E3 particles, 1.e7 histories', '(9) 3e8, 6E-2 and 1e+4 kept']
    p['meta']['group_structure'] = 'XMAS-172 above 1e2 eV'
    p['meta']['provenance']['generator'] = 'openmc.mgxs 1e0'
    s = build(p)
    text = s.material_yaml(0)
    com = _comments(text)
    # the card's C1.4 regex on the whole text; either case on the free text
    # (the sha256 line is upper-case hex, e.g. '2E1', by card call 1)
    assert _UNSIGNED.search(text) is None
    assert not any(_FREE_EXP.search(c) for c in com if 'sha256' not in c)
    for want in ('(7) u = 1e+5 cm/s', '(8) 2.5E+3 particles, 1.e+7 histories',
                 '(9) 3e+8, 6E-2 and 1e+4 kept'):
        assert want in com, want
    assert any('XMAS-172 above 1e+2 eV' in c for c in com)
    assert any(c.endswith('openmc.mgxs 1e+0') for c in com)
    _same_tree(config.load_yaml(_write(tmp_path / 'r.yaml', text)), s.material_set(0))
    assert s.labels()['approximations'][6] == '(7) u = 1e5 cm/s'


# -- read() strictness (REV-b18da95-01 at 69e7df1; REV-39ad896-01) -------------------------
MiB = 2**20


def _reversed_keys(obj):
    """JSON data with every mapping's keys in reverse order (equal data)."""
    if isinstance(obj, dict):
        return {k: _reversed_keys(obj[k]) for k in reversed(list(obj))}
    if isinstance(obj, list):
        return [_reversed_keys(v) for v in obj]
    return obj


def _entries(src: Path, replace: dict | None = None) -> list:
    """The artifact's npz members [(name, .npy bytes)] in zip order, some replaced."""
    replace = replace or {}
    return [(k + '.npy', replace.get(k, v))
            for k, v in _zip_members(src / 'surrogate.npz').items()]


def _npy_raw(descr: str, shape: str, payload: bytes, *, version=(1, 0),
             fortran: bool = False, header: str | None = None) -> bytes:
    """A .npy member written here from the format's layout: the magic
    \\x93NUMPY, two version bytes, the header length (little-endian uint16
    for version 1.0, uint32 otherwise), the header dict text padded with
    spaces so that magic, length and header fill a multiple of 64 bytes,
    ended by a newline, then the data bytes. ``header`` replaces the dict."""
    text = header if header is not None else (
        f"{{'descr': {descr!r}, 'fortran_order': {fortran}, 'shape': {shape}, }}")
    h = text.encode('utf-8' if version >= (3, 0) else 'latin1')
    pre = 8 + (2 if version == (1, 0) else 4)
    h += b' ' * ((-(pre + len(h) + 1)) % 64) + b'\n'
    size = struct.pack('<H' if version == (1, 0) else '<I', len(h))
    return b'\x93NUMPY' + bytes(version) + size + h + payload


def _swap(src: Path, dst: Path, key: str, data: bytes, *, shape=None, dtype=None,
          extra: dict | None = None) -> Path:
    """A copy of artifact src with member key's .npy bytes replaced by data
    (re-zipped, stored): its arrays entry gets data's sha256 and the given
    shape and dtype; ``extra`` adds members {name: (bytes, entry)}; the
    file sha256 and labels re-hashed."""
    extra = extra or {}

    def fn(m):
        e = m['arrays'][key]
        e['sha256'] = _sha(data)
        if shape is not None:
            e['shape'] = shape
        if dtype is not None:
            e['dtype'] = dtype
        for name, (_, entry) in extra.items():
            m['arrays'][name] = entry
    entries = _entries(src, {key: data}) + [(n + '.npy', b) for n, (b, _) in extra.items()]
    return _rezip(src, dst, entries, fn)


def _traced_peak(fn):
    """(the exception fn() raised or None, the traced peak in bytes above
    the start) by tracemalloc, which traces numpy's array allocations."""
    started = not tracemalloc.is_tracing()
    if started:
        tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        base = tracemalloc.get_traced_memory()[0]
        try:
            fn()
            exc = None
        except Exception as e:          # MemoryError included
            exc = e
        return exc, tracemalloc.get_traced_memory()[1] - base
    finally:
        if started:
            tracemalloc.stop()


def _reader_allowance(npz_path: Path) -> tuple[int, int]:
    """The filesystem buffer allowance for reading ``npz_path`` with the
    default buffered reader: the larger of two traced peaks of
    ``open('rb').read(1)`` (the call path of ``SurrogateSet.read``).
    Returns (st_blksize, allowance)."""
    st_blksize = npz_path.stat().st_blksize
    peaks = []
    for _ in range(2):
        _, peak = _traced_peak(lambda p=npz_path: p.open('rb').read(1))
        peaks.append(peak)
    return st_blksize, max(peaks)


def _read_peak_assert_msg(peak: int, bound: int, A: int, st_blksize: int) -> str:
    return (f'peak {peak} B >= bound {bound // MiB} MiB + allowance A {A} B '
            f'(st_blksize={st_blksize})')


def test_test_author_npy_writer_and_tracer_controls(base_artifact):
    """Controls: the .npy writer above gives the bytes write() wrote for D;
    tracemalloc sees a 32 MiB numpy allocation (so the peak bounds below
    are not vacuous) and about 0.2 MiB for a read() of the base artifact,
    plus the filesystem's buffered-reader buffer (4 MiB on the handoff
    host, 4 KiB on owl)."""
    src, _, s = base_artifact
    npz = src / 'surrogate.npz'
    st_blksize, A = _reader_allowance(npz)
    if 2*MiB + A >= 32*MiB:
        pytest.skip(f'non-vacuous: bound 2 MiB + allowance A {A} B >= 32 MiB '
                    f'(st_blksize={st_blksize})')
    assert _npy_raw('<f8', '(3, 2)', np.asarray(s.D).tobytes()) == \
        _zip_members(npz)['D']
    exc, peak = _traced_peak(lambda: np.empty(4*MiB))
    assert exc is None and peak >= 32*MiB
    exc, peak = _traced_peak(lambda: sg.read(src))
    assert exc is None and peak < 2*MiB + A, _read_peak_assert_msg(peak, 2*MiB, A, st_blksize)


# REV-39ad896-01: V57 is the 'extra-key-null' label tamper above; V63 and V65 here.
@pytest.mark.parametrize('how', ['reordered', 'indented'])
def test_read_checks_the_metadata_member_sha256(how, tmp_path, base_artifact):
    """V63: the metadata member is held to its manifest sha256 like every
    member. The same JSON re-encoded (keys reversed: same length, shape and
    dtype; indent=1: the entry's dtype updated), the file sha256 re-hashed
    and the entry's sha256 left old, is refused; with the entry's sha256
    updated too it is accepted (control: only the sha256 check refuses)."""
    src, man, s = base_artifact
    old = _npy(_zip_members(src / 'surrogate.npz')['metadata'])
    meta = json.loads(str(old[()]))
    text = (json.dumps(_reversed_keys(meta), separators=(',', ':')) if how == 'reordered'
            else json.dumps(meta, indent=1))
    buf = io.BytesIO()
    np.lib.format.write_array(buf, np.array(text), allow_pickle=False)
    data = buf.getvalue()
    assert json.loads(text) == meta == man['metadata'] and text != str(old[()])
    if how == 'reordered':
        assert np.array(text).dtype.str == old.dtype.str
    entry_dtype = np.array(text).dtype.str

    def keep_sha(m):
        m['arrays']['metadata']['dtype'] = entry_dtype

    def new_sha(m):
        keep_sha(m)
        m['arrays']['metadata']['sha256'] = _sha(data)
    d = _rezip(src, tmp_path / 'old-sha', _entries(src, {'metadata': data}), keep_sha)
    with pytest.raises(ValueError) as exc:
        sg.read(d)
    tail = _msg(exc)
    assert 'metadata' in tail and 'sha256' in tail, tail
    r = sg.read(_rezip(src, tmp_path / 'new-sha', _entries(src, {'metadata': data}), new_sha))
    assert r.metadata() == s.metadata()


@pytest.mark.parametrize('pos', [0, 15, 16, 31, 48, 63])
def test_read_compares_every_digit_of_the_file_sha256(pos, tmp_path, base_artifact):
    """V65: one hex digit of the manifest's surrogate_sha256 changed (the
    labels' copy left true, so the labels check cannot refuse) is refused
    at every position."""
    src, man, _ = base_artifact
    true = man['surrogate_sha256']
    bad = true[:pos] + ('0' if true[pos] != '0' else '1') + true[pos+1:]
    assert len(bad) == 64 and sum(a != b for a, b in zip(bad, true)) == 1
    d = _edit(_copy_art(src, tmp_path / 'a'), lambda m: m.update(surrogate_sha256=bad))
    assert json.loads((d / 'manifest.json').read_text())['labels']['surrogate_sha256'] == true
    with pytest.raises(ValueError) as exc:
        sg.read(d)
    assert 'sha256' in _msg(exc)


NPZ_INT_FIELDS = [
    ('format_version-true', 'base', 'format_version', True),
    ('format_version-float', 'base', 'format_version', 1.0),
    ('regions-float', 'base', 'regions', 3.0),
    ('groups-float', 'base', 'groups', 2.0),
    ('families-float', 'base', 'families', 2.0),
    ('regions-true-R1', 'yaml', 'regions', True),
    ('regions-float-R1', 'yaml', 'regions', 1.0),
    ('families-true-C1', 'yaml', 'families', True),
]


@pytest.mark.parametrize('case', NPZ_INT_FIELDS, ids=[c[0] for c in NPZ_INT_FIELDS])
def test_read_refuses_npz_metadata_integers_by_type(case, tmp_path, base_artifact,
                                                     yaml_artifact):
    """M51, M52: format_version and the counts regions, groups and families
    of the npz metadata are JSON integers. true and 1.0 equal 1 in Python
    (so they equal the arrays' counts; R = 1 and C = 1 on the one-region
    set) and are refused, the manifest's copy agreeing (re-packed); the
    same artifact with the integer is accepted (control)."""
    _, which, key, val = case
    art = base_artifact if which == 'base' else yaml_artifact
    man = art[1]
    want = man['metadata'][key]
    assert type(want) is int and want == val
    for v, ok in ((val, False), (want, True)):
        parts = base_parts() if which == 'base' else yaml_parts()[0]
        _with_std(parts['arrays'])          # read() needs every _std member in the npz
        parts['meta'][key] = v
        d = pack(parts, tmp_path / f'{"ok" if ok else "bad"}', man)
        on_disk = json.loads((d / 'manifest.json').read_text())['metadata'][key]
        in_npz = json.loads(str(_npy(_zip_members(d / 'surrogate.npz')['metadata'])[()]))[key]
        assert type(on_disk) is type(in_npz) is type(v)
        if ok:
            assert _same(sg.read(d).D, art[2].D)
        else:
            with pytest.raises(ValueError) as exc:
                sg.read(d)
            assert re.search(rf'\b{key}\b', _msg(exc)), _msg(exc)


class _Seed(enum.IntEnum):
    A = 2101


@pytest.mark.parametrize('seeds', [[_Seed.A, 2102], [np.bool_(True), 2102],
                                   [2101, np.float64(2102.0)], [True, False]],
                         ids=['int-subclass', 'numpy-bool', 'numpy-float', 'bools'])
def test_seeds_are_exact_integers_in_memory(seeds):
    """M53: V7 seeds are int itself, in memory: an int subclass (IntEnum),
    a numpy bool and a numpy float are refused (the JSON forms true and
    2102.0 are in REFUSALS, in memory; the on-disk grid keeps one V7 row
    since TASK-20261130-01 P3); numpy integers are converted to
    int and accepted (control)."""
    p = base_parts()
    p['meta']['provenance']['seeds'] = seeds
    with pytest.raises(ValueError, match=r'\bV7\b'):
        build(p)
    p['meta']['provenance']['seeds'] = [np.int64(2101), np.int32(2102)]
    assert [type(x) for x in build(p).provenance['seeds']] == [int, int]


def _set_path(obj, path, val):
    for k in path[:-1]:
        obj = obj[k]
    obj[path[-1]] = val


COPY_TEXT_TAMPERS = [
    # (id, path in the metadata, npz value (None: as packed), manifest copy value)
    ('format_version-true', ('format_version',), None, True),
    ('format_version-float', ('format_version',), None, 1.0),
    ('regions-float', ('regions',), None, 3.0),
    ('particles-float', ('provenance', 'particles'), None, 100000.0),
    ('seed-float', ('provenance', 'seeds', 0), None, 2101.0),
    ('mesh-true', ('provenance', 'domain', 'mesh', 0), None, True),
    ('mesh-float', ('provenance', 'domain', 'mesh', 0), None, 1.0),
    ('zero-signed', ('provenance', 'truncation', 'floor'), 0.0, -0.0),
    ('float-in-npz', ('provenance', 'particles'), 100000.0, 100000),
    ('true-in-npz', ('provenance', 'domain', 'mesh', 0), True, 1),
]


@pytest.mark.parametrize('case', COPY_TEXT_TAMPERS, ids=[c[0] for c in COPY_TEXT_TAMPERS])
def test_read_compares_manifest_metadata_as_json_text(case, tmp_path, base_artifact):
    """M54: the manifest's metadata copy equals the npz metadata as JSON
    text: a copy that equals it in Python (1 == 1.0 == true, -0.0 == 0.0)
    but not in type or sign is refused, in either direction (re-packed,
    hashes and labels consistent)."""
    _, path, npz_val, man_val = case
    _, man, _ = base_artifact
    parts = base_parts()
    if npz_val is not None:
        _set_path(parts['meta'], path, npz_val)
    d = pack(parts, tmp_path / 'a', man,
             edit_manifest=lambda m: _set_path(m['metadata'], path, man_val))
    copy = json.loads((d / 'manifest.json').read_text())['metadata']
    in_npz = json.loads(str(_npy(_zip_members(d / 'surrogate.npz')['metadata'])[()]))
    assert copy == in_npz and json.dumps(copy, sort_keys=True) != json.dumps(in_npz,
                                                                              sort_keys=True)
    with pytest.raises(ValueError) as exc:
        sg.read(d)
    tail = _msg(exc)
    assert tail.startswith('manifest.json') and 'metadata' in tail, tail


def test_read_manifest_metadata_key_order_and_untyped_values(tmp_path, base_artifact):
    """M55 (control): the manifest copy with every mapping's keys reversed
    is accepted (the text is compared with keys sorted); the npz and its
    copy both holding particles 100000.0 is accepted and keeps the float
    (provenance values that V7 does not check are untyped; read() converts
    nothing)."""
    _, man, s = base_artifact
    d = pack(base_parts(), tmp_path / 'reversed', man,
             edit_manifest=lambda m: m.update(metadata=_reversed_keys(m['metadata'])))
    copy = json.loads((d / 'manifest.json').read_text())['metadata']
    assert list(copy) == list(reversed(list(man['metadata'])))
    assert list(copy['provenance']) == list(reversed(list(man['metadata']['provenance'])))
    assert sg.read(d).metadata() == s.metadata()
    parts = base_parts()
    parts['meta']['provenance']['particles'] = 100000.0
    r = sg.read(pack(parts, tmp_path / 'float', man))
    assert type(r.provenance['particles']) is float and r.provenance['particles'] == 100000


def _strings(a):
    return np.array([repr(float(x)) for x in np.ravel(a)]).reshape(np.shape(a))


MEMBER_DTYPES = [
    # (id, member, conversion of the member's array, layout)
    ('D-f4', 'D', lambda a: a.astype('<f4'), 'z'),
    ('D-f2', 'D', lambda a: a.astype('<f2'), 'z'),
    ('D-i8', 'D', lambda a: np.arange(1, a.size + 1, dtype='<i8').reshape(a.shape), 'z'),
    ('D-b1', 'D', lambda a: np.ones(a.shape, dtype=bool), 'z'),
    ('D-be', 'D', lambda a: a.astype('>f8'), 'z'),
    ('D-str', 'D', _strings, 'z'),
    ('D_std-f4', 'D_std', lambda a: a.astype('<f4'), 'z'),
    ('scatter-be', 'scatter', lambda a: a.astype('>f8'), 'z'),
    ('lambda-f4', 'lambda', lambda a: a.astype('<f4'), 'z'),
    ('group_edges_ev-str', 'group_edges_ev', _strings, 'z'),
    ('group_edges_ev-i8', 'group_edges_ev',
     lambda a: np.array([20000000, 1, 0], dtype='<i8'), 'z'),
    ('z_edges_cm-i8', 'z_edges_cm', lambda a: a.astype('<i8'), 'z'),
    ('z_edges_cm-be', 'z_edges_cm', lambda a: a.astype('>f8'), 'z'),
    ('x_edges_cm-f4', 'x_edges_cm', lambda a: a.astype('<f4'), 'xz'),
    ('x_edges_cm-i8', 'x_edges_cm', lambda a: a.astype('<i8'), 'xz'),
    ('chi_fallback-f8', 'chi_fallback', lambda a: a.astype('<f8'), 'z'),
    ('chi_fallback-i8', 'chi_fallback', lambda a: a.astype('<i8'), 'z'),
    ('chi_fallback-u1', 'chi_fallback', lambda a: a.astype('|u1'), 'z'),
]


@pytest.mark.parametrize('case', MEMBER_DTYPES, ids=[c[0] for c in MEMBER_DTYPES])
def test_read_refuses_member_dtype(case, tmp_path, base_artifact):
    """M63, M64, M65: float members (the _std partners and the group and
    spatial edges included) are '<f8' and chi_fallback '|b1', what write()
    writes; another dtype (values that convert exactly) is refused at the
    member's header, the entry agreeing (re-packed by np.savez, hashes
    consistent). The message names the npz file, the member, 'dtype' and
    the member's dtype string, so a later refusal of the converted array
    by the constructor (chi_fallback must be bool there too) does not
    count; the same set with '<f8' members is accepted (control)."""
    _, key, conv, layout = case
    _, man, _ = base_artifact
    p = base_parts()
    if layout == 'xz':
        _xz([0.0, 5.0])(p)
        sg.read(pack(p, tmp_path / 'control', man))
    bad = conv(np.asarray(p['arrays'][key]))
    p['arrays'][key] = bad
    d = pack(p, tmp_path / 'a', man)
    entry = json.loads((d / 'manifest.json').read_text())['arrays'][key]
    assert entry['dtype'] == bad.dtype.str != ('|b1' if key == 'chi_fallback' else '<f8')
    with pytest.raises(ValueError) as exc:
        sg.read(d)
    tail = _msg(exc)
    assert tail.startswith('surrogate.npz') and re.search(rf'\b{key}\b', tail) \
        and 'dtype' in tail and repr(bad.dtype.str) in tail, tail


@pytest.mark.parametrize('byte', [2, 255])
def test_read_refuses_chi_fallback_bytes_other_than_0_and_1(byte, tmp_path, base_artifact):
    """M66: a '|b1' chi_fallback holding byte 2 or 255 (numpy reads it as
    true) is refused; write() writes bytes 0 and 1."""
    _, man, _ = base_artifact
    p = base_parts()
    p['arrays']['chi_fallback'] = np.frombuffer(bytes([0, byte, 0]), dtype='|b1').copy()
    assert bool(p['arrays']['chi_fallback'][1])
    d = pack(p, tmp_path / 'a', man)
    assert _zip_members(d / 'surrogate.npz')['chi_fallback'][-3:] == bytes([0, byte, 0])
    with pytest.raises(ValueError) as exc:
        sg.read(d)
    assert re.search(r'\bchi_fallback\b', _msg(exc)), _msg(exc)


def test_read_metadata_member_dtype_and_code_points(tmp_path, base_artifact):
    """M67: the metadata member is a 0-d '<U' string. The same text as '>U'
    (big-endian) is refused, and so is a code point above U+10FFFF (numpy
    cannot make a str of it: a ValueError here, not numpy's SystemError);
    U+10FFFF itself, raw in the metadata text, is accepted (control)."""
    _, man, _ = base_artifact
    text = json.dumps(man['metadata'])
    big = np.array(text, dtype=f'>U{len(text)}')
    assert big.dtype.str.startswith('>U') and str(big[()]) == text
    with pytest.raises(ValueError) as exc:
        sg.read(pack(base_parts(), tmp_path / 'be', man, metadata_member=big))
    assert 'metadata' in _msg(exc) and 'dtype' in _msg(exc), _msg(exc)
    above = np.frombuffer(struct.pack('<I', 0x110000), dtype='<U1').reshape(())
    with pytest.raises(ValueError) as exc:
        sg.read(pack(base_parts(), tmp_path / 'above', man, metadata_member=above))
    assert 'metadata' in _msg(exc), _msg(exc)
    p = base_parts()
    p['meta']['provenance']['host'] = 'synthetic-host \U0010ffff'
    d = pack(p, tmp_path / 'max', man, ensure_ascii=False)
    payload = _zip_members(d / 'surrogate.npz')['metadata']
    mm = _npy(payload)
    assert np.frombuffer(mm.tobytes(), '<u4').max() == 0x10FFFF
    assert sg.read(d).provenance['host'] == 'synthetic-host \U0010ffff'


D_HEADER_CASES = [
    # (id, header shape, arrays entry shape, D's 48 data bytes -> member data)
    ('huge-1d', '(1000000000000,)', [10**12], lambda b: b),
    ('huge-2d', '(3, 1000000000000)', [3, 10**12], lambda b: b),
    ('huge-2^62-squared', '(4611686018427387904, 4611686018427387904)', [2**62, 2**62],
     lambda b: b),
    ('product-2^64-no-data', '(4294967296, 4294967296)', [2**32, 2**32], lambda b: b''),
    ('trailing-8', '(3, 2)', [3, 2], lambda b: b + bytes(8)),
    ('trailing-1', '(3, 2)', [3, 2], lambda b: b + b'\x00'),
    ('short-8', '(3, 2)', [3, 2], lambda b: b[:-8]),
    ('count-not-bytes', '(3, 2)', [3, 2], lambda b: b[:6]),
    ('negative-2', '(-1, -6)', [-1, -6], lambda b: b),
    ('negative-1', '(-6,)', [-6], lambda b: b),
    ('zero-negative', '(0, -1)', [0, -1], lambda b: b''),
]


@pytest.mark.parametrize('case', D_HEADER_CASES, ids=[c[0] for c in D_HEADER_CASES])
def test_read_checks_npy_header_against_data_length(case, tmp_path, base_artifact):
    """M57-M60: member D's header shape agrees with its arrays entry, but
    the data bytes after the header are not shape x itemsize (10**12
    doubles over 48 bytes, trailing or missing bytes, a count taken for
    bytes) or a dimension is negative: a ValueError naming D, never a
    MemoryError ('negative' named for negative dimensions)."""
    cid, shape, entry_shape, payload = case
    src, _, s = base_artifact
    data = _npy_raw('<f8', shape, payload(np.asarray(s.D).tobytes()))
    d = _swap(src, tmp_path / 'a', 'D', data, shape=entry_shape)
    with pytest.raises(ValueError) as exc:
        sg.read(d)
    tail = _msg(exc)
    assert re.search(r'\bD\b', tail), tail
    if cid.startswith(('negative', 'zero-negative')):
        assert 'negative' in tail, tail


def test_read_declared_shape_allocates_nothing(tmp_path, base_artifact):
    """M57, M58: a D header declaring 2**22 doubles (32 MiB) over D's 48
    data bytes is refused before any array is made: the traced peak of
    read() stays below 8 MiB plus the filesystem's buffered-reader
    allowance."""
    src, _, s = base_artifact
    npz = src / 'surrogate.npz'
    st_blksize, A = _reader_allowance(npz)
    if 8*MiB + A >= 32*MiB:
        pytest.skip(f'non-vacuous: bound 8 MiB + allowance A {A} B >= 32 MiB '
                    f'(st_blksize={st_blksize})')
    data = _npy_raw('<f8', '(4194304,)', np.asarray(s.D).tobytes())
    d = _swap(src, tmp_path / 'a', 'D', data, shape=[4*MiB])
    exc, peak = _traced_peak(lambda: sg.read(d))
    assert isinstance(exc, ValueError) and re.search(r'\bD\b', str(exc)), repr(exc)
    assert peak < 8*MiB + A, _read_peak_assert_msg(peak, 8*MiB, A, st_blksize)


@pytest.mark.parametrize('version,ok', [((1, 0), True), ((2, 0), True), ((3, 0), False),
                                        ((1, 1), False), ((9, 9), False), ((0, 0), False)],
                         ids=['1.0', '2.0', '3.0', '1.1', '9.9', '0.0'])
def test_read_npy_format_versions(version, ok, tmp_path, base_artifact):
    """M62: .npy format 1.0 and 2.0 members are read (2.0 with a 4-byte
    header length); 3.0, which numpy reads, and any other version are
    refused, the message naming the member."""
    src, _, s = base_artifact
    data = _npy_raw('<f8', '(3, 2)', np.asarray(s.D).tobytes(), version=version)
    assert data[6:8] == bytes(version)
    if version >= (2, 0) and version != (9, 9):
        assert _same(_npy(data), s.D)      # numpy reads 2.0 and 3.0
    d = _swap(src, tmp_path / 'a', 'D', data)
    if ok:
        assert _same(sg.read(d).D, s.D)
    else:
        with pytest.raises(ValueError) as exc:
            sg.read(d)
        assert re.search(r'\bD\b', _msg(exc)) and 'version' in _msg(exc), _msg(exc)


_HDR = "{'descr': '<f8', 'fortran_order': False, 'shape': "
NPY_HEADER_FAULTS = [
    ('parens-3000', _HDR + '(' * 3000 + '3, 2' + ')' * 3000 + ', }'),
    ('dict-2000', _HDR + "(3, 2), 'x': " + '{1: ' * 2000 + '1' + '}' * 2000 + '}'),
    ('lists-150', _HDR + '[' * 150 + ']' * 150 + '}'),
    ('not-a-dict', '[3, 2]'),
    ('no-shape', "{'descr': '<f8', 'fortran_order': False}"),
    ('extra-key', _HDR + "(3, 2), 'x': 1}"),
    ('shape-float', _HDR + '(3.0, 2)}'),
    ('descr-junk', "{'descr': 'f8 junk', 'fortran_order': False, 'shape': (3, 2)}"),
    ('call', _HDR + "__import__('os').getpid()}"),
    ('too-long', _HDR + '(3, 2)}' + ' ' * 20000),
    ('truncated', None),
]


@pytest.mark.parametrize('case', NPY_HEADER_FAULTS, ids=[c[0] for c in NPY_HEADER_FAULTS])
def test_read_malformed_npy_header_is_valueerror(case, tmp_path, base_artifact):
    """M61: a header nested deeper than Python's parser takes (3000
    parentheses or 2000 braces: numpy raises tokenize.TokenError), not a
    dict, missing or extra keys, a float dimension, a bad descr, a call,
    longer than numpy's 10000-byte limit, or cut short: a ValueError
    naming D with the .npy error chained (sha256 consistent)."""
    cid, header = case
    src, _, s = base_artifact
    b = np.asarray(s.D).tobytes()
    data = (_npy_raw('<f8', '(3, 2)', b)[:40] if header is None
            else _npy_raw('<f8', '(3, 2)', b, header=header))
    if header is not None:
        assert len(data) < 65536 + 10
    d = _swap(src, tmp_path / 'a', 'D', data)
    with pytest.raises(ValueError) as exc:
        sg.read(d)
    assert re.search(r'\bD\b', _msg(exc)), _msg(exc)
    assert exc.value.__cause__ is not None


@pytest.mark.parametrize('name', ['extra', 'lambda_', 'D_std_std', 'Metadata'])
@pytest.mark.parametrize('kind', ['not-npy', 'huge-header', 'valid'])
def test_read_refuses_unknown_member_before_parsing(name, kind, tmp_path, base_artifact):
    """M56: an npz member no set has (listed in the manifest with its true
    sha256, shape and dtype) is refused as unknown, whatever its bytes: not
    a .npy, a header declaring 10**12 doubles, or a valid array."""
    src, _, s = base_artifact
    b = np.asarray(s.D).tobytes()
    data, shape = {'not-npy': (b'not an array', [3, 2]),
                   'huge-header': (_npy_raw('<f8', '(1000000000000,)', b), [10**12]),
                   'valid': (_npy_raw('<f8', '(3, 2)', b), [3, 2])}[kind]
    entry = dict(sha256=_sha(data), shape=shape, dtype='<f8')
    D = _zip_members(src / 'surrogate.npz')['D']
    d = _swap(src, tmp_path / 'a', 'D', D, extra={name: (data, entry)})
    with pytest.raises(ValueError) as exc:
        sg.read(d)
    tail = _msg(exc)
    assert 'unknown' in tail and re.search(rf"'{name}'", tail), tail


def test_read_unknown_member_is_not_inflated(tmp_path, base_artifact):
    """M56: an unknown deflated member that inflates to 32 MiB (a valid .npy
    of zeros, listed with its true sha256) is refused before it is read:
    the traced peak of read() stays below 8 MiB plus the filesystem's
    buffered-reader allowance."""
    src, _, _ = base_artifact
    npz = src / 'surrogate.npz'
    st_blksize, A = _reader_allowance(npz)
    if 8*MiB + A >= 32*MiB:
        pytest.skip(f'non-vacuous: bound 8 MiB + allowance A {A} B >= 32 MiB '
                    f'(st_blksize={st_blksize})')
    d = tmp_path / 'a'
    d.mkdir()
    header = _npy_raw('<f8', '(4194304,)', b'')
    h = hashlib.sha256(header)
    with zipfile.ZipFile(d / 'surrogate.npz', 'w', compression=zipfile.ZIP_STORED) as zf:
        for n, data in _entries(src):
            zf.writestr(n, data)
        info = zipfile.ZipInfo('extra.npy', date_time=(1980, 1, 1, 0, 0, 0))
        info.compress_type = zipfile.ZIP_DEFLATED
        chunk = bytes(MiB)
        with zf.open(info, 'w') as f:
            f.write(header)
            for _ in range(32):
                f.write(chunk)
                h.update(chunk)
    with zipfile.ZipFile(d / 'surrogate.npz') as zf:
        assert zf.getinfo('extra.npy').file_size == len(header) + 32*MiB
    assert (d / 'surrogate.npz').stat().st_size < MiB
    (d / 'manifest.json').write_bytes((src / 'manifest.json').read_bytes())
    _edit(d, lambda m: m['arrays'].update(extra=dict(sha256=h.hexdigest(), shape=[4*MiB],
                                                     dtype='<f8')))
    _rehash(d)
    exc, peak = _traced_peak(lambda: sg.read(d))
    assert isinstance(exc, ValueError) and 'unknown' in str(exc), repr(exc)
    assert peak < 8*MiB + A, _read_peak_assert_msg(peak, 8*MiB, A, st_blksize)


def _nested(levels: int, kind: str):
    """JSON data of exactly `levels` container levels, the innermost empty:
    lists, mappings ({'k': ...}) or both alternating ('mixed')."""
    obj = {} if kind == 'dict' else []
    for i in range(levels - 1):
        obj = {'k': obj} if kind == 'dict' or (kind == 'mixed' and i % 2) else [obj]
    return obj


def _levels(obj) -> int:
    """Container levels of JSON-like data (a scalar 0; a mapping or a list
    or tuple 1 + its deepest item), counted without recursion."""
    deepest, stack = 0, [(obj, 1)]
    while stack:
        o, lv = stack.pop()
        if isinstance(o, Mapping):
            items = list(o.values())
        elif isinstance(o, (list, tuple)):
            items = list(o)
        else:
            continue
        deepest = max(deepest, lv)
        stack.extend((c, lv + 1) for c in items)
    return deepest


def _deep_parts(levels: int, kind: str = 'list') -> dict:
    """base_parts() whose provenance (level 1) nests `levels` levels, the
    extra levels under its free-form 'domain' entry."""
    p = base_parts()
    p['meta']['provenance']['domain'] = _nested(levels - 1, kind)
    assert _levels(p['meta']['provenance']) == levels
    return p


@pytest.mark.parametrize('kind', ['list', 'dict', 'mixed'])
def test_provenance_nests_at_most_64_levels(kind, tmp_path, base_artifact):
    """M68, M69: provenance (the mapping itself level 1) nested exactly 64
    levels is accepted in memory, after write() and on a re-packed
    artifact; 65 levels is a ValueError naming the limit, in memory and on
    a re-packed artifact."""
    _, man, _ = base_artifact
    s = build(_deep_parts(64, kind))
    assert _levels(s.provenance) == 64 == _levels(s.metadata()['provenance'])
    s.write(tmp_path / 'w')
    r = sg.read(tmp_path / 'w')
    assert r.metadata() == s.metadata() and r.sha256 == s.sha256
    r = sg.read(pack(_deep_parts(64, kind), tmp_path / 'p64', man, indent=None))
    assert _levels(r.provenance) == 64
    with pytest.raises(ValueError) as exc:
        build(_deep_parts(65, kind))
    assert re.search(r'\b64 levels\b', str(exc.value)), str(exc.value)
    with pytest.raises(ValueError) as exc:
        sg.read(pack(_deep_parts(65, kind), tmp_path / 'p65', man, indent=None))
    assert re.search(r'\b64 levels\b', _msg(exc)), _msg(exc)


@pytest.mark.parametrize('levels', [66, 500, 5000])
def test_provenance_deeper_is_a_valueerror(levels, tmp_path, base_artifact):
    """M68: provenance nested 500 levels (within Python's recursion limit,
    so accepted without the bound) and 5000 levels (a RecursionError
    without it) is a ValueError in memory and on a re-packed artifact
    (json reads and writes 5000 levels)."""
    _, man, _ = base_artifact
    with pytest.raises(ValueError, match=r'\b64 levels\b'):
        build(_deep_parts(levels))
    with pytest.raises(ValueError) as exc:
        sg.read(pack(_deep_parts(levels), tmp_path / 'a', man, indent=None))
    assert re.search(r'\b64 levels\b', _msg(exc)), _msg(exc)


def _json_depth_limit() -> int:
    """The deepest list nesting json.loads accepts in this process (bisection)."""
    lo, hi = 1, 1 << 17
    while hi - lo > 1:
        mid = (lo + hi)//2
        try:
            json.loads('[' * mid + ']' * mid)
            lo = mid
        except RecursionError:
            hi = mid
    return lo


def test_read_metadata_at_the_json_depth_limit_is_a_valueerror(tmp_path, base_artifact):
    """M70 (equivalent on this interpreter, kept as a guard): an npz
    metadata member nested to the deepest level json.loads accepts here,
    the manifest copy shallow, is a ValueError (the metadata comparison or
    the 64-level bound), never a RecursionError; json.dumps writes that
    depth here too."""
    _, man, _ = base_artifact
    n = _json_depth_limit()
    md = json.loads(json.dumps(man['metadata']))
    md['provenance']['domain'] = 'DEEPMARK'
    # Built as text: from Python 3.14 json.dumps refuses (RecursionError, C-stack guard) at
    # the depth json.loads still accepts (TASK-20261204-04 F5).
    k = n - 2                                                 # metadata 1, provenance 2
    text = json.dumps(md).replace('"DEEPMARK"', '[' * k + ']' * k)
    assert text.count('DEEPMARK') == 0
    assert _levels(json.loads(text)) == n
    d = pack(base_parts(), tmp_path / 'a', man, metadata_member=np.array(text))
    with pytest.raises(ValueError) as exc:
        sg.read(d)
    assert 'metadata' in _msg(exc), _msg(exc)


# -- REV-fd272a8-01 (V3-14, V3-27, V3-42); header dimensions (REV-69e7df1-01, 04334bd) --------
INTP_MAX = 2**63 - 1          # numpy's largest dimension (npy_intp) on a 64-bit host


def _tail(exc: BaseException) -> str:
    """_msg for an exception object (from its last artifact path on)."""
    msg = str(exc)
    cut = max(msg.rfind('manifest.json'), msg.rfind('surrogate.npz'))
    return msg[cut:] if cut >= 0 else msg


def _read_array_calls(monkeypatch) -> list:
    """A spy on numpy's read_array, the call that makes a member's array:
    the .npy bytes of every call, in order (the spy then delegates)."""
    calls = []
    real = np.lib.format.read_array

    def spy(fp, *args, **kwargs):
        calls.append(bytes(fp.getbuffer()))
        return real(fp, *args, **kwargs)
    monkeypatch.setattr(np.lib.format, 'read_array', spy)
    return calls


def test_read_array_spy_control(monkeypatch, base_artifact):
    """Control: on the untouched artifact the spy sees every npz member's
    .npy bytes exactly once (so "never handed to read_array" below is not
    vacuous), and read() returns the set bitwise."""
    src, _, s = base_artifact
    assert np.iinfo(np.intp).max == INTP_MAX
    calls = _read_array_calls(monkeypatch)
    r = sg.read(src)
    assert sorted(map(_sha, calls)) == \
        sorted(map(_sha, _zip_members(src / 'surrogate.npz').values()))
    assert set(r.arrays()) == set(s.arrays())
    assert all(_same(r.arrays()[k], v) for k, v in s.arrays().items())


@pytest.mark.parametrize('copy', [MISSING, None, [], 'metadata-text', 1, {}],
                         ids=['missing', 'null', 'list', 'json-text', 'int', 'empty'])
def test_read_refuses_missing_or_non_mapping_manifest_metadata(copy, tmp_path,
                                                               base_artifact):
    """V3-42: the manifest's metadata block removed, null, a list, the
    metadata's JSON text as a string, a number or an empty mapping (the
    npz untouched, so the file sha256 and the labels agree) is refused,
    the message naming the manifest and its metadata."""
    src, man, _ = base_artifact
    if copy == 'metadata-text':
        copy = json.dumps(man['metadata'])

    def fn(m):
        if copy is MISSING:
            del m['metadata']
        else:
            m['metadata'] = copy
    d = _edit(_copy_art(src, tmp_path / 'a'), fn)
    edited = json.loads((d / 'manifest.json').read_text())
    assert ('metadata' not in edited) if copy is MISSING else (edited['metadata'] == copy)
    with pytest.raises(ValueError) as exc:
        sg.read(d)
    tail = _msg(exc)
    assert tail.startswith('manifest.json') and 'metadata' in tail, tail


@pytest.mark.parametrize('cp', [0x110000, 0x80000000, 0xFFFFFFFF], ids=hex)
@pytest.mark.parametrize('where', ['short-5', 'second', 'middle', 'last'])
def test_read_refuses_code_point_above_u10ffff_anywhere(where, cp, tmp_path, base_artifact,
                                                       monkeypatch):
    """V3-14: a metadata code point above U+10FFFF is refused wherever it
    lies, not only at position 0: position 5 of a 0-d '<U8', and the
    second, middle and last code point of the true metadata text (raw
    UTF-32 words; 0x80000000 and 0xFFFFFFFF are negative as int32). A
    ValueError naming the metadata, raised before the member reaches
    read_array (numpy makes a str of it only by SystemError or an invalid
    str)."""
    _, man, _ = base_artifact
    if where == 'short-5':
        codes = np.frombuffer('{"a":1}'.encode('utf-32-le') + b'\0' * 4, '<u4').copy()
        pos = 5
    else:
        codes = np.frombuffer(json.dumps(man['metadata']).encode('utf-32-le'), '<u4').copy()
        pos = {'second': 1, 'middle': codes.size // 2, 'last': codes.size - 1}[where]
    codes[pos] = cp
    member = codes.view(f'<U{codes.size}').reshape(())
    assert member.dtype.str == f'<U{codes.size}' and member.shape == ()
    assert np.frombuffer(member.tobytes(), '<u4')[pos] == cp
    assert np.frombuffer(member.tobytes(), '<u4')[:1].max() <= 0x10FFFF
    d = pack(base_parts(), tmp_path / 'a', man, metadata_member=member)
    data = _zip_members(d / 'surrogate.npz')['metadata']
    calls = _read_array_calls(monkeypatch)
    with pytest.raises(ValueError) as exc:
        sg.read(d)
    assert 'metadata' in _msg(exc), _msg(exc)
    reached = data in calls
    assert not reached, 'the metadata member reached read_array'


FORTRAN_MEMBERS = ['D', 'scatter', 'beta_region', 'axial_current', 'chi_fallback']


@pytest.mark.parametrize('key', FORTRAN_MEMBERS)
def test_read_fortran_order_member_same_values(key, tmp_path, base_artifact):
    """V3-27: a member in Fortran order (fortran_order True, the data bytes
    the array's F layout: the C bytes of its transpose; header written
    here) reads with the same values, bitwise, into an F-contiguous array,
    as the module docstring and DIFFUSION_SURROGATE.md section 4 state; the
    rest of the set is unchanged, and write() writes the read set in C
    order: the npz bytes equal the base artifact's. chi_fallback (1-d,
    '|b1') is a control: its F and C bytes are the same."""
    src, _, s = base_artifact
    arr = np.asarray(s.arrays()[key])
    descr = '|b1' if key == 'chi_fallback' else '<f8'
    f_bytes = np.ascontiguousarray(arr.T).tobytes()
    assert f_bytes == np.asfortranarray(arr).tobytes(order='F')
    assert (f_bytes != arr.tobytes()) == (arr.ndim >= 2)
    data = _npy_raw(descr, repr(arr.shape), f_bytes, fortran=True)
    assert _same(_npy(data), arr)
    r = sg.read(_swap(src, tmp_path / 'a', key, data))
    got = r.arrays()[key]
    assert _same(got, arr)
    assert got.flags.f_contiguous
    if arr.ndim >= 2:
        assert not got.flags.c_contiguous
    assert set(r.arrays()) == set(s.arrays())
    assert all(_same(r.arrays()[k], v) for k, v in s.arrays().items())
    r.write(tmp_path / 'w')
    assert (tmp_path / 'w' / 'surrogate.npz').read_bytes() == \
        (src / 'surrogate.npz').read_bytes()


def _ones_parts(families: int) -> dict:
    """R = 1, G = 1 and C = families (1 or 0): every region, group and
    family axis has length 1 (the precursor axis 0 when families = 0), so
    a header dimension True (False) equals the arrays entry's 1 (0)."""
    C = families
    a = dict(
        D=np.array([[1.3]]), v=np.array([[2.2e+5]]), sigma_a=np.array([[1.1e-2]]),
        nu_sigma_f=np.array([[1.4e-2]]), chi_prompt=np.array([[1.0]]),
        scatter=np.zeros((1, 1, 1)), flux=np.array([[2.5]]),
        fission_production=np.array([0.7]), beta=np.full((C, 1), 3.0e-3),
        chi_delayed=np.ones((C, 1)), **{'lambda': np.full(C, 0.08)},
        beta_region=np.full((1, C, 1), 3.1e-3), lambda_region=np.full((1, C), 0.081),
        chi_fallback=np.array([False]), group_edges_ev=np.array([2.0e+7, 1.0e-5]),
        z_edges_cm=np.array([-10.0, 15.0]), axial_current=np.array([[-0.2], [0.3]]))
    a['sigma_t'] = a['sigma_a'] + a['scatter'].sum(axis=1)
    _with_std(a)
    meta = dict(group_structure='one group', layout='z',
                approximations=list(MY_APPROXIMATIONS), provenance=_provenance(),
                model_fidelity=LABEL)
    return dict(arrays=a, meta=meta)


@pytest.fixture(scope='module')
def ones_artifacts(tmp_path_factory):
    """{C: (directory, set)}: the R = G = 1 sets of _ones_parts with C = 1
    and C = 0, written by write()."""
    out = {}
    for C in (1, 0):
        d = tmp_path_factory.mktemp(f'ones{C}') / 'art'
        s = build(_ones_parts(C))
        s.write(d)
        out[C] = (d, s)
    return out


BOOL_DIMS = [
    # (id, families C, member, header shape with bools; the ints are the member's shape)
    ('D-both', 1, 'D', (True, True)),
    ('D-first', 1, 'D', (True, 1)),
    ('D-second', 1, 'D', (1, True)),
    ('scatter-first', 1, 'scatter', (True, 1, 1)),
    ('scatter-second', 1, 'scatter', (1, True, 1)),
    ('scatter-third', 1, 'scatter', (1, 1, True)),
    ('scatter-all', 1, 'scatter', (True, True, True)),
    ('axial_current-second', 1, 'axial_current', (2, True)),
    ('lambda', 1, 'lambda', (True,)),
    ('chi_fallback', 1, 'chi_fallback', (True,)),
    ('lambda-false', 0, 'lambda', (False,)),
    ('beta-false-true', 0, 'beta', (False, True)),
    ('lambda_region-second', 0, 'lambda_region', (1, False)),
    ('beta_region-middle', 0, 'beta_region', (1, False, 1)),
    ('beta_region-all', 0, 'beta_region', (True, False, True)),
]


@pytest.mark.parametrize('case', BOOL_DIMS, ids=[c[0] for c in BOOL_DIMS])
def test_read_refuses_bool_header_dimension(case, tmp_path, ones_artifacts, monkeypatch):
    """REV-69e7df1-01 (1), M71, M72, M77, M78: a header dimension True or
    False at each position of a 1-, 2- and 3-d member, the arrays entry
    the member's int shape (equal as a list: [1, 1] == [True, True]), the
    data bytes the member's own. numpy's reader fails on it (TypeError on
    numpy 2.5.3); read() raises a ValueError naming the member before the
    member reaches read_array, and nothing is allocated (traced peak below
    8 MiB plus the filesystem's buffered-reader allowance). The same bytes
    under the int header read bitwise (control)."""
    _, C, key, bools = case
    src, s = ones_artifacts[C]
    npz = src / 'surrogate.npz'
    st_blksize, A = _reader_allowance(npz)
    if 8*MiB + A >= 32*MiB:
        pytest.skip(f'non-vacuous: bound 8 MiB + allowance A {A} B >= 32 MiB '
                    f'(st_blksize={st_blksize})')
    arr = np.asarray(s.arrays()[key])
    ints = tuple(int(n) for n in bools)
    assert ints == arr.shape and list(bools) == list(ints)
    assert any(type(n) is bool for n in bools)
    descr = '|b1' if key == 'chi_fallback' else '<f8'
    payload = arr.tobytes()
    good = _npy_raw(descr, repr(ints), payload)
    bad = _npy_raw(descr, repr(bools), payload)
    assert _same(_npy(good), arr)
    numpy_exc, _ = _traced_peak(lambda: _npy(bad))
    assert numpy_exc is not None
    r = sg.read(_swap(src, tmp_path / 'ok', key, good, shape=list(ints)))
    assert _same(r.arrays()[key], arr)
    d = _swap(src, tmp_path / 'bad', key, bad, shape=list(ints))
    assert json.loads((d / 'manifest.json').read_text())['arrays'][key]['shape'] == list(ints)
    calls = _read_array_calls(monkeypatch)
    exc, peak = _traced_peak(lambda: sg.read(d))
    assert isinstance(exc, ValueError), repr(exc)
    assert re.search(rf'\b{key}\b', _tail(exc)), _tail(exc)
    reached = bad in calls
    assert not reached, f'{key} reached read_array'
    assert peak < 8*MiB + A, _read_peak_assert_msg(peak, 8*MiB, A, st_blksize)


BIG_DIMS = [
    # (id, member, header shape: the arrays entry agrees, no data bytes; what refuses it)
    ('D-(2^63-1,0)', 'D', (INTP_MAX, 0), 'numpy'),
    ('D-(0,2^63-1)', 'D', (0, INTP_MAX), 'numpy'),
    ('D-(2^63,0)', 'D', (2**63, 0), 'header'),
    ('D-(0,2^63)', 'D', (0, 2**63), 'header'),
    ('D-(2^64-1,0)', 'D', (2**64 - 1, 0), 'header'),
    ('D-(2^64,0)', 'D', (2**64, 0), 'header'),
    ('D-(0,2^64+1)', 'D', (0, 2**64 + 1), 'header'),
    ('D_std-(2^64,0)', 'D_std', (2**64, 0), 'header'),
    ('axial_current-(0,10^30)', 'axial_current', (0, 10**30), 'header'),
    ('scatter-(0,2^63,1)', 'scatter', (0, 2**63, 1), 'header'),
    ('scatter-(0,1,2^64)', 'scatter', (0, 1, 2**64), 'header'),
    ('D-(-1,0)', 'D', (-1, 0), 'negative'),
    ('D-(0,-1)', 'D', (0, -1), 'negative'),
    ('D-(-2^64,0)', 'D', (-2**64, 0), 'negative'),
    ('scatter-(0,1,-1)', 'scatter', (0, 1, -1), 'negative'),
    ('chi_fallback-(2^63-1,0)', 'chi_fallback', (INTP_MAX, 0), 'set'),
    ('chi_fallback-(0,2^63-1)', 'chi_fallback', (0, INTP_MAX), 'set'),
]


@pytest.mark.parametrize('case', BIG_DIMS, ids=[c[0] for c in BIG_DIMS])
def test_read_header_dimension_bounds(case, tmp_path, base_artifact, monkeypatch):
    """REV-69e7df1-01 (2), M73-M77: header dimensions beside a 0 dimension
    (0 elements, so no data bytes and the length check passes), the arrays
    entry agreeing; each is a ValueError naming the member, with nothing
    allocated (traced peak below 8 MiB plus the filesystem's buffered-reader
    allowance). Dimensions from 0 to 2**63 - 1 (numpy's largest) pass the
    header's dimension rule and reach read_array: 'numpy', a '<f8' member
    numpy refuses ("array is too big", chained as the cause); 'set', a
    '|b1' member numpy makes empty and the set's shape rule (V1) refuses.
    Larger ones (2**63, 2**64 - 1, 2**64 and up, at any position: numpy
    raised OverflowError from 2**64) and negative ones ('negative' named)
    are refused before the member reaches read_array."""
    _, key, shape, who = case
    src, _, _ = base_artifact
    npz = src / 'surrogate.npz'
    st_blksize, A = _reader_allowance(npz)
    if 8*MiB + A >= 32*MiB:
        pytest.skip(f'non-vacuous: bound 8 MiB + allowance A {A} B >= 32 MiB '
                    f'(st_blksize={st_blksize})')
    descr = '|b1' if key == 'chi_fallback' else '<f8'
    data = _npy_raw(descr, repr(shape), b'')
    d = _swap(src, tmp_path / 'a', key, data, shape=list(shape))
    assert json.loads((d / 'manifest.json').read_text())['arrays'][key]['shape'] == list(shape)
    calls = _read_array_calls(monkeypatch)
    exc, peak = _traced_peak(lambda: sg.read(d))
    assert isinstance(exc, ValueError), repr(exc)
    tail = _tail(exc)
    assert re.search(rf'\b{key}\b', tail), tail
    assert peak < 8*MiB + A, _read_peak_assert_msg(peak, 8*MiB, A, st_blksize)
    reached = data in calls
    if who in ('header', 'negative'):
        assert not reached, f'{key} reached read_array'
        if who == 'negative':
            assert 'negative' in tail, tail
    else:
        assert reached, f'{key} did not reach read_array'
        if who == 'numpy':
            assert isinstance(exc.__cause__, ValueError), repr(exc.__cause__)
        else:
            assert re.search(r'\bV1\b', tail), tail

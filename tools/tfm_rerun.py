#!/usr/bin/env python3
"""Repeat the OpenMC calculations of the paper on transient fission matrices.

    python tools/tfm_rerun.py plan
    python tools/tfm_rerun.py example  --work WORK --openmc PREFIX/bin/openmc --threads 4

    python tools/tfm_rerun.py generate --work WORK --groups triga triga-fixed-source --seeds 1-5,801
    python tools/tfm_rerun.py run      --work WORK --groups triga --openmc PREFIX/bin/openmc --threads 12
    python tools/tfm_rerun.py source   --work WORK
    python tools/tfm_rerun.py run      --work WORK --groups triga-fixed-source --openmc PREFIX/bin/openmc --threads 12
    python tools/tfm_rerun.py export   --work WORK --delete-statepoint
    python tools/tfm_rerun.py evaluate --work WORK --cases triga_A triga_R1
    python tools/tfm_rerun.py numbers  --work WORK --out OUT --jobs 4

What runs is listed in ``configs/tfm/rerun.yaml``: groups of runs with their model, tallies, seeds, and histories, and
the time that our runs took. Every run has a directory of its own, ``WORK/<group>/seedNNN`` or, for a group with several
sets of inputs, ``WORK/<group>/<set>/seedNNN``. ``--groups`` takes the names of groups or of sets (``one-speed/box``),
``--seeds`` numbers and ranges (``1-4,801``); without them a step works on everything that is there to do. All
steps can be repeated: what is finished is skipped, and nothing that is finished is overwritten.

``run``, ``source``, ``export``, and ``evaluate`` name what was asked for and is not done, and then end with 3. Asked
for are every run that is generated and, with ``--seeds``, each of these seeds in the groups named, or without
``--groups`` in every group that has a run in WORK. With ``--groups`` alone it is enough that some seeds of the group
are generated; a note gives their number. ``evaluate`` takes every seed that has an export; with ``--seeds`` each of
these seeds is asked for.

**To repeat a run** that is finished, delete ``run.json`` and every export directory (``export*``) in its directory,
then call ``run`` and ``export``. For a fixed-source run with another source, delete its whole directory and start from
``generate``.

**Needed.** OpenMC built from the public fork that ``rerun.yaml`` names (its filters are in no release), and for the
reactors the ENDF/B-VII.1 library in the HDF5 format of OpenMC (``rerun.yaml`` says which one), with
``OPENMC_CROSS_SECTIONS`` set to its ``cross_sections.xml``; a note says so if that file is not ours. This
program needs ``numpy``, ``h5py``, and ``PyYAML``; ``evaluate`` and ``numbers`` need msrnoise.

**Steps.**

- ``plan`` prints runs, time, memory, and disk space. It writes nothing.
- ``generate`` copies geometry, materials, and tallies and writes the settings. ``--scale 0.1`` makes all batches
  ten times smaller. A run that starts from the results of other runs is completed by ``source``.
- ``run`` starts OpenMC in one directory after another on this computer and stops at the first run that fails. What an
  unfinished run left in its directory is deleted before the run starts again. To spread the runs over several
  computers, call it with ``--groups`` and ``--seeds`` for one run at a time. A run that is still going, also when only
  this program was stopped and OpenMC goes on, is not started a second time: the file ``run.lock`` is locked until
  both have ended. On a file system without locks a note says so, and it is up to you.
- ``source`` writes the sources of the fixed-source runs from the source sites of finished runs. Fewer seeds than
  listed are taken only with ``--partial``. Such a source stays partial when the other seeds have run later: every later
  step names the missing seeds, and ``partial_source.json`` beside the manifest of an export holds them. For a source
  from all seeds, delete the directory of the fixed-source run and repeat the steps for it from ``generate`` on.
- ``export`` writes the matrices of every finished run with ``tools/tfm_openmc.py``. ``--delete-statepoint`` removes the
  statepoint after a successful export; source sites that a later run needs are kept (``bank.NNN.h5``). An export that
  is there already must be complete and made from the statepoint beside it (sha256). If it is not, as after a run that
  was repeated, this run fails, the directory to delete is named, and nothing is deleted or overwritten.
- ``volumes`` writes the salt volumes of the MSRE from ``reactors/tfm_inputs/msre_salt_volumes.csv``; ``export`` does so
  when they are missing. ``--recompute`` checks them by ray tracing with ``openmc.lib``.
- ``evaluate`` writes the case files for msrnoise with the sha256 of the exports and computes the kernels K(omega). A case
  that is there and failed a check of msrnoise fails again: it is not computed a second time, and the status is 1. The
  status is 1 also if msrnoise refuses a case. In both the cases after it go on.
- ``numbers`` compares with the numbers of the paper: it calls ``scripts/tfm_paper_numbers.py`` with WORK and passes on
  every other option (``numbers --help`` lists them) and its exit status. Here 1 means that the comparison did not pass.
- ``example`` does all of this for a small set: a box whose exact answer is known, and the TRIGA on a coarse mesh. The
  box must agree with the exact values. For the TRIGA k, the delayed fraction, and the generation time are printed
  beside those of our long runs, with the standard error of the mean of the three short runs, and not checked.

**The same seed does not give the same histories everywhere.** Another compiler or processor changes the last digits,
and the histories drift apart. A repeated run is to be compared within its statistical error, not digit by digit.

Exit status: 0 everything asked for was written or is there already; 1 a run or a check failed; 2 invalid input or a
refusal; 3 something asked for is missing. Then the rest is done, and the last line names each run that was never
generated, has no source yet, has not run, is running in another process, or has no export for ``evaluate``.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
import zipfile
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'configs' / 'tfm' / 'rerun.yaml'
NUMBERS = ROOT / 'scripts' / 'tfm_paper_numbers.py'
EXPECTED = ROOT / 'configs' / 'tfm' / 'expected_values.json'
INPUTS = ROOT / 'reactors' / 'tfm_inputs'
XML = ('geometry.xml', 'materials.xml', 'settings.xml', 'tallies.xml')
RECORD, RUN_RECORD, SOURCE_RECORD = 'generated.json', 'run.json', 'source.json'
PARTIAL, LOCK = 'partial_source.json', 'run.lock'
RESULTS = ('statepoint.*.h5', 'source.*.h5', 'bank.*.h5', 'summary.h5', 'tallies.out')     # of a run; not source.h5
MAX_SEED = 999_999
STATUS = ('Exit status: 0 everything asked for was written or is there already; 1 a run or a check failed; 2 invalid '
          'input or a refusal; 3 (run, source, export, evaluate, example) something asked for is missing: the rest is '
          'done, and the last line names each run that was never generated, has no source yet, has not run, is running '
          'in another process, or has no export for evaluate.')
SOURCE_VERSION = (18, 2)       # format of source.h5 of both commits of the fork
VOLUMES = 'msre_volumes.npz'
TWO_PI = 2 * math.pi
# ray tracing against the table: all salt together, and any bin as a share of the volume of the bin
RAYS, VOLUME_RTOL_TOTAL, VOLUME_TOL_BIN = 16_000_000, 3e-3, 1e-2


class RerunError(Exception):
    """Invalid input or a refusal (exit status 2)."""


class FailedCheck(Exception):
    """A run or a check failed (exit status 1)."""


class Incomplete(Exception):
    """Something asked for is not there; the rest was done (exit status 3)."""


def need(ok, text: str) -> None:
    if not ok:
        raise RerunError(text)


def say(text: str) -> None:
    print(text, flush=True)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def write_new(path: Path, data) -> None:
    """Text, bytes, or a JSON value, complete or not at all."""

    if not isinstance(data, (str, bytes)):
        data = json.dumps(data, indent=1) + '\n'
    part = path.with_name(f'.{path.name}.partial-{os.getpid()}')
    part.write_bytes(data.encode() if isinstance(data, str) else data)
    os.replace(part, path)


def read_record(path: Path, *keys: str) -> dict:
    """A JSON file of this program with these keys."""

    try:
        rec = json.loads(path.read_text(encoding='utf-8'))
    except ValueError as exc:
        raise RerunError(f'{path} is damaged: {exc}') from exc
    lost = [k for k in keys if k not in rec] if isinstance(rec, dict) else keys
    need(isinstance(rec, dict) and not lost, f'{path} is damaged: no {", ".join(lost) or "record"}')
    return rec


def ranges(numbers) -> str:
    """``1-4, 801``"""

    out: list = []
    for i in sorted(numbers):
        if out and i == out[-1][1] + 1:
            out[-1][1] = i
        else:
            out.append([i, i])
    return ', '.join(f'{a}' if a == b else f'{a}{", " if b == a + 1 else "-"}{b}' for a, b in out)


# -------------------------------------------------------------------- groups

@dataclass(frozen=True)
class RunSet:
    """Runs that differ in the seed only."""

    path: str                  # group, or group/set
    spec: dict = field(repr=False, hash=False, compare=False)

    @property
    def group(self) -> str:
        return self.path.split('/')[0]

    @property
    def seeds(self) -> list[int]:
        s = self.spec['seeds']
        return list(range(s[0], s[1] + 1)) if len(s) == 2 else list(s)

    @property
    def exports(self) -> list[tuple[str, str | None]]:
        """Name of each export directory of a run and its mesh, or None for all meshes."""
        e = self.spec['export']
        if not e:
            return []
        return [(f'export_{m}', m) for m in e['meshes']] if 'meshes' in e else [('export', None)]

    @property
    def statepoint(self) -> str:
        return f'statepoint.{self.spec["batches"]}.h5'


def read_config(path: Path = CONFIG) -> dict:
    import yaml
    try:
        cfg = yaml.safe_load(Path(path).read_text(encoding='utf-8'))
    except (OSError, yaml.YAMLError) as exc:
        raise RerunError(f'cannot read {path}: {exc}') from exc
    need(isinstance(cfg, dict) and cfg.get('format') == 'tfm-rerun/1', f'{path} is not a tfm-rerun/1 file')
    return cfg


def run_sets(cfg: dict, example: bool = False) -> dict[str, RunSet]:
    out = {}
    for name, g in (cfg['example'] if example else cfg)['groups'].items():
        for path, spec in ([(f'{name}/{s}', v) for s, v in g['sets'].items()] if 'sets' in g else [(name, g)]):
            out[path] = RunSet(path, spec)
    return out


def parse_seeds(text: str | None) -> set[int] | None:
    if text is None:
        return None
    seeds = set()
    for part in text.split(','):
        m = re.fullmatch(r'\s*(\d+)(?:-(\d+))?\s*', part)
        need(m and int(m[1]) <= int(m[2] or m[1]), f'--seeds {text!r}: numbers and ranges are expected, as in 1-4,801')
        need(int(m[2] or m[1]) <= MAX_SEED, f'--seeds {text!r}: no seed is larger than {MAX_SEED}')
        seeds.update(range(int(m[1]), int(m[2] or m[1]) + 1))
    return seeds


def select(sets: dict[str, RunSet], groups, seeds: set[int] | None) -> list[tuple[RunSet, list[int]]]:
    """The sets of these groups, each with those of its seeds that are asked for. A set without one is left out; a group
    or a seed that leads to no run at all is refused."""

    if groups:
        known = set(sets) | {s.group for s in sets.values()}
        unknown = sorted(set(groups) - known)
        need(not unknown, f'unknown group {", ".join(unknown)}; the groups are {", ".join(sorted(known))}')
    chosen = [s for s in sets.values() if not groups or s.path in groups or s.group in groups]
    out = [(s, [i for i in s.seeds if seeds is None or i in seeds]) for s in chosen]
    out = [(s, i) for s, i in out if i]
    where = f'the groups {", ".join(groups)}' if groups else 'the list'
    lost = (seeds or set()) - {i for _, ids in out for i in ids}
    need(not lost, f'no run in {where} has the seeds {ranges(lost)}')
    empty = [g for g in groups or [] if not any(g in (s.path, s.group) for s, _ in out)]
    need(out and not empty, f'no run of {", ".join(empty) or where} has these seeds')
    return out


def run_dir(work: Path, s: RunSet, seed: int) -> Path:
    return work / s.path / f'seed{seed:03d}'


def names(runs: list[tuple[RunSet, int]]) -> str:
    """``triga seeds 3-60, msre seed 1``"""

    by_set: dict[str, list[int]] = {}
    for s, seed in runs:
        by_set.setdefault(s.path, []).append(seed)
    return ', '.join(f'{p} seed{"s" if len(i) > 1 else ""} {ranges(i)}' for p, i in by_set.items())


def not_generated(work: Path, chosen: list, groups, seeds: set[int] | None) -> list[str]:
    """What ``--groups`` and ``--seeds`` ask for and the step generate has not written, in words. The rule is in the
    text at the top of the program."""

    there = {s.path: [i for i in s.seeds if (run_dir(work, s, i) / RECORD).is_file()] for s, _ in chosen}
    if seeds is None:
        out = [f'any run of {g}' for g in groups or [] if not any(there[s.path] for s, _ in chosen
                                                                  if g in (s.path, s.group))]
        for s, ids in chosen if groups else []:
            if 0 < len(there[s.path]) < len(ids):
                say(f'note: {s.path}: {len(there[s.path])} of its {len(ids)} runs are generated')
    else:
        asked = [(s, ids) for s, ids in chosen if groups or there[s.path]]
        lost = [(s, i) for s, ids in asked for i in ids if i not in there[s.path]]
        nowhere = {i for _, ids in chosen for i in ids} - {i for _, ids in asked for i in ids}
        out = [*([names(lost)] if lost else []), *([f'seeds {ranges(nowhere)} of any group'] if nowhere else [])]
    return [f'not generated: {", ".join(out)}'] if out else []


def scaled(spec: dict, scale: float) -> int:
    need(0 < scale <= 100, '--scale must be positive, and at most 100')
    return max(100, round(spec['particles'] * scale))


# ---------------------------------------------------------------------- plan

def plan_rows(chosen: list[tuple[RunSet, list[int]]], scale: float = 1.0) -> list[dict]:
    rows = []
    for s, seeds in chosen:
        m, share = s.spec['measured'], len(seeds) / len(s.seeds)
        hours = m['hours'] * share * scaled(s.spec, scale) / s.spec['particles']
        batches = s.spec['batches'] - s.spec.get('inactive', 0)
        rows.append({'set': s.path, 'runs': len(seeds), 'histories': scaled(s.spec, scale) * batches, 'hours': hours,
                     'threads': m['threads'], 'thread_hours': hours * m['threads'], 'processor': m['processor'],
                     'memory_gb': m['memory_gb'], 'kept_gb': m['kept_gb'] * len(seeds),
                     'statepoint_gb': m['statepoint_gb'], 'all_gb': (m['kept_gb'] + m['statepoint_gb']) * len(seeds),
                     'commit': s.spec['commit'], 'estimated': m.get('estimated', [])})
    return rows


def plan(cfg: dict, chosen: list, scale: float, threads: int) -> None:
    rows = plan_rows(chosen, scale)
    say(f'{"runs of":44} {"runs":>4} {"histories":>10} {"hours":>7} {"threads":>7} {"thread-h":>8} {"GB mem":>6} '
        f'{"GB disk":>7}  fork commit')
    for r in rows:
        memory = f'{r["memory_gb"]:.1f}{"*" if "memory_gb" in r["estimated"] else " "}'
        say(f'{r["set"]:44} {r["runs"]:4d} {r["histories"]:10.2e} {r["hours"]:7.2f} {r["threads"]:7d} '
            f'{r["thread_hours"]:8.1f} {memory:>7}{r["kept_gb"]:7.2f}  {r["commit"]}')
    total = sum(r['thread_hours'] for r in rows)
    say(f'{"all":44} {sum(r["runs"] for r in rows):4d} {"":10} {"":7} {"":7} {total:8.1f}')
    say(f'{total / threads:.1f} hours ({total / threads / 24:.1f} days) on {threads} threads, one run after another, '
        'if a thread is as fast as ours were')
    say(f'disk: {sum(r["kept_gb"] for r in rows):.1f} GB with export --delete-statepoint, '
        f'{sum(r["all_gb"] for r in rows):.1f} GB with all statepoints')
    say('hours: measured on ' + ', '.join(sorted({r['processor'] for r in rows}))
        + ('; * estimated' if any('memory_gb' in r['estimated'] for r in rows) else ''))
    say(f'OpenMC: {cfg["openmc"]["repository"]}; one build is enough for all groups, commit {cfg["openmc"]["commit"]} '
        '(the table names the commit of our runs)')


# ------------------------------------------------------------------ generate

def element(name: str, value) -> ET.Element:
    """``{'mesh': {'@id': 1, 'dimension': '2 2'}}`` as XML."""

    node = ET.Element(name)
    if isinstance(value, dict):
        for key, v in value.items():
            if key.startswith('@'):
                node.set(key[1:], str(v))
            else:
                node.append(element(key, v))
    else:
        node.text = {True: 'true', False: 'false'}[value] if isinstance(value, bool) else str(value)
    return node


def settings_text(spec: dict, seed: int, particles: int, sources: list[ET.Element] | None = None) -> str:
    """``settings.xml`` of a run: that of the deck with the histories of the run, then its options in their order."""

    deck = ROOT / spec['deck'] / 'settings.xml'
    numbers = {'particles': particles, 'batches': spec['batches'], 'inactive': spec.get('inactive')}
    if 'options' not in spec:                  # the file of the deck is complete; only its numbers change
        text = deck.read_text(encoding='utf-8')
        for tag, value in {**numbers, 'seed': seed}.items():
            text, n = re.subn(rf'(<{tag}>)[^<]*(</{tag}>)', rf'\g<1>{value}\g<2>', text)
            need(n == 1, f'{deck}: <{tag}> is there {n} times')
        return text
    root = ET.parse(deck).getroot()
    for tag, value in numbers.items():
        node = root.find(tag)
        if value is None:
            root.remove(node)
        else:
            node.text = str(value)
    if 'source' in spec:
        root.find('run_mode').text = 'fixed source'
        i = list(root).index(root.find('source'))
        root.remove(root[i])
        if spec['source']['kind'] == 'sites':
            root.insert(i, ET.Element('source', {'type': 'file', 'strength': '1.0', 'file': 'source.h5'}))
    for option in spec['options']:
        if option == 'seed':
            root.append(element('seed', seed))
        elif option == 'sources':
            root.extend(sources)
        else:
            (name, value), = option.items()
            root.append(element(name, value))
    ET.indent(root, '  ')
    return "<?xml version='1.0' encoding='UTF-8'?>\n" + ET.tostring(root, encoding='unicode')


def write_cross_sections(path: Path, medium: dict) -> None:
    """The one-group library of the one-speed medium, in the multigroup format of OpenMC."""

    import h5py
    absorption, fission, beta = medium['sigma_a'], medium['nu_sigma_f'], medium['beta']
    total = 1 / (3 * medium['D'])
    part = path.with_name(f'.{path.name}.partial-{os.getpid()}')
    with h5py.File(part, 'w') as f:
        f.attrs['filetype'], f.attrs['version'] = np.bytes_('mgxs'), np.array([1, 0])
        f.attrs['energy_groups'], f.attrs['delayed_groups'] = 1, 1
        f.attrs['group structure'] = np.array(medium['group_edges_eV'], dtype=float)
        g = f.create_group(medium['name'])
        g.attrs['fissionable'], g.attrs['order'] = True, 0
        g.attrs['representation'] = np.bytes_('isotropic')
        g.attrs['scatter_format'], g.attrs['scatter_shape'] = np.bytes_('legendre'), np.bytes_("[G][G'][Order]")
        name = f'{medium["temperature_K"]}K'
        g.create_group('kTs')[name] = medium['temperature_K'] * 8.617333262e-5
        x = g.create_group(name)
        for key, value in {'total': [total], 'absorption': [absorption], 'chi-prompt': [1.0], 'chi-delayed': [[1.0]],
                           'prompt-nu-fission': [fission * (1 - beta)], 'delayed-nu-fission': [[fission * beta]],
                           'decay-rate': [medium['lambda']], 'inverse-velocity': [1 / medium['v']],
                           'scatter_data/g_min': [1], 'scatter_data/g_max': [1],
                           'scatter_data/scatter_matrix': [total - absorption]}.items():
            x[key] = np.array(value)
    os.replace(part, path)


def input_hashes(path: Path) -> dict:
    return {n: sha256(path / n) for n in (*XML, 'mgxs.h5', 'source.h5') if (path / n).is_file()}


def generate_one(cfg: dict, work: Path, s: RunSet, seed: int, scale: float) -> str:
    """Write the inputs of one run and return what was done."""

    path, spec, particles = run_dir(work, s, seed), s.spec, scaled(s.spec, scale)
    if (path / RECORD).is_file():
        old = read_record(path / RECORD, 'particles_per_batch')
        need(old['particles_per_batch'] == particles, f'{path} was generated with {old["particles_per_batch"]} '
             f'histories per batch, not {particles}; use another --work directory for another --scale')
        return 'there'
    need(not (path / RUN_RECORD).exists(), f'{path} holds a run without {RECORD}')
    path.mkdir(parents=True, exist_ok=True)
    deck = ROOT / spec['deck']
    for name, src in (('geometry.xml', deck / 'geometry.xml'), ('materials.xml', deck / 'materials.xml'),
                      ('tallies.xml', INPUTS / 'tallies' / f'{spec["tallies"]}.xml')):
        write_new(path / name, src.read_bytes())
    later = 'source' in spec
    if not later or spec['source']['kind'] == 'sites':
        write_new(path / 'settings.xml', settings_text(spec, seed, particles))
    if 'one_speed' in spec['tallies']:
        write_cross_sections(path / 'mgxs.h5', cfg['one_speed_medium'])
    write_new(path / RECORD, {'set': s.path, 'seed': seed, 'particles_per_batch': particles, 'batches': spec['batches'],
                              'inactive': spec.get('inactive', 0), 'inputs_sha256': input_hashes(path)})
    return 'written; its source follows with the step source' if later else 'written'


def generate(cfg: dict, work: Path, chosen: list, scale: float) -> None:
    for s, seeds in chosen:
        for seed in seeds:
            say(f'{s.path} seed {seed}: {generate_one(cfg, work, s, seed, scale)}{mark(run_dir(work, s, seed))}')


def record_of(work: Path, s: RunSet, seed: int) -> dict | None:
    """The record of ``generate``; None if there is no such run. The inputs must still be as written."""

    path = run_dir(work, s, seed)
    if not (path / RECORD).is_file():
        return None
    rec = read_record(path / RECORD, 'particles_per_batch', 'inputs_sha256')
    now = input_hashes(path)
    changed = [n for n, h in rec['inputs_sha256'].items() if now.get(n) != h]
    need(not changed, f'{path}: {", ".join(changed)} changed since it was written')
    need(not (path / 'model.xml').exists(), f'{path}: model.xml is not of this program, and OpenMC runs it in place of '
                                            'the separate files; remove it')
    return rec


def partial_source(path: Path) -> dict | None:
    """What a source made with ``--partial`` was made from; None if no seed is missing or there is no source."""

    if not (path / SOURCE_RECORD).is_file():
        return None
    rec = read_record(path / SOURCE_RECORD, 'from', 'files', 'seeds_missing')
    return {'note': 'the source of this run was made with --partial, from fewer seeds than listed', 'from': rec['from'],
            'seeds_used': sorted(map(int, rec['files'])),
            'seeds_missing': rec['seeds_missing']} if rec['seeds_missing'] else None


def mark(path: Path) -> str:
    """Text for the line of a run whose source is partial, else nothing."""

    p = partial_source(path)
    return f'; PARTIAL source, without {p["from"]} seeds {ranges(p["seeds_missing"])}' if p else ''


# ----------------------------------------------------------------------- run

def openmc_version(openmc: Path) -> dict:
    try:
        text = subprocess.run([str(openmc), '--version'], capture_output=True, text=True, check=False,
                              timeout=60).stdout
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RerunError(f'--openmc {openmc}: {exc}') from exc
    version, commit = re.search(r'OpenMC version (\S+)', text), re.search(r'(?:Commit hash|Git SHA1): (\w+)', text)
    need(version, f'--openmc {openmc} does not print an OpenMC version')
    return {'version': version[1], 'commit': commit and commit[1]}


@contextmanager
def locked(path: Path):
    """Lock ``run.lock`` in a run directory and give its number, which OpenMC inherits: the lock holds until both have
    ended, whichever is stopped first."""

    import fcntl
    with open(path / LOCK, 'a') as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise Incomplete(f'{path} is being run by another process') from exc
        except OSError as exc:
            say(f'note: {path / LOCK} cannot be locked ({exc}); make sure that this run is not going already')
        yield f.fileno()


def run_one(work: Path, s: RunSet, seed: int, openmc: Path, threads: int, env: dict, build: dict) -> bool:
    """Run OpenMC in one directory. True if it ran, False if it was finished before."""

    path = run_dir(work, s, seed)
    if (path / RUN_RECORD).is_file():
        return False
    missing = [n for n in ('settings.xml', *(['source.h5'] if s.spec.get('source', {}).get('kind') == 'sites' else []))
               if not (path / n).is_file()]
    need(not missing, f'{path}: no {", ".join(missing)}; the step source writes it once the group '
                      f'{s.spec.get("source", {}).get("from")} has run')
    with locked(path) as lock:
        if (path / RUN_RECORD).is_file():          # another process has just finished it
            return False
        for old in [p for pattern in RESULTS for p in path.glob(pattern)]:
            old.unlink()
        say(f'{s.path} seed {seed}: running, log in {path / "openmc.log"}{mark(path)}')
        start = time.time()
        with open(path / 'openmc.log', 'wb') as log:
            code = subprocess.run([str(openmc), '-s', str(threads)], cwd=path, env=env, stdout=log,
                                  stderr=subprocess.STDOUT, check=False, pass_fds=(lock,)).returncode
        if code or not (path / s.statepoint).is_file() or not (path / 'summary.h5').is_file():
            raise FailedCheck(f'{path}: OpenMC ended with status {code}'
                              f'{"" if code else " but wrote no results"}; see openmc.log there')
        wall = round(time.time() - start, 1)
        write_new(path / RUN_RECORD, {'wall_s': wall, 'threads': threads, **build,
                                      'openmc': str(openmc), 'openmc_sha256': sha256(openmc),
                                      'cross_sections': env.get('OPENMC_CROSS_SECTIONS'),
                                      'statepoint': s.statepoint, 'inputs_sha256': input_hashes(path)})
    say(f'  {wall:.0f} s')
    return True


def build_notes(cfg: dict, build: dict, sets: list[RunSet]) -> None:
    """Say so if our runs were made with another commit, and that one build is enough."""

    one, mine = cfg['openmc']['commit'], build['commit'] or ''
    for commit in sorted({s.spec['commit'] for s in sets}):
        groups = ', '.join(sorted({s.path for s in sets if s.spec['commit'] == commit}))
        if mine.startswith(one) and commit != one:
            say(f'note: commit {commit} made our runs of {groups}; your build of {one} is right for them too')
        elif not mine.startswith(commit):
            say(f'note: this OpenMC prints commit {build["commit"]}; ours was {commit} for {groups}. '
                f'One build is enough for all groups: commit {one}')


def run(cfg: dict, work: Path, chosen: list, openmc: Path, threads: int, cross_sections: Path | None,
        lost: list[str] = ()) -> None:
    """``lost``: what was asked for and is not generated, in words."""

    openmc = Path(shutil.which(openmc) or openmc).resolve()
    need(openmc.is_file(), f'--openmc {openmc} does not exist')
    need(threads > 0, '--threads must be positive')
    env, build = dict(os.environ), openmc_version(openmc)
    if cross_sections is not None:
        env['OPENMC_CROSS_SECTIONS'] = str(cross_sections.resolve())
    todo = [(s, seed) for s, seeds in chosen for seed in seeds if record_of(work, s, seed)]
    if not todo:
        raise Incomplete('; '.join([f'no run is generated in {work}', *lost]))
    no_data = ('one-speed', 'example-box')

    def without_source(s, seed):
        return 'source' in s.spec and not (run_dir(work, s, seed) / SOURCE_RECORD).is_file()

    def will_start(s, seed):
        return not (run_dir(work, s, seed) / RUN_RECORD).is_file() and not without_source(s, seed)

    if any(s.group not in no_data for s, _ in todo):
        data = env.get('OPENMC_CROSS_SECTIONS')
        need(data and Path(data).is_file(), 'set OPENMC_CROSS_SECTIONS, or --cross-sections, to the cross_sections.xml '
                                            'of the ENDF/B-VII.1 library')
        if any(will_start(s, seed) and s.group not in no_data for s, seed in todo) and \
                sha256(Path(data)) != cfg['openmc']['cross_sections_sha256']:
            say(f'note: {data} is not the cross_sections.xml of our runs (sha256); configs/tfm/rerun.yaml says which '
                'library that is')
    build_notes(cfg, build, [s for s, _ in todo])
    waiting, busy, failed = [], [], None
    for k, (s, seed) in enumerate(todo):
        path = run_dir(work, s, seed)
        if without_source(s, seed) and not (path / RUN_RECORD).is_file():
            say(f'{s.path} seed {seed}: not run, its source is missing (step source)')
            waiting.append((s, seed))
            continue
        try:
            if not run_one(work, s, seed, openmc, threads, env, build):
                say(f'{s.path} seed {seed}: there{mark(path)}')
        except Incomplete as exc:
            say(f'{s.path} seed {seed}: not run, {exc}')
            busy.append((s, seed))
        except FailedCheck as exc:
            rest = [(q, i) for q, i in todo[k + 1:] if not (run_dir(work, q, i) / RUN_RECORD).is_file()]
            failed = [str(exc), *([f'{len(rest)} not started after it: {names(rest)}'] if rest else [])]
            break
    undone = [*lost, *([f'without a source (step source): {names(waiting)}'] if waiting else []),
              *([f'running in another process: {names(busy)}'] if busy else [])]
    if failed:
        raise FailedCheck('; '.join([*failed, *undone]))
    if undone:
        raise Incomplete('; '.join(undone))


# -------------------------------------------------------------------- source

def later_needs(sets: dict[str, RunSet]) -> dict[tuple[str, int], set[int]]:
    """(set, seed) -> batches whose source sites another run starts from."""

    out: dict = {}
    for s in sets.values():
        src = s.spec.get('source')
        if src:
            for r in src['runs'].values() if 'runs' in src else [src]:
                for seed in r['seeds']:
                    out.setdefault((src['from'], seed), set()).add(r['batch'])
    return out


def bank_file(path: Path, batch: int) -> Path | None:
    """The file in a run directory that holds the source sites of this batch."""

    return next((p for p in (path / f'source.{batch}.h5', path / f'bank.{batch}.h5', path / f'statepoint.{batch}.h5')
                 if p.is_file()), None)


def read_sites(path: Path) -> np.ndarray:
    import h5py
    try:
        with h5py.File(path, 'r') as f:
            need('source_bank' in f, f'{path} holds no source sites')
            return f['source_bank'][()]
    except (OSError, LookupError, TypeError, ValueError, RuntimeError) as exc:       # a damaged file
        raise RerunError(f'{path} cannot be read: {exc}') from exc


def write_sites(path: Path, sites: np.ndarray) -> None:
    """Source file of OpenMC."""

    import h5py
    part = path.with_name(f'.{path.name}.partial-{os.getpid()}')
    with h5py.File(part, 'w') as f:
        f.attrs['filetype'], f.attrs['version'] = np.bytes_('source'), np.array(SOURCE_VERSION)
        f['source_bank'] = sites
    os.replace(part, path)


def random_sites(n_sites: int, n_take: int, draw: int, file_sha256: str) -> np.ndarray:
    """Indices of ``n_take`` of ``n_sites`` sites, without replacement and in ascending order. Site j is drawn if the
    sha256 of the text ``draw:file_sha256:j`` is one of the ``n_take`` smallest; a given file gives the same choice."""

    need(0 < n_take <= n_sites, f'{n_take} sites are asked for, the file holds {n_sites}')
    keys = [hashlib.sha256(f'{draw}:{file_sha256}:{j}'.encode()).digest() for j in range(n_sites)]
    return np.sort(np.array(sorted(range(n_sites), key=keys.__getitem__)[:n_take], dtype=np.int64))


def join_sites(files: list[Path], born: str, per_file: int | None = None, draw: int | None = None) -> np.ndarray:
    """The source sites of the files, one file after another: all or only those born prompt, or a random part of each
    file. All start at time 0; everything else stays as it was."""

    parts = []
    for path in files:
        sites = read_sites(path)
        if per_file is not None:
            sites = sites[random_sites(len(sites), min(per_file, len(sites)), draw, sha256(path))]
        parts.append(sites[sites['delayed_group'] == 0] if born == 'prompt' else sites)
    joined = np.concatenate(parts)
    joined['time'] = 0.0
    return joined


def salt_table(mesh: str) -> dict[str, np.ndarray]:
    """``reactors/tfm_inputs/msre_salt_volumes.csv``: edges and volumes of the bins of mesh C2 or C1, in their order."""

    with open(INPUTS / 'msre_salt_volumes.csv', newline='', encoding='utf-8') as f:
        rows = [r for r in csv.DictReader(f) if r['mesh'] == mesh]
    n = {'C2': 336, 'C1': 98}[mesh]
    need([int(r['bin']) for r in rows] == list(range(n)), f'msre_salt_volumes.csv: {mesh} must have {n} bins in order')
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0] if k not in ('mesh', 'bin')}


def column_sources(cfg: dict, spec: dict, energies: np.ndarray, weights: np.ndarray) -> list[ET.Element]:
    """One source per bin with salt: uniform in its salt, with the energies of delayed neutrons.

    All bins have the same strength. In a bin with the sample basket the salt and the basket get a source each, in the
    ratio of the salt that they hold."""

    v, src, share = salt_table('C2'), spec['source'], cfg['msre_basket_salt_fraction']
    salt, basket = v['salt_volume_cm3'], v['basket_volume_cm3']
    bins = np.flatnonzero(salt + share * basket > 1e-9 * v['bin_volume_cm3'])
    spectrum = ' '.join(repr(float(x)) for x in (*energies, *(weights / weights.sum())))
    out = []
    for b in bins.tolist():
        whole, all_salt = 1.0 / bins.size, float(salt[b] + share * basket[b])
        parts = [(src['salt_material'], whole * float(salt[b]) / all_salt if basket[b] > 0 else whole)]
        if basket[b] > 0:
            parts.append((src['basket_material'], whole * (share * float(basket[b])) / all_salt))
        r0, r1, z0, z1 = (float(v[k][b]) for k in ('r_lower_cm', 'r_upper_cm', 'z_lower_cm', 'z_upper_cm'))
        for material, strength in parts:
            out.append(element('source', {
                '@type': 'independent', '@strength': repr(strength), '@particle': 'neutron',
                'space': {'@type': 'cylindrical', 'r': {'@type': 'powerlaw', '@parameters': f'{r0!r} {r1!r} 1'},
                          'phi': {'@type': 'uniform', '@parameters': f'0.0 {TWO_PI!r}'},
                          'z': {'@type': 'uniform', '@parameters': f'{z0!r} {z1!r}'}, 'origin': '0.0 0.0 0.0'},
                'angle': {'@type': 'isotropic'}, 'energy': {'@type': 'discrete', 'parameters': spectrum},
                'constraints': {'domain_type': 'material', 'domain_ids': material, 'rejection_strategy': 'resample'}}))
    return out


def source_one(cfg: dict, work: Path, sets: dict[str, RunSet], s: RunSet, seed: int, partial: bool) -> str:
    path, src = run_dir(work, s, seed), s.spec['source']
    if (path / SOURCE_RECORD).is_file():
        return 'there' + (f'{mark(path)}; for all seeds delete {path} and repeat from the step generate on'
                          if mark(path) else '')
    rec = record_of(work, s, seed)
    need(rec, f'{path} is not generated')
    r = src['runs'][seed] if 'runs' in src else src
    origin = sets[src['from']]
    files = {}
    for i in r['seeds']:
        there = run_dir(work, origin, i)
        held = bank_file(there, r['batch']) if (there / RUN_RECORD).is_file() else None
        if held:
            files[i] = held
    missing = [i for i in r['seeds'] if i not in files]
    if missing and not (partial and files):
        return f'waits for {origin.path} seeds {ranges(missing)}'
    used = {str(i): {'file': f.name, 'sha256': sha256(f)} for i, f in files.items()}
    if src['kind'] == 'sites':
        sites = join_sites(list(files.values()), src['born'], src.get('sites_per_seed'), r.get('draw'))
        need(len(sites), f'{path}: no source site is left')
        write_sites(path / 'source.h5', sites)
    else:
        parts = [x[x['delayed_group'] >= 1] for x in map(read_sites, files.values())]
        sites = np.concatenate(parts)
        need(len(sites), f'{path}: no neutron born delayed among the source sites')
        text = settings_text(s.spec, seed, rec['particles_per_batch'],
                             column_sources(cfg, s.spec, sites['E'].astype(float), sites['wgt'].astype(float)))
        write_new(path / 'settings.xml', text)
    write_new(path / SOURCE_RECORD, {'from': origin.path, 'batch': r['batch'], 'files': used, 'sites': len(sites),
                                     'seeds_missing': missing})
    write_new(path / RECORD, {**rec, 'inputs_sha256': input_hashes(path)})
    return f'{len(sites)} sites{mark(path)}'


def source(cfg: dict, work: Path, sets: dict[str, RunSet], chosen: list, partial: bool, lost: list[str] = ()) -> None:
    """``lost``: what was asked for and is not generated, in words."""

    waits, written = [], 0
    for s, seeds in chosen:
        for seed in seeds:
            if run_dir(work, s, seed).joinpath(RECORD).is_file():
                done = source_one(cfg, work, sets, s, seed, partial)
                if done.startswith('waits'):
                    waits.append((s, seed))
                else:
                    written += 1
                say(f'{s.path} seed {seed}: {done}')
    undone = [*([] if waits or written else [f'no fixed-source run is generated in {work}']), *lost,
              *([f'waiting for other runs: {names(waits)}; run these others first, or take fewer seeds with --partial']
                if waits else [])]
    if undone:
        raise Incomplete('; '.join(undone))


# ------------------------------------------------------------------- volumes

def volume_arrays(cfg: dict) -> dict[str, np.ndarray]:
    """The volumes in the form that tools/tfm_openmc.py reads."""

    out = {}
    for mesh in ('C2', 'C1'):
        v = salt_table(mesh)
        out.update({f'{mesh}_bin_volume_cm3': v['bin_volume_cm3'], f'{mesh}_salt_volume_cm3': v['salt_volume_cm3'],
                    f'{mesh}_salt_eq_volume_cm3':
                        v['salt_volume_cm3'] + cfg['msre_basket_salt_fraction'] * v['basket_volume_cm3']})
    return out


def volumes(cfg: dict, work: Path) -> Path:
    path = work / VOLUMES
    arrays = volume_arrays(cfg)
    if path.is_file():
        try:
            with np.load(path) as z:
                same = set(z.files) == set(arrays) and all(np.array_equal(z[k], arrays[k]) for k in arrays)
        except (OSError, ValueError, EOFError, zipfile.BadZipFile) as exc:
            raise RerunError(f'{path} cannot be read ({exc}); delete it, and it is written again') from exc
        need(same, f'{path} holds other volumes')
        return path
    work.mkdir(parents=True, exist_ok=True)
    part = work / f'.partial-{os.getpid()}.npz'
    np.savez(part, **arrays)
    os.replace(part, path)
    return path


def compare_volumes(traced: dict[str, np.ndarray], v: dict[str, np.ndarray]) -> tuple[dict, bool]:
    """Ray-traced volumes per bin of the salt and the basket against the table."""

    out, ok = {}, True
    for name in ('salt', 'basket'):
        a, b = traced[name], v[f'{name}_volume_cm3']
        total, worst = abs(a.sum() / b.sum() - 1), float((abs(a - b) / v['bin_volume_cm3']).max())
        good = bool(total <= VOLUME_RTOL_TOTAL and worst <= VOLUME_TOL_BIN)
        out[name], ok = {'total_relative': float(total), 'worst_bin_share_of_bin': worst, 'pass': good}, ok and good
    return out, ok


# A process of its own, because an error in OpenMC ends the process that called it.
TRACE = '''
import json, math, sys
import numpy as np
import openmc.lib
r, z, rays, materials = json.loads(sys.argv[1])
openmc.lib.init()
mesh = openmc.lib.CylindricalMesh()
mesh.set_grid(r, [0.0, 2 * math.pi], z)
found = mesh.material_volumes(n_samples=rays, max_materials=8)
np.savez('traced.npz', **{name: np.array(found[number], dtype=float) for name, number in materials.items()})
openmc.lib.finalize()
'''


def recompute_volumes(cfg: dict, work: Path, rays: int) -> None:
    """Trace rays through the model with the reader's own OpenMC and compare with the table."""

    try:
        import openmc.lib    # noqa: F401 - used by TRACE
    except ImportError as exc:
        raise RerunError(f'--recompute needs the Python package of the fork: {exc}') from exc
    v = salt_table('C2')
    model = work / 'msre_volumes_check'
    model.mkdir(parents=True, exist_ok=True)
    for name in XML[:3]:
        shutil.copyfile(ROOT / 'reactors' / 'MSRE-OpenMC_c3' / name, model / name)
    r = [*v['r_lower_cm'][:12], v['r_upper_cm'][11]]
    z = [*v['z_lower_cm'][::12], v['z_upper_cm'][-1]]
    src = cfg['groups']['msre-columns-and-time-bins']['sets']['columns']['source']
    task = [[float(x) for x in r], [float(x) for x in z], rays, {k: src[f'{k}_material'] for k in ('salt', 'basket')}]
    out, log = model / 'traced.npz', model / 'openmc.log'
    out.unlink(missing_ok=True)
    with open(log, 'wb') as f:
        code = subprocess.run([sys.executable, '-c', TRACE, json.dumps(task)], cwd=model, stdout=f,
                              stderr=subprocess.STDOUT, check=False).returncode
    need(code == 0 and out.is_file(), f'OpenMC could not trace the volumes (status {code}); see {log}. Is '
                                      'OPENMC_CROSS_SECTIONS the cross_sections.xml of the ENDF/B-VII.1 library?')
    with np.load(out) as traced_file:
        traced = dict(traced_file)
    result, ok = compare_volumes(traced, v)
    write_new(model / 'comparison.json', {'rays': rays, **result, 'limits': [VOLUME_RTOL_TOTAL, VOLUME_TOL_BIN]})
    for name, x in result.items():
        say(f'{name}: total differs by {x["total_relative"]:.1e}, worst bin by {x["worst_bin_share_of_bin"]:.1e} of '
            f'its volume: {"agrees" if x["pass"] else "DIFFERS"}')
    if not ok:
        raise FailedCheck('the ray-traced volumes differ from the table by more than the limits')


# -------------------------------------------------------------------- export

def exporter():
    here = str(ROOT / 'tools')
    sys.path.insert(0, here)
    try:
        import tfm_openmc
    finally:
        if here in sys.path:                    # by value: the import may have put another entry first
            sys.path.remove(here)
    return tfm_openmc


def unreadable(*files: Path) -> list[str]:
    """Those of the files that are not HDF5, else all, in words."""

    import h5py
    bad = [p.name for p in files if not h5py.is_hdf5(p)]
    return [f'{n} cannot be read' for n in bad] or [f'no export from {" and ".join(p.name for p in files)}']


@contextmanager
def of_this_run():
    """What is refused in here is wrong in the files of one run: that run fails, and the others go on."""

    try:
        yield
    except RerunError as exc:
        raise FailedCheck(str(exc)) from exc


def repeat(path: Path) -> str:
    return f'to repeat the run, delete {path / RUN_RECORD} and every export directory beside it'


def check_exports(path: Path, exports: list[str], statepoint: Path, digest: str | None) -> None:
    """Each export must hold the files of its manifest and come from the statepoint. ``digest``: its sha256, or None if
    it is gone."""

    broken, other = [], []
    for out in (path / name for name in exports):
        try:
            rec = read_record(out / exporter().MANIFEST, 'statepoint', 'artifacts_sha256')
            files = rec['artifacts_sha256'].items()
            if not files or any(not (out / n).is_file() or sha256(out / n) != h for n, h in files):
                broken.append(str(out))
            elif digest and rec['statepoint']['sha256'] != digest:
                other.append(str(out))
        except (RerunError, LookupError, TypeError, AttributeError):          # a damaged manifest
            broken.append(str(out))
    need(not broken, f'{" and ".join(broken)}: files are missing or not those of the manifest; nothing is deleted. ' +
         (f'Delete {" and ".join(broken)} and call export again' if digest else
          f'The statepoint is gone; {repeat(path)}'))
    need(not other, f'{" and ".join(other)}: not made from {statepoint} as it is now; nothing is deleted or '
         f'overwritten. If the run was repeated after the export, delete {" and ".join(other)} and call export again. '
         f'If not, the statepoint is damaged and the export is still right; {repeat(path)}')


def export_one(cfg: dict, work: Path, s: RunSet, seed: int, keep_batches: set[int], delete: bool) -> str:
    path = run_dir(work, s, seed)
    if not (path / RUN_RECORD).is_file():
        return 'not run yet'
    if not s.exports:
        return 'its numbers are read from the statepoint, which is kept'
    record_of(work, s, seed)
    with of_this_run():
        ran = read_record(path / RUN_RECORD, 'openmc', 'openmc_sha256', 'cross_sections')
    tool, statepoint, partial = exporter(), path / s.statepoint, partial_source(path)
    new = [(name, mesh) for name, mesh in s.exports if not (path / name / tool.MANIFEST).is_file()]
    old = [name for name, mesh in s.exports if (name, mesh) not in new]
    digest = sha256(statepoint) if statepoint.is_file() and (old or delete) else None
    with of_this_run():
        check_exports(path, old, statepoint, digest)
        need(not new or statepoint.is_file(),
             f'{statepoint} is gone, and {", ".join(n for n, _ in new)} is missing; {repeat(path)}')
    if new:
        openmc = Path(ran['openmc'])
        same = openmc.is_file() and sha256(openmc) == ran['openmc_sha256']
        if not same:
            say(f'note: {openmc} is not the executable that ran; the export does not name a build')
        model, data = s.spec['export']['model'], ran['cross_sections']
        salt = volumes(cfg, work) if model == 'msre' and any(mesh is None for _, mesh in new) else None
        for name, mesh in new:
            try:
                tool.export(statepoint, path / 'summary.h5', model, path / name, mesh=mesh,
                            openmc=openmc if same else None,
                            volumes=salt if mesh is None else None,
                            cross_sections=data if data and 'one-speed' not in model and Path(data).is_file() else None)
            except tool.ExportError as exc:
                raise FailedCheck(f'{path}: {exc}') from exc
            except (OSError, LookupError, TypeError, ValueError, RuntimeError) as exc:       # a damaged file
                raise FailedCheck(f'{path}: {" and ".join(unreadable(statepoint, path / "summary.h5"))}: '
                                  f'{type(exc).__name__}: {exc}; {repeat(path)}') from exc
    for name, _ in s.exports if partial else []:
        if not (path / name / PARTIAL).is_file():
            write_new(path / name / PARTIAL, partial)
    done = (f'{len(new)} written' if new else 'there') + mark(path)
    if delete and statepoint.is_file():
        with of_this_run():
            check_exports(path, [name for name, _ in new], statepoint, digest)
            for batch in keep_batches:
                held = bank_file(path, batch)
                need(held, f'{path}: the source sites of batch {batch} are needed by another run and are not there')
                if held == statepoint:
                    write_sites(path / f'bank.{batch}.h5', read_sites(held))
        kept = {f'source.{b}.h5' for b in keep_batches}
        for old in [statepoint, *(p for p in path.glob('source.*.h5') if p.name not in kept)]:
            old.unlink()
        done += ', statepoint deleted'
    return done


def export(cfg: dict, work: Path, sets: dict[str, RunSet], chosen: list, delete: bool, lost: list[str] = ()) -> None:
    """``lost``: what was asked for and is not generated, in words."""

    needs, bad, later, not_run, there = later_needs(sets), [], [], [], 0
    for s, seeds in chosen:
        for seed in seeds:
            if not run_dir(work, s, seed).joinpath(RECORD).is_file():
                continue
            there += 1
            try:
                done = export_one(cfg, work, s, seed, needs.get((s.path, seed), set()), delete)
                if done == 'not run yet':
                    not_run.append((s, seed))
            except FailedCheck as exc:
                written = all((run_dir(work, s, seed) / n / exporter().MANIFEST).is_file() for n, _ in s.exports)
                (later if written else bad).append((s, seed))
                done = f'FAILED: {exc}'
            say(f'{s.path} seed {seed}: {done}')
    undone = [*([] if there else [f'no run is generated in {work}']), *lost,
              *([f'not run yet: {names(not_run)}'] if not_run else [])]
    failed = [*([f'no export of {names(bad)}'] if bad else []),
              *([f'failed after the export was written: {names(later)}'] if later else [])]
    if failed:
        raise FailedCheck('; '.join([*failed, *undone]))
    if undone:
        raise Incomplete('; '.join(undone))


# ------------------------------------------------------------------ evaluate

def finished_exports(work: Path, s: RunSet, seeds: set[int] | None, mesh: str | None = None) -> list[dict]:
    """Every export of a set (of one mesh) with the names and sha256 that a case file needs."""

    tool, out = exporter(), []
    (name, _), = [e for e in s.exports if e[1] == mesh] or [(None, None)]
    need(name, f'{s.path} has no export of mesh {mesh}')
    for seed in s.seeds:
        path = run_dir(work, s, seed) / name
        if (seeds is None or seed in seeds) and (path / tool.MANIFEST).is_file():
            again = (f'delete {path} and call export again' if (path.parent / s.statepoint).is_file() else
                     f'the statepoint is gone; {repeat(path.parent)}')
            try:
                m = read_record(path / tool.MANIFEST, 'artifacts_sha256', 'inputs_sha256', 'openmc', 'histories')
                (npz, digest), = m['artifacts_sha256'].items()
                used, build = m['inputs_sha256'], m['openmc']
                same = {'histories': m['histories'], 'commit': build['commit'], 'library': build['library_sha256'],
                        'data': build['cross_sections_sha256'],
                        **{n: used.get(n) for n in ('geometry.xml', 'materials.xml', 'tallies.xml')}}
            except RerunError as exc:
                raise RerunError(f'{exc}; {again}') from exc
            except (LookupError, TypeError, AttributeError, ValueError) as exc:
                raise RerunError(f'{path / tool.MANIFEST} is damaged: {type(exc).__name__}: {exc}; {again}') from exc
            need((path / npz).is_file() and sha256(path / npz) == digest,
                 f'{path / npz} is gone or not the file that its manifest names; {again}')
            out.append({'seed': seed, 'path': path, 'sha256': digest, 'source_sha256': used.get('source.h5'),
                        'same': same})
    for x in out[1:]:
        odd = [k for k, v in x['same'].items() if v != out[0]['same'][k]]
        need(not odd, f'{x["path"]} and {out[0]["path"]} differ in {", ".join(odd)}; they are not runs of one kind')
    return out


def without_kernels(case: dict) -> dict:
    """The case without the time-binned kernels of the fixed-source runs: every operator that uses them is left out, and
    the first operator takes its kernels from the moments of the eigenvalue runs."""

    case = copy.deepcopy(case)
    case['source'].pop('fixed_source', None)
    case['operator']['kernel_policy'] = 'two_moment'
    cross = case.get('reporting', {}).get('cross_mesh')
    if cross:
        cross.pop('fixed_source', None)
        cross['operator']['kernel_policy'] = 'two_moment'
    case['variants'] = [v for v in case.get('variants', []) if 'binned' not in v.get('kernel_policy', '')]
    names = {v['id'] for v in case['variants']}
    left = []
    for item in case.get('reporting', {}).get('systematics', []):
        item['variants'] = [v for v in item['variants'] if v in names]
        if item['variants']:
            left.append(item)
    if left:
        case['reporting']['systematics'] = left
    return case


def fill_fixed_source(block: dict, runs: list[dict], case_dir: Path) -> None:
    """Three or more independent kernels as a set, whose spread gives the error; one or two: the first one alone."""

    def name(x):
        return f'seed{x["seed"]}_{block["mesh"]}'

    def pin(x):
        return {'id': name(x), 'path': os.path.relpath(x['path'], case_dir), 'sha256': x['sha256']}

    if len(runs) >= 3:
        need(all(x['source_sha256'] for x in runs), 'a fixed-source export does not name its source.h5')
        need(len({x['source_sha256'] for x in runs}) == len(runs), 'two fixed-source runs have the same source')
        block.update(sources='independent', source_sha256={name(x): x['source_sha256'] for x in runs},
                     replicas=[pin(x) for x in runs])
    else:
        block.pop('kernel_term', None)
        block.update({k: v for k, v in pin(runs[0]).items() if k != 'id'})


def fill_case(template: dict, case_dir: Path, replicas: list[dict], kernels: dict[str, list[dict]],
              threads: int) -> dict:
    """A template with the exports of the reader. ``kernels``: mesh -> exports of the fixed-source runs on it."""

    case = copy.deepcopy(template)
    if 'fixed_source' in case['source']:
        cross = case.get('reporting', {}).get('cross_mesh', {}).get('fixed_source')
        blocks = [case['source']['fixed_source'], *([cross] if cross else [])]
        if all(kernels.get(b['mesh']) for b in blocks):
            for b in blocks:
                fill_fixed_source(b, kernels[b['mesh']], case_dir)
            seeds = {tuple(x['seed'] for x in kernels[b['mesh']]) for b in blocks}
            need(len(seeds) == 1, 'the meshes have different fixed-source runs')
        else:
            case = without_kernels(case)
    case['source']['replicas'] = [{'id': f'seed{x["seed"]}', 'path': os.path.relpath(x['path'], case_dir),
                                   'sha256': x['sha256']} for x in replicas]
    case['threads'] = threads
    case['outputs'] = {**case.get('outputs', {}), 'format': 'npz', 'dir': 'result'}
    return case


def note_partial(work: Path, name: str, spec: dict, sets: dict[str, RunSet], case: dict, kernels: dict,
                 case_dir: Path) -> None:
    """Say which kernels of a case come from a partial source, and keep that beside its case file."""

    if 'fixed_source' not in case['source']:
        return
    s, runs = sets[spec['kernels']], kernels[case['source']['fixed_source']['mesh']]
    found = {x['seed']: p for x in (runs if len(runs) >= 3 else runs[:1])
             if (p := partial_source(run_dir(work, s, x['seed'])))}
    for seed, p in found.items():
        say(f'note: {name}: the source of {s.path} seed {seed} is PARTIAL, without {p["from"]} seeds '
            f'{ranges(p["seeds_missing"])}')
    if found and not (case_dir / PARTIAL).is_file():
        write_new(case_dir / PARTIAL, {f'{s.path} seed {seed}': p for seed, p in found.items()})


def evaluate_one(cfg: dict, work: Path, sets: dict[str, RunSet], name: str, spec: dict, seeds: set[int] | None,
                 threads: int, lost: list[str]) -> str:
    """Compute one case and return what was done. Seeds asked for without an export are added to ``lost``, in words."""

    import yaml
    template = yaml.safe_load((ROOT / 'configs' / 'tfm' / spec['template']).read_text(encoding='utf-8'))
    replicas = finished_exports(work, sets[spec['from']], seeds)
    need(len(replicas) >= 3, f'{name}: the statistics of a kernel need at least three seeds; '
                             f'{len(replicas)} exported')
    s = sets[spec['from']]
    absent = [(s, i) for i in s.seeds if i in (seeds or ()) and i not in {x['seed'] for x in replicas}]
    if absent:
        have = 'has' if len(absent) == 1 else 'have'
        lost.append(f'{name} was computed without {names(absent)}, which {have} no export')
    kernels = {}
    if 'kernels' in spec:
        s = sets[spec['kernels']]
        kernels = {mesh: finished_exports(work, s, None, mesh) for _, mesh in s.exports}
    case_dir = work / 'evaluate' / f'{name}-{len(replicas)}-seeds'
    case = fill_case(template, case_dir, replicas, kernels, threads)
    text = yaml.safe_dump(case, sort_keys=False, width=120)
    if (case_dir / 'case.yaml').is_file():
        need((case_dir / 'case.yaml').read_text() == text, f'{case_dir} holds a case with other exports or threads; '
                                                           'delete it, and the case is computed again')
    else:
        case_dir.mkdir(parents=True, exist_ok=True)
        write_new(case_dir / 'case.yaml', text)
    note_partial(work, name, spec, sets, case, kernels, case_dir)
    result = case_dir / 'result' / 'manifest.json'
    if result.is_file():
        if json.loads(result.read_text(encoding='utf-8')).get('verification_passed') is False:
            raise FailedCheck(f'{name}: a check of the kernels failed when they were computed; the results are in '
                              f'{result.parent}. To compute them again, delete {case_dir}')
        return 'there'
    if 'kernels' in spec and 'fixed_source' not in case['source']:
        say(f'note: {name}: no export of {spec["kernels"]}; the kernels come from the moments of the eigenvalue runs')
    elif 'replicas' not in case['source'].get('fixed_source', {'replicas': 1}):
        say(f'note: {name}: fewer than three fixed-source runs; one kernel without an error of its own')
    env = {**os.environ, **{f'{x}_NUM_THREADS': str(threads) for x in ('OMP', 'OPENBLAS', 'MKL')}}
    if (ROOT / 'src' / 'msrnoise').is_dir():
        env['PYTHONPATH'] = os.pathsep.join([str(ROOT / 'src'), *filter(None, [env.get('PYTHONPATH')])])
    done = subprocess.run([sys.executable, '-m', 'msrnoise.workflows.run_tfm', str(case_dir / 'case.yaml'),
                           '--output-dir', str(case_dir / 'result')], env=env, check=False)
    if done.returncode == 1:
        raise FailedCheck(f'{name}: a check of the kernels failed; the results are in {case_dir / "result"}')
    if done.returncode not in (0, 2):
        raise FailedCheck(f'{name}: msrnoise ended with status {done.returncode} on the case {case_dir / "case.yaml"}')
    if done.returncode == 2:
        advice = ''
        if 'fixed_source' in case['source']:
            advice = ('. If it says that too much of the production is without a fixed-source kernel (limit 0.1 %), the '
                      'fixed-source runs are too short, or their source comes from short or few eigenvalue runs: one run of full '
                      'length is enough with a source from at least four eigenvalue runs of full length')
        raise FailedCheck(f'{name}: msrnoise refused the case {case_dir / "case.yaml"} for the reason it gives '
                          f'above{advice}')
    return f'written to {case_dir / "result"}'


def evaluate(cfg: dict, work: Path, sets: dict[str, RunSet], cases: dict, wanted, seeds, threads: int) -> None:
    unknown = sorted(set(wanted or []) - set(cases))
    need(not unknown, f'unknown case {", ".join(unknown)}; the cases are {", ".join(cases)}')
    need(threads > 0, '--threads must be positive')
    todo, failed, lost = list(wanted or cases), [], []
    if seeds is not None:
        select(sets, sorted({cases[name]['from'] for name in todo}), seeds)          # refuses a seed that none has
    for k, name in enumerate(todo):
        try:
            say(f'{name}: {evaluate_one(cfg, work, sets, name, cases[name], seeds, threads, lost)}')
        except FailedCheck as exc:
            say(f'FAILED: {exc}')
            failed.append(name)
        except RerunError as exc:
            rest = todo[k + 1:]
            raise RerunError(f'{exc}{"; not started after it: " if rest else ""}{", ".join(rest)}') from exc
    if failed:
        raise FailedCheck('; '.join([f'checks failed in {", ".join(failed)}', *lost]))
    if lost:
        raise Incomplete('; '.join(lost))


# ------------------------------------------------------------------- numbers

def numbers(options: list[str]) -> int:
    """Call the comparison with the numbers of the paper and return its exit status."""

    need(NUMBERS.is_file(), f'the program of the comparison is missing: {NUMBERS}')
    status = subprocess.run([sys.executable, str(NUMBERS), *options], check=False).returncode
    need(status in (0, 1, 2), f'the comparison was ended (status {status})')
    return status


# ------------------------------------------------------------------- example

def box_values(arrays: dict) -> dict[str, float]:
    """Values of one run of the one-speed box: neutrons produced per source neutron, mean time from birth to the fission
    that they cause and the mean of its square, and the share of the production by neutrons that were born delayed."""

    m = arrays['B1_nu_fission_mom_mean'][:, 0, 0]
    by_birth = arrays['B1_bt_nu_fission_mean'][:, 0, 0]
    return {'production': float(m[0]), 'mean_time': float(m[1] / m[0]), 'second_moment': float(m[2] / m[0]),
            'delayed_born_share': float(by_birth[1:].sum() / by_birth.sum())}


def box_exact(medium: dict) -> dict[str, float]:
    """Without leakage a neutron is absorbed after a time that is distributed as exp(-v sigma_a t)."""

    life = 1 / (medium['v'] * medium['sigma_a'])
    return {'production': medium['nu_sigma_f'] / medium['sigma_a'], 'mean_time': life, 'second_moment': 2 * life ** 2,
            'delayed_born_share': medium['beta']}


def compare_box(values: list[dict], exact: dict, limits: dict) -> tuple[list[dict], bool]:
    rows = []
    for key, want in exact.items():
        got = float(np.mean([v[key] for v in values]))
        rows.append({'value': key, 'exact': want, 'computed': got, 'relative': got / want - 1, 'limit': limits[key],
                     'pass': bool(abs(got / want - 1) <= limits[key])})
    return rows, all(r['pass'] for r in rows)


def triga_values(arrays: dict) -> dict[str, float]:
    """k, delayed fraction, and generation time of one run, the last two by iterated fission probability, under the
    names that the values of our long runs have in ``expected_values.json``."""

    k, births = float(arrays['k_combined_mean']), float(arrays['ifp_denom_mean'])
    return {'triga.k': k, 'beta.ifp.triga': float(arrays['ifp_beta_num_mean']) / births,
            'time.ifp.triga': float(arrays['ifp_time_num_mean']) / (births * k)}


def show_triga(values: list[dict]) -> None:
    """Print the means over the runs beside those of our long runs. This is no check: the runs are too short for one."""

    ours = {r['id']: r['value'] for r in json.loads(EXPECTED.read_text(encoding='utf-8'))['values']}
    for key, name in {'triga.k': 'k', 'beta.ifp.triga': 'delayed fraction',
                      'time.ifp.triga': 'generation time, s'}.items():
        x = [v[key] for v in values]
        say(f'triga {name:18} computed {np.mean(x):.4g} +- {np.std(x, ddof=1) / len(x) ** 0.5:.1g}  '
            f'our long runs {ours[key]:.4g}')


def example(cfg: dict, work: Path, openmc: Path, threads: int, cross_sections: Path | None, part: str) -> None:
    sets = run_sets(cfg, example=True)
    names = ['example-box', 'example-triga'] if part == 'all' else [f'example-{part}']
    chosen = select(sets, names, None)
    generate(cfg, work, chosen, 1.0)
    run(cfg, work, chosen, openmc, threads, cross_sections)
    export(cfg, work, sets, chosen, delete=True)
    failed = []
    if 'example-box' in names:
        values = []
        for x in finished_exports(work, sets['example-box'], None):
            with np.load(x['path'] / exporter().FILES['eigenvalue']) as z:
                values.append(box_values(z))
        rows, ok = compare_box(values, box_exact(cfg['one_speed_medium']), cfg['example']['box_limits'])
        for r in rows:
            say(f'box {r["value"]:18} exact {r["exact"]:.6g}  computed {r["computed"]:.6g}  relative '
                f'{r["relative"]:+.1e}  limit {r["limit"]:.1e}  {"inside" if r["pass"] else "OUTSIDE"}')
        write_new(work / 'example-box' / 'comparison.json', rows)
        failed += [] if ok else ['the box differs from the exact values']
    if 'example-triga' in names:
        try:
            evaluate(cfg, work, sets, cfg['example']['cases'], None, None, threads)
        except FailedCheck as exc:
            failed.append(str(exc))
        values = []
        for x in finished_exports(work, sets['example-triga'], None):
            with np.load(x['path'] / exporter().FILES['eigenvalue']) as z:
                values.append(triga_values(z))
        show_triga(values)
    if failed:
        raise FailedCheck('; '.join(failed))
    if 'example-box' in names:
        say('example: everything agrees with the exact values of the box')
    if 'example-triga' in names:
        say('example: the kernels of the TRIGA are computed and pass the checks of msrnoise; its k, delayed fraction, '
            'and generation time are printed for comparison, not checked')


# --------------------------------------------------------------- command line

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog='tfm_rerun', description=__doc__.split('\n')[0],
                                 epilog=f'{STATUS} The text at the top of the program describes the steps.')
    sub = ap.add_subparsers(dest='step', required=True)

    def step(name, text, *, work=True, choose=True):
        p = sub.add_parser(name, help=text, description=text, epilog=STATUS)
        p.add_argument('--config', type=Path, default=CONFIG, help='list of the runs (default: configs/tfm/rerun.yaml)')
        if work:
            p.add_argument('--work', type=Path, required=True, help='directory of the runs')
        if choose:
            p.add_argument('--groups', nargs='+', metavar='NAME', help='groups, or sets as group/set (default: all)')
            p.add_argument('--seeds', help='numbers and ranges, as in 1-4,801 (default: all)')
        return p

    def executable(p):
        p.add_argument('--openmc', type=Path, required=True, help='the OpenMC executable of the fork')
        p.add_argument('--threads', type=int, default=os.cpu_count() or 1,
                       help='threads (default: all of this computer)')
        p.add_argument('--cross-sections', type=Path, help='cross_sections.xml (default: OPENMC_CROSS_SECTIONS)')

    p = step('plan', 'print runs, time, memory, and disk space', work=False)
    p.add_argument('--scale', type=float, default=1.0, help='histories per batch relative to ours')
    p.add_argument('--threads', type=int, default=12, help='threads for the total time (default: 12)')
    p = step('generate', 'write the input files of the runs')
    p.add_argument('--scale', type=float, default=1.0, help='histories per batch relative to ours')
    executable(step('run', 'run OpenMC in one directory after another'))
    p = step('source', 'write the sources of the fixed-source runs')
    p.add_argument('--partial', action='store_true', help='take the seeds that are there; the source stays partial')
    p = step('export', 'write the matrices of the finished runs')
    p.add_argument('--delete-statepoint', action='store_true', help='delete each statepoint after its export')
    p = step('volumes', 'write or check the salt volumes of the MSRE', choose=False)
    p.add_argument('--recompute', action='store_true', help='check them by ray tracing with openmc.lib')
    p.add_argument('--rays', type=int, default=RAYS, help=f'number of rays (default: {RAYS})')
    p = step('evaluate', 'compute the kernels K(omega) from the exports', choose=False)
    p.add_argument('--cases', nargs='+', metavar='NAME', help='cases of the configuration (default: all)')
    p.add_argument('--seeds', help='eigenvalue seeds, as in 1-4 (default: all exported)')
    p.add_argument('--threads', type=int, default=12, help='threads (default: 12)')
    sub.add_parser('numbers', add_help=False, help='compare with the numbers of the paper')      # options: of its program
    p = step('example', 'run all steps on a small set', choose=False)
    executable(p)
    p.add_argument('--part', choices=('all', 'box', 'triga'), default='all', help='box needs no nuclear data')
    argv = list(sys.argv[1:] if argv is None else argv)
    try:
        if argv[:1] == ['numbers']:
            return numbers(argv[1:])
        a = ap.parse_args(argv)
        cfg = read_config(a.config)
        sets = run_sets(cfg)
        work = a.work.resolve() if hasattr(a, 'work') else None
        seeds = parse_seeds(a.seeds) if hasattr(a, 'seeds') else None
        chosen = select(sets, a.groups, seeds) if hasattr(a, 'groups') else None
        asked = chosen
        if a.step == 'source':
            chosen = [(s, i) for s, i in chosen if 'source' in s.spec]
            need(chosen, 'none of these runs starts from the results of other runs')
        lost = not_generated(work, asked, a.groups, seeds) if a.step in ('run', 'source', 'export') else []
        if a.step == 'plan':
            need(a.threads > 0, '--threads must be positive')
            plan(cfg, chosen, a.scale, a.threads)
        elif a.step == 'generate':
            generate(cfg, work, chosen, a.scale)
        elif a.step == 'run':
            run(cfg, work, chosen, a.openmc, a.threads, a.cross_sections, lost)
        elif a.step == 'source':
            source(cfg, work, sets, chosen, a.partial, lost)
        elif a.step == 'export':
            export(cfg, work, sets, chosen, a.delete_statepoint, lost)
        elif a.step == 'volumes':
            say(str(volumes(cfg, work)))
            if a.recompute:
                recompute_volumes(cfg, work, a.rays)
        elif a.step == 'evaluate':
            evaluate(cfg, work, sets, cfg['cases'], a.cases, seeds, a.threads)
        else:
            example(cfg, work, a.openmc, a.threads, a.cross_sections, a.part)
    except FailedCheck as exc:
        print(f'tfm_rerun: {exc}', file=sys.stderr)
        return 1
    except Incomplete as exc:
        print(f'tfm_rerun: missing: {exc}', file=sys.stderr)
        return 3
    except (RerunError, OSError, KeyError, ValueError) as exc:
        text = str(exc) if isinstance(exc, RerunError) else f'{type(exc).__name__}: {exc}'
        print(f'tfm_rerun: {text}', file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())

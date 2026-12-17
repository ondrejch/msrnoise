"""Shared provenance and append-only I/O helpers of the TFM tools
(tools/tfm_a.py, tools/tfm_b.py, tools/tfm_b_p3.py).

One definition of: file sha256, the deck hash, timestamps (UTC now, naive
local and UTC file mtimes), read-only git queries, the OpenMC clone context,
the exporter identity, the installed openmc python package, the OpenMC
executable + libopenmc record, the cross-section library record, the
append-only refusal, atomic text writes and the round-trip max |diff|.

Standard library + numpy only: openmc and h5py are never imported here (the
tools import them lazily, inside the functions that read statepoints).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

OPENMC_CLONE = Path.home() / 'git' / 'openmc'
RUN_INPUTS = ('geometry.xml', 'materials.xml', 'settings.xml', 'tallies.xml')


# ------------------------------------------------------------- files / time

def sha256(path) -> str:
    """sha256 of a file (read in 4 MiB chunks)."""
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 22), b''):
            h.update(chunk)
    return h.hexdigest()


def now() -> str:
    """Current UTC time, ISO 8601."""
    return datetime.now(timezone.utc).isoformat()


def mtime_local(path) -> str:
    """File mtime as a naive local-time ISO string (the clock OpenMC uses for
    the statepoint date_and_time)."""
    return datetime.fromtimestamp(Path(path).stat().st_mtime).isoformat()


def mtime_utc(path) -> str:
    """File mtime as a UTC ISO string."""
    return datetime.fromtimestamp(Path(path).stat().st_mtime, timezone.utc).isoformat()


def refuse_existing(out_dir, names) -> None:
    """Raise FileExistsError if any of names already exists in out_dir
    (outputs are append-only)."""
    existing = [n for n in names if (Path(out_dir) / n).exists()]
    if existing:
        raise FileExistsError(f'{out_dir} already holds {", ".join(existing)}; outputs are '
                              'append-only, choose a fresh directory')


def write_atomic(path, text: str, suffix: str = '.partial') -> None:
    """Write text to path via a sibling temporary file (path + suffix) and an
    atomic rename."""
    path = Path(path)
    tmp = path.with_name(path.name + suffix)
    tmp.write_text(text)
    tmp.replace(path)


def deck_sha256(deck_dir) -> str:
    """sha256 over every file below deck_dir (recursive) in sorted relative-path
    order; each file adds relpath + NUL + bytes + NUL, so a flat deck keeps the
    hash of the earlier top-level-only definition. TFM-A and TFM-B manifests
    carry this one definition, so their deck hashes are comparable."""
    deck_dir = Path(deck_dir)
    if not deck_dir.is_dir():
        raise ValueError(f'deck directory not found: {deck_dir}')
    h = hashlib.sha256()
    for rel, p in sorted((p.relative_to(deck_dir).as_posix(), p)
                         for p in deck_dir.rglob('*') if p.is_file()):
        h.update(rel.encode() + b'\0' + p.read_bytes() + b'\0')
    return h.hexdigest()


def max_abs_diff(got: dict, want: dict) -> float:
    """Max |got[k] - want[k]| over the keys (round-trip check); the key sets
    must agree. Equal values (NaN against NaN included) count 0 and a NaN
    against a number inf, so a NaN neither hides a difference nor depends on
    the key order (builtin max ignores a NaN that is not the first value)."""
    if set(got) != set(want):
        raise ValueError(f're-read keys differ: {sorted(set(got) ^ set(want))}')

    def diff(a, b):
        a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        with np.errstate(invalid='ignore'):
            d = np.abs(a - b)
        d = np.where((a == b) | (np.isnan(a) & np.isnan(b)), 0.0, d)
        return float(np.max(np.where(np.isnan(d), np.inf, d)))
    return max(diff(got[k], want[k]) for k in want)


# --------------------------------------------------------------------- git

def _git_env() -> dict:
    """The environment of the read-only git queries: os.environ without its GIT_*
    variables (an exported GIT_DIR, GIT_WORK_TREE, GIT_INDEX_FILE or GIT_COMMON_DIR
    would override -C repo and misrecord the provenance), except
    GIT_CEILING_DIRECTORIES, which can only stop the repository search, never
    redirect it (TASK-20261011-01 B95; owner Q-H3-1)."""
    return {k: v for k, v in os.environ.items()
            if not k.startswith('GIT_') or k == 'GIT_CEILING_DIRECTORIES'}


def git(repo, *args):
    """(stdout, None) of a read-only git query in repo, or (None, reason); git
    runs with _git_env()."""
    try:
        out = subprocess.run(['git', '--no-optional-locks', '-C', str(repo), *args],
                             capture_output=True, text=True, env=_git_env())
    except OSError as exc:
        return None, f'git not runnable: {exc}'
    if out.returncode != 0:
        return None, out.stderr.strip() or f'git {args[0]} exited with {out.returncode}'
    return out.stdout.strip(), None


def git_returncode(repo, *args):
    """Exit code of a read-only git query in repo, or None if git cannot run;
    git runs with _git_env()."""
    try:
        return subprocess.run(['git', '--no-optional-locks', '-C', str(repo), *args],
                              capture_output=True, text=True, env=_git_env()).returncode
    except OSError:
        return None


def openmc_clone_context(clone=None, base_sha=None) -> dict:
    """HEAD, branch and tracked-file dirtiness of the OpenMC clone (read-only
    git queries). With base_sha, also whether that commit is an ancestor of
    HEAD and the commits since it. Context only: it does not identify the
    build that produced a statepoint."""
    clone = Path(clone or OPENMC_CLONE)
    head = git(clone, 'rev-parse', 'HEAD')[0]
    if head is None:
        return {'path': str(clone), 'available': False}
    status = git(clone, 'status', '--porcelain', '--untracked-files=no')[0]
    out = {'path': str(clone), 'available': True, 'head': head,
           'branch': git(clone, 'rev-parse', '--abbrev-ref', 'HEAD')[0],
           'dirty_tracked': None if status is None else status != ''}
    if base_sha is not None:
        out['base_sha'] = base_sha
        out['base_is_ancestor'] = git_returncode(clone, 'merge-base', '--is-ancestor',
                                                 base_sha, head) == 0
        out['commits_since_base'] = (git(clone, 'log', '--oneline', f'{base_sha}..{head}')[0]
                                     or '').splitlines()
    return out


def exporter_identity(tool_path) -> dict:
    """The exporting tool: path and sha256 of tool_path, and the HEAD and
    tracked-file dirtiness of the git repository holding it (read-only
    queries). The repo fields are None, with repo_unavailable_reason, outside
    a usable git repository."""
    me = Path(tool_path).resolve()
    head, reason = git(me.parent, 'rev-parse', 'HEAD')
    root = status = None
    if head is not None:
        root = git(me.parent, 'rev-parse', '--show-toplevel')[0]
        status, reason = git(me.parent, 'status', '--porcelain', '--untracked-files=no')
    return {'path': str(me), 'sha256': sha256(me), 'repo': root, 'repo_head': head,
            'repo_dirty': None if status is None else status != '',
            'repo_dirty_scope': 'tracked files (git status --porcelain --untracked-files=no)',
            'repo_unavailable_reason': reason}


# ------------------------------------------------------------ openmc build

def python_package() -> dict | None:
    """Installed openmc python distribution (looked up without importing it)."""
    import importlib.metadata as md
    try:
        dist = md.distribution('openmc')
    except md.PackageNotFoundError:
        return None
    direct = json.loads(dist.read_text('direct_url.json') or '{}')
    return {'version': dist.version, 'location': str(Path(dist.locate_file('openmc')).resolve()),
            'install_source': direct.get('url')}


def binary_provenance(binary) -> dict:
    """Probe `binary --version` and hash the executable and the libopenmc it
    loads (the printed commit hash is fixed at CMake configure time and can be
    stale). Records the release triple (version), the full printed version
    (version_string, e.g. 0.16.1-dev52) and naive local mtimes (mtime_local).
    Raises ValueError unless the binary reports an OpenMC version."""
    found = shutil.which(str(Path(binary).expanduser()))
    if found is None:
        raise ValueError(f'OpenMC executable not found: {binary}')
    found = str(Path(found).absolute())
    out = subprocess.run([found, '--version'], capture_output=True, text=True)
    m = re.search(r'OpenMC version ((\d+)\.(\d+)\.(\d+)\S*)', out.stdout)
    if out.returncode != 0 or m is None:
        raise ValueError(f'{found} --version does not report an OpenMC version')
    commit = re.search(r'^Commit hash:\s*(\S+)', out.stdout, re.M)
    real = Path(found).resolve()
    return {'path': found, 'resolved': str(real), 'sha256': sha256(real),
            'mtime_local': mtime_local(real),
            'version': [int(x) for x in m.groups()[1:]], 'version_string': m.group(1),
            'version_output': out.stdout.strip(),
            'commit_hash_printed': commit.group(1) if commit else None,
            'libopenmc': libopenmc(real)}


def libopenmc(binary) -> dict | None:
    """The libopenmc shared library the executable loads (ldd), with sha256
    and naive local mtime. ldd prints "name => path (0xaddress)": the path is
    read up to the load address, so a path with spaces is read whole
    (REV-525c935-01)."""
    try:
        out = subprocess.run(['ldd', str(binary)], capture_output=True, text=True).stdout
    except OSError:
        return None
    m = re.search(r'libopenmc\S*\s+=>\s+(.+?)(?:\s+\(0x[0-9a-fA-F]+\))?\s*$', out, re.M)
    if m is None or not Path(m.group(1)).is_file():
        return None
    lib = Path(m.group(1)).resolve()
    return {'path': str(lib), 'sha256': sha256(lib), 'mtime_local': mtime_local(lib)}


def cross_section_library(path, run_dir=None) -> dict:
    """Cross-section library index (path, default $OPENMC_CROSS_SECTIONS) and
    its sha256. With run_dir, a <cross_sections> element in
    run_dir/materials.xml, which OpenMC would use instead, must name the same
    file."""
    path = path or os.environ.get('OPENMC_CROSS_SECTIONS')
    if not path:
        raise ValueError('cross-section library unknown: pass --cross-sections or set '
                         'OPENMC_CROSS_SECTIONS')
    path = Path(path).expanduser().absolute()
    if not path.is_file():
        raise ValueError(f'cross-section library not found: {path}')
    if run_dir is not None:
        run_dir = Path(run_dir)
        node = ET.parse(run_dir / 'materials.xml').getroot().find('cross_sections')
        if node is not None and (run_dir / node.text.strip()).resolve() != path.resolve():
            raise ValueError(f'{run_dir / "materials.xml"} names cross sections '
                             f'{node.text.strip()}, which OpenMC uses instead of {path}')
    return {'path': str(path), 'resolved': str(path.resolve()), 'sha256': sha256(path)}

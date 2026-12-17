"""Shared helpers of the TFM-B, TFM-H and TFM-H60 test modules
(TASK-20261130-01 P2).

One copy of the helpers that several modules each defined with an identical
body (audit 2b, items 2 and 3). A module imports a helper from here only
where its own copy had the same body and every module-level name the copy
reaches (``ROOT``, ``_git``, ``_git_env``, ``np``) was bound identically
there; the copies that differ stay in their modules.

- The TFM-B stand-ins of ``tests/test_tfm_b_p2.py``, ``test_tfm_b_p3.py``,
  ``test_tfm_h_p1a.py`` and ``test_tfm_h_p1d.py``: ``RegularMesh`` (an
  ``openmc.RegularMesh`` stand-in built from a spec dict), ``FakeH5`` (a dict
  that is its own context manager) and ``_deck`` (a synthetic three-file
  eigenvalue deck under ``root/deck``).
- The TFM-H60 helpers of ``tests/test_tfm_h60_msre.py``,
  ``test_tfm_h60_triga.py`` and ``test_tfm_h_p5.py``: ``_sha_file`` (sha256
  of a file in 4 MiB blocks), ``_real_roots`` (this checkout and the main
  worktree of a linked one; git runs without any ``GIT_*`` variable, and
  only when called, inside fixtures), ``_flat`` (flat ``a.b[i]`` keys of a
  nested document), ``_classes`` (the listed key classes a key set hits, and
  the keys outside them) and ``_pinned`` (every ``path``/``sha256`` pair of a
  document with its key path).

Nothing here runs at import time but path arithmetic and imports (no path
probe, no git: ``tests/test_path_probe.py`` P6).
"""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------------ TFM-B stand-ins

class RegularMesh:
    def __init__(self, m):
        self.id = m['id']
        self.dimension = tuple(m['dims'])
        self.lower_left = np.array(m['lower_left'])
        self.upper_right = np.array(m['upper_right'])


class FakeH5(dict):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _deck(root: Path) -> Path:
    deck = root / 'deck'
    deck.mkdir(parents=True)
    (deck / 'settings.xml').write_text(
        '<?xml version="1.0"?>\n<settings><run_mode>eigenvalue</run_mode>'
        '<particles>100</particles><batches>10</batches><inactive>2</inactive></settings>\n')
    (deck / 'geometry.xml').write_text('<geometry><!-- synthetic --></geometry>\n')
    (deck / 'materials.xml').write_text('<materials><!-- synthetic --></materials>\n')
    return deck


# ------------------------------------------------------------------ TFM-H60 helpers

def _sha_file(p) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 22), b''):
            h.update(chunk)
    return h.hexdigest()


def _git_env():
    return {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}


def _git(*args, timeout=60):
    return subprocess.run(['git', '-C', str(ROOT), *args], capture_output=True,
                          timeout=timeout, env=_git_env())


def _flat(d, p=''):
    if isinstance(d, dict):
        for k, v in d.items():
            yield from _flat(v, f'{p}.{k}' if p else str(k))
    elif isinstance(d, list):
        if not d:
            yield p, '<empty list>'
        for i, v in enumerate(d):
            yield from _flat(v, f'{p}[{i}]')
    else:
        yield p, d


def _classes(keys, listed) -> tuple[set, list]:
    hit, bad = set(), []
    for k in keys:
        k = re.sub(r'\[\d+\]', '', k)
        cls = [c for c in listed if k == c or k.startswith(c + '.')]
        if cls:
            hit.add(cls[0])
        else:
            bad.append(k)
    return hit, sorted(set(bad))


def _real_roots():
    """This checkout and the main worktree of a linked one (git without any GIT_*
    variable); called inside fixtures only."""
    cands = [ROOT]
    try:
        p = _git('rev-parse', '--git-common-dir', timeout=30)
        if p.returncode == 0:
            common = Path(p.stdout.decode().strip())
            cands.append((common if common.is_absolute() else ROOT / common).resolve().parent)
    except (OSError, subprocess.SubprocessError):
        pass
    return cands


def _pinned(doc, p=''):
    if isinstance(doc, dict):
        if 'path' in doc and 'sha256' in doc:
            yield p, doc['path'], doc['sha256']
        for k, v in doc.items():
            yield from _pinned(v, f'{p}.{k}' if p else k)
    elif isinstance(doc, list):
        for i, v in enumerate(doc):
            yield from _pinned(v, f'{p}[{i}]')

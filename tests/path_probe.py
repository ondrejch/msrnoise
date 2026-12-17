"""Skip-time probes of data the suite does not own.

The suite reads data outside the repository and outside ``tmp_path``: the
OpenMC libraries under ``/opt/OpenMC_DATA``, the owner's private folders
under ``Path.home()``, the gitignored ``00runs/`` records of this checkout
or of its main checkout, installed OpenMC prefixes, the tree's ``.venv``.
A test that needs such a path skips when it is absent. Python 3.12's
``Path.is_file()``, ``is_dir()`` and ``exists()`` return False only for
ENOENT, ENOTDIR, EBADF and ELOOP; on EACCES (a parent the running user
cannot traverse) they raise ``PermissionError``. Evaluated at import, in
a ``skipif`` condition, that aborts the collection of the whole module:
CI run 39065150857 (2026-10-17, master ``de2b245``, the self-hosted tnas
runner, whose user cannot traverse ``/opt/OpenMC_DATA/endfb-vii.1-hdf5``,
``o:o`` mode 750) stopped at ``tests/test_tfm_msre_p1.py``.

The probes here never raise: a path the running user cannot read, or a
directory it cannot list and traverse, is absent (any ``OSError`` or
``ValueError`` reads as False). Where the data is readable they agree with
``is_file()`` / ``is_dir()`` / ``exists()``. Readability is
``os.access`` (real uid and gid, as the test process reads the file).
Probes of paths the tests create themselves (``tmp_path``, the scratch
namespaces) and of tracked repository files keep the plain methods: there
an error is a defect to report, not an absent input.
"""
from __future__ import annotations

import os
from pathlib import Path

__all__ = ['readable_file', 'readable_dir', 'readable']


def readable_file(path) -> bool:
    """True when ``path`` is a regular file (symlinks followed) that the
    running user can read; False when it is absent, unreadable, behind a
    directory the user cannot traverse, or not a valid path."""
    try:
        p = Path(path)
        return p.is_file() and os.access(p, os.R_OK)
    except (OSError, ValueError):
        return False


def readable_dir(path) -> bool:
    """True when ``path`` is a directory (symlinks followed) that the
    running user can list and traverse; False otherwise, never raising."""
    try:
        p = Path(path)
        return p.is_dir() and os.access(p, os.R_OK | os.X_OK)
    except (OSError, ValueError):
        return False


def readable(path) -> bool:
    """The ``exists()`` counterpart: a readable file or a readable,
    traversable directory."""
    return readable_file(path) or readable_dir(path)

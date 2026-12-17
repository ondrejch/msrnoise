"""Canonical digests for the history checks replaced by stored digests (TASK-20261130-01 P5).

A test that compared a file or an output of this tree with an object of a constant commit
(``git show``, ``git archive``) now compares this tree's side with the sha256 of the
commit's side, stored in the test module with the commit and the machines it was computed
on. ``canon`` is the one serialization both sides go through: JSON with sorted keys and no
whitespace, so two parsed YAML or JSON documents that are equal as Python values (dict
order aside; ``1`` and ``1.0`` and ``True`` kept apart) give equal bytes. A
``datetime.date`` or ``datetime.datetime`` value (PyYAML's timestamps) is written as a
tagged ISO string; any other non-JSON value raises ``TypeError``.

Nothing here runs at import time but imports (no path probe, no git:
``tests/test_path_probe.py`` P6).
"""

from __future__ import annotations

import datetime
import hashlib
import json
import struct

import numpy as np


def _default(value):
    if isinstance(value, (datetime.date, datetime.datetime)):
        return {'__isoformat__': value.isoformat(), '__type__': type(value).__name__}
    raise TypeError(f'no canonical form for {type(value).__name__}')


def canon(obj) -> bytes:
    """The canonical JSON bytes of a parsed YAML or JSON value."""
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), ensure_ascii=False,
                      allow_nan=True, default=_default).encode('utf-8')


def canon_sha256(obj) -> str:
    """sha256 of :func:`canon`."""
    return hashlib.sha256(canon(obj)).hexdigest()


def _feed(h, obj) -> None:
    if isinstance(obj, np.ndarray) or isinstance(obj, np.generic):
        a = np.asarray(obj)
        if a.dtype == object:
            h.update(b'O' + repr(a.shape).encode())
            for x in a.ravel():
                _feed(h, x)
            return
        h.update(b'A' + a.dtype.str.encode() + repr(a.shape).encode())
        h.update(np.ascontiguousarray(a).tobytes())
    elif obj is None or isinstance(obj, bool):
        h.update(b'K' + repr(obj).encode())
    elif isinstance(obj, int):
        h.update(b'I' + str(obj).encode() + b';')
    elif isinstance(obj, float):
        h.update(b'F' + struct.pack('<d', obj))
    elif isinstance(obj, complex):
        h.update(b'C' + struct.pack('<dd', obj.real, obj.imag))
    elif isinstance(obj, str):
        b = obj.encode('utf-8')
        h.update(b'S' + str(len(b)).encode() + b':' + b)
    elif isinstance(obj, bytes):
        h.update(b'B' + str(len(obj)).encode() + b':' + obj)
    elif isinstance(obj, dict):
        h.update(b'D' + str(len(obj)).encode() + b'{')
        for k in sorted(obj, key=repr):
            _feed(h, k)
            _feed(h, obj[k])
        h.update(b'}')
    elif isinstance(obj, (list, tuple)):
        h.update((b'L' if isinstance(obj, list) else b'T') + str(len(obj)).encode() + b'[')
        for x in obj:
            _feed(h, x)
        h.update(b']')
    else:
        raise TypeError(f'no digest for {type(obj).__name__}')


def value_sha256(obj) -> str:
    """sha256 of a computed value, bit for bit (arrays by dtype, shape and bytes)."""
    h = hashlib.sha256()
    _feed(h, obj)
    return h.hexdigest()

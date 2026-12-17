"""The TFM-C P8b config opt-in, written from the card (TASK-20261002-02, P8
addendum: "Configuration", G1) for the test modules that pin the TRIGA
configs (not a test module; no msrnoise import).

P8b commits exactly the card's ``reporting.wp5`` block in
``configs/tfm/triga_p3_{A,R1}.yaml``, inserted directly before the line
``  register:``. Deleting those seven lines gives the configs as at 1437e08
(the P7c2 landing; byte-equal at c76c05d, the commit of the runs of record
``p7c-r1/r2``, and at fc24ac3, the P8b base), whose sha256 are pinned here,
so the pre-P8b configs are available without git history (CI's shallow
checkout) and are checked against ``git show`` where the history exists.

Every git process started here gets an environment without any ``GIT_*``
variable (tests/test_git_env_hygiene.py).
"""
from __future__ import annotations

import hashlib
import os
import subprocess
from pathlib import Path

# the card's block, byte for byte (two-space indent under ``reporting:``)
BLOCK = (
    b"  # TFM-C P8 (owner 2026-10-04; card P8 addendum 2026-10-10): WP5 comparability,\n"
    b"  # RAPID-comparable scalars and the RAPID-slow variant, reported only\n"
    b"  wp5:\n"
    b"    modes: [nu, src]\n"
    b"    detectors: [births, production]\n"
    b"    informative_rule: {gain_max: 2.0e-2, phase_max_rad: 2.0e-2}\n"
    b"    overflow_bin_s: [1.0e-3, 1.0e+0]\n")
ANCHOR = b"  register:\n"
# the block as the loader resolves it
WP5_RESOLVED = {'modes': ['nu', 'src'], 'detectors': ['births', 'production'],
                'informative_rule': {'gain_max': 0.02, 'phase_max_rad': 0.02},
                'overflow_bin_s': [0.001, 1.0]}

CASES = ('A', 'R1')
PRE_P8B = '1437e08'           # master before P8 (merge of cap-p7c2)
RUNS_OF_RECORD = 'c76c05d'    # the configs and register of p7c-r1/r2
P8B_BASE = 'fc24ac3'          # master before P8b
P8B_COMMIT = '4e80b65'        # the P8b config commit
# sha256 of the config FILES before P8b (equal at PRE_P8B, RUNS_OF_RECORD and P8B_BASE)
PRE_P8B_FILE_SHA = {
    'A': 'fe7b1822943e2035f9c4b97e7152e1b04da6b04d39c0665c12000f877485cc3d',
    'R1': '643b6a0b90d7a45126f4b94163b371ebd05b5bd249d65109b8d87b7b0fba06ce'}
# sha256 of the committed config FILES at P8B_COMMIT
P8B_FILE_SHA = {
    'A': '43045de217d0c5327950f036c4f55b64ff3c8a812a2f60f1c04792086a4a5a55',
    'R1': '054d03419aa5425da9ea3a4e4aaccbb14ca7a495f2ae7ba7a5101e3556ddb2d8'}
# (case sha256, physics_sha256): before P8b (the p7c-r1/r2 runs of record) and at P8b
PRE_P8B_CASE = {
    'A': ('a39ce04b076e964fba96b31d7e1f107e08b38a0e08478e4fc59439a81dbc562c',
          '7848af5845ca521d940c37bb82e0336171b4a401c80e82e30e3c3d12a5c9b9cd'),
    'R1': ('22ebab499382ce7520eca33470975f2bfbc3292aadb3027414642fc1de061f9e',
           '8bb0fad6c281dbf009544fcaa1fa9f6af21aa10f26c9c053d05c6966b9bee524')}
P8B_CASE = {
    'A': ('0de5fc62c99eeff03df27e5b0f3d3da2ac42db117e0cab9ccc6c2696f8b7b7e4',
          '7848af5845ca521d940c37bb82e0336171b4a401c80e82e30e3c3d12a5c9b9cd'),
    'R1': ('2e0d90ec9223bcc7b8fd14ba187f8e5590f63a41c1b59ad63accee01be7092dc',
           '8bb0fad6c281dbf009544fcaa1fa9f6af21aa10f26c9c053d05c6966b9bee524')}
REGISTER_SHA = '48fc20ea31a1f47adf6f67d6deedbc6028ee2f512d216f2b2b2e1ffa92b72c7f'


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def config_path(root, case) -> Path:
    return Path(root) / 'configs' / 'tfm' / f'triga_p3_{case}.yaml'


def g1_failures(text: bytes, case: str) -> list:
    """What a TRIGA config's bytes violate of G1: the card block exactly
    once, directly before ``  register:``, inside the top-level
    ``reporting:`` mapping (no top-level key between them), and deleting it
    reproduces the pre-P8b file (PRE_P8B_FILE_SHA). [] for the committed
    configs."""
    bad = []
    n = text.count(BLOCK)
    if n != 1:
        return [f'the card block appears {n} times']
    i = text.index(BLOCK)
    if text[i + len(BLOCK):i + len(BLOCK) + len(ANCHOR)] != ANCHOR:
        bad.append('the block is not directly before "  register:"')
    head = text[:i].splitlines()
    tops = [ln for ln in head if ln[:1] not in (b' ', b'#', b'') and b':' in ln]
    if not tops or tops[-1].rstrip() != b'reporting:':
        bad.append('the block is not inside the top-level reporting mapping')
    if not (i == 0 or text[i - 1:i] == b'\n'):
        bad.append('the block does not start a line')
    if sha_bytes(text[:i] + text[i + len(BLOCK):]) != PRE_P8B_FILE_SHA[case]:
        bad.append('deleting the block does not give the pre-P8b bytes')
    return bad


def without_block(text: bytes) -> bytes:
    """The bytes with the card block deleted (unchanged without it)."""
    return text.replace(BLOCK, b'', 1)


def git_env() -> dict:
    """os.environ without any GIT_* key, for every git process here."""
    return {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}


def git_has(root, rev) -> bool:
    """``root`` is its own git toplevel (not an export inside another
    repository) holding commit ``rev``."""
    try:
        top = subprocess.run(['git', '-C', str(root), 'rev-parse', '--show-toplevel'],
                             capture_output=True, text=True, timeout=60, env=git_env())
        if top.returncode != 0 or Path(top.stdout.strip()).resolve() != Path(root).resolve():
            return False
        p = subprocess.run(['git', '-C', str(root), 'cat-file', '-e', f'{rev}^{{commit}}'],
                           capture_output=True, timeout=60, env=git_env())
    except (OSError, subprocess.SubprocessError):
        return False
    return p.returncode == 0


def git_show(root, rev, path) -> bytes | None:
    """``git show rev:path`` (None without git, that commit or that path)."""
    if not git_has(root, rev):
        return None
    try:
        p = subprocess.run(['git', '-C', str(root), 'show', f'{rev}:{path}'],
                           capture_output=True, timeout=60, env=git_env())
    except (OSError, subprocess.SubprocessError):
        return None
    return p.stdout if p.returncode == 0 else None


def git_lines(root, *args) -> list | None:
    """Output lines of ``git -C root <args>`` (None on any failure)."""
    try:
        p = subprocess.run(['git', '-C', str(root), *args], capture_output=True, text=True,
                           timeout=120, env=git_env())
    except (OSError, subprocess.SubprocessError):
        return None
    return p.stdout.splitlines() if p.returncode == 0 else None


def pre_p8b_bytes(root, case, rev=RUNS_OF_RECORD) -> tuple:
    """(bytes, source) of the TRIGA config before P8b: ``git show rev:...``
    where the history exists, else the committed file with the card block
    deleted; either way checked against PRE_P8B_FILE_SHA (AssertionError
    otherwise)."""
    rel = f'configs/tfm/triga_p3_{case}.yaml'
    old = git_show(root, rev, rel)
    src = f'git show {rev}:{rel}'
    if old is None:
        old = without_block(config_path(root, case).read_bytes())
        src = f'{rel} with the P8b block deleted'
    if sha_bytes(old) != PRE_P8B_FILE_SHA[case]:
        raise AssertionError(f'{src}: sha256 {sha_bytes(old)} is not the pre-P8b file')
    return old, src


def write_pre_p8b(root, tmp, case, rev=RUNS_OF_RECORD) -> Path:
    """The pre-P8b config written to ``tmp/pre_p8b/configs/tfm/`` (the case
    hashes are path-independent: paths as written)."""
    data, _ = pre_p8b_bytes(root, case, rev)
    dest = Path(tmp) / 'pre_p8b' / 'configs' / 'tfm' / f'triga_p3_{case}.yaml'
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    return dest

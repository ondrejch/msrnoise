"""Shared TFM provenance helpers (tools/tfm_provenance.py, REV-5d4d277-01).

tools/tfm_a.py and tools/tfm_b.py each carried a copy of the provenance and
append-only I/O helpers, and the copies had drifted: the TFM-B executable
record lacked TFM-A's version_string and naive local mtime. tools/tfm_b_p3.py
would have added a third copy. These tests pin the repair:

- one deck-hash definition, the same from every entry point, and the TRIGA
  deck keeps its recorded hash;
- tfm_a and tfm_b build the same executable + libopenmc record for one fake
  OpenMC; tfm_b adds only its UTC mtimes, which name the same instant;
- the append-only refusal and the atomic write behave as documented;
- the historical tfm_a/tfm_b names stay importable and are the shared
  functions, and tfm_b_p3 uses the same module;
- libopenmc reads the path that ldd prints whole, up to the load address,
  so a path with spaces keeps its record (REV-525c935-01); a line without
  the address, a last line without a newline, and a symlinked library read
  as before, and "not found", a missing file, or no ldd give None.

Standard library + numpy only (CI installs neither openmc nor h5py): the
OpenMC executable is a shell script printing a --version banner and a fake
`ldd` first on PATH reports the libopenmc it loads. One test runs the real
glibc ldd on an OpenMC build when one is installed, and skips otherwise.
"""
import hashlib
import importlib
import importlib.util
import os
import pathlib
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

from path_probe import readable_file

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / 'tools'
DECK = ROOT / 'reactors' / 'TRIGA-OpenMC_v0'
DECK_SHA256 = 'ed421e664cd31355eeccb975fb71e49eff4dff567c2d3168de270955aac4a6fa'
COMMIT = '7fccc8a5056f2d0e1c9b8a7f6e5d4c3b2a190807'
BANNER = f"""OpenMC version 0.16.1-dev52
Commit hash: {COMMIT}
Copyright (c) 2011-2026 MIT, UChicago Argonne LLC, and contributors"""
BUILD_TIME = datetime(2026, 9, 30, 12, 0, 0)     # naive local
LIB_TIME = datetime(2026, 9, 30, 11, 58, 30)     # naive local


def _load(name):
    spec = importlib.util.spec_from_file_location(name, TOOLS / f'{name}.py')
    mod = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(name, mod)
    spec.loader.exec_module(mod)
    return mod


tfm_a = _load('tfm_a')
tfm_b = _load('tfm_b')


@pytest.fixture(scope='module')
def prov():
    """The shared module, as the tools import it (tools/ on sys.path)."""
    if str(TOOLS) not in sys.path:
        sys.path.insert(0, str(TOOLS))
    return importlib.import_module('tfm_provenance')


def _set_mtime(path, when):
    ts = when.timestamp()
    os.utime(path, (ts, ts))


def _fake_openmc(tmp_path):
    exe = tmp_path / 'bin' / 'openmc'
    exe.parent.mkdir(parents=True, exist_ok=True)
    exe.write_text('#!/bin/sh\n'
                   'if [ "$1" = "--version" ]; then\n'
                   f"cat <<'EOF'\n{BANNER}\nEOF\n"
                   'exit 0\nfi\nexit 3\n')
    exe.chmod(0o755)
    _set_mtime(exe, BUILD_TIME)
    return exe


def _fake_ldd(tmp_path, monkeypatch, lib):
    d = tmp_path / 'ldd-bin'
    d.mkdir()
    ldd = d / 'ldd'
    ldd.write_text('#!/bin/sh\n'
                   "printf '\\tlinux-vdso.so.1 (0x00007ffd5a3f2000)\\n'\n"
                   f"printf '\\tlibopenmc.so => %s (0x00007f1c2a000000)\\n' '{lib}'\n"
                   "printf '\\tlibc.so.6 => /lib/x86_64-linux-gnu/libc.so.6 (0x0)\\n'\n")
    ldd.chmod(0o755)
    monkeypatch.setenv('PATH', f'{d}{os.pathsep}{os.environ.get("PATH", "")}')


def _deck_hash_by_definition(deck):
    """Independent restatement of the documented deck hash: every file below
    deck (recursive), sorted by relative POSIX path, each adding
    relpath + NUL + bytes + NUL."""
    h = hashlib.sha256()
    files = sorted((p.relative_to(deck).as_posix(), p) for p in deck.rglob('*') if p.is_file())
    for rel, p in files:
        h.update(rel.encode() + b'\0' + p.read_bytes() + b'\0')
    return h.hexdigest()


# ================================================================ deck hash

def test_deck_hash_is_one_definition_across_tools(tmp_path, prov):
    # the committed TRIGA deck keeps the hash recorded in TFM-A/TFM-B manifests
    assert tfm_a.deck_sha256(DECK) == DECK_SHA256
    assert tfm_b.deck_sha256(DECK) == DECK_SHA256
    assert prov.deck_sha256(DECK) == DECK_SHA256
    assert _deck_hash_by_definition(DECK) == DECK_SHA256
    # a nested tree with binary content: identical from both tools, equal to
    # the definition, and sensitive to where a file lives
    deck = tmp_path / 'deck'
    (deck / 'sub').mkdir(parents=True)
    (deck / 'settings.xml').write_text('<settings/>\n')
    (deck / 'geometry.xml').write_text('<geometry/>\n')
    (deck / 'sub' / 'data.bin').write_bytes(b'\x00\x01payload\x00')
    want = _deck_hash_by_definition(deck)
    assert tfm_a.deck_sha256(deck) == tfm_b.deck_sha256(deck) == prov.deck_sha256(deck) == want
    (deck / 'sub' / 'data.bin').rename(deck / 'data.bin')
    moved = tfm_b.deck_sha256(deck)
    assert moved != want and moved == tfm_a.deck_sha256(deck) == _deck_hash_by_definition(deck)
    for f in (tfm_a.deck_sha256, tfm_b.deck_sha256):
        with pytest.raises(ValueError, match='deck directory not found'):
            f(tmp_path / 'no-deck')


# ============================================================ names / module

TFM_A_NAMES = {'_sha256': 'sha256', '_now': 'now', '_mtime_local': 'mtime_local',
               '_git': 'git', '_refuse_existing': 'refuse_existing',
               'deck_sha256': 'deck_sha256', 'python_package': 'python_package',
               'binary_provenance': 'binary_provenance', '_libopenmc': 'libopenmc',
               'cross_section_library': 'cross_section_library',
               '_max_abs_diff': 'max_abs_diff'}
TFM_B_NAMES = {'_sha256': 'sha256', '_now': 'now', '_refuse_existing': 'refuse_existing',
               '_write_atomic': 'write_atomic', 'deck_sha256': 'deck_sha256',
               'python_package': 'python_package',
               'cross_section_library': 'cross_section_library',
               '_max_abs_diff': 'max_abs_diff'}


def test_historical_names_are_the_shared_helpers(prov):
    # the names both tools carried are one function, not two copies
    for name in sorted(set(TFM_A_NAMES) & set(TFM_B_NAMES)):
        assert getattr(tfm_a, name) is getattr(tfm_b, name), name
    for mod, names in ((tfm_a, TFM_A_NAMES), (tfm_b, TFM_B_NAMES)):
        for old, new in names.items():
            assert getattr(mod, old) is getattr(prov, new), f'{mod.__name__}.{old}'
    # tool-specific wrappers stay importable under their historical names
    for f in (tfm_a._write_atomic, tfm_a.openmc_clone_context, tfm_a.exporter_identity,
              tfm_b.openmc_clone_context, tfm_b.binary_provenance):
        assert callable(f)
    assert tfm_a.RUN_INPUTS == tfm_b.RUN_INPUTS == prov.RUN_INPUTS
    assert tfm_a.OPENMC_CLONE == tfm_b.OPENMC_CLONE == prov.OPENMC_CLONE
    # tfm_b_p3 (the would-be third copy) imports the same module
    p3 = _load('tfm_b_p3')
    assert p3.P is prov and p3.B.deck_sha256 is prov.deck_sha256


# ======================================================== binary provenance

def test_binary_provenance_same_record_from_tfm_a_and_tfm_b(tmp_path, monkeypatch):
    exe = _fake_openmc(tmp_path)
    lib = tmp_path / 'lib' / 'libopenmc.so'
    lib.parent.mkdir()
    lib.write_bytes(b'\x7fELF fake libopenmc')
    _set_mtime(lib, LIB_TIME)
    _fake_ldd(tmp_path, monkeypatch, lib)
    a = tfm_a.binary_provenance(exe)
    b = tfm_b.binary_provenance(exe)
    # the TFM-A record, by hand
    assert a['path'] == str(exe) and a['resolved'] == str(exe.resolve())
    assert a['sha256'] == hashlib.sha256(exe.read_bytes()).hexdigest()
    assert a['version'] == [0, 16, 1] and a['version_string'] == '0.16.1-dev52'
    assert a['commit_hash_printed'] == COMMIT and a['version_output'] == BANNER
    assert a['mtime_local'] == BUILD_TIME.isoformat()
    assert a['libopenmc'] == {'path': str(lib.resolve()),
                              'sha256': hashlib.sha256(lib.read_bytes()).hexdigest(),
                              'mtime_local': LIB_TIME.isoformat()}
    # TFM-B carries every TFM-A field unchanged and adds only the UTC mtimes
    assert set(b) - set(a) == {'mtime'} and set(a) <= set(b)
    assert {k: v for k, v in b.items() if k not in ('mtime', 'libopenmc')} == \
        {k: v for k, v in a.items() if k != 'libopenmc'}
    assert set(b['libopenmc']) - set(a['libopenmc']) == {'mtime'}
    assert {k: v for k, v in b['libopenmc'].items() if k != 'mtime'} == a['libopenmc']
    # the UTC and naive local mtimes name the same instant
    for utc, local in ((b['mtime'], a['mtime_local']),
                       (b['libopenmc']['mtime'], a['libopenmc']['mtime_local'])):
        u = datetime.fromisoformat(utc)
        assert u.utcoffset().total_seconds() == 0
        assert u == datetime.fromisoformat(local).astimezone(timezone.utc)
    assert b['mtime'] == datetime.fromtimestamp(exe.stat().st_mtime, timezone.utc).isoformat()


# ================================================ libopenmc: the ldd record
#
# glibc ldd prints "\t<soname> => <path> (0x<16 hex digits>)\n" per library
# (rtld's trace format; the path verbatim, spaces included). The addresses
# below hold the letters a-f, so a decimal-only address pattern shows.

VDSO = '\tlinux-vdso.so.1 (0x00007ffd5a3f2000)\n'
LIBC = '\tlibc.so.6 => /lib/x86_64-linux-gnu/libc.so.6 (0x00007f1c29c00000)\n'
LDD_FORMS = {
    'address': VDSO + '\tlibopenmc.so => {lib} (0x00007f1c2a000000)\n' + LIBC,
    'no_address': VDSO + '\tlibopenmc.so => {lib}\n' + LIBC,
    'last_line_no_newline': VDSO + LIBC + '\tlibopenmc.so => {lib} (0x00007f1c2a000000)',
    'last_line_no_newline_no_address': VDSO + LIBC + '\tlibopenmc.so => {lib}',
    'versioned_soname': VDSO + '\tlibopenmc.so.0.16 => {lib} (0x00007f1c2a0bcdef)\n' + LIBC,
}
# 'spaced': two spaces in one directory name and one in the next, so a
# reading that stops at the first blank, or that allows only single blanks,
# shows
LIB_DIRS = {'plain': Path('lib'), 'spaced': Path('open  mc build') / 'lib dir'}


def _ldd_printing(tmp_path, monkeypatch, text):
    """Put an `ldd` first on PATH that prints `text` byte for byte and logs
    its arguments, one per line, to the returned file."""
    d = tmp_path / 'ldd-text'
    d.mkdir()
    (d / 'ldd.out').write_bytes(text.encode())
    ldd = d / 'ldd'
    ldd.write_text('#!/bin/sh\n'
                   f"printf '%s\\n' \"$@\" > '{d / 'ldd.args'}'\n"
                   f"cat '{d / 'ldd.out'}'\n")
    ldd.chmod(0o755)
    monkeypatch.setenv('PATH', f'{d}{os.pathsep}{os.environ.get("PATH", "")}')
    return d / 'ldd.args'


def _lib_record(lib):
    """The libopenmc record by definition: resolved path, sha256 of the
    bytes, and the naive local mtime of the resolved file."""
    real = Path(lib).resolve()
    return {'path': str(real), 'sha256': hashlib.sha256(real.read_bytes()).hexdigest(),
            'mtime_local': datetime.fromtimestamp(real.stat().st_mtime).isoformat()}


@pytest.mark.parametrize('where', sorted(LIB_DIRS))
@pytest.mark.parametrize('form', sorted(LDD_FORMS))
def test_libopenmc_reads_the_ldd_path_whole(tmp_path, monkeypatch, prov, form, where):
    """REV-525c935-01: the path ldd prints is read up to the load address,
    so a path with spaces keeps its record. A plain path reads as before,
    and both read the same in a line without the address, a last line
    without a newline, and a line with a versioned soname."""
    lib = tmp_path / LIB_DIRS[where] / 'libopenmc.so'
    lib.parent.mkdir(parents=True)
    lib.write_bytes(b'\x7fELF fake libopenmc, ' + where.encode())
    _set_mtime(lib, LIB_TIME)
    if where == 'spaced':                  # the text before the first blank is no file
        assert not Path(str(lib).split(' ')[0]).is_file()
    args = _ldd_printing(tmp_path, monkeypatch, LDD_FORMS[form].format(lib=lib))
    exe = tmp_path / 'open mc' / 'openmc'  # the fake ldd ignores the binary
    rec = prov.libopenmc(exe)
    assert rec == _lib_record(lib)
    assert rec == {'path': str(lib.resolve()),
                   'sha256': hashlib.sha256(lib.read_bytes()).hexdigest(),
                   'mtime_local': LIB_TIME.isoformat()}
    assert args.read_text() == f'{exe}\n'  # one argument, spaces and all


@pytest.mark.parametrize('where', sorted(LIB_DIRS))
def test_libopenmc_records_the_resolved_library(tmp_path, monkeypatch, prov, where):
    """ldd names a symlink (an LD_LIBRARY_PATH entry, say): the record is
    its target, hashed and dated."""
    real = tmp_path / 'real build' / 'libopenmc.so.0.16.1'
    real.parent.mkdir()
    real.write_bytes(b'\x7fELF fake libopenmc behind a symlink')
    _set_mtime(real, LIB_TIME)
    link = tmp_path / LIB_DIRS[where] / 'libopenmc.so'
    link.parent.mkdir(parents=True)
    link.symlink_to(real)
    _ldd_printing(tmp_path, monkeypatch, LDD_FORMS['address'].format(lib=link))
    assert prov.libopenmc(tmp_path / 'openmc') == {
        'path': str(real), 'sha256': hashlib.sha256(real.read_bytes()).hexdigest(),
        'mtime_local': LIB_TIME.isoformat()}


LDD_NO_RECORD = {
    'not_found': VDSO + '\tlibopenmc.so => not found\n' + LIBC,
    'not_found_last_line': VDSO + LIBC + '\tlibopenmc.so => not found',
    'missing_file': VDSO + '\tlibopenmc.so => {gone} (0x00007f1c2a000000)\n' + LIBC,
    'directory': VDSO + '\tlibopenmc.so => {folder} (0x00007f1c2a000000)\n' + LIBC,
    'no_libopenmc': VDSO + LIBC,
    'empty': '',                           # ldd of a script: stdout empty
}


@pytest.mark.parametrize('case', sorted(LDD_NO_RECORD))
def test_libopenmc_none_without_a_library_file(tmp_path, monkeypatch, prov, case):
    """"not found", a path that is not a file, or no libopenmc line give
    None (unchanged). The working directory is empty, so the relative
    "not found" cannot name a file."""
    cwd = tmp_path / 'cwd'
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    folder = tmp_path / 'open mc' / 'lib dir'
    folder.mkdir(parents=True)
    text = LDD_NO_RECORD[case].format(gone=folder / 'libopenmc.so', folder=folder)
    _ldd_printing(tmp_path, monkeypatch, text)
    assert prov.libopenmc(tmp_path / 'openmc') is None


def test_libopenmc_none_without_ldd(tmp_path, monkeypatch, prov):
    """No ldd on PATH (OSError): None."""
    empty = tmp_path / 'empty-path'
    empty.mkdir()
    monkeypatch.setenv('PATH', str(empty))
    assert shutil.which('ldd') is None
    assert prov.libopenmc(tmp_path / 'openmc') is None


def test_binary_provenance_spaced_paths_same_record_from_tfm_a_and_tfm_b(tmp_path, monkeypatch):
    """An executable and a libopenmc under directories with spaces: ldd gets
    the resolved executable as one argument, and both tools record the
    whole library path (REV-525c935-01)."""
    build = tmp_path / 'open  mc build'
    exe = _fake_openmc(build)
    lib = build / 'lib dir' / 'libopenmc.so'
    lib.parent.mkdir()
    lib.write_bytes(b'\x7fELF fake libopenmc, spaced build')
    _set_mtime(lib, LIB_TIME)
    args = _ldd_printing(tmp_path, monkeypatch, LDD_FORMS['address'].format(lib=lib))
    a = tfm_a.binary_provenance(exe)
    assert args.read_text() == f'{exe.resolve()}\n'
    b = tfm_b.binary_provenance(exe)
    assert a['path'] == str(exe) and a['sha256'] == hashlib.sha256(exe.read_bytes()).hexdigest()
    assert a['libopenmc'] == {'path': str(lib.resolve()),
                              'sha256': hashlib.sha256(lib.read_bytes()).hexdigest(),
                              'mtime_local': LIB_TIME.isoformat()}
    assert {k: v for k, v in b['libopenmc'].items() if k != 'mtime'} == a['libopenmc']
    assert datetime.fromisoformat(b['libopenmc']['mtime']) == \
        datetime.fromisoformat(a['libopenmc']['mtime_local']).astimezone(timezone.utc)


def _installed_openmc():
    """(executable, soname, library) of a dynamically linked OpenMC build in
    this tree or at the documented install prefixes
    (~/git/noisedt-sim/openmc-p7b, ~/git/noisedt-sim/openmc), read off the
    real ldd without the code under test; None if there is none."""
    if shutil.which('ldd') is None:
        return None
    for root in dict.fromkeys((ROOT, Path.home() / 'git' / 'noisedt-sim')):
        for prefix in ('openmc-p7b', 'openmc'):
            exe = root / prefix / 'bin' / 'openmc'
            if not readable_file(exe):
                continue
            out = subprocess.run(['ldd', str(exe)], capture_output=True, text=True).stdout
            for line in out.splitlines():
                name, sep, rest = line.strip().partition(' => ')
                lib = Path(rest.rsplit(' (0x', 1)[0])
                if sep and name.startswith('libopenmc') and readable_file(lib):
                    return exe, name, lib
    return None


def test_libopenmc_real_ldd_reads_a_spaced_library_path(tmp_path, monkeypatch, prov):
    """The real glibc ldd on an installed OpenMC build, its libopenmc found
    through LD_LIBRARY_PATH under directories with spaces (a symlink to the
    build's library): libopenmc reads that path whole and records the
    library. Skips where no such build is installed."""
    found = _installed_openmc()
    if found is None:
        pytest.skip('no dynamically linked OpenMC build at ~/git/noisedt-sim/openmc{-p7b,}')
    exe, soname, real = found
    spaced = tmp_path / 'open  mc build' / 'lib dir'
    spaced.mkdir(parents=True)
    (spaced / soname).symlink_to(real)
    monkeypatch.setenv('LD_LIBRARY_PATH', str(spaced))
    out = subprocess.run(['ldd', str(exe)], capture_output=True, text=True).stdout
    if f'{soname} => {spaced / soname}' not in out:
        pytest.skip(f'ldd does not resolve {soname} of {exe} through LD_LIBRARY_PATH')
    assert prov.libopenmc(exe) == _lib_record(real)


# =================================================== append-only / atomic I/O

def test_refuse_existing_names_every_existing_output(tmp_path, prov):
    out = tmp_path / 'out'
    names = ('manifest.json', 'm.npz', 'm.h5')
    for f in (prov.refuse_existing, tfm_a._refuse_existing, tfm_b._refuse_existing):
        f(out, names)                              # nothing there yet: no error
    assert not out.exists()                        # and the check creates nothing
    out.mkdir()
    (out / 'manifest.json').write_text('old manifest')
    (out / 'm.npz').write_bytes(b'old npz')
    (out / 'unrelated.txt').write_text('x')
    for f in (prov.refuse_existing, tfm_a._refuse_existing, tfm_b._refuse_existing):
        with pytest.raises(FileExistsError, match='append-only') as exc:
            f(out, names)
        msg = str(exc.value)
        assert 'manifest.json' in msg and 'm.npz' in msg and 'm.h5' not in msg
    assert (out / 'manifest.json').read_text() == 'old manifest'
    assert (out / 'm.npz').read_bytes() == b'old npz'
    assert not (out / 'm.h5').exists()
    prov.refuse_existing(out, ('m.h5', 'other.json'))   # absent names pass


@pytest.mark.parametrize('writer, suffix', [
    ('shared', '.partial'), ('tfm_b', '.partial'), ('tfm_a', '.tmp'), ('custom', '.wip')])
def test_write_atomic_renames_a_complete_sibling(tmp_path, monkeypatch, prov, writer, suffix):
    write = {'shared': prov.write_atomic, 'tfm_b': tfm_b._write_atomic,
             'tfm_a': tfm_a._write_atomic,
             'custom': lambda p, t: prov.write_atomic(p, t, suffix='.wip')}[writer]
    target = tmp_path / 'manifest.json'
    target.write_text('old')
    sibling = target.with_name(target.name + suffix)
    sibling.write_text('stale partial from a crashed writer')
    new = '{"pass": true}\n' * 1000
    seen = []
    real_replace = pathlib.Path.replace

    def spy(self, dest):
        # at the rename: the complete text sits in the sibling, the target is untouched
        seen.append((self.name, Path(dest).name, self.read_text(), Path(dest).read_text()))
        return real_replace(self, dest)

    monkeypatch.setattr(pathlib.Path, 'replace', spy)
    write(target, new)
    assert seen == [(sibling.name, target.name, new, 'old')]
    assert target.read_text() == new
    assert not sibling.exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == [target.name]
    # a write that fails before the rename leaves the old target in place
    with pytest.raises(TypeError):
        write(target, b'not text')
    assert target.read_text() == new

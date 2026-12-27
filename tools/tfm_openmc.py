#!/usr/bin/env python3
"""Export the transient fission matrices of a finished OpenMC run.

    python tools/tfm_openmc.py export --statepoint RUN/statepoint.150.h5 --summary RUN/summary.h5 --model triga \\
        --out DIR
    python tools/tfm_openmc.py export --statepoint RUN/statepoint.150.h5 --summary RUN/summary.h5 --model msre \\
        --volumes volumes.npz --openmc PREFIX/bin/openmc --cross-sections DATA/cross_sections.xml --out DIR

reads the tallies of one run and writes one ``.npz`` file with plain arrays and ``manifest.json`` with their axes,
units, and sha256. The program only exports; it starts no transport. It needs ``numpy`` and ``h5py``, not the Python
package of OpenMC. DIR may exist, but nothing in it is overwritten. The files are written to a temporary directory
(in DIR, or beside it if DIR is new) and moved at the end; after a failure nothing of them is left.

**OpenMC.** The runs need tally filters that an OpenMC release does not have: ``MeshBornFilter`` and
``DelayedGroupBornFilter`` (mesh bin and delayed family of the birth of a neutron) and ``LifetimeMomentFilter``
(powers of the time since birth). They are in the public fork https://github.com/ondrejch/openmc, commits 93628b560
and 407ddfefc. The second also has the settings option ``secondary_birth_inheritance``: neutrons from (n,xn)
reactions keep the birth and the clock of the neutron that made them.

**What ran is recorded, and no particular build is asked for.** The manifest holds the seed, the budget, and the
sha256 of the run's input files (looked for beside the statepoint, or in ``--inputs``) and of the geometry and the
materials in them, so that runs from a single ``model.xml``, which also holds the seed, can be compared. A directory
with ``model.xml`` and also separate XML files is refused: OpenMC runs ``model.xml`` then, whatever the others say; put
the files that ran in a directory of their own and name it with ``--inputs``. With
``--openmc`` it also holds the commit that this executable prints and the sha256 of the executable and its library,
with ``--cross-sections`` that of the index file of the nuclear data. Paths are never written.

**How a tally is recognized.** By its filters, scores, and estimator, not by its number or name (``EIGENVALUE``,
``TIME_KERNEL``, ``COLUMNS``). The order of the filters is free. A tally that fits no entry is left out and listed in
the manifest, and so is a derivative tally. All sizes come from the statepoint. A mesh gets the name of the mesh of the
model that has its bins and its extent (``MESHES``), or, if there is none, the name that belongs to its number
(``MODELS``). A mesh filter with a translation or a rotation is refused: its bins are not where the mesh is. A tally
whose number of realizations is not that of the run is refused too.

**What is checked of --model and --summary.** A statepoint does not name its model. The energy mode must fit (the
one-speed models are multigroup, the reactors continuous-energy), and so must the type of the meshes and, for the
one-speed models, their numbers of bins. A reactor's mesh that is not one of the paper, in its bins, edges, or origin,
is exported; ``as_defined`` in the manifest and a line on the screen say so. Which reactor ran cannot be seen and stays
as given. The summary must come from the same OpenMC version, not after the statepoint. Its cells, surfaces, and
materials must be those of the run's ``geometry.xml`` and ``materials.xml`` (or ``model.xml``); the manifest says what
of this was compared. An input file without the elements that OpenMC reads, for example because they have a namespace,
is refused.

**Kinds.** An eigenvalue run gives ``tfm_matrices.npz`` with every mesh of the model that the run tallied; a run with
no mesh gives only the values without a mesh. A fixed-source run with time bins gives ``tfm_time_kernel.npz``
for the one mesh named by ``--mesh``: production against the time since birth. A fixed-source run without time bins
gives ``tfm_columns.npz``: matrices for a source that is uniform in chosen bins. Multigroup runs give the same files.

**The source of a fixed-source run.** OpenMC multiplies the tallies of such a run by the total strength of its sources
(not those of an eigenvalue run). The total is read from ``settings.xml`` (or ``model.xml``), the tallies are divided by
it, and the manifest records it. A total that is 1 within the roundoff of its sum divides nothing. The strengths of
sources of the types ``independent`` and ``file`` can be read; any other source, a missing file, and ``random_ray`` are
refused. The sources must emit neutrons, and the run must not follow the fission neutrons (``create_fission_neutrons``
false; OpenMC's default is true), because their births are not those of the source. A source with an entry that is not
read here (a time distribution, constraints) is refused, with one exception: in a run for ``tfm_columns.npz`` a source
may be confined to materials if a rejected site is drawn again (``rejection_strategy`` ``resample``, the default). It is
then uniform in these materials within its bin, its strength is still its share, and the manifest lists the materials.
The energies and angles of the sources and the sites of a source file are not examined.

**Normalization.** All arrays are per source neutron. With ``M[d, b]`` the neutrons produced in bin d by neutrons born
in bin b, and ``s_b`` the share of the births in b, ``M[d, b] = s_b G[d, b]``, and ``G = M diag(1/s)`` is the fission
matrix. In an eigenvalue run ``s`` is taken from the matrix itself: once the source has converged, the production in a
bin is the birth rate there. For a time kernel ``s`` is the distribution of the source sites, which is not stored. Such
a kernel is read element by element, through the time distribution and the moments of each element, in which ``s_b``
cancels. Index 0 of ``born_type`` is a neutron born prompt, 1 to C the delayed families.

**Runs of a series of meshes.** In a TRIGA run with one of the mesh numbers ``SERIES_MESHES`` the arrays
``SERIES_ARRAYS`` of every mesh have the prefix ``ms_<mesh>_``, so that they stay apart from those of the main runs; so
have the arrays derived from them. All other arrays keep the prefix of their mesh.

**Sums.** Tallies of the same events are compared (``SUM_RTOL``), but only when they have the same estimator. The
manifest names the estimator of every tally and the pairs that were not compared. The tallies of a time kernel must all
have one estimator, because the time bins and the moments are used together.

**Sums over a mesh.** Where only one of two such tallies has a mesh filter, the sum over the bins may be smaller: what
happens outside the mesh is in no bin. That is no error. Without ``secondary_birth_inheritance`` it includes neutrons
from (n,xn) reactions outside the mesh, which then count as born there. ``production_outside_mesh`` in the manifest
holds the missing share, and a note is printed above ``SUM_RTOL``: matrices on this mesh leave that share out. A sum
over the bins that is larger than the whole by more than ``SUM_RTOL`` is refused, since no production is negative.

**Standard deviations.** Where all batches of a bin are equal, the variance comes out as zero to roundoff and can be
slightly negative. Down to the roundoff of its arithmetic (``read_tally``) it counts as zero; below that the tally is
refused.

**A standard deviation of k that is not a number.** Where the combined estimate of k has no variance, as in a one-speed
medium without leakage, roundoff can make its variance slightly negative, and OpenMC then writes NaN. Such a run is
exported: ``k_combined_std`` holds the NaN, the manifest has null in ``statepoint_metadata.k_combined``, and
``statepoint_metadata.k_combined_note`` says why. Any other value that is not finite, k itself included, is refused.

**MSRE volumes.** The bins that hold fuel salt cannot be seen in a statepoint. ``--volumes`` names an ``.npz`` file
with ``C2_bin_volume_cm3``, ``C2_salt_volume_cm3`` and the same for C1 (one number per bin, in the bin order of the
manifest), optionally ``C2_salt_eq_volume_cm3`` (salt with the sample basket counted at its salt fraction).

Exit status: 0 files written, 2 invalid input or a refusal (nothing is left behind).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

PRODUCER, VERSION = 'openmc-tfm', 1
MANIFEST = 'manifest.json'
FILES = {'eigenvalue': 'tfm_matrices.npz', 'time kernel': 'tfm_time_kernel.npz', 'columns': 'tfm_columns.npz'}
OPENMC_COMMITS = {'repository': 'https://github.com/ondrejch/openmc', 'commits': ['93628b560', '407ddfefc']}
INPUT_FILES = ('geometry.xml', 'materials.xml', 'settings.xml', 'tallies.xml', 'model.xml', 'source.h5', 'mgxs.h5')

# energy mode and mesh type of the runs of a model; number of a mesh -> (name, prefix of the array names)
MODELS = {
    'triga': {'energy_mode': 'continuous-energy', 'mesh_type': 'regular',
              'meshes': {1: ('A', ''), 2: ('R1', 'r1_'), 3: ('R2', 'r2_'), 4: ('Ap', 'ap_'), 5: ('R3', 'r3_')}},
    'msre': {'energy_mode': 'continuous-energy', 'mesh_type': 'cylindrical',
             'meshes': {1: ('C2', 'C2_'), 2: ('C1', 'C1_')}},
    'one-speed-box': {'energy_mode': 'multi-group', 'mesh_type': 'regular',
                      'meshes': {1: ('B1', 'B1_'), 2: ('B4', 'B4_')}},
    'one-speed-slab': {'energy_mode': 'multi-group', 'mesh_type': 'regular',
                       'meshes': {1: ('X20', 'X20_'), 2: ('X50', 'X50_')}},
}
# name of a mesh -> its bins along each axis, lower and upper corner in cm (x, y, z; r, phi in rad, z for C2 and C1)
MESHES = {
    'A': ((8, 8, 4), (-90, -90, -40), (90, 90, 40)),
    'Ap': ((12, 12, 6), (-27, -27, -40), (27, 27, 20)),
    'R1': ((10, 10, 10), (-26, -26, -40), (26, 26, 20)), 'R2': ((14, 14, 14), (-26, -26, -40), (26, 26, 20)),
    'R3': ((20, 20, 20), (-26, -26, -40), (26, 26, 20)),
    'C2': ((12, 1, 28), (0, 0, -25), (73.66, 2 * math.pi, 195)),
    'C1': ((7, 1, 14), (0, 0, -25), (73.66, 2 * math.pi, 195)),
    'B1': ((1, 1, 1), (0, 0, 0), (20, 100, 100)), 'B4': ((4, 1, 1), (0, 0, 0), (20, 100, 100)),
    'X20': ((20, 1, 1), (0, 0, 0), (100, 100, 100)), 'X50': ((50, 1, 1), (0, 0, 0), (100, 100, 100)),
}
# edges of the two cylindrical meshes; those of C1 are every second one of C2 (in r all of the last three)
R_EDGES = (0, 7, 14, 21, 28, 35, 42, 49, 56, 63, 70.485, 71.12, 73.66)
Z_EDGES = (*(-25 + 6.25 * i for i in range(4)), *(170.027 * i / 20 for i in range(20)),
           *(170.027 + 6.24325 * i for i in range(4)), 195)
EDGES = {'C2': {'r': R_EDGES, 'z': Z_EDGES}, 'C1': {'r': R_EDGES[:9:2] + R_EDGES[10:], 'z': Z_EDGES[::2]}}
MESH_ATOL = 1e-9               # cm, agreement of the corners, edges, and origins
# A run with one of these mesh numbers is a run of the TRIGA mesh series. Its tallies by birth type and its moments
# without the birth bin have names of their own ('ms_a_', 'ms_ap_', 'ms_r1_', 'ms_r2_', 'ms_r3_'), on every mesh.
SERIES_MESHES = {'triga': (4, 5)}
BIN_ORDER = {
    'regular': 'd = ix + nx*(iy + ny*iz), 0-based (OpenMC RegularMesh bin order, x fastest)',
    'cylindrical': ('d = ir + nr*(iphi + nphi*iz), 0-based (OpenMC CylindricalMesh bin order, r fastest; one '
                    'azimuthal bin: d = ir + nr*iz)'),
}

# type of a filter in the statepoint -> letter of its axis
AXES = {'delayedgroupborn': 't', 'lifetimemoment': 'm', 'mesh': 'd', 'meshborn': 'b', 'delayedgroup': 'f', 'time': 'j'}
AXIS_NAMES = {'t': 'born_type', 'm': 'moment', 'd': 'dest', 'b': 'born', 'f': 'family', 'j': 'time_bin'}
AXIS_ORDER = 'tmdbfj'          # every exported array has its axes in this order
MOMENTS = 3                    # powers 0, 1, 2 of the time since birth

# (axes of the filters, score, estimator or None for any) -> name of the array, eigenvalue run
EIGENVALUE = {
    ('mdb', 'nu-fission', None): 'nu_fission_mom',
    ('mdb', 'prompt-nu-fission', None): 'prompt_nu_fission_mom',
    ('mdbf', 'delayed-nu-fission', None): 'delayed_nu_fission_mom',
    ('dbf', 'delayed-nu-fission', None): 'delayed_nu_fission',
    ('db', 'nu-fission', 'tracklength'): 'nu_fission_tl',
    ('db', 'nu-fission', 'collision'): 'nu_fission',
    ('db', 'absorption', 'tracklength'): 'absorption',
    ('d', 'inverse-velocity', None): 'inverse_velocity',
    ('md', 'nu-fission', None): 'nu_fission_rowmom',
    ('md', 'prompt-nu-fission', None): 'prompt_nu_fission_rowmom',
    ('mdf', 'delayed-nu-fission', None): 'delayed_nu_fission_rowmom',
    ('tdb', 'nu-fission', None): 'bt_nu_fission',
    ('tdb', 'prompt-nu-fission', None): 'bt_prompt_nu_fission',
    ('tdbf', 'delayed-nu-fission', None): 'bt_delayed_nu_fission',
    ('tmd', 'nu-fission', None): 'bt_nu_fission_rowmom',
    ('tmd', 'prompt-nu-fission', None): 'bt_prompt_nu_fission_rowmom',
    ('tmdb', 'absorption', None): 'bt_absorption_mom',
    ('tmdb', 'nu-fission', None): 'bt_nu_fission_mom',
    ('tmdb', 'prompt-nu-fission', None): 'bt_prompt_nu_fission_mom',
    ('tmdbf', 'delayed-nu-fission', None): 'bt_delayed_nu_fission_mom',
    ('', 'nu-fission', None): 'nu_fission_global',
    ('', 'ifp-time-numerator', None): 'ifp_time_num',
    ('', 'ifp-beta-numerator', None): 'ifp_beta_num',
    ('', 'ifp-denominator', None): 'ifp_denom',
    ('f', 'ifp-beta-numerator', None): 'ifp_beta_num_by_family',
    ('f', 'delayed-nu-fission', None): 'delayed_nu_fission_global',
    ('f', 'decay-rate', None): 'decay_rate',
}
SERIES_ARRAYS = ('nu_fission', 'nu_fission_rowmom', 'prompt_nu_fission_rowmom', 'bt_nu_fission',
                 'bt_prompt_nu_fission', 'bt_nu_fission_rowmom', 'bt_prompt_nu_fission_rowmom')
# the same for a fixed-source run with time bins, one mesh
TIME_KERNEL = {
    ('dbj', 'nu-fission', None): 'A',
    ('mdb', 'nu-fission', None): 'M',
    ('j', 'nu-fission', None): 'hist_B',
    ('m', 'nu-fission', None): 'global_moments',
    ('mj', 'nu-fission', None): 'time_bin_moments_B',
}
# and for a fixed-source run without time bins, all meshes
COLUMNS = {
    ('db', 'nu-fission', None): 'nu_fission',
    ('db', 'prompt-nu-fission', None): 'prompt_nu_fission',
    ('db', 'absorption', None): 'absorption',
    ('dbf', 'delayed-nu-fission', None): 'delayed_nu_fission',
    ('mdb', 'nu-fission', None): 'nu_fission_mom',
    ('mdb', 'prompt-nu-fission', None): 'prompt_nu_fission_mom',
    ('mdb', 'absorption', None): 'absorption_mom',
    ('mdbf', 'delayed-nu-fission', None): 'delayed_nu_fission_mom',
    ('b', 'nu-fission', None): 'column_nu_fission',
    ('', 'nu-fission', None): 'nu_fission_global',
}
NEUTRON = ('neutron', 'n', '2112', 'pdg:2112')            # names of the neutron in OpenMC
SOURCE_ENTRIES = {'independent': {'type', 'strength', 'particle', 'space', 'angle', 'energy'},
                  'file': {'type', 'strength', 'particle', 'file'}}       # what is read, or does not matter here
SECONDARIES = {'(n,2n)': 1, '(n,3n)': 2, '(n,4n)': 3}     # added neutrons per reaction

NORMALIZATION = {
    'eigenvalue': ('per source neutron (means over the active batches), joint over the birth bins: M[d, b] = s_b '
                   'G[d, b]; fission matrix G = M diag(1/s) on bins with s_b > 0, s = rowsum(M0)/sum(M0), M0 the '
                   'moment 0 of nu-fission'),
    'time kernel': ('per source particle of the fixed-source run: M[d, b] = s_b G[d, b] with s the distribution of the '
                    'source particles over the birth bins'),
    'columns': ('per source particle of the fixed-source run: M[d, b] = s_b G[d, b] with s_b = source_share[b], the '
                'share of the source strength in bin b'),
}
CONVENTION = 'exp(+i omega t)'
FUELED_FRACTION = 1e-9         # a bin holds fuel when its salt volume is above this share of its volume
SURFACE_RTOL = 1e-9            # coefficients of the surfaces, summary against the decimal text of geometry.xml
VERSION_TIMEOUT_S = 60         # for 'openmc --version'
SUM_RTOL = 1e-9                # sums that hold event by event (over the birth type, over the time bins)
STATUS = {'0': 'no births and no production', '1': 'births and production', '2': 'births, no production tallied',
          '3': 'production, but no births by fission in the bin'}
UNITS = {
    'mean': 'per source neutron', 'std': 'standard deviation of the mean, unit of the mean',
    'moment n': 'unit of the score times s^n (n = 0, 1, 2)',
    'nu_fission, prompt_nu_fission, delayed_nu_fission, A, M': 'neutrons produced per source neutron',
    'absorption': 'absorptions per source neutron', 'inverse_velocity': 's per source neutron',
    'decay_rate': 'production times decay constant, 1/s per source neutron', 'decay_constant_per_s': '1/s',
    'bt_transfer_nu_fission': 'neutrons produced in dest per birth of the type in born',
    'birth_fraction, bt_birth_fraction, source_share': 'share of all births or of the source',
    'ifp_time_num, ifp_beta_num, ifp_denom': 'numerators and denominator of the iterated fission probability',
    'volumes': 'cm^3', 'mesh coordinates': 'cm', 'time edges': 's',
}
DERIVED = {
    'eigenvalue': {
        'birth_fraction': 's = rowsum(M0)/sum(M0) over dest, M0 the moment 0 of nu-fission (collision estimator)',
        'bt_birth_fraction': ('[i, d]: births of type i in bin d over all births; type 0 from nu-fission minus the '
                              'delayed production (negative values set to 0), type i from the delayed production of '
                              'family i, each summed over the birth types and birth bins of the parent'),
        'bt_transfer_nu_fission': 'bt_nu_fission[t, d, b] / bt_birth_fraction[t, b] where that is positive, else 0',
        'bt_column_status': STATUS,
        'bt_column_rel_error': ('sqrt(sum over dest of std^2) / sum over dest of the mean of bt_nu_fission (no '
                                'covariance); -1 where nothing was tallied'),
        'decay_constant_per_s': 'decay_rate / delayed_nu_fission_global, family by family (same events)',
        'k_combined': 'the combined estimate of k in the statepoint',
    },
    'time kernel': {},
    'columns': {
        'source_share': 'strength of the sources of the run, summed per bin, over the sum of all strengths',
        'source_bins': '1 where source_share is positive',
        'born_histories': 'source_share times the number of histories',
        'column_rel_error': 'column_nu_fission std / mean; -1 where the mean is 0',
    },
}
K_STD_NOTE = ('The standard deviation of k_combined is null here and NaN in the array k_combined_std, because the '
              'statepoint holds NaN: the variance of the combined estimate is zero to roundoff and came out slightly '
              'negative.')
MESH_WORDS = {'bin_volume_cm3': 'volume of the bin', 'salt_volume_cm3': 'volume of fuel salt in the bin',
              'salt_eq_volume_cm3': 'fuel salt, with the sample basket counted at its salt fraction',
              'fueled_bins': f'1 where salt_volume_cm3 > {FUELED_FRACTION:g} bin_volume_cm3'}


class ExportError(Exception):
    """Invalid input, or a tally that does not fit the model."""


def need(ok, text: str) -> None:
    if not ok:
        raise ExportError(text)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def text_of(x) -> str:
    x = x.item() if isinstance(x, np.generic) else x
    return x.decode() if isinstance(x, bytes) else str(x)


def value(node, name: str) -> str | None:
    """An entry of an input file: OpenMC takes the attribute or, without one, the child element."""

    text = node.get(name)
    return node.findtext(name) if text is None else text


def is_on(node, name: str, default: bool) -> bool:
    """A yes or no of the settings, read as OpenMC reads it: by the first letter."""

    text = value(node, name)
    return default if text is None else text[:1] in ('1', 't', 'T', 'y', 'Y')


# ---------------------------------------------------------------- statepoint

def inherits_birth(f) -> bool | None:
    """Whether the run set secondary_birth_inheritance; None where the statepoint does not say it."""

    born = f.attrs.get('secondary_birth_inheritance')
    return None if born is None else bool(int(np.asarray(born).item()) > 0)


def read_metadata(f) -> dict:
    """The run's settings and versions from the root of a statepoint."""

    need(text_of(f.attrs.get('filetype', b'')) == 'statepoint', 'the file is not an OpenMC statepoint')
    need('tallies' in f and 'run_mode' in f, 'the statepoint has no tallies')
    out = {k: int(f[k][()]) for k in ('seed', 'n_particles', 'n_batches', 'n_realizations')}
    out['run_mode'], out['date_and_time'] = text_of(f['run_mode'][()]), text_of(f.attrs.get('date_and_time', b''))
    out['energy_mode'] = text_of(f['energy_mode'][()]) if 'energy_mode' in f else None
    if out['run_mode'] == 'eigenvalue':
        out['n_inactive'] = int(f['n_inactive'][()])
        out['generations_per_batch'] = int(f['generations_per_batch'][()])
        out['k_combined'] = [float(x) for x in f['k_combined'][()]]
        if math.isnan(out['k_combined'][1]):
            out['k_combined'][1], out['k_combined_note'] = None, K_STD_NOTE
    out['openmc_version'] = [int(x) for x in f.attrs['openmc_version']]
    out['statepoint_version'] = [int(x) for x in f.attrs['version']]
    out['secondary_birth_inheritance'] = inherits_birth(f)
    need(out['n_realizations'] > 1, 'the run has fewer than two active batches: no standard deviation')
    return out


def known_tallies(f, table: dict) -> tuple[list[dict], list[dict]]:
    """The tallies that ``table`` knows, by number, each with its filters, and the others as id and scores.

    A filter is only named here (axis letter, number of bins, group); ``check_filter`` judges it where it is used.
    """

    filters, known, others = {}, [], []
    for name, g in (f['tallies/filters'].items() if 'filters' in f['tallies'] else ()):
        axis = AXES.get(text_of(g['type'][()]))
        if axis is not None:
            filters[int(name.split()[-1])] = {'axis': axis, 'n': int(g['n_bins'][()]), 'group': g, 'name': name}
    for name in sorted((k for k in f['tallies'] if k.startswith('tally ')), key=lambda k: int(k.split()[-1])):
        g = f['tallies'][name]
        used = [filters.get(int(i)) for i in np.atleast_1d(g['filters'][()])] if 'filters' in g else []
        t = {'id': int(name.split()[-1]), 'scores': [text_of(x) for x in g['score_bins'][()]]}
        letters, estimator = ''.join(u['axis'] for u in used if u is not None), text_of(g['estimator'][()])
        key = ''.join(a for a in AXIS_ORDER if a in letters)
        stems = [table.get((key, s, None)) or table.get((key, s, estimator)) for s in t['scores']]
        if 'derivative' in g or not int(g.attrs.get('multiply_density', 1)):
            others.append({**t, 'note': 'a derivative, or scores that are not multiplied by the density'})
        elif None in used or len(set(letters)) != len(letters) or None in stems:
            others.append(t)
        else:
            on = {int(np.asarray(u['group']['bins'][()]).item()) for u in used if u['axis'] in 'db'}
            known.append({**t, 'name': name, 'group': g, 'used': used, 'estimator': estimator, 'letters': letters,
                          'stems': stems, 'on': on})
    return known, others


def check_filter(u: dict) -> None:
    """Refuse families not counted from 0 (birth) or 1, moments other than 0, 1, 2, time edges that do not fit or do not
    start at 0 (a fission before the first edge would be lost), and a mesh that the filter moves or turns."""

    axis, n, name = u['axis'], u['n'], u['name']
    if axis in 'db':
        for what, none in (('translation', np.zeros(3)), ('rotation', np.eye(3))):      # there only if set in the run
            if what in u['group']:
                got = np.atleast_1d(u['group'][what][()]).ravel()       # after the 9 of a rotation may follow 3 angles
                need(np.array_equal(got[:none.size], none.ravel()),
                     f'{name}: a {what} of the mesh, {got.tolist()}: its bins are not where the mesh is')
    if axis in 'tf':
        first, bins = int(axis == 'f'), np.atleast_1d(u['group']['bins'][()]).tolist()
        need(bins == list(range(first, first + n)), f'{name}: bins {bins} are not {first}, {first + 1}, ...')
    elif axis == 'm':
        need(n == MOMENTS, f'{name}: {n} moments, {MOMENTS} are needed')
    elif axis == 'j':
        u['edges'] = np.asarray(u['group']['bins'][()], dtype=float)
        need(u['edges'].shape == (n + 1,), f'{name}: {u["edges"].size} time edges for {n} bins')
        need(np.isfinite(u['edges']).all() and u['edges'][0] == 0 and (np.diff(u['edges']) > 0).all(),
             f'{name}: the time edges are not finite, increasing and starting at 0')


def read_mesh(f, number: int, model: str) -> dict:
    """The mesh of a model: name, prefix of its arrays, edges or corners, and number of bins."""

    known, kind = MODELS[model]['meshes'], MODELS[model]['mesh_type']
    g = f[f'tallies/meshes/mesh {number}']
    got = text_of(g['type'][()])
    need(got == kind, f'mesh {number} is {got}, the meshes of the model {model} are {kind}')
    out = {'key': None, 'id': number, 'type': kind, 'prefix': None, 'flat_index': BIN_ORDER[kind]}
    if kind == 'regular':
        out['dims'] = [int(x) for x in np.atleast_1d(g['dimension'][()])]
        out['lower_left'] = [float(x) for x in np.atleast_1d(g['lower_left'][()])]
        out['upper_right'] = [float(x) for x in np.atleast_1d(g['upper_right'][()])]
        need(len(out['dims']) == 3, f'mesh {number} is not three-dimensional')
        bins, corners = out['dims'], out['lower_left'] + out['upper_right']
    else:
        for ax in ('r', 'phi', 'z'):
            out[f'{ax}_edges'] = [float(x) for x in g[f'{ax}_grid'][()]]
            out[f'n{ax}'] = len(out[f'{ax}_edges']) - 1
        out['origin'] = [float(x) for x in g['origin'][()]]
        bins = [out['nr'], out['nphi'], out['nz']]
        corners = [out[f'{ax}_edges'][i] for i in (0, -1) for ax in ('r', 'phi', 'z')]
    out['n_bins'] = math.prod(bins)
    same = {key: tuple(bins) == MESHES[key][0] and np.allclose(corners, MESHES[key][1] + MESHES[key][2], rtol=0,
                                                              atol=MESH_ATOL) for key, _ in known.values()}
    if any(same.values()):
        out['key'], out['prefix'] = next(v for v in known.values() if same[v[0]])
    else:
        need(number in known, f'mesh {number} is not a mesh of the model {model}')
        out['key'], out['prefix'] = known[number]
        need(MODELS[model]['energy_mode'] != 'multi-group' or tuple(bins) == MESHES[out['key']][0],
             f'mesh {number} has {bins} bins, no mesh of the model {model} has them')
    out['as_defined'] = bool(same[out['key']]) and (kind == 'regular' or (
        np.allclose(out['origin'], 0, rtol=0, atol=MESH_ATOL)
        and all(np.allclose(out[f'{ax}_edges'], EDGES[out['key']][ax], rtol=0, atol=MESH_ATOL) for ax in 'rz')))
    return out


def read_tally(g, realizations: int) -> tuple[np.ndarray, np.ndarray]:
    """Mean and standard deviation of the mean, [filter bin, score], of a tally group.

    The formulas and their order are those of OpenMC's Python package, so the values are the same to the last bit.

    The variance is the difference of two nearly equal numbers when the n batches agree. OpenMC adds n values x and n
    squares, each addition and square rounded to a relative eps/2, so sum(x^2)/n - mean^2 is off by at most
    (3 n + 4) eps/2 mean^2 to first order. A negative difference within 2 (n + 1) eps mean^2 is therefore a variance of
    zero. A larger one cannot come from rounding, and its square root is not a number, which is refused.
    """

    n, name = int(g['n_realizations'][()]), Path(g.name).name
    need(n > 1, 'a tally has fewer than two realizations')
    need(n == realizations, f'{name} has {n} realizations, the run has {realizations}')
    need([text_of(x).strip() for x in g['nuclides'][()]] == ['total'], 'a tally is split by nuclide')
    data = g['results'][()]
    total, squares = data[:, :, 0], data[:, :, 1]
    mean = total / n
    std = np.zeros_like(mean)
    hit = np.abs(mean) > 0
    spread = squares[hit] / n - mean[hit] ** 2
    spread[(spread < 0) & (spread >= -2 * (n + 1) * np.finfo(float).eps * mean[hit] ** 2)] = 0.0
    with np.errstate(invalid='ignore'):
        std[hit] = np.sqrt(spread / (n - 1))
    need(np.isfinite(mean).all() and np.isfinite(std).all(),
         f'{name} holds a mean or a standard deviation that is not finite')
    return mean, std


def to_axes(flat: np.ndarray, letters: str, sizes: list[int]) -> tuple[np.ndarray, str]:
    """A flat vector over the filter bins (first filter slowest) as an array with the axes in ``AXIS_ORDER``."""

    need(flat.size == math.prod(sizes), f'{flat.size} values for {sizes} filter bins')
    order = ''.join(a for a in AXIS_ORDER if a in letters)
    return flat.reshape(sizes).transpose([letters.index(a) for a in order]).copy(), order


def prefix_of(mesh: dict, stem: str, series: bool) -> str:
    """The prefix of an array on a mesh; in a run of a series of meshes some arrays have one of their own."""

    return f'ms_{mesh["key"].lower()}_' if series and stem in SERIES_ARRAYS else mesh['prefix']


def read_arrays(f, model: str, table: dict, only: str | None = None) -> tuple[dict, dict]:
    """All arrays of ``table`` that the run tallied, and a record of meshes, tallies, axes, and time edges.

    With ``only`` (a time kernel) the arrays of that one mesh are read, without a prefix.
    """

    known, others = known_tallies(f, table)
    realizations = int(f['n_realizations'][()])
    series = set().union(*(t['on'] for t in known)) & set(SERIES_MESHES.get(model, ()))
    arrays, rec = {}, {'meshes': {}, 'tallies': {}, 'axes': {}, 'not_exported': others, 'families': None, 'edges': {},
                       'series': bool(series)}
    for t in known:
        name, used, letters, scores, stems = (t[k] for k in ('name', 'used', 'letters', 'scores', 'stems'))
        need(len(t['on']) < 2, f'{name}: the birth mesh and the fission mesh differ')
        mesh, names = None, stems
        if t['on']:
            mesh = read_mesh(f, *t['on'], model)
            need(all(u['n'] == mesh['n_bins'] for u in used if u['axis'] in 'db'), f'{name}: bins differ from its mesh')
            if only is not None and mesh['key'] != only:
                continue
            old = rec['meshes'].setdefault(mesh['key'], mesh)
            need(old['id'] == mesh['id'], f'meshes {old["id"]} and {mesh["id"]} are both the mesh {mesh["key"]}')
            if only is None:
                names = [prefix_of(mesh, stem, bool(series)) + stem for stem in stems]
        for u in used:
            check_filter(u)
            if u['axis'] in 'tf':
                families = u['n'] - (u['axis'] == 't')
                need(rec['families'] in (None, families), f'{name}: {families} delayed families, others have '
                                                          f'{rec["families"]}')
                rec['families'] = families
            if u['axis'] == 'j':
                old = rec['edges'].setdefault('edges_A_s' if mesh else 'edges_B_s', u['edges'])
                need(np.array_equal(old, u['edges']), f'{name}: two sets of time edges')
        mean, std = read_tally(t['group'], realizations)
        need(mean.shape[1] == len(scores), f'{name}: {mean.shape[1]} columns for {len(scores)} scores')
        for j, array in enumerate(names):
            need(f'{array}_mean' not in arrays, f'{name}: a second tally of {array}')
            for stat, flat in (('mean', mean[:, j]), ('std', std[:, j])):
                arrays[f'{array}_{stat}'], order = to_axes(flat, letters, [u['n'] for u in used])
            rec['axes'][array] = [AXIS_NAMES[a] for a in order]
        rec['tallies'][str(t['id'])] = {'id': t['id'], 'mesh': mesh and mesh['key'], 'scores': scores,
                                        'estimator': t['estimator'], 'filters': [AXIS_NAMES[a] for a in letters],
                                        'arrays': names}
    return arrays, rec


# ------------------------------------------------------------ derived arrays

def mesh_arrays(m: dict, prefix: str) -> dict:
    """Number of bins along each axis and the position of a mesh."""

    if m['type'] == 'regular':
        return {f'{prefix}mesh_dims': np.array(m['dims'], dtype=int),
                f'{prefix}mesh_lower_left': np.array(m['lower_left']),
                f'{prefix}mesh_upper_right': np.array(m['upper_right'])}
    return {f'{prefix}mesh_dims': np.array([m['nr'], m['nphi'], m['nz']], dtype=int),
            f'{prefix}mesh_origin': np.array(m['origin'])}


def birth_fraction(m0: np.ndarray) -> np.ndarray:
    row = m0.sum(axis=1)
    total = row.sum()
    need(total > 0, 'the total production is not positive')
    return row / total


def born_births(nu: np.ndarray, delayed: np.ndarray, model: str) -> tuple[np.ndarray, float]:
    """Births by type and bin over all births, and the most negative prompt production (set to 0).

    ``nu`` is [type, dest, born], ``delayed`` [type, dest, born, family], types and born bins of the parent. The two
    branches are the same sum; they add in the order in which the published matrices of each model were made, so that
    an export reproduces those to the last bit.
    """

    prompt = nu - delayed.sum(axis=3)
    first = np.clip(prompt, 0.0, None).sum(axis=(0, 2))
    if model == 'triga':
        rows = np.vstack([first] + [np.ascontiguousarray(delayed[..., i]).sum(axis=(0, 2))
                                    for i in range(delayed.shape[3])])
    else:      # the stacked array keeps the memory order of the transposed part, and its sum follows that order
        rows = np.vstack([first[None, :], delayed.sum(axis=(0, 2)).T])
    need(rows.sum() > 0, 'the total production by birth type is not positive')
    return rows / rows.sum(), float(min(prompt.min(), 0.0))


def born_arrays(arrays: dict, p: str, model: str, q: str | None = None) -> tuple[dict, dict]:
    """Birth fractions, transfer per birth, and the state of every column by birth type for the mesh of prefix ``p``.
    ``q``: the prefix of the tallies of all and of the prompt neutrons, and of what is derived here, if another."""

    delayed, p = arrays[f'{p}bt_delayed_nu_fission_mean'], p if q is None else q
    nu = arrays[f'{p}bt_nu_fission_mean']
    s, negative = born_births(nu, delayed, model)
    births = s > 0
    g = np.where(births[:, None, :], nu / np.where(births, s, 1.0)[:, None, :], 0.0)
    column = nu.sum(axis=1)
    spread = np.sqrt((arrays[f'{p}bt_nu_fission_std'] ** 2).sum(axis=1))
    tallied = column > 0
    status = np.zeros(s.shape, dtype=np.int8)
    status[births & tallied] = 1
    status[births & ~tallied] = 2
    status[~births & tallied] = 3
    error = np.where(tallied, spread / np.where(tallied, column, 1.0), -1.0)
    out = {f'{p}bt_birth_fraction': s, f'{p}bt_transfer_nu_fission': g, f'{p}bt_column_status': status,
           f'{p}bt_column_rel_error': error}
    info = {}
    if f'{p}bt_prompt_nu_fission_mean' in arrays:    # recorded, not judged: the data give each yield by itself
        info['prompt_plus_delayed_against_total_max_rel'] = rel_max(
            arrays[f'{p}bt_prompt_nu_fission_mean'] + delayed.sum(axis=3), nu)
    return out, {**info, 'delayed_birth_fraction': float(s[1:].sum()), 'most_negative_prompt_production': negative,
                 'columns_by_status': {k: int((status == int(k)).sum()) for k in STATUS}}


def rel_max(a, b) -> float:
    """max |a - b| / max |b|; 0 where both are 0."""

    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    top, diff = float(np.abs(b).max()), float(np.abs(a - b).max())
    return diff / top if top else (0.0 if diff == 0 else math.inf)


def shortfall(part, whole) -> tuple[float, float]:
    """By how much ``part`` exceeds ``whole`` anywhere, over the largest value of ``whole``, and the share of the sum of
    ``whole`` that ``part`` lacks. Both hold sums of scores that cannot be negative."""

    part, whole = np.asarray(part, dtype=float), np.asarray(whole, dtype=float)
    top, more = float(np.abs(whole).max()), float((part - whole).max())
    if not top:
        return (0.0 if more == 0 else math.inf), 0.0
    return float(np.maximum(more / top, 0.0)), float((whole.sum() - part.sum()) / whole.sum())


def comparison(arrays: dict, rec: dict, skipped: dict | None, outside: dict | None = None):
    """A dict for the relative differences and a function that fills it.

    ``compare(what, gots, refs)`` takes two lists of (name of an array, function of its mean) and compares the first
    pair that the run tallied with one estimator. Where it tallied such arrays only with different estimators, the sums
    agree within the statistics and not event by event: nothing is compared, and ``skipped`` says so. ``moments``: the
    first axis is the moment, and each is judged by itself. ``part``: the first array may be smaller, because only it
    has a mesh filter that the second has not (:func:`shortfall`); ``outside`` gets the share that it lacks, of the
    moment 0 where there are moments."""

    out, used = {}, {a: t['estimator'] for t in rec.get('tallies', {}).values() for a in t['arrays']}

    def compare(what, gots, refs, moments=False, part=False):
        pairs = [(a, fa, b, fb) for a, fa in gots for b, fb in refs if f'{a}_mean' in arrays and f'{b}_mean' in arrays]
        for a, fa, b, fb in pairs:
            if used.get(a) == used.get(b) or None in (used.get(a), used.get(b)):
                x, y = fa(arrays[f'{a}_mean']), fb(arrays[f'{b}_mean'])
                if part:
                    found = [shortfall(*z) for z in (zip(x, y) if moments else [(x, y)])]
                    out[what] = float(np.max([z[0] for z in found]))
                    if outside is not None:
                        outside[what] = found[0][1]
                else:
                    out[what] = max(map(rel_max, x, y)) if moments else rel_max(x, y)
                return
        if pairs and skipped is not None:
            skipped[what] = 'different estimators: ' + ', '.join(
                f'{x} ({used[x]})' for x in dict.fromkeys(x for a, _, b, _ in pairs for x in (a, b)))
    return out, compare


def sum_checks(arrays: dict, rec: dict, skipped: dict | None = None, outside: dict | None = None) -> dict:
    """Sums that hold event by event, so that the differences are roundoff: arrays by birth type, summed over it,
    against the arrays without it (moment by moment), the rows of a matrix against the tally without the birth bin, and
    the bins of a mesh against the tally without a mesh. In the last two the sum over the bins may be smaller
    (:func:`comparison`). ``skipped`` gets the pairs that cannot be compared."""

    out, compare = comparison(arrays, rec, skipped, outside)

    def same(x):
        return x

    def first(x):
        return x[0]

    def over(*axes):
        return lambda x: x.sum(axis=axes or None)
    for m in rec['meshes'].values():
        def at(stem, m=m):
            return prefix_of(m, stem, rec['series']) + stem
        q = at('nu_fission').removesuffix('nu_fission')
        for stem in ('nu_fission', 'prompt_nu_fission', 'delayed_nu_fission'):
            full, plain, row = at(f'{stem}_mom'), at(stem), at(f'{stem}_rowmom')
            by_type, by_type_full, by_type_row = at(f'bt_{stem}'), at(f'bt_{stem}_mom'), at(f'bt_{stem}_rowmom')
            whole = [(full, first), (plain, same)] + ([(at('nu_fission_tl'), same)] if stem == 'nu_fission' else [])
            compare(plain, [(plain, same)], [(full, first)])
            compare(by_type, [(by_type, over(0))], whole)
            compare(by_type_full, [(by_type_full, over(0))], [(full, same)], moments=True)
            compare(f'{by_type_full}_moment_0', [(by_type_full, lambda x: x[:, 0])], [(by_type, same)])
            compare(by_type_row, [(by_type_row, over(0))], [(row, same)], moments=True)
            compare(f'{by_type}_against_row', [(by_type, over(0, 2))], [(row, first)], part=True)
            compare(row, [(full, over(2))], [(row, same)], moments=True, part=True)
            if f'{full}_mean' not in arrays:
                compare(row, [(plain, over(1))], [(row, first)], part=True)
        bt, mom = at('bt_nu_fission'), at('nu_fission_mom')
        compare(f'{q}all_bins_against_no_mesh',
                [(bt, over()), (mom, lambda x: x[0].sum()), (at('nu_fission'), over()), (at('nu_fission_tl'), over()),
                 (at('bt_nu_fission_mom'), lambda x: x[:, 0].sum())], [('nu_fission_global', same)], part=True)
        compare(f'{q}delayed_all_bins_against_no_mesh',
                [(at('bt_delayed_nu_fission'), over(0, 1, 2)), (at('delayed_nu_fission'), over(0, 1)),
                 (at('delayed_nu_fission_mom'), lambda x: x[0].sum(axis=(0, 1)))],
                [('delayed_nu_fission_global', same)], part=True)
    return out


def hold(checks: dict) -> dict:
    bad = {k: v for k, v in checks.items() if not v <= SUM_RTOL}
    need(not bad, f'sums that must agree within {SUM_RTOL:g} differ: {bad}. (Only a sum over the bins of a mesh may be '
                  'smaller than the tally without the mesh)')
    return checks


def add_volumes(arrays: dict, meshes: dict, path: Path | None) -> dict:
    """Bin volume, salt volume, and the bins that hold salt, from the file of ``--volumes``."""

    need(path is not None, 'the model msre needs --volumes: a statepoint does not show which bins hold salt')
    need(zipfile.is_zipfile(path), 'the file of --volumes is missing or no npz file')
    with np.load(path, allow_pickle=False) as z:
        for key, m in meshes.items():
            for what in ('bin_volume_cm3', 'salt_volume_cm3', 'salt_eq_volume_cm3'):
                if what == 'salt_eq_volume_cm3' and f'{key}_{what}' not in z.files:
                    continue
                need(f'{key}_{what}' in z.files, f'{path.name} has no {key}_{what}')
                v = np.asarray(z[f'{key}_{what}'], dtype=float)
                need(v.shape == (m['n_bins'],) and np.isfinite(v).all() and (v >= 0).all(),
                     f'{path.name}: {key}_{what} is not one volume per bin')
                arrays[f'{m["prefix"]}{what}'] = v
    for key, m in meshes.items():
        p = m['prefix']
        r, phi, z = (np.asarray(m[f'{x}_edges']) for x in ('r', 'phi', 'z'))
        exact = (np.diff(z)[:, None, None] * np.diff(phi)[None, :, None] * (np.diff(r ** 2) / 2)[None, None, :]).ravel()
        bins, salt = arrays[f'{p}bin_volume_cm3'], arrays[f'{p}salt_volume_cm3']
        need(np.allclose(bins, exact, rtol=1e-6, atol=0), f'{path.name}: the bin volumes are not those of mesh {key}')
        need((salt <= bins * (1 + 1e-6)).all(), f'{path.name}: more salt than volume in a bin of mesh {key}')
        basket = arrays.get(f'{p}salt_eq_volume_cm3', salt)
        need(((basket >= salt * (1 - 1e-6)) & (basket <= bins * (1 + 1e-6))).all(),
             f'{path.name}: {key}_salt_eq_volume_cm3 is below the salt or above the volume of a bin')
        arrays[f'{p}fueled_bins'] = (salt > FUELED_FRACTION * bins).astype(np.int8)
    return {'file': path.name, 'sha256': sha256(path), 'arrays': MESH_WORDS}


# ----------------------------------------------------------------- the kinds

def eigenvalue_arrays(f, model: str, volumes: Path | None) -> tuple[dict, dict]:
    arrays, rec = read_arrays(f, model, EIGENVALUE)
    meshes, born = rec['meshes'], {}
    need(arrays, 'the run has no tally that this program knows')
    for key, m in meshes.items():
        p, q = m['prefix'], prefix_of(m, 'nu_fission', rec['series'])
        full = arrays.get(f'{p}nu_fission_mom_mean')
        m0, of = (full[0], p) if full is not None else (arrays.get(f'{q}nu_fission_mean'), q)
        if m0 is not None:
            arrays[f'{of}birth_fraction'] = birth_fraction(m0)
            rec['axes'][f'{of}birth_fraction'] = ['dest']
        if f'{q}bt_nu_fission_mean' in arrays and f'{p}bt_delayed_nu_fission_mean' in arrays:
            more, born[key] = born_arrays(arrays, p, model, q)
            arrays.update(more)
            for stem, axes in (('birth_fraction', 'td'), ('transfer_nu_fission', 'tdb'), ('column_status', 'tb'),
                               ('column_rel_error', 'tb')):
                rec['axes'][f'{q}bt_{stem}'] = [AXIS_NAMES[a] for a in axes]
        if rec['series']:
            arrays.update(mesh_arrays(m, f'ms_{key.lower()}_'))
        if not rec['series'] or full is not None:
            arrays.update(mesh_arrays(m, p))
    if 'decay_rate_mean' in arrays and 'delayed_nu_fission_global_mean' in arrays:
        production, decay = arrays['delayed_nu_fission_global_mean'], arrays['decay_rate_mean']
        need((production > 0).all() and (decay > 0).all(), 'a delayed family has no production or no decay rate')
        arrays['decay_constant_per_s'] = decay / production
        rec['axes']['decay_constant_per_s'] = ['family']
    k, k_std = f['k_combined'][()]
    arrays['k_combined_mean'], arrays['k_combined_std'] = np.array(float(k)), np.array(float(k_std))
    skipped, outside = {}, {}
    extra = {'born_type_statistics': born, 'sum_checks_max_rel': hold(sum_checks(arrays, rec, skipped, outside)),
             'sum_checks_not_compared': skipped, 'production_outside_mesh': outside}
    if model == 'msre' and meshes:
        extra['volumes'] = add_volumes(arrays, meshes, volumes)
    return arrays, {**rec, 'extra': extra}


def time_kernel_arrays(f, model: str, mesh: str | None, settings) -> tuple[dict, dict]:
    known = [key for key, _ in MODELS[model]['meshes'].values()]
    need(mesh in known, f'a fixed-source run with time bins needs --mesh, one of {", ".join(known)}')
    arrays, rec = read_arrays(f, model, TIME_KERNEL, only=mesh)
    missing = [n for n in TIME_KERNEL.values() if f'{n}_mean' not in arrays]
    need(not missing, f'the run did not tally {", ".join(missing)} on mesh {mesh}')
    used = {a: t['estimator'] for t in rec['tallies'].values() for a in t['arrays']}
    need(len(set(used.values())) == 1, f'the tallies of a time kernel have different estimators, {used}: the time bins '
                                       'and the moments must count the same events. With a lifetime-moment filter '
                                       'OpenMC takes the collision estimator; set it for the others too')
    _, strength = read_sources(settings)
    per_source_particle(arrays, strength)
    arrays.update(rec['edges'])
    arrays.update(mesh_arrays(rec['meshes'][mesh], ''))
    total, bins = arrays['global_moments_mean'], arrays['time_bin_moments_B_mean']
    inside = [shortfall(x, y) for x, y in zip(arrays['M_mean'].sum(axis=(1, 2)), total)]
    checks = {'A_over_time_against_M0': rel_max(arrays['A_mean'].sum(axis=2), arrays['M_mean'][0]),
              'hist_B_against_global_moment_0': rel_max(arrays['hist_B_mean'].sum(), total[0]),
              'time_bin_moment_0_against_hist_B': rel_max(bins[0], arrays['hist_B_mean']),
              'time_bin_moments_B_against_global_moments': max(map(rel_max, bins.sum(axis=1), total)),
              'M_all_bins_against_global_moments': float(np.max([x[0] for x in inside]))}
    extra = {'mesh_key': mesh, 'source_strength': strength, 'sum_checks_max_rel': hold(checks),
             'sum_checks_not_compared': {},
             'production_outside_mesh': {'M_all_bins_against_global_moments': inside[0][1]}}
    for t in list(rec['not_exported']):
        g = f[f'tallies/tally {t["id"]}']
        if set(t['scores']) == set(SECONDARIES) and 'filters' not in g:      # no array: the values are in the manifest
            rec['not_exported'].remove(t)
            rec['tallies'][str(t['id'])] = {**t, 'mesh': None, 'estimator': text_of(g['estimator'][()]), 'arrays': []}
            mean = {'rates_mean': read_tally(g, int(f['n_realizations'][()]))[0][0]}
            per_source_particle(mean, strength)
            rates = extra['reactions_per_source_neutron'] = dict(zip(t['scores'], mean['rates_mean'].tolist()))
            extra['secondary_neutrons_per_source_neutron'] = sum(rates[s] * SECONDARIES[s] for s in SECONDARIES)
    return arrays, {**rec, 'extra': extra}


def read_sources(settings, columns: bool = False) -> tuple[list, dict]:
    """The sources of a fixed-source run and a record of their total strength, by which OpenMC multiplies the tallies.

    ``settings``: the element of that name, or None without a file. Refused is what would make the arrays something else
    than production per source neutron (see the head of this file). ``columns``: the sources may be confined to
    materials, and the numbers of histories per source must follow the strengths."""

    need(settings is not None, 'the source of the run is needed: no settings.xml beside the statepoint or in --inputs, '
                               'and no model.xml')
    need(settings.find('random_ray') is None, 'a random-ray run: its tallies are not per source particle')
    need(settings.find('surf_source_read') is None, 'a source of particles recorded on surfaces: these are no births')
    need(not is_on(settings, 'create_fission_neutrons', True),
         'the run followed the fission neutrons, which are born in other places than the source: it needs '
         'create_fission_neutrons false in the settings (the default of OpenMC is true)')
    need(not columns or not is_on(settings, 'uniform_source_sampling', False),
         'uniform_source_sampling: the histories of a source do not follow its strength')
    sources, total, materials = settings.findall('source'), 0.0, set()
    for source in sources:
        kind = (value(source, 'type') or next((k for k, name in (('file', 'file'), ('compiled', 'library'))
                                               if value(source, name) is not None), 'independent')).strip()
        need(kind in SOURCE_ENTRIES, f'a source of the type {kind}: its strength is not in the settings')
        entries = {*source.keys(), *(x.tag for x in source)}
        limits = source.find('constraints')
        if columns and limits is not None:
            materials |= materials_of(limits)
            entries.discard('constraints')
        entries -= SOURCE_ENTRIES[kind]
        need(not entries, f'a source with {", ".join(sorted(entries))}: this program does not read it, and it may '
                          'change what a source neutron is')
        particle = (value(source, 'particle') or 'neutron').strip()
        need(particle.lower() in NEUTRON, f'a source of the particle {particle}, not of neutrons')
        energy = source.find('energy')
        need(energy is None or (value(energy, 'type') or '').strip() != 'decay_spectrum',
             'a source with a decay spectrum: its strength is not in the settings')
        strength = float(value(source, 'strength') or 1.0)
        need(math.isfinite(strength) and strength >= 0, f'a source of the strength {strength}')
        total += strength                          # one by one, as OpenMC adds them
    total = total if sources else 1.0              # without an entry OpenMC takes one source of strength 1
    need(total > 0, 'the settings have no source with a strength')
    whole = abs(total - 1.0) <= len(sources) * np.finfo(float).eps       # shares that add up to 1 but for roundoff
    record = {'total': total, 'sources': len(sources), 'tallies_divided_by': 1.0 if whole else total}
    return sources, {**record, **({'materials': sorted(materials)} if materials else {})}


def materials_of(limits) -> set[int]:
    """The materials to which the constraints of a source confine it; any other constraint is refused."""

    entries = {*limits.keys(), *(x.tag for x in limits)}
    kind, rejected = (value(limits, x) for x in ('domain_type', 'rejection_strategy'))
    need(entries <= {'domain_type', 'domain_ids', 'rejection_strategy'} and (kind or '').strip() == 'material'
         and (rejected or 'resample').strip() == 'resample',
         f'a source with the constraints {", ".join(sorted(entries))}: only a source confined to materials, whose '
         'rejected sites are drawn again (resample), has its strength as its share')
    return {int(x) for x in (value(limits, 'domain_ids') or '').split()}


def per_source_particle(arrays: dict, strength: dict) -> None:
    """Divide the tallies by the total strength of the sources, unless it is 1 (then every bit stays)."""

    if strength['tallies_divided_by'] != 1.0:
        for name in arrays:
            arrays[name] = arrays[name] / strength['tallies_divided_by']


def source_share(sources: list, mesh: dict) -> np.ndarray:
    """Share of the source strength per bin of a cylindrical mesh. Every source must be uniform in a ring that lies in
    one bin."""

    need(mesh['type'] == 'cylindrical', 'a source per bin is known only on a cylindrical mesh')
    edges = {ax: np.asarray(mesh[f'{ax}_edges']) for ax in ('r', 'phi', 'z')}
    share = np.zeros(mesh['n_bins'])
    for source in sources:
        space = source.find('space')
        need(space is not None and (value(space, 'type') or '').strip() == 'cylindrical',
             'a source is not a cylindrical ring')
        more = {*space.keys(), *(x.tag for x in space)} - {'type', 'r', 'phi', 'z', 'origin'}
        need(not more, f'a source ring with {", ".join(sorted(more))}, which this program does not read')
        origin = [float(x) for x in (value(space, 'origin') or '0 0 0').split()]
        need(origin == mesh['origin'], 'a source has another origin than the mesh')
        at = {}
        for ax, edge in edges.items():
            node = space.find(ax)
            need(node is not None, f'a source is not uniform along {ax}')
            kind, par = (value(node, x) or '' for x in ('type', 'parameters'))
            par, more = [float(x) for x in par.split()], {*node.keys(), *(x.tag for x in node)} - {'type', 'parameters'}
            need((kind.strip(), len(par), par[2:]) == (('powerlaw', 3, [1.0]) if ax == 'r' else ('uniform', 2, []))
                 and not more, f'a source is not uniform along {ax}')
            i = int(np.searchsorted(edge, 0.5 * (par[0] + par[1]), side='right')) - 1
            need(0 <= i < edge.size - 1 and edge[i] - 1e-9 <= par[0] and par[1] <= edge[i + 1] + 1e-9,
                 f'a source lies in more than one bin along {ax}')
            at[ax] = i
        share[at['r'] + mesh['nr'] * (at['phi'] + mesh['nphi'] * at['z'])] += float(value(source, 'strength') or 1.0)
    need(share.sum() > 0, 'the settings have no source with a strength')
    return share / share.sum()


def coarse_bins(fine: dict, coarse: dict) -> np.ndarray:
    """The bin of the coarse cylindrical mesh that holds each bin of the fine one."""

    index = []
    for ax in ('r', 'phi', 'z'):
        f, c = np.asarray(fine[f'{ax}_edges']), np.asarray(coarse[f'{ax}_edges'])
        need(f[0] == c[0] and f[-1] == c[-1] and np.isin(c, f).all(),
             f'the {ax} edges of mesh {coarse["key"]} are not edges of mesh {fine["key"]}')
        index.append(np.searchsorted(c, f[:-1], side='right') - 1)
    r, phi, z = index
    return (r[None, None, :] + coarse['nr'] * (phi[None, :, None] + coarse['nphi'] * z[:, None, None])).ravel()


def column_arrays(f, model: str, volumes: Path | None, settings, histories: int) -> tuple[dict, dict]:
    arrays, rec = read_arrays(f, model, COLUMNS)
    meshes = rec['meshes']
    need(meshes and all(f'{m["prefix"]}{x}_mean' in arrays for m in meshes.values()
                        for x in ('nu_fission', 'column_nu_fission')),
         'the run tallied neither time bins nor the production by birth bin')
    sources, strength = read_sources(settings, columns=True)
    per_source_particle(arrays, strength)
    fine, skipped, outside = max(meshes.values(), key=lambda m: m['n_bins']), {}, {}
    share = source_share(sources, fine)
    checks, compare = comparison(arrays, rec, skipped, outside)
    born = share * histories
    for m in meshes.values():
        p = m['prefix']
        for stem, v in (('source_share', share), ('born_histories', born)):
            if m is not fine:
                v, part = np.zeros(m['n_bins']), v
                np.add.at(v, coarse_bins(fine, m), part)
            arrays[f'{p}{stem}'] = v
        arrays[f'{p}source_bins'] = (arrays[f'{p}source_share'] > 0).astype(np.int8)
        column, std = arrays[f'{p}column_nu_fission_mean'], arrays[f'{p}column_nu_fission_std']
        arrays[f'{p}column_rel_error'] = np.where(column > 0, std / np.where(column > 0, column, 1.0), -1.0)
        for stem in ('source_share', 'born_histories', 'source_bins', 'column_rel_error'):
            rec['axes'][f'{p}{stem}'] = ['born']
        arrays.update(mesh_arrays(m, p))
        need((arrays[f'{p}source_bins'][column > 0] == 1).all(),
             f'mesh {m["key"]}: production from a bin without source'
             + ('' if inherits_birth(f) else '. The run did not set secondary_birth_inheritance: neutrons from (n,xn) '
                'reactions then count as born at the reaction, also in such a bin. Repeat the run with the option'))
        summed = [(f'{p}nu_fission', lambda x: x.sum(axis=0)), (f'{p}nu_fission_mom', lambda x: x[0].sum(axis=0))]
        compare(f'{p}column_sum', summed, [(f'{p}column_nu_fission', lambda x: x)], part=True)
        compare(f'{p}all_bins_against_no_mesh', [(f'{p}column_nu_fission', np.sum), (f'{p}nu_fission', np.sum),
                                                 (f'{p}nu_fission_mom', lambda x: x[0].sum())],
                [('nu_fission_global', lambda x: x)], part=True)
        for stem in ('nu_fission', 'prompt_nu_fission', 'absorption', 'delayed_nu_fission'):
            compare(f'{p}{stem}_moment_0', [(f'{p}{stem}_mom', lambda x: x[0])], [(f'{p}{stem}', lambda x: x)])
    extra = {'source_strength': strength, 'sum_checks_max_rel': hold(checks), 'sum_checks_not_compared': skipped,
             'production_outside_mesh': outside}
    if model == 'msre':
        extra['volumes'] = add_volumes(arrays, meshes, volumes)
    return arrays, {**rec, 'extra': extra}


# ------------------------------------------------------------------- outputs

def read_inputs(inputs: Path) -> dict:
    """Of the input files beside the run: numbers of the cells, surfaces with their coefficients, and materials, and the
    generations of the iterated fission probability. Null where the file or the entry is missing. ``parts``: sha256 of
    the elements geometry and materials in canonical form, which are the same for runs that differ in the seed only.
    ``settings``: the element of that name. A file without the element that OpenMC looks for is refused."""

    apart = [n for n in INPUT_FILES[:4] if (inputs / n).is_file()]
    need(not apart or not (inputs / 'model.xml').is_file(),
         f'{inputs} holds model.xml and also {", ".join(apart)}. OpenMC runs model.xml then and ignores the separate '
         'files, but model.xml may be newer than this run. Copy the input files that ran, of one form only (and '
         'mgxs.h5 and source.h5 if used), to a directory and name it with --inputs')
    out = dict.fromkeys(('cells', 'surfaces', 'materials', 'ifp_generations'))
    out['parts'], out['settings'] = {}, None
    model = ET.parse(inputs / 'model.xml').getroot() if (inputs / 'model.xml').is_file() else None
    for part, inner in (('geometry', 'cell'), ('materials', 'material'), ('settings', None)):
        if model is None and not (inputs / f'{part}.xml').is_file():
            continue
        root = ET.parse(inputs / f'{part}.xml').getroot() if model is None else model
        node = root if model is None else model.find(part)
        what = f'<{part}> with <{inner}>' if inner else f'<{part}>'
        need(root.tag == (part if model is None else 'model') and node is not None
             and (inner is None or node.find(inner) is not None),
             f'{part if model is None else "model"}.xml: no element {what}; the root is <{root.tag}>. OpenMC writes '
             'these names without a namespace')
        if part != 'settings':
            text = ET.canonicalize(ET.tostring(node, encoding='unicode'), strip_text=True)
            out['parts'][part] = hashlib.sha256(text.encode()).hexdigest()
        if part == 'geometry':
            out['cells'] = {int(value(x, 'id')) for x in node.iterfind('cell')}
            out['surfaces'] = {int(value(x, 'id')): [float(v) for v in value(x, 'coeffs').split()]
                               for x in node.iterfind('surface')}
        elif part == 'materials':
            out['materials'] = {int(value(x, 'id')) for x in node.iterfind('material')}
        else:
            out['settings'], out['ifp_generations'] = node, int(value(node, 'ifp_n_generation') or 0) or None
    return out


def read_summary(f, meta: dict, given: dict) -> dict:
    """Size of the model from ``summary.h5``. Refuses a file of another OpenMC version, one written after the
    statepoint, and one whose cells, surfaces, or materials are not those of the input files."""

    need(text_of(f.attrs.get('filetype', b'')) == 'summary', 'the file of --summary is not an OpenMC summary')
    version = [int(x) for x in f.attrs['openmc_version']]
    need(version == meta['openmc_version'], f'summary of OpenMC {version}, statepoint of {meta["openmc_version"]}')
    date, written = meta['date_and_time'], text_of(f.attrs.get('date_and_time', b''))
    need(not date or written <= date, f'the summary ({written}) is younger than the statepoint ({date})')
    here = {what: {int(name.split()[-1]): g for name, g in f.get(where, {}).items()} for what, where in
            (('cells', 'geometry/cells'), ('surfaces', 'geometry/surfaces'), ('materials', 'materials'))}
    for what, found in here.items():
        if given[what] is not None:
            need(set(found) == set(given[what]), f'the {what} of the summary are not those of the run\'s input files')
    for i, coeffs in (given['surfaces'] or {}).items():
        got = np.atleast_1d(here['surfaces'][i]['coefficients'][()])
        need(got.shape == (len(coeffs),) and np.allclose(got, coeffs, rtol=SURFACE_RTOL, atol=0),
             f'surface {i} of the summary is not that of the run\'s input files')
    return {'cells': int(f['geometry'].attrs['n_cells']), 'materials': len(f['materials']),
            'compared_with_the_input_files': [what for what in here if given[what] is not None]}


def read_build(openmc: Path | None, library: Path | None, cross_sections: Path | None) -> dict:
    """What ran, as given on the command line: recorded, not judged. A value that was not given is null."""

    out = dict.fromkeys(('version', 'commit', 'executable_sha256', 'library_sha256', 'cross_sections_sha256'))
    if openmc is not None:
        openmc = openmc.resolve()
        need(openmc.is_file(), 'the file of --openmc does not exist')
        try:
            text = subprocess.run([str(openmc), '--version'], capture_output=True, text=True, check=False,
                                  timeout=VERSION_TIMEOUT_S).stdout
        except subprocess.TimeoutExpired:
            raise ExportError(f'the file of --openmc gave no version within {VERSION_TIMEOUT_S} s') from None
        version, commit = re.search(r'OpenMC version (\S+)', text), re.search(r'(?:Commit hash|Git SHA1): (\w+)', text)
        need(version, 'the file of --openmc does not print an OpenMC version')
        out.update(version=version[1], commit=commit and commit[1], executable_sha256=sha256(openmc))
        if library is None:
            near = [openmc.parent.parent / d / f'libopenmc{s}' for d in ('lib', 'lib64') for s in ('.so', '.dylib')]
            library = next((p for p in near if p.is_file()), None)
    if library is not None:
        out['library_sha256'] = sha256(library)
    if cross_sections is not None:
        out['cross_sections_sha256'] = sha256(cross_sections)
    return out


def write(out: Path, npz: str, arrays: dict, manifest: dict) -> None:
    """Both files in a temporary directory, the npz read back and compared, then moved.

    A new ``out`` appears complete, in one step. An existing one (or a link to it) stays the same directory with its
    mode; the two files are moved into it, the manifest last. After a failure neither file and no new directory is left.
    """

    new = [p for p in out.parents if not p.exists()]
    out.parent.mkdir(parents=True, exist_ok=True)
    part, moved = (out if out.is_dir() else out.parent) / f'.{out.name}.partial-{os.getpid()}', []
    try:
        part.mkdir()
        np.savez_compressed(part / npz, **arrays)
        with np.load(part / npz, allow_pickle=False) as z:
            need(set(z.files) == set(arrays) and all(
                z[k].dtype == v.dtype and z[k].shape == v.shape and z[k].tobytes() == v.tobytes()
                for k, v in arrays.items()), f'{npz} reads back differently')
        manifest['artifacts_sha256'] = {npz: sha256(part / npz)}
        (part / MANIFEST).write_text(json.dumps(manifest, indent=1, allow_nan=False) + '\n')
        if not out.is_dir():
            os.rename(part, out)
        else:
            for name in (npz, MANIFEST):
                need(not os.path.lexists(out / name), f'{name} exists in the output directory; nothing is overwritten')
                os.rename(part / name, out / name)
                moved.append(out / name)
    except BaseException:
        for path in moved:
            path.unlink(missing_ok=True)
        shutil.rmtree(part, ignore_errors=True)
        for path in (p for p in new if p.is_dir() and not any(p.iterdir())):        # innermost first
            path.rmdir()
        raise
    shutil.rmtree(part, ignore_errors=True)


def export(statepoint, summary, model: str, out, *, volumes=None, mesh=None, inputs=None, openmc=None, library=None,
           cross_sections=None) -> Path:
    """Write the arrays of one run and return the path of the manifest."""

    import h5py
    statepoint, summary, out = Path(statepoint), Path(summary), Path(out)
    inputs = statepoint.parent if inputs is None else Path(inputs)
    volumes, openmc, library, cross_sections = (None if x is None else Path(x)
                                                for x in (volumes, openmc, library, cross_sections))
    need(model in MODELS, f'unknown model {model!r}')
    need(volumes is None or model == 'msre', '--volumes is for the model msre')
    need(inputs.is_dir() and (out.is_dir() or not out.exists()), '--inputs and --out must be directories')
    with h5py.File(statepoint, 'r') as f:
        meta = read_metadata(f)
        with h5py.File(summary, 'r') as g:
            given = read_inputs(inputs)
            size = read_summary(g, meta, given)
        mode = MODELS[model]['energy_mode']
        need(meta['energy_mode'] == mode, f'the run is {meta["energy_mode"]}, runs of the model {model} are {mode}')
        histories = meta['n_particles'] * meta['n_realizations'] * meta.get('generations_per_batch', 1)
        if meta['run_mode'] == 'eigenvalue':
            what = 'eigenvalue'
        else:
            need(meta['run_mode'] == 'fixed source', f'run mode {meta["run_mode"]!r}')
            what = 'time kernel' if any('A' in t['stems'] for t in known_tallies(f, TIME_KERNEL)[0]) else 'columns'
        for name in (FILES[what], MANIFEST):
            need(not (out / name).exists(), f'{name} exists in the output directory; nothing is overwritten')
        need(mesh is None or what == 'time kernel', '--mesh is for fixed-source runs with time bins; the other kinds '
                                                    'export every mesh')
        need(volumes is None or what != 'time kernel', '--volumes is not used for a fixed-source run with time bins')
        if what == 'eigenvalue':
            arrays, rec = eigenvalue_arrays(f, model, volumes)
        elif what == 'time kernel':
            arrays, rec = time_kernel_arrays(f, model, mesh, given['settings'])
        else:
            arrays, rec = column_arrays(f, model, volumes, given['settings'], histories)
    arrays = {k: np.ascontiguousarray(v) if np.ndim(v) else np.asarray(v) for k, v in arrays.items()}
    bad = [k for k, v in arrays.items() if not np.isfinite(v).all()
           and not (k == 'k_combined_std' and 'k_combined_note' in meta)]
    need(not bad, f'values that are not finite in {", ".join(bad)}')
    odd = [k for k, m in rec['meshes'].items() if not m['as_defined']]
    if odd:
        print(f'tfm_openmc: note: {", ".join(odd)}: not the bins and extent, or not the edges and origin, of the '
              'paper; where bins and extent differ, the name is that of the mesh number', file=sys.stderr)
    lost = {k: v for k, v in rec['extra']['production_outside_mesh'].items() if v > SUM_RTOL}
    if lost:
        print('tfm_openmc: note: the bins of the mesh lack a share of the production, which is or was born outside: '
              f'{", ".join(f"{k} {v:.3g}" for k, v in lost.items())}. A fission matrix on this mesh leaves it out',
              file=sys.stderr)
    if what == 'time kernel' and meta['secondary_birth_inheritance'] is not True:
        print('tfm_openmc: note: the run did not set secondary_birth_inheritance. Neutrons from (n,xn) reactions count '
              'as born at the reaction and at time 0, so the moments of single elements can contradict the time bins, '
              'and the reader then refuses the export', file=sys.stderr)
    kind = {'eigenvalue': 'eigenvalue', 'time kernel': 'fixed-source', 'columns': 'fixed-source-columns'}[what]
    manifest = {
        'producer': PRODUCER, 'version': VERSION,
        'kind': f'multigroup-{kind}' if meta['energy_mode'] == 'multi-group' else kind,
        'model': model, 'generation_date': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'statepoint': {'file': statepoint.name, 'sha256': sha256(statepoint)},
        'summary': {'file': summary.name, 'sha256': sha256(summary), **size},
        'inputs_sha256': {n: sha256(inputs / n) for n in INPUT_FILES if (inputs / n).is_file()},
        'model_parts_sha256': given['parts'],
        'openmc': read_build(openmc, library, cross_sections), 'openmc_with_the_filters': OPENMC_COMMITS,
        'statepoint_metadata': meta, 'histories': histories, 'ifp_generations': given['ifp_generations'],
        'model_check': {'energy_mode': mode, 'meshes_as_in_the_paper': not odd,
                        'note': 'a statepoint does not name its model; which reactor ran is as given, not checked'},
        'meshes': rec['meshes'], 'mesh_bin_order': BIN_ORDER[MODELS[model]['mesh_type']],
        'delayed_families': rec['families'], 'tallies': rec['tallies'], 'tallies_not_exported': rec['not_exported'],
        'axes': rec['axes'], 'arrays': {k: {'shape': list(v.shape), 'dtype': str(v.dtype)} for k, v in arrays.items()},
        'born_type': '0 = born prompt, 1 to C = born from delayed family i',
        'moment': 'n = 0, 1, 2: the score times (time since birth)^n',
        'normalization_basis': NORMALIZATION[what], 'convention': CONVENTION, 'units': UNITS, 'derived': DERIVED[what],
        'sum_checks_limit': SUM_RTOL, **rec['extra'],
        'exporter': {'file': Path(__file__).name, 'sha256': sha256(Path(__file__)), 'numpy': np.__version__,
                     'h5py': h5py.__version__},
    }
    write(out, FILES[what], arrays, manifest)
    return out / MANIFEST


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog='tfm_openmc', description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='command', required=True)
    p = sub.add_parser('export', help='write the matrices of a finished run as npz and manifest.json')
    p.add_argument('--statepoint', required=True, type=Path, help='statepoint.N.h5 of the run')
    p.add_argument('--summary', required=True, type=Path, help='summary.h5 of the same run; compared with geometry.xml '
                   'and materials.xml, and not checked where these are missing')
    p.add_argument('--model', required=True, choices=sorted(MODELS),
                   help='the model that ran; checked by energy mode and meshes, which do not show the reactor')
    p.add_argument('--mesh', help='the mesh to export; needed for a fixed-source run with time bins, and only there')
    p.add_argument('--volumes', type=Path, help='npz file with the bin and salt volumes; only for the model msre')
    p.add_argument('--inputs', type=Path, help='directory of the input files of the run (default: of the statepoint); '
                   'model.xml or the separate XML files, not both')
    p.add_argument('--openmc', type=Path, help='the executable that ran; its commit and sha256 are recorded')
    p.add_argument('--library', type=Path, help='its libopenmc (default: looked for beside the executable)')
    p.add_argument('--cross-sections', type=Path, help='cross_sections.xml of the run; its sha256 is recorded')
    p.add_argument('--out', required=True, type=Path, help='output directory; nothing in it is overwritten')
    a = vars(ap.parse_args(argv))
    a.pop('command')
    try:
        path = export(a.pop('statepoint'), a.pop('summary'), a.pop('model'), a.pop('out'), **a)
    except Exception as exc:      # also any input that cannot be read, never a traceback
        print(f'tfm_openmc: {type(exc).__name__}: {exc}', file=sys.stderr)
        return 2
    print(path)
    return 0


if __name__ == '__main__':
    sys.exit(main())

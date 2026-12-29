![msrnoise: molten salt reactor with two neutron detectors](docs/logo/msrnoise-banner.svg)

# msrnoise

msrnoise is a Python package of frequency-domain neutron-noise solvers for
reactors with flowing fuel, with temperature feedback, a time-domain solver,
and transient fission matrices from OpenMC. Its finite-volume solvers are
checked against analytical or matrix-exponential references, or against
manufactured solutions. This is release 0.6.0.

The equations, solvers, limits, and file formats are in the methods manual,
[`docs/METHODS.md`](docs/METHODS.md).

## Install

msrnoise needs Python 3.12 or later. `constraints.txt` pins the versions of
the core and test dependencies.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -e '.[test,io]' -c constraints.txt
```

The `io` extra (h5py) reads HDF5 files; some tests and the OpenMC steps below
need it.

On a machine with many cores, limit the linear-algebra threads before you run
the examples and commands below, for example with
`export OPENBLAS_NUM_THREADS=4`; without a limit some of them run several times
slower. `scripts/msre_void_model.py` and `scripts/salt_speed_model.py` run one
thread per process unless the variable is already set: unset it, or set it to
1, before you use their `--jobs`.

## First example

A noise spectrum of a flowing-fuel slab, in less than a minute:

```bash
.venv/bin/python -m msrnoise.workflows.run_noise configs/noise/flowing_slab_1g_windows.yaml --output-dir out/noise
```

`out/noise/` then holds `spectra.npz`, `resolved_config.json`, and
`manifest.json` with the checks.

For a flowing case at low frequency or low power, the optional case key
`critical_state: own` (off by default) computes the noise about the mesh's own
critical state; `configs/noise/flowing_slab_1g_own_critical.yaml` is an example,
and [METHODS 3.4](docs/METHODS.md#34-low-frequencies-and-the-critical-offset)
gives its limits.

## Commands

No command overwrites an output. `--help` lists the options.

```bash
.venv/bin/python -m msrnoise.workflows.run_case configs/cases/t1_flowing_slab_1g.yaml --output-dir out/case
.venv/bin/python -m msrnoise.workflows.run_tfm configs/tfm/v5_fv_manufactured_1g.yaml --output-dir out/tfm
```

| Command | What it does | Exit codes |
|---|---|---|
| `python -m msrnoise.workflows.run_case` | finite volumes against a reference solution | 0, 1, 2 |
| `python -m msrnoise.workflows.run_noise` | noise spectra of a case | 0, 1, 2 |
| `python -m msrnoise.workflows.run_tfm` | kernels of a transient fission matrix | 0, 1, 2 |
| `python -m msrnoise.tfm` | checks exports of fission matrices | 0, 2 |
| `tools/tfm_openmc.py export` | writes the matrices of an OpenMC run | 0, 2 |
| `tools/tfm_rerun.py` | repeats the OpenMC calculations | 0, 1, 2, 3 |
| `scripts/tfm_paper_numbers.py` | compares a rerun with the printed numbers | 0, 1, 2 |
| `scripts/msre_void_model.py` | model, synthetic records, void coefficient (MSRE) | 0, 1, 2 |
| `scripts/msre_void_numbers.py` | recomputes numbers of the void-fraction paper | 0, 1, 2 |
| `scripts/salt_speed_model.py`, `salt_speed_numbers.py` | reruns the salt-speed intervals ([METHODS 9.6](docs/METHODS.md#96-rerunning-the-salt-speed-intervals)) | 0, 1, 2 |

Exit code 0 means success, 1 a failed check or comparison (outputs written),
2 invalid input, a refusal, or another error, and 3 (`tfm_rerun.py` only) that
something asked for is missing. `tfm_rerun.py evaluate` also gives 1 for a case
that msrnoise refuses, and goes on with the cases after it.

## Reactor models

`reactors/` holds OpenMC models of a TRIGA core and of the Molten-Salt Reactor
Experiment (MSRE, decks c0 to c3), and the inputs of the rerun
(`tfm_inputs/`). C. A. Gentry supplied the TRIGA and MSRE exports. The decks
differ as follows. Uranium is given as a share of all atoms of the fuel salt.

- `TRIGA-OpenMC_v0`: the TRIGA core. All TRIGA runs of the rerun use it.
- `MSRE-OpenMC_c0`: salt of 2.3275 g/cm3 with 0.245 % uranium, core at 900 K,
  no sample baskets. The rerun does not run it. Decks c1 to c3 derive from it.
- `MSRE-OpenMC_c1`: salt of 2.14647 g/cm3 with 0.337 % uranium, core at
  922 K, sample baskets. The rerun does not use it in this version.
- `MSRE-OpenMC_c2`: the salt composition and density of c0, with the geometry
  and temperatures of c1. It is the second fuel salt of the rerun.
- `MSRE-OpenMC_c3`: salt of 2.3275 g/cm3 with 0.320 % uranium, and about twice
  the zirconium of c2, with the geometry and temperatures of c1. It is the main
  MSRE deck of the rerun.

## Repeating the OpenMC calculations

This release holds the models, tallies, settings, and programs that repeat the
calculations of O. Chvala, S. Gudala, K. Clarno, and C. Gentry, "Open
born-type transient fission matrices in OpenMC: kinetics parameters, mesh
convergence, and frequency-domain noise kernels" (in preparation). The paper
is not yet published. No run outputs are attached. For the comparison, the
release includes summary values from the runs behind the paper,
`configs/tfm/expected_values.json`, and the numbers that the paper prints,
`configs/tfm/paper_numbers.json`. `tools/tfm_rerun.py` runs the steps,
`tools/tfm_openmc.py` writes the matrices, and `scripts/tfm_paper_numbers.py`
compares your results with the paper. It takes the diffusion numbers from the
module `scripts/tfm_paper_diffusion.py`, which is not a command of its own.
It judges only runs as long as ours, and the MSRE kernel values above 100 rad/s
only with exactly our 60 runs. You need the public fork
<https://github.com/ondrejch/openmc> (commit
407ddfefc) and ENDF/B-VII.1 data from <https://openmc.org/data/>: the library
under "Official Data Libraries" (`endfb71.tar.xz`, which unpacks to
`endfb-vii.1-hdf5`), not the LANL-based one
([which file](docs/METHODS.md#94-rerunning-the-matrix-paper)). The full set of
runs takes about 2,500 thread-hours, up to about two weeks on 12 threads
with the evaluation; smaller sets take hours.

After the build, first run the small example,
`.venv/bin/python tools/tfm_rerun.py example --work out/example --openmc $HOME/openmc-tfm/bin/openmc --threads 12`.
It takes about 6 minutes on 12 threads and needs the nuclear data, with
`OPENMC_CROSS_SECTIONS` set. With `--part box`, it needs none.

Then list the runs and their cost with

```bash
.venv/bin/python tools/tfm_rerun.py plan
```

and follow
[METHODS, "Rerunning the matrix paper"](docs/METHODS.md#94-rerunning-the-matrix-paper).

## Rerunning the void-fraction calculations

Two scripts repeat the calculations of O. Chvala, S. Gudala, K. Clarno, and
C. Gentry, "Helium void fraction in the Molten-Salt Reactor Experiment:
replication of the published inference" (in preparation). The paper is not yet
published. `scripts/msre_void_model.py` calculates a slab model and synthetic
records. From two OpenMC runs of yours it also gives the void coefficient, a
check of one value that the paper quotes as a sensitivity.
`scripts/msre_void_numbers.py` does the arithmetic, the refits, and the check
of the later test with 233U fuel, and writes each number of the paper beside
its recomputed value, or says which input is missing or why it is not rerun.
The values read from figures come from a checkout of the tag v0.4.1, or from
your own readings. Commands, times, and limits:
[METHODS, "Rerunning the void-fraction calculations"](docs/METHODS.md#95-rerunning-the-void-fraction-calculations).

## Rerunning the salt-speed intervals

Two scripts repeat the calculations of O. Chvala, S. Gudala, and K. Clarno,
"Coverage of salt-speed intervals inferred from bubble-induced neutron noise
in a molten salt reactor model" (in preparation). The paper is not yet
published. `scripts/salt_speed_model.py` simulates and fits the records, and
`scripts/salt_speed_numbers.py` writes each number of the paper beside yours,
or says why it is not rerun. The scripts use random numbers other than the
paper's. They need no nuclear data and no OpenMC. The quick mode takes about
20 minutes of processor time and its numbers are not judged; the full set
takes about 27 hours of processor time and up to 14 GB of memory with 16
processes. Commands, limits, and the comparison rule:
[METHODS, "Rerunning the salt-speed intervals"](docs/METHODS.md#96-rerunning-the-salt-speed-intervals).

## Tests

A short selection, in less than a minute:

```bash
.venv/bin/python -m pytest tests/test_flow_coupled.py tests/test_loop_delay.py tests/test_shooting.py tests/test_verification_1g.py -q
```

The full suite takes more than half an hour with six linear-algebra threads on
our machines:

```bash
.venv/bin/python -m pytest tests/ -q -rs
```

Without a cap it uses every core; `OPENBLAS_NUM_THREADS` and
`OMP_NUM_THREADS` limit it. Some tests are skipped, and `-rs` names the
reasons. Nearly all of them are long tests, which run only where the variable
that the reason names (`MSRNOISE_...=1`) is set. Tolerances near double-precision roundoff were verified on the
OpenBLAS Haswell and SkylakeX kernels.

## Earlier releases

The tag [v0.4.1](https://github.com/ondrejch/msrnoise/tree/v0.4.1) holds what
this release does not: the larger tools, `scripts/msre_deck_c1.py` (the MSRE
deck generator), the MSRE frequency-response scripts, the earlier and larger
void-fraction scripts, the digitized curves of both, and the long documents.
Its release page holds the run records of the void-fraction paper named above,
with their license.

This release reads the exports of `tools/tfm_openmc.py` only. Read exports
made with the 0.4.1 tools with 0.4.1.

## Citation

Cite the software with [`CITATION.cff`](CITATION.cff), which also lists the
references for third-party data and models:
<https://github.com/ondrejch/msrnoise/releases/tag/v0.6.0>.

## License

msrnoise is licensed under the Mozilla Public License 2.0 (MPL-2.0); the
verbatim text is [`LICENSE`](LICENSE). The license's Exhibit A notice reads:

> This Source Code Form is subject to the terms of the Mozilla Public
> License, v. 2.0. If a copy of the MPL was not distributed with this
> file, You can obtain one at https://mozilla.org/MPL/2.0/.

Copyright (c) 2026 Ondrej Chvala

**Scope.** The notice covers every file of this repository except the items
listed under "Not offered under MPL-2.0". Files carry no per-file license
headers; this section, beside the root `LICENSE`, is the notice location
that Exhibit A allows. `pyproject.toml` names the license
(`license = "MPL-2.0"`), so a built wheel carries it too. The logo in
`docs/logo/` is our own work and is covered by MPL-2.0 too.

**Not offered under MPL-2.0.** Values, parameters, equations, and quoted
phrases taken from third-party sources stay under their sources' terms,
wherever they appear (the knowledge base `docs/kb/` and the values
from cited work in `configs/tfm/` included). In particular:

- the IET book companion data: the notebooks' plot coordinates in
  `tests/fixtures/iet_book_nb_oracle.json`, and the equations and data
  values transcribed from the companion repository into
  `msrnoise.literature` and the IET tests and fixtures. They are used
  under the Creative Commons Attribution 4.0 license (CC BY 4.0) of the
  companion data (I. Pázsit and collaborators; see `CITATION.cff`) and
  with I. Pázsit's permission;
- quoted output of other programs in tests, such as OpenMC's version
  banner, which keeps OpenMC's copyright notice;
- the transcription of printed numbers in `configs/void/msre_printed.yaml`
  and the independent copy `tests/fixtures/msre_void_printed_independent.yaml`:
  strings read from tables, equations, and figure legends of D. N. Fry,
  R. C. Kryter, and J. C. Robinson, ORNL-TM-2315 (1968), and J. C. Robinson
  and D. N. Fry, ORNL-TM-2318 (1969), with short quoted phrases of the
  file's `printed` entries. The numbers are transcribed from publicly
  released U.S. AEC/ORNL technical reports (available from OSTI, IDs 4821875
  and 4795777), with report, page, and table locators in the files. Neither
  file is offered under MPL-2.0; no PDF, page image, or figure is included;
- the loop-pressure transcription `configs/void/msre_loop_pressures.yaml`:
  pressures, heights, densities, and temperatures printed in the publicly
  released U.S. AEC/ORNL report ORNL-TM-728 (and one sentence of
  ORNL-TM-2318, p. 8, on the ratio of temperature to pressure), each with its
  page and locator in the file. The file is not offered under MPL-2.0;
- the values from cited work in `configs/void/msre_slab.yaml`,
  `configs/void/paper_numbers.json`, and `scripts/msre_void_numbers.py`, with
  their sources named in the files.
  Among them are the table of seven measured moduli of J. C. Robinson and
  D. N. Fry, Nucl. Sci. Eng. 42, 397 (1970), Table I; parameters printed by
  T. W. Kerlin and coauthors, Nucl. Technol. 10 (1971) 103-132; numbers
  printed in the ORNL reports named in the files; values that we read from
  figures of ORNL-TM-2318 for the paper; and delayed-neutron data
  of ENDF/B-VII.1 and of ORNL-4233. The terms of the journals (American
  Nuclear Society) and of the evaluated library were not checked. These values
  are not offered under MPL-2.0;
- the decay-heat families `configs/feedback/decay_heat_u235.yaml` and
  `configs/feedback/decay_heat_u233.yaml`: numbers computed from the
  ENDF/B-VII.1 thermal PWR depletion chain (decay constants, decay
  energies, and independent fission yields at 0.0253 eV, listed at
  https://openmc.org/data/) and the fission energy release in the
  ENDF/B-VII.1 neutron data files of U-235 and U-233. Each file pins both
  inputs by sha256. They stay under the terms of the evaluated library and
  of the distribution that supplied it, which were not checked, so neither
  file is offered under MPL-2.0 until they are confirmed.

The repository code that processes these items is covered by MPL-2.0.

**Reactor decks.** The decks `reactors/TRIGA-OpenMC_v0/` and the MSRE decks
`reactors/MSRE-OpenMC_c0/`, `reactors/MSRE-OpenMC_c1/`,
`reactors/MSRE-OpenMC_c2/`, and `reactors/MSRE-OpenMC_c3/` are offered under
MPL-2.0. Decks c1 to c3 are derived from c0 (generated by
`scripts/msre_deck_c1.py` of release 0.4.1). The providers permit the release: C. A. Gentry
supplied the TRIGA and MSRE exports, and K. T. Clarno, a CoreForge
co-author, confirmed it. The decks were generated with CoreForge
(https://github.com/UT-Computational-NE/coreforge, BSD-3-Clause, Copyright
(c) 2024, UT Computational NE); the TRIGA deck also with progression-problems
(https://github.com/UT-Computational-NE/progression-problems, BSD-3-Clause,
Copyright (c) 2025, UT Computational NE), which has no MSRE content. Their
BSD-3 notices are retained beside the decks, in `reactors/LICENSE-coreforge`
and `reactors/LICENSE-progression-problems`. Cite CoreForge as C. A. Gentry,
N. P. Luciano, and K. T. Clarno, "CoreForge: A Python Library for Reactor
Model Construction," Trans. Am. Nucl. Soc. 132(1), 1016 (2025), with the
repository above. For the MSRE decks credit CoreForge only: the scaling of
the c0 fuel-salt uranium by 1.55, which makes the model critical, is the
author's, not a CoreForge recipe. Whether the per-position `fuel_<digits>`
materials of the TRIGA deck come from a third BSD-3 package,
`UT-Computational-NE/ut-triga-fuel-loader`, is an open provenance question;
no notice for it is retained.

**OpenMC.** The tally work for transient fission matrices lives in a separate
fork of OpenMC and in upstream pull requests, under OpenMC's MIT license. This
repository vendors no OpenMC code, and the package does not import `openmc`.
`tools/tfm_rerun.py` runs the OpenMC executable; some of its steps and
`scripts/tfm_paper_diffusion.py` import OpenMC's Python package.

## Acknowledgments

The author thanks Imre Pázsit for the IET book companion data and for his
permission to use it, and the CoreForge authors for the TRIGA and MSRE
model exports.

This work is funded by the Texas Nuclear Digital Twin Program, supported by
the State of Texas. AI tools assisted the development of this software.

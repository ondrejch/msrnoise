![msrnoise: molten salt reactor with two neutron detectors](docs/logo/msrnoise-banner.svg)

# msrnoise

msrnoise is a Python package of verified frequency-domain neutron-noise
solvers for flowing-fuel reactors, with the scripts and tools that
reproduce two papers (below). Its solvers are finite-volume discretizations
of the noise equations of a reactor with fuel that carries its delayed-neutron
precursors; each is checked against an analytical or matrix-exponential
reference, or against a manufactured solution. This is release 0.4.1.

The harmonic convention is exp(+i omega t) throughout. A noise operator
uses prompt-only fission, (1 - beta) nu_sigma_f; the delayed part is
carried by the precursor coupling.

## What is in this release

1. `src/msrnoise/`: the package. Flowing-fuel reference solvers
   (`flowing`, `analytical`, `operators`, `perturbations`), the
   frequency-domain noise simulation (`noise_sim`, `noise_field`,
   `spectra`, `synthesis`, `modal`, `fv2d`), the transient fission-matrix
   (TFM) kernel tools (`msrnoise.tfm`), temperature feedback
   (`feedback`, `at_power`, `decay_heat`, and density and void feedback in
   `density_void`), and the void-noise model (`void_noise`). Case schemas are in `src/msrnoise/schemas/`.
2. `configs/`: case, noise, TFM, feedback, void, material, and geometry
   definitions.
3. `scripts/` and `tools/`: the commands listed below.
4. `reactors/`: OpenMC model decks of a TRIGA core and of the Molten-Salt
   Reactor Experiment (MSRE), with their notices (see "License").
5. `docs/`: the manuals of the shipped parts (`CONVENTIONS.md`,
   `VOID_NOISE.md`, `FEEDBACK.md`, `AT_POWER.md`, `TIME_DOMAIN.md`,
   `TRIGA_OPENMC_TFM.md`, `MSRE_OPENMC_TFM.md`,
   `TFM_NORMALIZATION_ORIENTATION.md`, and `DIFFUSION_SURROGATE.md`) and
   `docs/kb/sources/`, the source cards that the code, the configurations, or
   these manuals name. The manuals also refer to some development pages that
   are not in the release.
6. `tests/`: the tests of the shipped parts.
7. `docs/logo/`: the msrnoise logo (banner, badge, and icon), our own work.

The documents cite commit identifiers and run-record paths from the
development history of msrnoise. That history is not public: those
identifiers do not resolve in this repository, and the release commit
does not contain them.

## Install

msrnoise needs Python 3.12 or later. The versions of the dependencies that
the release was verified with are pinned in `constraints.txt`; install with
that file as a constraint set:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -e '.[test]' -c constraints.txt
```

The `test` extra installs pytest and mpmath; `constraints.txt` pins it and the
core dependencies. The optional extras `io` (h5py and xarray) and `docs`
(reportlab and matplotlib) are not pinned. h5py serves
`python -m msrnoise.tfm --compare-h5` and the HDF5 readers; nothing in this
release imports xarray. The extras `coverage` and `ml` serve development parts
that are not in the release. The OpenMC tools
(`tools/`) import `openmc` and run its executable; the package itself never
imports `openmc`. OpenMC and its cross-section library are not installed by
msrnoise.

## Commands

Every command writes to a fresh directory, given by `--output-dir`, or by
`--out-dir` or `--out` in some tools (see `--help`); outputs are never
overwritten. Run `--help` on each for its options and exit codes.

- Case workflows (four cases in `configs/cases/`):
  `.venv/bin/python -m msrnoise.workflows.run_case configs/cases/t1_flowing_slab_1g.yaml --output-dir out/case`
  Exit 0 pass, 1 verification failure with all outputs written, 2 invalid
  input or any other error.
- TFM kernel cases, including the two manufactured cases that need no
  transport run:
  `.venv/bin/python -m msrnoise.workflows.run_tfm configs/tfm/v5_fv_manufactured_1g.yaml --output-dir out/v5`
  and `configs/tfm/v9_fv_manufactured_flow_1g.yaml`. Replica chunks:
  `--chunk i/N` and `--merge DIR...`.
- Noise spectra:
  `.venv/bin/python -m msrnoise.workflows.run_noise configs/noise/flowing_slab_1g_windows.yaml --output-dir out/noise`
- Checks of TFM exports:
  `.venv/bin/python -m msrnoise.tfm EXPORT... --output-dir out/check`
  (exit 0, or 2 on any refusal).
- MSRE void-fraction and frequency-response scripts (`scripts/`):
  `msre_void_replication.py` (subcommands `arithmetic`, `refit`, `model`,
  `summary`, `closed-loop`, `closed-loop-summary`), `msre_void_pressure.py`, `msre_void_digitize.py`,
  `msre_digitize.py`, `msre_feedback_compare.py`, `msre_feedback_plant.py`,
  `msre_feedback_physics.py`, and `msre_feedback_residence.py`.
- Transient-fission-matrix and surrogate tools (`tools/`): `tfm_a.py`,
  `tfm_b.py`, `tfm_b_p3.py`, `tfm_c.py`, `tfm_c_attribution.py`,
  `tfm_msre.py`, `tfm_provenance.py`
  (shared helpers), `mgxs_surrogate.py`, `surrogate_tfm.py`, and
  `surrogate_xz.py`; and `scripts/msre_deck_c1.py`, which generates the MSRE
  decks. The tools that run OpenMC need an OpenMC build with the TFM tallies
  and its cross-section library; `docs/TRIGA_OPENMC_TFM.md` and
  `docs/MSRE_OPENMC_TFM.md` describe the runs and the exports.

## Papers

The software supports two papers. Both are in preparation; cite the
software release as in `CITATION.cff` and the papers by title once they
appear.

- O. Chvala, S. Gudala, K. Clarno, and C. Gentry, "Helium void
  fraction in the Molten-Salt Reactor Experiment: replication of the
  published inference". Scripts: `scripts/msre_void_replication.py`,
  `msre_void_pressure.py`, `msre_void_digitize.py`, and the
  `msre_feedback_*.py` scripts. Manual: `docs/VOID_NOISE.md`,
  `docs/FEEDBACK.md`, `docs/AT_POWER.md`. The run records that the paper
  cites are files of the GitHub release ("Run records"); the
  scripts read them to reproduce the paper's readings.
- O. Chvala, S. Gudala, K. Clarno, and C. Gentry, "Open born-type
  transient fission matrices in OpenMC: kinetics parameters, mesh
  convergence, and frequency-domain noise kernels". Tools: `tools/tfm_*.py`
  and the surrogate tools. Manual: `docs/TRIGA_OPENMC_TFM.md`,
  `docs/MSRE_OPENMC_TFM.md`, `docs/TFM_NORMALIZATION_ORIENTATION.md`,
  `docs/DIFFUSION_SURROGATE.md`. The OpenMC runs behind the paper are not
  part of this release.

## Run records

The release page
<https://github.com/ondrejch/msrnoise/releases/tag/v0.4.1> carries the run
records that the void-fraction paper cites: one uncompressed tar per record,
the lists
`ARCHIVES.sha256`, `SHA256SUMS`, and `MD5SUMS`, `MANIFEST.json`, and a
`README.md` with the contents of each tar, the licenses, and the commands that
reproduce the readings. Download the files into a directory of their own, for
example `records/`, at the root of a checkout of this release:

```bash
gh release download v0.4.1 --repo github.com/ondrejch/msrnoise --dir records
(cd records && sha256sum -c ARCHIVES.sha256)
mkdir -p 00runs && for t in records/*.tar; do tar -xf "$t" -C 00runs; done
```

The record files are offered under the Creative Commons Attribution 4.0
International license (CC BY 4.0), except for third-party values inside them,
as their `README.md` states.

## Tests

```bash
.venv/bin/python -m pytest tests/ -q
```

The suite takes every core by default. To cap the linear-algebra threads at
six, as the verification runs did, set `OPENBLAS_NUM_THREADS`,
`OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `NUMEXPR_NUM_THREADS`,
`VECLIB_MAXIMUM_THREADS`, and `BLIS_NUM_THREADS` to 6. Some checks sit near
double-precision roundoff; the shipped tolerances were verified on two
OpenBLAS kernels (Haswell and SkylakeX).

### Continuous integration

GitHub runs the tests on its own machines (`ubuntu-24.04`, Python 3.12) on a
push to `main` or to a `check/` branch, on a pull request, and by hand. The
workflow, `.github/workflows/ci.yml`, has three parts:

1. `fast`: the shorter test modules.
2. `full`: the other modules, in seven jobs; not run on pull requests.
3. `cases`: the four `run_case` cases, the two manufactured TFM cases, one
   noise case, and a built wheel installed into an empty environment, from
   which every module is imported.

The first two together hold every test module of this repository. Some tests
are skipped, and each log names the reasons at its end: most need stored run
records, `h5py`, OpenMC, private source PDFs, or opt-in variables that the
machines do not have.

To run the tests with the settings of the workflow, which put OpenBLAS and
NumPy on their AVX2 code on any processor (without `OPENBLAS_L2_SIZE`, that
code of OpenBLAS 0.3.34 crashes on AMD processors with AVX-512):

```bash
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export NUMEXPR_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 BLIS_NUM_THREADS=4
export OPENBLAS_CORETYPE=Haswell OPENBLAS_L2_SIZE=512
export NPY_DISABLE_CPU_FEATURES="X86_V4 AVX512_ICL AVX512_SPR"
.venv/bin/python -m pytest tests/ -q -rfEs
```

## Citation

`CITATION.cff` holds the citation of this software (GitHub shows it under
"Cite this repository") and the references for the third-party data and
decks named below.

- Software, msrnoise v0.4.1:
  <https://github.com/ondrejch/msrnoise/releases/tag/v0.4.1>.
- Data, the run records that the void-fraction paper cites: files of the same
  release ("Run records").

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
wherever they appear (the knowledge-base cards in `docs/kb/` included). In
particular:

- the IET book companion data: the notebooks' plot coordinates in
  `tests/fixtures/iet_book_nb_oracle.json`, and the equations and data
  values transcribed from the companion repository into
  `msrnoise.literature` and the IET tests and fixtures. They are used
  under the Creative Commons Attribution 4.0 license (CC BY 4.0) of the
  companion data (I. Pázsit and collaborators; see `CITATION.cff`) and
  with I. Pázsit's permission;
- quoted output of other programs in tests, such as OpenMC's version
  banner, which keeps OpenMC's copyright notice;
- the digitized MSRE frequency-response data in
  `configs/feedback/msre_digitized/`: values read from figures and tables of
  T. W. Kerlin, S. J. Ball, and R. C. Steffy, Nucl. Technol. 10 (1971)
  118-132; T. W. Kerlin, S. J. Ball, R. C. Steffy, and M. R. Buckner,
  Nucl. Technol. 10 (1971) 103-117; and R. C. Steffy, ORNL-TM-2823
  (1970), Tables III-V, with short quoted phrases of the files. They stay
  under their sources' terms: the two journal papers appeared in Nuclear
  Technology (American Nuclear Society; the publisher's terms were not
  checked) and the ORNL report was prepared for the U.S. Atomic Energy
  Commission. Each file cites its public archive copy by URL and sha256; the
  copies are not distributed. The terms were not confirmed, so none of these
  files is offered under MPL-2.0 until they are;
- the MSRE plant parameters in `configs/feedback/msre_plant.yaml`: numbers
  and short quoted row, column, and figure labels transcribed from S. J.
  Ball and T. W. Kerlin, ORNL-TM-1070 (1965), with Kerlin et al. (Nucl.
  Technol. 10 (1971) 118-132) for the delays, and the values of ORNL-TM-2571
  (1969) and ORNL-TM-1647 (1966) recorded as also printed, with report and
  page locators. The reports were prepared for the U.S. Atomic Energy
  Commission; the publisher's terms of the journal paper were not checked.
  Five fields are derived by the printed definitions of ORNL-TM-1070 and say
  so. The terms were not confirmed, so the file is not offered under
  MPL-2.0 until they are;
- the transcription of printed numbers in `configs/void/msre_printed.yaml`
  and the independent copy `tests/fixtures/msre_void_printed_independent.yaml`:
  strings read from tables, equations, and figure legends of D. N. Fry,
  R. C. Kryter, and J. C. Robinson, ORNL-TM-2315 (1968), and J. C. Robinson
  and D. N. Fry, ORNL-TM-2318 (1969), with short quoted phrases of the
  file's `printed` entries. The numbers are transcribed from publicly
  released U.S. AEC/ORNL technical reports (available from OSTI, IDs 4821875
  and 4795777), with report, page, and table locators in the files. Neither
  file is offered under MPL-2.0; no PDF, page image, or figure is included;
- the digitized values of the MSRE void-fraction reports in
  `configs/void/msre_digitized/`: coordinates and values read from figures
  of the same two reports, with short quoted phrases of the files'
  `wording` entries and the report, page, and figure locators. The files are
  not offered under MPL-2.0; no PDF, page image, or figure is included;
- the model configuration `configs/void/msre_void_model.yaml`: its stand-in
  void coefficient (0.18 per unit void fraction) and the reference void
  fraction are numbers quoted from the same reports (ORNL-TM-2315, p. 4,
  quoting ORNL-TM-1796; ORNL-TM-2318, p. 40), with source and page in the
  file. The file is not offered under MPL-2.0;
- the closed-loop configuration `configs/void/msre_void_closed_loop.yaml`:
  the sawtooth amplitude and frequency, the analog bandwidth, the quoted
  signal-to-noise ratio, and the truth void fraction are numbers quoted or
  taken from ORNL-TM-2318 (pp. 22, 27, 39, and 42); the file refers to the
  reference void fraction by its item identifier in
  `configs/void/msre_printed.yaml`. The file is not offered under
  MPL-2.0;
- the loop-pressure transcription `configs/void/msre_loop_pressures.yaml`:
  pressures, heights, densities, and temperatures printed in the publicly
  released U.S. AEC/ORNL report ORNL-TM-728 (and the `T0/P0` sentence of
  ORNL-TM-2318, p. 8), each with its page and locator in the file. The file
  is not offered under MPL-2.0, nor is its independent copy
  `tests/fixtures/msre_loop_pressures_independent.yaml`; no PDF, page image,
  or figure is included;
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
`scripts/msre_deck_c1.py`). The providers permit the release: C. A. Gentry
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

**OpenMC.** The TFM tally work for OpenMC lives in a separate fork of
OpenMC and in upstream pull requests, under OpenMC's MIT license. This
repository vendors no OpenMC code, and the package does not import `openmc`;
the tools in `tools/` import its Python package and run its executable at run
time.

## Acknowledgments

The author thanks Imre Pázsit for the IET book companion data and for his
permission to use it, and the CoreForge authors for the TRIGA and MSRE
model exports.

This work is funded by the Texas Nuclear Digital Twin Program, supported by
the State of Texas.

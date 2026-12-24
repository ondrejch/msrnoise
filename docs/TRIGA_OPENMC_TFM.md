# TRIGA-OpenMC_v0 and the TFM path

Date: 2026-10-01; revised 2026-10-02 (OpenMC develop baseline, fork
workflow, P1 tag semantics, IFP correction, TFM-B P2 and P3 status, P3 tool
provenance resolution, owner gate redefinitions, methodology alignment with
Laureau/CNRS); TFM-C P1, P2a, P2b, P3 and P6a status added 2026-10-03;
TFM-C P4 and P5 status added 2026-10-04 (P5 corrects the TFM-B P2
kernel-form reading and the reference status of the raw binned kernel);
TFM-C P6b status (the V7/V8 gates) added 2026-10-05.
Read with
`IMPLEMENTATION_PLAN_REVISED.md` and `REVIEW.md` section 7.
This note records how `reactors/TRIGA-OpenMC_v0/` enters the plan as the shared
reference model for the independent TFM comparison (WP5).

## What the artifact is

- Full 3-D TRIGA geometry in OpenMC CSG: ~3880 cells, core lattice with
  per-element fuel materials (`fuel_*`, 183 materials total), ZrH thermal
  scattering (`c_H_in_ZrH`, `c_Zr_in_ZrH`), graphite reflector, control-rod
  absorber regions, beam ports.
- `settings.xml`: eigenvalue run mode, 10k particles, 150 batches (50
  inactive), fissionable-constrained box source, temperature interpolation.
- Versioned as `_v0`: the agreed starting point, not a frozen benchmark.
  Perturbation states (rod positions, temperatures) derive from it explicitly.

## Role in the plan

Primary: **WP5 (independent TFM comparison, Mascolino/Mines; interface Q1,
reference Q7, comparison Q8).** This is the "simple independently constructed
case" WP5 requires, made concrete. OpenMC is one of the two sanctioned TFM
precompute routes (BLUEPRINT T4: Laureau 2024 correlated-sampling/TFM in
OpenMC), so the same input deck can produce the fission matrix and its time
information without a second geometry transcription.

Secondary:

- **WP2** acceptance asks for "a simple common geometry" reproducing complex
  response through two independent routes. A reduced (e.g. 2-D slice or
  reflected single-assembly) derivative of this model is the candidate common
  geometry for MPACT-vs-OpenMC static checks before any TFM comparison.
- **WP3** anchors the measured-data workflow: the modeled detector locations
  must correspond to the instrumented channels of the UT TRIGA digital-shadow
  stream so TFM/MPACT kernels can be compared against characterized PSD/CSD.
- **WP0** contracts: this deck is where cross-section provenance, physical
  beta vs adjoint-weighted kinetics parameters, normalization (production vs
  thermal power), and material-unit conventions get recorded first, because
  it is the first shared model across institutions.

## What it does not do

- It is solid-fuel, zero-flow. It exercises none of the WP1 flowing-fuel
  static/dynamic work and does not relax the `u != 0` schema guard.
- TRIGA results remain labeled workflow verification with solid-fuel
  applicability limits (WP3 acceptance); agreement here says nothing about
  flowing-salt fidelity or MSR void/recirculation classes.
- The TFM built from it keeps WP5's bounded role: independent verification
  and a fast surrogate for sweeps, never the primary workflow.

## Work items to make it usable for TFM (WP5 interface, Q1)

1. Record provenance: OpenMC version, cross-section library and evaluation,
   deck origin/authorship, and the authority to distribute it (WP0, WP7).
   Status (2026-11-20, card TASK-20261120-02 findings): the deck was
   generated with CoreForge (github.com/UT-Computational-NE/coreforge,
   BSD-3-Clause, Copyright (c) 2024, UT Computational NE) and
   progression-problems (BSD-3-Clause, Copyright (c) 2025, UT
   Computational NE); the BSD-3 notices are retained
   (`reactors/LICENSE-coreforge`, `reactors/LICENSE-progression-problems`).
   Cole Gentry supplied the deck at the owner's request (owner,
   2026-11-21). Update 2026-11-27: Kevin Clarno (a CoreForge co-author)
   confirmed the release and the owner moved the deck into the MPL-2.0
   grant, keeping the BSD-3 notices (README, "License", "Reactor decks").
   Cite CoreForge as C. A. Gentry, N. P. Luciano, and K. T. Clarno,
   "CoreForge: A Python Library for Reactor Model Construction," Trans.
   Am. Nucl. Soc. 132(1), 1016 (2025), with the repository. The
   generator revision and the export's authorship remain unconfirmed.
   The deck holds no version
   stamp; its record is `docs/decks/TRIGA-OpenMC_v0.md`.
2. Agree the fission-matrix discretization with Mines: spatial mesh (and its
   relation to the msrnoise FV mesh for conservative mapping), energy group
   structure, and tally estimator.
3. Specify time information beyond the static fission matrix: prompt and
   delayed neutron time distributions or moments, precursor family data
   (beta_i, lambda_i), and how precursor transport is represented in the TFM
   variant Mines will deliver (REVIEW 7.3 — a static fission matrix alone
   does not define arbitrary-frequency kinetics).
4. Fix matrix orientation, phase/CSD convention, and complex-arithmetic
   conventions in writing before the first exchange (WP0 conventions, WP5
   "matrix orientation").
5. Define the common perturbation set on this deck: rod-worth steps, uniform
   and localized temperature (density + spectral via the existing per-element
   fuel materials), and ex-core detector response functions, each with
   amplitude-halving checks for linearity (WP2/WP5 acceptance).
6. Quantify Monte Carlo statistical uncertainty on every exchanged fission
   matrix element and detector kernel; comparisons report complex error with
   uncertainty, not pass/fail overlays (WP5 acceptance).
7. Audit shared data: if MPACT cross sections or mg structures are derived
   from this same OpenMC model, record the mapping correlation so the
   "independent" comparison is not silently common-cause (WP5).

## TFM implementation in our OpenMC clone (2026-10-01 decision)

No public TFM branch of OpenMC exists: the Laureau/CNRS implementation is
unreleased, and the Mines implementation is in progress (our WP5 partner).
Note: the related OpenMC collision-tracking / event-tracking noise capability
(Saliba et al., this paper; upstream PR #3417, released in OpenMC 0.15.3 as
collision tracking, a.k.a. RETINA) is already present in the stock 0.15.3
binary, whereas a TFM tally per Laureau remains unreleased upstream; TFM-A/B
scoping should account for this.
Decision: implement the TFM tally capability ourselves in the local clone at
`~/git/openmc` (upstream `openmc-dev/openmc`). Keep it a
verification/surrogate tool per WP5's bounded role.

Governance:

- Work happens on branch `tfm-tallies` in `~/git/openmc`, created on
  2026-10-01 at openmc-dev `develop` `3cded0fbe` so changes can go upstream
  as PRs without backporting. Fork workflow since TFM-B P1: `origin` =
  `https://github.com/ondrejch/openmc` (owner fork, PR source), `upstream` =
  `https://github.com/openmc-dev/openmc` (rebase source). Rebase on
  `upstream/develop` regularly (`git fetch upstream && git rebase
  upstream/develop`); the branch's tracking ref is `origin/develop`, the
  fork, so a bare `git pull --rebase` does not follow upstream. Record the
  branch commit sha in every generated matrix artifact (WP0/WP7 provenance).
- develop has no git submodules (no `.gitmodules`; OpenMC's CMake no longer
  vendors dependencies as submodules). The baseline build finds the system
  `fmt` and `pugixml` packages through CMake; `-DOPENMC_FORCE_FETCHCONTENT=ON`
  fetches dependencies instead.
- Design for upstreamability: new tally scores/filters only, no physics
  changes, so each piece can be proposed to openmc-dev as a PR and exchanged
  with Mines rather than forked permanently.
- Coordinate with Mines (WP5 interface): exchange matrices and conventions,
  not divergent code; their independent build remains the comparison partner.
- Baseline: the OpenMC **develop** branch (owner, 2026-10-01). The baseline
  binary is the develop build installed at `~/git/noisedt-sim/openmc/`
  (`bin/openmc`, gitignored install prefix), built from `~/git/openmc`
  `tfm-tallies` (base `3cded0fbe` plus the TFM-B commits). `openmc` on `PATH`
  is the stock `/usr/local/bin/openmc` 0.15.3 (commit `27e38e894`), so invoke
  the develop binary by its full path. Each TFM-B phase is regression-checked
  against the clean develop base (`3cded0fbe`) build, whose reference
  statepoint is `00runs/tfm_b_p1/2026-10-01/clean_base/statepoint.150.h5`.
  Stock 0.15.3 is a smoke comparator only. The 2026-10-01 TFM-A tallies were
  scored with it (a smoke artifact); TFM-A was regenerated on the develop
  build on 2026-10-02 (`00runs/tfm_a/2026-10-02-develop/`, anchors in
  `docs/TFM_NORMALIZATION_ORIENTATION.md` section 9). The ~1419 pcm k_eff
  offset of stock 0.15.3 from develop (below) is recorded and not
  investigated (owner decision). The P7c TFM build is a second prefix,
  `~/git/noisedt-sim/openmc-p7b/`, from branch `tfm-tallies-p7b`
  ("OpenMC fork build `tfm-tallies-p7b` (TFM-C P7b2, 2026-10-08)"
  below); the P3 prefix above stays unchanged.
- Build provenance: the commit hash printed by `openmc -v` is written into
  `version.h` when CMake configures the build tree, so CMake must be re-run
  after each clone commit before building and installing. The TFM-B P1 build
  was not reconfigured: it contained the tagging commit `4d9c5a96c` but
  printed the base commit `3cded0fbe` (in `openmc -v` and in every P1 run
  log). Runs therefore record the clone sha separately from `openmc -v`:
  `tools/tfm_a.py` records the clone HEAD and its tracked-file dirty flag
  (`openmc_clone_at_run` in `tfm_a_run_info.json`, `openmc_clone_at_export`
  in the export manifest) next to the printed commit hash and the sha256 of
  the executable and of the `libopenmc.so` it loads. The TFM-B P2 build
  was reconfigured: it prints `0.16.1-dev52`, commit `7fccc8a50`, equal to
  the clone HEAD at run and export time (`openmc_run_binary` and
  `openmc_clone_at_run` in the P2 export manifests); `tools/tfm_b.py`
  records the same fields.

Phases:

- **TFM-A — stock tallies, no source changes (Q1-Q2).** `MeshBornFilter` x
  `MeshFilter` on the TRIGA deck with `nu-fission`, `prompt-nu-fission`,
  `delayed-nu-fission` + `DelayedGroupFilter` (family-resolved), and
  `absorption` scores. Deliverables: `tools/tfm_a.py` (`generate`:
  `tallies.xml` + mesh spec; `run`: OpenMC run with provenance; `export`:
  statepoint -> matrix HDF5/npz + manifest) and the normalization/orientation
  spec `docs/TFM_NORMALIZATION_ORIENTATION.md` (WP5 work items 2-4). TFM-A
  time information is a single scalar, the unweighted, mesh-restricted ell/k
  from inverse-velocity and nu-fission sums (`generation_time_unweighted_s`).
  It is documented as such: it is not Lambda_eff and not a bound on it, and
  the TFM-B time-moment scores supersede it.
- **TFM-B — source modifications (Q3-Q4, gate: TFM-A validated).** True TFM
  tallies per Laureau 2015/2024, implemented on `tfm-tallies` (develop-based):
  tag banked fission sites with (birth mesh bin, prompt/delayed type, birth
  time) (P1 adds the birth-mesh-bin tag; type and time are stock source-bank
  fields, see the status below); new scores for fission-to-fission time
  first/second moments t and t^2 (P2: realized as the `LifetimeMomentFilter`
  tally filter, see "TFM-B P2 status"); per-family delayed emission matrices if
  the stock DelayedGroupFilter
  proves insufficient; absorption matrices for interpolation models. Split
  into independently reviewable PR-sized commits (site tagging, time-moment
  scores, family matrices). Verification: physics neutrality of each phase
  against the clean develop base (`3cded0fbe`) build (final `source_bank`
  byte-identical; k_eff, IFP beta_eff and Lambda_eff equal to within
  floating-point reduction order); the P2 moment-route Lambda against IFP
  Lambda_eff on the develop-based build; the time matrix against both an
  OpenMC fixed-source time-dependent check and a point-kinetics TRIGA rod
  transient (owner decision, TASK-20261001-02).
- **TFM-C — msrnoise integration (Q5-Q8, WP5).** `msrnoise.tfm` module:
  matrix HDF5 reader, TFM kinetics solver, frequency-domain kernel extraction
  K(omega), comparison against the deterministic route and, later, Mines'
  independent matrices — with complex error and Monte Carlo uncertainty, per
  WP5 acceptance. P1 (validated readers), P2a (kinetics operator,
  element kernels and the frequency-domain solver with the source mode),
  P2b (modes, detectors and the state-space realization), P3 (manufactured
  TFM and the `run_tfm` case workflow), P4 (replica statistics, uncertainty
  and comparison), P5 (the TRIGA K(omega) cases from the TFM-B P3 exports)
  and P6a (the OpenMC multigroup campaign tooling and runs) are
  implemented; see "TFM-C status" below.

Dependencies: WP0 conventions (orientation, units, normalization) must be
agreed before TFM-A exports are frozen; the TRIGA mesh/tally binning must
respect the WP3 detector-channel mapping.

### OpenMC secondary clock (TFM-C P7b1, 2026-10-06)

The lifetime clock `p.lifetime()` is the `tau` of `LifetimeMomentFilter`,
and IFP stores it with each fission site for Lambda_eff. Upstream
`develop` (`3cded0fbe`) resets it in `Particle::from_source` for every
site, while it restores `time()` from the site, and so does every
`tfm-tallies` build so far, the P3 build `1f95c65b9` included. Two kinds
of neutron therefore restart the clock but not the time:

- the `yield - 1` identical copies of an (n,xn) reaction with an integral
  yield (`create_secondary`);
- weight-window split neutrons (`split`).

A non-integral (n,xn) yield multiplies the weight instead and keeps the
clock, so the two representations of one reaction disagree. The restart
notes in "TFM-B P2 status" and "TFM-B P3 status" (the "clone
limitation") describe this convention. They stay true for every run on
those builds.

**Effect on the TFM moments.**

- In a fixed-source run with t = 0 sources and no fission-born neutrons,
  tau equals t for every neutron except these two kinds, whose tau is
  shorter. Their production can put an element's moments M1 and M2 below
  the lower bounds set by the element's own time histogram A.
- P7 (`00runs/tfm_c/2026-10-06/p7-r1/`, "P7" under "TFM-C status") had
  2.5998e-4 and 2.5936e-4 (n,xn) secondaries per source neutron (seeds
  701 and 702).
  - The P1 check refuses both R1 kernels on `kernel_containment`. The
    worst violation is 0.176 (701) and 0.578 (702), against the 1e-10
    limit.
  - The violations sit in 1 element (701, production share 6.5e-11) and
    5 elements (702, shares 1.9e-11 to 2.1e-10). Each element was filled
    in one batch only (relative standard error 1.0), consistent with a
    single history.
  - Both mesh A kernels pass.
- In eigenvalue mode the same convention biases the tau moments of order
  one and higher, and the IFP Lambda_eff, low. P7b4 measures its effect
  on the P3 eigenvalue moments.

**The fix** (owner decision, 2026-10-06).

- **Physics.** An (n,xn) copy or a split neutron continues its parent's
  generation.
  - MCNP's KOPTS kinetics treats n,2n reactions and splitting as
    branches within the original generation (section 2). It scores the
    Lambda numerator by track length over that generation's tracks
    (B. C. Kiedrowski, "Theory, Interface, Verification, Validation, and
    Performance of the Adjoint-Weighted Point Reactor Kinetics Parameter
    Calculations in MCNP", LA-UR-10-01700, Eqs. (1) and (8)).
  - A clock estimator matches that numerator only if the clock is
    inherited.
- **Code.** `~/git/openmc` branch `pr/secondary-lifetime-inheritance`.
  The worktree is `~/git/openmc/build-prwt/secondary-lifetime`; there
  are build dirs only, and nothing is installed. The branch first held
  two commits on `3cded0fbe`: `fe28b9eba` (fix) and `04e579def` (tests,
  test author). It is now rebased on upstream `develop` `4e699689a`
  (see "Status" below):
  - `e0a979268`: the fix, with the r1 nits (the parent-type guard and
    the bias wording of the test);
  - `ac6224310`: the tests (`test_secondary_bank.cpp`, 2-rank CTest);
  - `db4f4a4b7`: the delayed group of split and (n,xn) neutrons (the
    addendum below);
  - `21fca90ba`: the test author's addendum tests (a Catch2 case in
    `test_secondary_bank.cpp` and `test_secondary_delayed_group.py`).
    They fail on `ac6224310` and pass on the fix in history, `--event`,
    `--mpi` and `--mpi --event` modes, and every one of the 20 mutants
    in `00runs/tmp/TASK-20261002-02/P7b1/test-author/2/mut/matrix.txt`
    is killed;
  - `508dbcf56` (owner decision, tip): a comment only. The `lifetime`
    comment in `particle_data.h` gives the unit, "[s]". The header
    without comments is unchanged, so the build is the same.

  The owner may squash them. The code:
  - `SourceSite::lifetime` (default 0) is set by `split` for neutrons
    and by `create_secondary` when a neutron banks a neutron, and
    `from_source` restores it.
  - Fission sites (eigenvalue and fixed source), external source sites,
    every non-neutron site and a neutron banked by another particle
    start at 0.
  - The MPI datatype (now 16 fields) and `openmc.lib`'s `_SourceSite`
    gain the field, and `SourceSite` grows from 136 to 144 bytes. File
    formats and the IFP code are unchanged.
- **Upstream evidence** (P7b1 implementer, on `3cded0fbe`, before the
  rebase; `00runs/tmp/TASK-20261002-02/P7b1/implementer/1/evidence.json`).
  The same seeds after the rebase give the same k and Lambda to about
  1e-13 relative (card execution record, 2026-10-07).
  - With weight-window splitting, the IFP Lambda was 13.4% low (Welch
    t = -104, 5 seeds per arm, ENDF/B-VII.1). With the fix the ratio is
    1.0041 (t = 3.19, critical value 3.46).
  - A paired U-235/Be-9 model gains Delta Lambda/Lambda = +3.23e-3.
  - The `ifp-time-numerator` references of `ifp/total` and
    `ifp/groupwise` rise by 1.33e-4 (NNDC data), and nothing else in
    them changes.
  - k, `ifp-denominator`, `ifp-beta-numerator` and the source bank are
    unchanged in every paired run.
- **Status** (2026-10-07). The branch is an upstream PR branch and is
  not pushed.
  - The rebase onto `4e699689a` is done. Of the 8 newer commits, only
    #4159 touches the random-number path, and it keeps the random walk
    (above). The regenerated `ifp` references are unchanged by the
    rebase.
  - The reruns pass on `db4f4a4b7` (P7b1 implementer, attempt 3,
    `00runs/tmp/TASK-20261002-02/P7b1/implementer/3/a16/`). The test
    author's runs on `21fca90ba`, which adds tests only, also pass
    (`.../P7b1/test-author/2/final/`). The reruns:
    - `ctest`: 16 tests serial, 17 with MPI, `test_mcpl_stat_sum`
      skipped;
    - the `ifp` regression tests and the weight-window IFP test on the
      NNDC data, history and `--event`;
    - three MPI regression tests at 2 ranks;
    - the unit modules: 200 passed, 24 skipped.
  - The P7b1 r2 review approved the whole branch
    (`.collab/reviews/2026-10-07-tfmc-p7b1-claude__claude-opus-5-5-r2.md`).
    It ran the full test suite on the NNDC data: CI's targets, history
    mode, `OMP_NUM_THREADS=2`, on tnas.
    - `21fca90ba`: 1532 passed, 141 skipped, 64 errors, no failures.
    - `develop` `4e699689a`: 1527 passed, with the same skips and
      errors. The 5 extra passes are the new tests.
    - The errors are the 3 tests that need an installed OpenMC and 61
      tests that need ENDF-6 data (`OPENMC_ENDF_DATA`).
    - The 4 `weightwindows_fw_cadis*` failures of the attempt-1 owl run
      do not occur on tnas. The regression part has 307 passes on both
      builds.
  - The owner opens the issue, then the PR, from the drafts in
    `00runs/tmp/TASK-20261002-02/P7b1/doc-writer/2/`. Upstream added an
    "AI Assistance" section to its PR template on 2026-10-07 (#4172).
    The owner decided on 2026-10-07 to disclose there, and the PR draft
    fills it in:
    - Claude Code with Claude Opus 5.5, reasoning effort `xhigh`;
    - the two OpenCode reviews, with grok-4.7 and muse-spark, whose
      reasoning effort is not recorded.

    The commits keep no attribution lines.
- **Exception to the governance rule above** ("new tally scores/filters
  only, no physics changes"), by owner decision. The fix corrects a stock
  convention, and it goes upstream as its own PR.

**Addendum: the delayed group of split copies** (owner 2026-10-07: fix
it in the same PR; card section "P7b1 addendum", A11-A17, preregistered
before any code for it).

- **The bug** (same mechanism as the clock, older than this PR). It was
  found by an OpenCode review of the rebased branch
  (`.rev/2026-10-06-openmc_patch-grok.md`) and confirmed in the code.
  - `split` copied `lifetime` and `n_collision` but not `delayed_group`,
    so a split copy kept `SourceSite::delayed_group` = 0, and
    `from_source` wrote that 0 back.
  - In continuous energy nothing changes `p.delayed_group()` during
    transport, so it is the neutron's birth tag. `ifp()` stores it with
    each fission site, and `ifp-beta-numerator` scores from that chain.
  - Under weight-window splitting the copies of a delayed neutron
    therefore counted as prompt, and IFP beta_eff was biased low.
- **The fix** (`db4f4a4b7`, with Catch2 cases in `test_particle.cpp`).
  - `split` copies `delayed_group` for neutrons.
  - `create_secondary` copies it when a neutron banks a neutron, under
    the guard of the clock.
- **The `create_secondary` decision** (card Q6).
  - The planner recommended the copy, for three reasons:
    - (i) an (n,xn) product continues its parent's generation, and the
      IFP tag records the generation's birth type, not how this
      particle was emitted;
    - (ii) a non-integral yield keeps the tag on the weight-multiplied
      neutron, so integral copies must keep it too;
    - (iii) one rule, clock and tag together, for every neutron that
      continues a generation.
  - Owner decision, 2026-10-07: copy.
  - Counter-view (the OpenCode review): an (n,xn) product is a prompt
    neutron, so do not copy.
  - The choice matters little. In the local ENDF/B-VII.1 files the
    U-235 and U-238 delayed spectra are histograms whose last nonzero
    bin is [2.99, 3.00] MeV. They end at 3.0 MeV, below the (n,2n)
    thresholds of U-235 (5.32 MeV) and U-238 (6.18 MeV). Be-9 (about
    1.75 MeV) is the exception (doc-writer check of the data files,
    `00runs/tmp/TASK-20261002-02/P7b1/doc-writer/2/thresholds.py` and
    `delayed_emax2.py`; not of record; confirmed in the r2 review).
- **Readers of the tag that change** (all of them; checked on
  `db4f4a4b7`):
  - the IFP beta chain (the fix);
  - surface-source sites (`add_surf_source_to_bank`) and collision-track
    sites, which now record the parent's group for such neutrons. Only
    the content changes, not the file formats;
  - `print_particle` (debug output).

  The `delayed-nu-fission` scores and `DelayedGroupFilter` read the
  sites made at the collision, not the particle's tag, and are
  unchanged.
- **Multigroup** (older than this PR, unchanged).
  - The MG `create_fission_sites` overwrites `p.delayed_group()` with
    the group of each site it creates (`physics_mg.cpp:211`). After an
    MG fission collision, a split copy therefore carries that value.
  - The MG `create_fission_sites` calls no `ifp()`. Only the
    surface-source, collision-track and print readers see the value.
- **Evidence** (P7b1 implementer, attempt 3,
  `00runs/tmp/TASK-20261002-02/P7b1/implementer/3/`). The model is the
  A3 design: the `ifp/total` U-235 sphere, 50000 particles x 30 batches
  (10 inactive), checkerboard weight windows, ENDF/B-VII.1, 5 seeds per
  arm, 2 threads. "Base" is `ac6224310`, the lifetime fix alone. Its
  beta_eff is that of `develop`: the lifetime fix changes no
  `ifp-beta-numerator` beyond 4.5e-16 in paired runs (attempt 1).
  - A12 (`a12/`): the delayed-group test case fails on `ac6224310`
    (`0 == 4`). On the fix, `test_particle` passes, with 55 assertions in
    3 test cases.
  - A13 (`a13/analysis_r1.json`): beta_eff with weight windows against
    without, difference of the means:

    | `ifp_n_generation` | base | Welch t | fix | Welch t (t_0.995) |
    |---|---|---|---|---|
    | 1 (gated) | -23.9% | -15.4 | -0.58% | -0.39 (3.40) |
    | 5 (reported) | -25.0% | -7.17 | -2.9% | -0.79 (3.36) |

    The base bias was resolved (|t| >= 5), so the rerun with a factor of 4 more histories was not
    needed. Every delayed group was 19% to 27% low in base (g1).
  - The preregistered window for a beta assertion in the PR's Python
    test was 4 x the fix arm's per-seed sd of the ratio (0.0721) to
    0.2 x |base bias| (0.0478). It is empty, so by the card's rule the
    test has no beta assertion.
  - A14 (`a13/a14_r1.json`), paired, same seeds, base against fix:
    - with weight windows, k agrees to 1.4e-13, `ifp-denominator` to
      5.6e-16 and `ifp-time-numerator` to 2.9e-15;
    - `ifp-beta-numerator` is higher in every active batch, by 27% to
      33% in total, and the source banks are bitwise equal;
    - without weight windows, the beta numerator and the denominator
      are bitwise equal.
  - A15 (`a15/cmp_base_fix.json`): the generated outputs of the `ifp`,
    weight-window, surface-source, collision-track and
    `mg_fixed_source_ww_fission_shared_secondary` tests have the same
    content in base and fix, as predicted. `surface_source_write/case-a01`
    (2 threads by design) differs in site order only.
  - A16 (`a16/`): the earlier gates pass on the final branch ("Status"
    above).
- **The `3cded0fbe` copies for this project's fork** (A17, `a17/`).
  - `refs/p7b1/on-3cded0fbe` = `04e579def`: `fe28b9eba` and
    `04e579def`, the r1 state.
  - `refs/p7b1/final-on-3cded0fbe` = `a53f2b189` (moved twice since;
    see "OpenMC fork build `tfm-tallies-p7b`" below):
    - `04e579def`;
    - `75dab09c8`, the r1 nits of `e0a979268` (the parent-type guard,
      its test and the docstring);
    - `5c2ba72b8`, `db4f4a4b7` cherry-picked;
    - `c7507a104`, `21fca90ba` cherry-picked (test author);
    - `a53f2b189`, `508dbcf56` cherry-picked (the comment).
  - The patch-ids are equal: `db4f4a4b7` and `5c2ba72b8`, `21fca90ba`
    and `c7507a104`, `508dbcf56` and `a53f2b189`, and `ac6224310` and
    `04e579def`. The combined diff `3cded0fbe..a53f2b189` has the same
    patch-id as `4e699689a..508dbcf56`, `f31a2266fc16` (doc-writer
    recheck with `git patch-id`).
  - The A17 build of `5c2ba72b8` passes `ctest`, the weight-window IFP
    test (ENDF/B-VII.1) and the `ifp` regression tests (NNDC). The test
    author's builds of `c7507a104` pass `ctest`, serial and MPI, and the
    new Python test (`test-author/2/final/a17-*`).
  - P7b2 starts from `refs/p7b1/final-on-3cded0fbe`, so that P7c stays
    paired with p7-r1 on the same random-number code (orchestrator
    decision, 2026-10-06); only the PR copy is rebased.
  - **Refs, not tags.** OpenMC's CMake takes its version from
    `git describe --tags`. A local tag on a P7b1 commit becomes the
    nearest tag of every later commit, and configure then stops with
    "Invalid version format". That stopped the configure of the A17
    worktree (the A17 build used a `git archive` export instead), and it
    would stop `tfm-tallies-p7b`. The orchestrator therefore moved both
    anchors from local tags to `refs/p7b1/`, on the same commits, and
    deleted the tags. They were local only and never pushed.
    `git describe` now gives `v0.16.0-*` again.

**What builds on it.**

The plan as of 2026-10-07, kept as history. P7b2 as built, without the
fork-only `delayed_group_born` field below, is in "OpenMC fork build
`tfm-tallies-p7b` (TFM-C P7b2, 2026-10-08)" below.

- P7b2 builds the branch `tfm-tallies-p7b` in three steps:
  - the P7b1 commits on `3cded0fbe` (`refs/p7b1/final-on-3cded0fbe`,
    above);
  - the 7 `tfm-tallies` commits, rebased onto it;
  - a TFM-only, default-off opt-in. With the opt-in, (n,xn) copies and
    splits also keep the parent's `r_born` and `cell_born`. MeshBorn,
    CellBorn and the eigenvalue `birth_mesh_bin` tag then see the birth
    of the generation.
- **The birth delayed group after the addendum** (card, "Consequences
  for P7b2", preregistered on 2026-10-07 before any P7b2 code).
  - The fork sets `delayed_group_born()` from `src->delayed_group` in
    `from_source` (`tfm-tallies` `particle.cpp:190-192`). After the
    addendum, a split copy and an (n,xn) copy carry the parent's current
    `delayed_group()`, even with the opt-in off. In continuous energy
    that is the birth tag. In MG it is the overwritten value after a
    fission collision (`physics_mg.cpp:211`), which would leak into the
    DelayedGroupBorn bins.
  - P7b2 therefore gives `SourceSite` a fork-only `delayed_group_born`
    field, which `from_source` reads:
    - fission and external sites: their own group;
    - split copies: the parent's `delayed_group_born()`, always, so the
      default agrees with the addendum;
    - (n,xn) copies: the parent's `delayed_group_born()`, as Q6
      decided.
  - The opt-in now controls `r_born` and `cell_born` only. It would also
    have controlled the `delayed_group_born` of (n,xn) copies, had the
    owner overridden Q6.
  - Test B2 (iii) changed with it. Original (2026-10-06): "opt-in on:
    bin 3 only; off: bin 0 is nonzero". Replaced on 2026-10-07 by
    B2 (iii'): a file source whose sites all have `delayed_group = 3`
    gives DelayedGroupBorn scores only in bin 3, every other bin
    exactly 0, with the opt-in on and off. This includes an MG
    fixed-source run with `create_fission_neutrons` and weight-window
    splits after fission collisions.
- The build installs into the new prefix `~/git/noisedt-sim/openmc-p7b/`.
  `tfm-tallies` (`93628b560`) and the P3 prefix are not changed.
- P7b2's preregistered tests B2 (i) (multigroup, with splitting) and B4
  (continuous energy, Be-9) check the moments' time-bin bounds on that
  build to 1e-12.
- P7c reruns P7 on that build (opt-in on), paired with p7-r1.

### OpenMC fork build `tfm-tallies-p7b` (TFM-C P7b2, 2026-10-08)

P7b2 builds the OpenMC fork on which P7c runs. The card sections are
"P7b2" (the base text) and "P7b2 addendum" (2026-10-08). The addendum
was written before any P7b2 code, and where the two differ it governs.
Sources for this section:

- the build record `00runs/tfm_c/2026-10-08/p7b2-build/build_record.json`
  (sha256 `8356a9ce…`);
- the implementer's gate summary and record,
  `00runs/tmp/TASK-20261002-02/P7b2/implementer/1/logs/gate_summary.json`
  and `PROGRESS.md` there;
- the commits in `~/git/openmc` (`git show`, `git patch-id`; doc-writer
  rechecks).

Dates: the card's execution record dates the P7b2 entries, the owner's
answers included, 2026-10-09. Those are UTC dates. Local time (EDT,
UTC-4) was the evening of 2026-10-08: the implementer worked
21:15-22:28 EDT (01:15-02:28 UTC on 2026-10-09), and the `.gitignore`
commit `3dffa51` that followed the owner's decisions is 22:37 EDT. The
run files and commits carry local times. This section gives local
(EDT) dates, so its 2026-10-08 is the card's 2026-10-09; the test
author's commit T and its runs came after local midnight, on
2026-10-09 EDT.

Nothing was pushed or fetched. The branch is local, so the fork CI
(`tfm.yml`) did not run on it; the local ctest and the tnas runs below
take its place.

**The branch.** `~/git/openmc` branch `tfm-tallies-p7b` (worktree
`~/git/openmc/build-prwt/tfm-p7b`), head T (`e38e81c7b`). The build of
record is K11, `407ddfefc`, which the ref `refs/p7b2/build` keeps
reachable. `tfm-tallies` (`93628b560`) and `origin/tfm-tallies` are not
moved (Q2). The commits, oldest first:

| id | commit | content |
|---|---|---|
| base | `3cded0fbe` | upstream `develop`, the P3 build's base |
| P7b1 copy | `fe28b9eba`..`62057c526` | the seven commits below |
| C0 | `bfac4f7f6` | `b9931a75f` cherry-picked: the CI fix of #4178 |
| K1-K7 | `91be08ea8`..`0b6ee7f32` | the seven `tfm-tallies` commits, rebased |
| K8 | `c41421f04` | multigroup birth delayed group (F-MG) |
| K9 | `eeb846b74` | comments and docs for the inherited clock and delayed group |
| K10 | `18c8ed5b3` | the opt-in `<secondary_birth_inheritance>` |
| K11 | `407ddfefc` | fork regression tests; `tfm.yml` test lists |
| T | `e38e81c7b` | the test author's independent tests (`tests/` only) |

- **The P7b1 copy** (card, F-2). These are the P7b1 fixes on
  `3cded0fbe`, in this order:
  - `fe28b9eba` "Keep the lifetime clock of (n,xn) and split neutrons";
  - `04e579def` "Test the lifetime of sites sent through the shared
    secondary bank";
  - `75dab09c8` "Keep the lifetime clock only for neutrons banked by
    neutrons";
  - `5c2ba72b8` "Keep the delayed group of split and (n,xn) neutrons";
  - `c7507a104` "Test the delayed group of split and (n,xn) neutrons in
    transport";
  - `a53f2b189` "Give the unit of SourceSite::lifetime";
  - `62057c526` "Test the lifetime clock of (n,2n) neutrons in
    transport", T8' of TASK-20261007-05 P1: the cherry-pick of that
    card's T8, `f3eabbbb9`.
- **C0.** `b9931a75f` "Run the MPI secondary bank test cases in
  declared order" is the CI fix at the head of #4178
  (`pr/secondary-lifetime-inheritance`; card F-1). It adds
  `--order decl` to the 2-rank `test_secondary_bank_mpi`
  (`tests/cpp_unit_tests/CMakeLists.txt` only). Catch2 runs test cases
  in random order by default since version 3.9, with a seed per rank,
  so the two ranks could pair different test cases in the collective
  calls. `62057c526` fetches Catch2 3.16.0 when no Catch2 3 is
  installed (`cmake/Dependencies.cmake`); owl's installed Catch2 3.4.0
  (`--libidentify`, build record) hides the failure. C0 is a clean
  cherry-pick with no `-x`:
  - parent `62057c526`, tree `2493b7b1…`;
  - patch-id `f3c693c5…`, equal to `b9931a75f`'s; the message and the
    author are equal;
  - `git diff 3cded0fbe C0` has the patch-id of
    `git diff 4e699689a b9931a75f`, `3492e4e5…`: the fork's change on
    `3cded0fbe` equals that of #4178 on `4e699689a`, CI fix included.
- **The anchor.** `refs/p7b1/final-on-3cded0fbe` moved from `a53f2b189`
  to `62057c526` (2026-10-07, TASK-20261007-05 P1) and from `62057c526`
  to C0 (2026-10-08T21:16, P7b2 implementer, `git update-ref` with the
  old value; `b0/ref_move.txt`). `refs/p7b1/on-3cded0fbe` (`04e579def`)
  is unchanged. No tag was made ("Refs, not tags" above).
- **The rebase** (K1-K7; gate B1).
  - Only K1 (`4d9c5a96c`, birth-mesh tagging) conflicts, in
    `include/openmc/particle_data.h`, `openmc/lib/core.py` and
    `src/initialize.cpp`. Both sides append a 16th `SourceSite` field:
    `lifetime` (P7b1) and `birth_mesh_bin` (K1).
  - Resolution R-SS: `n_collision`, then `birth_mesh_bin`, then
    `lifetime`, with 17 entries in the MPI datatype and in `_SourceSite`.
  - Four count lines in `initialize.cpp` merge without a conflict
    marker but at the wrong value 16: `disp[16]`, the loop start
    `i = 15`, the 16-entry `blocks[]` and
    `MPI_Type_create_struct(16, ...)`. Both sides had made the same
    15-to-16 change. They were set to 17 by hand. Left at 16, `disp`
    is written out of bounds and the datatype drops the last field.
  - `git range-diff 3cded0fbe..93628b560 C0..K7` shows R-SS in K1, a
    context line in K3 (the `lifetime` line after `birth_mesh_bin`) and
    the message changes below, and nothing else.
  - The patch-ids of K2 and K4-K7 equal the originals'. K1 and K3
    differ, as predicted (doc-writer recheck).
  - Messages (owner, QB2): the `Co-Authored-By` lines of K2-K6 are
    removed, in K2-K5 with the blank line before them (K6's original,
    `238341e8f`, has none); the `Task:`/`Base:` lines are kept. K1 and
    K7 had none and are byte-identical. K8-K11 carry no trailers and no
    attribution lines.

**The delayed-group-born route** (owner, QB1 = (c)).

- **What was planned.** The P7b1 addendum's "Consequences for P7b2"
  (2026-10-07; "The birth delayed group after the addendum" above)
  planned a fork-only `SourceSite::delayed_group_born` field. The owner
  replaced that plan the same day (TASK-20261007-02 Q1 = (ii)): the
  upstream fix of the DelayedGroupBornFilter drops the multigroup (MG)
  write `p.delayed_group() = dg + 1` in `create_fission_sites`, so that
  `delayed_group()` is the birth group in both energy modes, and the
  filter reads `delayed_group()` with no member of its own. Those
  refreshed upstream commits (that card's P5) do not exist yet. The old
  plan stays above as history.
- **The route taken.** The fork keeps its own filter commit, K5
  (`eab7a3c81`, rebased from `1f95c65b9`). Its
  `ParticleData::delayed_group_born()` member is set from
  `src->delayed_group` in `from_source`. K8 (`c41421f04`, "Keep the
  birth delayed group of multigroup neutrons that create fission
  sites") adds the change of that card's P5-2 (1):
  - it deletes the MG overwrite in `src/physics_mg.cpp`;
  - it counts the delayed sites with `if (dg != -1) nu_d[dg]++`. The
    counts are unchanged, because `dg + 1 > 0` exactly when `dg != -1`.
- **What K8 gives.** At K11, `delayed_group()` is written only in
  `from_source` (`particle.cpp:213`), and `delayed_group_born()` is
  set from the same site (`:216`). Split and (n,xn) copies keep
  `delayed_group()` (P7b1). So the fork's filter reads a member equal
  to `delayed_group()`, in both modes
  (`filter_delayedgroupborn.cpp:52`). Upstream (ii) reads
  `delayed_group()` itself. The fork and upstream therefore bin alike,
  through different members.
- **The swap** (QB3, default). After P7c, a fork-maintenance step
  replaces K5 by the refreshed upstream filter commit. It is a pure
  refactor, gated by every DelayedGroupBorn tally bitwise equal at fixed
  threads. It never falls between P7b4 and P7c, which use this build.
- **Effect.** Continuous energy (CE) never had the overwrite, so routes
  (a)-(c) give the same CE tallies. In MG, a neutron split after a
  fission collision now keeps its birth group, and the MG surface-source
  and collision-track files record the birth group (TASK-20261007-02,
  Q1). In the TRIGA deck the planner expects no tally to change: its
  lowest (n,xn) threshold is H-2(n,2n) at 3.34 MeV, above the 3.00 MeV
  end of the delayed spectra, and the TFM runs have no weight windows
  (card F-11; a planner analysis, which P7b4 N2 measures).

**The opt-in** (K10; names, layout and semantics fixed in the addendum
before any code).

- **Names.**
  - settings.xml `<secondary_birth_inheritance>true</...>` or `false`.
    The default is false, and an absent element means false.
  - C++ `settings::secondary_birth_inheritance` (bool), reset to false
    in `free_memory_settings`.
  - Python `openmc.Settings.secondary_birth_inheritance` (bool, or
    `None` when absent), with an XML round trip.
  - State point root attribute `secondary_birth_inheritance` (int, 1 or
    0). It is written in every state point of this build, in both run
    modes; readers test `> 0`. It is never read back: on a restart,
    settings.xml governs. The state point format stays 18.2.
- **Opt-in on.**
  - `create_secondary`, for a neutron banked by a neutron, and `split()`
    of a neutron also set `bank.r_born = r_born()`,
    `bank.cell_born = cell_born()` and `bank.born_inherited = 1`.
  - `from_source` then sets `r_born()` and `cell_born()` from the site,
    after its own assignments, when the opt-in is on and
    `src->born_inherited != 0`.
  - MeshBornFilter, CellBornFilter and the eigenvalue `birth_mesh_bin`
    tag (which uses `r_born`) then refer to the birth of the source or
    fission neutron that started the chain.
  - Never inherited: fission sites (CE and MG, eigenvalue and fixed
    source); external, file and surface sources; photons, electrons and
    positrons; sites read from files. The new fields are not written to
    source or state point files.
  - A neutron split before its first cell search passes
    `cell_born = C_NONE`, and the copy finds the same cell at the same
    point.
- **Opt-in off.** The copies leave the new fields at their defaults,
  and `from_source` ignores them. Transport and tallies are those of K9
  (gate B9).
- **Not controlled by the opt-in.** The lifetime clock and the delayed
  group of (n,xn) and split neutrons are inherited always (P7b1).
- The clone's own docs carry the element, the attribute and the
  MeshBorn/CellBorn notes (`io_formats/settings.rst`,
  `io_formats/statepoint.rst`, `usersguide/tallies.rst`; K10).

**`SourceSite` layout** (gate B1; build record `layout`, measured with
a probe program, `gdb ptype /o` and ctypes; doc-writer `gdb` recheck of
the K7 build dir and the installed K11 library):

| | K7 | K11 |
|---|---|---|
| `sizeof(SourceSite)` | 144 | 176 |
| offsets after `n_split` (120) | `n_collision` 128, `birth_mesh_bin` 132, `lifetime` 136 | the same, then `r_born` 144 (3 doubles), `cell_born` 168, `born_inherited` 172 |
| MPI datatype entries | 17 | 20 |
| MPI extent and true extent | (0, 144), (0, 144) | (0, 176), (0, 176) |
| ctypes `_SourceSite` size | 144 | 176 |

Every other offset equals `3cded0fbe`'s (`delayed_group` 72;
implementer's check against the P3 library and the `3cded0fbe` struct).
The ctypes offsets equal the C++ ones, and the serial and MPI builds
agree. The last field ends at the end of the struct, so the MPI extent
equals `sizeof` with no trailing padding. The K11 MPI `blocks` are
`{3, 3, 1 x 15, 3, 1, 1}`.

**The build** (gate B5; build record). Host owl.

- Build dir `~/git/openmc/build-p7b`; prefix
  `~/git/noisedt-sim/openmc-p7b/` (absent before the install).
  The noisedt-sim `.gitignore` line `openmc-p7b/` is commit `3dffa51`
  on `tfm-c`.
- The P3 flags: RelWithDebInfo, GNU 13.3.0, CMake 3.28.3, OpenMP on,
  MPI off, strict FP off, tests on. The CMakeCache differs from the P3
  build's (`~/git/openmc/build`) only in paths and in the spelling
  `ON`/`on` of equal values.
- `openmc-p7b/bin/openmc -v` prints `0.16.1-dev67`, commit
  `407ddfefce3481d4d01a5942cf485b054f4d7978`, "MPI enabled: no" and
  "Strict FP: no" (doc-writer rerun).
- sha256: prefix `bin/openmc` `fedd2d93…`, `lib/libopenmc.so`
  `5bf20918…` (doc-writer rerun); build-dir library `41b7e49d…`. The
  two libraries differ only in the RUNPATH (74 bytes); their `.text`,
  `.rodata` and `.data` sections are equal. RUNPATH
  (written here with `~` for the checkout's home path; the recorded
  value is the absolute path)
  `~/git/noisedt-sim/openmc-p7b/lib:/usr/lib/x86_64-linux-gnu/hdf5/serial`.
- The MPI build `build-p7b-mpi` (library `c9ec5c8d…`) and the arms
  `build-p7b-c0` (C0), `build-p7b-k7` (K7) and `build-p7b-pre` (K9) are
  not installed. An extra `build-p7b-k7-mpi` serves the K7 MPI layout.
- The Python package is not installed into `.venv`. Its `openmc`
  stays the `tfm-tallies` one, and the library it loads
  (`~/git/openmc/openmc/lib/libopenmc.so`, `0a7d8053…`) is unchanged
  (B6).
- tnas has the same prefix after the owner's rsync (B7).
- `tfm.yml`: K11 adds the new tests to its test lists. Its trigger stays
  a push to `tfm-tallies`, and the owner decided not to extend it to
  `tfm-tallies-p7b` for now (2026-10-08).

**Gates** (B0-B10, preregistered in the addendum; builds, ctest and
format on owl, every transport run on tnas with the NNDC library, about
41 min of tnas time against a 4 h cap). All pass; B9 passes by an owner
decision after the results (below).

| gate | result | evidence (implementer scratch) |
|---|---|---|
| B0 base | C0 as above; the ref moved with an old-value check | `b0/b0.txt` |
| B1 rebase, layout, format | as above. K8 changes `physics_mg.cpp` only, in 2 hunks. K9 is comments only: 7 C++ files equal after preprocessing, 3 Python files with equal ASTs (docstrings removed), 3 `.rst`. clang-format 18.1.8 (23 files), pyflakes 3.2.0 (21) and pycodestyle 2.11.1 exit 0, after K11 wrapped one pre-existing 86-column test line (from `238341e8f`) | `b1/`, `layout/`, `fmt/` |
| ctest (owl, 2 threads) | serial 16/16 (`test_mcpl_stat_sum` skipped), MPI 17/17 with `test_secondary_bank_mpi` at 2 ranks; also C0, K7 and K9 | `ctest/` |
| B2, B4 (head) | 42/42 in history mode (longest 7.97 s) and 42/42 with `--event` (9.29 s); every exact check holds with the opt-in on and off | `tnas/b2-head2-*` |
| B3 MPI | 2 ranks x 2 threads: 14/14, and `mg_fixed_source_ww_fission_shared_secondary` and `mg_basic` 2/2 against their references. 1 rank against 2 ranks (reported only): tallies within 4.95e-11 relative, banks bitwise equal | `logs/b3_rank_compare.json` |
| B5 build | as above | `b5/` |
| B6 environment | the P3 prefix (bin `c9cf7cfe…`, lib `d02cc69b…`) on owl and tnas, the `.venv` library `0a7d8053…`, the `.venv` freeze, and no file newer than the start marker in `~/git/openmc/build`: equal at start and end | `hyg/` |
| B7 tnas | prefix sha256 equal to owl's, no missing library in `ldd`, `-v` prints K11 | `b7/tnas_check.txt` |
| B8 S1 (history) | C0: 1498 passed, 0 failed, 64 errors, 147 skipped; head: 1537, 0, 64, 147. Equal failing sets; the 39 branch-only tests pass | `logs/r1_s1.json` |
| B8 S2 (`--event`) | C0: 1479, 0, 64, 166; head: 1518, 0, 64, 166; the same reading | `logs/r1_s2.json` |
| B8 S4 (references) | 58 of 1137 tracked files differ between C0 and the head, and all 58 also differ between two C0 runs, in 8 noisy directories (`collision_track`, four `deplete_*`, `microxs`, `surface_source`, `surface_source_write`). Rerun at 1 thread, 34 files differ between C0 and the head and 29 between the two C0 runs, all in HDF5 time words or wall-clock fields. No intended or persistent difference | `logs/r2_s4.json`, `logs/r2t1_*.json` |
| B9 off equals K9 | below | `logs/b9_compare.json`, `logs/b9t1_compare.json` |
| B10 hygiene | refs: the new branch, the anchor move and `refs/p7b2/build` only; 34 tags unchanged; no attribution strings in C0..K11 | `hyg/end.txt` |

The 64 errors in S1 and S2 are tests that need ENDF-6 data
(`OPENMC_ENDF_DATA`), `cpp_driver` and two `dlopen` source tests
(implementer's record).

**Power of the exact tests** (tnas, history mode, 2 threads;
`logs/metrics_final.txt`). The arms are the head, K7 (before K8) and
the P3 build `1f95c65b9` (a `93628b560` export with the K11 test files,
no opt-in element). Every preregistered power was met without
strengthening.

- B2 (i), the clock: worst relative violation of the time-bin lower
  bound 0.1913 (MG) and 0.4806 (CE, B4) on the P3 arm, against the
  1e-10 power limit. On the head, -0.0499 and -0.0621 (inside), with
  the opt-in on and off.
- B2 (ii), birth position and cell, head, opt-in off: track-length
  flux share outside the source's MeshBorn bin 0.0626 and outside its
  cell 0.0337 (MG); 0.1465 and 0.0886 (CE, B4). Limit 1e-3. With the
  opt-in on, both are exactly 0.
- B2 (ii-e), the eigenvalue tags, head, opt-in off: 0.0586 of the
  `source.1.h5` tags are not the source's bin (limit 1%); with the
  opt-in on, none.
- B2 (iii-a), a CE file source with every site in delayed group 3: the
  bin-0 flux share is 0.4021 on the P3 arm (limit 1e-3), and the head
  is exact with the opt-in on and off. The analog (n,2n) score is
  1.717 > 0.
- B2 (iii-b), MG, eigenvalue: the off-diagonal share of analog
  absorption is 0.03843 on K7 (limit 1e-3) and 0.04556 on the P3 arm.
  The head is exact.
- Every head state point carries the attribute equal to the opt-in
  (0 or 1).

**Finding: the preregistered (iii-b) fixed-source arm was vacuous**
(found by the implementer after the first head run, before a verdict on
that arm).

- Preregistered: B2 (iii-b) runs an eigenvalue case and a fixed-source
  case with `create_fission_neutrons` true. Its power limit applies to
  the eigenvalue case only.
- The fixed-source case splits no neutron. Its point source, at the
  origin, lies on cell faces of the 10 x 10 x 10 weight-window mesh and
  is found in cell (4, 4, 4), which has a window (index sum 12). The
  birth window weight is then 0.075, and the windows scaled by 1/0.075
  are [0.667, 1.33]. They hold every weight of the run, so neither the
  source neutrons nor their fission neutrons are split.
- The off-diagonal share was therefore 0.0 on K7 and on the P3 arm: the
  arm had no power. Implementer's diagnostic (2000 primaries per run):
  1148 secondary tracks with the source at the origin, all fission
  neutrons; 0 without fission neutrons; 7907 with the source at
  (0.5, 0.5, 0.5).
- What K11 holds: the preregistered test unchanged, with its docstring
  corrected (it had said that the source lies in a cell without a
  window), and a supplementary test,
  `test_delayed_group_born_weight_windows_fixed_source_split`, with the
  source at (0.5, 0.5, 0.5), in cell (5, 5, 5), which has no window.
  Its off-diagonal share is 0.03164 on K7 and 0.04424 on the P3 arm;
  the head is exact.
- **Owner decision, 2026-10-08, after the results:** the supplementary
  test is the fixed-source power arm of (iii-b). The original test
  stays, recorded as vacuous.

**B9 and the owner's decision after the results.**

- Preregistered (addendum, B9): the head with the opt-in off against
  K9 (`build-p7b-pre`), serial, 2 threads, history mode, on the B2/B4
  and fork regression models. Every tally within
  `max|d|/max|x| <= 1e-12`, "the source banks and the `birth_mesh_bin`
  datasets are bitwise equal", and `k_combined` within 1e-12. The
  addendum's stop list has "Any B9 difference."
- Result: 36 paired files. Tallies agree within 8.0e-15 and
  `k_combined` within 1.10e-13. The state point and source-file banks
  and the `birth_mesh_bin` datasets are bitwise equal, except
  `surface_source.h5` of `test_birth_mesh_eigenvalue` and
  `test_birth_mesh_fixed_source`. There the sites are the same, in a
  different order: 83 of 226 and 163 of 477 positions differ.
- Diagnostics: at 1 thread, K9 and the head are bitwise equal on all 20
  `birth_mesh` files, both `surface_source.h5` included. A second
  2-thread K9 run differs from the first in the same files, in order
  only (95 of 226 and 151 of 477 positions; doc-writer count from the
  run files). The order of the surface-source bank at 2 threads varies
  between runs of one build.
- On K9, 8 tests fail only on their attribute asserts, as expected:
  K9 writes no attribute. Their outputs enter the comparison.
- **Owner decision, 2026-10-08, after the results:** B9 passes. The
  original rule ("Any B9 difference" is a stop) is kept as history.

**Independent tests (commit T).** `e38e81c7b` "Add independent tests of
the birth of split, (n,xn) and fission neutrons" (test author,
2026-10-09 00:56 EDT), on K11; the orchestrator fast-forwarded
`tfm-tallies-p7b` to it. It adds five files under `tests/` and changes
nothing else, so K11 stays the build of record (B5). Sources: `git show
e38e81c7b` and the test author's scratch
`00runs/tmp/TASK-20261002-02/P7b2/test-author/1/` (`PROGRESS.md`,
`logs/`, `layout/`, `tnas-runs/`, `mut/`).

- **What T tests.**
  - `tests/regression_tests/secondary_birth_inheritance_ww`, in its own
    model: three nested cubes c0, c1, c2 (half-widths 4, 8, and 12 cm,
    vacuum outside) and the weight windows of B2 on a 10 x 10 x 10 mesh.
    The t = 0 point source, at (-3.1, 1.9, 1.3) in c0, lies in a
    weight-window cell without a window. Source neutrons, and in fixed
    source their fission neutrons, are therefore split at their first
    collision in a window cell: the design that the preregistered
    (iii-b) fixed-source arm lacked (above). The source's bin of the
    4 x 4 x 4 birth mesh does not hold the origin, where a lost birth
    position (0, 0, 0) would land. `test_design` checks these placements.
  - Multigroup (4 groups, 3 delayed groups; prompt neutrons are born in
    group 0 and delayed group d in group d, with no group transfer):
    - B2 (i): the clock of split neutrons stays within the time-bin
      bounds, with the opt-in on and off;
    - B2 (ii): with the opt-in, every event of the MeshBorn and CellBorn
      tallies is in the source's bin and cell, for track-length,
      collision and analog estimators, and equals the unfiltered tally;
      without it, births lie elsewhere (power);
    - (ii-f), a fixed-source run with fission neutrons (fuel in c1):
      fission neutrons restart the clock, which breaks the B2 (i) bounds
      as it should, and never inherit. With the opt-in, births still lie
      outside the source's bin and cell, and c2, which holds no fuel and
      no source, has exactly zero births; without it, c2 holds a share
      >= 1e-3;
    - B2 (iii-b), an independent arm: the DelayedGroupBorn x Energy
      tallies are diagonal and equal the Energy tally, for every
      estimator, in that fixed-source run and in an eigenvalue run, with
      the opt-in on and off. Analog delayed production by delayed group
      equals analog production by outgoing group.
  - B4 in its own model (Be-9, 14 MeV source): the clock and birth checks
    with (n,2n) and split neutrons. With iron in c2 and the opt-in on,
    photons are born where they are made, while every neutron stays in
    the source's bin.
  - These checks hold for any random-number sequence, so they also run
    with `--event` and `--mpi` (B3: split neutrons cross ranks through
    the shared secondary bank).
  - `tests/unit_tests/test_secondary_birth_inheritance.py`: the XML round
    trip, the absent default and the type check (M14); the state point
    attribute in both run modes, with the element absent, false and true
    (M13); a second `openmc.lib` session from inputs without the element
    runs with the opt-in off (M17); every source-bank field read through
    `openmc.lib` (M8).
  - `tests/cpp_unit_tests/test_source_site.cpp` (Catch2), also as the
    2-rank CTest entry `test_source_site_mpi`: the K11 layout (every
    offset, and `sizeof` 176); which copies are marked (neutrons banked
    by neutrons and split neutrons, with the opt-in on only; never
    photons, electrons, positrons or a photon's products); the restore
    in `from_source` (the marker decides, and only with the opt-in on);
    with MPI, the type map of the datatype (entries, blocks, types,
    offsets, extent) and a transfer of sites with a distinct value in
    every field.
- **Results.** The tnas runs (2026-10-09 01:14-01:16 EDT, 2 threads,
  NNDC data) ran T's export; every record has the host, the library
  sha256 and the printed commit (`tnas-runs/*/*/record.json`).

  | arm | build | tests | result |
  |---|---|---|---|
  | ctest, owl | `build-ta-p7b2-t` (serial) | all | 17/17 (`test_mcpl_stat_sum` skipped) |
  | ctest, owl | `build-ta-p7b2-t-mpi` | all | 19/19, `test_source_site_mpi` included |
  | tnas, history | the installed prefix (lib `5bf20918…`, prints K11) | T's tests and the fork's birth, delayed-group-born, lifetime-moment, settings, statepoint and MG tests (14 paths) | 80/80 |
  | tnas, history, `OPENBLAS_CORETYPE=Haswell` | the same | the same | 80/80 |
  | tnas, `--event` | the same | T's two modules | 31/31 |
  | tnas, `--mpi`, 2 ranks | `build-ta-p7b2-t-mpi` (lib `c23030ae…`) | T's model, the fork's birth and delayed-group-born tests, `mg_fixed_source_ww_fission_shared_secondary`, `mg_basic` | 37/37 |
  | tnas, `--mpi`, 2 ranks, Haswell | the same | T's model and the two references | 19/19 |
  | tnas, power, K7 | the test author's K7 build (lib `5a62ca15…`) | T's model | 3 passed, 14 failed, as expected |
  | tnas, power, P3 | the P3 prefix (lib `d02cc69b…`, prints `1f95c65b9`) | T's model | 3 passed, 14 failed, as expected |

  On the power arms, 12 of the 14 failures stop at the attribute assert,
  since K7 and P3 write no attribute. The power is therefore read from
  the arms' state points by a script independent of the asserts
  (`logs/metrics_final_{K7f,P3f}_power.json`).
- **Margins on the head** (`logs/metrics_final_Hf_native.json`; the
  Haswell and MPI arms, `metrics_final_Hh_haswell.json` and
  `metrics_final_HMf_mpi.json`, give the same values to the digits
  quoted, except where noted):
  - clock: worst relative bound violation -0.1488 (MG split) and
    -0.0724 (CE) at the lower bounds and -0.2543 and -0.3761 at the
    upper bounds, over 7 and 6 occupied time bins (negative is inside;
    limit 1e-12);
  - fission neutrons restart the clock: lower-bound violation 0.8795
    (the test requires >= 1e-2);
  - birth with the opt-in: every sum outside the source's bin and cell
    is exactly 0, and the in-bin difference is 0.0, for every estimator,
    MG and CE. Without it, the track-length flux share outside the bin
    and the cell is 0.2554 and 0.1957 (MG), 0.5944 and 0.5280 (CE);
    limit 1e-3;
  - (ii-f) with the opt-in: shares outside 0.2832 and 0.4533; the c2
    track-length flux share is 0 with the opt-in and 0.0220 without;
  - DelayedGroupBorn: every off-diagonal sum is exactly 0 and the
    diagonal difference 0.0. Analog prompt production equals analog
    production in outgoing group 0, and delayed production by delayed
    group d that in outgoing group d, with difference 0.0; the total
    equals the sum over outgoing groups within 5.4e-14 (eigenvalue;
    5.7e-15 at 2 ranks; 0.0 in fixed source). The smallest delayed
    production is 0.137 (eigenvalue) and 0.295 (fixed source), > 0;
  - photons, opt-in on: neutron sums outside the source's bin exactly 0,
    photon share outside 0.9975;
  - analog (n,2n) score 1.81 > 0.
- **Power** (K7 and P3 arms):
  - clock: the P3 arm violates the lower bound by 0.0651 (MG) and 0.3848
    (CE). K7 holds (-0.1488, -0.0724), since it contains the P7b1 fix;
  - birth: neither arm has the opt-in, so births spread as with it off
    (the shares above), and in the photon run neutrons lie outside the
    source's bin (largest sum 6.14);
  - DelayedGroupBorn: the off-diagonal share of analog absorption is
    0.0303 (fixed source with fission) and 0.0397 (eigenvalue) on K7,
    and 0.0438 and 0.0425 on P3. T's fixed-source (iii-b) arm therefore
    has power, unlike the preregistered one.
- **Mutants** (`mut/mutants.py`; owl builds of T's export with one edit
  each, ctest on owl; on tnas the 80 tests of the history arm, or 36 at
  2 ranks for the MPI-only M6, M7 and M12; `logs/mut_r1_summary.txt`,
  `mut/out/*/ctest.log`). The control passes everything. The card's
  M1-M17 are all killed, M8 and M14 in two variants each. So are the
  test author's own A1-A8:
  - A1, A3: `create_secondary` without the clock, or without the delayed
    group, copy;
  - A2: `create_secondary` without the birth copy;
  - A4: `from_source` applies a marked site's birth without checking the
    opt-in;
  - A5: `from_source` applies the site's birth fields to every site when
    the opt-in is on (the marker ignored);
  - A6: the element always read as true;
  - A7: the attribute always written as 1;
  - A8: `split()` stores the split position, not `r_born`.

  | mutant | failing transport and Python tests | failing CTest entries |
  |---|---|---|
  | M1, A4 | 0 of 80 | `test_particle`, `test_source_site` |
  | M2, M4, A2, A5, A8 | 8, 5, 3, 4, 7 | `test_particle`, `test_source_site` |
  | M3 | 1 | `test_particle`, `test_source_site` |
  | M5, M8a/b, M9, M10, M13, M14a/b, M17, A6, A7 | 1; 2/1; 8; 12; 19; 3/22; 1; 17; 19 | none |
  | M6, M12 (MPI) | 3, 6 of 36 | `test_secondary_bank` and `test_source_site`, 1 and 2 ranks |
  | M7 (MPI) | 0 of 36 | `test_secondary_bank` and `test_source_site`, 1 and 2 ranks |
  | M11 | 1 (`test_lib_source_bank_fields`) | `test_source_site` |
  | M15, A1, A3 | 8, 4, 4 | `test_particle`, `test_secondary_bank`, `test_source_site` |
  | M16 | 14 | `test_source_site` |

  Only Catch2 kills M1, A4 and M7; no transport test can:
  - M1 (copies always marked): `from_source` reads the marks only with
    the opt-in on, and with it on M1 is the unmutated code. The Catch2
    marking cases with the opt-in off kill it.
  - A4: copies are marked only with the opt-in on, so in transport A4
    also equals the unmutated code. The Catch2 case of a marked site
    with the opt-in off kills it.
  - M7 (`MPI_DOUBLE` for `cell_born`): the datatype then still covers
    bytes 168-176, which also hold `born_inherited`, so in a homogeneous
    run every byte arrives. The type-map cases kill it.
  - Their transport tallies agree with the control's within 9.3e-15
    (M1), 2.0e-14 (A4) and 5.8e-16 (M7, 2 ranks) relative, not bitwise
    (2 threads; `logs/equiv_M1_A4_M7.txt`).
- **Independent layout** (`layout/`: the test author's probe program,
  `gdb ptype /o` and ctypes on its own builds of K7 and T). K7:
  `sizeof` 144, `n_collision` 128, `birth_mesh_bin` 132, `lifetime` 136,
  MPI extent and true extent (0, 144), 17 entries. T (the K11 code): 176,
  `r_born` 144, `cell_born` 168, `born_inherited` 172, (0, 176), 20
  entries. The ctypes offsets are equal at both, and `3cded0fbe` gives
  136 with the same first 15 offsets. These are the build record's
  numbers.
- **Notes on the card's mutant list** ("Ill-posed", test author; as
  recorded in the orchestrator's state, `test_author_P7b2.ill_posed`):
  - M1: the expected kill (B9; B2 (ii) off-power) cannot hold, because
    `from_source` applies the birth only with the opt-in on (above).
  - M7: the expected kill (the 2-rank Catch2 transfer) is invisible to
    a homogeneous transfer (above); the type-map case kills it.
  - M11: the card's "sizeof 152" is K7's number. At K11 the mutant gives
    184 (`lifetime` 136, `birth_mesh_bin` 144, `r_born` 152; doc-writer
    arithmetic agrees).
  - Process note, not a card issue: a first native/Haswell run on one
    shared export collided and was aborted before any record, then
    repeated on separate arms (Hf, Hh; `tnas-runs/Hf-aborted-collision`).

**Review.** Round 1 (2026-10-09,
`.collab/reviews/2026-10-09-tfmc-p7b2-claude__claude-opus-5-5-r1.md`):
approve-with-suggestions, with one suggestion, REV-9f8926d-01 (the
AGENTS.md patch is true only on tfm-c; resolved by its landing point at
the tfm-c merge, patch attempt 2), and three nits: REV-0071e11-01 (the
K6 message, fixed in `a0910f3`), REV-e38e81c-01 (a test docstring) and
REV-eeb846b-01 (a fork comment). Round 2 (2026-10-09,
`.collab/reviews/2026-10-09-tfmc-p7b2-claude__claude-opus-5-5-r2.md`):
approve. The two fork nits stay open in the backlog.

**What it sets up.** P7b4 writes and checks the opt-in by the names
above and pins this build record by sha256. P7c runs on this build with
the opt-in on, paired with p7-r1. The DelayedGroupBorn swap waits until
after P7c.

## Exit evidence for WP5 from this model

- Static: k-eff, fission-source distribution, local power, and precursor
  source fields compared TFM vs the deterministic route, with uncertainty.
- Dynamic: detector kernels K(omega) on the agreed perturbation set compared
  in magnitude and phase over the WP3 measurement band, complex error with
  uncertainty, discrepancies archived with cause hypothesis and owner.

## TFM-B status (2026-10-01; revised 2026-10-02)

TFM-B has started on branch `tfm-tallies` in `~/git/openmc`, built from the
fork workflow (origin `https://github.com/ondrejch/openmc`, upstream
`https://github.com/openmc-dev/openmc`, base develop `3cded0fbe`). P1, at
clone commit `4d9c5a96c`, adds one tag: an int32 `birth_mesh_bin` dataset,
aligned by index with `source_bank`, written to statepoints and source
files and read back on restart. Tagging is enabled by the new
`<birth_mesh>` settings element (Python `Settings.birth_mesh`, read with
`StatePoint.birth_mesh_bin`; the mesh ID is the file attribute
`birth_mesh_id`). Stock tallies and scores are unchanged, and no random
numbers are consumed (no physics change).

P1 tag semantics:

- `birth_mesh_bin` is `get_bin(p.r_born())` on the birth mesh, evaluated
  when the fission site is banked. It is the 0-based flat RegularMesh bin
  `ix + nx*(iy + ny*iz)` (x fastest; the same numbering as the TFM-A
  MeshFilter/MeshBornFilter axes) of the birth position of the neutron that
  created the site, or -1 outside the mesh. It is the creating (parent)
  neutron's birth bin, not the bin of the site itself, so the pair
  (`birth_mesh_bin`, bin of `site.r`) is a parent-to-child transition.
- The birth position restarts for (n,xn) secondaries and split particles
  (`Particle::from_source` resets `r_born`), exactly as for
  `MeshBornFilter`: a site created by such a neutron carries the bin of the
  (n,xn) or split point.
- Prompt/delayed type and time are stock `source_bank` fields, not new tags:
  `delayed_group` (0 = prompt, 1..6 = family) and `time`. In eigenvalue
  mode `time` is the absolute emission time accumulated across generations
  (the creating neutron's clock at the fission, plus the sampled precursor
  delay for a delayed site, carried from each source site into the next
  generation). It is not a fission-to-fission time. On the P1 tagged
  statepoint (`00runs/tfm_b_p1/2026-10-01/tfm_b/statepoint.150.h5`) it
  spans 4.7e-3 s to 225.8 s (median 1.49 s), against Lambda_eff ~ 5.1e-5 s.
  Fission-to-fission time moments come from TFM-B P2.
- The P1 commit tagged continuous-energy runs only (a multigroup
  statepoint held -1 for every site). Clone commit `ca80c2a87` (P1 fixes)
  tags multigroup fission sites from `p.r_born()` as well, requires the
  `birth_mesh_bin` dataset to match the `source_bank` extent on restart,
  writes tags only for eigenvalue source banks (not surface-source or
  `initial_source.h5` files), ignores `<birth_mesh>` with a warning in
  fixed-source mode, and adds the multigroup regression test
  `birth_mesh`.
- Erratum: the P1 run manifest's `tag_semantics` calls the tag a "1-based"
  bin; the tags are 0-based. The manifest is a completed, append-only run
  record and is left unedited.

P1 regression outcome (recorded in the run manifest,
`00runs/tfm_b_p1/2026-10-01/manifest.json`): the TFM-B build's k_eff
sits ~1419 pcm below stock 0.15.3 (1.00892 vs 0.99473, 2-sigma fail),
and the clean develop-base build — no tagging code, `3cded0fbe` —
reproduces the TFM-B build (final source banks byte-identical; k_eff and
Lambda_eff within 1.5e-14 relative, OpenMP reduction order; beta_eff
identical), attributing the offset to pre-existing upstream drift between
0.15.3 and develop, not to the tagging commit. The offset is recorded and
not investigated (owner decision).

Correction (2026-10-02): stock 0.15.3 does ship IFP. `ifp_n_generation` and
the `ifp-*` scores are in `/usr/local/lib/libopenmc.so`; the P1 check
grepped only the 106 KB launcher `/usr/local/bin/openmc`. A stock run
returns IFP Lambda_eff and beta_eff on this deck. The P1 manifest's
`binaries.stock.ifp_capable: false`, its `ifp_note`, and the "no IFP"
clause of its interpretation are therefore wrong (left unedited, as above).
The P2 gate's Lambda_eff reference is still the IFP route on the
develop-based build: the clean develop base (`3cded0fbe`) for neutrality and
in-run IFP on the TFM-B build. The reason is that the project baseline is
the develop branch, not that 0.15.3 lacks IFP. Stock 0.15.3 stays a
smoke-test comparator only.

## TFM-B P2 status (2026-10-02)

TFM-B P2 adds the fission-to-fission time moments. Every result below is
solid-fuel, zero-flow TRIGA workflow verification (see "What it does not
do"), and the TFM keeps WP5's bounded role. The gates were evaluated as
specified in TASK-20261001-02 (addendum D) and were not tuned. The G1
refinement sub-check and G2 below are the original definitions. On
2026-10-02, after these results were known, the owner redefined both (see
"TFM-B gate redefinitions" below). Owner items are listed at the end of
this section.
Numbers are cited by artifact and key; `AR` stands for the run tree
`00runs/tfm_b_p2/2026-10-02/analysis_run/` (local, gitignored).

### Clone commits (`~/git/openmc`, branch `tfm-tallies`, base `3cded0fbe`)

- `342a2736d`, "Add lifetime moment tally filter for TFM time moments":
  `LifetimeMomentFilter` (XML type `lifetimemoment`, element
  `<order>N</order>`), a functional-expansion filter with `N + 1` bins of
  weight `tau^n`, `n = 0..N`. `tau = Particle::lifetime()` is the time in
  seconds since the particle was started from its source site; in
  eigenvalue mode that site is the fission site that produced the neutron.
  Combined with `MeshBornFilter x MeshFilter` and `nu-fission`,
  `prompt-nu-fission` or `delayed-nu-fission` (with `DelayedGroupFilter`),
  bins 1 and 2 are the first and second fission-to-fission time moments of
  the fission matrix (units score x s and score x s^2), and bin 0 is the
  matrix itself from the same events (weight exactly 1). The filter
  composes with any score and leaves transport unchanged.
  - Estimator: the weight varies along a track, so the default track-length
    estimator is replaced by a collision estimator. An explicit analog
    estimator, or one required by another filter (e.g. `EnergyoutFilter`),
    is kept; an explicit track-length estimator is an error.
  - Restart semantics: `tau` restarts from zero for (n,xn) secondaries and
    split particles, the same notion of birth as `MeshBornFilter`.
    `7fccc8a50` documents this as a limitation, shared with
    `MeshBornFilter`, `CellBornFilter` and the IFP lifetime, that biases the
    moments of order one and higher low.
  - Bundled upstream fix: `score_fission_eout()` applied the product of the
    filter weights twice when scoring delayed fission neutrons with a
    `DelayedGroupFilter` (before calling `score_fission_delayed_dg()` and
    again inside it). Any filter with non-unit weights (e.g.
    `EnergyFunctionFilter`, the polynomial expansion filters) was weighted
    twice in that path, and lifetime-moment weights would have scored
    `tau^(2n)`. The score is now passed without the weights. Splitting this
    fix into its own commit is deferred to PR preparation (REV-342a273-01,
    `7fccc8a50` message).
  - API: `openmc.LifetimeMomentFilter` (XML/HDF5 round trip, dataframe
    column `lifetimemoment`), `openmc.lib.LifetimeMomentFilter` (`order`
    property), C API `openmc_lifetime_moment_filter_get_order` /
    `_set_order`. Tests: Catch2 cases, Python unit tests, and the
    data-independent regression test `lifetime_moment` (one-group infinite
    medium against `M_n = Sigma_x n! / (Sigma_a^(n+1) v^n)`, collision and
    analog estimators, fixed-source and eigenvalue mode, within four
    standard deviations).
- `ca80c2a87`, P1 fixes (birth-mesh tagging edge cases, multigroup tags;
  see the P1 bullets above).
- `7fccc8a50`, "Lifetime moment filter follow-ups": `Tally::check_estimator()`
  switches a run-time tally (e.g. created through `openmc.lib`) with a
  `LifetimeMomentFilter` and the default track-length estimator to the
  collision estimator with a warning, as for `tallies.xml`; documentation
  fixes; the fixed-source case of `lifetime_moment` emits its source over
  1 ms, so that using the absolute time instead of the time since birth
  fails it.

Build: `~/git/noisedt-sim/openmc/bin/openmc` prints `0.16.1-dev52`, commit
`7fccc8a5056fbe8c4421aaf4464e59dbdbbca024`; executable sha256 `c9cf7cfe...`,
`libopenmc.so` sha256 `e603ca1e...`; Python package
`0.16.1.dev52+g7fccc8a50` installed from the clone (`AR/manifest.json`:
`openmc_binary`, `openmc_python_package`, `openmc_clone`).

### Tool `tools/tfm_b.py` (repo commit `5d4d277`; revised at `45e7393`, `108ec3f`, `d8e23daf` and `c45681fa`)

Subcommands (`.venv/bin/python tools/tfm_b.py <cmd> --help`):

| subcommand | does |
|---|---|
| `generate` | eigenvalue run directory: deck geometry/materials unchanged, settings = deck + `ifp_n_generation` + seed, `tallies.xml` (exchange mesh A 8x8x4 plus gate meshes R1/R2) and `tfm_b_spec.json`; `--mesh-override` for sensitivity runs |
| `run` | runs a named OpenMC executable (`--openmc-binary`, no default) in the run directory -> `run_stdout.log`, `run_info.json` |
| `export` | statepoint -> `tfm_b_matrices.npz` + `.h5` + `manifest.json` |
| `analyze` | seed-replica exports -> `analysis.json`, `analysis.md`, `gates.json` (`--no-gates` for sensitivity runs) |
| `fixed-source-check generate` / `analyze` | fixed-source time-dependent check (t = 0 source from the eigenvalue source bank, `create_fission_neutrons = False`) |
| `pk-transient` | TFM kinetics vs point kinetics: inhour roots and time domain |
| `self-test` | one-bin identities of the kinetics/alpha code (no data) |
| `summarize` | top-level `manifest.json` linking a run tree |

Later changes to this tool and to `tools/tfm_a.py` and `tools/tfm_b_p3.py`
(card TASK-20261124-03 P4, `8ad86144`; no transport and no record of
record changes):

1. `tfm_b.py summarize` (and so `tfm_b_p3.py summarize`) raises
   `ValueError` (exit 2) for a root that is not a directory or a tree
   with no `run_info.json` below it, before it writes or creates anything
   (T1). It had created the manifest's directory first.
2. `tfm_a.py generate` refuses (exit 2) a `--deck-dir` that lacks
   `geometry.xml`, `materials.xml` or `settings.xml` (T2).
3. `tfm_b_p3.py analyze` writes `analysis.md` when a column statistic has
   no `mean` (an aggregate with a zero-share column): the cell reads `-`
   (T3). An aggregate with every mean gives the same `analysis.md` as
   before.
4. `d8e23daf` (2026-10-02, backlog nits) removed a duplicate
   `_birth_fraction` of `tfm_b.py`, and `c45681fa` (2026-11-08) made the
   fixed-source convention text state the bin integral, with a reader that
   accepts both sentences.

Recipe (fresh directories; outputs are append-only, failures exit 2):

```bash
export OPENMC_CROSS_SECTIONS=/opt/OpenMC_DATA/endfb-vii.1-hdf5/cross_sections.xml
T=00runs/tfm_b_p2/<fresh-dir>; B=~/git/noisedt-sim/openmc/bin/openmc
for s in 1 2 3 4 5; do
  .venv/bin/python tools/tfm_b.py generate --deck-dir reactors/TRIGA-OpenMC_v0 --out-dir $T/eig_seed$s --seed $s
  .venv/bin/python tools/tfm_b.py run --run-dir $T/eig_seed$s --openmc-binary $B
  .venv/bin/python tools/tfm_b.py export --run-dir $T/eig_seed$s --out-dir $T/eig_seed$s/export
done
.venv/bin/python tools/tfm_b.py fixed-source-check generate --export $T/eig_seed1/export --out-dir $T/fixed_source
.venv/bin/python tools/tfm_b.py run --run-dir $T/fixed_source --openmc-binary $B
.venv/bin/python tools/tfm_b.py fixed-source-check analyze --run-dir $T/fixed_source \
    --exports $T/eig_seed{1,2,3,4,5}/export --out-dir $T/fixed_source_check
.venv/bin/python tools/tfm_b.py analyze --exports $T/eig_seed{1,2,3,4,5}/export --out-dir $T/analysis \
    --neutrality-manifest 00runs/tfm_b_p2/2026-10-01/neutrality_p1fix/manifest.json \
    --clean-base-statepoint 00runs/tfm_b_p1/2026-10-01/clean_base/statepoint.150.h5 \
    --fixed-source $T/fixed_source_check/fixed_source_check.json
.venv/bin/python tools/tfm_b.py pk-transient --export $T/eig_seed1/export \
    --replicas $T/eig_seed{1,2,3,4,5}/export --out-dir $T/pk_transient
.venv/bin/python tools/tfm_b.py self-test --out $T/self_test.json
.venv/bin/python tools/tfm_b.py summarize --root $T
```

Defaults: 10000 particles, 150 batches, 50 inactive per eigenvalue run;
100000 particles x 20 batches (2e6 histories) for the fixed-source run;
inhour steps -1, -0.5, +0.1, +0.3, +0.5, +0.8, +1.2, +2, +3 $ and time
cases +0.5 $ / 10 s and +2 $ / 0.1 s.

Changes after `5d4d277`:

- `45e7393` moves the provenance helpers into the shared module
  `tools/tfm_provenance.py`, which `tools/tfm_a.py`, `tools/tfm_b.py` and
  `tools/tfm_b_p3.py` all import. The helpers cover file hashes,
  timestamps, git/clone context, exporter identity, the OpenMC executable
  and `libopenmc` record, the cross-section record, append-only refusal,
  atomic writes and the round-trip diff. The `openmc_binary` record in
  `run_info.json` and the export manifests now carries the TFM-A fields
  `version_string` and `mtime_local` (executable and `libopenmc`; see
  `docs/TFM_NORMALIZATION_ORIENTATION.md` section 9). It keeps the UTC
  `mtime` fields that the neutrality check compares. Every P2/P3 run
  cited here predates `45e7393`, so their records lack the two new
  fields. TFM-A output is unchanged.
- ARPACK Perron solves (`perron_pair`, `perron_value`; used for more than
  400 states, i.e. the R1 and R2 meshes) start from the ones vector instead
  of a random vector. `analyze` and `pk-transient` are therefore bitwise
  reproducible at a fixed thread count only. A different BLAS thread count
  changes results at round-off level (`00runs/tfm_b_p3/2026-10-02/canonical/manifest.json`
  `threads.note`, `comparison.attribution.note`).
- `_inhour_bracket` brackets negative reactivity with the smallest decay
  constant among families with `beta_i > 0`.
- `108ec3f` applies the owner's G1 refinement and G2 redefinitions to
  `analyze` ("TFM-B gate redefinitions" below).

### Run tree

`AR/` (summary `AR/manifest.json`, `phase` "TFM-B P2"):

- `eig_seed1` .. `eig_seed5`: eigenvalue replicas, seeds 1-5, 10000/150/50,
  `ifp_n_generation` 10, each with `export/`. Meshes (`eig_seed1/export/manifest.json`
  `meshes`): A = 8x8x4 over [-90,90]^2 x [-40,40] cm (TFM-A exchange mesh,
  decision 5); R1 = 10x10x10 and R2 = 14x14x14 over [-26,26]^2 x [-40,20]
  cm. The seed-1 source bank lies inside every mesh
  (`statepoint_source_bank_coverage`: `outside_R1` 0, `outside_R2` 0).
- `sensitivity_seed1` + `sensitivity_analysis/`: seed-1 sensitivity run with
  A overridden to 12x12x6 over [-27,27]^2 x [-40,20] cm and R2 overridden to
  20x20x20 (called R3 below), analyzed with `--no-gates`.
- `fixed_source/` + `fixed_source_check/`: time-matrix check (i).
- `pk_transient/`: time-matrix check (ii).
- `analysis/`: `analysis.json`, `analysis.md`, `gates.json`;
  `self_test.json`.
- Neutrality runs: `00runs/tfm_b_p2/2026-10-01/neutrality/` and
  `.../neutrality_p1fix/`.
- TFM-A regenerated on the same develop build:
  `00runs/tfm_a/2026-10-02-develop/` (`generation_time_unweighted_s`
  1.3926e-4 s).

### Gate outcomes (`AR/analysis/gates.json`)

Notation (addendum D): `M0, M1, M2` are the total nu-fission moment
matrices `(dest, born)`, `s = rowsum(M0)/sum(M0)`, `G0 = M0 diag(1/s)`,
`k_TFM` its Perron root, `psi_dag` its left Perron vector; sigmas are the
sample standard deviation over the five replicas (single-run sigma).

- **G1, primary (decision 6): PASS on R1** (`G1.primary_pass` true).
  `Lambda_TFM(R1) = psi_dag . rowsum(M1) / (k_TFM psi_dag . rowsum(M0))`
  = 5.181e-5 s against `Lambda_IFP` = 5.119e-5 s on seed 1, z = 0.83
  (`G1.value`, `G1.reference`, `G1.z`; sigma 7.49e-7 s combines
  `sd_TFM` 1.76e-7 s and `sd_IFP` 7.28e-7 s).
  **Refinement sub-check (added by the orchestrator), original 1-sigma
  rule: FAIL** (`G1.refinement_R2_vs_R1.pass` false, hence `G1.pass`
  false). The owner later replaced this rule with a 1% relative limit,
  which R1 passes (-0.67%; "TFM-B gate redefinitions" below).
  `Lambda_TFM(R2) - Lambda_TFM(R1)` = -3.47e-7 s against the 1-sigma bound
  1.76e-7 s (2.0 sigma). The paired replica-mean difference R2 - R1 is
  -3.04e-7 +/- 1.1e-8 s (`paired_replica_mean_difference`, `paired_se`):
  a systematic mesh-convergence effect, not noise. Convergence of
  `Lambda_TFM/Lambda_IFP - 1` on seed 1:

  | mesh | bins | excess over IFP | source |
  |---|---|---|---|
  | A | 8x8x4 | +7.6% (replica mean +7.7%) | `G1.diagnostics.exchange_mesh_A_bias` |
  | A (sensitivity) | 12x12x6 | +1.9% | `sensitivity_analysis/analysis.json` `replicas[0].meshes.A.lambda_TFM_over_IFP` |
  | R1 | 10x10x10 | +1.21% | `G1.relative_difference` |
  | R2 | 14x14x14 | +0.53% | `G1.diagnostics.per_mesh_ratio_Lambda_TFM_over_IFP.R2.values[0]` |
  | R3 | 20x20x20 | +0.34% | `sensitivity_analysis/analysis.json` `replicas[0].meshes.R2.lambda_TFM_over_IFP` |

  R3 - R2 is 0.55 sigma. The Richardson extrapolation from R1 and R2
  (order 2, mesh ratio 1.4) lands at -0.18% from IFP
  (`richardson_diagnostic.p2_over_IFP_minus_1`, diagnostic only). Reading
  (card): the moment route converges to IFP Lambda_eff as the importance
  is resolved, and R1 is not converged to within its 0.34% statistical
  sigma. Diagnostics: replica-mean test z = 1.86 (pass), paired test
  z = 2.07 (fail) (`G1.diagnostics.replica_mean_test`, `.paired_test`).
  Ungated context: `Lambda_fwd/Lambda_IFP` = 1.128 on A, TFM-A ell/k over
  `Lambda_IFP` = 2.72 (`G1.diagnostics.context_not_gated`).
- **G2, prompt alpha (original renewal-root definition): undetermined on
  R1** (`G2.pass` false, `pass_note` "undetermined -> FAIL"). The owner
  later redefined G2 as point-kinetics alpha from the TFM's own parameters,
  which passes. The renewal root is now a diagnostic ("TFM-B gate
  redefinitions" below). The elementwise-exponential renewal
  model `rho_dom(G0p ./ (1 + alpha T_p)) = 1` has its dominant root bounded
  above the pole of its slowest element, `-1/max T_p` = -103.5 /s on R1
  (`G2.per_mesh.R1.prompt_alpha_diagnostics.pole_per_s`; that element
  carries 5.0e-7 of the production, `slowest_element.G_share`). No root
  exists near the bulk prompt mode, which the card places near -225 /s.
  On A, where the slowest-element pole is -253.7 /s: `alpha_TFM` =
  -208.0 /s against `alpha_PK` from the TFM's own parameters -209.5 /s
  (-0.7%) and against `alpha_PK(IFP)` -235.8 /s (-11.8%, parameter
  differences; `b_beta_TFM_over_IFP` 0.954, `b_lambda_TFM_over_IFP`
  1.076). The linearized alpha on R1, -222.8 /s, equals
  `alpha_PK(TFM params)` -222.8 /s to 4e-5 relative
  (`G2.per_mesh.R1.linearized_vs_PK_TFM_params_rel`).
- **G3 (diagnostic, never pass/fail):** global
  `R = M0 M2 / (2 M1^2)` = 4.72 +/- 0.07 (replica mean and sd,
  `G3.per_mesh.A.R_total_global`), against 1 for a pure exponential: the
  time kernel is strongly non-exponential (long reflector/pool tail). The
  kernel form is chosen from the fixed-source transfer-function comparison
  below, not from R.
- **G4, neutrality: PASS** (`G4.pass`). The replicas ran on the build of
  the passing neutrality manifest
  `00runs/tfm_b_p2/2026-10-01/neutrality_p1fix/manifest.json`
  (`same_build_as_manifest` true for all five); seed 1 against the
  clean-base reference `00runs/tfm_b_p1/2026-10-01/clean_base/statepoint.150.h5`:
  `source_bank` bitwise identical, relative differences k_combined 5.8e-15,
  Lambda_eff 5.4e-15, beta_eff 0 (`G4.seed1_vs_clean_base`).
- **G5 (decision-4 evidence): P3 triggered.** Type-blind
  `beta_TFM = psi_dag . rowsum(D) / psi_dag . rowsum(M0)` on R1 is
  0.006471 against `beta_IFP` 0.007070 (replica means), a -8.5% gap of
  -6.1 pooled sigma (`G5.per_mesh.R1`; A gives -8.6%, -6.1 sigma). The
  gap exceeds 2 sigma, so by the owner rule P3 adds
  `DelayedGroupBornFilter` (`G5.statement`).

### Time-matrix check (i): fixed-source time-dependent (`AR/fixed_source_check/fixed_source_check.json`)

Source: the 10000 seed-1 source-bank sites (66 delayed) with `time = 0`
(`source_file`); fixed-source mode, `create_fission_neutrons = False`,
2e6 histories (`histories`).

- Containment (implementation check): `sum A = M0` to 9.7e-15 relative per
  element and 1.7e-14 globally (`containment.*.sum_A_vs_M0_max_rel`);
  every element and the global moments lie inside the time-bin bounds
  (`containment.pass` true; the closest approach,
  `per_element_edges_A.worst_violation_rel` = -0.013, is on the inside).
  (n,xn) secondaries, which restart `p.lifetime()` but not `p.time()`, are
  3.3e-4 per source neutron (`containment.secondaries`), with no visible
  break of the bounds (`per_time_bin_edges_B.n_bins_below_lower_bound` 0).
- Eigenvalue vs fixed-source moments (semantics check): global mean time
  5.771e-5 s (fixed source) against 5.730e-5 s (replica mean), z = 1.84;
  dominant element 4.019e-5 s against 4.019e-5 s, z = 0.006
  (`eigenvalue_consistency.*.vs_replica_mean_se`; pass).
- Kernel adequacy against the binned transfer function `F(omega)/F(0)`,
  `F(omega)` under the `exp(+i omega t)` convention, 0.1-1e4 rad/s
  (`kernel_adequacy`). `F` is the bin integral (uniform density inside each
  bin; midpoint limit for `|omega dt| <= 1e-8`) that the analysis computes
  and now records; exports written earlier carry the point-sample sentence
  `F(omega) = sum_j A_j exp(-i omega t) / sum_j A_j` and are still accepted. TFM-C's
  records still carry that sentence, though its binned kernels are uniform
  within each bin (`docs/TFM_NORMALIZATION_ORIENTATION.md`, 10.6). Maximum complex relative
  error, reached at 1e4 rad/s: exponential kernel 14.2% globally and
  2.6% for the dominant element; moment-matched gamma kernel 22.6% and
  7.0%, worse in both. Over the 32 elements with more than 0.5% of the
  production (85% in total), the production-weighted mean error is 7.7%
  (exponential) and 12.5% (gamma) (`elements_share_gt_0p5pct`). The
  binned per-element kernel is exported as the reference time distribution
  (`fixed_source_check/fixed_source_kernel.npz`).
  - **Corrected in TFM-C P5** (see "P5", "Corrections to the TFM-B P2
    kernel-form reading"). This ranking is open-loop and taken at
    1e4 rad/s; it does not hold inside the band, where the closed loop
    amplifies kernel errors. There the two-moment kernel is closer to the
    M1-matched binned kernel than the exponential one at every point of
    the reporting grid, by a factor of 3.2 at 100 rad/s and a factor of 16 at 1e3 rad/s. The
    raw uniform-in-bin histogram is not a reference either: it overstates
    the element mean times by +0.889% (production-weighted, P2a), which
    the closed loop turns into 5.3e-3 at 100 rad/s.

### Time-matrix check (ii): point-kinetics TRIGA rod transient (`AR/pk_transient/pk_transient.json`, `.md`)

Steps are absolute rho = dollars x `beta_IFP` of seed 1 (0.006777), each
model also reported in its own dollars; the primary comparison is TFM vs PK
built from the TFM's own parameters (`beta_TFM`, `Lambda_TFM`, family
fractions), with PK(IFP) as the total. Inhour roots (`meshes.<m>.inhour`):

- TFM vs PK(TFM params): within 0.12% from -1 $ to +0.8 $ on A and R1; at
  +2 $, +2.2% (A) and +4.5% (R1); at +3 $, +3.2% (A) and +7.1% (R1).
  The one-bin model-form term alone (`rho = sT(1-beta)/(1+sT) + ...` against
  `s Lambda + ...`, `model_form`) is +1.9% at +2 $ and +2.6% at +3 $.
- TFM vs PK(IFP): dominated by the type-blind beta deficit until P3, e.g.
  +14.7% at +0.5 $ and +37.4% at +0.8 $ on A
  (`discrepancy_bound.A.inhour_TFM_vs_PK_IFP_max_abs_rel` 0.374).
- Time domain (`discrepancy_bound`, `meshes.<m>.time_domain`): +0.5 $ over
  10 s, TFM vs PK(TFM params) 0.45% (A) / 1.1% (R1), vs PK(IFP) 45% /
  44%; +2 $ over 0.1 s, TFM vs PK(TFM params) 35% (A) / 90% (R1), vs
  PK(IFP) 11% / 180%. Above prompt critical the inhour-root difference
  compounds over the window.
- Self-test (`self_test.pass` true): one-bin alpha identity to 3e-15,
  inhour matrix vs one bin to 6e-14.

### Open for owner acceptance

1. **Resolved (owner, 2026-10-02).** G1: the refinement sub-check is now a
   1% relative limit, and R1 stays the gate mesh. R1 passes ("TFM-B gate
   redefinitions" below).
2. **Resolved (owner, 2026-10-02).** G2: redefined as point-kinetics alpha
   from the TFM's own parameters. The governing verdict is in P3 (type-resolved
   beta on R1), and the renewal root is a diagnostic ("TFM-B gate
   redefinitions" below).
3. G5: P3 (`DelayedGroupBornFilter`) is triggered by the owner rule; the
   PK(IFP) discrepancies of check (ii) are to be re-run after P3 (done:
   "TFM-B P3 status" below).
4. Kernel form: the exponential kernel outperforms the moment-matched gamma
   kernel but leaves 14.2% global error at 1e4 rad/s; the binned kernel is
   the reference. (Corrected in TFM-C P5: that ranking does not hold in
   band, and the raw binned kernel is not a reference; see "P5",
   "Corrections to the TFM-B P2 kernel-form reading".)
5. Independence: all roles ran as the same model family (claude), so the
   balanced-tier family-diversity rule is not satisfied (card addendum F).

## TFM-B P3 status (2026-10-02)

TFM-B P3 resolves the fission matrices by the birth type of the neutron
(prompt-born, or emitted by a precursor of delayed family 1..6), because
the P2 type-blind `beta_TFM` missed IFP `beta_eff` by -8.5% (G5, card
addendum E). As for P2, every result is solid-fuel, zero-flow TRIGA
workflow verification, and the gates were not tuned. The G6 criterion
below is the original seed-1 definition. On 2026-10-02, after the results
were known, the owner moved G6 to the pooled replicas and added a
type-resolved G2 to this analysis ("TFM-B gate redefinitions" below).
Owner items are listed at the end. `AR3` stands for the run tree
`00runs/tfm_b_p3/2026-10-02/analysis_run/` (local, gitignored); numbers are
cited by artifact and key. The record of reference for the P3 analysis
and point-kinetics outputs is now `00runs/tfm_b_p3/2026-10-02/canonical/`
("Tool provenance" below). Its verdicts are identical to those of `AR3`.

### Clone commit `1f95c65b9` (`~/git/openmc`, branch `tfm-tallies`)

"Add delayed group born filter" (18 files, +761/-3):

- `DelayedGroupBornFilter` (XML type `delayedgroupborn`, `<bins>` = list of
  birth delayed groups, distinct, in `[0, MAX_DELAYED_GROUPS]`) bins a tally
  event by the delayed group of the source site the scoring particle
  started from: 0 = born prompt, g = 1..6 = delayed neutron of precursor
  family g. In eigenvalue mode the source sites are the previous
  generation's fission sites, so with `MeshBornFilter x MeshFilter` and
  `nu-fission`, `prompt-nu-fission` or `delayed-nu-fission` (with
  `DelayedGroupFilter`) it gives the fission matrix of the neutrons of each
  birth group: the transfer of the neutrons emitted by each family, which
  `DelayedGroupFilter` (production by precursor group) cannot give. The
  group is constant along a history, so the filter works with every score
  and estimator; it has its own `FilterType`, so the delayed-group score
  restrictions do not apply to it.
- Storage: the filter reads a dedicated member
  `ParticleData::delayed_group_born()`, set only in
  `Particle::from_source()` from the site's `delayed_group`. It does not
  read `Particle::delayed_group()`, which multigroup
  `create_fission_sites()` (`physics_mg.cpp`) overwrites at every fission
  collision; in continuous-energy mode `from_source()` is the only writer
  and the two members are equal. Other users of `delayed_group()` (IFP,
  surface-source and collision-track banking, restart output) are
  unchanged.
- Limitation: `create_secondary()` and `split()` bank sites with the
  default delayed group 0, so (n,xn) secondaries and weight-window split
  copies of a delayed neutron count as prompt-born (the same notion of
  birth as `MeshBornFilter`, `CellBornFilter` and `LifetimeMomentFilter`).
  Sites are not changed, so transport and the IFP data are unaffected.
  External source particles are prompt-born.
- API and tests: `openmc.DelayedGroupBornFilter` (XML/HDF5 round trip,
  dataframe column `delayedgroupborn`), `openmc.lib.DelayedGroupBornFilter`;
  Catch2 and Python unit tests; the data-independent regression test
  `delayed_group_born` (infinite multigroup medium, four energy groups,
  three delayed groups, each birth group confined to its own energy group,
  so the tally by birth group x energy group must be diagonal for any
  random-number sequence). Per the card's P3 execution record, a mutation
  reading `delayed_group()` fails it by about 12 sigma.

Build: `~/git/noisedt-sim/openmc/bin/openmc` prints `0.16.1-dev53`, commit
`1f95c65b97d0fc14cfaf0b358ad8058e56f84bd8`; Python package
`0.16.1.dev53+g1f95c65b9` installed from the clone (`AR3/manifest.json`
`openmc_binary`, `openmc_python_package`; five commits since base
`3cded0fbe` in `openmc_clone.commits_since_base`, `dirty_tracked` false).

Neutrality (`00runs/tfm_b_p3/2026-10-02/neutrality/manifest.json`, `pass`
true; produced by `neutrality/neutrality_p3a.py`, kept with its outputs):
the clean-base inputs, with and without an added
`[DelayedGroupBorn(0..6), MeshBorn, Mesh] x nu-fission` tally on the 8x8x4
mesh, reproduce the clean-base `source_bank` bitwise, with relative
differences k_combined 1.3e-14, Lambda_eff 1.2e-14 and beta_eff 0 (`checks`;
tolerance 1e-12). Delayed-born neutrons cause 0.715% of the production
(`results.born.delayed_group_born_tally.production_fraction_delayed_born`)
while they are 0.66% of one final source bank
(`final_source_bank_composition.fraction_delayed`, 66 of 10000 sites): the
importance excess that the type-blind beta misses.

### Tool `tools/tfm_b_p3.py` (repo commit `bfeb4f8`; revised at `45e7393` and `108ec3f`)

Imports `tools/tfm_b.py` (P2) and never modifies it. Subcommands
(`.venv/bin/python tools/tfm_b_p3.py <cmd> --help`):

| subcommand | does |
|---|---|
| `generate` | eigenvalue run directory: the P2 tallies on A and R1 (R2 omitted) plus the born-type tallies (`--born-meshes`, default `A,R1`; A required) and `tfm_b_spec.json` |
| `run` | `tfm_b.py run` (same `run_info.json`) plus peak child RSS -> `run_memory.json` |
| `export` | statepoint -> `tfm_b_matrices.npz`/`.h5` + `manifest.json`: every P2 array plus the born-type arrays, birth fractions, per-birth transfers, column statistics (`docs/TFM_NORMALIZATION_ORIENTATION.md` section 11) |
| `analyze` | seed-replica exports -> `analysis.json`, `analysis.md`, `gates.json` (G6; G2 since `108ec3f`) |
| `pk-transient` | type-blind and type-resolved TFM kinetics vs point kinetics: inhour roots on every `--meshes` entry (default `A,R1`), time domain on `--time-domain-meshes` (default `A`) |
| `self-test` | closed-form checks of the type-resolved numerics (no data) |
| `summarize` | top-level `manifest.json` of a run tree |

Born-type tallies (collision estimator, first filter slowest):
`bt_nu`/`r1_bt_nu` `[DelayedGroupBorn(0..6), MeshBorn, Mesh] x
[nu-fission, prompt-nu-fission]`; `bt_del`/`r1_bt_del` the same `x
DelayedGroup(1..6)` with `delayed-nu-fission`; `bt_abs` `[DelayedGroupBorn,
MeshBorn, Mesh, LifetimeMoment(2)] x absorption` (mesh A only);
`r1_del_rowmom` `[Mesh, DelayedGroup, LifetimeMoment(2)] x
delayed-nu-fission` (per-family time-moment rows on R1 for the
type-resolved Lambda). Tally memory per run is 1.79e9 bytes, 1.47e9 of it
P3 (`eig_seed1/export/manifest.json` `tally_memory.bytes`, `.p3_bytes`).

Recipe (fresh directories; outputs are append-only, failures exit 2):

```bash
export OPENMC_CROSS_SECTIONS=/opt/OpenMC_DATA/endfb-vii.1-hdf5/cross_sections.xml
T=00runs/tfm_b_p3/<fresh-dir>; B=~/git/noisedt-sim/openmc/bin/openmc
for s in 1 2 3 4 5; do
  .venv/bin/python tools/tfm_b_p3.py generate --deck-dir reactors/TRIGA-OpenMC_v0 --out-dir $T/eig_seed$s --seed $s
  .venv/bin/python tools/tfm_b_p3.py run --run-dir $T/eig_seed$s --openmc-binary $B
  .venv/bin/python tools/tfm_b_p3.py export --run-dir $T/eig_seed$s --out-dir $T/eig_seed$s/export
done
.venv/bin/python tools/tfm_b_p3.py analyze --exports $T/eig_seed{1,2,3,4,5}/export --out-dir $T/analysis \
    --neutrality-manifest 00runs/tfm_b_p3/2026-10-02/neutrality/manifest.json \
    --p2-gates 00runs/tfm_b_p2/2026-10-02/analysis_run/analysis/gates.json
.venv/bin/python tools/tfm_b_p3.py pk-transient --export $T/eig_seed1/export \
    --replicas $T/eig_seed{1,2,3,4,5}/export --out-dir $T/pk_transient \
    --p2-pk 00runs/tfm_b_p2/2026-10-02/analysis_run/pk_transient/pk_transient.json
.venv/bin/python tools/tfm_b_p3.py self-test --out $T/self_test_p3.json
.venv/bin/python tools/tfm_b.py self-test --out $T/self_test_tfm_b.json
.venv/bin/python tools/tfm_b_p3.py summarize --root $T
```

`pk-transient --npz-uncompressed` (TASK-20261128-01 P2, accepted default of
the card's owner question 6, 2026-11-28) writes `pk_transient_curves.npz`
with stored members (`np.savez`) instead of deflated ones, so the gateway
accepts it as a numeric output on sync-back; `pk_transient.json` then holds
`curves.compressed` false beside the file's sha256. Without the option
`pk_transient.md` and the npz are byte-identical to before, and
`pk_transient.json` differs only in the tool's own sha256 block; the
curves' members and values are the same either way.

Defaults as P2 (10000 particles, 150 batches, 50 inactive; `analyze
--primary-seed 1`; inhour steps -1, -0.5, +0.1, +0.3, +0.5, +0.8, +1.2, +2,
+3 $; time cases +0.5 $ / 10 s and +2 $ / 0.1 s).

### Run tree

`AR3/` (summary `AR3/manifest.json`, `phase` "TFM-B P3"):

- `eig_seed1` .. `eig_seed5`: eigenvalue replicas, seeds 1-5, 10000/150/50,
  each with `export/`; meshes A = 8x8x4 over [-90,90]^2 x [-40,40] cm and
  R1 = 10x10x10 over [-26,26]^2 x [-40,20] cm (`eig_seed1/export/manifest.json`
  `meshes`). Wall time 549-576 s per run and peak RSS 2.83e9 bytes
  (`runs.<seed>.wall_time_s`, `peak_rss_bytes`).
- `analysis/`: `analysis.json`, `analysis.md`, `gates.json`.
- `pk_transient/`: `pk_transient.json`, `.md`, `pk_transient_curves.npz`.
- `self_test_p3.json` (`summary.pass` true, max relative error 3.3e-16),
  `self_test_tfm_b.json`.
- Neutrality: `00runs/tfm_b_p3/2026-10-02/neutrality/`.

Tool provenance (resolved). The `AR3` artifacts record three
`sha256_at_import` values for `tools/tfm_b_p3.py`
(`00runs/tfm_b_p3/2026-10-02/reprov/manifest.json` `original_tool_sha256`):

- `eig_seed1/tfm_b_spec.json` records `0a5cbfa0...`.
- `eig_seed2`..`5/tfm_b_spec.json`, the five `export/manifest.json` and
  `analysis/analysis.json` record `13933aca...`. These are uncommitted
  working versions, and their sources cannot be recovered
  (`not_reproducible.intermediate_tool_sources`).
- `pk_transient/pk_transient.json` and `AR3/manifest.json` record
  `fa550989...`, the file committed at `bfeb4f8`.

Two later trees tie the P3 numbers to committed code without new
transport:

- **`reprov/`: committed tools reproduce the P3 inputs and exports**
  (`00runs/tfm_b_p3/2026-10-02/reprov/manifest.json`, `conclusion.reproduced`
  true). The tools are `tools/tfm_b_p3.py` at `bfeb4f8` and `tools/tfm_b.py`
  at `5d4d277` (`committed_tools`).
  - `generate` rewrites the four run inputs of every seed byte-identical to
    the inputs the statepoints were run with
    (`per_seed.<N>.inputs_byte_identical_to_run_inputs`).
  - Re-exporting the five original statepoints gives `npz` and `h5` files
    that are byte-identical, 65 of 65 arrays bitwise per seed
    (`per_seed.<N>.export_npz`, `.export_h5`). The export manifests differ
    only in provenance fields.
  - The re-analysis reproduces `analysis.md` byte for byte and every gate
    verdict.
  - `analysis.json` and `gates.json` differ only on R1-mesh quantities, and
    only within the tool's own run-to-run ARPACK noise
    (`downstream["analysis/gates.json"]`, `nondeterminism.finding`). That
    noise came from the random ARPACK start vector, which `45e7393` removed
    (tool section above).
- **`canonical/`: record of reference**
  (`00runs/tfm_b_p3/2026-10-02/canonical/manifest.json` `statement`). It
  holds the P3 `analysis/` and `pk_transient/`, regenerated from the
  `reprov/` exports by the tools committed at `6c2a53a` (`tools`:
  `tfm_b.py`, `tfm_b_p3.py`, `tfm_provenance.py` last changed at
  `45e7393`; working tree equal to HEAD).
  - It is deterministic at a fixed thread count. Two independent repeats
    at 12 threads equal it except `generation_date` (`determinism`,
    `threads`). A 36-thread run differs by at most 2.7e-11 absolute
    (`comparison.attribution.note`).
  - Against the original `AR3` outputs (`comparison.table["canonical~orig"]`):
    `analysis.md`, `pk_transient.md` and `pk_transient_curves.npz` are
    byte-identical, and every verdict leaf is identical (`verdicts_identical`).
    Absolute differences are at most 6.8e-11 (`analysis.json`), 1.8e-14
    (`gates.json`, at most 5.1e-10 relative) and 4.8e-10
    (`pk_transient.json`). Larger relative differences occur only on
    quantities that are themselves differences of near-equal values
    (`comparison.attribution.summary`).

The `AR3` numbers quoted in this section are therefore reproduced by
committed tools. Cite `canonical/` for the P3 analysis, and
`gates_v2/` for the redefined gates. The `AR3` `analysis.json` and export
manifests still carry the intermediate hashes and are bound to committed
code only through `reprov/manifest.json`. `tools/tfm_b.py` is `4a2650c1...`
throughout `AR3` (the committed P2 file).

### Type-resolved operator and groupings (`analysis.json` `definitions`)

Born types `t = 0..6`. `M_i^(j)[d, b]` is the production of type-i births
in `d` by type-j births in `b`, per total source neutron: type `i = 1..6`
is `delayed-nu-fission` of family i, and type 0 is `nu-fission - sum_f
delayed-nu-fission_f`, because OpenMC banks a site as delayed with
probability `nu_d/nu_t` (the `prompt-nu-fission` score differs from it by
5.3e-8 relative on A and 2.9e-7 on R1, `born_type.<mesh>.checks.nu_minus_prompt_minus_delayed_max_rel`).
By stationarity the type-i births are the type-i sites banked one
generation earlier, `s^(i)_d = sum_{j,b} M_i^(j)[d, b] / sum(M)`, and
`K[i<-j] = M_i^(j) diag(1/s^(j))` has `s` as an exact right eigenvector
with eigenvalue `sum(M)`. The left Perron vector `psi^(i)_d` is the
importance of a type-i birth in `d`, and

- `beta_TFM,resolved = sum_{i>=1} psi^(g(i)) . P^(i) / sum_i psi^(g(i)) . P^(i)`,
  `P^(i)` the type-i production rows (`definitions.beta_TFM_resolved`);
- `Lambda_TFM,resolved = sum_i psi^(g(i)) . R1^(i) / (k sum_i psi^(g(i)) . R0^(i))`,
  `R_n^(i)` the time-moment rows of type-i production (type-0 row = total
  minus delayed rows).

Groupings `g(i)` (`definitions.groupings`): `pooled` = {prompt-born},
{delayed-born, families 1-6}, the G6 primary per addendum E; `family` =
seven types; `blind` = one type, which reproduces the P2 type-blind
operator (`replicas[0].resolved.R1.blind_vs_P2_typeblind_beta_rel`
-4.4e-16, `blind_vs_P2_lambda_rel` 0.0). Empty columns are kept at zero
(`definitions.empty_columns`; see the orientation spec, section 11.3).

### G6 result (`AR3/analysis/gates.json`, not tuned)

Original criterion (`G6.criterion`): `|beta_TFM,resolved(R1, pooled) -
beta_IFP| <= 2 sqrt(sd_TFM^2 + sd_IFP^2)` on seed 1, `sd` the replica
sample standard deviation (R = 5). The owner later replaced it with the
replica-mean test, which passes: +1.42%, z = 0.92 (the second bullet
below; "TFM-B gate redefinitions" below). The seed-1 test is now a
diagnostic.

- **Seed 1: PASS, marginal.** `beta_TFM,resolved` 0.0072565 against
  `beta_IFP` 0.0067768, +7.08%, z = 1.96 against the bound 2 (`G6.value`,
  `G6.reference`, `G6.relative_difference`, `G6.z`; `G6.sigma` 2.44e-4
  combines `sd_TFM` 1.04e-4 and `sd_IFP` 2.21e-4). Seed 1 has the lowest
  IFP beta of the five replicas (0.006777, 0.007014, 0.007055, 0.007113,
  0.007393; `analysis.json` `aggregates.beta_IFP.values`).
- **Replica means (R1, pooled):** 0.0071711 against 0.0070704, +1.42%,
  z = 0.92; paired z = 0.86 (`G6.diagnostics["R1/pooled"].replica_mean`,
  `.paired`). The family grouping gives the same beta to 5e-8 relative
  (`G6.diagnostics["R1/family"]`).
- **Mesh A (pooled):** replica mean +0.80%, z = 0.52; seed-1 z = 1.93
  (`G6.diagnostics["A/pooled"]`).
- **Type-blind on the same runs:** -8.48% (replica means), z = -6.07
  (`G6.typeblind_same_runs.relative_to_IFP`,
  `G6.diagnostics["R1/blind"].replica_mean.z`), which reproduces P2 G5
  (`p2_reference.G5_per_mesh.R1.relative_gap` -8.48%).
- **Lambda:** `Lambda_TFM(R1)` resolved 5.18119e-5 s against blind
  5.18120e-5 s (resolved/blind - 1 = -2.6e-6) and IFP 5.11941e-5 s (+1.21%,
  z = 0.83) (`lambda_check`). Type resolution does not move Lambda, so the
  P2 G1 outcome and its refinement finding stand.
- Neutrality: PASS (`neutrality.pass`; all five replicas ran the build of
  the passing neutrality manifest, `replica_builds[*].same_build_as_manifest`).

### Per-family split against IFP (R1, replica means)

IFP family values are `beta_IFP x ifp-beta-numerator_i / sum_i`
(`definitions.beta_IFP_by_family`). Pooled grouping from `G6.families`;
family grouping from `analysis.json`
`aggregates.resolved.R1.family.beta_by_family` (ratio computed from the
cited means):

| family | IFP | TFM pooled | pooled/IFP (z) | TFM family | family/IFP |
|---|---|---|---|---|---|
| 1 | 3.124e-4 | 2.497e-4 | 0.799 (-2.52) | 2.624e-4 | 0.840 |
| 2 | 1.2524e-3 | 1.2936e-3 | 1.033 (0.94) | 1.2992e-3 | 1.037 |
| 3 | 1.2508e-3 | 1.2346e-3 | 0.987 (-0.22) | 1.2361e-3 | 0.988 |
| 4 | 2.7149e-3 | 2.7712e-3 | 1.021 (0.56) | 2.7432e-3 | 1.010 |
| 5 | 1.1293e-3 | 1.1439e-3 | 1.013 (0.42) | 1.1835e-3 | 1.048 |
| 6 | 4.105e-4 | 4.782e-4 | 1.165 (1.63) | 4.466e-4 | 1.088 |

Families 2-5 agree within 1 sigma. Family 1 is low (z = -2.52) and
family 6 high (z = 1.63) in the pooled split. The pooled grouping gives all
delayed-born births one importance, so its family split follows the
production split. The family grouping gives each family its own importance
and moves both outliers toward IFP, but its columns are the sparsest (see
the column statistics below). The IFP family values have single-run sd of
7-23% of the mean (family 1 18%, family 6 23%;
`analysis.json` `aggregates.beta_IFP_by_family[*].sd` over `.mean`).

### Delayed/prompt importance ratio

The mean importance of a delayed-born birth over a prompt-born birth
(`definitions.importance_ratio`) is 1.110 on R1 (replica mean, sd 0.016)
and 1.103 on A (`aggregates.resolved.<mesh>.pooled.importance_ratio_delayed_over_prompt`).
By family on R1 (family grouping,
`aggregates.resolved.R1.family.importance_ratio_family_over_prompt`):
1.167, 1.115, 1.112, 1.099, 1.149, 1.037 for families 1-6. The blind
grouping gives 1.001 (one importance for all types). Production per birth
(replica means, `aggregates.resolved.R1.production_per_birth_by_type`) is
0.9948 for prompt-born and 1.03-1.15 for the six delayed families.

### Point-kinetics transient before/after (`AR3/pk_transient/pk_transient.json`, `.md`)

"Before" is the P2 type-blind operator (`models.blind`), "after" the
pooled type-resolved operator (`models.resolved`: prompt-born and
delayed-born states, 52 on A and 1254 on R1, raw columns, prompt time
kernel elementwise exponential with the type-blind `T_p`). The blind model
embedded in the P3 code reproduces `tfm_b.py` to 2.5e-7
(`summary.<mesh>.blind_embedding_vs_tfm_b_max_abs_rel`). Steps are
absolute rho = dollars x seed-1 `beta_IFP` (0.006777). Inhour-root
difference TFM vs PK(IFP), replica means over the five seeds, each replica
against its own IFP parameters
(`meshes.<mesh>.inhour[*].<model>.replica_band["TFM_vs_PK_IFP [total]"]`):

| step [$] | A before | A after | R1 before | R1 after | R1 after sd |
|---|---|---|---|---|---|
| -1 | -1.50% | -1.04% | -1.50% | -1.01% | 0.87% |
| -0.5 | -3.38% | -2.18% | -3.37% | -2.09% | 1.75% |
| +0.1 | +18.32% | +4.23% | +18.20% | +3.41% | 6.18% |
| +0.3 | +24.12% | +3.06% | +23.94% | +1.89% | 9.52% |
| +0.5 | +32.15% | +2.32% | +31.92% | +0.77% | 12.54% |
| +0.8 | +72.52% | +1.27% | +72.61% | -1.46% | 20.97% |
| +1.2 | +42.10% | -6.61% | +51.26% | -4.25% | 18.73% |
| +2 | +3.73% | **-5.92%** | +12.77% | +1.46% | 3.65% |
| +3 | +0.16% | **-4.67%** | +10.57% | +4.77% | 1.90% |

- Type resolution removes the delayed-supercritical discrepancy (e.g.
  +0.5 $ on R1: +31.9% -> +0.8%; +0.8 $: +72.6% -> -1.5%), within the
  replica band.
- **Worse:** prompt-supercritical steps on A (+2 $: +3.7% -> -5.9%;
  +3 $: +0.2% -> -4.7%). The card's reading: A's +7.6% Lambda bias
  (`meshes.A.models.resolved.lambda_TFM_s` 5.508e-5 s against IFP
  5.119e-5 s) no longer cancels the beta deficit once beta is corrected.
  R1, whose Lambda is +1.2% high, improves at +2 $ and +3 $.
- Seed-1 values (`.md` tables, `relative_differences`) differ from the
  replica means because seed 1 has the lowest IFP beta. On R1 at +0.5 $
  the resolved TFM is -15.3% from PK(IFP). Of that, -15.33% is the
  parameter term `PK_TFM_vs_PK_IFP [parameters]`, and the TFM differs from
  PK with its own parameters by +0.024%
  (`meshes.R1.inhour[4].resolved.relative_differences`).
- TFM vs PK(own parameters) after P3, seed 1: within 0.1% from -1 $ to
  +0.8 $; at +2 $ / +3 $, +2.1% / +3.1% (A) and +4.2% / +6.8% (R1), as
  in P2 (model form and spatial/kernel terms).
- Time domain, mesh A only, seed 1 (`summary.A.time_TFM_vs_PK_IFP_max_abs_rel`
  and the `.md` table): +0.5 $ over 10 s, 45.0% -> 31.2%; +2 $ over
  0.1 s, 10.9% -> 76.6% (worse). These compound the seed-1 inhour-root
  differences above over the window.
- **R1 time domain skipped** (`time_domain_skipped.R1`): "skipped for
  compute cost (owner: no compute beyond what the gates need): the
  Richardson h, h/2 integration of the refined operator is the dominant
  cost; P2 showed the time-domain differences are the inhour root
  differences compounded, and the inhour comparison (all steps, replica
  bands) is reported on this mesh".

### Delayed-born column statistics and their limits (`analysis.md`, replica means)

Each run has 1e6 active histories; delayed-born neutrons are 0.646% of
the births (`eig_seed1/export/manifest.json`
`born_type.<mesh>.delayed_born_birth_share` 0.006464). Expected
histories per run by type are 993536 prompt-born and 225, 1166, 1113,
2498, 1031, 431 for families 1-6. On R1 (627 columns with births):

| type | sampled | empty | births in empty columns | total production rel. error |
|---|---|---|---|---|
| prompt | 626 | 1 | 0.000 | 0.0013 |
| family 1 | 166 | 461 | 0.608 | 0.0799 |
| family 4 | 511 | 116 | 0.038 | 0.0239 |
| family 6 | 266 | 361 | 0.395 | 0.0587 |

(families 2, 3, 5: 195-215 empty columns, 12-15% of their births in
them, 3.5-3.7% total error). On A (26 columns) families 1 and 6 have 11
and 6 empty columns (3.1% and 1.7% of their births) and 10.1% and 7.2%
total error. For seed 1 on R1 the median expected number of family-1
histories per sampled column is 0.56, and the birth-weighted median column
relative error is 0.74 (`analysis.json`
`replicas[0].column_statistics.R1["1"]`).

Limits:

- Individual delayed-family columns `G^(j)[:, b]` on R1 are mostly
  zero-or-one-history realizations, so they are not usable element by
  element. Beta and Lambda use only importance-weighted sums over columns,
  which are linear in the columns and unbiased with empty columns kept at
  zero. The well-sampled mesh A is the cross-check (+0.80% against
  +1.42%).
- The total-error column ignores the covariance between bins (the
  statepoint stores only per-bin sums).
- Per-family betas inherit both the sparse family columns and the IFP
  family scatter. Only the pooled total is gated.
- Delayed-born (n,xn) secondaries and split copies are scored as
  prompt-born (clone limitation above).

### Open for owner acceptance

1. **Resolved (owner, 2026-10-02).** G6 is evaluated on the pooled
   replicas and passes: +1.42%, z = 0.92. The seed-1 pass (z = 1.96) is
   now a diagnostic ("TFM-B gate redefinitions" below).
2. **Resolved (owner, 2026-10-02).** P2 G1 refinement: the limit is 1%
   relative, and R1 passes (-0.67%). P3 moves Lambda by -2.6e-6 relative.
3. **Resolved (owner, 2026-10-02).** G2 is redefined as point-kinetics alpha
   from the TFM's own type-resolved parameters on the pooled replicas, and
   it passes on R1 (z = 0.05). The "undetermined" renewal root on R1 stays
   as a diagnostic, and P3 does not change the prompt kernel.
4. Point kinetics: the prompt-supercritical A-mesh steps get worse after
   type resolution (Lambda bias exposed); the R1 time domain was skipped
   for cost.
5. Family-level results (family 1 at 0.80 of IFP in the pooled split) are
   reported, not gated, given the column statistics.
6. **Resolved.** Tool provenance: the committed tools reproduce the P3
   inputs byte-identically and the exports bitwise (`reprov/`).
   `canonical/` is the record of reference, made with committed tools
   ("Tool provenance" under "Run tree" above).
7. **Resolved in part (owner decision 5, 2026-10-02).** The six
   `tfm-tallies` commits since `3cded0fbe` are acceptable, with no squash
   to three: `4d9c5a96c`, `342a2736d`, `ca80c2a87`, `7fccc8a50`,
   `1f95c65b9`, and `238341e8f` ("Make lifetime moment unit test robust to
   OpenMP summation order"). The split of the bundled `score_fission_eout()`
   fix (REV-342a273-01) is still deferred to PR preparation.
8. Independence: all roles ran as the same model family (claude), so the
   balanced-tier family-diversity rule is not satisfied (card addendum F).

## TFM-B gate redefinitions (owner decisions 2026-10-02)

On 2026-10-02 the owner changed three gate criteria **after the P2 and P3
results above were known** (card TASK-20261001-02, "Owner decisions
(2026-10-02, after P2 r2 / P3 r1 review)", items 1-3). These are
post-results changes. The original criteria and their outcomes are still
reported in the sections above, and in the artifacts under
`superseded_1sigma_rule`, `renewal_root_diagnostic` and
`primary_seed_diagnostic`. The reasons follow. The decisions were informed
by the Laureau/CNRS OpenMC TFM methodology (subsection below), and the
supporting artifact values are added here:

- **G1 refinement: systematic mesh-convergence criterion.** The R1 -> R2
  change is a discretization effect, not noise: the paired replica-mean
  R2 - R1 difference is -3.04e-7 +/- 1.1e-8 s, z = -26.6
  (`G1.refinement_R2_vs_R1.paired_z`). A relative convergence limit (1%)
  therefore replaces the comparison against the statistical sigma. The
  1-sigma rule was an orchestrator-added sub-criterion (addendum D.1), not
  an owner decision, and R1 stays the gate mesh.
- **G2: Laureau-style parameters.** Alpha is computed from the kinetics
  parameters the TFM itself yields, `beta_eff` and `Lambda`, in the same
  way that Laureau et al. verify their matrices through `beta_eff` and
  `l_eff`. The elementwise-exponential renewal root has no root near the
  bulk prompt mode on fine meshes (pole limitation, P2 G2 bullet above), so
  it is kept as a diagnostic only.
- **G6: batch-replica statistics.** The uncertainty of a quantity of
  interest is its scatter over independent replicas of the raw matrices.
  The gate therefore compares replica means with standard errors, and the
  seed-1 test is a diagnostic.

The re-analysis ran without new transport, at 12 threads:

- P2: `00runs/tfm_b_p2/2026-10-02/gates_v2/`, from the `AR` exports.
- P3: `00runs/tfm_b_p3/2026-10-02/gates_v2/`, from the `reprov/` exports
  with the `canonical/` arguments.
- Each tree has `manifest.json` and `analysis/{analysis.json,analysis.md,gates.json}`.
- The code that ran is the code committed at `108ec3f`: the `tools`
  sha256 values `154e3ebd...` (`tfm_b.py`) and `7c8a466a...`
  (`tfm_b_p3.py`) equal the blobs of that commit.
- Non-gate content is bitwise equal to the HEAD tool at the same thread
  count: P2 `comparison.vs_head_tool_same_threads`, and P3
  `comparison.vs_canonical_same_threads` against `canonical/analysis`.
  G3, G4/neutrality, G5 and the P3 `lambda_check` are unchanged
  (`owner_decisions_applied.unchanged`).
- Summaries: P2 `gates.json` `summary` has G1, G2 and G4 true. P3
  `summary` has G2, G6, `lambda_resolved_vs_IFP_2sigma` and `neutrality`
  true.

### G1 (P2 `gates_v2/analysis/gates.json` `G1`)

The primary test (2 sigma against IFP on seed 1, R1) is unchanged. The
refinement criterion is now `|Lambda_TFM(R2) - Lambda_TFM(R1)| /
Lambda_TFM(R1) <= 1%` on seed 1 (`G1.refinement_R2_vs_R1.criterion`).

| quantity | value | key |
|---|---|---|
| primary, seed 1 | 5.181e-5 vs 5.119e-5 s, +1.21%, z = 0.83, pass | `G1.value`, `.reference`, `.relative_difference`, `.z`, `.primary_pass` |
| refinement R1 -> R2, seed 1 | -0.670% against 1%, **pass** | `G1.refinement_R2_vs_R1.relative_change`, `.limit_relative`, `.pass` |
| refinement, paired replica means | -0.589% (z = -26.6) | `.paired_replica_mean_relative_change`, `.paired_z` |
| superseded 1-sigma rule | fail (bound 1.76e-7 s) | `.superseded_1sigma_rule` |
| G1 | **PASS** | `G1.pass` |

The 1% limit applies only to the R1 -> R2 step. R1 is still +1.21% above
IFP, and finer meshes continue to approach IFP: R2 +0.53%, R3 +0.34% (P2
G1 table above).

### G2 (P3 `gates_v2/analysis/gates.json` `G2`, governing)

Criterion (`G2.criterion`): `|mean alpha_TFM,PK(R1, pooled) - mean
alpha_PK(IFP)| <= 2 sqrt(se_TFM^2 + se_IFP^2)` over the R = 5 replicas.
Here `alpha_TFM,PK = (rho - beta_eff,TFM)/Lambda_TFM`, with the
type-resolved pooled parameters; `alpha_PK(IFP) = (rho - beta_IFP)/Lambda_IFP`;
and `rho = 1 - 1/k_combined` per replica. The reference is `alpha_PK(IFP)`
= -227.76 +/- 8.28 1/s (replica mean +/- se, `G2.reference`,
`.reference_se`).

| variant | alpha_TFM,PK [1/s], mean +/- se | vs IFP | unpaired z (gate) | gate | paired z | key |
|---|---|---|---|---|---|---|
| **R1, type-resolved pooled (governing)** | -227.07 +/- 9.88 | -0.30% | 0.05 | **PASS** | 0.23 | `G2.value`, `.se`, `.relative_difference`, `.z`, `.pass`, `.paired.z` |
| A, type-resolved pooled (reported) | -212.55 +/- 9.34 | -6.68% | 1.22 | pass | 5.61 | `G2.other_meshes.A` |
| R1, type-blind P2 definition (superseded) | -213.49 +/- 9.17 | -6.26% | 1.15 | pass | 5.49 | `G2.typeblind_P2_definition.R1`; P2 `gates_v2` `G2` |
| A, type-blind P2 definition | -200.49 +/- 8.67 | -11.97% | 2.27 | fail | 11.34 | `G2.typeblind_P2_definition.A` |

The governing variant's seed-1 diagnostic is -242.28 against -235.84 1/s,
z = -0.22 on single-run sds, pass (`G2.primary_seed_diagnostic`).

Paired against unpaired: the TFM and IFP parameters come from the same runs
and share each replica's `rho`, so most of the replica scatter
(`alpha_PK_IFP_per_replica.sd` 18.5 1/s) is common to both. On R1 the
paired difference has se 3.0 1/s (`G2.paired.se`), against the combined
unpaired sigma of 12.9 1/s (`G2.sigma`). The owner's gate is the unpaired
test.

- That test does not separate the type-blind P2 value from IFP
  (z = 1.15). The paired test does (z = 5.49).
- The type-resolved R1 value passes both tests.
- Mesh A passes the unpaired test but not the paired one (z = 5.61), which
  is consistent with its +7.6% Lambda bias.

Renewal-root diagnostic (`G2.renewal_root_diagnostic`, seed 1): on A the
root is -208.04 1/s (pole -253.7 1/s). On R1 there is no root, because the
pole is at -103.5 1/s (`per_mesh.R1.reason`).

### G6 (P3 `gates_v2/analysis/gates.json` `G6`)

Criterion (`G6.criterion`): `|mean beta_TFM,resolved(R1, pooled) - mean
beta_IFP| <= 2 sqrt(se_TFM^2 + se_IFP^2)` over the R = 5 replicas.

| quantity | value | key |
|---|---|---|
| G6, replica means +/- se | 0.007171 +/- 0.000046 vs 0.007070 +/- 0.000099, +1.42%, z = 0.92, **PASS** | `G6.value`, `.se`, `.reference`, `.reference_se`, `.relative_difference`, `.z`, `.pass` |
| paired | z = 0.86 | `G6.diagnostics["R1/pooled"].paired.z` |
| seed-1 diagnostic (original rule) | 0.0072565 vs 0.0067768, +7.08%, z = 1.96, pass | `G6.primary_seed_diagnostic` |
| mesh A, pooled, replica means | +0.80%, z = 0.52 | `G6.diagnostics["A/pooled"].replica_mean` |
| type-blind, same runs | -8.48% | `G6.typeblind_same_runs.relative_to_IFP` |

The new G6 values equal the `canonical/` `G6.diagnostics["R1/pooled"].replica_mean`
bitwise (`gates_v2/manifest.json` `comparison.summary`).

### Methodology alignment with Laureau/CNRS OpenMC TFM

Reference: A. Laureau, T. Le Meute, T. Ligonnet and E. Merle, "Tool
Developments in the OpenMC Code: Correlated Sampling and Transient Fission
Matrix Approach Coupled to OpenFOAM", Nucl. Sci. Eng. 199 (sup1),
published online 2024-06-20, print 2025, pp. S342-S354,
doi:10.1080/00295639.2024.2357422 (kb card `laureau-2025-nse199`). The
section, equation and table numbers below are those of the journal text
(read 2026-11-20). This note was first written from the M&C 2023
conference version (Niagara Falls, 2023), whose section 4 and Table 1
held earlier runs (0.2e9 TFM against 1.25e9 IFP neutrons; beta_eff 289.2
vs 286.6 and 166.1 vs 164.9, l_eff 1060.1 vs 1067.0 and 267.18 vs 265.6).
Their test systems are two 4 m^3 chloride MSR configurations ("Pu",
"Pu-Am") on an OpenFOAM mesh. Ours is the solid-fuel TRIGA deck on
Cartesian meshes.

| item | Laureau et al. | TFM-B (this work) |
|---|---|---|
| matrices | Four born-type x production-type fission matrices `K_pp`, `K_dp`, `K_pd`, `K_dd` (chi_p or chi_d birth to nu_p or nu_d production), plus the prompt-to-prompt time matrix `T_pp` from a `t nu_p Sigma_f phi` tally. All come from one criticality calculation, with each fission neutron tagged by type and birth cell, so the source in each birth cell has its actual shape, not a flat one (Sec. IV.A, p. S348). | `DelayedGroupBornFilter` (birth type 0..6) x `MeshBornFilter` x `MeshFilter`, with `nu-fission` and `delayed-nu-fission` by family, in eigenvalue mode (`M = s_b G`, orientation section 4). The `pooled` grouping ({prompt-born}, {delayed-born}) gives the same 2n-state block operator: 1254 states on R1, 52 on A. The time matrix comes from `LifetimeMomentFilter` bin n = 1: `M1` is `K o T` per source neutron, with fission-to-fission time. |
| operator, importance | `K_tot = [[K_pp, K_dp], [K_pd, K_dd]]`, `K_tot V_tot = k_eff V_tot`; the importance `V*_tot` is the eigenvector of `K_tot^T` (Eq. (2), Sec. IV.B.1, p. S349). | `K[i<-j] = M_i^(j) diag(1/s^(j))` with left Perron vector `psi^(g(i))` ("Type-resolved operator and groupings" above). |
| beta_eff | `V*_d . V_d / V*_tot . V_tot` (eq. 3); unweighted `beta_0 = sum V_d / sum V_tot` (Eq. (3)). | `sum_{i>=1} psi^(g(i)).P^(i) / sum_i psi^(g(i)).P^(i)`. By stationarity `P^(i)` is proportional to the type-i births `s^(i)`, so with `pooled` this is their expression. The P2 type-blind beta used one importance for both birth types, which is not in their set. |
| time parameter | `l_eff = V*_p . (K_pp o T_pp) V_p / V*_p . K_pp V_p` (eq. 3): prompt-to-prompt block, prompt importance, a lifetime (no 1/k). Unweighted `l` omits `V*_p`. | `Lambda_TFM = sum_i psi^(g(i)).R1^(i) / (k sum_i psi^(g(i)).R0^(i))`: all production types, each weighted by its birth-type importance, and divided by k to match OpenMC's IFP `Lambda_eff` (orientation section 10.3). Type resolution moves Lambda by -2.6e-6 relative on these runs (`lambda_check.resolved_over_blind_minus_1`). The ungated `Lambda_fwd = sum(M1)/(k sum(M0))` is the counterpart of their unweighted `l` (1.128 x `Lambda_IFP` on A, `G1.diagnostics.context_not_gated`). |
| uncertainty | Raw tallies are written per MPI process, and each quantity of interest gets the standard deviation over these versions, with jackknife resampling to avoid threshold effects at low statistics. Per-element sigmas are not propagated, because the matrix elements are correlated (Sec. IV.B.2, pp. S349-S350). | R = 5 independent seed replicas (full runs). Each quantity is computed per replica; sample sd = single-run sigma and se = sd/sqrt(5). Since 2026-10-02, G2 and G6 gate on replica means. No jackknife. |
| agreement with IFP | Table I (p. S350), OpenMC TFM (0.4e9 neutrons) against Serpent 2 IFP (5e9 neutrons). `beta_eff`: 288.6 +/- 0.3 vs 286.7 +/- 0.5 (Pu, +0.66%) and 165.9 +/- 0.2 vs 164.5 +/- 0.4 (Pu-Am, +0.85%). `l_eff`: 1059.1 +/- 0.3 vs 1066.9 +/- 0.3 (Pu, -0.73%) and 266.84 +/- 0.07 vs 265.53 +/- 0.09 (Pu-Am, +0.49%). The table also gives an unweighted fission-to-fission time (1310.5 and 377.7, TFM only). Reported as "very good agreement" (Sec. IV.B.3). | R1: beta +1.42% (G6, replica means); Lambda +1.21% on seed 1 and +1.24% as replica mean (G1; `G1.diagnostics.per_mesh_ratio_Lambda_TFM_over_IFP.R1.mean`); alpha_PK -0.30% (G2). |
| mesh | The in-cell adjoint source distribution is assumed close to the forward one, which "is not necessarily the case", so "the mesh size must be sufficiently fine" (Sec. IV.B.1, p. S349). | G1 shows this effect. Lambda excess over IFP: +7.6% on A (8x8x4), +1.9% (12x12x6), +1.21% (R1), +0.53% (R2), +0.34% (R3). |

Reading:

- Context for the ~1% bar: their TFM-vs-IFP differences of
  0.49-0.85% are what they call very good agreement, and they are
  systematic. The `l_eff` differences are about 18 (Pu) and 12 (Pu-Am)
  times the combined quoted uncertainties, and the `beta_eff`
  differences about 3 times (journal Table I; ratios computed
  2026-11-20); the Serpent2 geometry also differs slightly
  (STL-based). The 1% G1 refinement limit and the residual R1 differences
  here (beta +1.42%, Lambda +1.21%) are at that level.
- Their caveat on mesh fineness is the G1 finding: the 8x8x4 exchange mesh
  is too coarse for Lambda.

## TFM-C status

TFM-C is card TASK-20261002-02: the package subpackage `msrnoise.tfm`,
in the BLUEPRINT T4 slot. It keeps WP5's bounded role (independent
verification and a fast surrogate), and every TRIGA result is
solid-fuel, zero-flow workflow verification. Phases P1, P2a, P2b, P3,
P4, P5, P6a, P6b, P7b2, P7b3, P7b4, P7c1, P7c2, P8a and P8b are
implemented. P8a is on master since the merge `a053cba` (branch head
`1322447`, tree `3ea032cf`), followed by the AGENTS.md commit
`47595e5`, and P8b, the WP5 numbers of record, since the merge
`f7aac78` (branch head `5095e4a`, tree `9b719874`). P8b is the last
phase in the card's phase table. P7 ran and stopped; P7b and P7c
replaced it, and P7 is now complete on the build of record:

- P1 reads and validates the TFM-A/B exports;
- P2a adds the born-type kinetics operator, the element time kernels and
  the frequency-domain solver `K[omega, detector, mode]` with the source
  mode;
- P2b adds the nu (`production_scaling`) and closure-B `absorption`
  modes, the births, production and absorption detectors with their
  direct terms, and a state-space realization of phase-type TFMs;
- P3 adds a manufactured TFM with exact kernels, built from the stagnant
  1-G FV operator, together with its flux observable and the V5 kernel-form
  report. It also adds the TFM case schema and loader and the
  `run_tfm` command line, with the V5 case in CI;
- P4 adds the Monte Carlo uncertainty of a replica set (the replica mean
  as the point estimate, with the pooled-matrix estimate, a bias flag and
  the leave-one-out jackknife beside it) and the comparison of a kernel
  with a reference: complex error with declared floors, the Hotelling T2
  band rule and the Sidak scalar rules, the point-kinetics (PK) adapters,
  and the discrepancy register with its exact floor-disk candidate rule.
  It is a library; the P5 TRIGA cases use it through `run_tfm` (see "P4"
  below);
- P5 computes the TRIGA kernels from the TFM-B P3 `reprov` exports on
  meshes A and R1 through `run_tfm` (`configs/tfm/triga_p3_{A,R1}.yaml`):
  the V6 identity gates, which all pass; the reported diagnostics (PK,
  kernel-form and other systematic spreads, A against R1 with the OD-3
  claim band 0.01-31.6 rad/s, replica statistics with the owner-decided
  uncertainty band); and the pinned discrepancy register
  `configs/tfm/registers/triga_p3.yaml`, which registers every candidate,
  with its attribution evidence re-derived from committed code by the
  standalone tool `tools/tfm_c_attribution.py` (see "P5" below);
- P6a, pulled forward to run in parallel with P2b-P5 (branch `tfm-c-p6`
  from `7168f60`, merged at `2c92efd`), adds the OpenMC multigroup (MG)
  campaign tool `tools/tfm_c.py`, the reflecting-slab series references
  in `msrnoise.analytical`, the readers of the MG exports, and the V7/V8
  transport runs and exports (see "P6a" below);
- P6b scores the V7/V8 gates on those exports with `tools/tfm_c.py
  mg-gates`, and every gate passes. V7 (1-G infinite medium) has three
  gates: beta and lambda, the five scalars, and the closure-B field on
  `B1`. V8 (1-G reflecting slab, L = 100 cm) has three gates (the element
  moments under the owner's O1 rule, the series tail, and the field gate
  against the transport series TFM) plus one identity. The FV comparison
  with the predicted deviation telescopes to the series gate, so it is
  recorded as an identity of that gate, not as a gate (owner,
  2026-10-06); the FV evidence is reported beside it. The
  transport-vs-diffusion check is informative. The field gates use one
  family per gate with the Holm-Sidak step-down (owner, 2026-10-05),
  whose gate verdict equals the single-step Sidak verdict (see "P6b"
  below);
- P7, the continuous-energy (CE) time-binned kernel on R1, ran on `tnas`
  (`00runs/tfm_c/2026-10-06/p7-r1/`). It stopped on 2026-10-06 at a
  preregistered P1 refusal: the R1 kernels fail the moment bounds,
  because OpenMC restarts the lifetime clock of (n,xn) secondaries and
  split particles. The owner chose to fix OpenMC (phase P7b), and P7c
  reruns P7 on the new build. p7-r1 stays as history (see "P7" below);
- P7b2 builds the OpenMC fork branch `tfm-tallies-p7b` (the P7b1 fix
  with the CI fix of #4178, the rebased `tfm-tallies` commits, an MG
  fix of the birth delayed group and a default-off opt-in for the birth
  position and cell of (n,xn) and split neutrons) into the new prefix
  `openmc-p7b/`, the P7c build. Every gate passes, B9 by an owner
  decision after the results (see "OpenMC fork build `tfm-tallies-p7b`
  (TFM-C P7b2, 2026-10-08)" above);
- P7b3, the msrnoise part of P7b, lets `run_tfm` take a cross-mesh
  fixed-source binding (`reporting.cross_mesh.fixed_source`) and
  fixed-source kernel replica sets, whose pooled kernel is the point
  kernel. With a kernel set it adds the kernel term
  `se_ker = |Kbar_1 - Kbar_2|/2` to the band's statistical half-width,
  in quadrature with the replica se. The P5 cases are reproduced bitwise
  (see "P7b3" below);
- P7b4 adds the build of record to `tools/tfm_c.py` (the opt-in flag,
  the build-record pins, version-2 CE kernels, the neutrality and
  eigenvalue-rerun wrappers, the comparisons and the build-link record
  with its loader) and runs it on the TRIGA inputs: the N0 and X0
  controls and N1 neutrality pass; N2 stopped on three global-tally
  standard deviations, which the owner moved to recorded after the
  results; and the N3 rule gives "P3/P5 stand", largest |Delta|/se
  1.82e-2 against 0.1 (see "P7b4" below);
- P7c completes P7 on the build of record. P7c1 reran the P7 CE kernels
  on tnas, paired with p7-r1, and linked them to the P3 exports through
  the build link; every gate passes, E4 on R1 under an owner decision
  after the results (see "P7c1" below). P7c2 binds them in the R1 case
  of record: the R1 kernel set on R1, its spread in the band, and the A
  set on the cross mesh. Every V6 gate passes, the register (23 entries)
  registers all 79 candidates, and case A, re-pinned, reproduces
  `p5-r6/A`. The claim band is [0.01, 39.81] rad/s plus the point
  1e4 rad/s (P5: [0.01, 31.6] rad/s). The A set's spread is reported
  only. Two owner decisions after the results: the pooled kernel's
  departure from its two kernels, 2.3 times their difference above
  100 rad/s, is recorded as a known limit of the band's kernel term; and
  a notes-only register update records the measured +1.995% (see
  "P7c2" below);
- P8a adds the WP5 comparability library `tfm/wp5.py` and its
  `reporting.wp5` wiring: the RAPID-comparable scalars and the
  RAPID-slow variant of the primary, with its identities W1-W5, the
  informative band and the overflow-bin sensitivity, reported only.
  Since `38abaf9` the library refuses the inputs the loader refuses
  for `reporting.wp5`. No committed config uses it until P8b (see
  "P8a" below);
- P8b adds `reporting.wp5` to both TRIGA configs (`4e80b65`) and reruns
  them as the runs of record, `00runs/tfm_c/2026-10-11/p8-r1/`. Every
  V6 gate passes, and the guards G1-G7 hold, G1 and G4 under owner
  decisions after the results: every pre-existing npz array apart from
  the two hashes is bitwise that of P7c2's r2 runs, and the candidates,
  claim band and attribution are equal. Of record: k_p 0.988310,
  l_eff 5.1763e-5 s and the pooled k_d 1.09996 on R1, and the
  informative band [0.01, 158.5] rad/s (see "P8b" below).

P2a and P2b are a Python library; P3 adds the case workflow
(`python -m msrnoise.workflows.run_tfm`; usage in `docs/reference/tfm.md`, "TFM kernel
cases"), and P5 its two TRIGA exports cases. The TFM-C kernel conventions,
with a notation map to the WP5 collaborators' TFM papers, are section 12 of
`docs/TFM_NORMALIZATION_ORIENTATION.md`.

**Remaining.**

- P7b1 and P7b2 (owner 2026-10-06; card P7b). P7b1 is an upstream
  OpenMC PR branch in which neutron (n,xn) copies and split neutrons
  inherit the lifetime clock and, since the 2026-10-07 addendum, the
  delayed group. The branch and evidence are in "OpenMC secondary clock
  (TFM-C P7b1, 2026-10-06)" above; the r2 review approved it. P7b2
  rebased `tfm-tallies` on it, added a TFM-only birth-inheritance opt-in
  and built into a new prefix; it landed after its r2 review. P7b4
  updated the tools for the new build and measured the convention's
  effect on the P3 moments: "P3/P5 stand" (see "P7b4" below). Its round 2
  review (2026-10-09,
  `.collab/reviews/2026-10-09-tfmc-p7b4-claude__claude-opus-5-5-r2.md`)
  approved it, and it was merged into master at `067da3e`.
- P7c, the P7 rerun on the new build and the R1 case of record, is
  done (P7c1 and P7c2 below). It replaced P7, which was authorized on
  2026-10-04 after P5, and kept the P2 time edges (0, then 1e-8..0.1 s
  at 10 per decade); RAPID's binning is not adopted (card execution
  record). Open from it: the kernel-term limit (owner decision 1 of
  P7c2), to be revisited before any claim relies on the band above
  100 rad/s.
- P8, a new phase after P7c (owner, 2026-10-04; card P8 addendum,
  2026-10-10): WP5 comparability, reported beside ours and not gated. It
  reports the RAPID-comparable scalars (k_p, k_d, 1 - k_p/k, l_eff/k_p,
  -beta/Lambda) and a RAPID-slow variant of the kernel. As in the
  papers, the variant's prompt-born columns are lagged by
  `1/(1 + s l_eff)` for every production type, with one global l_eff,
  and its delayed-born columns are instantaneous (owner, OQ-P8-1,
  2026-10-11). The 2026-10-04 wording, "instantaneous delayed
  production", is not that model and stays only as history (orientation
  12.8 and 12.9). P8 has two phases. P8a, the library `tfm/wp5.py` and
  its `reporting.wp5` wiring, was implemented at `2deb7d1` and landed on
  master at `a053cba` ("P8a" below). P8b adds `reporting.wp5` to both
  TRIGA configs (`4e80b65`) and reruns them as the runs of record
  `00runs/tfm_c/2026-10-11/p8-r1/` ("P8b" below); approved in review
  round 2, it was merged into master at `f7aac78`. P8b is the last phase
  in the card's phase table. Open from P8, for the WP5 exchange: how
  RAPID times its overflow bin (here l_eff moves by -6%
  to -7% with the mass at 1 ms, O1, and by a factor 40-45 with it at
  0.5005 s, O2), and the R1 per-replica k_d, localized in 4 of 5
  replicas.

### P1: readers, canonical dataset and refusal checks (commit `be3243c`; review repairs `20810df`)

Modules: `src/msrnoise/tfm/{layout,readers,dataset,validate}.py`, plus
`__main__.py` for the command line. The P1 modules import numpy only (P2a
adds scipy). h5py is
imported lazily inside the HDF5 readers (the `[io]` extra), so only reading
the h5 copy needs it: `--compare-h5`, or `compare_h5=True` or an h5 pin in
`open_artifact`. Nothing imports `openmc` or `tools/`. The
exporter strings the checks compare against (normalization basis, units,
orientation) are copies in `readers.py`, so a changed exporter needs a new
registry entry.

**Registered producers** (`readers.PRODUCERS`). A producer is keyed
`(phase, kind, artifact_schema_version)`, because the P2 and P3 exporters
both write schema version 1.

| key | written by | files |
|---|---|---|
| `('TFM-A', None, 2)` | `tools/tfm_a.py export`: static products, no time moments. Its manifest has no `kind`. | `manifest.json`, `tfm_a_matrices.npz` / `.h5` |
| `('TFM-B P2', 'eigenvalue export', 1)` | `tools/tfm_b.py export`: lifetime moments, type-blind | `manifest.json`, `tfm_b_matrices.npz` / `.h5` |
| `('TFM-B P3', 'eigenvalue export', 1)` | `tools/tfm_b_p3.py export`: the P2 arrays plus the born-type arrays | `manifest.json`, `tfm_b_matrices.npz` / `.h5` |
| `('TFM-B P2', 'fixed-source check', 1)` | `tools/tfm_b.py fixed-source-check analyze`: the time-binned kernel on mesh A | `fixed_source_check.json`, `fixed_source_kernel.npz` (no h5) |
| `('TFM-C P6', 'mg eigenvalue export', 1)` | `tools/tfm_c.py mg-export` (P6a): the P2 moment arrays and the P3 born-type arrays on every config mesh, C delayed families, no IFP | `manifest.json`, `tfm_c_mg_matrices.npz` / `.h5` |
| `('TFM-C P6', 'mg fixed-source kernel', 1)` | `tools/tfm_c.py mg-fixed-source export` (P6a): the time-binned kernel on one config mesh (`mesh_key`) | `manifest.json`, `tfm_c_mg_fixed_source_kernel.npz` (no h5) |

TFM-A schema 1, whose `inverse_velocity_mean` is in scrambled C order, is
refused, and so is every unknown triple (`readers.REFUSED_PRODUCERS`,
`readers.lookup_producer`).

**Canonical dataset** (`TFMDataset`, axes in `layout.py`). A field is
addressed by canonical name and mesh, e.g. `ds.load('nu_fission_mom',
'R1')`, and carries named axes with explicit coordinates:

- `family`: delayed family 1..6 at axis positions 0..5, in OpenMC
  `DelayedGroupFilter` order (1..C at 0..C-1 for a P6a MG export with C
  families, `layout.family_axis`);
- `born_type`: 0 = prompt-born, 1..6 (1..C) = born from delayed family i
  (the position equals the coordinate);
- `moment`: `LifetimeMoment` n = 0..2;
- `dest`, `born`: the 0-based flat `RegularMesh` bin
  `d = ix + nx*(iy + ny*iz)` (x fastest) of the field's mesh;
- `time`, `time_global`: the fixed-source time bins, with their edges [s]
  carried on the axis.

Tally statistics are `mean` and `std`. The producers' `_std_dev` (TFM-A)
and `_std` (TFM-B) suffixes both map to `std`; derived and metadata arrays
carry `value`. Arrays are returned exactly as exported: matrices stay
`(dest, born)` and are never re-transposed, empty columns stay zero, and
nothing is renormalized. Loading is lazy, one npz member (or h5 dataset)
per call. A file whose size or mtime changed after validation is refused.

**Refusal checks.** A refusal raises `TFMDataError`, a `ValueError` that
carries the check record; the command line maps it to exit 2. Every check
is recorded, passing or not, as `pass`, `fail` (a refusal), `warn`, `skip`
(not applicable to this producer, or not reached after an earlier failure)
or `info`. `open_artifact` runs the single-artifact checks in this order
(`validate.CHECK_ORDER`):

| check | refuses when |
|---|---|
| `manifest_present` | neither `manifest.json` nor `fixed_source_check.json` exists, or it is not a JSON object |
| `producer_registered` | the triple is not registered |
| `provenance_chain` | a recorded `run_info` (or spec, or TFM-A mesh spec) sha256 differs from the file, or the file contradicts the manifest: tool, return code, statepoint sha256, binary, cross sections, inputs, deck, meshes. A missing file or an unrecorded `run_info` is a warning, and the record says `chain_verified: false`; so is a libopenmc sha256, printed commit, cross-section sha256 or deck sha256 (fixed-source and eigenvalue spec paths) that neither side records, each judged by itself (TASK-20261124-02 E2; a field recorded on one side only still fails). |
| `integrity` | the npz sha256 (and the h5 sha256 when the h5 is read) differs from the manifest or from the pin; a `*.partial*` file is present |
| `fixed_strings` | the normalization basis (where the producer writes one; the fixed-source check writes none), flat-index text, units, orientation, layout or convention strings differ from the registry copies |
| `exporter_self_checks` | a statepoint-mapping or round-trip difference is not 0.0; the mapping check does not cover every tally key; the reader cross-check exceeds 1e-12; a P3 born-type-sum check recorded by the exporter exceeds 1e-9 |
| `layout` | the key set, a dtype or a shape is wrong, or an npz mesh descriptor differs from the manifest mesh |
| `values` | a value is not finite; a mean is below -1e-12 x max\|mean\| of its array; a std is negative; or a per-field rule fails (positive, status codes 0..3, relative error >= 0 or -1). Exceptions (`readers.NAN_ALLOWED`): a NaN `k_combined_std` of the MG eigenvalue export (since `33c6a26`, P6a) and a NaN `nu_fission_global_std` of a merged MSRE delayed-column export (since `1276fdc`) are warnings when the manifest records them as null |
| `npz_equals_h5` | when the h5 is read: the key sets or any array differ, or an h5 key cannot be read. A key missing from the h5 copy (listed under `missing_in_h5`), or unreadable there, fails this check only, never `layout`. The npz scan goes on over every key, so `values` and the later checks still run. NaN equals NaN at the same position (since `33c6a26`). |
| `stationarity` | an exported birth fraction differs from `rowsum(M0)/sum(M0)` (P3: also `bt_birth_fraction` from the type-resolved recomputation) by more than 1e-14, relative to the abs-max |
| `derived_consistency` | another exported derived array differs from its recomputation by more than 1e-14 (decay constants; the TFM-A order-F view and generation time; the P3 per-type transfer, column status and column relative error); `k_combined` differs from the statepoint metadata; the fixed-source time edges are not finite and increasing from 0; the delayed-family order of a TFM-B eigenvalue export (or of a P6a MG export with C >= 2) is wrong (decay constants not strictly increasing, or a per-family ratio spread above 1e-3; see "Family order" below) |
| `born_type_consistency` | P3 and the P6a MG export (every mesh its `born_type` lists): a recomputed sum over born type differs from the P2 array by more than 1e-9 (R1: also the n = 0 delayed row moments against the delayed row sums); an export with `bt_*_mom` arrays also fails when a born type's moment 0 differs from the plain per-type array of the same quantity by more than 1e-9 (`bt_nu_fission_mom[t, 0]` against `bt_nu_fission[t]`, the prompt and delayed pairs; TASK-20261124-02 E1). The identity value `nu_minus_prompt_minus_delayed_max_rel` is a reading, recorded and never judged (E3) |
| `transposition` | on the judged columns (below), absorption per birth exceeds 1.5 (mesh A; every mesh of a P6a MG export), or more than 1% of them have production per birth > 3 (every mesh); or a ratio has no judged column |
| `kernel_containment` | fixed-source kernel only: `sum_j A_j` differs from M0 by more than 1e-12 (elementwise relative; MG kernels: max(1e-12, 4 n 2^-53), P6a), the M1/M2 containment bounds are violated beyond 1e-10, or A is nonzero where M0 = 0 |
| `kinetics_eligibility` | never; informational (time moments and born types present) |

**Per-type moment-0 check and unrecorded provenance (TASK-20261124-02
P2; added after results).** Three changes follow review findings S2-15,
not preregistered rules:

1. Original definition: the born-type checks compared sums over born
   type with the P2 arrays (1e-9) and the moment arrays with their sums
   (`BT_MOMENT_SUM_RTOL`, 1e-12). A permutation of the born-type axis of
   a `bt_*_mom` array leaves every sum unchanged, so none of them saw
   it. Owner decision (question OQ-2, 2026-11-24, "Accept defaults"): each
   type's moment 0 is judged against the plain per-type array of the same
   quantity at the existing 1e-9 (`BORN_TYPE_SUM_RTOL`), per type, by
   `_rel_absmax`. `bt_absorption_mom` has no plain per-type array and is
   recorded as such. Exports without moment arrays are unchanged. New
   result on the 40 exports of record that carry `bt_*_mom`: the largest
   per-type value is 3.52e-16 (card execution record, 2026-11-24).
2. Original definition: a libopenmc sha256, printed commit,
   cross-section sha256 or deck sha256 that neither the manifest nor the
   `run_info` (or spec) recorded verified nothing and passed silently.
   Owner decision (OQ-3, option (a), 2026-11-24, refined the same day to
   a per-field rule): each such field adds a note and a warning, so
   `chain_verified` reads false; the libopenmc sha256 and the printed
   commit are judged separately. No refusal is added, and a field
   recorded on one side only still fails. New result: on the 214 exports
   of record the card's precheck found no change in `chain_verified` and
   no refusal (card execution record, 2026-11-24).
3. `nu_minus_prompt_minus_delayed_max_rel` (OQ-4, option (a)) is a
   reading; the docstring of `validate._check_born_types` says so.

**Judged columns of the transposition check** (`validate._column_ratio`,
`TRANSPOSITION_REL_ERR_MAX = 0.2`; owner 2026-11-24, "Check ignores noisy
bins", TASK-20261121-03 P3-Mf). Original definition: every active column
(birth fraction `s_j > 0`) was judged. After the seed-15 stop the owner
ruled that a born column enters only when its ratio is well resolved. A
transposed matrix shows in every well-resolved column, so the exclusion
does not hide it. Not preregistered; the rule is the owner's refinement.
The owner made it on 2026-11-24, after the export of MSRE P3-M seed 15
was refused by one sparse C2 column (about 1.5 expected births in 1e7,
relative error 37%; absorption per birth 1.954 against the collision
estimate 2.325, above the 1.5 limit). The check `TK4` in
`tools/tfm_msre.py` keeps its original rule (owner, 2026-11-24).
The rule also changes one other existing verdict, found in review: the
TFM-B P2 seed-1 sensitivity export (`sensitivity_seed1`, not of record)
read "absorption_per_birth_max 1.692 > 1.5" (exit 2) under the original
rule and passes under the refined one, with 973 columns excluded.

1. For one ratio `r_j = N_j / s_j`, with `N_j` the column sum of the
   tally (`nu_fission`, `absorption` or the born-type absorption moment)
   and `s_j` the birth fraction, the relative error is
   `e_j = sqrt((sigma_N_j / N_j)^2 + (sigma_R_j / R_j)^2)`. `sigma_N_j`
   is the export's per-bin std summed in quadrature over the column
   (the bins, and `N_j` and `R_j`, are taken as independent);
   `R_j` is the row sum of M0 and `sigma_R_j` its std in quadrature. A
   source share of a delayed-column export is exact and has no second
   term.
2. Column `j` is judged for that ratio iff it is active and `e_j` is
   finite and `e_j < 0.2` (strict). `N_j = 0` gives a non-finite `e_j`
   and is excluded.
3. Each ratio keeps its own columns: production per birth, absorption per
   birth and the collision absorption are each judged on the columns
   whose own `e_j` qualifies. The 1% fraction is taken over the judged
   columns of production per birth.
4. A ratio with no judged column is refused (the check fails with the
   message "no ... column of <ratio> has relative error < 0.2"), never
   passed vacuously.
5. The record keeps the exclusions: `values.<mesh>.judged.<ratio>` holds
   `n_judged_columns` and `excluded` with `columns`, `relative_error`,
   `ratio` and `reason`, and `limits.relative_error_max` and
   `limits.judged_column_rule` state the rule.

**Family order** (`derived_consistency`; `validate.FAMILY_RATIO_SPREAD_MAX
= 1e-3`, `_check_family_order`, `_family_ratio`). An exporter that
mislabels the delayed-family axis passes every sha256 check. The P2a
operator pairs each family's production with that family's global decay
constant (`H_f = lambda_f/(lambda_f + s)`), so a
wrong axis would give wrong kinetics. Two rules are therefore checked on
every TFM-B eigenvalue export:

- `decay_constant_per_s` strictly increases with the family index. Family
  1 is the longest-lived, the delayed-group order of the nuclear data that
  the `DelayedGroupFilter` bins follow. Measured: 0.0133 to 2.855 /s, each
  step larger than the last by at least a factor of 2.45.
- For each family-resolved mesh array, the ratio
  `r_f = sum_(d,b) M0_delayed[d,b,f] / delayed_nu_fission_global[f]` is the
  same for every family. The mesh tally and the global tally are separate
  estimates of the family-f delayed production. They differ by a per-run
  common factor near 1, so `r_f` is not the mesh's share of the global
  production: measured 0.99950 to 1.00019 on the ten real exports, above
  1 on four of the five seeds (seed 4: 0.9995). The rule relies only on
  that factor being the same for every family. The spread
  `max_f r_f / min_f r_f - 1` must be at most 1e-3.
  - Arrays checked on P2 and P3: mesh-A `delayed_nu_fission_mom` (n = 0) and,
    when the export has mesh R1, `r1_delayed_nu_fission`.
  - Arrays added on P3: R1 `r1_delayed_nu_fission_rowmom` (n = 0), and the
    born-type `bt_delayed_nu_fission` on A and R1, summed over born type.

Measured spreads and margins, over every array of the ten real P2/P3
eigenvalue exports:

- the real spreads are 2.3e-6 (seed 1) to 1.4e-5 (seed 5);
- the weakest of the 719 non-identity permutations of the mesh family axis
  gives 9.8e-2 on the same data. That permutation swaps families 2 and 3,
  whose shares of the global delayed production are similar (18.0% and
  17.2%);
- reversing the axis gives 4.04;
- the 1e-3 limit therefore sits above the largest real spread by a factor of about 70
  and below the weakest permutation by a factor of about 100.

The two rules cover each other's blind spot:

- an axis reversed everywhere keeps the ratios constant, and fails the
  decay-constant order;
- an axis reversed in the mesh arrays only keeps the decay constants in
  order, and fails the ratio.

TFM-A writes no family-resolved global or decay arrays, so its record
marks the family order as not checkable. The fixed-source kernel has no
family axis. A P6a MG eigenvalue export gets both rules on every mesh
when it has C >= 2 families; with one family (the V7/V8 material) the
record notes that the family order is not applicable.

Kinetics needs time moments. `require_kinetics(ds)` therefore always
refuses TFM-A and the fixed-source kernel, and refuses the type-blind P2
export unless `allow_typeblind=True`, because the type-blind delayed
fraction is -8.5% against IFP. The command line does not call it; it
records `kinetics_eligibility` as information.

**Replica sets and fixed-source binding.**

- `check_replicas(datasets, gate_records=...)` refuses a set unless every
  member passed its own checks and the members share one producer, have
  distinct seeds and statepoint sha256 values, and have equal budgets.
  Compatibility requires equal deck, cross-section and mesh hashes. A
  missing deck or cross-section hash is a warning, a differing one a
  refusal.
  - The mesh follows the same rule. A mesh known by its dims only is a
    warning: `compatibility_mesh` reads "mesh corners unverified (dims
    only)" and lists the mesh under `unverified`. This happens with a
    fixed-source check whose spec (`tfm_b_spec.json` beside its `run_info`)
    is not available, because it then has no corners and no mesh sha256.
    Meshes whose dims or sha256 differ are a refusal.
- Builds must be equal by `libopenmc` sha256 plus the printed commit hash.
  The executable sha256 alone does not identify a build: the P2 and P3
  builds share it. The clone HEAD at run time is recorded as context only,
  because other tasks move it. When builds differ, `compatibility_build`
  passes only if both of these hold:
  - each input is pinned by a passing gate record whose neutrality gate
    covers its build;
  - the linking records share one neutrality reference. That reference is
    the clean-base statepoint sha256
    (`reference_clean_base.statepoint_sha256`) of the neutrality manifest
    each record cites, as verified by `load_gate_record`.

  Only then are the builds linked to each other, not each to its own
  reference. The check is refused if any linked input's records carry no
  verified reference, or if the inputs share none. The record lists the
  `neutrality_references` per input and the `common_neutrality_reference`.
- `load_gate_record(path, sha256)` accepts a TFM-B `gates_v2` manifest only
  if:
  - its sha256 equals the pin;
  - its phase is TFM-B P2 or P3;
  - its `results` sha256 values match the files under `analysis/`;
  - no gate in `gate_summary` is false, at least one is true, and every
    value is `true`, `false`, or `null` (any other value, such as `0`,
    `1`, or `"false"`, fails `gate_record_pass` with a detail naming the
    key; TASK-20261114-01 H2);
  - its neutrality gate (P3 `neutrality`, P2 `G4`) passed and lists the
    replica builds;
  - the neutrality manifest that this gate cites (`manifest`: path and
    sha256), when it is on disk, passes the checks recorded as
    `gate_record_neutrality_reference`:
    - its sha256 equals the recorded one;
    - it passed;
    - it names `reference_clean_base.statepoint_sha256`;
    - if its `openmc -v` output prints a commit hash, that commit is the
      printed commit of every covered build (prefix match, either case).

  A recorded relative path is looked up from the gate record's directory
  and its ancestors, then from the working directory. A manifest that is
  not cited, or not on disk, gives a warning rather than a refusal. The
  record then carries no neutrality reference and links no build. A
  manifest whose `openmc -v` output prints no commit hash also gives a
  warning (since `29c4052`, REV-20810df-01; it passed before). The record
  then shows `commit_checked: false`: the covered builds' printed commits
  were not checked against it. Its clean-base reference still links
  builds. Both real neutrality manifests print a commit, so the real
  bindings are unaffected. A gate record pins artifacts by the sha256 of
  their manifests.
  Since P11c (`f91dc90`, owner 2026-11-22) a case may pin a waiver
  of an `msre_gates_v1` record's failed `R4_lambda` in
  `source.gate_records[].waiver`; the run manifest is then caveated
  (`docs/reference/tfm.md`, "TFM kernel cases", Pins; `docs/MSRE_OPENMC_TFM.md`,
  "Salt variants: flowing cases and the impact record (P11c)"). The
  TFM-B records of this section take no waiver.
- `bind_fixed_source(kernel, replicas, mesh='A')` refuses unless (the
  command line passes the kernel's own mesh, `readers.fixed_source_mesh`:
  A for TFM-B, the `mesh_key` of an MG kernel):
  - the kernel passed its own checks, including integrity (npz sha256
    equal to `kernel_export.sha256`) and containment;
  - the replicas are eigenvalue exports with time moments on the same
    mesh;
  - the replica labels (producer, seed and the last two path parts) are
    distinct. The per-replica no-kernel masks and shares are keyed by
    label, so two replicas with one label would collide. A copy of a
    replica, or P3 `analysis_run/eig_seed1/export` together with
    `reprov/eig_seed1/export`, is refused under `binding_inputs`
    (`duplicate_labels`);
  - the compatibility rules above hold;
  - in every replica, the share of production in (dest, born) elements
    that have replica M0 > 0 but no fixed-source M0 is at most 1e-3.

  Those elements use the `two_moment` kernel from the eigenvalue moments
  (P2a), never a constant default.

**Command line:** `python -m msrnoise.tfm EXPORT... --output-dir DIR`
(usage in `README.md`). It writes `check_record.json`, then `manifest.json`
last.

- **Pins.** A `--pin ARTIFACT=SHA256` is matched to an artifact by
  `validate.artifact_key`, the real path of the artifact directory. Any
  spelling of the export directory or its manifest file therefore works,
  and the `--fixed-source` kernel counts as an artifact.
- **Exit 0** when nothing is refused.
- **Exit 2 with both files written** on any refusal. A pin that differs
  from the npz sha256 is one: it is refused under `integrity`.
- **Exit 2 with nothing written** on existing outputs and on usage errors
  (`validate.main`). A fresh output directory is not even created. The
  usage errors are:
  - a malformed `--pin` or `--gate-record` (`PATH=SHA256` with 64 hex
    digits is required);
  - a pin that names none of the artifacts. Before `20810df` such a pin
    was dropped silently and the artifact opened unpinned;
  - two different pins for one artifact;
  - `--compare-h5` without h5py. Before `20810df` this exited 1 with a
    traceback.
- **Exit 2 on any other error** after the arguments are parsed, an
  unexpected exception included (since `4e59565`, TASK-20261011-01 H2;
  `validate.main` around `_check_cli`). Standard error reads
  `python -m msrnoise.tfm: error: <Type>: <message>`, and no
  `manifest.json` is written; an error while the exports are read or
  checked leaves no output at all. Before, such an exception exited 1
  with a traceback (docs/reference/tfm.md, "TFM export checks", has an example).

**Local evidence:** `00runs/tfm_c/2026-10-02/p1_read/` (local,
gitignored). The runner is `evidence/run_p1_read.sh`: one command-line
process per artifact, then the set checks; 12 threads, no transport.
`manifest.json` is written last. It records the sha256 of every file and
of the six `tfm` sources, which equal the files of `be3243c`. The verdict
is **pass** (`manifest.json` `verdict`):

- **Artifacts.** All 12 read with zero refusals and zero warnings, and
  `chain_verified` is true on every one:
  - TFM-A `00runs/tfm_a/2026-10-02-develop/export`;
  - P2 `00runs/tfm_b_p2/2026-10-02/analysis_run/eig_seed1..5/export`;
  - P3 `00runs/tfm_b_p3/2026-10-02/reprov/eig_seed1..5/export`;
  - the P2 fixed-source check
    `00runs/tfm_b_p2/2026-10-02/analysis_run/fixed_source_check`.
- **npz against h5.** Equal on every key, maximum difference 0: 14 keys
  for TFM-A, 49 for P2 and 65 for P3. The fixed-source check writes no h5.
- **Transposition values** (`summary.json` `artifacts.*.transposition`):
  - mesh A: the largest absorption per birth is 0.999-1.039 across the
    artifacts (limit 1.5), and the largest production per birth
    1.053-1.084;
  - R1: 0-0.16% of the active columns have production per birth > 3
    (maximum 4.19, seed 5);
  - R2: 0-0.12% (maximum 9.34);
  - the limit for both is 1%.
- **Fixed-source containment.** `sum_j A_j` equals M0 to 9.7e-15 per
  element and 1.7e-14 globally. Every containment bound holds; the worst
  margin is -1.3e-2 per element and -2.8e-2 globally (negative =
  satisfied).
- **Replica sets.** P2 x5 and P3 x5 each pass independence and
  compatibility with equal builds: P2 `libopenmc` `e603ca1e…` with printed
  commit `7fccc8a50`, and P3 `d02cc69b…` with `1f95c65b9`.
- **Fixed-source binding.**
  - The P2 replicas bind with equal builds.
  - The P3 replicas come from a different build than the P2 fixed-source
    run, so they bind only through both pinned `gates_v2` records.
  - Without the records, the binding is refused on `compatibility_build`
    with exit 2. This is the negative control
    `sets/p3_reprov_fs_binding_without_gate_records`.
- **No-kernel share,** seeds 1-5: 1.52e-5, 1.87e-5, 1.59e-5, 1.22e-5 and
  1.70e-5 (limit 1e-3).
  - That is 21, 19, 16, 19, and 17 (dest, born) mesh elements.
  - Each element carries both prompt and delayed production, so this is
    42, 38, 32, 38, and 34 elements of the pooled 52-state operator.
- **Peak RSS** per process: 790 MiB for a P3 replica (meshes A and R1,
  with the h5 comparison), against the 2 GB limit; 189 MiB for P2 and
  54 MiB for TFM-A.

**Re-read at `20810df`.** The evidence of record above was written by
`be3243c`. The review repairs add checks, so the same runner was re-run
with the six `tfm` sources of `20810df` (sha256 verified). This was a
repair-round scratch run, not a new evidence directory. The outcome is
unchanged:

- all 12 artifacts read with zero refusals and zero warnings, and npz
  equals h5 on every key;
- both replica sets and both fixed-source bindings pass;
- the negative control without gate records still exits 2 on
  `compatibility_build`;
- peak RSS is at most 790 MiB.

The new checks give these values:

- **Family order.** The decay constants increase on all ten eigenvalue
  exports. The largest per-family ratio spread on each seed is 2.3e-6,
  5.9e-6, 9.5e-6, 9.2e-6, and 1.4e-5 (seeds 1-5, P2 and P3 alike; limit
  1e-3).
- **Neutrality reference.** Both gate records verify their neutrality
  manifests:
  - P2: `00runs/tfm_b_p2/2026-10-01/neutrality_p1fix/manifest.json`,
    printed commit `7fccc8a50`;
  - P3: `00runs/tfm_b_p3/2026-10-02/neutrality/manifest.json`, printed
    commit `1f95c65b9`.

  Both name the same clean-base statepoint `d8c9a5398f3e…`, so the P3
  binding links through that common reference.

**Moved to P2a:** how much K(omega) changes when the no-kernel fallback is
swapped for the `exponential` kernel. This needs the kinetics operator, so
the card moved this P1 criterion to P2a on 2026-10-03 (REV-be3243c-04).
`bind_fixed_source` still writes a `no_kernel_fallback` info entry marked
"not measured"; `record_fallback_sensitivity` replaces it with the measured
value. P2a below gives the method and values; P5 records it on the real
mesh-A binding.

### P2a: operator, kernels and frequency-domain solver (commit `29c4052`; fix `548a243`)

Modules: `src/msrnoise/tfm/{operator,kernels,frequency}.py`, exported from
`msrnoise.tfm`. They import numpy and scipy only. This is a library: at
P2a no command line or case workflow used it (P3 adds `run_tfm`). This
section describes P2a as landed; P2b moved the source mode and the
detectors into `modes.py` and `detectors.py` (still re-exported from
`frequency.py`) and changed the default production detector (next
section).

```python
from msrnoise import tfm
ds = tfm.open_artifact('00runs/tfm_b_p3/2026-10-02/reprov/eig_seed1/export')
op = tfm.build_operator(ds, 'A')               # pooled, critical, two_moment
resp = tfm.solve(op, tfm.REPORTING_OMEGA)      # source mode; births, production
resp.K                                         # [omega, detector, mode] = (61, 2, 1)
tfm.to_mpact_layout(resp)['kernel']            # [omega, j, r] = (61, 1, 2)
```

**Public API.**

- `build_operator(ds, mesh='A', *, grouping='pooled',
  normalization='critical', kernel_policy=None, delayed_kernel='element',
  binding=None, shape_moments=None, allow_typeblind=False)` builds a
  `TFMOperator` from a validated TFM-B eigenvalue export. It calls
  `require_kinetics` first. A P2 type-blind export is accepted only with
  `allow_typeblind=True` and grouping `blind`. `binding` (a
  `KernelBinding` holding `ds`) enables the binned kernels.
- `TFMOperator.from_arrays(nu_bt, de_bt, lam, moments=None, ...)` builds
  synthetic and manufactured systems: `nu_bt` (T, n, n), `de_bt`
  (T, n, n, C), any C.
- Operator methods:
  - `K(s)`, `I_minus_K(s)`, `dA(s)`, `K0()`, `A0()`, `K1()` and `H(s)`,
    at any complex s;
  - `parameters()`, `p3_parameters()` and `residue()`;
  - `static_products()`, `form_shares()`, `kernel_info()` and `record()`.

  `x0` and `psi` are read-only arrays. `K0()` and `A0()` are read-only
  only on the dense path (up to `DENSE_MAX_STATES = 3000` states). Above
  it (R1 family, 4389 states) they are scipy csr matrices without write
  protection.
- Kernels (`kernels.py`, forms below). Every kernel gives per element
  `F(s)` (exactly 1 at s = 0), a cancellation-free `one_minus_F(s)`,
  `moments()`, `declared_moments()` (times the element weight M0),
  `mean` = -F'(0), `valid` and `flags`.
- `solve(op, omega, modes=None, detectors=None, *, adjoint=None,
  deflate=None)` returns a `Response`. The defaults are `[SourceMode()]`
  and the `births` and `production` detectors.
  - `Response.K` is `K[omega, detector, mode]`, the layout of
    `spectra.propagate_csd` (`K[f, detector, source]`).
    `Response.record()` holds the units, the method and the per-omega
    solve records.
  - `to_mpact_layout(resp)` returns `[omega, j, r]`, with j = mode and
    r = detector, the layout of `mpact.noise_kernel`. It carries the axis
    names and labels.

  Also exported: `per_bin_sources(op)`, `per_bin_detectors(op, kind)`,
  `REPORTING_OMEGA` (61 points, 1e-2 to 1e4 rad/s) and
  `record_fallback_sensitivity(binding)`.

**Operator** (`operator.py`).

- `K(s)[(g(i),d),(h,b)] = (1/k) sum_i H_i(s) G_i^(h)[d,b] F_i[d,b](s)`, with
  `H_0 = 1` and `H_f = lambda_f/(lambda_f + s)`.
- Production types: 0 is nu-fission minus the delayed production, clipped
  at 0; types 1..C are the delayed families.
- Groupings are `blind`, `pooled` (prompt-born, delayed-born) and `family`.
  States are `(g, d)` with births in group g in bin d, group-major. On
  mesh A, pooled gives 52 states (26 + 26); on R1, pooled gives 1254 and
  family 4389.
- K0 is summed in the order of `tools/tfm_b_p3.grouped_operator` and is
  bitwise equal to it (with `normalization='none'`).
- **Critical normalization** (default): k is the Perron root of K0, taken
  as the two-sided Rayleigh quotient `psi^T K0 x0 / psi^T x0` of the
  computed vectors (`operator.perron`). These come from dense LAPACK up to
  2500 states and from ARPACK above. The pair is refused if a residual,
  or the difference from the eigensolver root, exceeds 1e-9.
  - On R1 pooled (`reprov` seed 1, 1254 states, dense LAPACK, 12 threads)
    the LAPACK eigenvalue differs from the Rayleigh quotient by 5.44e-15,
    relative. The defect `|psi^T (I - K0/k) x0|`, evaluated in long double
    from the stored float64 K0, x0 and psi, is 5.47e-15 with the LAPACK
    eigenvalue and 3.6e-18 with the Rayleigh quotient. The near-DC solve
    would otherwise amplify that defect by `1/|sigma|`.
  - What remains is the float64 rounding of k itself (at most about one
    ulp, 1.1e-16), so it varies from run to run. At 4 threads LAPACK
    returns another eigenvalue: 5.11e-15 from the Rayleigh quotient, a
    defect of 5.25e-15 that falls to 1.15e-16. The `operator.perron`
    docstring quotes 5.4e-15 and 5.5e-15 to 7e-18 from another run.
    Evaluated in float64 instead, the defect with the Rayleigh quotient is
    exactly 0 in both runs.
  - Since TASK-20261012-04 P8a (`49ce91c`), `TFMOperator` refines the
    right vector (and, with flow, the static one) by one bordered Newton
    step before k is formed (`operator.perron(..., refine=1)`), because
    the eigensolver's vector can carry a componentwise null residual of
    1e-12 in components small against its maximum, which the deflated
    solve below inherits as its backward error. k moves by at most
    2.2e-16 relative; see `docs/MSRE_OPENMC_TFM.md`, "Near-DC solve and
    the refined Perron vector (P8a)". The TFM-C WP5 report and the
    manufactured TFM keep the unrefined pair.
  - `sum M` is recorded (`k_over_sum_M_minus_1`) but never used, because
    k equals it only without status-3 columns.
  - `normalization='none'` divides by 1 (identity tests).
- `x0` sums to 1 and `psi` is scaled so that `psi^T x0 = 1`.
- `record()` states the born-type independence assumption
  (`BORN_TYPE_ASSUMPTION`: `F_i[d,b]` does not depend on the born type of
  the birth).
- `static_products()`, per unit steady birth rate: k, births per bin and
  per group, production per bin (a local-power proxy; watts would need
  kappa-Sigma_f), delayed-born births per bin and the precursors
  `C0_f = Y_f0/lambda_f`.

**Parameters in two conventions** (`parameters()`: `operator`, `p3`,
`difference`).

- `p3` is `tools/tfm_b_p3.resolved_parameters`. beta is taken over the
  active columns, birth-fraction weighted. Lambda_TFM comes from the moment
  rows summed over all births, status-3 columns included.
- `operator` is `beta_f = psi^T G_f x0 / k` and
  `Lambda_c = psi^T (sum_i G_i o T_i) x0 / k`, where `T_i` are the
  declared means of the kernel actually used. The low-frequency residue is
  `psi^T K1 x0 = Lambda_c + sum_f beta_f/lambda_f`.
- The two agree when x0 is proportional to the birth fraction and the
  kernel means are the eigenvalue element means. Measured differences:

  | quantity | mesh A pooled, seeds 1-5 | R1 pooled, seed 1 |
  |---|---|---|
  | `beta^op/beta^p3 - 1` | 0, 0, 0, -3.5e-9, -2.7e-8 | -2.2e-16 |
  | `Lambda_c/(k Lambda_TFM) - 1`, `two_moment` | 3.4e-8 to 9.4e-8 | -3.3e-9 |
  | `Lambda_c` with `binned_moment>two_moment` vs `two_moment` | +0.145% to +0.877% | (no fixed-source kernel) |

  - The nonzero beta differences are on seeds 4 and 5, the seeds with
    status-3 columns.
  - The `two_moment` Lambda difference on seeds 1-3 comes from the type-0
    moments. The operator takes them from `prompt_nu_fission_mom`, while
    the P3 rows take `nu_fission_mom` minus the delayed rows. With the
    latter as type-0 kernel moments, the difference is <= 2.2e-16 on
    seeds 1-3 and 4.1e-8 and 6.0e-8 on seeds 4 and 5.
  - The `binned_moment` shift comes from the fixed-source run's own means.
  - On mesh A, 99.93% of the residue is the delay term, so the residue
    alone tests Lambda only loosely.

**Kernels.**

- `exponential` is `1/(1 + sT)` with `T = M1/M0`. It is diagnostic only.
- `gamma` is `exp(-log1p(s T c2)/c2)`, with `c2 = M0 M2/M1^2 - 1`.
  `log1p_c` replaces numpy's complex `log1p`, whose real part is off by
  8.9e-5 at `1e-12(1+i)`.
- `two_moment` chooses a branch by c2:
  - balanced-means H2 where `c2 >= 1`;
  - gamma where `tau < c2 < 1`;
  - the pure delay `exp(-sT)` where `|c2| <= tau`;
  - refusal where `c2 < -tau`: the operator raises `TFMDataError`.
    `F = 1` is never used.

  `tau = 64 eps` for tallied moments and `64 eps kappa` for
  difference-derived ones. kappa is the element's largest ratio of the
  total moment to the derived moment (>= 1). The `gamma` form uses the
  same delay and refusal branches, but no H2.
- Kernel moments (`moment_set`):
  - type 0 uses `prompt_nu_fission_mom` on every mesh;
  - on mesh A, each family uses its tallied `delayed_nu_fission_mom`;
  - R1 has no per-family delayed element moments. All families share the
    family-summed `nu_fission_mom - prompt_nu_fission_mom`, clipped at 0
    (`derive_delayed_moments`).
  - Elements whose own type moments lack a positive M0 and M1 use the total
    moments (`form_shares()['total_moment_fallback_share']`; 0 on the real
    mesh-A and R1 seed-1 operators).
- Shape source. With `shape_moments` (e.g. `pool_moment_sets(...)`), c2
  and tau come from the shape moments; T and the element weight always
  come from the replica. The default for a single operator is
  `shape_source='own'`. Making `pooled` the automatic default for a
  replica set is left to P4/P5.
- `binned` is the raw histogram, uniform in each bin:
  `sum_j w_j exp(-s t_mid,j) sinh(x_j)/x_j` with `x_j = s dt_j/2`. It uses
  series forms for `|x| < 1`, the direct quotient `sinh(x)/x` for
  `|x| >= 1`, and only the overflow-free forms for `|Re x| > 300`.
  - The direct quotient is the `548a243` fix. Until then `kernels.sinhc`
    formed `1 + (sinh(x)/x - 1)`, which keeps only absolute accuracy eps:
    the relative error grows like `eps/|sinh(x)/x|` where `omega dt >> 1`.
  - The fix matters for elements whose mass lies in late bins (see the V3
    row below the synthetic-checks table). `548a243` also stopped
    evaluating the sinh/cosh forms on the `|Re x| > 300` bins, which had
    raised a RuntimeWarning (`0 * inf`) at large real s.
- `binned_moment` adds one linear in-bin tilt `a` per element: density
  `(1 + a u)/2` on `u in [-1, 1]`, the same a in every bin.
  - a is chosen so the element mean equals the fixed-source run's tallied
    `M1/M0`: `a = (T_target - sum_j w_j t_mid,j)/(sum_j w_j dt_j/6)`.
  - Elements that need `|a| > 1` are clipped to `|a| = 1` and flagged
    `clipped`. Their declared mean is the clipped kernel's own mean.
  - M2 is not matched.
- `binned_shift` is a diagnostic: the histogram shifted to the tallied mean.
- `instantaneous` is `F = 1`. `exact` is an `ExactField` callable over the
  mesh; without a declared mean, its mean comes from a complex step.
- Kernel policy: `'a>b'` gives each element the first form available to
  it.
  - Binned forms need the element's fixed-source histogram and a positive
    fixed-source M0 and M1.
  - The last form must be available everywhere.
  - The default is `two_moment`, and `binned_moment>two_moment` with a
    binding: elements without a fixed-source tally then use `two_moment`
    from the eigenvalue moments.
  - Binned kernels come from the fixed-source total production, so all
    production types share them.
- `delayed_kernel`: `element` (default) or `instantaneous` (F = 1 for the
  delayed types; TFM-B parity).

**Frequency-domain solver** (`frequency.py`).

- `K[omega, det, mode] = R_det(s) (I - K(s))^-1 q_mode(s)`, with
  `s = i omega` and the convention `exp(+i omega t)`. The source mode has
  no direct term.
- `check_omega` rejects omega <= 0, non-finite, empty and 2-D input.
- `I - K(s)` is assembled as `(I - K0) + dA(s)`. The entries
  `1 - H_f F = s/(lambda_f + s) + H_f (1 - F)` contain no subtraction near
  DC.
- One LU per omega serves every mode. It is dense LAPACK up to
  `DENSE_MAX_STATES = 3000` states and scipy `splu` above, with one step of
  iterative refinement per solve. The adjoint `(I - K)^H y = R^H` is
  solved when there are fewer detectors than modes.
- **Near-DC deflation.** Under critical normalization, `I - K0` is singular
  along x0, and a plain LU there errs by about `defect/|sigma|`:
  - `sigma = psi^T dA(s) x0`;
  - `defect = |psi^T (I - K0) x0| + eps psi^T |I - K0| x0`
    (`criticality_defect`, in extended precision).

  Where that estimate exceeds 1e-14, column `p = argmax x0` of `I - K(s)`
  is replaced by `dA(s) x0 / sigma`, which imposes exact criticality.
  Where the deflated solve's backward error exceeds both 1e-13 and the
  estimate, the plain LU is used at that omega instead, and the fallback
  is recorded.
  - `deflate=True` or `False` forces either form at every omega (on a
    critical operator).
  - `normalization='none'` never deflates, and `deflate=True` on such
    an operator raises `TFMDataError` before any factorization: its
    `I - K0` is regular, so there is no null vector to impose.
    `deflate=None` and `False` are unchanged there.
  - The deflated solve assumes `(I - K0/k) x0 = 0`; its accuracy follows
    the null residual of x0, which the refinement above reduces from up to
    2.4e-12 to about 1e-15 on the MSRE C2 operators, so the low-omega
    points stay on the deflated path (`docs/MSRE_OPENMC_TFM.md`, P8a).
- The componentwise (Oettli-Prager) backward error of every solve against
  the assembled `I - K(s)` is recorded per omega.
- `SourceMode`: prompt-born births/s per unit steady birth rate.
  - The default shape is the prompt-born component of x0, normalized to
    unit rate.
  - `region` keeps that shape on the region without renormalizing it, so
    regional modes sum to the uniform mode.
  - `shape` places strengths per bin on the prompt-born states.
- Detectors:
  - `births`: real births, i.e. prompt and delayed emission plus the
    source;
  - `production`: `(1/k) sum_i G_i o F_i(s)`, with the F_i of the
    kinetics. Under `delayed_kernel='instantaneous'` that counts the
    delayed production at the birth instant. P2b changed the default to
    the physical fission instant under either switch and kept the P2a
    form as an opt-in (`delayed_production='kinetics'`; see P2b).

  `normalize='absolute'` (per unit steady total birth rate) or `'own'`
  (relative to the detector's own steady value).

**No-kernel fallback sensitivity** (`record_fallback_sensitivity`).

- Method:
  - each bound replica is built with `binned_moment>two_moment` and with
    `binned_moment>exponential`;
  - both are solved for the default source mode on the births and
    production detectors over `REPORTING_OMEGA`;
  - the value is, per omega, `max|K_alt - K_ref| / max|K_ref|` over
    detectors and modes (abs-max denominator), then the maximum over the
    grid and the replicas.
- The result replaces the binding's `no_kernel_fallback` entry (status
  `info`).
- On a synthetic binding (the P1 test helpers, one element without a
  kernel, share 4.5e-4) it is 4.2e-5. With full coverage it is exactly 0.

**Measured on the real exports.** These are scratch probes at `29c4052`
(`00runs/tmp/TASK-20261002-02/P2a/`) that only read the artifacts; there
is no evidence directory, and P5 records the real binding. Inputs:

- P3 `reprov/eig_seed1..5`, bound to the P2 fixed-source kernel through
  both pinned `gates_v2` records;
- the canonical record
  `00runs/tfm_b_p3/2026-10-02/canonical/analysis/analysis.json`.

Results:

- **k, beta, Lambda against the canonical record:**
  - mesh A pooled, seeds 1-5: within 2.4e-15. `k/sum M - 1` reproduces
    -3.654e-8 and -2.113e-7 on seeds 4 and 5.
  - R1 pooled, seed 1 (1254 states, dense): within 4.2e-15.
  - R1 family (4389 states, `splu` and ARPACK): within 4.4e-16.
- **`binned_moment` clipping, mesh A:**
  - 89 of the 611 fixed-source elements need `|a| > 1`. They carry
    3.22e-4 of the fixed-source M0. Every other element hits its target
    mean exactly.
  - The raw histogram overstates the element mean by +0.889%
    (production-weighted).
  - In each pooled replica operator, 63-69 of the clipped elements carry
    production. They occupy 134-148 of the 1658-1686 nonzero state pairs
    of the 52-state K0 and carry 3.2e-4 to 3.8e-4 of the steady
    production.
  - The card's figure of 356 is 4 x 89: the count if every clipped element
    filled all four pooled blocks. The operator does not hold that many.
- **Form shares** with the binding: `two_moment` carries 1.2e-5 to 1.9e-5
  of the steady production, and `binned_moment` the rest. This equals the
  binding's no-kernel share on seeds 1-3. On seeds 4 and 5 it is lower by
  3.3e-8 and 4.5e-7. That is the production of their status-3 columns
  (`dropped_production_share` 3.2e-8 and 4.5e-7), which the binding counts
  and the operator drops.
- **Fallback sensitivity, real mesh-A binding:** 3.17e-5 at most. Per
  seed it is 3.04e-5, 2.91e-5, 2.88e-5, 7.6e-6, and 3.17e-5, at 631 to
  1259 rad/s.
- **R1 derived delayed moments:**
  - kappa reaches 339.5;
  - c2 reaches -2.2e-13, inside tau = 4.8e-12, so no element is refused;
  - against `r1_delayed_nu_fission_rowmom`, the derived rows differ by
    9.1e-6 (M0), 1.4e-7 (M1) and 1.7e-7 (M2), relative to the abs-max row.
  - Branch counts for the delayed types over 153337 elements: H2 26921,
    gamma 115409, delay 11007.
- **Solver:**
  - The backward error is at most 9.7e-14 on mesh A, 9.4e-14 on R1
    pooled and 3.4e-14 on R1 family.
  - On mesh A, 21-29 of the 61 omegas are deflated and 18-27 fall back
    to the plain LU (the `p8-r1` record, before the refined Perron
    vector). In the P8a rerun `tfm_c/2026-11-05/p8a-r2/A`, the main
    solves have 46-50 deflated and 0 fallbacks, and the WP5 records
    40-42 deflated and 4-9 fallbacks.
  - Peak RSS is about 0.8 GB for R1 family.

**Synthetic checks.** These are the card's V0a, V2 and V3, run as the
implementer's scratch probes and re-run at `29c4052` with identical
results. The CI tests are written separately by the test author.

| check | measured | card limit |
|---|---|---|
| V0a one-bin closed forms (source mode, births and production; C = 1 and 6; every grouping; forward and adjoint) | 9.4e-15 | 1e-12 |
| V0a `K(-i omega) = conj K(i omega)`; `rho(K(0)) - 1` | 0; 4.4e-16 | 1e-13 |
| V2 residue `psi^T K1 x0` (complex step) against `Lambda_c + sum beta_f/lambda_f` | 5.6e-16 | 1e-10 |
| V2 forward vs adjoint; backward error | 3.0e-15; 2.1e-14 | 1e-12 |
| V2 scale invariance (all M x 1.37) | 4.0e-14 | 1e-13 |
| V2 `to_mpact_layout` vs a dense inverse (critical, omega >= 1 rad/s) | 3.2e-14 | (none) |
| V3 `production_by_type`, `moment_rows`, K0 vs `tools/` | bitwise | 4 eps |
| V3 P3 beta_f and Lambda; `K(s)` vs `tfm_b.kinetics_matrix` | <= 2.9e-15; <= 3.2e-15 | 1e-12 |
| V3 binned transform vs an independent form (early-bin histograms only, see below); vs `binned_transfer_function` | 4.1e-16; 2.4e-10 | 1e-14; 1e-8 |

A plain LU without deflation gives 7.4e-13 on the V0a closed forms.

The V3 binned row does **not** show that V3 passed at `29c4052`:

- The row comes from the implementer's probe. Its histograms have mass in
  the first and last bins and in about 70% of the bins between (50
  elements, 41 omegas over 1e-2 to 1e6 rad/s).
- For elements whose mass lies only in late bins, the per-element V3
  criterion (<= 1e-14) was not met at `29c4052`. The test author found
  this and marked it strict xfail in `25010ba`.
- `548a243` fixed `kernels.sinhc` (Kernels, above), and `cb1e8ff` made the
  test a normal one.
- Re-measured with the late-bin test's own setup and independent helpers
  (`tests/test_tfm_c_p2a.py`; 4 elements with mass from bin 40, 50, or 60
  on, or in bin 65 only; 13 omegas over 1e3 to 1e6 rad/s):

  | commit | per element | per bin factor |
  |---|---|---|
  | `29c4052` | 3.8e-13 (above 1e-14 from 5.6e4 rad/s up) | 1.1e-12 (4.5e-13 already at 1e4 rad/s) |
  | `7168f60` (kernels unchanged since `548a243`) | 1.7e-15 | 3.0e-16 |

- The early-bin grid of the other V3 test gives 5.9e-16 per element at
  both commits.

### P2b: modes, detectors and state-space realization (commit `7168f60`)

Modules: `src/msrnoise/tfm/{modes,detectors,realization}.py`, exported
from `msrnoise.tfm`. P2b also changed `operator.py` (absorption data,
`K_times`, `flight_kernels`) and `frequency.py` (modes and detectors are
checked before the first factorization; flagged modes are recorded). The
modules import numpy and scipy only. This is still a library (P3 adds the
case workflow).

```python
from msrnoise import tfm
ds = tfm.open_artifact('00runs/tfm_b_p3/2026-10-02/reprov/eig_seed1/export')
op = tfm.build_operator(ds, 'A')               # mesh A carries bt_absorption_mom
modes = [tfm.SourceMode(), tfm.ProductionScalingMode()]
dets = [tfm.Detector('births'), tfm.Detector('production'), tfm.Detector('absorption')]
resp = tfm.solve(op, tfm.REPORTING_OMEGA, modes, dets)
resp.K                                         # [omega, detector, mode] = (61, 3, 2)
```

**Response.** For each omega,

```text
K[omega, det, mode] = R_det(s) z + direct(det, mode, s),   z = (I - K(s))^-1 q_mode(s)
```

- `q_mode` is the source of real births, so z are the real births the
  perturbation causes.
- The detector assembles the direct term from the mode's s-independent
  parts: its fictitious births, its extra production and its extra
  absorption.
- `solve` checks every mode and detector on the operator before the first
  factorization; refusals raise `TFMDataError`.
- `Response.method['flagged_modes']` lists the flagged variants used.
- Each mode and detector declares its unit (`unit`), which `Response.units`
  carries.

**Modes** (`modes.py`).

- `production_scaling`, the nu mode
  (`ProductionScalingMode(types='all', region=None, shape=None)`). It is
  the operator-consistent nu perturbation, scaled at the fission instant:
  the production of the scaled types in bin d is multiplied by
  `1 + eps w[d]`.
  - Real-birth source `q(s) = eps sum_i H_i(s) w o P_i`, with
    `P_i = G_i x0 / k` the steady type-i production on the receiving
    states, `H_0 = 1` and `H_f = lambda_f/(lambda_f + s)`. The extra
    delayed production is born through its precursors.
  - Direct term on production detectors: `eps sum_i w o P_i`, the extra
    neutrons produced at the fission instant.
  - Variants: `types='all'` (default), `'prompt'` (type 0), `'delayed'`
    (types 1..C) or a list of production types; a region; a per-bin
    shape w (real or complex).
  - Unit: the production of the scaled types multiplied by `(1 + eps)` at
    the fission instant.
- `absorption`, closure B only
  (`AbsorptionMode(closure='B', region=None, shape=None, one_group=False)`;
  `closure='R'` raises `ValueError`).
  - The perturbation is `Sigma_a -> Sigma_a (1 + eps w[d])`, with unit
    `eps = delta Sigma_a / Sigma_a`. It removes `eps w[d] A0[d]` neutrons
    per unit time in bin d; `A0` is the steady absorption per unit steady
    birth rate.
  - Closure B (birth-equivalent continuation) replaces each removed
    neutron's future by a fictitious negative birth at the absorption
    site. That birth carries the bin's born-type absorption mix:
    `q_B[(h, d)] = -eps w[d] A0^(h)[d]`.
  - The real births are driven by the first generation of the fictitious
    births, `z = (I - K(s))^-1 K(s) q_B`. This forms no difference of O(1)
    terms at high omega.
  - The births detector excludes the fictitious births. The production
    and absorption detectors take the production and absorption of the
    fictitious births, `R(s) q_B` (the removed neutrons' future, with
    negative sign), as a direct term. Absorption detectors also take the extra absorptions
    `eps w o A0`.
  - Closure B is exact where a neutron's future does not depend on its
    history beyond its birth state: 1-G FV and the 1-G infinite medium.
    Elsewhere it is approximate. `one_group=True` labels a case as exact;
    it changes only the recorded `closure_status`.
  - Refusals (`TFMDataError`): an operator without born-type absorption
    data, and weighted bins that absorb but have no birth state.
  - Fold: a group that absorbs in a bin with no birth state of that group
    has its share moved to the bin's other states, in proportion to their
    own absorption shares (or to the bin's birth mix where those are
    zero). The moved share is recorded as `folded_share`.
    The move conserves the bin's negative births exactly.
- Flagged variants, for regression and negative tests only. They carry
  `flagged = True`, are never defaults and are not physical modes.
  - `births_scaling_tfmb_step` (`BirthsScalingTFMBStep`): `q = eps w o x0`,
    the TFM-B step model. `tools/tfm_b.py integrate_tfm` divides prompt
    arrivals and delayed emission alike by `k (1 - rho)`.
  - `kernel_scaled` (`KernelScaledMode`): `q = eps w o K(s) x0`. Its births
    response carries the flight kernel and goes to 0 at high omega instead
    of to `eps (1 - beta)`.
- Regions and shapes.
  - `region` multiplies the weights by its mask without renormalizing, so
    the regional modes of a bin partition sum to the uniform mode.
  - `per_bin_modes(op, kind, **kw)` builds one mode per bin that carries
    the mode and skips bins without support.
  - Also exported: `make_mode(kind, **kw)`, `MODE_KINDS` and
    `FLAGGED_MODE_KINDS`.

**Detectors** (`detectors.py`):
`Detector(kind, region=None, normalize='absolute', label=None,
electronics=None, delayed_production=None)`.

- `births`: real births in the region's bins, i.e. prompt and delayed
  emission plus any external source. The closure-B negative births are
  fictitious and excluded: z are real births, and this detector takes no
  direct term.
- `production`: neutrons produced in the region's bins,
  `(1/k) sum_i G_i o F_i(s)` over the region's rows, plus the direct terms
  above. Which F_i is used is set by `delayed_production` (next
  paragraph).
- `absorption`: absorptions in the region's bins,
  `sum_{d in region} Ab^(h)[d, b] F_abs^(h)[d, b](s)`.
  - `Ab^(h)[d, b] = sum_{t in h} bt_absorption_mom[t, 0, d, b] / s_h[b]`
    is the absorption in d per birth of group h in b. Its rows are all mesh
    bins: absorption also happens where nothing is born.
  - It is not divided by k. Absorption per birth is a transport property,
    and the critical normalization rescales production only.
  - Each entry's time kernel is `two_moment` from its own moments M0..M2.
    `build_operator(..., absorption_kernel='gamma')` or `'exponential'`
    selects a diagnostic form. There is no pooled-shape option.
  - Available only on operators whose export carries `bt_absorption_mom`
    (TFM-B P3 mesh A); elsewhere it is refused. The P3 R1 exports carry
    none, so R1 operators refuse the absorption detector and mode.
- `normalize`: `'absolute'` (per unit steady total birth rate) or `'own'`
  (relative to the detector's own steady value).
- Electronics are applied only when asked for, never silently:
  `electronics={'gain': ..., 'time_constant_s': ..., 'delay_s': ...}`,
  through `msrnoise.detector.electronics_response`.
  - The factor `E(omega)` multiplies the detector's whole response, row
    and direct term.
  - It is recorded in the detector name (`+electronics`), the unit and
    `describe()`.
  - It is defined on `s = i omega` only.
- `per_bin_detectors(op, kind, normalize, delayed_production)` gives one
  detector per bin: bins with a birth state for births and production,
  bins with steady absorption for absorption.

**Production at the fission instant** (default; orchestrator decision of
2026-10-03, recorded on the card).

- `delayed_production='fission'` (default): every production type,
  delayed included, goes through its element flight kernel
  (`TFMOperator.flight_kernels()`).
  - The observable is physical: the `delayed_kernel` switch changes only
    the kinetics, never what is measured.
  - Under `delayed_kernel='instantaneous'`, the delayed types' element
    kernels are built on first use. Where the kernel policy cannot build
    them, they are refused like any other element.
- `delayed_production='kinetics'` is an explicit opt-in: the P2a
  definition, kept as a TFM-B parity diagnostic.
  - F_i are the kernels of the kinetics, so under `'instantaneous'` the
    delayed production is counted at the birth instant.
  - The detector is named `production_kinetics` and its unit says so.
  - Under `delayed_kernel='element'` (the default) the two are identical.
  - `delayed_production` given for a births or absorption detector raises
    `ValueError`.
- Why (V1). The preregistered V1 clause measures the kinetic effect of the
  instantaneous switch, about `lambda T`.
  - With the fission-instant detector the 1-G infinite medium deviates by
    3.544e-5 = 0.9945 `lambda T`, largest at the lowest omega. That is
    the low-frequency residue losing the delayed flight time: at DC the
    deviation is `beta T/((1 - beta) T + beta/lambda)` = 3.5440e-5, with
    beta = 0.0064, lambda = 0.0784 /s and T = 4.545e-4 s.
  - With the P2a counting, the observable itself changes as well. The
    deviation grows to 2.909e-3 at 1e3 rad/s (81.6 `lambda T`), outside
    the card's band.
  - On real mesh A (seed 1, `delayed_kernel='instantaneous'`, source
    mode), the two definitions differ by up to 2.52e-3 over
    `REPORTING_OMEGA`.

**State-space realization** (`realization.py`).

- `realize(op, modes, detectors)` returns a `Realization`: A (sparse), B,
  C and D, with `evaluate(omega, deflate=None)`,
  `frequency_response(omega)`, `poles()`, `null_defect()` and `record()`.
- Exponential and balanced-means H2 kernels are phase-type:
  `F(s) = sum_j p_j/(1 + s T_j)` is the output of first-order flight
  states. The TFM response therefore has a finite realization
  `K(s) = C (sI - A)^-1 B + D`. It never evaluates F(s), H_f(s) or
  `I - K(s)`, so it is an independent second algorithm.
- States, in this order:
  - production flight states, one per production entry and phase;
  - precursor states, one per family and receiving state;
  - absorption flight states (absorption detectors only);
  - observer flight states. Only the default production detector under
    `'instantaneous'` has them: the delayed production at the fission
    instant, which the kinetics does not use.
- The births are algebraic and are eliminated. The modes' direct terms go
  into D. Electronics are applied as a factor at evaluation (the delay is
  not rational), not in (A, B, C, D).
- Near DC. Under critical normalization A is singular along the steady
  state.
  - The null vectors are built from x0 and psi, and `psi_null^T x_null`
    equals the operator's low-frequency residue.
  - `evaluate` deflates by column replacement, like the solver, where the
    plain-LU error estimate `delta/omega` exceeds 1e-14.
  - On the V4 systems, a plain LU of the realization errs by 1.5e-10 at
    1e-4 rad/s and 2.0e-11 at 1e-3 rad/s; deflated, it stays <= 1.7e-13.
  - Dense LU up to 1500 states, scipy `splu` above; `poles()` is dense
    only.
- Refusals (`TFMDataError`):
  - kernels that are not phase-type: gamma, pure delay, binned and exact;
  - an instantaneous prompt kernel, which is an algebraic loop;
  - modes without a finite input structure (`kernel_scaled`).
- **Real mesh A** (seed 1). The default `two_moment` operator is refused.
  - In the prompt type, 176 of the 588 elements lie on the gamma (166) or
    pure-delay (10) branch; each delayed type has 174 to 176. In all,
    1229 element-type pairs are not phase-type, carrying 0.12% of the
    steady production.
  - The absorption kernel has 3283 gamma and 97 pure-delay entries of
    5517.
  - With `kernel_policy='exponential'` and `absorption_kernel='exponential'`,
    the realization has 11511 states: 5838 production flight, 156
    precursor and 5517 absorption flight. For 3 modes and 4 detectors it
    matches `tfm.solve` to 3.9e-14 over `REPORTING_OMEGA`, and
    `psi_null^T x_null` equals the operator residue to rounding (difference
    0).

**Measured on real mesh A.** These are read-only scratch probes at
`7168f60` (`00runs/tmp/TASK-20261002-02/P2b/`) on `reprov/eig_seed1`; P5
records the real cases. The closure-B values below are probe diagnostics,
not TRIGA absorption-mode kernels: OD-2 produces none in this card.

- Absorption data: 5517 entries and 0.988 absorptions per birth (0.9815
  from prompt-born and 0.0067 from delayed-born neutrons). The inactive
  columns drop 6.5e-7 of the M0 tally.
  - Kernel branches: H2 2137, gamma 3283, pure delay 97, refused 0.
  - c2 reaches -5.6e-16, inside tau (at most 1.4e-14).
- Births lie in 26 of the 256 bins. 16.7% of the steady absorption lies
  in 212 bins with no births. The library therefore refuses the uniform
  closure-B mode on mesh A: closure B has no birth state there to carry
  the negative births. This agrees with OD-2.
- Closure B restricted to the 26 birth bins, against the uniform nu mode:
  - The ratio is -0.80525 on births and on production from 1e-4 to
    1e-2 rad/s (-0.80529 at 1 rad/s). This is the static worth ratio
    `psi^T q_B` (with `psi^T q_nu = 1`), -0.805246, and the card's OD-2
    value (-0.805 under B, against -1.000 under the local re-absorption
    reading).
  - It is -0.8052 + 0.0044i at 100 rad/s and -0.671 + 0.241i at
    1e4 rad/s.
  - The fold moves nothing there (`folded_share` 0).
- Three modes (source, nu and birth-bin closure B) on four detectors over
  `REPORTING_OMEGA`: backward error <= 9.1e-14. The per-bin nu modes sum
  to the uniform mode to 1.4e-15.

**Synthetic checks.** These are the card's V0b, V1 and V4, run as the
implementer's scratch probes and re-run by the doc writer at `7168f60`
(`00runs/tmp/TASK-20261002-02/P2b/doc-writer/1/`). The CI tests are
written separately by the test author.

| check | measured | card limit |
|---|---|---|
| V0b one-bin closed forms: nu births `N(1+s Lambda)/D` and production `(1+s Lambda)/D`; closure-B births `-N/D` and production `-1/D` (C = 1 and 6; every grouping; exponential, two_moment and gamma; forward and adjoint; 141 omegas over 1e-3 to 1e4 rad/s) | <= 9.7e-15 | 1e-12 |
| V0b, the other rows (source mode, flagged modes, and the absorption detector against its own closed forms with `F_a = 1/(1 + s T_a)`) | <= 9.7e-15 | (none) |
| V0b under `delayed_kernel='instantaneous'`, both production definitions against their closed forms | <= 9.3e-15 | (none) |
| High-frequency limit at `omega T = 1e8`: the four card rows against the closed forms; all rows | <= 5.2e-15; <= 3.7e-14 | 1e-12 |
| `\|K - (1 - beta)\|` for the nu-mode births at `omega T = 1e8` | 0.987/(omega T) | 2/(omega T) |
| Negative tests: births `tfmb_step/nu = 1/N`, `kernel_scaled/nu = F`; production `1/(1 + s Lambda)`, `N F^2` | <= 1.2e-15 | (none stated) |
| Regional modes sum to the uniform mode (every mode kind, flagged included) | <= 2.8e-15 | 1e-13 |
| V2 scale invariance (production arrays and moments x 1.37), every mode and detector | 5.5e-15 | 1e-13 |
| Forward vs adjoint; backward error | 1.3e-14; 1.9e-15 | 1e-12 |
| V1, element kernel: production per unit relative absorption vs `g_uniform_1g * Sigma_a/phi0` (`t1_infinite_medium_1g` grid, 61 points over 1e-4 to 1e3 rad/s; every grouping; exponential and two_moment) | 8.4e-15 | 1e-10 |
| V1, `delayed_kernel='instantaneous'`: maximum deviation (at 1e-4 rad/s) | 3.544e-5 = 0.9945 `lambda T` | [0.5, 1.5] `lambda T` |
| V4 realization vs resolvent (3-bin systems; C = 1 and 6; every grouping; exponential and H2; element and instantaneous; 8 modes x 7 detectors; 41 omegas over 1e-4 to 1e4 rad/s) | 1.7e-13 (abs-max per omega); 1.8e-13 pointwise | 1e-10 |

- V0b uses k = 1, `F = 1/(1 + sT)`, `Lambda = T`,
  `D(s) = s Lambda + sum_f beta_f s/(lambda_f + s)` and
  `N(s) = 1 - sum_f beta_f s/(lambda_f + s)`.
- The regional sums, scale invariance and forward-vs-adjoint run on random
  4-bin systems with k != 1: C = 1 and 6, 12 modes x 8 detectors, element
  and instantaneous, over `REPORTING_OMEGA`.
- Scale invariance leaves the absorption tallies unscaled. Absorption per
  birth is not divided by k, so scaling those tallies by c scales the
  births and production rows of the absorption modes by c instead
  (checked to 1.5e-15).
- V1 builds the infinite medium from `msr_1g_baseline`
  (`T = 1/(v Sigma_a)` = 4.545e-4 s, k_inf = 1, one family) and uses the
  default production detector. With the element kernel, the births and
  absorption detectors give `-N/D` and `(D - 1)/D` there to 8.5e-15.

**Cost.**

- Real mesh A (52 states): opening the export and building the operator
  takes about 5 s. The solve for 2 modes x 3 detectors over the 61 omegas
  takes 0.12 s.
- Realization of the exponential mesh-A operator (11511 states): its
  build, its evaluation at 61 omegas and the reference solve take about
  28 s. That probe peaked at about 0.7 GB RSS.
- Synthetic probes: V4 (144 realizations) 31 s, the V2 extras 36 s, V0b
  5.5 s, V1 under 1 s.

### P3: manufactured TFM, case schema and `run_tfm` (commit `a0853c3`; review repairs `beed655`)

Files:

- `src/msrnoise/tfm/manufactured.py`, exported from `msrnoise.tfm` as
  `ManufacturedTFM`, `FluxDetector`, `kernel_form_report` and
  `manufactured_from_config`;
- `src/msrnoise/schemas/tfm_case.schema.json` and
  `config.load_tfm_case`;
- `src/msrnoise/workflows/run_tfm.py`;
- `configs/tfm/v5_fv_manufactured_1g.yaml` and one CI step.

`manufactured.py` imports numpy, scipy and the msrnoise FV modules only
(no openmc, h5py or `tools/`). The command line, the case keys, the pin
semantics, the hashes and the exit codes are documented in `docs/reference/tfm.md`,
"TFM kernel cases".

```python
from msrnoise import config, tfm
from msrnoise.tfm import manufactured as mf
m = mf.from_config(config.load_yaml('configs/materials/msr_1g_baseline.yaml'),
                   config.load_yaml('configs/geometries/slab_1d_uniform.yaml'))
op = m.operator('pooled')                      # kernel_policy 'exact'
modes = [tfm.ProductionScalingMode(), tfm.AbsorptionMode(one_group=True), tfm.SourceMode()]
dets = [tfm.Detector('births'), tfm.Detector('production'), mf.FluxDetector(m)]
resp = tfm.solve(op, tfm.REPORTING_OMEGA, modes, dets)
fv = m.fv_response(tfm.REPORTING_OMEGA, modes, dets)
mf.compare(resp.K, fv['K'])['max_rel']         # pointwise; 6.4e-12
```

**The manufactured TFM** (`ManufacturedTFM(mesh, medium, precursors)`;
`from_config(material, geometry)` takes a 1-G material set and a
reflecting `slab_1d` geometry).

- The system is the msrnoise stagnant 1-G FV noise problem: one group, a
  uniform scalar medium, a reflecting slab and `u = 0`
  (`operators.check_stagnant_medium`, `check_precursors`). It needs at
  least one precursor family.
- The birth states are the cells, for every born type and every
  grouping.
- A unit birth in cell b is the source density `e_b/vol_b`. Its flux is
  `R(s) e_b/vol_b`, with the resolvent `R(s) = (s V^-1 + A)^-1`,
  `V^-1 = 1/v` and `A = Sigma_a - L`. Here L is the FV `div(D grad)`
  (`mesh.laplacian_reflecting`).
- Exact per-birth production transfer, integrated over the receiving
  cell: `P(s)[d, b] = nu_Sigma_f vol_d R(s)[d, b]/vol_b`. This is the
  card's `diag(nu Sigma_f)(s V^-1 + A)^-1`. The factor `vol_d/vol_b` is
  the per-birth normalization; it equals 1 on a uniform mesh.
- Exact moments:
  `M_n[d, b] = n! nu_Sigma_f vol_d [(A^-1 V^-1)^n A^-1]_db/vol_b`. They
  are the Taylor coefficients of `P(s) = sum_n (-s)^n M_n/n!`.
- Exact element kernel: `F[d, b](s) = R(s)[d, b]/A^-1[d, b]`, given to
  the operator as the kernel form `exact` (`kernels.ExactField`).
  - The complement is cancellation-free:
    `1 - F = [R(s) (s V^-1) A^-1]_db/A^-1[d, b]`.
  - The declared mean is `[A^-1 V^-1 A^-1]_db/A^-1[d, b]` and the second
    moment `2 [(A^-1 V^-1)^2 A^-1]_db/A^-1[d, b]`.
  - `A^-1` must be entrywise positive, so every element has a kernel;
    otherwise `TFMDataError`.
- Precursors are emitted in their own cell (stagnant fuel), with
  `H_f = lambda_f/(lambda_f + s)`.
- The production kernel does not depend on the born type (one energy
  group). The born-type independence assumption therefore holds exactly,
  and the `pooled`, `family` and `blind` groupings describe one system.
- Criticality. On a uniform reflecting medium `L 1 = 0`, so
  `k = nu_Sigma_f/Sigma_a` exactly.
  - The steady births are `x0 = vol/sum(vol)` (unit total birth rate),
    the left Perron vector is `psi = 1` (`psi^T x0 = 1`), and the steady
    flux is `phi0 = 1/(Sigma_a sum(vol))`.
  - The FV reference uses `nu_Sigma_f/k`, because the critical
    normalization divides production by k.
- Born-type arrays use the joint normalization of the TFM-B exports, per
  unit total steady birth rate. Type j has the steady birth fraction
  `born_fraction[j] x0[b]`, with `born_fraction = (1 - beta, beta_1, ...)`.
  The absorption moments use `Sigma_a` in place of `nu_Sigma_f`, and the
  closure-B mode uses them.
- `record()` (the manifest's `model`) gives k, the mean flight time, the
  element c2 range and the normalization texts. Its `applicability` is
  `manufactured_code_verification`.

**FV reference** (`ManufacturedTFM.fv_response(omega, modes, detectors)`).

- It solves `operators.noise_block` (`exp(+i omega t)`, prompt-only
  fission on the neutron rows) with `nu_Sigma_f/k`, by scipy `splu`. The
  right-hand sides `[b_n; b_C]` are stacked:
  - nu mode (`production_scaling`, all types):
    `perturbations.fission_forcing(phi0, w, nu_Sigma_f/k, precursors)`.
    A subset of production types uses the same arithmetic, restricted to
    those types.
  - closure-B absorption: `perturbations.absorption_source(phi0, w,
    Sigma_a)`, with `b_C = 0`. Closure B is exact in 1-G FV.
  - source mode: the births density `q/vol` (q defaults to x0; a region
    masks it).
- Observables, integrated over the region's cells:
  - births: `(1 - beta) (nu_Sigma_f/k) phi + sum_f lambda_f C_f`, plus the
    births the mode adds directly (the nu mode's extra prompt births, the
    source mode's source);
  - production: `(nu_Sigma_f/k) phi`, plus the nu mode's extra
    production;
  - flux: `phi`.

  `normalize: own` divides by the steady value, and electronics multiply.
- The componentwise backward error of each block solve is recorded.
- Flagged modes and source modes with a `state_vector` have no FV
  counterpart (`ValueError`).

**Flux observable** (`FluxDetector(model, region=None,
normalize='absolute', label=None, electronics=None)`).

- It is the volume-integrated flux in the region's cells per unit steady
  total birth rate:
  `R_phi(s)[(h, b)] = sum_{d in region} vol_d R(s)[d, b]/vol_b`, the same
  for every born-type group h.
- Unit under `normalize='absolute'`: volume-integrated flux [n cm/s] per
  unit steady total birth rate [n/s], for a unit transverse area. Under
  `'own'` it is relative to the detector's steady value. On V5 the steady
  total is `1/Sigma_a` = 100 cm.
- It is a transport quantity, so it is not divided by k.
- Direct terms:
  - closure B: the flux of the fictitious births, `R_phi(s) q_B` (the
    future flux of the removed neutrons);
  - nu mode: none. Its extra production makes births, which are in z.
- It belongs to the manufactured model only. It refuses an operator whose
  fingerprint or cell count differs from its model's (`TFMDataError`), and
  the loader refuses `flux` in an exports case.
- The TFM `absorption` detector is refused in manufactured cases. Its
  two-moment absorption kernel is not exact on the slab. Against the FV
  absorption on the V5 slab and grid (every grouping; `normalize`
  `absolute` and `own` alike):
  - the total absorption detector is up to 4.4e-2 off pointwise (1.1e-5
    in the abs-max form);
  - a regional one (left or right quarter) is up to 0.70 off pointwise
    (1.7e-5 abs-max). The worst points are modes on the opposite quarter
    (nu, closure-B or source) at 1e4 rad/s, where the FV response is
    3.4e-8 of its maximum over omega. With uniform or same-quarter modes
    the regional detectors stay within 2.6e-2.

  The implementer's probe `p1_v5_fv.py` measured the total detector; the
  doc writer measured both at `beed655`. Every other detector there
  agrees to <= 6.5e-12.

**Element histograms** (`ManufacturedTFM.histogram(edges=None,
overflow=True)`; the binned-kernel tests).

- The exact production density is integrated over the TFM-B P2
  fixed-source time bins, `P2_TIME_EDGES` = `tools/tfm_b.time_edges(-8,
  -1, 10)`. These are 72 edges, `[0, 1e-8, ..., 0.1]` s, so 71 bins: the
  first is `[0, 1e-8)` s, then 70 log bins at 10 per decade up to 0.1 s.
- **Overflow-bin convention.** One more bin holds the exact tail beyond
  0.1 s, so each element's bins sum to its M0. That makes 72 time bins.
  - The uniform-in-bin kernels (`binned`, `binned_moment`,
    `binned_shift`) need a finite upper edge for this bin. It is set to
    `0.1 x 10^0.1` s = 0.1259 s, one more log bin (`OVERFLOW_FACTOR`).
  - On the V5 slab the overflow bin carries 2.85e-96 of M0.
- Evaluation: an eigendecomposition of the symmetrized
  `vol^1/2 A vol^-1/2`. Each mode adds the bin weight
  `exp(-r t_j) (-expm1(-r dt_j))/lambda`, so no difference of O(1) terms
  is formed.
- Roundoff:
  - Negative roundoff in the early bins of far elements is clipped at 0.
    Its total is recorded as `clipped_negative`: 4.5e-17 of `sum M0` on V5.
  - The largest relative containment error `|sum_bins - M0|/M0` is
    7.6e-13, on an element at 1.2e-4 of the largest M0.

**Case workflow** (`run_tfm`; docs/reference/tfm.md, "TFM kernel cases").

- `source.kind: manufactured` builds the model from the case's material
  and geometry. Gates:
  - every exact-kernel operator (primary and variants) against the FV
    reference;
  - the kernel-form report's asserted relations;
  - the backward error of every TFM and FV solve.
- `source.kind: exports` builds one operator per pinned replica. In P3 it
  is gated by the backward error only; the label is
  `solid_fuel_workflow_verification`.
- The manifest records:
  - the inputs with their sha256 and, for exports, the P1 check results;
  - k per replica with `sum M` and `k/sum M - 1`;
  - the grouping and, per operator, the kernel policy with its form
    shares;
  - the fallback sensitivity (exports with a fixed-source binding);
  - `delayed_kernel`, `shape_source`, the closure labels
    (`closure_status`) and the born-type independence assumption;
  - both parameter conventions with their difference, and the residue
    split into flight and delay parts (`parameters`);
  - the axes: `K[omega, detector, mode]`, `exp(+i*omega*t)`, rad/s, and
    each mode's and detector's unit;
  - the thread environment (`OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`,
    `MKL_NUM_THREADS`);
  - the repo HEAD and dirty flag (tracked files modified; null for an
    installed package);
  - the `applicability` label, the wall time and the peak RSS;
  - the resolved `operator` and `variants` blocks. An exports case's
    default `kernel_policy` is resolved at load (`config.load_tfm_case`),
    so these blocks never hold `null`.
- Per-operator records are keyed by the operator label: `primary` for the
  operator block, the id for a variant. The npz arrays follow the same
  labels: `K` and `backward_error` (and `rel_err_fv` for a gated
  manufactured operator) belong to the primary, and `K_variant_<id>`,
  `backward_error_variant_<id>` and `rel_err_fv_variant_<id>` to a
  variant. The loader refuses a variant id `primary`. `run_tfm` refuses
  a repeated label before computing, and it refuses to write an npz array
  twice.
- Each solve record (`operators.<label>.solve`; for exports
  `operators.<label>.per_replica[].solve`) lists `mode_ids` and
  `detector_ids` beside the mode and detector names. Its `units.modes`
  and `units.detectors` are keyed by id. Names need not be unique: one
  kind and region with another `normalize` has the same name, and a
  name-keyed record would drop an entry.
- A manufactured run also records the `model` record, a per-operator
  `fv_comparison` (pointwise and abs-max) and the `kernel_form_report`.
  `fv_comparison.pointwise_max` gives the pointwise maximum over omega for
  each (detector, mode) pair, under the key `'<detector id>/<mode id>'`
  (`pointwise_max_keys: 'detector id/mode id'`).

**V5 (CI case `configs/tfm/v5_fv_manufactured_1g.yaml`).**

- Setup:
  - material `msr_1g_baseline`: D = 1 cm, v = 2.2e5 cm/s,
    `Sigma_a = nu_Sigma_f` = 1e-2 /cm, one family with beta = 0.0064 and
    lambda = 0.0784 /s;
  - geometry `slab_1d_uniform`: 100 cm, 64 cells, reflecting;
  - so k = 1 and `T = 1/(v Sigma_a)` = 4.545e-4 s. T is also the
    production-weighted mean flight time `psi^T M1 x0/psi^T M0 x0`, and
    `omega T = 1` is at 2.2e3 rad/s;
  - grid 1e-2 to 1e4 rad/s, 61 log points.
- Operators: `pooled` (primary) and the variants `family` and `blind`, all
  with `kernel_policy: exact`, `delayed_kernel: element` and critical
  normalization.
- Modes:
  - the nu mode, uniform and on the left quarter;
  - closure-B absorption, uniform and on the left quarter;
  - the x0-shaped source.
- Detectors:
  - births: total, left quarter and right quarter;
  - production: total and left quarter;
  - flux: total, left quarter and right quarter.

  The quarters are `x_range_cm` [0, 25) and [75, 100), 16 cells each.
- **Gate definition** (`fv_reference`).
  - The statistic is the pointwise relative error `|K_tfm - K_fv|/|K_fv|`
    (abs denominator at each point). Its maximum is taken over omega,
    detectors and modes, per operator, and the gate takes the largest over
    the gated operators.
  - It passes at <= `rtol` = 1e-9.
  - The abs-max form `max_omega |d|/max_omega |K_fv|` per (detector, mode)
    is recorded beside it (`max_rel_absmax`). The pointwise form is never
    smaller, so it is the stricter one. The card states the 1e-9 tolerance
    with abs-max denominators; the gate applies it to the pointwise form.
- Measured: the doc writer re-ran the case at `beed655` with
  `OPENBLAS_NUM_THREADS=OMP_NUM_THREADS` = 1, 2 and 4. Each run exited 0.
  The 2-thread npz is bitwise equal to the doc writer's 2-thread run at
  `a0853c3`, except `physics_sha256` and `source_sha256`.

| quantity | measured | limit |
|---|---|---|
| `fv_reference`, pointwise (pooled, family, blind), 1 and 2 threads | 6.463e-12 (6.46285e-12, 6.46285e-12, 6.46292e-12) | 1e-9 |
| the same, 4 threads | 6.463e-12 (6.46273e-12, 6.46273e-12, 6.46292e-12) | 1e-9 |
| abs-max form, same comparison | 5.817e-12 | (recorded) |
| per-omega maximum: up to 1 rad/s; 1-10 rad/s; 10 rad/s and above | 6.46e-12; 1.40e-12; 9.1e-13 | (none) |
| backward error, TFM (2 threads; 1 and 4 threads) | 8.13e-14; 7.68e-14 | 1e-12 |
| backward error, FV block | 3.05e-16 | 1e-12 |
| `K` at 1 thread against 2 threads; against 4 threads (abs-max relative) | 4.9e-16; 2.6e-16 (`K_fv` bitwise equal) | (none) |

- Hashes at `beed655`: `case_sha256` `2e910dee…`, the same as at
  `a0853c3`, and `physics_sha256` `dcee11b9…`. At `a0853c3` the physics
  hash was `f1d6f4b4…`: regions were hashed as spelled, not as their
  resolved cells (docs/reference/tfm.md, "TFM kernel cases", "Hashes"). An artifact
  written before `beed655` therefore carries the old physics hash for the
  same physics.
- The measured difference matches the FV solve's own error near DC.
  - For the uniform nu, closure-B and source modes on total births and
    production, the one-bin closed forms of V0b hold on this slab.
  - Against them the TFM is <= 1.2e-14 off, and the FV is 6.45e-12 off at
    1.26e-2 rad/s. These are from the implementer's `p2_closed.py`, re-run
    by the doc writer at `beed655`.
- With `fv_reference.rtol` 1e-13 the case exits 1 with all three files
  written and `verification_passed: false` (doc-writer re-run at
  `beed655`).
- Run time at `beed655`: 2.4-2.5 s elapsed at 1, 2, and 4 threads (the
  manifest's `wall_time_s` 2.0-2.2 s); peak RSS 96-98 MB. At `a0853c3` on
  a loaded host it was 4.5 s at 2 threads and 14.8 s at 1 thread.

**Kernel-form report** (`kernel_form_report`; manifest
`kernel_form_report`, npz `kf_*`).

- The forms:
  - `exponential`, `gamma` and `two_moment` are built from the exact
    moments;
  - the raw `binned` and `binned_moment` kernels are built from the exact
    histogram. `binned_shift` is optional and reported only.

  Each runs as the policy `<form>` or `<form>>two_moment`. Every element
  has a histogram, so on V5 each form carries share 1.0.
- Error: pointwise `|K_form - K_exact|/|K_exact|`, on the uniform nu mode
  and the total births detector (the function's defaults; in a case the
  loader requires exactly this mode and detector).
- Closed-loop rule:
  `rule = (omega^2/2) |N(s) psi^T dM2 x0|/(psi^T M0 x0 |1 - mu(i omega)|)`.
  - `dM2 = M2 - 2 M0 o T^2`, with `T = M1/M0` per element (per-birth total
    production moments).
  - `N(s) = 1 - sum_f beta_f s/(lambda_f + s)`.
  - `mu` is the dominant eigenvalue of `K_hat(i omega)` with the exact
    kernel.
- The assertions test accuracy, not a convergence order. They are gated
  through `verification.kernel_forms`.

| assertion | band | points | measured | limit |
|---|---|---|---|---|
| `closed_loop_rule`: exponential error / rule | `omega T <= 0.1` (to 200 rad/s) | 44 | 0.9743-1.0000 | [0.5, 2] |
| `two_moment_gamma_below_exponential` | `omega T <= 1` (to 2.0e3 rad/s) | 54 | two_moment/exponential <= 0.0980; gamma/exponential <= 0.2302 | < 1 |
| `binned_moment_at_or_below_binned` | `omega T <= 0.5` (to 1e3 rad/s) | 51 | binned_moment/binned <= 0.4554 | <= 1 |

- Reported only:
  - gamma lies above exponential at 7.9e3 and 1e4 rad/s, as the card's
    probe found (from 7.9e3 rad/s);
  - two_moment is never above exponential on the grid;
  - binned_moment lies above raw binned from 2.5e3 to 7.9e3 rad/s (6 grid
    points; the card's probe: from 2.5e3 rad/s) and below it again at
    1e4 rad/s.
- Errors against the exact kernel (pointwise):

| omega [rad/s] | omega T | exponential | gamma | two_moment | binned | binned_moment |
|---|---|---|---|---|---|---|
| 1e-2 | 4.5e-6 | 5.2e-9 | 4.0e-15 | 1.6e-15 | 4.9e-5 | 2.2e-10 |
| 1 | 4.5e-4 | 6.5e-6 | 5.2e-10 | 2.2e-10 | 6.2e-4 | 2.8e-7 |
| 10 | 4.5e-3 | 5.3e-4 | 4.2e-7 | 1.8e-7 | 5.1e-3 | 2.3e-5 |
| 100 | 4.5e-2 | 9.1e-3 | 7.3e-5 | 3.1e-5 | 8.6e-3 | 3.9e-4 |
| 1e3 | 0.45 | 6.6e-2 | 6.4e-3 | 2.8e-3 | 7.2e-3 | 3.3e-3 |
| 1e4 | 4.5 | 3.4e-2 | 4.1e-2 | 9.7e-3 | 2.2e-3 | 2.1e-3 |
| max (at rad/s) | | 8.04e-2 (2.0e3) | 4.14e-2 (7.9e3) | 1.34e-2 (5.0e3) | 8.65e-3 (158) | 4.33e-3 (2.0e3) |

- The raw binned error does not vanish toward DC: 4.9e-5 at 1e-2 rad/s and
  5.1e-3 at 10 rad/s. The binned_moment tilt matches each element's M1
  and brings these to 2.2e-10 and 2.3e-5.
- Element data:
  - c2 ranges from 0.100 to 2.037. The elements with `c2 >= 1` (the H2
    branch of two_moment) carry 0.474 of the production.
  - binned_moment clips no element (0 of 4096); its tilt is -0.2299 on
    every element.

**Exports source on real data** (a probe, not a shipped case). The
implementer's `probes/cases/triga_A_smoke.yaml` was re-run by the doc
writer at `beed655` (4 threads, 36 s, peak RSS 780 MB). Inputs:

- the P3 `reprov` mesh-A seeds 1-5;
- the P2 fixed-source check;
- both `gates_v2` records.

Results:

- exit 0, with `applicability: solid_fuel_workflow_verification`;
- backward error 9.9e-14;
- fallback sensitivity 3.17e-5. This is the change of K(omega) when the
  `two_moment` fallback for elements without a fixed-source kernel is
  swapped for `exponential`: per omega, `max|K_alt - K_ref|/max|K_ref|`
  over the births and production detectors of the default source mode,
  then the largest over the grid and the replicas;
- `k/sum M - 1` = -3.65e-8 and -2.11e-7 on seeds 4 and 5, and at most
  2.3e-16 in magnitude on seeds 1-3.

P5 ships the real TRIGA cases.

**CI.** `.github/workflows/test.yml` has the step "TFM-C V5 manufactured
case (run_tfm)":

```bash
.venv/bin/python -m msrnoise.workflows.run_tfm configs/tfm/v5_fv_manufactured_1g.yaml --output-dir 00runs/ci_tfm_v5
```

It runs after the four `run_case` workflows and before the installed-wheel
step. The installed-wheel step reruns pytest only, and it was not
exercised locally: the `.venv` has no setuptools, and build isolation
needs the network.

### P6a: OpenMC multigroup campaign, slab series references and the V7/V8 runs (commit `b033a54`; fix `33c6a26`)

On 2026-10-03 the owner directed the OpenMC work to the LAN host `tnas`
(Intel i7-8700K, 6 cores / 12 threads). P6 is split in two:

- **P6a** (this section) was pulled forward to run in parallel with P2b-P5.
  It comprises the multigroup (MG) tooling and registry entries, the
  `analytical.py` series references and their CI checks, the preflight
  pilot, and the preregistered V7/V8 transport runs and exports on `tnas`.
  The results were copied back to `00runs/tfm_c_mg/2026-10-03/`.
- **P6b** (after P4/P5, in card order) evaluates the V7/V8 gates, which
  need the P4 statistics.

The split changes no threshold, history count or model. **No V7 or V8 gate
result is stated in this section; the gates are in "P6b" below, and all
pass.** Agreement in P6b verifies the solver chain and
the transport-vs-diffusion modeling, not nuclear data: the MG cross
sections come from the msrnoise material.

The work was done on branch `tfm-c-p6` (from `7168f60`), merged into
master at `2c92efd`:

- `b033a54` (feat): `tools/tfm_c.py`, `configs/tfm/mg_v7_infinite_1g.yaml`,
  `configs/tfm/mg_v8_slab_1g.yaml`, the slab series in
  `src/msrnoise/analytical.py`, and the MG registry entries, with
  `readers`, `layout`, `dataset` and `validate` generalized to C families
  and config mesh keys;
- `23601dd` (test): `tests/test_tfm_c_p6.py`;
- `33c6a26` (fix): the NaN `k_combined_std` allowance, NaN-aware
  comparisons (`validate`, `tools/tfm_provenance.py`), and generate-time
  refusals that leave no partial deck.

Usage is in `docs/reference/tfm_c_tools.md`, "TFM-C multigroup campaign". Line numbers below
refer to `33c6a26`.

**MG library** (`tools/tfm_c.py` `write_mg_library`, line 368;
`material_constants`, line 350). `load_config` (line 257) loads the
campaign YAML, refusing duplicate keys and unknown or missing keys. It then
validates the material with `msrnoise.config.validate(..., 'material_set')`
and requires:

- one energy group (`tools/tfm_c.py` refuses G > 1, line 332);
- a stagnant material, u = 0;
- at least one precursor family;
- `Sigma_t = 1/(3 D) > sigma_a`. Since `33c6a26` this is checked before
  anything is written.

The library is a one-group `openmc.MGXSLibrary` with isotropic
representation and Legendre order 0:

| dataset | derivation | `msr_1g_baseline` |
|---|---|---|
| `total` | `Sigma_t = 1/(3 D)` | 1/3 /cm (D = 1 cm) |
| `absorption` | `sigma_a` | 0.01 /cm |
| `scatter_matrix` | `Sigma_t - sigma_a`, isotropic P0 | 0.32333 /cm |
| `prompt_nu_fission` | `(1 - sum_i beta_i) nu_sigma_f` | 9.936e-3 /cm |
| `delayed_nu_fission` | `beta_i nu_sigma_f` per family i | 6.4e-5 /cm (one family) |
| `chi_prompt`, `chi_delayed` | 1 (one group) | 1 |
| `decay_rate` | `lambda_i` | 0.0784 /s |
| `inverse_velocity` | `1/v` | 4.545e-6 s/cm (v = 2.2e5 cm/s) |

- No `fission`, `kappa-fission` or `beta` dataset is written; the
  prompt/delayed split by beta is explicit.
- The group spans 1e-5 to 2e7 eV at 294 K, and the source energy is 1e6 eV.
- For this material `k_inf = nu_sigma_f/sigma_a = 1` and
  `T = 1/(v sigma_a) = Lambda = 1/(v nu_sigma_f) = 4.545e-4 s`.

What is recorded:

- the config and material path, sha256 and msrnoise `config_hash`. The
  material record is `msr_1g_baseline.yaml` `f5df3fa5…`, and the deck's
  `mg_model.json` also carries its content, the library values, their
  derivation and the constants;
- the `mgxs.h5` sha256 (`204c67ab…` for V7 and V8 alike), recorded in the
  deck file list, the run spec `inputs_sha256` and the run record
  `cross_sections`.

The deck is deterministic: the same config gives the same bytes, and
`mg-generate` refuses an existing deck that differs.

Changes of card TASK-20261124-03 P4 (`8ad86144`), none in a record of
record:

- `mg-generate`: an override replaces the config's value only when it is
  given. `--inactive 0` is recorded as 0 (with `batches` equal to the
  active batches); before, a zero fell back to the config's value
  (`x or default`). `--particles` and `--active` must be positive
  integers, and `--particles 0` exits 2 (T6).
- `mg-run` refuses a `source.h5` whose sha256 differs from the spec's
  `source_file.sha256`. The run loader (`_load_run`, used by `mg-export` and
  `mg-fixed-source export`; `mg-gates` does not call it) refuses unless the run record's
  `extra_inputs_sha256['source.h5']` equals that sha256, and the file on
  disk too when it is present (T5). The 22 run directories checked under
  `00runs/tfm_c_mg/2026-10-03/p6a-r1/` load under this rule (the
  implementer's precheck, as the card's execution record reports it,
  2026-11-24).

**Configs.** Every face of the box is reflective, so the box is an
infinite periodic medium (images) and the fundamental is flat.

| | V7 `mg_v7_infinite_1g.yaml` | V8 `mg_v8_slab_1g.yaml` |
|---|---|---|
| box [cm] | 20 x 100 x 100 | 100 x 100 x 100 |
| meshes (x bins) | `B1` (1), `B4` (4, 5 cm) | `X20` (20, 5 cm), `X50` (50, 2 cm) |
| eigenvalue | 1e5 per batch, 20 inactive + 100 active, seeds 1-10 | 1e5 per batch, 100 inactive + 300 active, seeds 1-10 |
| histories per replica | 1e7 active, 1.2e7 total | 3e7 active, 4e7 total |
| fixed source | seed 101 from replica 1's final bank, 1e5 x 100 = 1e7, meshes `B1` and `B4` | seed 101 from replica 1's final bank, 1e7, mesh `X20` |

- `B1` is the infinite-medium TFM. `B4` is a reflecting slab of
  L = 20 cm, for the series kernel-form report.
- Both campaigns use the same time edges. Edges A are 0 and 10^-8 to
  10^-1 s at 10 per decade (71 bins); edges B are 0 and 10^-9 to 10^-1 s
  at 40 per decade (321 bins).
- Mesh keys match `[A-Z][A-Z0-9]{0,7}`. The TFM-B names `A`, `R1` and `R2`
  are refused because they carry TFM-B prefix semantics.
- The fixed-source seed must differ from every eigenvalue seed.

**Tallies** (module docstring; `EIGEN_MESH_TALLIES`, line 536). Each mesh M
gets the TFM-B P2/P3 set with C families. The collision estimator is used
unless stated:

| tally | filters | scores |
|---|---|---|
| `M_nu_mom` | MeshBorn, Mesh, LifetimeMoment(2) | nu-fission, prompt-nu-fission |
| `M_del_mom` | MeshBorn, Mesh, DelayedGroup(1..C), LifetimeMoment(2) | delayed-nu-fission |
| `M_nu_tl` | MeshBorn, Mesh | nu-fission (track length) |
| `M_abs` | MeshBorn, Mesh | absorption (track length) |
| `M_inv` | Mesh | inverse-velocity (track length) |
| `M_bt_nu` | DelayedGroupBorn(0..C), MeshBorn, Mesh | nu-fission, prompt-nu-fission |
| `M_bt_del` | DelayedGroupBorn, MeshBorn, Mesh, DelayedGroup | delayed-nu-fission |
| `M_bt_abs` | DelayedGroupBorn, MeshBorn, Mesh, LifetimeMoment(2) | absorption |
| `decay` (global) | DelayedGroup(1..C) | delayed-nu-fission, decay-rate (track length) |

- A V7 or V8 eigenvalue run has 17 tallies. They hold 398 results (V7) and
  66772 (V8).
- The fixed-source run tallies nu-fission (collision) on:
  - each of its meshes: `[MeshBorn, Mesh, Time(A)]` and
    `[MeshBorn, Mesh, LifetimeMoment(2)]`;
  - globally: `[Time(B)]`, `[LifetimeMoment(2)]` and
    `[Time(B), LifetimeMoment(2)]`.
- **IFP is not tallied.** In the build used (`1f95c65b9`), `physics_mg.cpp`
  never calls `ifp()` and `score_general_mg` has no IFP score, so the
  scores would be 0. The pilot probe confirms this (below), and every
  manifest records it under `ifp`. The V7 IFP comparison is therefore
  recorded as not run.

**Run record** (`mg_run`, line 792). The OpenMC executable must be given
by its full path, and `OMP_NUM_THREADS` must be set. The input sha256
values must equal the spec. A directory that already holds run outputs is
refused. `OPENMC_CROSS_SECTIONS` and `OPENMC_MG_CROSS_SECTIONS` are removed
from the environment, because `materials.xml` names the run directory's own
`mgxs.h5`.

`run_info.json` is written last, also when OpenMC fails (then the command
exits 2). It records:

- the command, working directory, return code, start and finish;
- `wall_time_s`;
- `histories_total` (particles x batches, inactive included),
  `histories_active` and `histories_per_s_wall` (total histories over wall
  time);
- the host: hostname, CPU model and count, platform, load average at start
  and end, and the OMP/OpenBLAS/MKL thread variables;
- `openmc_binary`: the executable and `libopenmc` sha256, the printed
  commit and the version output;
- the sha256 of `mgxs.h5`, the inputs and the statepoint;
- the peak child RSS;
- `code_snapshot`: the sha256 of `tools/*.py`, `src/msrnoise/**/*.py`, the
  schemas, `configs/tfm/*.yaml` and `configs/materials/*.yaml` of the tree
  that ran, plus whether a git checkout tracks the tool. A copied snapshot
  is identified by these sha256 values, not by the enclosing repository's
  HEAD.

**Eigenvalue export** (`mg_export`, line 1031). It refuses unless:

- the run record is a successful `tfm_c mg-run` with unchanged inputs and
  exactly one statepoint carrying the recorded sha256;
- the statepoint's energy mode is `multi-group`;
- its version, seed, particles, batches and inactive batches equal the
  record and the spec;
- the openmc and h5py statepoint readers agree to 1e-12;
- the DelayedGroupBorn bins are as specified;
- delayed-nu-fission and decay-rate are positive in every family.

The export holds:

- the arrays of each mesh under the npz prefix `<key>_`;
- the born-type derived arrays, computed as `tools/tfm_b_p3.py` and the
  validator do;
- `decay_constant_per_s` = decay-rate / delayed-nu-fission;
- `k_combined_mean` and `_std`;
- the mesh descriptors.

The round trip and the statepoint mapping check must be exactly 0. The
manifest, written last, records:

- the statepoint metadata, including the runtime breakdown;
- the budget, run host, wall time, thread count and binary;
- a raw `sanity` block, which applies no gates;
- the code snapshot at export.

JSON writes a non-finite value as null.

**Fixed-source run** (`fs_generate`, line 1167; `fs_export`, line 1285).

- The source is the export statepoint's final bank at t = 0, with every
  site field preserved except `E`. The MG bank stores the group index in
  `E`, which a file source would read as an energy. `E` is therefore
  written as the geometric mean of the group bounds and checked to map
  back to the banked group under OpenMC's MG source sampling.
- `create_fission_neutrons` is false.
- The export must be the config's `source_replica_seed`, and the config
  sha256 must equal the eigenvalue campaign's.
- `mg-fixed-source export` writes one mesh's kernel (`A`, `M`, `hist_B`,
  `global_moments` and `time_bin_moments_B`, each with mean and std; the
  edges; the mesh descriptor) and a containment record. It reads the time
  edges from the run spec.

**Reading the MG exports** (`msrnoise.tfm`). Two triples are registered:

- `('TFM-C P6', 'mg eigenvalue export', 1)` (`readers.TFM_C_MG_EIGEN`):
  time moments and born types, with an h5 copy;
- `('TFM-C P6', 'mg fixed-source kernel', 1)`
  (`readers.TFM_C_MG_FIXED_SOURCE`): no h5 copy.

Both name `tfm_c mg-run` as the run tool. The eigenvalue export's
provenance chain verifies the run spec its manifest names. The kernel's
chain verifies `tfm_c_mg_spec.json` beside its `run_info.json`
(`Producer.spec_name`). They differ from the TFM-B producers as follows:

- **C families.** `readers.n_families` reads the manifest's
  `delayed_families`, an integer 1..8 (OpenMC `MAX_DELAYED_GROUPS`), and
  refuses anything else.
  - The `family` axis has C positions and `born_type` C + 1
    (`layout.family_axis`, `born_type_axis`, `fixed_axes`; `shape_of` and
    `TFMDataset` take the count).
  - TFM-A/B stay at 6.
- **Config mesh keys.**
  - Every array of mesh K carries the npz prefix `K_`
    (`readers.mesh_prefix`). Keys that do not match
    `[A-Z][A-Z0-9]{0,7}`, and `A`, `R1`, `R2`, are refused.
  - The manifest's `born_type` must list exactly the manifest meshes.
  - Each mesh carries:
    - the P2 mesh-A arrays: the three moment matrices, `nu_fission_tl`,
      `absorption`, `inverse_velocity` and `birth_fraction`;
    - the P3 born-type arrays;
    - the mesh descriptors.
  - The global arrays are `delayed_nu_fission_global`, `decay_rate`,
    `decay_constant` and `k_combined`.
  - The fixed strings (orientation, units, the IFP note, the fixed-source
    normalization) are registry copies of the exporter's.
- **Checks on every mesh.** The born-type consistency, transposition
  (absorption per birth on every mesh with an absorption array), mesh
  descriptor and family-order checks run per mesh instead of on A/R1
  only. The family order needs C >= 2.
- **Binding on the kernel's own mesh.** An MG kernel's `mesh_key` must be
  its one declared mesh (`readers.mg_fixed_source_mesh`). The command
  line's `--fixed-source` binds on that mesh
  (`readers.fixed_source_mesh`, called by `validate._check_cli`); before
  `b033a54` it bound on A only.

**MG kernel-sum limit: a post-results change accepted by the owner**
(`validate.MG_SUM_ROUNDOFF_FACTOR` and `validate._mg_sum_roundoff`).

- The P1 containment check `sum_j A_j = M0` keeps 1e-12 for TFM-B.
- For MG kernels it uses `max(1e-12, 4 n 2^-53)`, with
  `n = particles per batch x Sigma_t/Sigma_a`. That is the expected number
  of analog collisions per batch in a medium without leakage, and every
  collision scores the global bin.

Why: OpenMC sums each tally bin per batch in double precision. In
one-group MG every analog collision scores the same increment
(`w nu Sigma_f/Sigma_t`), so the rounding adds coherently. The relative
error of a batch sum of n scores is then bounded by `n u`, not about
`sqrt(n) u`, and `sum_j A_j` and M0 are two such sums.

| | n | limit | measured `sum A` vs M0 (per element; global) |
|---|---|---|---|
| pilot2 (1e4 per batch) | 3.3e5 | 1.48e-10 | `B1` 2.1e-12; 1.7e-12. `B4` 6.9e-13; 1.7e-12. `X20` 3.7e-14; 1.5e-12 |
| production (1e5 per batch) | 3.3e6 | 1.48e-9 | `B1` 3.0e-11; 3.0e-11. `B4` 2.8e-12; 3.0e-11. `X20` 8.1e-13; 3.0e-11 |

The pilot's global sums and its `B1` element (1.5-2.2e-12) exceed the P1
limit of 1e-12, which is how the issue was found. The owner accepted the change after the pilot results
existed; the card's execution record carries it. TFM-B kernels keep 1e-12:
their CE scores vary, and 1.7e-14 was measured.

**NaN `k_combined_std` allowance** (`33c6a26`; `readers.NAN_ALLOWED`
and `validate._nan_allowed`).

The mechanism:

- The V7/V8 medium has no leakage (a reflective box) and analog
  absorption. Every history is absorbed once, with its full weight, and
  the absorption estimator scores `nu_sigma_f/sigma_a` for it.
- OpenMC's absorption k estimator is therefore exactly 1.0 in every batch,
  with zero batch variance.
- `openmc_get_keff` (`eigenvalue.cpp`) takes the three-estimator branch
  with a singular covariance matrix:
  - on 13 of the 20 production replicas, the covariances of the absorption
    estimator with the collision and track-length estimators are exactly
    0. Then `k_combined` = 1 exactly and its std is 0;
  - on the other 7 (V7 seeds 3, 5, 6, 7; V8 seeds 3, 6, 10), one or both
    of them are one-ulp residues (±1.4e-16 on V7, ±1.9e-16 on V8). The
    variance sum `S[0]` is then -1.6e-31 to -1.1e-29, its square root is
    NaN, and `k_combined` = 1 within 4.6e-14.

A Python re-implementation of `openmc_get_keff` reproduces the statepoint
`k_combined` of all 20 replicas: the mean bitwise, and the std as 0 or NaN.
This is the implementer's `diag_kcomb.py`
(`00runs/tmp/TASK-20261002-02/P6/implementer/3/`, scratch), which reads
only the statepoints; the doc writer re-ran it with the same result.

`k_combined` is therefore deterministic here and carries no Monte Carlo
information. The informative k values are the collision and track-length
estimators. Their per-replica std is 2.9e-4 to 3.4e-4 on V7 and 1.7e-4 to
1.9e-4 on V8 (statepoint global tallies).

The allowance:

- It covers `k_combined_std` of the MG eigenvalue export only. Since
  `1276fdc` (2026-11-07) `NAN_ALLOWED` has a second entry,
  `nu_fission_global_std` of the MSRE delayed-column export, allowed
  when the manifest's `merge.nu_fission_global_std` is null
  (`docs/MSRE_OPENMC_TFM.md`, "Delayed-born columns (P7)").
- The array must hold no ±inf.
- The manifest's `statepoint_metadata.k_combined[1]` must record the same
  value as null (JSON's form of NaN).
- The result is a `values` **warning** carrying the reason.
- Any other NaN or inf, and a NaN in any TFM-B export, is still refused.

`33c6a26` also changed the comparisons:

- `npz_equals_h5` treats NaN as equal to NaN at the same position;
- `tools/tfm_provenance.max_abs_diff` (the exporters' round trip) counts
  NaN against NaN as 0 and NaN against a number as inf. Before, the
  built-in `max` dropped a NaN unless it came first.

Before `33c6a26`, the reader of `b033a54` refused the 7 replicas on
`values` and `npz_equals_h5` (`p6a-r1/read_check_eig_v7`,
`read_check_eig_v8`).

**Slab series references** (`src/msrnoise/analytical.py`, line 25 to the
end).

The model:

- A homogeneous slab `0 <= x <= L` with reflecting faces is the periodic
  medium of period 2L, so a cosine (plane-wave) expansion with
  `B_n = n pi/L` is exact.
- With `s = i omega` and `Sigma = Sigma_t + s/v`, the scalar-flux response
  of `cos(B x)` per unit isotropic source is:
  - transport (one speed, isotropic scattering):
    `G = Lambda/(1 - Sigma_s Lambda)` with `Lambda = arctan(B/Sigma)/B`.
    It is evaluated cancellation-free as
    `a/(Sigma_a + s/v + Sigma_s (1 - a))`, with `a = arctan(z)/z`,
    `z = B/Sigma`, and `1 - a` from its Taylor series for |z| < 0.5.
    `slab_mode_green` then forms `a = 1 - (1 - a)`, so `a` has an
    absolute error of about 1.1e-16 (eps/2). At large z, where
    `a ~ pi/(2 z)`, that is a relative error of order 1e-16 z.
    The series values keep this form. Only the tail bound (below)
    evaluates `a = arctan(z)/z` directly for |z| >= 0.5 (`7560c60`);
  - diffusion: `G = 1/(D B^2 + Sigma_a + s/v)` with `D = 1/(3 Sigma_t)`.

  At B = 0 both give the infinite medium `1/(Sigma_a + s/v)`.
- The fundamental is flat, so births are flat in every bin and match
  OpenMC's in-bin source shape.

The functions:

| function | gives |
|---|---|
| `slab_mode_green(B, s, *, sigma_t, sigma_a, v, model='transport', D=None, derivative=0)` | `G(B, s)` or its s-derivative of order 1 or 2 (analytic) |
| `slab_bin_cosines(edges, n_terms)` | `B_n` and `C_n(j) = int_bin j cos(B_n x) dx` |
| `slab_element_transfer(s, edges, *, ..., n_terms, derivative)` | `P[d, b](s) = (nu Sigma_f/(L h_b)) [h_d h_b G_0 + 2 sum_n G_n C_n(d) C_n(b)]`: production in bin d per neutron born uniformly in bin b at t = 0 |
| `slab_element_moments(edges, ...)` | `M_n[d, b] = (-1)^n d^n P/ds^n` at s = 0, n = 0..2 (the LifetimeMoment convention) |
| `slab_series_tail_bound(s, edges, ...)` | an upper bound of the omitted tail per element |
| `emission_factor(s, precursors)` | `N(s) = 1 - sum_f beta_f s/(lambda_f + s)` |
| `slab_series_response(omega, edges, weights, *, ..., precursors, mode)` | the mesh-free TFM response: births and production bin integrals for a perturbation weight piecewise constant on the bins |

- `slab_series_response` covers the `production_scaling` mode
  (`q = N(s) w/L`, plus the direct term `w h/L` on production) and the
  `source` mode (`q = w/L`). It uses `z_n = q_n/(1 - N(s) nu Sigma_f G_n/k)`
  with `k = nu Sigma_f/Sigma_a`, and records `k` and `n_terms`.
- Reciprocity: `h_b P[d, b] = h_d P[b, d]`.
- **Truncation.**
  - For transport `G_n ~ pi/(2 B_n)` and `|C_n| <= 2/B_n`, so the
    bin-integrated terms fall like `1/B_n^3` and the tail after N terms is
    `O(1/N^2)`.
  - The bound is
    `(nu Sigma_f/(L h_b)) 8 g (L/pi)^3/(2 N^2)`, with
    `g >= sup_{n>N} |G_n| B_n` taken over a geometric grid of n from
    N + 1 to `2^60.75 (N + 1)` in quarter octaves: 244 points for
    N >= 3, while at N = 1 and 2 rounding merges points (242 and 243).
    Until `7560c60` this section and the docstring said `2^60 (N + 1)`,
    but the grid's exponents `np.arange(0, 61, 0.25)` end at 60.75.
  - Transport (since `7560c60`, REV-ab2cb97-01):
    `g = 1.01 x max(M, pi/2)`. M is the grid maximum of |G_n| B_n from
    the private `_transport_green_direct`, which repeats
    `slab_mode_green`'s algebra but computes `a = arctan(z)/z` directly
    for |z| >= 0.5 (the Taylor series below 0.5, as above). pi/2 is the
    limit of |G_n| B_n as B_n grows (Re Sigma > 0).
  - Diffusion: `g = 1.01 x` the grid maximum of `slab_mode_green`'s
    |G_n| B_n, bitwise unchanged. It does not cancel, and it falls like
    1/B_n (limit 0).
  - The 1.01 covers the grid's gaps. On the card's 448 H1b sets g/sup is
    1.001993-1.010000 against a 50-digit supremum, so the grid misses an
    interior maximum by at most 0.8 % (implementer's A3 check, card
    TASK-20261011-01, execution record; not of record). The CI tests of
    g are `c8869d3` ("H1b tests of the bound", below).
  - Until `7560c60` the transport g was 1.01 x the grid maximum of
    `slab_mode_green`'s own values (P6a). Their relative error, of
    order 1e-16 z, passes 1e-3 at z = 3.2e13 on V8, and near the top of
    the grid (z up to 1.9e23 there) the values are garbage or exactly 0.
    On the planner's 432 sets that g was still an upper bound, but up to
    1.98x the supremum (card H1b, probe 1; not of record).
  - Example, V8 (L = 100 cm, N = 2^20, s = 0): the old grid maximum is
    3.016, at z = 2.7e16, and 91 of the 244 grid values are 0. The
    supremum is 1.5708104 at n = N + 1, and the direct helper agrees with
    the reference within 4.2e-16 relative on every grid point. The old bound
    is 1.92 times the new one. These are the doc writer's probes against
    mpmath at 50 digits, not of record
    (`probe_grid.json` in `00runs/tmp/TASK-20261011-01/H1b/doc-writer/1/`).
  - History: the H2 round-1 review found this as REV-ab2cb97-01 (a nit,
    pre-existing since P6a, proposed for the backlog). On 2026-10-11 the
    owner decided to fix it in TASK-20261011-01, phase H1b (declined:
    "Docstring now, code later", "Backlog only"). The same day the owner
    chose the direct ratio inside the bound (declined: the review's
    capped grid plus pi/2) and a rerun of V7 beside V8. `slab_mode_green`
    and every series value are unchanged. This is a post-results change
    of a reported value; no gate reads the bound (P6b, "Series tail").
  - The default `SLAB_SERIES_TERMS` is N = 2^17 = 131072, and the
    response records N.
  - At the default N, the transport bound per element is 9.5e-12 on `B4`
    (L = 20 cm), 2.4e-10 on `X20` and 6.0e-10 on `X50` (until `7560c60`:
    1.6e-11, 4.6e-10 and 1.1e-9). The unit is production per birth in
    bin b; with k = 1 its column sum is 1. The diffusion bounds are
    2.9e-16 to 9.2e-14, bitwise unchanged (doc writer's probe at
    `7560c60` and `a6c629c`, `msr_1g_baseline`, s = 0 and 1e3 i,
    `probe_bounds_{tip,base}.json` in the same directory; card H1b,
    probe 2).
  - The card asks for a tail of at most 1e-3 x se. That comparison needs
    the P4 standard errors and is P6b.

**CI checks of the series** (`tests/test_tfm_c_p6.py`, `23601dd`; card
limits). The implementer's self-check
(`00runs/tfm_c_mg/2026-10-03/p6a_local_evidence/series_selfcheck.py`) was
re-run by the doc writer against `33c6a26`, with 4 OpenBLAS threads and
12 s wall, with these values:

| check | limit | measured |
|---|---|---|
| B = 0 term vs the infinite medium (mode, derivatives, one-bin slab `k/(1 + sT)` and moments `k [1, T, 2 T^2]`) | 1e-12 | 2.2e-16 |
| reciprocity (non-uniform bins, complex s, three moments, both models) | 1e-12 | 5.8e-17 |
| diffusion limit (`Sigma_t/eps`, `Sigma_a eps`, `nu Sigma_f eps`, `v/eps`) | 1e-6 at eps = 1e-3 | 4.8e-8 (4.8e-6 at 1e-2; order 2.0 in eps) |
| TFM mesh-term order: mesh TFM from exact element transfers vs the continuous series, nu mode on x < 50 cm, births on 10 bins, 10-80 bins vs 160 (N = 2^18), omega 1-1e3 rad/s | [1.7, 2.3] | 1.89-1.99 |
| FV-vs-diffusion order: `noise_block` + `fission_forcing`, reflecting, 20-160 cells vs the diffusion series on 320 bins | [1.8, 2.2] | 1.9987-2.0000 |
| truncation tail below its bound: `\|P(N) - P(16 N)\|`, N = 2^10 and 2^13, 20 and 50 bins, s = 0 and 1e3 i | ratio <= 1 | 0.13-0.18 at `33c6a26`; 0.16-0.26 at `7560c60` |

The last row changed with the H1b bound. The H1b doc writer re-ran the
self-check read-only at `7560c60` and at its parent `a6c629c`, with 6
OpenBLAS threads and about 11 s wall (`selfcheck_{tip,base}.json` in
`00runs/tmp/TASK-20261011-01/H1b/doc-writer/1/`; not of record):

- The tails are bitwise equal at both commits. The transport bounds fall
  by 1.90-1.92x, so the transport ratios rise from 0.128-0.134 to
  0.245-0.256. The diffusion ratios stay 0.165-0.175.
- At `a6c629c` the last row's output equals the `33c6a26` record
  (`series_selfcheck.json`) exactly, and the first five rows give the
  same output at both commits.

The CI tests check the same quantities with their own references. They
also cover the plane-wave kernel against quadrature, the small-z branch,
the derivatives against finite differences, refusals, the MG tooling up to
the binary, and synthetic MG exports with C = 1, 2, and 3. Tests on the
pilot data are skipped when `00runs/` is absent.

**H1b tests of the bound** (`tests/test_backlog_20261011_tailbound.py`,
`c8869d3`, with one set added in `618413b`; TASK-20261011-01 H1b,
REV-ab2cb97-01). Review round 1 approved `7560c60`, `9c41f35`, `c8869d3`
and `f961ee6`
(`.collab/reviews/2026-10-12-backlog-h1b-claude__claude-opus-5-5-r1.md`).
Its four nits are fixed by `618413b` (tests: REV-c8869d3-01, -02) and by
the docs commit that follows it (REV-f961ee6-01, -02), which the next
round reviews.

- The reference is r(n) = |G_n| B_n of the transport model in `decimal`
  arithmetic at 60 significant digits. It takes pi from Machin's formula
  and the complex arctan from real arctans, never numpy's arctan. The
  test author cross-checked it against mpmath at 70 digits, 3.2e-49 on
  5040 points (scratch, not of record). sup_ref is the card's: the
  maximum of r over n = N + 1..N + 400, over round((N + 1) 2^(k/16)),
  k = 0..1024, and over 201 points around an interior maximum, together
  with the limit pi/2.
- T-H1b-1 (A1-A3) runs on 17 sets: 16 of the card's H1b-S and a
  constructed opaque absorber (Sigma_t = Sigma_a = 1e6 /cm, L = 1e5 cm,
  N = 1, s = 0).
  - A1: the helper's |G_n| B_n lies within 1.702e-15 of r(n) on every
    grid point (limit 1e-13). The worst set is Sigma_t 10, Sigma_a 1e-3,
    L 100, N 1, s = 1e3 i.
  - A2 and A3: g/sup_ref is 1.01 to 1e-12 on the 13 sets whose supremum
    lies at n = N + 1 or at the limit. On the four interior sets it is
    1.001993 (h2, L 100, N 1, s = 1e4 i), 1.009999999999999 (h2, L 300,
    N 1, s = 1e4 i), 1.009759 (h2, L 300, N 16, s = 5e4 e^(0.6 i)) and
    1.004960 (Sigma_t 10, Sigma_a 1e-3, L 100, N 1, s = 1e3 i).
  - The set (h2, L 300, N 1, s = 1e4 i) pins the grid's spacing
    (`618413b`, REV-c8869d3-02). Its maximum lies at n = 27, which the
    quarter-octave grid contains and a half-octave grid does not. With a
    half-octave grid (the round-1 verifier's mutant V-5), g/sup_ref there
    is 0.9944, so the bound is no longer an upper bound. T-H1b-1 and
    T-H1b-2 then fail on that set, also in a clone without history (test
    author's check). Before `618413b` only T-H1b-4 caught V-5 by default,
    and it skips without history.
  - On the opaque absorber |G_n| B_n = arctan(z) still lies 5.2e-9
    (relative) below pi/2 at the top of the grid, so the limit term
    decides g. Review round 1 ruled that dropping it (mutant M-H1b-2) is
    equivalent on H1b-S at the tests' tolerances (the opt-in run passes
    with it), but not in general. The set stays: it is the only default
    node that pins `max(M, pi/2)`.
  - Opt-in `MSRNOISE_H1B_ALL_SETS=1` runs T-H1b-1 and T-H1b-2 on all 448
    H1b-S sets in about 70 s. A1 is at most 2.627e-15, on two sets with
    the same value (h2, L 100, N 1, s = 1e3 i; h2, L 300, N 16,
    s = 1e3 i). g/sup_ref runs from 1.0019935 to 1.0100000000000027, the
    top on (`msr_1g_baseline`, L 300, N 16, s = 1e3 i), with g read back
    from the bound with the module's constants (`nu_sigma_f` from
    `MATS`, `EDGES_NU` scaled to L). The top's last digits depend on
    those constants, not on the bins: with `nu_sigma_f` = 0.0137 (the
    round-1 verifier's driver) the top is 1.0100000000000022 for every
    bin set tried (review round 2). Round 1 had put that value down to
    its bins. The supremum lies at n = N + 1 on 190 sets, at the limit on
    216 and inside on 42.
- T-H1b-2: on the same 17 sets and the non-uniform bins, the returned
  matrix equals `4 g (L/pi)^3 nu_sigma_f/(L h_b N^2)` with
  g = 1.01 x max(reference grid maximum, pi/2), to 1e-12.
- T-H1b-3: |P(N) - P(2^17)| <= bound elementwise for transport on the
  non-uniform bins `EDGES_NU`, N = 2^9..2^11, s = 0, 1e3 i and
  5e4 e^(0.6 i), `msr_1g_baseline` and h2. The largest tail/bound is
  0.248-0.251 (asserted >= 0.2; the base's rule gives 0.130-0.148).
- T-H1b-4 needs the git history (it skips without `a6c629c`). On all 448
  sets the diffusion bound (D default, D = 1/(3 Sigma_t) and D = 1.3 cm)
  and `slab_mode_green` (both models, derivatives 0-2) are bitwise those
  of `a6c629c`. The transport bound differs from the base's by its
  constant only: old/new 1.5503431199 on h2 (L 100, N 64, s = 0) and
  1.9199845974 on V8.
- T-H1b-5: 20 refusal cases raise `ValueError`, on the transport path
  too.
- The module at `618413b`: 59 passed and 1 opt-in skipped. In a clone
  without history it gives 57 passed and 3 skipped, the two T-H1b-4
  nodes and the opt-in (test author's report).
- Retargets in `c8869d3`:
  - `tests/test_backlog_20261011_workflows.py`: the B53 transport test,
    now `test_b53_transport_tail_bound_is_the_formula_with_the_accurate_g`,
    computes g from its own direct-ratio formula.
  - `tests/test_tfm_c_p6.py`: its docstrings give the `7560c60` values
    (tail/bound transport 0.240-0.257, diffusion 0.160-0.175).
  - `tests/test_tfm_c_p6b.py` and `tests/test_git_env_hygiene.py`: the
    p6b-r3 records (P6b, "Runs of record").
- Mutants: the default suite kills 21 of the 23 the test author listed
  (test author's report). Review round 1 ruled the other two equivalent:
  - M-H1b-16 forms the same double expression;
  - the test author's T-7 conjugates s, and G(B, conj s) = conj G(B, s)
    for real material constants, so |G| is unchanged.

  The verifier's own mutant V-5 survived the default nodes until
  `618413b` (above). At `618413b` the earlier kills hold (test author's
  report).
- Suites (owl, 6 threads, native and Haswell kernels, the same counts
  on both):
  - S1 in the worktree: 4 failed, 4979 passed, 101 skipped, 1 xfailed at
    `618413b` (test author's report; review round 1: 4, 4977, 101, 1 at
    `f961ee6`). The 4 are the predicted S021 benchmark-record nodes,
    which fail on `source_sha256` only (H5 or the IET card retargets
    them, whichever lands second).
  - S2, a CI-like `--no-local` clone without `00runs/`: 4757 passed, 327
    skipped, 1 xfailed at `618413b` (test author's report; review round
    1: 4755, 327, 1 at `f961ee6`).
  - With `MSRNOISE_P6B_RERUN_V8=1`, `tests/test_tfm_c_p6b.py` passes
    (110) on both kernels (test author's report and review round 1).
- The doc writer's reruns at `618413b` (6 threads, not of record;
  `00runs/tmp/TASK-20261011-01/H1b/doc-writer/3/`) give the values above:
  - the module: 59 passed and 1 skipped;
  - `ci_subset.json` (17 sets) and `all_sets.json` (448 sets, 73 s);
  - `grid_counts.txt` (242, 243 and 244 points for N = 1, 2 and
    3..20000);
  - `readback.txt`: on the A3-top set, the module's bins, four uniform
    bins and one bin all give 1.0100000000000027.
  - `readback_tie.txt` (`.../H1b/doc-writer/4/`, at `bd94831`):
    - on the A3-top set, `nu_sigma_f` = 0.0137 gives 1.0100000000000022
      with each of those three bin sets;
    - the two A1 sets above both give 2.626867357728152e-15.

  The T-H1b-3 ratios are from `t3_{tip,base}.json` in
  `.../H1b/doc-writer/2/`, at `c8869d3`, whose code and T-H1b-3 are
  unchanged at `618413b`.

**Preflight pilot** (`00runs/tfm_c_mg/2026-10-03/pilot2/`, tnas, 12
threads; a tool snapshot that predates `b033a54`).

- V7 and V8 eigenvalue runs: 1e4 per batch x 10 batches (2 inactive),
  1e5 histories each.
- Fixed-source runs of 1e5 histories.
- Exports, an IFP probe, and two rate probes of 1e6 histories (V8, and V7
  in a 100 cm box).

Findings:

- **MG mode.** The MeshBorn, Mesh, DelayedGroup, DelayedGroupBorn,
  LifetimeMoment and Time filters and the decay-rate score work in MG
  mode. All six pilot exports (three eigenvalue, including the V8 rate
  probe, and three kernels) read with zero refusals and zero warnings; the
  doc writer re-read them at `33c6a26`.
- **IFP probe** (`pilot2/ifp_probe/`):
  - `ifp_n_generation` 2;
  - a global tally of `ifp-time-numerator`, `ifp-beta-numerator`,
    `ifp-denominator` and `nu-fission`;
  - result: the three IFP means are 0.0 and nu-fission is 1.0018.

  IFP is recorded as not run.
- **Rates** (active-batch rate from the statepoint runtime; 1/s):

  | run | active | inactive (no tallies scored) |
  |---|---|---|
  | V7 eigenvalue | 56.5k | 579k |
  | V8 eigenvalue | 80.7k | 606k |
  | V8 rate probe (1e5 per batch) | 79.2k | 609k |
  | V7 rate probe, 100 cm box | 60.9k | |
  | V7 / V8 fixed source | 163k / 220k | |

The earlier pilot (`pilot/diag_v7`, the V7 deck, 2e4 per batch x 6
batches) isolated the cost. Active rates, 1/s:

| tallies | 1 thread | 12 threads |
|---|---|---|
| none | 118k | 631k |
| full set | 15.4k | 59.1k |
| without the track-length tallies | 22.0k | 99.7k |
| `nu_mom` only / born-type only / track-length only | | 206k / 171k / 160k |

The card's cost estimate assumed at least 2e5/s at 12 threads, to be
measured by the pilot. Without tallies the MG transport runs about 6e5/s,
but the full tally set slows it by about a factor of 7.7 at 1 thread and a factor of 10.7 at 12:

- each history makes on average `Sigma_t/Sigma_a` = 33.3 analog
  collisions (no leakage);
- every collision scores the collision tallies of every mesh;
- every track scores the track-length tallies.

The box-size probe (60.9k against 56.5k) shows that the 20 cm box
changes the V7 rate little.

**Projection and stop.**

- V7 projected 31.5 min, above the card's 15 min upper estimate by a factor of 2.1.
- V8 projected 67 min at 3e7 active histories, above the card's 35 min by a factor of 1.9.
- The preflight rule (stop above a factor of 2) stopped the runs.
- The owner (AskUserQuestion) chose to run as configured: about 98 min,
  with V8 at 3e7 active histories.

**Production campaign** (`00runs/tfm_c_mg/2026-10-03/p6a-r1/`, run on
`tnas` and copied back).

- Provenance:
  - every run record shows host `tnas` (i7-8700K, 12 logical CPUs) and
    `OMP_NUM_THREADS` 12;
  - executable sha256 `c9cf7cfe…`, `libopenmc` sha256 `d02cc69b…` and
    printed commit `1f95c65b97d0`, the P3 build;
  - return code 0, and peak child RSS 45-111 MiB.
- Code: the 40 files of the run snapshot (`logs/snapshot_sha256.txt`, e.g.
  `tools/tfm_c.py` `12d93549…`) and the 48-file `code_snapshot` of every
  run record equal commit `b033a54`, so the runs predate `33c6a26`.
- Re-exports with `33c6a26` reproduce the npz sha256 values. The
  implementer re-exported all 20 eigenvalue exports and 3 kernels; the doc
  writer spot-checked V7 seed 3 and the `X20` kernel.

| | V7 | V8 |
|---|---|---|
| replicas | 10 (seeds 1-10) | 10 (seeds 1-10) |
| histories per replica | 1.2e7 (1e7 active) | 4e7 (3e7 active) |
| eigenvalue wall per replica | 155.2-174.5 s | 450.6-454.3 s |
| eigenvalue wall, total | **1715 s** (28.6 min) | **4522 s** (75.4 min) |
| active rate (statepoint) | 58.6k-65.9k /s | 68.9k-69.5k /s |
| wall rate (all histories) | 68.8k-77.3k /s | 88.0k-88.8k /s |
| fixed source | 1e7 histories, **64.8 s** (154k /s), meshes `B1` and `B4` | 1e7 histories, **51.9 s** (193k /s), mesh `X20` |

- The driver ran from 14:57:15 to 16:43:55 EDT, 106.7 min including
  generation and exports. The 22 OpenMC runs total 6354 s (105.9 min).
- V8's active rate stayed below the pilot's 79-81k/s.
- All 49 driver steps completed: 50 markers, the 49 steps plus
  `ALL.done`, and no `.failed`. The steps are, per campaign, generate, 10
  runs, 10 exports, fixed-source generate, run and export (V7: two
  meshes).

**Reads** (`p6a-r1-reads-r2/`, at `33c6a26`, 4 OpenBLAS threads). The doc
writer repeated them into a scratch directory with the same outcome:

- V7 x10 with `--replica-set --compare-h5`, bound once to the `B1` kernel
  and once to `B4`; V8 x10 likewise, bound to `X20`; the three kernels on
  their own.
- Every command exits 0 with zero refusals.
- The only warnings are the 7 NaN `k_combined_std` (`values`) above. The
  replica sets, kernels and bindings carry none.
- The builds are equal, and the no-kernel share is 0 in every replica.
- Before `33c6a26` the same reads refused those 7 replicas.

**P6b notes, recorded before any gate.**

- **beta_hat estimator (owner record).** V7's `beta_hat = beta` to 1e-12
  should use the track-length ratio
  `delayed_nu_fission_global / sum(<mesh>_nu_fission_tl)`, not the
  collision moments. On the pilot exports the ratio was within 2.2e-14
  and the collision moments carried rounding up to 7.7e-12. These are
  pilot figures, not the V7 gate.
- **k.** `k_combined` is the zero-variance absorption identity here, so
  any k comparison should use the collision and track-length estimators.
- **Static fields.** They are flat in both geometries, so the WP5
  static-comparison exit item stays uninformative in this card, as the
  card states.
- **Cross-host edges.** `np.logspace` differs in the last bit between
  `tnas` (i7-8700K) and the development host `owl` (i9-10980XE): 3 of the
  72 A edges and 19 of the 322 B edges differ by 1 ulp (2.2e-16
  relative). The kernel export reads
  the edges from the run spec and the validator from the npz, so the
  artifacts are unaffected. Only a `tallies.xml` regenerated on another
  host differs.

**P6b** (done 2026-10-05; see "P6b" below) scored these gates:

- V7 `beta_hat = beta` and `lambda_hat = lambda` to 1e-12; the scalars
  k_TFM, T_hat, R_hat, Lambda_TFM and beta_eff by the P4 MC-vs-exact rule.
- V7 K(omega) on `B1` against `g_uniform_1g`; the `B4` report; the
  fixed-source binned F report.
- V8 element moments against the series; K(omega) against the series TFM
  and against FV (with the predicted deviation; recorded as an identity of
  the series gate, owner 2026-10-06); the informativeness of the
  transport-vs-diffusion term. The series tail is at most 9.2e-7 se,
  against the card's 1e-3.

### P4: replica statistics, uncertainty and comparison (commits `498b3c6`, `3572feb`, `2c1e48a`, `e8a5d07`)

P4 adds the Monte Carlo (MC) uncertainty of a replica set and the tools
that compare a TFM kernel with a reference. The commit is `498b3c6` on
branch `tfm-c` (parent `2c92efd`), merged into master at `4dcec36`.

- `src/msrnoise/tfm/uncertainty.py` (new): replica statistics, the
  pooled-matrix estimate, the leave-one-out jackknife, the excluded terms,
  systematic spreads, element-moment z and the replica-set driver.
- `src/msrnoise/tfm/compare.py` (new): omega grids and bands, complex error
  and floors, the gate statistics, the reference and point-kinetics (PK)
  adapters, and the discrepancy register.
- `src/msrnoise/schemas/tfm_register.schema.json` (new, Draft 2020-12): the
  register file.
- `src/msrnoise/tfm/operator.py`: `build_operator` is split into
  `operator_inputs` (line 1223), which reads one export's data on one mesh
  (`DATA_INPUTS`, line 1277), and `TFMOperator.from_arrays`. The pooled and
  leave-one-out operators are therefore built by the same code as a single
  replica. The split changes no result. Probe `p5` uses three identical
  synthetic P3 replicas: the driver's replica and LOO kernels equal the K
  of `build_operator` exactly, and the pooled-matrix K is within 3.6e-16.
- `src/msrnoise/tfm/__init__.py`: the re-exports below.

The review repair `3572feb` (P4 findings loop, round 1: REV-498b3c6-01
to -05) changed `compare.py`, the register schema and `__init__.py`
only:

- the field gate locates the 13 preregistered gate omegas on the grid by
  value (REV-498b3c6-02);
- `hotelling_band` takes a Sidak family scope, per observable (default) or
  per gate, and records the gate's overall false-fail rate (REV-498b3c6-01);
- the candidate rule uses the exact smallest T2 over the floor disk
  (`t2_beyond_floor`), with the radial shrink as the conservative fallback
  (REV-498b3c6-03);
- the worth-weighted closure-B births form is N x its production form
  (REV-498b3c6-04);
- `discrepancy_candidates` refuses a T2 of the wrong shape, NaN or negative,
  and a `resolved` register entry no longer silences a candidate that comes
  back (REV-498b3c6-05).

The review repair `2c1e48a` (P4 findings loop, round 2: REV-3572feb-01)
changed `compare.py` only:

- `hotelling_t2` and `hotelling_band` also return `cov_factor`, the
  upper-triangular QR factor U behind the band's T2
  (`cov_mean = U^T U`);
- `t2_beyond_floor` and `discrepancy_candidates` accept it, and the exact
  candidate rule from it uses `hotelling_t2`'s own degeneracy rule, so it
  agrees with the band's T2 (outside the floor disk inf exactly where the
  band's T2 is, otherwise to rounding; the `cov_mean` path keeps its
  64-eps singular threshold);
- `t2_beyond_floor` scales d and the floor by an exact power of two at
  extreme magnitudes, on both paths, and raises on a NaN result.

The pre-merge nit fixes (P4 findings loop, round 3; owner guidance
2026-10-04) change no behavior:

- `e8a5d07` (fix, REV-2c1e48a-01) changes `compare.py` docstrings only:
  the module docstring and `discrepancy_candidates`' `cov_factor` and
  `T2`-only bullets now say that the band consistency and the radial
  shrink's superset hold to rounding;
- `ab90531` (test, REV-02c9ff8-01) extends `tests/test_tfm_c_p4.py`
  (91 tests): the exact-isotropy fallback (U = s I in all four sign
  patterns, and the exactly isotropic replica set (+1, -1, +i, -i) x 2
  through `hotelling_band`), floors between 1e-30 |d| and 1e-8 |d| (the
  tiny-floor cut), and a scale-invariance check that is bitwise only at
  floor 0 and within 16 eps relative with a floor, because numpy's SIMD
  power is not scale-equivariant on every build.

`compare.py` line numbers in this section refer to `e8a5d07`, the merged
version (through line 1366 the numbering is the same as at `2c1e48a`);
the others refer to `498b3c6`. Both `uncertainty.py` and `operator.py`
changed later, in P5 (`dccc277`) and P6b (`53b2669`). The replica pool
was the private `_Pool` at `498b3c6`. Since `53b2669` (TFM-C P6b,
REV-502693c-01) it is the public `ReplicaPool`, `_Pool` is kept as an
alias, and its methods are at `add`, line 423, and `inputs`, line 451.

P4 is a library. No command line uses it yet: `run_tfm` and
`python -m msrnoise.tfm` are unchanged, and the TRIGA cases that report
these statistics are P5. Apart from the standard library and msrnoise
itself, both modules import numpy and scipy only. The register YAML is
read lazily through `msrnoise.config` (`load_yaml`, which refuses
duplicate keys, and `validate`), as the case loader does (`compare.py`
lines 1154 and 1169). The CI tests are written separately by
the test author.

```python
from msrnoise import tfm
modes = [tfm.SourceMode(), tfm.ProductionScalingMode()]
dets = [tfm.Detector('births'), tfm.Detector('production')]
rk = tfm.replica_kernels(replicas, 'A', tfm.REPORTING_OMEGA, modes, dets, binding=b,
                         shape_source='own')           # K_r, pooled, leave-one-out
unc = tfm.kernel_uncertainty(rk)                        # {'record': ..., 'arrays': ...}
op = tfm.build_operator(replicas[0], 'A', binding=b)
pk = tfm.pk_reference(tfm.pk_parameters_tfm_own(op), rk.omega, modes, dets)
band = tfm.hotelling_band(rk.K, pk.K, rk.omega, pk.omega, shape_source='own',
                          detectors=rk.detectors, modes=rk.modes)
band['gated'], band['T2_critical']     # False, 470.986 on the five mesh-A replicas
band['family']['overall_false_fail_sidak']   # 0.0394 = 1 - 0.99^4 (4 observables)
cands = tfm.discrepancy_candidates('A_vs_PK', band['mean'], pk.K, rk.omega,
                                   omega_ref=pk.omega, detectors=rk.detectors,
                                   modes=rk.modes, floor=tfm.Floor(eps_rel=1e-3),
                                   cov_factor=band['cov_factor'],
                                   T2_critical=band['T2_critical'])   # the exact rule
len(cands)                             # 8, all in 1e2..1e3 and 1e3..1e4 rad/s
```

This snippet was run on the P3 `reprov` mesh-A seeds 1-5, bound
to the P2 fixed-source check, at `498b3c6` and again at `3572feb`. With
R = 5 the band rule is reported only, with the reason "R = 5 < 10: little
power". At `3572feb` the 13 gate omegas are all found on the reporting
grid (`gate_source` `'preregistered'`, none missing). The candidate call
was added for the `2c1e48a` repair, and the whole snippet was run at
`2c1e48a` (probe `d12`). It gives the same gate values and 8 candidates,
all with the rule `exact_floor_disk`: births and production, by source
and by nu, each in 1e2..1e3 and 1e3..1e4 rad/s.

**Public API** (lines at `180b8f8`). Re-exported from `msrnoise.tfm`:

| module | names | lines | role |
|---|---|---|---|
| `uncertainty` | `field_stats`, `FieldStats` | 213, 166 | replica statistics of a complex field |
| | `scalar_stats` | 235 | mean, sd, se, R and dof of a real scalar |
| | `jackknife` | 250 | leave-one-out jackknife of any estimator |
| | `replica_kernels`, `ReplicaKernels` | 559, 527 | K per replica, pooled-matrix and leave-one-out K |
| | `kernel_uncertainty` | 687 | the uncertainty record of a replica set |
| | `EXCLUDED` | 71 | the terms never folded into sigma |
| | `systematic_spread` | 284 | spread over single-estimate variants |
| | `moment_z` | 334 | element-moment z with an explicit se source |
| `compare` | `check_grids`, `OmegaGridMismatch` | 166, 160 | omega-grid identity |
| | `complex_error`, `Floor`, `band_summary`, `DEFAULT_BANDS` | 243, 260, 323, 155 | error, floors, band summaries |
| | `sidak_alpha`, `sidak_t`, `scalar_mc_vs_exact`, `scalar_mc_vs_mc` | 351, 359, 439, 461 | scalar rules |
| | `hotelling_critical`, `hotelling_t2`, `hotelling_band`, `FAMILY_LEVEL`, `FAMILY_SCOPES`, `GATE_MIN_REPLICAS` | 510, 521, 682, 135, 143, 148 | the K(omega) field rule |
| | `GATE_OMEGA`, `locate_gate_omega`, `gate_indices` | 138, 203, 194 | the gate omegas, located by value; an index helper |
| | `compare_mc_fields` | 898 | MC against MC fields, unpaired and paired |
| | `Reference`, `reference_from_response`, `reference_from_mpact_layout`, `reference_from_transfer_function` | 964, 980, 987, 1017 | reference adapters |
| | `PKParameters`, `pk_parameters_tfm_own`, `pk_parameters_ifp`, `pk_parameters_gate_record`, `pk_transfer`, `pk_reference`, `mode_weights`, `PK_FORMS` | 1083, 1115, 1127, 1174, 1213, 1270, 1242, 1071 | PK forms and parameters |
| | `Register`, `register_from_dict`, `load_register`, `discrepancy_candidates`, `t2_beyond_floor`, `scalar_candidate`, `reconcile` | 1320, 1356, 1370, 1549, 1421, 1655, 1668 | the discrepancy register |
| `operator` | `operator_inputs` | 2121 | an export's operator data on one mesh |

Module level only:

- `uncertainty`: `bias_flag` (line 277), `operator_scalars` (line 400),
  `reim` and `sample_cov2` (lines 144, 150), `EXCLUDED_TERMS`,
  `SE_SOURCES`, `POINT_ESTIMATE` and `BIAS_FLAG_RULE`;
- `compare`: `band_mask` (line 188), `per_point_t` (line 570),
  `field_stats_safe` (line 951), `GATE_STRIDE`, `TWO_SIGMA`, `OMEGA_RTOL`,
  `DEGENERATE_RTOL`, `HOTELLING_REFERENCE`, `PK_DEFINITION`,
  `REGISTER_RESOLVED` (`'resolved'`), and the exit codes `EXIT_PASS`,
  `EXIT_FAIL` and `EXIT_INVALID` (0, 1, 2).

**Replica statistics** (`field_stats`, line 213). The input is a complex
field `K_r[omega, detector, mode]` over R >= 2 replicas, with ddof 1 and
dof = R - 1 throughout:

| field | definition |
|---|---|
| `mean` | the replica mean: the point estimate |
| `sd` | `sqrt(sum_r \|K_r - mean\|^2/(R - 1))`, the single-run sigma |
| `se` | `sd/sqrt(R)`, which equals `sqrt(trace(cov_mean))` |
| `cov`, `cov_mean` | the 2 x 2 sample covariance of (Re K_r, Im K_r), and `cov/R`, the covariance of the mean (Hotelling's `S_mean`) |
| `gain_sd`, `gain_se` | `sd(ln\|K_r\|)` and `gain_sd/sqrt(R)` |
| `phase_sd`, `phase_se` | `sd(arg(K_r/mean))` [rad], from the ratio and never from a difference of wrapped angles, and `phase_sd/sqrt(R)` |
| `rel_se` | `se/\|mean\|` |

- Gain and phase are NaN where a replica or the mean is 0, for example on
  a regional detector without births.
- Fewer than 2 replicas raise `ValueError`; a non-finite value raises
  `TFMDataError`.
- `scalar_stats` (line 199) gives the mean, sd, se, R, dof and values of a
  real scalar, with the semantics of `tools/tfm_b.aggregate`.

**The replica-set driver** (`replica_kernels`, line 501).

- Every replica's kernel comes from its own operator: its own k, Perron
  vectors x0 and psi, and element means.
- `shape_source` selects the two-moment kernel shapes (c2). The default is
  `'pooled'` (line 504); P2a had left the replica-set default open.
  - `'pooled'`: the mean of the replica moments (lines 542-546). c2 is
    scale invariant, so these are the shapes of `run_tfm`'s summed
    `pool_moment_sets`.
  - `'own'`: each run's own moments.
  - T and the element weights always come from the replica.
- **Pooled-matrix estimate** (`pooled_estimate=True`). One operator is
  built from the replica-mean matrices and moments: every export is per
  source neutron, with equal budgets. Its own moments are its shapes, which
  are the pooled shapes. Its decay constants are
  `sum decay_rate / sum delayed_nu_fission_global` over the pooled
  replicas when every replica carries both tallies, and otherwise the mean
  of the replica decay constants (`ReplicaPool.inputs`, line 432).
- **Leave-one-out (LOO) estimates** (`loo=True`). These are R pooled-matrix
  operators, each without one replica, so their shapes are the LOO pooled
  shapes.
- Refusals:
  - pooling refuses replicas that differ in born types, mesh,
    delayed-moment origin or absorption tallies, and replicas without total
    element moments (`TFMDataError`, `ReplicaPool.add`, line 404);
  - labels must be unique (`TFMDataError`);
  - a set needs at least two replicas (`ValueError`).
- Memory and reads: one running sum and one replica are held at a time.
  With the defaults, each replica's data are read R + 1 times: once for
  the pooled sums, once for its own operator, and once for each of the
  R - 1 LOO pools that contain it.
- The result holds:
  - `K` (R, omega, detector, mode), `K_pooled` and `K_loo` (R, ...);
  - the scalars of every operator (`operator_scalars`, line 364): k,
    `sum M`, `k/sum M - 1`, beta^op in total and per family, `Lambda_c^op`,
    the residue and its delay part, and the P3-convention beta and
    `Lambda_TFM`;
  - a record per operator: k, `sum M`, state count, kernel policy, shape
    source, form shares, backward error and provenance;
  - the largest backward error.

**Point estimate, pooled-matrix estimate and jackknife.**

- The point estimate is the replica mean. This is the card's settled rule,
  after the owner's G2/G6 precedent (`POINT_ESTIMATE`, line 91). The
  pooled-matrix estimate and the jackknife are reported beside it.
- The jackknife (`jackknife`, line 214) runs over the LOO estimates
  `theta_(-j)`:
  - `bias = (R - 1)(mean_j theta_(-j) - theta_pooled)`;
  - `estimate = theta_pooled - bias`;
  - `cov = (R - 1)/R sum_j (theta_(-j) - mean)(theta_(-j) - mean)^T`. It is
    2 x 2 on (Re, Im) for a complex estimator, and `se = sqrt(trace(cov))`.
- **LOO pools are re-summed, never subtracted** (`ReplicaPool`, lines
  381-387).
  Each LOO pool sums the other R - 1 replicas again, in replica order. A
  subtraction from the full sum loses the relative accuracy of sparse
  elements that one replica dominates. On the real mesh-A absorption
  moments it gave `c2 = -4.2e-4`, where c2 >= 0 must hold, so the
  implementer replaced it before the commit.
- **Bias flag** (`bias_flag`, line 241). It is raised where
  `|pooled - mean| > se`, with se the standard error of the replica mean,
  per K point and per scalar. The per-replica estimate is nonlinear in the
  tallies, so the replica mean carries about R times the bias of the
  pooled-matrix estimate (module docstring, lines 40-42). The jackknife
  estimate removes the pooled estimate's leading bias (probe `p2`,
  below).
- **Shape noise.** With pooled shapes every replica uses the same shapes,
  so the replica covariance leaves out the shape noise. The jackknife
  covariance carries it, because the shapes change with every LOO pool.
  With own shapes the replica covariance carries it. `kernel_uncertainty`
  records which case applies (lines 629-634).

Known-truth check (probe `p2`): a ratio estimator `theta = E[a]/E[b] = 2`.
Each replica is the mean of 20 draws, with `a ~ Gamma(2, 1)` and
`b ~ Gamma(0.5, 2)`; R = 10 over 20000 trials, the jackknife over the first
2000.

| estimator | bias | spread |
|---|---|---|
| replica mean | +0.22428 | true sd 0.27551; mean replica se 0.25798 |
| pooled-matrix (`mean a / mean b`) | +0.02235, 10.03 x smaller (R = 10) | true sd 0.22750 |
| jackknife | +0.00100 (se of that mean 0.00511) | mean jackknife se 0.22139 |

The bias flag fires in 9.9% of these trials.

**The uncertainty record** (`kernel_uncertainty`, line 615) returns
`record` and `arrays`.

- `record`:
  - R, dof, labels, the point-estimate rule, `shape_source` and the
    shape-noise note;
  - `field`: `se_max`, `rel_se_max`, `gain_sd_max`, `phase_sd_max_rad`, the
    number of points where gain and phase are undefined, and the
    definitions;
  - `excluded` and `per_element_std_propagated: false`;
  - `pooled`: the bias-flag rule, `n_flagged`, `n_points` and
    `max_pooled_minus_mean_over_se`;
  - `jackknife`: its definition, the ratio of jackknife se to replica se
    (min, median, max), and `max_abs_bias_over_se`;
  - `scalars`: per operator scalar, the replica statistics, the pooled
    value and its bias flag, and the jackknife estimate, bias and se;
  - `config` (the driver arguments) and `backward_error_max`.
- `arrays` (for an npz): `K_mean`, `K_sd`, `K_se`, `K_cov_mean`,
  `K_gain_sd`, `K_phase_sd_rad`, `K_pooled`, `K_bias_flag`,
  `K_pooled_minus_mean_over_se`, `K_jackknife`, `K_jackknife_bias`,
  `K_jackknife_cov`, `K_jackknife_se` and `K_loo`.

**Never folded into sigma** (`EXCLUDED`, line 68; recorded under
`uncertainty.excluded`). The replica scatter of the full nonlinear estimate
is the only sigma.

| term | treatment |
|---|---|
| `per_element_std` | never propagated: per-element tally std ignores the correlations between elements and generations |
| `binned_kernel` | systematic diagnostic: one fixed-source run without replicas, including the tilt-vs-shift spread (`binned_moment` against `binned_shift`) |
| `mesh` | systematic diagnostic: the TFM on one mesh against another (A against R1) |
| `kernel_form` | systematic diagnostic: the spread over kernel representations |
| `kernel_shape_source` | systematic diagnostic: pooled against own shapes |
| `nuclear_data` | not estimated: one cross-section library |

`systematic_spread` (line 248) reports such variants, one estimate each,
against a reference variant (by default the first):

- per omega, `max|K_v - K_ref| / max|K_ref|` over detectors and modes,
  with the abs-max denominator taken at that omega;
- its maximum, and (when omega and bands are given) its maximum per band;
- the spread: max - min over the variants.

It records `folded_into_sigma: false`. A reference that is zero at some
omega raises `TFMDataError`.

**Element-moment z: the se source is the caller's** (`moment_z`, line 298;
P6b open item O1). The card's V8 rule does not say which se defines z, and
the owner decides that. `se_source` is therefore a required keyword with no
default, and any value but the three below raises `ValueError`:

- `'replica'`: se = replica sd/sqrt(R); under the reference z follows
  t(R - 1);
- `'batch'`: se = `sqrt(sum_r batch_std_r^2)/R`, from the exported per-run
  std; z follows N(0, 1) only if those std are right;
- `'max'`: the larger of the two.

Elements enter where the reference is nonzero and
`se/|reference| < rel_se_max` (default 0.10). The result reports:

- z and the element mask;
- the count and share above each threshold (default 3.3 and 5);
- the expected counts under N(0, 1) and t(R - 1);
- with batch std, the ratio of replica to batch se.

No pass/fail rule is applied. Probe `p10` uses synthetic data: R = 10,
20000 elements, a run-to-run sd of 2%, and batch std that understate it 3
times, as generation correlation does.

| se source | max \|z\| | \|z\| > 3.3 (expected under N(0,1); t(9)) | \|z\| > 5 (expected under N(0,1); t(9)) |
|---|---|---|---|
| `replica` | 7.67 | 204 (19.3; 184.6) | 14 (0.011; 14.8) |
| `batch` | 12.19 | 5368 | 1924 |
| `max` | 7.67 | 204 | 13 |

With the replica se, z follows t(9), so "none above 5" fails by chance:
14 observed against 14.8 expected. This is what the O1 note anticipated.
The batch se understate the replica se by a median factor of 2.89 here.

**Grids, bands, complex error and floors** (`compare`).

- `check_grids` (line 151). Two omega grids must have the same length and
  agree pointwise to `OMEGA_RTOL = 1e-12`, relative. Otherwise it raises
  `OmegaGridMismatch` (line 145), a `TFMDataError` subclass: exit 2 in a
  command line that maps `TFMDataError` to 2, as `run_tfm` does. Grids are
  never interpolated. Every comparison that takes two grids checks them:
  `band_summary`, `hotelling_band`, `compare_mc_fields`,
  `discrepancy_candidates` and `Reference.check_grid`.
- `complex_error` (line 228) returns:
  - `e = theta/ref - 1`;
  - the magnitude ratio `|theta/ref|`;
  - the phase `angle(theta/ref)` [rad], never a difference of wrapped
    angles;
  - the log-gain `ln|theta/ref|` and `|theta - ref|`.

  Where ref = 0 the ratio quantities are NaN, and those points are judged
  by a floor.
- `Floor(eps_abs, eps_rel)` (line 244). A point agrees when
  `|theta - ref| <= eps_abs + eps_rel |ref|`. Both values must be finite
  and >= 0. `margin` is `|d|` over that bound.
- `band_summary` (line 308) reports per band and over all points:
  - the largest `|d|`;
  - `max|d| / max|ref|`, with `np.abs(ref).max()` over the band and
    selection, never a signed maximum;
  - the largest pointwise `|e|`, log-gain and phase error;
  - the number of reference zeros and the floor result.

  `select` restricts the detectors and modes (a region of observables).
- `DEFAULT_BANDS` (line 140) are the six decades from 1e-2 to 1e4 rad/s, as
  closed intervals `lo <= omega <= hi` (`band_mask`, line 173). A decade
  point therefore belongs to both of its bands.

Probe `p3` checks these:

- A reference with a zero crossing: a relative-only floor (1e-3) fails at
  the zero, and `eps_abs = 1e-5` passes it.
- References `-1 + 1e-3 i` and `-1 - 1e-3 i`: `angle(theta/ref)` is
  2.0e-3 rad, while the difference of the wrapped angles is -6.28.
- An all-negative reference with theta = 2 ref: the abs-max relative
  difference is 1.0. A signed-max denominator gives -9902 and would pass a
  1e-3 gate vacuously.
- A grid off by 1e-9 relative, and a grid one point short, raise
  `OmegaGridMismatch`.

**Gate rules.** Constants (`compare.py`):

| constant | value | line |
|---|---|---|
| `FAMILY_LEVEL` | 0.99, a 1% family-wise error | 135 |
| `GATE_STRIDE` | 5: the gate omegas are every fifth point of the 61-point reporting grid | 125 |
| `GATE_OMEGA` | `REPORTING_OMEGA[::5]`, read-only: the 13 preregistered gate omegas 1e-2, 10^-1.5, ..., 1e4 rad/s | 127 |
| `FAMILY_SCOPES` | `('observable', 'gate')` | 132 |
| `GATE_MIN_REPLICAS` | 10 | 133 |
| `TWO_SIGMA` | 2.0 | 134 |
| `DEGENERATE_RTOL` | 1e-12 | 151 |

- **Scalars, MC against an exact value** (`scalar_mc_vs_exact`, line 439).
  - It passes when `|mean - exact| <= t_{1-alpha/2, R-1} se`, with
    `alpha = 1 - 0.99^(1/n)` (`sidak_alpha`, line 351): Sidak over the
    gate's `n_scalars`.
  - `sidak_t(10, 5)` is 4.294068, the card's 4.29; scipy's `t.ppf` gives
    the same to 5.4e-14.
  - Probe `p2`: 4000 families of 5 scalars at R = 10 fail at a rate of
    0.0115 (expected 0.01; 3 sigma is 0.0047).
- **Scalars, MC against MC** (`scalar_mc_vs_mc`, line 461).
  - The owner's unpaired rule gates:
    `|mean_a - mean_b| <= 2 sqrt(se_a^2 + se_b^2)`.
  - The paired statistic, from the per-replica differences of the same
    runs, is always reported beside it. When the replica counts or the
    given labels differ it is `defined: false`, with the reason
    (`_pairing`, line 483).
  - Probe `p2`: replicas `y = x + 0.02 + 0.01 noise` give an unpaired z
    of -0.06 (pass) and a paired z of -6.4.
- **K(omega) fields, MC against a deterministic reference**
  (`hotelling_band`, line 682).
  - The statistic is `T2 = d^T S_mean^-1 d` on (Re, Im), with d the
    replica mean minus the reference and `S_mean` the sample covariance
    divided by R (`hotelling_t2`, line 521).
    - It is computed from a QR factor of the centered replicas, so the
      condition number is not squared. Probe `p1`: 5.8e-15 relative to a
      direct 2 x 2 inverse, on 2e5 points.
    - A covariance that is singular to `DEGENERATE_RTOL` gives `T2 = inf`,
      flagged `degenerate`, and fails. The test is on the QR factor: its
      smaller diagonal entry is at most 1e-12 times its largest entry, or
      the factor is zero (`_degenerate_factor`, line 562). This is an
      eigenvalue ratio of the covariance of about 1e-24.
    - Hotelling T2 needs R >= 3.
    - Since `3572feb` it also returns `cov_mean` (..., 2, 2), the
      covariance the statistic uses (`cov_scale` x `S_mean`).
    - Since `2c1e48a` it also returns `cov_factor` (..., 2, 2), the
      upper-triangular factor U of the same QR, scaled by
      `sqrt(cov_scale/(R(R-1)))` so that `cov_mean = U^T U` and
      `T2 = |U^-T d|^2`. QR leaves the signs of its diagonal free (about
      half are negative on random replicas, probe `d14`); U^T U does not
      depend on them.
  - The critical value is `(2(R-1)/(R-2)) F^-1_{2,R-2}(1 - alpha)`, with
    alpha the Sidak per-point level over the family's points
    (`hotelling_critical`, line 423): alpha = 7.728e-4 per point for 13
    points.
  - **Gate points: the 13 preregistered gate omegas, located by value.**
    - They are `GATE_OMEGA = REPORTING_OMEGA[::5]` (line 127): the
      half-decade points 1e-2, 10^-1.5, ..., 1e4 rad/s, indices 0, 5, ...,
      60 of the reporting grid.
    - `hotelling_band` finds them on the comparison grid by value
      (`locate_gate_omega`, line 188; relative tolerance `OMEGA_RTOL` =
      1e-12), never by position and never resampled. A grid that holds a
      gate omega twice raises `ValueError`.
    - A grid that lacks any of them is reported only: `gated` is False,
      `gate_omega_missing` names the missing omegas, and the reason is
      recorded. The gate omegas it does hold are still evaluated against
      the 13-point family's critical value. When it holds none, `pass` is
      None.
    - Explicit `gate` indices (distinct grid points) are gated only when
      they are the 13 gate omegas by value, in any order
      (`gate_source` `'preregistered'`). Otherwise they are a custom
      subsample (`'custom'`), reported only, with a Sidak family of their
      own size: two points give critical T2 24.82 at R = 10.
    - `gate_indices` (line 179) is now only an index helper (every fifth
      index).
    - Until `3572feb` the default gate was `gate_indices(len(omega))`,
      every fifth point of whatever grid was passed, with a Sidak family
      of that size, and `gated` stayed True (REV-498b3c6-02). Explicit
      indices such as [3, 7] were gated too.
    - Doc-writer probe `d01` (R = 10, one observable, 1% noise), and the
      implementer's probe `p02` at `498b3c6` for the old default:

      | grid | gate omegas found | `gated` | old default gate at `498b3c6` (`gated` True) |
      |---|---|---|---|
      | the reporting grid (61 points) | 13 | True | the same 13 |
      | the 13 gate omegas | 13 | True | 3: 1e-2, 3.16, 1e3 rad/s (critical 28.42) |
      | `logspace(-2, 4, 121)` | 13 | True | 25 quarter-decade points (critical 54.56) |
      | `logspace(-3, 3, 61)` | 11 (no 3162 or 1e4 rad/s) | False | 13 points from 1e-3 to 1e3 rad/s, 2 of them not gate omegas |
      | the reporting grid without 1e4 rad/s | 12 | False | 12 (critical 43.91) |
      | `logspace(-4, 3, 61)`, the `t1_infinite_medium_1g` grid | 2 (0.316 and 1e3 rad/s) | False | 13 points from 1e-4 to 1e3 rad/s, 11 of them not gate omegas |
      | `linspace(2, 3, 7)` | 0 (`pass` None) | False | |

      On the real `t1_infinite_medium_1g` grid (`00runs/reviewed_case`)
      the same two omegas are found, at indices 30 and 60.
  - Critical T2 for 13 points is **44.979042 at R = 10** and
    **470.985575 at R = 5** (the card's 45.0 and 471). Probe `p1`
    reproduces both from the formula with scipy's `f.ppf` to every
    printed digit.
  - **Family** (`family_scope`, `FAMILY_SCOPES`, line 132; docstring,
    lines 560-566). The rule passes when every observable passes at every
    gate point. The observables are the indices of the axes after omega:
    detector x mode, or one for an (R, omega) input. Call their number m.
    - `'observable'` (the default) is the card's literal family: the 13
      gate points of one observable (one detector/mode pair), critical T2
      44.979 at R = 10. Each observable then has a 1% family-wise error,
      but a gate over m observables false-fails at up to about
      `1 - 0.99^m` under the null: 3.94% at m = 4 and 5.85% at m = 6
      (REV-498b3c6-01).
    - `'gate'` (selected explicitly): Sidak over all 13 m gate points of
      the m observables, 1% for the whole gate. Critical T2 at R = 10 is
      55.19 at m = 2, 67.33 at m = 4 and 75.47 at m = 6 (alpha per point
      1.933e-4 at m = 4 and 1.288e-4 at m = 6); at R = 5 it is 1192.66 at
      m = 4 and 1564.03 at m = 6. `d01` reproduces each from the formula.
    - Any other scope raises `ValueError`.
    - Every result records `family_scope` and `family` (`_family_record`,
      line 513): the definition, m, the gate points per observable, per
      family and in the gate as run, alpha per point, and the gate's
      overall false-fail rate as run. That rate is given as the Sidak
      value `1 - (1 - alpha)^(n m)`, exact for independent gate points,
      and as the union bound `n m alpha`, valid under any dependence:

      | m | scope | critical T2, R = 10 | Sidak value | union bound |
      |---|---|---|---|---|
      | 1 | either | 44.979 | 0.010000 | 0.010046 |
      | 4 | `observable` | 44.979 | 0.039404 | 0.040186 |
      | 4 | `gate` | 67.332 | 0.010000 | 0.010049 |
      | 6 | `observable` | 44.979 | 0.058520 | 0.060279 |
      | 6 | `gate` | 75.475 | 0.010000 | 0.010050 |

    - Null false-fail rate (the implementer's probe `p01`, re-run by the
      doc writer): 4000 trials at R = 10, independent observables and
      omega points, MC se 0.15-0.37%. One observable: 0.85%. m = 4:
      3.90% (`observable`) and 0.92% (`gate`). m = 6: 5.97% and 0.97%.
    - **Which scope the P6b V7/V8 field gates use was decided** (owner,
      2026-10-05, before any V7 or V8 comparison was scored): per gate,
      with the Holm-Sidak step-down (the decision record below, "Family
      scope: per gate"; `tools/tfm_c.py` `FIELD_SCOPE = 'gate'`,
      `FIELD_PROCEDURE = 'holm_sidak'`).
  - **Gated** only with the 13 gate omegas all on the grid (or given as
    the explicit gate), `shape_source='own'` and R >= 10. The caller must
    pass `shape_source='own'`; the default is None. Otherwise the result
    is reported only, with the reasons: a missing gate omega or a custom
    subsample; under pooled shapes the replicas are not independent and
    their covariance leaves out the shape noise; at R = 5 the rule has
    little power. `pass` is still computed, and `gated=True` cannot
    override these conditions.
  - Reported beside the gate:
    - T2 and its F-reference p-value at every point;
    - the maximum over all grid points (61 on the reporting grid) and its
      omega;
    - per observable, the gate maximum, the pass and the overall maximum;
    - the per-point t on log-gain and on phase (`per_point_t`, line 483):
      `mean(ln|K_r/ref|)/se` and `mean(angle(K_r/ref))/se`, NaN where the
      reference or a replica is 0;
    - the count of degenerate points;
    - the gate source, the preregistered and the missing gate omegas, and
      the gate omegas used;
    - the replica mean `mean`, `cov_mean` and (since `2c1e48a`)
      `cov_factor` (omega, ..., 2, 2). The mean and `cov_factor` are the
      inputs of the exact candidate rule consistent with the band's T2 to
      rounding (below).
  - So the R = 5 comparisons (the TRIGA P3 replica sets) are reported only
    in this card. Gates such as V7 and V8 (P6b) need own shapes, R >= 10,
    the 13 gate omegas on their grid and a preregistered family scope.

**Coverage of the Hotelling statistic** (probe `p1`). Each row is 2000
trials, with truth `2 - 1.5i` and sigma 0.05. The misses are counted
against the single-point critical values at 90% and 99%; the card's
bounds are 160-240 and 7-33 misses. The KS test compares
`T2 (R-2)/(2(R-1))` with F(2, R-2).

| replica noise | R | misses 90% | misses 99% | KS p | S instead of S/R: misses 90% / 99% |
|---|---|---|---|---|---|
| isotropic Gaussian | 5 | 197 | 20 | 0.706 | 23 / 2 |
| isotropic Gaussian | 10 | 211 | 19 | 0.578 | 0 / 0 |
| phase, linearized (Gaussian along the tangent, 1e-3 of it radially) | 5 | 217 | 22 | 0.587 | 30 / 1 |
| phase, linearized | 10 | 199 | 18 | 0.991 | 0 / 0 |
| phase, exact: truth x exp(i phi), against its mean truth x exp(-sigma^2/2) | 5 | 724 | 338 | 8.3e-124 | 362 / 118 |
| phase, exact, against its mean | 10 | 571 | 285 | 3.2e-63 | 87 / 20 |
| phase, exact, against the unshifted truth | 5 | 270 | 56 | 0 | 62 / 14 |
| phase, exact, against the unshifted truth | 10 | 1261 | 93 | 0 | 2 / 0 |

- Isotropic and linearized phase noise meet the card's coverage and KS
  bounds at both R. The mis-scaled covariance (S instead of S/R) fails
  coverage in every row, as the card requires.
- Exact phase noise `exp(i phi)` fails. The statistic assumes
  bivariate-normal replicas on (Re, Im), but here they lie on an arc. The
  radial deviation `-|K| phi^2/2` is not Gaussian, and its sd is
  sigma/sqrt(2) (3.5%) of the tangential sd, so the nearly singular
  covariance gives it full weight. The implementer recorded this as a
  limit of the statistic, not a code defect, and passed it to the test
  author.

**MC against MC fields** (`compare_mc_fields`). These are
reported only; no gate in this card uses them.

- Unpaired:
  - `d = mean_a - mean_b` and `z = |d|/sqrt(se_a^2 + se_b^2)` (complex
    modulus), with the count beyond 2 sigma;
  - the Welch-form `T2 = d^T (S_a/R_a + S_b/R_b)^-1 d`, whose reference
    distribution is approximate;
  - the two-sample Hotelling T2 with the pooled covariance, and its
    F(2, R_a + R_b - 3) p-value (`_welch_t2`).
  - Evaluation (TASK-20261020-01, REV-2ee6378-02): both T2s come from QR
    factors of the stacked, weighted, centered (Re, Im) replica rows, as
    `hotelling_t2` does, not from an explicit 2 x 2 covariance. With
    `X_a`, `X_b` the centered rows, the Welch factor is the R of
    `[X_a/sqrt(R_a (R_a - 1)); X_b/sqrt(R_b (R_b - 1))]`, the pooled one
    the R of `[X_a; X_b]/sqrt(R_a + R_b - 2)`, and `T2 = |U^-T d|^2` by
    the triangular solve (the pooled one times `R_a R_b/(R_a + R_b)`).
    Before, the covariance was formed and its determinant tested, which
    squares the condition number: for two samples `t (1 + 1j) + eps q
    (1 - 1j)` at eps = 1e-8 (the audit's example,
    `.collab/reviews/2026-10-20-repo-bug-audit-openai__codex-r01.md`,
    REV-2ee6378-02; exact T2 = 5/7), the former arithmetic gave `inf`
    and a p-value of 0 unrotated and 0.7142857093 after a common rotation
    by -pi/4, so the unpaired significance depended on the data's phase.
    Now the same family gives 5/7 within 1.85e-8
    relative on eight rotations, the p-value within 4.2e-9 (implementer's
    probe, not of record; `00runs/tmp/TASK-20261020-01/G1/implementer/1/PROGRESS.md`).
  - Degeneracy rule: a factor singular to `DEGENERATE_RTOL` (the rule of
    `_degenerate_factor`, the one-sample rule) gives `T2 = inf` and
    p-value 0; the result carries the boolean arrays `degenerate_welch`
    and `degenerate_two_sample` (field shape). The one-sample
    `hotelling_t2`, `hotelling_band` and every other key are unchanged.
- Paired, when the counts and labels match: the one-sample Hotelling T2 of
  the per-replica differences against 0 (F(2, R - 2) p-value), and z of the
  mean difference. Otherwise `defined: false`, with the reason.

**Point-kinetics forms** (`pk_transfer`, line 1007; `PK_FORMS`, line 865).
With `s = i omega`, `D(s) = s Lambda + sum_f beta_f s/(lambda_f + s)` and
`N(s) = 1 - sum_f beta_f s/(lambda_f + s)`, each (mode kind, detector
kind) pair has one of the six V0 forms:

| mode | births | production |
|---|---|---|
| `source` | `(1 + s Lambda)/D` | `1/D` |
| `production_scaling` (nu) | `N (1 + s Lambda)/D` | `(1 + s Lambda)/D` |
| `absorption` (closure B) | `-N/D` | `-1/D` |

- `pk_reference` (line 1064) builds a `Reference` K[omega, detector, mode]
  for solver modes and detectors. It matches only:
  - physical modes (no flagged variant), with `production_scaling` of
    types `'all'`;
  - total births and production detectors (no region).

  Anything else raises `TFMDataError`. Detector electronics, when present,
  multiply the form.
- **Worth weights** (`weights='worth'`, which needs the operator;
  `mode_weights`, line 1036, on a critically normalized operator).
  - The worth is `w = psi^T q(0)`, the importance of the mode's real-birth
    source at s = 0. For closure B it is minus the importance of the
    mode's fictitious births.
  - The direct share p is the mode's total extra production (nu), its
    total source births (source), or minus its total fictitious births
    (closure B).
  - With `amp = p + w N/D` the forms are, on births: `amp` (source),
    `N amp` (nu) and `-N amp/(1 + s Lambda)` (closure B); on production:
    `amp` (nu), `amp/(1 + s Lambda)` (source) and `-amp/(1 + s Lambda)`
    (closure B).
  - For the nu and closure-B modes, which have no external births,
    births = N x production, as in every TFM. The real births of such a
    mode are the prompt and decayed-delayed returns of its production;
    closure B's fictitious births are not counted.
  - Until `3572feb` the closure-B births form was `-w N/D`, which breaks
    that identity when p != w: it differs from N x production by
    `N (p - w)/(1 + s Lambda)` (REV-498b3c6-04).
  - With p = w they are w times the V0 forms (`D + N = 1 + s Lambda`). The
    uniform nu mode has w = p = 1.
  - Worth-weighted PK is for regional modes, and it is reported, not
    gated (card V6).
- Probe `p4`:
  - One-bin operators: `F = 1/(1 + s T)` with T = 4.545e-4 s; C = 1 and 6;
    k = 1 and 1.37; the three groupings; 71 points over 1e-3..1e4 rad/s.
    The TFM equals PK(`tfm_own`) to <= 9.6e-15 relative on all six pairs,
    and PK equals independently coded closed forms to <= 8.9e-16. Worth
    weighting changes the one-bin forms by <= 6.7e-16.
  - A random 5-bin pooled operator with C = 6. The worths (w, p) are (1, 1)
    for the uniform nu mode, (0.999693, 1) for the source mode, and
    (0.382367, 0.345888) and (0.617633, 0.654112) for the nu modes on bins
    {0, 1} and {2, 3, 4}. The regional worths sum to the uniform worth to
    2.2e-16.
  - On that operator, below 0.01 rad/s, unit-weighted PK misses the two
    regional responses by 0.62 and 0.38 (relative); worth-weighted PK
    misses them by 7.7e-5 and 4.1e-5, and the uniform and source modes by
    2.6e-5.
  - The doc writer re-ran `p4` at `3572feb`: every printed value is
    unchanged.
- Closure B with p != w (the verifier's probe `v4_pk`, re-run by the doc
  writer at `3572feb`). The operator is a random 5-bin operator with
  absorption, one family and `two_moment` kernels; bands 1e-3..1e-1,
  1e-1..10, 10..300, 300..3e3, and 3e3..1e4 rad/s.
  - In the TFM, births/(N x production) - 1 is <= 1.3e-15 for every nu
    and closure-B mode.
  - In the closure-B PK forms it is now <= 4.5e-16. With `-w N/D` it was
    0.16 (regional mode) and 0.091 (uniform mode).
  - The worth-weighted births form now misses the TFM by the same
    amounts as the production form, per band:

    | closure-B mode | w, p | births: `-N amp/(1 + s Lambda)` | births: `-w N/D` (before) |
    |---|---|---|---|
    | bins {0, 1} | 2.348, 2.811 | 1.5e-4, 3.6e-4, 1.5e-2, 4.5e-2, 4.4e-2 | 1.2e-3, 1.8e-3, 3.7e-2, 1.7e-1, 2.0e-1 |
    | uniform | 7.641, 6.991 | 1.3e-4, 3.5e-4, 1.5e-2, 1.1e-1, 1.6e-1 | 3.1e-4, 5.7e-4, 5.3e-3, 4.9e-2, 7.9e-2 |

    Consistency is not accuracy everywhere: the uniform mode's births
    form is now worse above 10 rad/s. Worth-weighted PK is a first-order,
    low-frequency form, and it is reported only.
  - Doc-writer probe `d01`, on the forms alone (one family, w = 2.348,
    p = 2.811): births/(N x production) - 1 is <= 2.4e-16 (nu) and
    <= 4.6e-16 (closure B). With p = w = 0.7 both births forms equal 0.7
    times the V0 forms to 1.1e-16.

**PK parameters** (`PKParameters`, line 876). It needs one beta and one
lambda per family, `beta_f >= 0` with sum < 1, `lambda_f > 0` and
`Lambda > 0`, all finite; otherwise `TFMDataError`. Lambda is in the TFM's
`Lambda_c` normalization.

| adapter | beta_f | Lambda |
|---|---|---|
| `pk_parameters_tfm_own(op)` (line 909) | `beta_f^op = psi^T G_f x0/k` | `Lambda_c^op = psi^T (sum_i G_i o T_i) x0/k`, with T_i the declared means of the kernel actually used |
| `pk_parameters_ifp(ds)` (line 921) | `beta_IFP x ifp_beta_num_by_family_f / sum_f`, with `beta_IFP = ifp_beta_num/ifp_denom` | `k_combined Lambda_IFP`, with `Lambda_IFP = ifp_time_num/(ifp_denom k_combined)` |
| `pk_parameters_gate_record(gr, replica, which='ifp')` (line 968) | the record's `beta_IFP_by_family` | `k_combined lambda_IFP_s` |
| `pk_parameters_gate_record(gr, replica, which='tfm', mesh=None, variant='pooled')` | the record's P3-convention `resolved[mesh][variant]` beta by family | `k lambda_s`, that is k `Lambda_TFM` |

- The decay constants are the operator's (`tfm_own`), the export's (`ifp`)
  or the record's.
- `ifp` is refused when the export has no IFP tallies, as for the OpenMC
  MG exports of P6a.
- The gate-record adapter re-verifies the record's manifest sha256, and
  its `analysis/analysis.json` against the manifest
  (`_gate_analysis`, line 953). The replica, given as a seed or as a
  dataset matched by its manifest sha256, must be found exactly once.
  `mesh` defaults to the record's gate mesh.
- On the real mesh-A seed 1 (probe `p6`):
  - the IFP parameters from the export and from the P3 `gates_v2` record
    agree exactly (beta_f and Lambda, relative difference 0.0);
  - `tfm_own` against the record's `tfm` parameters: beta agrees to
    -1.1e-16, and `Lambda_c` is +1.45e-3 higher. That is the
    `binned_moment` means against the eigenvalue means; the card expects
    +0.14% to +0.88% over seeds 1-5.

**Other references** (`Reference`, line 757: omega, K[omega, detector,
mode], detector and mode names, source, units and record, with
`check_grid`).

- `reference_from_response` (line 774): a solver `Response`.
- `reference_from_mpact_layout` (line 781): an `[omega, j, r]` kernel
  (`mpact.noise_kernel` or `to_mpact_layout`), turned into
  `[omega, detector, mode]` by an explicit transpose (0, 2, 1).
  - A dict with `axes` must name `('omega', 'j', 'r')`, and a bare array
    needs `omega`.
  - Probe `p8`: the round trip with `to_mpact_layout` is exact.
- `reference_from_transfer_function` (line 811): a `run_case`
  `transfer_function.npz`.
  - It takes `g_exact` or `g_num`, or their `*_by_group` arrays as one
    detector per group, times `scale` (for example `Sigma_a/phi0`, as
    in V1).
  - The npz sha256 must equal the pin when one is given, and the sibling
    manifest's `artifacts_sha256` when a manifest exists. The manifest
    convention must be `exp(+i*omega*t)` and rad/s.
  - Probe `p8` reads `00runs/reviewed_case` (`t1_infinite_medium_1g`, K of
    shape 61 x 1 x 1) and refuses a wrong pin.

**Discrepancy register.** The schema is
`src/msrnoise/schemas/tfm_register.schema.json`; neither the file nor an
entry may carry other keys.

| key | content |
|---|---|
| `name` | required, non-empty |
| `description` | optional |
| `entries` | required list (may be empty) |
| `entries[].id` | required, `^[A-Za-z0-9][A-Za-z0-9_.-]*$`; unique (checked by `register_from_dict`, line 1150) |
| `entries[].match` | required, with at least one of `comparison`, `observable` (`detector/mode`) and `band`: case-sensitive fnmatch patterns; a missing key matches everything |
| `entries[].cause_hypothesis`, `owner`, `next_experiment` | required and non-blank (WP5 acceptance) |
| `entries[].status` | optional: `open` (the default), `explained` or `resolved` (see Reconcile) |
| `entries[].notes` | optional |

- **Pinned.** `load_register(path, sha256)` (line 1164) refuses a missing
  pin ("the discrepancy register must be pinned by sha256") and a sha256
  mismatch, with `TFMDataError`. Duplicate YAML keys, schema violations
  and duplicate ids raise `ConfigError`.
- **Candidates: the floor plus the gate statistic, added.** A point is a
  candidate when its difference exceeds its floor
  `b = eps_abs + eps_rel |ref|` plus the statistic. For a field this is
  the Minkowski sum of the floor disk and the confidence ellipse: a point
  is a candidate when no difference inside the floor disk around the
  reference passes the statistic. `discrepancy_candidates` (line 1341)
  applies one of three rules and records it in each candidate
  (`candidate_rule`):
  - `exact_floor_disk`, given a covariance and `T2_critical`.
    `t2_beyond_floor` (line 1421) gives the smallest Hotelling T2 over the
    differences the floor allows,
    `min over |e| <= b of (d - e)^T cov_mean^-1 (d - e)` on (Re, Im). It
    is 0 when `|d| <= b`, and the point is a candidate when it exceeds
    `T2_critical`. Since `2c1e48a` the covariance comes in one of two
    forms, exactly one of them:
    - `cov_factor` (omega, detector, mode, 2, 2): `hotelling_band`'s QR
      factor U, `cov_mean = U^T U`. This is the input for a band: the
      rule then agrees with the band's T2 to rounding (below). The candidate's
      `statistic` ends in "; covariance from its QR factor".
    - `cov_mean` (the same shape): any covariance, as at `3572feb`.
    - Signature: `t2_beyond_floor(theta, ref, cov_mean=None, bound=None,
      *, cov_factor=None)`. A factor goes by keyword, as in
      `t2_beyond_floor(theta, ref, bound=b, cov_factor=U)`, and `bound` is
      required (0 for no floor). `discrepancy_candidates` takes
      `cov_factor=` or `cov_mean=`.
    - Method: in the eigenbasis of the covariance, the minimizer lies on
      the circle `|e| = b`, `e(mu) = (I + mu cov)^-1 d`, with one Lagrange
      multiplier mu >= 0. Newton on the secular equation
      `1/|e(mu)| = 1/b` rises monotonically from mu = 0 to the root (at
      most 400 iterations, then `RuntimeError`).
      - From `cov_factor` the variances and eigenvectors come from U
        itself (`_factor_eigh`, line 1391), without squaring its
        condition number: U is first scaled by a power of two, the larger
        variance comes from the trace and the off-diagonal entry, and the
        smaller is det(U)^2 over the larger.
      - From `cov_mean` they come from `numpy.linalg.eigh` of the
        explicit 2 x 2 matrix.
    - An isotropic covariance s gives `(|d| - b)^2/s`. A floor below
      1e-30 |d| counts as no floor (the plain T2).
    - **Singular covariances** give inf outside the disk.
      - From `cov_factor` the test is `hotelling_t2`'s own degeneracy rule
        (`_degenerate_factor` on U: `DEGENERATE_RTOL` = 1e-12 on its
        diagonal, an eigenvalue ratio of about 1e-24). So outside the disk
        the result is inf exactly where the factor is degenerate;
        inside or on the disk (`d = 0` at floor 0 included) the result is
        0, so a band that fails a perfect match (`T2 = inf`) lists no
        candidate. At floor 0 and outside the disk it
        is the band's T2 to rounding, and with a floor it is never above
        the band's T2 or its radial shrink, to rounding (evidence below).
      - From `cov_mean` an eigenvalue ratio of at most 64 eps (1.4e-14) is
        singular. An explicit 2 x 2 covariance holds its eigenvalue ratio
        only to about eps, because its entries are rounded. Between
        eigenvalue ratios of about 1e-24 and 64 eps the band's T2 is
        therefore finite while this path returns inf outside the disk,
        even at floor 0 (REV-3572feb-01). Above 64 eps its floor-0 value
        differs from the band's T2 by about eps times the condition
        number.
      - `cov_mean` was the only input at `e7c1cc9`. `2c1e48a` keeps that
        path unchanged wherever the larger component of d lies in
        [2^-128, 2^128] (bitwise on the implementer's `capture` set) and
        documents its 64-eps limit.
    - **Extreme magnitudes** (since `2c1e48a`). When the larger component
      of d lies outside [2^-128, 2^128], d and the floor are scaled by an
      exact power of two before the iteration, and the larger variance is
      carried as mantissa and exponent; inside that range d and the floor
      are not rescaled. T2 is invariant under d, b -> a d, a b and
      cov -> a^2 cov. A NaN result raises `RuntimeError`.
      - The verifier's case (`r2_floor_disk`): d = 3 - i, floor 1.5,
        eigenvalue ratio 1e-4, T2 1175.54, with d and the floor scaled by
        a and the covariance by a^2. At `e7c1cc9` it returned 0 at
        a = 1e-150, after an overflow warning, and NaN at a = 1e150: both
        silent non-candidates.
      - At `2c1e48a` it returns 1175.54 at both, within 2.8e-13 of the
        unscaled value (`cov_mean`). From the covariance's Cholesky factor
        (`cov_factor`, doc-writer probe `d11`) the value stays within
        1.1e-15 for a from 1e-300 to 1e300; at those two ends `a^2 cov`
        itself underflows or overflows. The implementer's `factor_path`
        finds the same on a replica-derived factor, within 2.1e-15 from
        a = 2^-1000 to 1e300, with and without a floor.
    - Refusals (`ValueError`; the messages name `cov_factor` or `cov_mean`,
      whichever was given): neither or both of them ("t2_beyond_floor:
      pass cov_mean or cov_factor (exactly one)"); no `bound` ("the floor
      bound is required (0: no floor)"); non-finite inputs; a negative
      bound; a covariance or factor that is not (..., 2, 2); a
      `cov_factor` with a nonzero lower-left entry ("cov_factor must be
      upper triangular (cov_mean = U^T U)"); a `cov_mean` that is not
      symmetric or not positive semidefinite.
  - `radial_shrink`, given only `T2` (the field's shape) and
    `T2_critical`: `T2 (1 - b/|d|)_+^2 > T2_critical`. This is the
    conservative fallback. With the band's T2 it is never below the exact
    minimum from the band's `cov_factor`, to rounding (equal for an
    isotropic covariance), so it flags a superset of that rule's
    candidates: for an anisotropic covariance the radial direction is not
    the cheapest one. Against the exact rule from `cov_mean` this holds
    only where that path resolves the covariance (eigenvalue ratio above
    64 eps), and there to about eps times the condition number. Until
    `3572feb` the radial shrink was the only field rule (REV-498b3c6-03).
    - At `e7c1cc9`, with `cov_mean` the only input, the superset failed
      between eigenvalue ratios of about 1e-24 and 64 eps
      (REV-3572feb-01): the exact rule flagged a point whose band T2
      passes, and the radial shrink of that finite T2 did not flag it.
      The `cov_mean` path still does this; the `cov_factor` path does not.
    - Doc-writer probes `d07` (at `e7c1cc9`) and `d08` (the same cases at
      `2c1e48a`): R = 10 replicas scattered radially, with a
      tangential/radial sd ratio of 1e-8 to 1e-12 (eigenvalue ratios
      1.7e-16 to 1.7e-24). d is radial, 0.3 x the radial se, and the
      floor is |d|/2.
      - The band T2 is 0.0905 against a critical of 44.98, and
        `degenerate` is False.
      - From `cov_mean` the exact rule gives inf at floor 0 and with the
        floor, so it makes one candidate (`d07` and `d08` alike).
      - From `cov_factor` it gives the band's T2 at floor 0 (0.0904885,
        equal to the last bit) and 0.0225 with the floor, and makes none.
      - The radial shrink gives 0.0226 and makes none.
      - At an sd ratio of 1e-7 (eigenvalue ratio 1.7e-14, above 64 eps)
        no rule makes a candidate, and both exact paths equal the band T2
        at floor 0.
      - At 3e-13 (1.5e-25) all three are inf (`degenerate`), one
        candidate each.
    - Doc-writer probe `d10`: 24000 points, 2000 for each of 12 sd ratios
      from 1 to 10^-12.3, R = 10. d points in a random direction, along
      the long axis or along the short axis, scaled so that the band T2
      spreads over 0.1 to 1e4; the floors are 0.1, 0.5, 0.9, 0.99 and
      1 - 1e-6 of |d|.
      - From `cov_factor` the result is inf exactly at the band's 1319
        degenerate points, at floor 0 and at every floor (all of them
        below |d|, so every point lies outside its floor disk).
      - At floor 0 its median relative difference from the band T2 is at
        most 4.4e-16 at every sd ratio. The largest difference, with d
        near the long axis, grows with the anisotropy: 1.9e-10 at an sd
        ratio of 1e-6, 2.7e-9 at 1e-7, 2.1e-5 at 1e-11 and 3.4e-4 at
        10^-12.3. That is the sensitivity of T2 itself there. At the
        three worst points per sd ratio (`d10b`), the 100-digit values of
        `d^T cov^-1 d` from the returned U and from the unscaled QR
        factor, which differ only by the rounding of U's scale factor,
        differ by up to 7.1e-5.
      - On the same points the `cov_mean` path differs from the band T2
        by up to 8.2e-4 at an sd ratio of 1e-6 and 1.0e-2 at 1e-7. It is
        inf at 14178 points whose band T2 is finite, all at sd ratios of
        1e-7 and below.
      - With a floor, the `cov_factor` value lies above the radial shrink
        of the band T2 at 2705 of the 120000 point-floor pairs, by at most
        9.2e-10 relative. In all of them d lies along an axis of the
        covariance, where the two are equal in exact arithmetic. At a
        critical of 44.979 no `cov_factor` candidate is missing from the
        radial shrink's, point by point or in the candidate sets of
        `discrepancy_candidates`.
      - The implementer's probe `factor_path`, re-run by the doc writer
        with identical output, agrees on its own sets. At floor 0 the
        `cov_factor` value is within 1.8e-14 of the band T2 on 100 random
        replica sets per sd ratio from 1 to 10^-11.9, with d in a random
        direction. With a floor it is within 2.5e-8 (relative) of a
        100-digit reference on the exact U^T U (480 cases). Its
        degeneracy agrees with the band's on all 2000 sets with sd ratios
        from 1e-11 to 1e-14 (1104 degenerate).
    - What "to rounding" means for a decision (verifier probe
      `r3_factor`, P4 round 3, REV-2c1e48a-01): at the default `Floor()`
      (floor 0), R = 10, d along the long axis and the band T2 placed
      within 1e-3 of the critical value, a point the band passes but the
      `cov_factor` rule flags, or the reverse, occurs only within
      |T2/crit - 1| of 4.4e-16 at an sd ratio of 1, 9.4e-13 at 1e-4,
      1.3e-8 at 1e-8 and 1.6e-4 at 1e-12. That is the statistic's own
      conditioning. `e8a5d07` adds "to rounding" to the two `compare.py`
      docstrings that lacked it.
    - The real mesh-A covariances are far from this regime: their
      smallest eigenvalue ratio is 7.3e-8.
  - `floor`, for deterministic fields (none of `T2`, `cov_mean` and
    `cov_factor`): `|d| > b`.
  - Scalars, separately (`scalar_candidate`, line 1445):
    `|d| > b + critical se`.
  - Refusals (`ValueError`, REV-498b3c6-05; `cov_factor` since
    `2c1e48a`): more than one of `T2`, `cov_mean` and `cov_factor` (for
    example "pass cov_factor or cov_mean (the exact floor-disk rule) or T2
    (the radial shrink), not T2 and cov_factor"); any of them without
    `T2_critical` ("cov_factor needs T2_critical"); a `T2`, `cov_mean` or
    `cov_factor` whose shape is not the field's (never broadcast); a
    `cov_factor` that is not upper triangular; a NaN or negative `T2` (inf
    is allowed: a degenerate covariance). Until `3572feb` a (61, 1, 1) T2
    broadcast silently against a (61, 3, 2) field: in the implementer's
    probe `p05`, re-run at `498b3c6`, it gave 36 candidates.

  The card says "exceeds its floor plus the gate statistic". This additive
  reading is the implementer's, and the card's execution record carries
  it. Candidates are grouped per (comparison, observable `detector/mode`,
  band). Each records the flagged omega, `max_rel_absmax`, the statistic,
  `candidate_rule` and, for fields with `T2`, `cov_mean` or `cov_factor`,
  the largest excess over the critical value
  (`max_T2_excess_over_critical`).
- **The exact rule against the radial shrink.** The implementer's probes
  `p03`, `p03b`, `p03c` and `p03d` were re-run by the doc writer with
  identical output. The doc writer's `d05`, `d05b`, `d06` and `d06b`
  (findings loop round 2) correct two of their statements. These probes
  use the `cov_mean` path, the only one before `2c1e48a`; `d06`, `d06b`
  and the verifier's `r2_newton_iters` print the same at `2c1e48a`.
  - The verifier's case, `S = diag(1, 1e-6)/10`, d = 2.5 + 0.012i,
    floor 2: the plain T2 is 1502.5 and the radial shrink 60.11, a
    candidate against 44.98; the exact minimum is 2.5004, not a
    candidate.
  - Against a 60-digit Decimal reference on 3000 random cases (2503
    outside the floor, covariance condition numbers up to 1e9): the
    largest relative error is 2.6e-8 (median 2.9e-15), at most 137 eps
    times the condition number; up to condition 1e3 it is 1.0e-13. The
    zeros agree.
  - 20000 stress cases (`p03c`; variance ratios down to 1e-13, |d|/b
    from 1 + 1e-12 to 1e25): all results are finite, at most the plain
    T2, and monotone in the floor. On this case set Newton converges
    within 15 iterations (10 are not enough).
  - The 15-iteration bound holds for `p03c`'s cases only. The verifier's
    40000 adversarial cases (`r2_newton_iters`) have eigenvalue ratios
    down to 1e-13.8, with |d| or one eigen-coordinate of d close to the
    floor. The doc writer re-ran them at `e7c1cc9`, case by case (`d06`,
    `d06b`):
    - 2813 cases need more than 15 iterations, 274 more than 25, and one
      needs 31;
    - the cases needing more than 15 have |d|/b of 1 to 10 and eigenvalue
      ratios of 1.6e-14 to 3.7e-6;
    - all 40000 are finite, far below the 400-iteration cap.
  - On the `cov_factor` path, the implementer's `factor_path` builds 2998
    non-degenerate factors from R = 10 replica sets with sd ratios from 1
    down to 10^-11.9, and puts d's coordinate along the small-variance
    axis within 1e-10 to 1e-1 (relative) of the floor. All results are
    finite, and the whole set converges within 35 iterations (34 are not
    enough), again far below the cap of 400. The doc writer's re-run
    prints the same.
  - The real mesh-A check of `p03d` used the wrong reference
    (REV-faab803-01). It compared the replica mean with the verifier's
    round-1 cache `meshA_pk.npy`, which was labeled PK(`tfm_own`). That
    array is the seed-1 TFM (`tfm.solve` of replica 1's operator). It
    equals replica K[0] exactly, so it is a member of the replica set,
    not PK. Its result (no candidate by either rule, radial T2 at most
    1.84 x the exact minimum) says nothing about the rules against PK.
  - Doc-writer probe `d05` checks the rules against the real PK(`tfm_own`).
    It runs the usage snippet above on a `git archive` of `e7c1cc9`: the
    P3 `reprov` mesh-A seeds 1-5, own shapes, births and production by
    source and nu, PK from seed 1's operator. R = 5, so the critical is
    470.986 and the result is reported only. Doc-writer probe `d09`
    repeats it at `2c1e48a` with both covariance inputs.
    - PK differs from the seed-1 TFM by up to 2.2e-3 of max|TFM|.
    - The replica mean differs from PK by up to 1.8% of |PK| at or
      below 10 rad/s, and by up to 33% above.

    | `eps_rel` | exact rule (`cov_factor` or `cov_mean`) | radial shrink (`T2` only) |
    |---|---|---|
    | 0 | 14 candidates, 115 points over critical | the same |
    | 1e-3 | 8 candidates, 68 points | 14 candidates, 114 points |
    | 2e-3 | 8 candidates, 68 points | 14 candidates, 114 points |
    | 5e-3 | 8 candidates, 64 points | 14 candidates, 112 points |
    | 1e-2 | 8 candidates, 64 points | 8 candidates, 67 points |

    - **`cov_factor` and `cov_mean` give the same candidates** (`d09`):
      the same observables, bands and flagged omegas at every floor of
      the table and at 2e-2 (8 candidates, 60 points). With a floor their
      values agree to 3.0e-13, relative. At floor 0 the `cov_factor`
      values are within 1.9e-13 of the band T2, and the `cov_mean` values
      within 3.4e-10. U^T U equals `cov_mean` to 9.6e-16 of its largest
      entry.
    - **The exact rule's candidates** are the four observables in
      1e2..1e3 and 1e3..1e4 rad/s. Its lowest flagged omega is 251 rad/s
      (316 rad/s at 5e-3 and 1e-2), where one-bin PK is not expected to
      hold.
    - **The radial shrink at floors 1e-3 to 5e-3** adds six candidates:
      births/source and births/nu in 1e-2..1e-1, 1e-1..1e0, and 1e0..1e1
      rad/s (flagged from 0.01 rad/s to 1.58 rad/s, or to 1.26 rad/s at
      5e-3).
    - **Why the radial shrink flags them** (`d05b`, floor 1e-3):
      - The replicas scatter almost only in gain. The covariance's long
        axis is the radial direction of the mean to |cos| >= 0.99988, and
        its eigenvalue ratio is 7.3e-8 to 8.9e-7.
      - The mean misses PK by 1.6-1.8% of |PK|, nearly all along that
        axis: 16-18 floors, but only 2.5-2.7 se.
      - Across the axis the miss is 0.09-0.30 floors, which is 26-49 se.
        That component carries the plain T2 (696-2386).
      - The floor disk absorbs the cross-axis component and leaves an
        exact minimum of 5.3-6.5, well below the critical of 471. The
        radial shrink only scales d by (1 - b/|d|), about 0.94, and keeps
        it.
      - The radial T2 there is 105-386 x the exact minimum: 2061 against
        5.34 at 0.01 rad/s on births/source.
    - At 5e-3 the radial shrink also flags one more 251 rad/s point per
      observable inside the exact rule's 1e2..1e3 candidates.
    - The radial shrink is at or above the exact minimum at every point.
  - So P5, which registers R = 5 candidates against PK, should pass
    `cov_factor` (`hotelling_band`'s) to `discrepancy_candidates`: the
    exact rule, consistent with the band's T2 (inf exactly at its
    degenerate points outside the floor disk; never above the band's T2
    or its radial shrink, to rounding). On real mesh A its
    candidates are
    those of `cov_mean`, the same 8. With `T2` only, the radial fallback
    would register the six spurious low-frequency births candidates
    above.
- **Reconcile** (`reconcile`, line 1458). An entry's `status` decides what
  it does (`Register.match` and `Register.recurrences`, lines 1133 and
  1139):
  - `open` (the default) and `explained` entries register the candidates
    they match: their ids are the candidate's `registered_by`.
  - A `resolved` entry registers nothing. A candidate it matches has come
    back: its row carries `recurrence_of`, and it is listed under
    `recurrences` with the resolved entry ids and whether a live entry
    registers it. Unless an open or explained entry also matches it, it
    is unregistered.
  - Until `3572feb`, `Register.match` ignored the status, so a resolved
    entry silenced a recurring candidate (REV-498b3c6-05). The schema's
    `status` description states the new rule.
  - Unregistered candidates are listed, and so are unused entries, those
    that match no candidate either way. `exit_code` is 1 (`EXIT_FAIL`)
    when `require_registered` is set and a candidate is unregistered, and
    0 otherwise. No command line uses it yet (P5).
- Probe `p8`, re-run by the doc writer at `3572feb` with the same output:
  replicas with 1% noise, R = 10, and births 20% off from 1e3 rad/s.
  - The band rule is gated and fails, on births/nu only.
  - With a 5% relative floor the candidates are births/nu in 1e2..1e3
    (the 1e3 rad/s point, which both closed bands share) and in 1e3..1e4
    (11 points). With 25% there are none. Probe `d01` finds the same
    candidates with the exact rule (`cov_mean`) as with the radial shrink
    at floors of 5%, 10%, 15%, and 25% (none at 25%); the replica
    noise there is isotropic.
  - One unregistered candidate gives exit code 1 with
    `require_registered` and 0 without.
  - The schema refusals fire (duplicate key, missing owner, duplicate id,
    empty match, blank owner), and so do the pin refusals (none, wrong).
- Probe `d01`, status semantics. The register has a resolved entry, an
  explained entry, a resolved and an open entry on one comparison, and an
  idle entry.
  - A candidate matched only by the resolved entry is unregistered and a
    recurrence (`registered: false`): exit 1 with `require_registered`,
    0 without.
  - A candidate matched by the explained entry is registered.
  - A candidate matched by both the resolved and the open entry is
    registered and listed as a recurrence (`registered: true`).
  - The idle entry is the only unused one.

**Real-data diagnostics** (probes `p6`, `p7` and `p9`; read-only). **No V6,
V7 or V8 gate is evaluated here.** The TRIGA gates are P5 and the MG gates
P6b.

*Mesh A*: P3 `reprov` seeds 1-5 bound to the P2 fixed-source check
(`binned_moment > two_moment`); the source and nu modes; the births,
production and absorption detectors; 61 points.

| | pooled shapes | own shapes |
|---|---|---|
| rel se (max over detectors and modes) at 1e-2, 1, 1e2, 1e4 rad/s | 6.58e-3, 6.54e-3, 5.13e-3, 7.32e-4 | 6.58e-3, 6.54e-3, 5.13e-3, 7.33e-4 |
| largest gain sd; largest phase sd | 1.47e-2; 7.17e-3 rad | 1.47e-2; 7.17e-3 rad |
| bias flags | 16 of 366, max 1.52 se | 16 of 366, max 1.53 se |
| jackknife se / replica se (min, median, max) | 0.951, 1.000, 1.038 | 0.950, 1.000, 1.039 |
| max \|jackknife bias\|/se | 0.53 | 0.53 |
| wall, 5 replicas + pooled + 5 LOO | about 9 s | about 9 s |

- Scalars, with both shape sources: k = 0.995447 (se 2.1e-4),
  beta^op = 7.1267e-3 (se 4.6e-5) and `Lambda_c^op` = 5.4915e-5 s
  (se 2.1e-8). None of k, beta^op, `Lambda_c^op` and the P3-convention
  beta and `Lambda_TFM` is bias-flagged.
- The backward error is <= 9.8e-14. The probe, opening and binding
  included, took 42 s and peaked at 721 MiB RSS.

*R1*: P3 `reprov` seeds 1-5 with `two_moment` and pooled shapes (the P5
primary); the source and nu modes; births and production; the 13 gate
points; 1254 states.

- 79 s for 5 replicas, the pooled operator and 5 LOO operators; 2254 MiB
  peak RSS (104 s with opening); backward error 1.7e-13.
- rel se falls from 6.5e-3 below 10 rad/s to 1.07e-3 at 1e4 rad/s.
- **The bias flag fires on every observable from 100 rad/s** (20 of 52
  points). Values on births/source:

| omega [rad/s] | \|pooled - mean\|/se | \|pooled - mean\|/\|mean\| | pooled/mean: magnitude; angle [rad] | jackknife \|bias\|/\|pooled\| |
|---|---|---|---|---|
| 1e-2..10 | <= 0.013 | <= 8.6e-5 | | <= 2.2e-5 |
| 31.6 | 0.14 | 8.8e-4 | | 2.5e-5 |
| 100 | 1.13 | 6.0e-3 | 1.0021; -5.7e-3 | 4.7e-5 |
| 316 | 5.6 | 1.76e-2 | 0.9910; -1.52e-2 | 2.0e-4 |
| 1e3 | 14.2 | 2.45e-2 | 0.9776; -1.0e-2 | 1.6e-3 |
| 3162 | 22.6 | 2.58e-2 | 0.9751; -7.0e-3 | 5.6e-3 |
| 1e4 | 36.6 | 3.48e-2 | 0.9660; -7.7e-3 | 1.19e-2 |

- The se ratio is the same on all four observables at each omega (to
  3.4e-4). The relative values differ little, except on production/source
  at 1e4 rad/s: 3.9e-2 of |mean| and a jackknife bias of 1.33e-2.
- Relative to |pooled|, the births/source difference is 0.60%, 1.77%,
  2.51% and 3.60% at 100, 316, 1e3, and 1e4 rad/s: the figures of the
  card's execution record.
- So above about 300 rad/s on R1 the replica mean and the pooled-matrix
  estimate differ by many se, and the pooled estimate's own jackknife bias
  is 1.2% at 1e4 rad/s. The implementer attributes this to the
  per-replica nonlinearity of sparse R1 element means.
- This bears on the settled rule "replica mean = point estimate". It is
  recorded for P5 and the owner, together with the OD-3 claim band. P4
  changes no rule.

*P6a MG V7*: 10 replicas of 1e7 active histories on meshes `B1` and `B4`,
own shapes; the nu, source and closure-B absorption modes; births and
production; 61 points. There is no comparison with `g_uniform_1g`, the
series or exact scalars.

| | `B1` | `B4` |
|---|---|---|
| rel se at 1e-2, 1, 1e2, 1e4 rad/s | 1.15e-3, 1.15e-3, 1.88e-4, 2.26e-4 | 1.16e-3, 1.15e-3, 1.88e-4, 2.51e-4 |
| largest gain sd; largest phase sd | 3.66e-3; 1.78e-3 rad | 3.66e-3; 1.78e-3 rad |
| bias flags | 0 of 366 (max 0.92 se) | 0 of 366 (max 0.51 se) |
| jackknife se / replica se (min, median, max) | 0.589, 1.003, 1.004 | 0.963, 1.003, 1.004 |
| rel se of k, beta^op, `Lambda_c^op` | 9.4e-5, 1.16e-3, 9.3e-5 | 9.4e-5, 1.16e-3, 9.3e-5 |
| wall | 0.9 s | 1.0 s |

**Evidence.** The implementer's probes are in
`00runs/tmp/TASK-20261002-02/P4/implementer/1/probes/` (scratch): `p1`
Hotelling critical values and coverage, `p2` scalar rules and the
known-truth jackknife, `p3` complex error, floors and grids, `p4` PK
forms and worth weights, `p5` replica identity on synthetic exports,
`p6` and `p7` real mesh A and R1, `p8` the register and adapters, `p9` the
MG V7 statistics, and `p10` `moment_z`. The doc writer re-ran all ten
against `498b3c6` with 4 OpenBLAS threads
(`00runs/tmp/TASK-20261002-02/P4/doc-writer/1/probes/`). Every printed
value equals the implementer's log apart from the timings, and the R1
kernels (`p7_real_p3_R1.npz`) are bitwise equal. The per-omega R1 table is
the doc writer's, computed from those kernels.

The repair `3572feb` has its own evidence:

- The implementer's probes are in
  `00runs/tmp/TASK-20261002-02/P4r2/implementer/1/probes/`: `p01` the
  family scope and its null false-fail rate, `p02` the gate omegas, `p03`,
  `p03b`, `p03c` and `p03d` the exact candidate rule, `p04` the verifier's
  `v4_pk` PK probe, and `p05` the register.
- The doc writer re-ran these against `3572feb`, and `p1`, `p3`, `p4`,
  `p8` and the usage snippet above, with 4 OpenBLAS threads
  (`00runs/tmp/TASK-20261002-02/P4r2/doc-writer/1/probes/`). It added
  `d01_repair.py` (critical values, family records, gate omegas, the
  exact rule, the PK identities, the register status) and the
  `t1_infinite_medium_1g` grid check `d02`.
- `p01` to `p05` print what the implementer's logs print. `p1`, `p3`,
  `p4` and `p8` print what they printed at `498b3c6`, apart from a
  scratch path. The values before the repair come from runs of `p02`,
  `v4_pk`, `p05` and `d03` (the old 3-point gate) on a `git archive` of
  `498b3c6`; the first three equal the implementer's `*.before.log`.
- Since `uncertainty.py` is unchanged, `p2`, `p5`, `p6`, `p7`, `p9` and
  `p10` were not re-run.

The docs correction of the findings loop's round 2 (REV-faab803-01, and
the REV-3572feb-01 statements as they hold at `e7c1cc9`) has its own
doc-writer probes, in
`00runs/tmp/TASK-20261002-02/P4r3/doc-writer/1/probes/`, run on a
`git archive` of `e7c1cc9` with 4 OpenBLAS threads:

- `d05` and `d05b`: the exact rule against the radial shrink on the real
  mesh-A replicas against PK(`tfm_own`), built from the P3 `reprov`
  exports with the package adapters. `d05` reproduces every count and
  ratio of the verifier's `r2_meshA_exact` for births and production
  (8 against 14 candidates; 68 against 114 points; radial/exact up to
  386).
- `d06` and `d06b`: the per-case Newton iteration need on the verifier's
  `r2_newton_iters` case set.
- `d07`: the singular-threshold regime of REV-3572feb-01.

The repair `2c1e48a` (REV-3572feb-01) has its own evidence:

- The implementer's probes are in
  `00runs/tmp/TASK-20261002-02/P4r3/implementer/1/probes/`:
  `factor_path` (the `cov_factor` path against the band's T2 and
  degeneracy, a 100-digit reference, extreme scales, refusals, Newton
  iterations and real mesh A) and `capture` (the `cov_mean` path before
  and after, compared bitwise). The verifier's round-2 probes were re-run
  after the repair (`*.after.log`).
- The doc writer re-ran these against `2c1e48a` with 4 OpenBLAS threads
  (`00runs/tmp/TASK-20261002-02/P4r3/doc-writer/2/probes/`):
  - `factor_path` prints the implementer's log;
  - the verifier's `r2_floor_disk`, `r2_meshA_exact` and
    `r2_newton_iters` print the implementer's `*.after.log`, apart from a
    timing;
  - `capture` reproduces the implementer's `after.npz` bitwise, and every
    array of it equals `before.npz` (at `e7c1cc9`) bitwise;
  - `d06`, `d06b` and `d07` print what they printed at `e7c1cc9`, apart
    from the module path;
  - on the `e7c1cc9` archive, `r2_floor_disk` prints the implementer's
    `r2_floor_disk.before.log` (the 0 and NaN at a = 1e-150 and 1e150
    included, apart from a timing), and `capture` reproduces
    `before.npz` bitwise.
- It added `d08` (the `d07` cases with `cov_factor`), `d09` (real mesh A
  against PK(`tfm_own`) with both covariance inputs), `d10` and `d10b`
  (the `cov_factor` rule against the band's T2 on 24000 points), `d11`
  (signatures, refusals and their messages, extreme scales), `d12` (the
  usage snippet with the candidate call), `d13` (the Newton cap on the
  `factor_path` cases: 34 fail, 35 converge) and `d14` (the signs of
  U's diagonal).

**Remaining.**

- P5:
  - the TRIGA cases `configs/tfm/triga_p3_{A,R1}.yaml`, which use these
    statistics through `run_tfm`, with the V6 identity gates and the
    register `configs/tfm/registers/triga_p3.yaml`;
  - its `discrepancy_candidates` calls should pass `cov_factor` from
    `hotelling_band`: the exact rule, consistent with the band's T2 to
    rounding (REV-3572feb-01). On real mesh A against PK its candidates
    are those of `cov_mean`, the same 8 (probe `d09` above). With `T2`
    only, the radial fallback registers six spurious low-frequency
    births candidates against PK on mesh A (REV-faab803-01; probe `d05`
    above);
  - the R1 bias flag goes to the owner, together with the OD-3 claim
    band.
- P6b: the V7/V8 gates use the P4 rules: scalars by the Sidak t, and
  K(omega) by the Hotelling band rule at R = 10 with own shapes, on the 13
  gate omegas. Two owner decisions were asked together before P6b; the
  first was taken on 2026-10-05 (per gate, with the Holm-Sidak step-down,
  decision record below) and the second (O1) is recorded below:
  - the family scope of each field gate: `'observable'` (the default; a
    gate over m observables false-fails at up to about `1 - 0.99^m`,
    5.85% at m = 6) or `'gate'` (1% for the whole gate; critical T2
    67.33 at m = 4 and 75.47 at m = 6, R = 10);
  - O1, the V8 element-moment z (`moment_z`'s `se_source`).
- P7.

### P5: TRIGA K(omega) from the P3 exports (commits `dccc277`, `367b451`; review repairs `3a48918`, `c06aea7`, `502693c`)

P5 computes the TRIGA kernels `K[omega, detector, mode]` from the TFM-B P3
`reprov` exports, the TRIGA input of record, on the exchange mesh A and on
the gate mesh R1. It runs no transport. Every artifact carries
`applicability: solid_fuel_workflow_verification`: solid-fuel, zero-flow
workflow verification, with no MSR claim. The commits are on branch
`tfm-c`:

- `dccc277` (feat): the two cases, the V6 identity gates, the reported
  diagnostics and the discrepancy register;
- `367b451` (feat): the uncertainty band with the pooled-vs-mean
  systematic term (owner decision of 2026-10-04, below);
- `3a48918` (fix, P5 findings loop round 1): the register's attribution
  rule and entries, changed after results (REV-dccc277-01/-02; below,
  "Discrepancy register"); the assembled complex step recorded beside the
  split residue (REV-dccc277-03); `eigen_variant` must name an
  eigenvalue-moment operator (REV-dccc277-04); the resolved
  `fixed_source.mesh` and `systematics` reference written into the
  resolved config (REV-dccc277-05); the register pin verified before any
  export is opened (REV-dccc277-06);
- `c06aea7` (fix, P5 findings loop round 2; configs only): the register's
  component-and-residual attribution rule, the R1 kernel form registered,
  `r1-pooled-shapes` parked as `{comparison: none}`, the beta part
  extended to 1e3..1e4, and the probe metric corrected (REV-3a48918-01,
  -02; below, "Discrepancy register"). Between `3a48918` and `c06aea7`,
  tfm-c merged master (`e9e53e8`: TASK-20261004-01, the multigroup prompt
  fission spectrum and version 0.3.0). The merge changes no file under
  `src/msrnoise/tfm/` or `src/msrnoise/workflows/`. Its 19 new lines in
  `config.py` (material validation) shift that file's line numbers, and
  the TRIGA arrays are bitwise unchanged (`p5-r5`, below);
- `502693c` (feat, P5 findings loop round 3; no file under `src/`): the
  standalone tool `tools/tfm_c_attribution.py`, which re-derives the
  register's attribution evidence from committed code (REV-c06aea7-02),
  and the register header's rule history, which now says that every rule
  was written after results, with one entry's note corrected
  (REV-c06aea7-01; below, "From `p5-r5` to `p5-r6`").

Files:

- `configs/tfm/triga_p3_A.yaml` and `configs/tfm/triga_p3_R1.yaml` (new):
  the cases;
- `configs/tfm/registers/triga_p3.yaml` (new): the discrepancy register;
- `src/msrnoise/tfm/verification.py` (new): the V6 primitives and the
  OD-3 claim rule, re-exported from `msrnoise.tfm`;
- `src/msrnoise/workflows/tfm_exports.py` (new): `ExportsEvaluation`
  (line 99), which evaluates the V6 gates per replica operator
  (`on_replica`, line 140; `gates`, line 278) and assembles the reported
  records and npz arrays (`finish`, line 549);
- `src/msrnoise/workflows/run_tfm.py`: the exports path (`_run_exports`,
  line 326) builds every operator through `tfm.replica_kernels` and hands
  it to `ExportsEvaluation`; since `3a48918`, `_check_register` (line 464)
  verifies a pinned register right after loading, before any export is
  opened;
- `src/msrnoise/schemas/tfm_case.schema.json` and `config.load_tfm_case`:
  the blocks `verification.identity` and `reporting` and the key
  `source.fixed_source.mesh` (`config._tfm_p5_blocks`, line 324);
- `tools/tfm_c_attribution.py` (new in `502693c`): the attribution
  evidence of the register (below, "From `p5-r5` to `p5-r6`");
- `src/msrnoise/tfm/uncertainty.py`: `replica_kernels` (line 501) takes an
  `on_operator(kind, label, op, resp, ds)` callback. It is called once per
  operator, right after its solve, so the V6 checks never build an
  operator twice. `operator.py`: `TFMOperator.shape_moments` (line 584)
  keeps the supplied shape source.

Line numbers in this section refer to `c06aea7` (`502693c` changes no
file under `src/`). The case keys, loader
rules and exit codes are in `docs/reference/tfm.md`, "TFM kernel cases". The test
author writes the CI tests separately; the TRIGA cases themselves need the
gitignored `00runs/` exports and are not CI steps.

```bash
export OMP_NUM_THREADS=12 OPENBLAS_NUM_THREADS=12 MKL_NUM_THREADS=12   # the cases set threads: 12
.venv/bin/python -m msrnoise.workflows.run_tfm configs/tfm/triga_p3_A.yaml --output-dir 00runs/tfm_c/<date>/<fresh>/A
.venv/bin/python -m msrnoise.workflows.run_tfm configs/tfm/triga_p3_R1.yaml --output-dir 00runs/tfm_c/<date>/<fresh>/R1
```

The cases name their inputs as `../../00runs/...`, relative to the case
file, so they run in a checkout whose `00runs/` holds the TFM-B P2 and P3
trees. The runs used byte-identical copies of the two cases and the
register in a scratch root with a `00runs` symlink
(`p5-r5/evidence/run_p5.sh`; the sha256 of the copies and of the worktree
files are equal in `p5-r5/evidence/sha256sums.txt`, and equal those at
`c06aea7`). Below, `p5-rN` is `00runs/tfm_c/2026-10-04/p5-rN` for
N = 1..5 and `00runs/tfm_c/2026-10-05/p5-r6`.

**Inputs.** Both cases pin the same inputs (npz sha256 for exports, the
manifest sha256 for gate records; docs/reference/tfm.md, "Pins"):

| input | path under `00runs/` | sha256 |
|---|---|---|
| replicas `seed1`..`seed5` | `tfm_b_p3/2026-10-02/reprov/eig_seed<N>/export` | `d6e4da7e…`, `14b16077…`, `0b7a89b8…`, `48ba9837…`, `8d270082…` |
| fixed-source check `p2_fixed_source`, bound on mesh A | `tfm_b_p2/2026-10-02/analysis_run/fixed_source_check` | `2af84610…` |
| gate record `gates_v2_p2` | `tfm_b_p2/2026-10-02/gates_v2/manifest.json` | `e5e68d63…` |
| gate record `gates_v2_p3` (the identity reference) | `tfm_b_p3/2026-10-02/gates_v2/manifest.json` | `c2865f0e…` |
| register | `configs/tfm/registers/triga_p3.yaml` (in the repository) | `6c27b338…` since `502693c` (`c7c920f0…` at `c06aea7`, `6778fd39…` at `3a48918`, `3c170eeb…` before) |

The gate records link the P2 fixed-source build to the P3 build (P1,
"Fixed-source kernel binding"). The manifests record the same pins under
`inputs`.

**The two cases.**

| | `triga_p3_A` | `triga_p3_R1` |
|---|---|---|
| mesh | A: 8 x 8 x 4 bins of 22.5 x 22.5 x 20 cm; births in 26 bins; 52 pooled states | R1: 10 x 10 x 10 bins of 5.2 x 5.2 x 6 cm; births in 627 bins; 1254 pooled states |
| primary operator | pooled, critical, `binned_moment>two_moment` (pooled shapes on the fallback elements), `delayed_kernel: element` | pooled, critical, `two_moment` with pooled shapes; the delayed types share the family-summed derived kernel (P2a) |
| diagnostic variants | `binned>two_moment`, `binned_shift>two_moment`, `two_moment`, `exponential` (own shapes); the `family` (182 states) and `blind` (26) groupings | `two_moment_own` (own shapes), `exponential`; `family` (4389 states, sparse LU) and `blind` (627) |
| modes | `nu` (uniform `production_scaling`), `nu_lower` and `nu_upper` (the axial halves), `src` (the x0-shaped prompt-born source) | the same |
| regions | `lower` bins [0, 128), z in [-40, 0) cm; `upper` [128, 256), z in [0, 40) cm | `lower` [0, 500), z in [-40, -10) cm; `upper` [500, 1000), z in [-10, 20) cm |
| detectors | births, production, absorption (`bt_absorption_mom`) | births, production (R1 has no absorption moments) |
| cross mesh | | mesh A `binned_moment>two_moment`, pooled shapes; modes `nu`, `src`; births and production |

Both: 61 log points over 1e-2..1e4 rad/s, 12 threads, and no absorption
mode (OD-2 (a)). State counts are from `operators.<label>.per_replica[].record.n_states`.
The lower half holds 54.2% of the steady births on A and 21.8% on R1
(`static_births_per_bin`, replica mean); its worth is 0.588-0.596 on A and
0.208-0.213 on R1 (`reporting.pk.parameters[].worth`).

**Runs.**

| run | code | register | A: exit, wall, peak RSS | R1: exit, wall, peak RSS |
|---|---|---|---|---|
| `p5-r1` | `9f283ad` + the uncommitted P5 files: the code of `dccc277` | `f7b15657…`, 13 entries written before any run | 1 (12 unregistered), 70.4 s, 745 MiB | 1 (8 unregistered), 933.7 s, 2272 MiB |
| `p5-r2` | the same | `3c170eeb…`, 17 entries | 0, 68.9 s, 745 MiB | 0, 1438.5 s, 2272 MiB |
| `p5-r3` | `dccc277` + the diff of `367b451` | `3c170eeb…` | 0, 63.5 s, 746 MiB | 0, 792.0 s (13.2 min), 2221 MiB |
| `p5-r4` | `1239ae2` + the diff of `3a48918` | `6778fd39…`, 21 entries | 0, 66.5 s, 746 MiB | 0, 837.3 s (14.0 min), 2217 MiB |
| `p5-r5` (of record) | `e9e53e8` + the diff of `c06aea7` | `c7c920f0…`, 21 entries | 0, 90.9 s, 752 MiB (0.73 GiB) | 0, 2148.1 s (35.8 min), 2274 MiB (2.22 GiB) |
| `p5-r6` (A only) | `2358203` + the configs and the tool of `502693c` | `6c27b338…`, 21 entries | 0, 75.4 s, 745 MiB | not rerun |

- Wall time and peak RSS are the manifests' `wall_time_s` and
  `peak_rss_bytes`; `/usr/bin/time` gives 1:04 and 13:13 for `p5-r3`,
  1:07 and 13:58 for `p5-r4`, 1:32 and 35:49 for `p5-r5`, and 1:16 for
  `p5-r6/A` (`evidence/{A,R1}.log`). `p5-r5` ran on a loaded host (load
  about 54, the implementer's report); unloaded, R1 takes about 14 min
  (`p5-r4`).
  The card estimated 15-30 min and about 2 GB for R1.
- Code identity. `p5-r1` and `p5-r2` record `repo.head` `9f283ad`, dirty;
  their `evidence/code/tracked.diff` equals `git diff 9f283ad dccc277` of
  the tracked files, and their `untracked.tar` holds the two new modules
  of `dccc277` byte for byte (and, for `p5-r2`, its cases and register;
  `p5-r1` has the pre-run register and the cases that pin it). `p5-r3`
  records `dccc277`, dirty; its `tracked.diff` equals
  `git diff dccc277 367b451`, and its
  `source_sha256` (`11f0c799…`, the hash of the package's `.py` and
  `.json` files) equals the package at `367b451`. `p5-r4` records
  `1239ae2` (a test commit; `src/` and `configs/` as at `367b451`), dirty;
  its `tracked.diff` equals `git diff 1239ae2 3a48918`, and its
  `source_sha256` (`a3486364…`) equals the package at `3a48918`.
  `p5-r5` records `e9e53e8` (the master merge), dirty; its `tracked.diff`
  equals `git diff e9e53e8 c06aea7` (configs only), and its
  `source_sha256` (`643d0a6f…`) equals the package at `c06aea7`.
  `p5-r6` records `2358203`, dirty; its `tracked.diff` equals the configs
  part of `git diff 2358203 502693c`, its `untracked.tar` holds the
  commit's `tools/tfm_c_attribution.py` byte for byte (sha256
  `51a43bfc…`), and its `source_sha256` is that of `p5-r5`. The doc writer
  checked all seven.
- `p5-r2` against `p5-r1` (the implementer's `compare_runs.py`, run by the
  doc writer, `d05`): all 59 (A) and 58 (R1) npz arrays are bitwise
  equal; the manifests differ only in the register reconciliation and
  `verification_passed`.
- `p5-r3` against `p5-r2` (`p5-r3/evidence/compare_r2_vs_r3.json`): again
  every npz array is bitwise equal, five `stats_band_*` arrays are added,
  and the manifests differ only in the register path (the scratch root)
  and the added `reporting.statistics.band`.
- `p5-r4` against `p5-r3` (`p5-r4/evidence/compare_r3_vs_r4.json`): all
  64 (A) and 63 (R1) npz arrays other than the provenance hashes are
  bitwise equal, and every gate value
  is unchanged. The manifests differ in the register reconciliation (the
  new register's sha256, entry count and path, each candidate's
  `registered_by`, the unused entries), in the `complex_step.definition`
  text of each residue record, and in the added assembled-complex-step
  fields (below).
- `p5-r5` against `p5-r4` (`p5-r5/evidence/compare_r4_vs_r5.json`): all
  64 (A) and 63 (R1) npz arrays other than the provenance hashes are
  bitwise equal, and every gate value is unchanged. The manifests differ
  only in `msrnoise_version` (0.3.0, after the master merge) and in the
  register fields: its sha256 and path, each candidate's `registered_by`,
  and the unused entries.
- `p5-r6/A` against `p5-r5/A` (`p5-r6/evidence/compare_r5_vs_r6_A.json`):
  all 64 npz arrays other than the provenance hashes are bitwise equal.
  Besides the provenance fields (time stamp, wall time, peak RSS, the
  case, source and artifact hashes, `repo`), the manifests differ only in
  the register's path and sha256.
- `physics_sha256` is `7848af58…` (A) and `fc1a3233…` (R1) in all six
  runs: the register and the band are reporting, not physics.
  `case_sha256` changes with them (`p5-r5`: `c1ecd7b7…` and `f446e2af…`;
  `p5-r6/A`: `e0b6f032…`).

**V6 identity gates** (`verification.gates`; failure exits 1). The
thresholds are the card's preregistered values, the loader defaults
(`config.TFM_IDENTITY_DEFAULTS`, `TFM_RESIDUE_DEFAULTS`,
`TFM_PK_DEFAULTS`, `TFM_ADDITIVITY_RTOL`); the cases write
them out. `p5-r5` (every value equal to `p5-r3` and `p5-r4`):

| gate | compared | A | R1 | limit |
|---|---|---|---|---|
| `identity_parameters` | P3-convention beta_f (every family), beta and `Lambda_TFM` of every operator and replica (35 on A, 25 on R1) against `gates_v2_p3` `analysis.json` `replicas[].resolved[mesh][grouping]`, relative | 3.55e-15 | 4.44e-15 | 1e-10 |
| `identity_k` | k against the recorded Perron root, relative | 3.11e-15 | 5.55e-16 | 1e-12 |
| | `k/sum M - 1` against the recorded `k_over_sum_production_minus_1`, absolute | 3.44e-15 | 4.44e-16 | 1e-12 |
| `residue_delay` | split complex step of the delay factors against `sum_f beta_f^op/lambda_f`, relative | 2.03e-13 | 2.06e-13 | 1e-12 |
| `residue_flight` | split complex step of the flight kernels against `Lambda_c^op` of the kernel used, relative | 4.44e-16 | 5.55e-16 | 1e-10 |
| `lambda_conventions` | `\|Lambda_c^op/(k Lambda_TFM) - 1\|` on the eigenvalue-moment operators | 9.42e-8 | 2.62e-7 | 1e-6 (A), 1e-4 (R1) |
| `pk_tfm_own` | primary, every replica, pointwise `\|K/PK - 1\|` for omega <= 10 rad/s; nu and src on total births and production | 8.64e-4 | 1.29e-3 | 2e-3 |
| `kernel_check` (A) | `binned_moment` primary against `two_moment` from the fixed-source run's own moments, pointwise, every detector and mode: omega <= 10; omega <= 100 rad/s | 3.19e-6; 1.64e-4 | (A case) | 1e-4; 2e-3 |
| `additivity` | `nu_lower + nu_upper` against `nu`, pointwise, every detector, operator and replica | 1.59e-15 | 1.16e-15 | 1e-13 |
| `backward_error` | every solve, the pooled, leave-one-out, cross-mesh, kernel-check and spatial solves included | 9.79e-14 | 9.98e-14 | 1e-12 |
| `no_kernel_share` | the binding's production share without a fixed-source kernel (mesh A in both cases) | 1.87e-5 | 1.87e-5 | 1e-3 |
| `discrepancy_register` | unregistered candidates | 0 of 33 | 0 of 41 | 0 |

- **Parameters and k** (`verification.parameter_identity`, line 169).
  The P3 convention is the TFM-B record's: beta over the operator's active
  columns, `Lambda_TFM` from the moment rows summed over all births,
  status-3 included (P2a, "Parameters in two conventions"). The record's
  `analysis/analysis.json` is re-checked against its manifest
  (`gate_record_analysis`, line 150), and each replica is found in it by
  its export-manifest sha256, exactly once (`record_replica`, line 158).
  The recorded `k/sum M - 1` is nonzero where status-3 columns exist:
  -3.654e-8 and -2.113e-7 on A seeds 4 and 5, -1.826e-7 on R1 seed 5. The
  operators reproduce them to 1.9e-15, 5.6e-16, and 1.1e-16
  (`identity_k.per_operator.primary`).
- **Low-frequency residue, split by part** (verifier note O2;
  `verification.complex_step_residue`, line 64). The analytic residue
  `psi^T K1 x0` (`K1 = -dK/ds(0)` from the kernels' declared `-F'(0)`,
  `psi^T x0 = 1`) is `Lambda_c^op + sum_f beta_f^op/lambda_f`; the delay
  part is 99.929-99.931% of it on A and 99.934-99.936% on R1
  (`parameters.primary[].residue`). Each part has its own complex step at
  `s = i h`, `h = 1e-8 rad/s`, summed over the operator's blocks
  `psi^T (.) x0` without assembling a matrix: the flight part from
  `K_F(s) = (1/k) sum_i G_i o F_i(s)` (H = 1), the delay part from
  `K_H(s) = (1/k) sum_f G_f H_f(s)` (F = 1). Both factors are 1 at s = 0,
  so `-dK/ds(0)` is their sum. The gates use these split parts.
  - The flight part agrees to <= 4.4e-16 (A) and 5.6e-16 (R1).
  - The delay part reads -1.76e-13 to -2.03e-13 (A) and -1.74e-13 to
    -2.06e-13 (R1). That is the complex step's own truncation,
    `-sum_f (beta_f/lambda_f)(h/lambda_f)^2` relative to the delay part,
    which the record predicts for every operator
    (`delay_truncation_rel_estimate`: -1.76e-13 to -2.04e-13 on A,
    -1.74e-13 to -2.06e-13 on R1). Corrected analytically
    (`-Im H_f(i h)/h = lambda_f/(lambda_f^2 + h^2)`), it agrees to
    <= 4.4e-16 and 5.6e-16 (`delay_corrected_rel`). The gate's value is
    therefore the truncation, below its limit by a factor of about 5.
  - The unsplit reading, the flight part taken as the sum of the split
    parts minus the analytic delay part, gives -2.34e-10 to -3.09e-10 on
    A and -2.50e-10 to -3.41e-10 on R1
    (`o2_flight_from_total_minus_analytic_delay_rel`). It would fail the
    1e-10 gate, as note O2 predicted (-2.6e-10).
  - Since `3a48918` the record also holds the complex step of the
    assembled operator, `assembled_total_s = -Im psi^T K_hat(i h) x0/h`
    with `K_hat` from `TFMOperator.K` (REV-dccc277-03; reported, not
    gated). On `p5-r4` and `p5-r5` it differs from the sum of the split parts by
    at most 3.9e-16 (A) and 3.6e-16 (R1) of the residue
    (`assembled_minus_sum_of_parts_rel`), reads -1.75e-13 to -2.03e-13
    (A) and -1.74e-13 to -2.06e-13 (R1) against the analytic residue
    (`assembled_total_rel`, the delay truncation), and gives the same
    unsplit reading, -2.34e-10 to -3.10e-10 (A) and -2.50e-10 to
    -3.41e-10 (R1) (`o2_flight_from_assembled_total_minus_analytic_delay_rel`;
    doc-writer probe `d07`).
- **Lambda conventions.** Only operators whose every kernel form is an
  eigenvalue-moment form (`two_moment`, `gamma`, `exponential`) and whose
  delayed production carries the element kernel are gated
  (`verification.is_eigenvalue_policy`, line 202).
  - A: the `two_moment` and `exponential` variants, 3.42e-8 to 9.42e-8
    (the status-3 effect is at most 1.75e-7, card). The primary and the
    `family` and `blind` variants, which inherit `binned_moment>two_moment`,
    are excluded.
  - R1: all five operators, 2.9e-10 to 2.62e-7 (the worst is `family`,
    seed 2), against the R1 limit 1e-4 for the derived delayed element
    moments.
  - Reported: the `binned_moment` primary's `Lambda_c^op` over the
    `two_moment` variant's, minus 1, is +0.145%, +0.877%, +0.393%,
    +0.781% and +0.528% on seeds 1-5
    (`lambda_conventions.primary_over_eigen_variant_minus_1`); the card
    expected +0.14% to +0.88%.
- **TFM against PK(own).** PK takes the operator's own `beta_f^op` and
  the `Lambda_c^op` of the kernel actually used, in the matched V0 form
  (P4). Gated on the primary, replica by replica (an implementer
  interpretation; below). The worst points are births/nu at 3.98 rad/s:
  seed 1 on A (8.64e-4), seed 3 on R1 (1.29e-3); production/nu stays
  within 1.1e-4..1.8e-4 (A) and 1.5e-4..5.1e-4 (R1). The implementer's
  probe `p5-r2/evidence/probes/kernel_form_vs_pk_A_seed1.out` locates this
  low-frequency difference: with exponential kernels on A seed 1 the TFM
  is 7.97e-4 off its own PK at 1 rad/s in the pooled grouping, 8.14e-4 in
  the family grouping and 4.75e-6 in the blind one. It comes with the
  born-type resolution, not with the kernel form.
- **Kernel check** (A; `verification.kernel_check_operator`).
  The reference operator uses `two_moment` from the fixed-source run's own
  total moments M0..M2 on the 611 elements that run tallies (type-blind,
  as the binned kernels), with their own c2, and the replica's eigenvalue
  moments with the pooled shapes elsewhere
  (`verification.fixed_source_moments`, line 212). The 611 elements carry
  0.999981-0.999988 of each replica's production
  (`kernel_check.per_replica[].replica_production_share_on_fixed_source_elements`).
  Per replica the band maxima are 2.24e-6 to 3.19e-6 (omega <= 10) and
  1.55e-4 to 1.64e-4 (omega <= 100), all at the band's top omega. The
  gate's `max` (0.0819) is the largest ratio of a band's value to its
  limit. Above 100 rad/s the same comparison of replica means is reported
  (`systematics.binned_moment_vs_fixed_source_two_moment`, abs-max per
  omega relative to the primary): 1.3e-3 at 316 rad/s, 1.19e-2 at 1e3 and
  0.106 at 1e4 rad/s (doc-writer probe `d08`).
- **No-kernel share and fallback.** The shares are 1.52e-5, 1.87e-5,
  1.59e-5, 1.23e-5, and 1.70e-5 on seeds 1-5. Swapping the `two_moment`
  fallback of those elements for `exponential` changes K by at most
  3.17e-5 (seed 5 at 631 rad/s; 7.6e-6 to 3.2e-5 per seed;
  `fallback_sensitivity`), the P2a value.

Implementer choices recorded on the card:

- Accepted by the verifier in its round-1 review: the kernel check is
  pointwise, with abs denominators; the PK gate is on the primary per
  replica; the claim rule's gain is `| |K_A/K_R1| - 1 |`; the regional
  modes are the axial halves (on R1 the halves of the mesh, z = -10 cm);
  the comparison floors (`eps_rel` 2e-3 against PK, 2e-2 for A against
  R1) were declared before the first run; `k_stat` = 2 and the band's
  strict "above 100 rad/s".
- Still open: the register's attribution rule (the register written
  before the first run stated none; the first rule was written after
  `p5-r1` and replaced after `p5-r3` and again after `p5-r4`) and its
  entries, which were narrowed, restricted, extended, parked or added
  after `p5-r1`, `p5-r3` and `p5-r4` (Discrepancy register, below).

The V6 primitives can be called directly. Probe `d06` ran this at
`367b451` and again at `3a48918`, with the same output, with 4 OpenBLAS
threads:

```python
from msrnoise import tfm
ds = tfm.open_artifact('00runs/tfm_b_p3/2026-10-02/reprov/eig_seed1/export',
                       pin='d6e4da7e2dc6b4cf22cf1cb163a29566853681481d01117a1c44b6b662cf9ddf')
gr = tfm.load_gate_record('00runs/tfm_b_p3/2026-10-02/gates_v2/manifest.json',
                          'c2865f0e312fc25fe93f3d0eb7ba3433fc07561466ad3ca664a72e9244ed9dbc')
op = tfm.build_operator(ds, 'A')                    # pooled, critical, two_moment
res = tfm.complex_step_residue(op)                  # split by part (verifier note O2)
res['flight_rel'], res['delay_rel']                 # -1.1e-16, -1.81e-13 (the truncation)
res['delay_corrected_rel']                          # 2.2e-16
res['o2_flight_from_total_minus_analytic_delay_rel']   # -2.64e-10: the unsplit reading
rec = tfm.record_replica(tfm.gate_record_analysis(gr), ds)['resolved']['A']['pooled']
tfm.parameter_identity(op, rec)['Lambda_TFM_rel']   # 4.4e-16
```

**Reported diagnostics** (`reporting`; never gated except the register).
Every comparison of replica kernels is reported unpaired (`z = |d|/sqrt(se_a^2
+ se_b^2)`) and paired (the per-replica differences of the same runs).
The paired Hotelling T2 is reported only: R = 5, and the replicas share
pooled shapes (`hotelling_paired.reported_only_reasons`). Candidates use
P4's exact floor-disk rule with the band's `cov_factor`
(`tfm_exports._paired_candidates`, line 433).

*TFM against PK, per band.* Maximum over the four PK observables
(births and production, nu and src) of `reporting.pk.<ref>.per_observable_per_band`
(doc-writer probe `d04`). Gain is `| |K/PK| - 1 |`, phase
`|angle(K/PK)|` [rad]; z is unpaired / paired.

| band [rad/s] | 1e-2..1e-1 | 1e-1..1 | 1..10 | 10..1e2 | 1e2..1e3 | 1e3..1e4 |
|---|---|---|---|---|---|---|
| A, PK(own): gain; phase | 6.6e-4; 2.0e-4 | 6.4e-4; 2.4e-4 | 7.6e-4; 1.6e-4 | 9.6e-3; 7.4e-3 | 7.8e-2; 0.131 | 0.314; 0.142 |
| A, PK(own): z | 0.07 / 17 | 0.07 / 21 | 0.08 / 28 | 1.7 / 78 | 112 / 449 | 744 / 1009 |
| A, PK(IFP): gain; phase | 3.7e-2; 2.0e-2 | 7.4e-3; 1.0e-2 | 9.5e-3; 7.5e-3 | 4.2e-2; 2.7e-2 | 7.5e-2; 0.122 | 0.213; 0.136 |
| A, PK(IFP): z | 2.2 / 1.8 | 0.50 / 0.44 | 0.79 / 0.71 | 3.9 / 3.5 | 19 / 20 | 40 / 40 |
| R1, PK(own): gain; phase | 7.0e-4; 2.8e-4 | 8.4e-4; 3.3e-4 | 9.4e-4; 2.1e-4 | 1.03e-2; 1.05e-2 | 8.1e-2; 0.100 | 0.272; 0.106 |
| R1, PK(own): z | 0.08 / 17 | 0.09 / 16 | 0.10 / 13 | 2.0 / 90 | 51 / 244 | 148 / 425 |
| R1, PK(IFP): gain; phase | 3.1e-2; 2.0e-2 | 7.9e-3; 1.0e-2 | 1.49e-2; 5.0e-3 | 2.4e-2; 1.2e-2 | 6.7e-2; 0.100 | 0.256; 0.106 |
| R1, PK(IFP): z | 1.9 / 1.6 | 0.50 / 0.48 | 0.98 / 0.91 | 2.0 / 1.9 | 19 / 21 | 46 / 55 |

- Below 10 rad/s the TFM matches its own PK to <= 9.4e-4 in gain and
  3.3e-4 rad in phase. The paired z is still 13-28 there: the TFM and its
  PK move together from replica to replica, so a 7e-4 difference is many
  paired se. The 2e-3 floor absorbs it, and no candidate lies below
  10 rad/s.
- PK(IFP) differs most at 1e-2..1e-1 rad/s, 3.7% (A) and 3.1% (R1) in
  gain and 2.0e-2 rad in phase, where K is set by the delay residue. The
  unpaired z stays <= 2.2 below 10 rad/s. The scalars
  (`reporting.pk.scalars`; MC against MC, unpaired 2 sigma, the paired z
  beside it):
  - beta^op against beta_IFP: +0.80% on A (z 0.52, paired 0.46) and
    +1.42% on R1 (z 0.92, paired 0.86), the `gates_v2` G6 value on R1;
  - `Lambda_c^op` against `Lambda_c,IFP = k_combined Lambda_IFP`: +8.32%
    on A (z 13.9, paired 14.1: mesh A's Lambda bias, a scalar candidate)
    and +1.22% on R1 (z 1.98, paired 2.22).
- From 10..1e2 rad/s up, both PK forms depart from the TFM: the matched
  PK forms carry one generation time. What the departure is made of
  depends on the mesh. The implementer's attribution probe
  (`p5-r5/evidence/attribution/attribution_{A,R1}.json`,
  `decomposition_pk_own`; its `p5-r4` version divided the decomposition
  terms by each comparator's own |K| instead of |PK|, REV-3a48918-02)
  builds, per replica, the primary, the
  `exponential` variant (the same element means), an exponential operator
  with one common mean `T = Lambda_c^op` (`uniform_T`) and the
  exponential operator with the pooled replica moments, each against its
  own PK. With replica means, in the candidates' metric (per band, the
  maximum over the four PK observables of max|dK|/max|PK|):
  - kernel form = (K - PK) - (K_exp - PK_exp);
  - element-mean-time dispersion = (K_exp - PK_exp) - (K_uni - PK_uni);
  - its noise part = (K_exp - PK_exp) - (K_pm - PK_pm), the part that
    disappears with the pooled moments.

  | band [rad/s] | 10..1e2 | 1e2..1e3 | 1e3..1e4 |
  |---|---|---|---|
  | R1: primary against its own PK (the candidates) | 1.19% | 2.78% | 12.8% |
  | R1: `exponential` against its own PK | 0.98% | 2.38% | 10.3% |
  | R1: uniform-T exponential against its own PK | 0.10% | 0.10% | 0.09% |
  | R1: element-mean-time dispersion | 0.95% | 2.38% | 10.3% |
  | R1: of which noise | 0.31% | 0.75% | 2.97% |
  | R1: kernel form | 0.24% | 0.45% | 2.56% |
  | A: primary against its own PK (the candidates) | 0.96% | 2.71% | 15.3% |
  | A: `exponential` against its own PK | 0.17% | 0.31% | 1.7% |
  | A: element-mean-time dispersion | 0.12% | 0.31% | 1.68% |
  | A: kernel form | 0.81% | 2.41% | 13.6% |

  On births/nu alone the kernel form is 0.24%, 0.44%, and 2.54% on R1 and
  0.81%, 2.39%, and 13.5% on A (the register notes).

  - **R1: element-mean-time dispersion, not kernel form.** The 5 cm R1
    elements resolve the spread of flight times between a birth's own
    bin and distant ones. Exponential kernels with the elements' own
    means keep 81-86% of the departure; with one common mean it falls
    to 0.1%, below the 0.2% floor. About a third of the dispersion
    (29-33% per band) is the noise of sparse R1 element means: the
    pooled-moment exponential operator departs by 0.67%, 1.64% and
    7.40% (`tfm_vs_pk_own.pooled_moment_exponential_per_replica_G`). The
    kernel form is 0.24-2.56%, so P7's binned R1 kernel, which changes
    the kernel form, will not remove the R1 departure. Since `c06aea7`
    the register names the R1 kernel form as the co-cause (Discrepancy
    register, below).
  - **A: kernel form.** On the 22.5 cm A elements most of the flight-time
    spread lies inside the elements, so it shows as kernel form; the
    dispersion term is 0.12-1.68%. The implementer's A seed-1 probe
    (`kernel_form_vs_pk_A_seed1.out`, births/nu: exponential kernels
    within 8.9e-4 of their own PK up to 100 rad/s, `two_moment` 1.01e-2
    and `binned_moment` 1.07e-2 there) holds for A only.
  - Until `3a48918` these docs and the register read the departure as
    kernel form on both meshes, from the A seed-1 probe alone
    (REV-dccc277-01, REV-63b909f-01).
  - Against PK(IFP) the same shape terms add to the parameter
    differences (`decomposition_pk_ifp`, `lambda_effects`). On R1:
    dispersion 0.94%, 2.35%, and 10.2%; the Lambda difference
    (R1 `Lambda_c^op` against `Lambda_c,IFP`) 0.57%, 0.74% and 1.2%;
    the beta difference 1.4%, 1.1%, and 0.20%. On A the Lambda
    difference is mesh A's Lambda bias, 3.8%, 4.9%, and 7.6%.
- Regional modes against the worth-weighted PK (TFM-own parameters):
  gain <= 2.5e-3 (A) and 2.1e-3 (R1) below 10 rad/s, then 1.0e-2 and
  1.2e-2 (10..1e2), 8.1e-2 and 8.3e-2 (1e2..1e3), 0.347 and 0.291
  (1e3..1e4). The card expected a one-bin regional mode to be 2.4e-3 to
  5.7e-3 off, a higher-mode spatial effect. With exponential kernels the
  upper half of A is 2.5e-3 to 2.8e-3 off from 1 to 31.6 rad/s and the
  lower half 4e-4 to 8e-4 (`p5-r2/evidence/probes/regional_worth_pk_A_seed1.out`).
  Above 10 rad/s the regional modes decompose as the uniform ones
  (`decomposition_pk_worth`): on R1 dispersion 0.95%, 2.4%, and 10.4%
  and kernel form 0.24%, 0.45%, and 2.6%; on A kernel form 0.81%,
  2.4% and 13.6%. The uniform-T residual, the higher-mode term, is
  0.20-1.4% on R1 and 0.26-1.1% on A there.

*Systematic spreads* (`reporting.systematics`; never folded into sigma).
Per omega, `max|K_v - K_ref|/max|K_ref|` over the detectors and modes, on
replica means, with the primary as reference (npz
`systematic_<id>_per_omega_rel_absmax`; doc-writer probe `d03`):

| omega [rad/s] | 1 | 10 | 31.6 | 100 | 316 | 1e3 | 3162 | 1e4 |
|---|---|---|---|---|---|---|---|---|
| A: raw `binned` | 7.9e-5 | 6.8e-4 | 2.1e-3 | 5.3e-3 | 7.8e-3 | 7.6e-3 | 7.9e-3 | 7.3e-3 |
| A: `binned_shift` (tilt against shift) | 2.3e-7 | 3.5e-6 | 2.9e-5 | 2.3e-4 | 1.0e-3 | 2.5e-3 | 3.4e-3 | 6.0e-3 |
| A: `two_moment`, eigenvalue moments | 4.8e-5 | 4.2e-4 | 1.3e-3 | 3.4e-3 | 4.8e-3 | 7.9e-3 | 5.4e-2 | 0.110 |
| A: `exponential` | 4.9e-5 | 4.4e-4 | 1.8e-3 | 1.06e-2 | 4.7e-2 | 0.124 | 0.179 | 0.180 |
| A: `two_moment`, fixed-source moments (the kernel-check operator) | 2.3e-7 | 2.6e-6 | 1.8e-5 | 1.6e-4 | 1.3e-3 | 1.2e-2 | 5.4e-2 | 0.106 |
| A: eigenvalue against fixed-source moments (both `two_moment`; reference the kernel-check operator) | 4.8e-5 | 4.2e-4 | 1.3e-3 | 3.3e-3 | 5.0e-3 | 4.3e-3 | 2.9e-3 | 4.4e-3 |
| A: `family` grouping | 1.9e-3 | 7.9e-4 | 2.5e-4 | 6.4e-5 | 9.5e-6 | 1.1e-6 | 1.3e-7 | 1.3e-8 |
| A: `blind` grouping | 0.103 | 0.102 | 9.9e-2 | 7.8e-2 | 3.6e-2 | 1.3e-2 | 4.9e-3 | 1.7e-3 |
| R1: own shapes (`two_moment_own`) | 1.2e-6 | 1.0e-4 | 9.2e-4 | 6.0e-3 | 1.7e-2 | 2.1e-2 | 2.4e-2 | 4.8e-2 |
| R1: `exponential` | 7.2e-7 | 6.1e-5 | 5.4e-4 | 3.0e-3 | 8.1e-3 | 2.4e-2 | 4.1e-2 | 5.5e-2 |
| R1: `family` grouping | 2.3e-3 | 8.8e-4 | 2.8e-4 | 7.3e-5 | 1.2e-5 | 1.3e-6 | 1.4e-7 | 1.3e-8 |
| R1: `blind` grouping | 0.108 | 0.108 | 0.105 | 8.4e-2 | 4.1e-2 | 1.5e-2 | 5.3e-3 | 1.8e-3 |

- **Kernel form, mesh A.** `two_moment` is closer to the `binned_moment`
  primary than `exponential` at all 61 grid points: by a factor of 3.2 at 100 rad/s,
  a factor of 9.7 at 316 rad/s, and a factor of 16 at 1e3 rad/s. That corrects the P2 reading
  (below).
- **Tilt against shift**, the binning-shape systematic of the binned
  kernel: 2.3e-4 at 100 rad/s, 2.5e-3 at 1e3 and 6.0e-3 at 1e4 rad/s, the
  card's cross-check values (2.3e-4, 2.4e-3, 6.0e-3).
- **Eigenvalue against fixed-source moments**
  (`systematics.eigen_vs_fixed_source_moments`): 4.2e-4 at 10 rad/s and
  3.3e-3 at 100 rad/s, the card's cross-check values, and at most 5.05e-3
  (398 rad/s; `spread_max`, d08). It shifts `Lambda_c^op` by +0.145% to
  +0.877% (above).
- **R1 pooled against own shapes**: 6.0e-3 at 100 rad/s, 1.7e-2 at 316,
  2.1e-2 at 1e3 and 4.8e-2 at 1e4 rad/s, all five replicas with their own
  shapes. The card's seed-1 cross-check gave 2.4e-3 at 100 rad/s and
  1.75e-2 at 1e4 rad/s. Per-replica c2 on R1 is biased low by sparse
  elements (card cross-check 7), so the own-shape kernels are not a
  better estimate; the spread is a shape systematic.
- **Kernel form, R1** (exponential against `two_moment`): 3.0e-3 at
  100 rad/s, 2.4e-2 at 1e3 and 5.5e-2 at 1e4 rad/s.
- **Grouping.** `blind` is 10.3% (A) and 10.9% (R1) off below 10 rad/s:
  the type-blind beta deficit (G5, -8.5%). `family` against `pooled` is
  largest toward DC, 1.18e-2 (A) and 1.14e-2 (R1) over 1e-2..1e-1 rad/s
  (`systematics.grouping.spread`), and below 1e-4 from 100 rad/s.

*Mesh A against R1, and the OD-3 claim band* (R1 case,
`reporting.cross_mesh`). The operands are the same five replicas: theta is
mesh A with `binned_moment>two_moment` and pooled shapes, the reference
the R1 primary (`two_moment`, pooled shapes); floor `eps_rel` 2e-2. The
claim rule (OD-3, accepted by the owner on 2026-10-02) claims an omega
only where `| |K_A/K_R1| - 1 | < 0.02` and `|angle(K_A/K_R1)| < 0.02 rad`
for every observable (nu and src on births and production), on replica
means (`verification.claim_band`, line 322).

| band [rad/s] | 1e-2..1e-1 | 1e-1..1 | 1..10 | 10..1e2 | 1e2..1e3 | 1e3..1e4 |
|---|---|---|---|---|---|---|
| gain spread, max | 0.613% | 0.606% | 0.590% | 1.94% | 7.71% | 6.83% |
| phase spread, max [rad] | 1.4e-4 | 6.4e-4 | 5.4e-3 | 3.8e-2 | 4.2e-2 | 3.3e-2 |
| points claimed | 11 of 11 | 11 of 11 | 11 of 11 | 6 of 11 | 0 of 11 | 0 of 11 |

- **The claim band is 0.01-31.6 rad/s**: 36 contiguous grid points
  (`cross_mesh.claim_band.claimed_intervals_rad_s`). Replica by replica it
  ends at 39.8 rad/s (seeds 1 and 5) or 31.6 rad/s (seeds 2-4). Above it
  the gain spread peaks at 7.62-7.71% at 631 rad/s and the phase spread
  at 0.0413-0.0419 rad at 158 rad/s (`per_observable`). The WP3 target
  band is not stated yet (OD-3).
- **Why it ends there: mesh A's Lambda bias.** At 39.8 rad/s the phase
  spread is 0.0202 rad while the gain spread is 0.06% (npz
  `claim_phase_spread`, `claim_gain_spread`; doc-writer probe `d01`).
  - The scalars: A's `Lambda_c^op` is +7.01% above R1's (z 46.6, paired
    44.5); beta^op differs by -0.62% (z -0.68) and k by -1.3e-8
    (`cross_mesh.scalars`).
  - PK with each mesh's own parameters (replica-mean `pk_own_K`) has the
    ratio phase 0.0164 rad at 31.6 rad/s and 0.0200 at 39.8 rad/s, against
    the TFM's 0.0164 and 0.0202 (`d01`). Below 40 rad/s the TFM spread is
    the PK parameter difference to 2e-4 rad.
  - Of that, the Lambda term alone (R1's beta_f with A's
    `Lambda_c^op`) gives 0.0149 and 0.0183 rad (`d02`); the first-order
    form `(omega/beta)/(1 + (omega Lambda/beta)^2) dLambda` gives 0.0185
    at 39.8 rad/s and 0.0332 at 100 rad/s, with beta/Lambda = 140 /s on
    R1. The beta difference supplies the rest.
  - The R1-internal kernel and shape spreads (the table above) are below
    1e-3 at 31.6 rad/s.
- So the band is set by mesh A, the 8 x 8 x 4 exchange mesh. P7 (the R1
  time-binned kernel) removes R1's own 2-5% kernel ambiguity above
  100 rad/s, but it does not change mesh A's Lambda; the owner authorized
  it on 2026-10-04 with the band not expected to widen (card execution
  record).
- Unpaired z (births/nu): 0.65-0.83 below 10 rad/s, 5.8 at 10..1e2 and
  36.4 above; paired z 3.7-4.8 below 10 rad/s. The 8 cross-mesh field
  candidates (1e2..1e3 and 1e3..1e4, four observables) and the
  `Lambda_c` scalar candidate are registered (below).

*Replica statistics, pooled-vs-mean bias and jackknife* (primary;
`reporting.statistics`, npz `stats_*`). R = 5, dof 4, pooled shapes; the
replica mean is the point estimate. With pooled shapes the replica
covariance leaves out the shape noise, which the jackknife (leave-one-out
pooled shapes) carries (`shape_noise`).

| | A | R1 |
|---|---|---|
| largest rel se; gain sd; phase sd | 7.7e-3; 1.73e-2; 7.2e-3 rad | 8.3e-3; 1.84e-2; 6.0e-3 rad |
| bias flags `\|pooled - mean\| > se` | 16 of 732 points, from 2.0e3 rad/s up; max 1.52 se | 166 of 488, from 100 rad/s up (6, 86, and 88 in the closed bands 1e1..1e2, 1e2..1e3, and 1e3..1e4, which share their decade points); max 36.6 se |
| jackknife se / replica se (min, median, max) | 0.951, 1.000, 1.038 | 0.798, 0.997, 1.139 |
| max \|jackknife bias\| / se | 0.53 | 13.3 |

R1, births/nu, per band (`statistics.pooled_vs_mean_per_band`,
`jackknife_per_band`):

| band [rad/s] | 1e-2..1e-1 | 1e-1..1 | 1..10 | 10..1e2 | 1e2..1e3 | 1e3..1e4 |
|---|---|---|---|---|---|---|
| `\|pooled - mean\|` / se | 0.013 | 0.009 | 0.010 | 1.13 | 14.2 | 36.6 |
| `\|pooled - mean\|` / `\|mean\|` | 8.6e-5 | 6.0e-5 | 6.1e-5 | 6.0e-3 | 2.45e-2 | 3.48e-2 |
| `\|jackknife bias\|` / `\|mean\|` | 2.2e-5 | 1.5e-5 | 1.6e-5 | 4.7e-5 | 1.6e-3 | 1.15e-2 |

- These reproduce the P4 diagnostics (1.13, 14.2, and 36.6 se at 100,
  1e3 and 1e4 rad/s). The 10..1e2 value is the 100 rad/s point, which
  both closed bands share.
- On A the difference stays below 1.6e-4 of |mean| up to 100 rad/s and
  below 1.3e-3 above (the absorption detector; <= 9.2e-5 on births and
  production).
- The owner decided on 2026-10-04 (card execution record) to keep the
  preregistered replica mean as the point estimate, to report the pooled
  value beside it (`stats_K_pooled`), and to add `|pooled - mean|` to the
  uncertainty band above 100 rad/s. No claim changed.

*The uncertainty band* (`367b451`; `reporting.statistics.band`,
`tfm_exports._band`, line 488). Per point (omega, detector, mode), the
band is a disk about the replica mean with half-width

`2 se + |pooled - mean|` for omega > 100 rad/s, and `2 se` at and below,

with se the complex standard error of the replica mean,
`sqrt(trace(cov_mean))`. The systematic term is added linearly, because it
is a bias of the replica-mean estimator, not a random term. Configured by
`reporting.statistics.band: {k_stat: 2.0, pooled_bias_above_rad_s:
1.0e+2}` in both cases. The npz holds `stats_band_stat_half_width`,
`stats_band_sys_half_width`, `stats_band_half_width`,
`stats_band_rel_half_width` and the mask `stats_band_sys_applied`, which
covers the 20 omegas from 126 to 1e4 rad/s. No V6 gate, candidate or the
claim band uses it. Relative half-width per band (`band.per_band_max_over_observables`,
`band.per_observable_per_band_max`):

| band [rad/s] | 1e-2..1e-1 | 1e-1..1 | 1..10 | 10..1e2 | 1e2..1e3 | 1e3..1e4 |
|---|---|---|---|---|---|---|
| R1, max over observables: total (stat + sys) | 1.66% | 1.66% | 1.66% | 1.65% | 3.64% (1.50% + 2.48%) | 4.66% (1.21% + 3.91%) |
| R1, births/nu: total | 1.30% | 1.29% | 1.29% | 1.28% | 2.79% | 3.67% |
| R1, births/nu: sys / stat, max | 0 | 0 | 0 | 0 | 7.1 | 18.3 |
| A, max over observables: total | 1.54% | 1.55% | 1.55% | 1.54% | 1.28% | 0.95% |
| A, max over observables: sys | 0 | 0 | 0 | 0 | 0.041% | 0.125% |

The stat and sys maxima of a band can come from different observables (on
R1 the largest totals are the lower-half modes, the largest sys
production/src). On A the systematic term is at most 0.76 of the
statistical one (the absorption detector, 1e3..1e4 rad/s) and at most
0.015 on births and production.

*Static products* (`reporting.static_products`, npz `static_*`; per unit
steady birth rate, per replica):

- k: replica mean 0.995447, sd 4.79e-4, on both meshes (`sum M`:
  0.9954471); `k/sum M - 1` as under `identity_k`;
- births, fission source and production per bin: births in 26 (A) and
  627 (R1) bins; production-weighted relative replica sd 1.28% (A) and
  3.09% (R1). Production per bin is a local-power proxy: watts need
  kappa-Sigma_f, which the exports do not carry;
- delayed-born births per bin (total 6.464e-3 of the births), births per
  group and bin, and the precursor populations `C0_f = Y_f0/lambda_f`
  (total 7.135e-2 s per unit birth rate).

*Spatial kernels* (`reporting.spatial`, npz `spatial_*`): the per-bin
births response of the nu and src modes, with replica bands
(`tfm.field_stats`). On A (256 bins): largest rel se 2.8%, gain sd
6.3%, phase sd 7.8e-3 rad. On R1 (1000 bins): 16.7%, 41% and
0.18 rad. Gain and phase are undefined at 28060 (A) and 45506 (R1)
points, the bins without births.

**Discrepancy register** (`configs/tfm/registers/triga_p3.yaml`, sha256
`6c27b338…` since `502693c`, 21 entries; schema and reconciliation as in
P4). `502693c` revised the header's rule history and one note; the
entries and their matches are those of `c06aea7` (`c7c920f0…`).
A candidate is (comparison, observable `detector/mode`, band). The
comparisons are `<mesh>:pk_tfm_own`, `<mesh>:pk_ifp`, `<mesh>:pk_worth`
and `R1:cross_mesh_A`, plus the scalars beta, `Lambda_c` and k (band
`scalar`: `|d| > floor + 2 se`, unpaired). Every entry has a cause
hypothesis, an owner and the next discriminating experiment (WP5
acceptance). `require_registered: true` makes an unregistered candidate a
gate failure.

**The attribution rule** (register header). It was written after results,
after `p5-r4`, in `c06aea7` (REV-3a48918-01). The P5 review, round 3
(approve), verified it by an independent recomputation: all 72 field
candidates of `p5-r5` satisfy (a)-(c), with the worst residual 0.5001
of the floor
(`00runs/tmp/TASK-20261002-02/P5/verifier/3/indep/rule_check.json`).

A candidate has its own discrepancy D(omega) = theta - ref on the replica
means, and its floor `eps_abs + eps_rel |ref|` (`eps_abs` = 0 in both
cases). D is:

- K - PK_own for `pk_tfm_own`;
- K - PK_IFP for `pk_ifp`;
- K - PK_worth of the regional mode for `pk_worth`;
- K_A - K_R1 for `cross_mesh_A`.

D has an exact additive decomposition into pointwise complex components:

- KF, the element kernel form;
- DISP, the spread of the element mean times;
- U, the one-time-scale structure (on the regional modes, the higher
  spatial modes);
- LAMBDA and BETA, the Lambda and beta parts of PK_own - PK_IFP
  (`pk_ifp`) and of PK_A - PK_R1 (cross mesh);
- MESHREP, the mesh representation of the flight times (cross mesh).

A scalar candidate's component is its difference. The rule then requires:

- (a) every entry that registers a candidate carries a quantified
  component of that candidate's D, at the same comparison, observable and
  omega points. A configuration displacement, or a sub-cause inside a
  component, is not a component;
- (b) the residual R(omega) = D(omega) minus the sum of the registered
  components lies within the candidate's floor at every grid point of
  its band, `|R| <= eps_abs + eps_rel |ref|`;
- (c) the largest registered component, `max_band |X| / max_band |ref|`,
  is at least half of the candidate's size beyond its floor
  (`max_rel_absmax - eps_rel`; for scalars `|d|/|ref| - eps_rel`), so the
  dominant cause is named.

A known hypothesis that carries no component of any candidate, or that
these data cannot quantify, keeps the match `{comparison: none}`. It
registers nothing and is listed as unused, but its next experiment stays
on record.

**The rule's history.** The register written before the first run stated
no rule. Every rule was written after results; the register header
quotes each replaced rule verbatim with the reason for its replacement
(since `502693c`, REV-c06aea7-01, the header says so in these terms):

| register (runs) | written | rule |
|---|---|---|
| `f7b15657…` (`p5-r1`) | before any run | none stated |
| `3c170eeb…` (`p5-r2`, `p5-r3`) | after `p5-r1` (`dccc277`) | single cause: "an entry registers a candidate only where the hypothesis' quantified effect on that comparison can reach the candidate's size (beyond its floor)" |
| `6778fd39…` (`p5-r4`) | after `p5-r3` (`3a48918`, REV-dccc277-01) | summed effects: (a) the effect is quantified, as a displacement in the candidates' metric or a closed-loop estimate; (b) the registering effects, summed linearly as band maxima, reach the size beyond the floor; (c) the largest is at least half of it |
| `c7c920f0…` (`p5-r5`) | after `p5-r4` (`c06aea7`, REV-3a48918-01) | component and residual (above) |
| `6c27b338…` (`p5-r6/A`) | `502693c` (REV-c06aea7-01) | the same rule; the header's history and one note revised, the matches unchanged |

- **`p5-r3` to `p5-r4`.** The single-cause rule had been applied when
  narrowing four entries after `p5-r1`, but not to the entries kept or
  added. It also cannot register a candidate that two quantified causes
  explain together: on R1 at 1e1..1e2 rad/s, dispersion 0.95% plus
  kernel form 0.24% against 0.99% beyond the floor.
- **`p5-r4` to `p5-r5`.** The summed (b) took band maxima of magnitudes
  that need not be parts of the candidate's discrepancy, nor taken at the
  same omega. On R1 it was met with `r1-pooled-shapes`, a displacement of
  K under a shape-source change, while the R1 element kernel form, a true
  component (0.24%, 0.44%, and 2.54% on births/nu), stayed
  unregistered. Pointwise, 16-27% of each R1 candidate beyond the floor
  was then unexplained (verifier, round 2), and without the kernel form
  the R1 residual was above the floor by a factor of 1.4-39 (the kernel-form entries' notes).

**Applied to every `p5-r5` candidate** by the implementer's
`p5-r5/evidence/attribution/attribution_table.py`
(`attribution_table.json`), and again, row for row identically, by the
committed `tools/tfm_c_attribution.py table`
(`00runs/tfm_c/2026-10-05/attribution-p5-r5/attribution_table.json`;
below, "From `p5-r5` to `p5-r6`"):

- all 74 candidates satisfy (a)-(c) (`all_ok` true, `n_ok` 74 of 74);
- the decomposition is exact to 2.1e-16 (`decomposition_exactness_max_rel`);
- the probe's PK forms equal the runs' (`pk_form_checks` 0).

The table below has one row per group (comparison and band), with the
number of its candidates. The fourth and fifth columns describe the
group's largest candidate: its size beyond the floor and its registered
entries with their effects. The last two are maxima over all the group's
candidates: the pointwise residual over the floor, and each unregistered
component (doc-writer probes `d11`, `d12`).
On the largest candidates themselves the residual is 0.23-0.32 of the
floor and U 0.04-0.06% on the `pk_tfm_own` and `pk_ifp` rows, and the
cross-mesh values equal the group maxima to the digits shown (`d12`).

| case | comparison, band | candidates | largest: size beyond floor | largest: registered entries (component), effect | group: max \|R\| / floor | group: largest unregistered |
|---|---|---|---|---|---|---|
| A (33) | `A:pk_tfm_own` 1e1..1e2 | 4 | 0.76% | `kernel-form-pk-mid` (KF) 0.81%; `element-mean-time-dispersion` (DISP) 0.12% | 0.36 | U 0.07% |
| | `A:pk_tfm_own` 1e2..1e3 | 4 | 2.51% | `kernel-form-high-omega` (KF) 2.41%; `element-mean-time-dispersion` (DISP) 0.31% | 0.36 | U 0.07% |
| | `A:pk_tfm_own` 1e3..1e4 | 4 | 15.1% | `kernel-form-high-omega` (KF) 13.6%; `element-mean-time-dispersion` (DISP) 1.68% | 0.36 | U 0.07% |
| | `A:pk_ifp` 1e2..1e3 | 4 | 4.98% | `A-lambda-bias-ifp` (LAMBDA) 4.89%; `kernel-form-pk-ifp` (KF) 2.33%; `beta-tfm-vs-ifp-high` (BETA) 0.64%; `element-mean-time-dispersion` (DISP) 0.30% | 0.35 | U 0.07% |
| | `A:pk_ifp` 1e3..1e4 | 4 | 11.9% | `kernel-form-pk-ifp` (KF) 12.6%; `A-lambda-bias-ifp` (LAMBDA) 7.63%; `element-mean-time-dispersion` (DISP) 1.55%; `beta-tfm-vs-ifp-high` (BETA) 0.09% | 0.33 | U 0.07% |
| | `A:pk_ifp` scalar `Lambda_c` | 1 | 8.12% | `A-lambda-bias-ifp-scalar` (LAMBDA) 8.32% | 0 | - |
| | `A:pk_worth` 1e1..1e2 | 4 | 0.76% | `kernel-form-regional` (KF) 0.80%; `element-mean-time-dispersion` (DISP) 0.12%; `regional-higher-modes` (U) 0.12% | 0 | - |
| | `A:pk_worth` 1e2..1e3 | 4 | 2.63% | `kernel-form-regional` (KF) 2.41%; `regional-higher-modes` (U) 0.28%; `element-mean-time-dispersion` (DISP) 0.25% | 0 | - |
| | `A:pk_worth` 1e3..1e4 | 4 | 15.9% | `kernel-form-regional` (KF) 13.6%; `element-mean-time-dispersion` (DISP) 1.34%; `regional-higher-modes` (U) 1.12% | 0 | - |
| R1 (41) | `R1:pk_tfm_own` 1e1..1e2 | 4 | 0.99% | `element-mean-time-dispersion` (DISP) 0.95%; `kernel-form-pk-mid` (KF) 0.24% | 0.50 | U 0.10% |
| | `R1:pk_tfm_own` 1e2..1e3 | 4 | 2.58% | `element-mean-time-dispersion` (DISP) 2.38%; `kernel-form-high-omega` (KF) 0.45% | 0.48 | U 0.10% |
| | `R1:pk_tfm_own` 1e3..1e4 | 4 | 12.6% | `element-mean-time-dispersion` (DISP) 10.3%; `kernel-form-high-omega` (KF) 2.56% | 0.44 | U 0.09% |
| | `R1:pk_ifp` 1e2..1e3 | 4 | 2.70% | `element-mean-time-dispersion` (DISP) 2.35%; `beta-tfm-vs-ifp-high` (BETA) 1.16%; `r1-lambda-vs-ifp` (LAMBDA) 0.74%; `kernel-form-pk-ifp` (KF) 0.44% | 0.48 | U 0.10% |
| | `R1:pk_ifp` 1e3..1e4 | 4 | 11.8% | `element-mean-time-dispersion` (DISP) 10.2%; `kernel-form-pk-ifp` (KF) 2.53%; `r1-lambda-vs-ifp` (LAMBDA) 1.21%; `beta-tfm-vs-ifp-high` (BETA) 0.19% | 0.43 | U 0.09% |
| | `R1:pk_worth` 1e1..1e2 | 4 | 0.97% | `element-mean-time-dispersion` (DISP) 0.91%; `kernel-form-regional` (KF) 0.24%; `regional-higher-modes` (U) 0.20% | 0 | - |
| | `R1:pk_worth` 1e2..1e3 | 4 | 2.66% | `element-mean-time-dispersion` (DISP) 2.39%; `kernel-form-regional` (KF) 0.45%; `regional-higher-modes` (U) 0.16% | 0 | - |
| | `R1:pk_worth` 1e3..1e4 | 4 | 13.1% | `element-mean-time-dispersion` (DISP) 10.4%; `kernel-form-regional` (KF) 2.61%; `regional-higher-modes` (U) 0.42% | 0 | - |
| | `R1:cross_mesh_A` 1e2..1e3 | 4 | 2.56% | `A-lambda-bias-cross-mesh` (LAMBDA) 4.19%; `mesh-representation-of-flight-times` (MESHREP) 0.57% | 0.24 | BETA 0.49% |
| | `R1:cross_mesh_A` 1e3..1e4 | 4 | 5.13% | `A-lambda-bias-cross-mesh` (LAMBDA) 6.05%; `mesh-representation-of-flight-times` (MESHREP) 2.37% | 0.04 | BETA 0.07% |
| | `R1:cross_mesh_A` scalar `Lambda_c` | 1 | 5.01% | `A-lambda-bias-cross-mesh-scalar` (LAMBDA) 7.01% | 0 | - |

- On the `pk_tfm_own` and `pk_ifp` candidates the residual is the
  unregistered one-time-scale structure U (at most 0.10%). It is at
  most 0.50 of the floor at every point: 0.5001 on R1 `pk_tfm_own`
  births/nu at 1e1..1e2, and at most 0.36 on A.
- On `pk_worth`, where `regional-higher-modes` registers U, and on the
  scalars, every component is registered and the residual is 0.
- On the cross-mesh candidates the A-R1 beta difference (BETA, 0.49% at
  1e2..1e3 and 0.07% at 1e3..1e4) carries no entry. The residual it
  leaves is at most 0.24 of the 2% floor.

Unused entries in `p5-r5` (`reporting.register.unused_entries`):

- in both cases:
  - `beta-tfm-vs-ifp`, `beta-tfm-vs-ifp-mid` and `beta-tfm-vs-ifp-scalar`,
    because no candidate falls in their bands. The beta scalar passes
    against IFP (+0.80% with z 0.52 on A, +1.42% with z 0.92 on R1),
    and the PK(IFP) fields below 10 rad/s stay within the statistic;
  - the five entries with `{comparison: none}`:
    `eigen-vs-fixed-source-moments`, `binning-shape`,
    `born-type-independence`, `r1-family-summed-delayed-kernel` and
    `r1-pooled-shapes`;
- A also: the two cross-mesh entries, `r1-lambda-vs-ifp` and
  `mesh-representation-of-flight-times`, which match R1 comparisons only;
- R1 also: `A-lambda-bias-ifp` and its scalar entry.

**From `p5-r1` to `p5-r2`.** The register was first written from the
card's known hypotheses, before any P5 run (13 entries, sha256
`f7b15657…`). With it `p5-r1` exited 1, and the register gate was the
only failure:

- 12 candidates on A and 8 on R1 were unregistered: `<mesh>:pk_tfm_own`
  and `<mesh>:pk_worth` in 1e1..1e2 on both meshes, and `A:pk_worth` in
  1e2..1e3;
- the pre-run kernel-form entry started at 1e2 rad/s.

The post-run register (`3c170eeb…`, 17 entries) records each change in
the entry's `notes`, with its pre-run match and the evidence. Its header
states the single-cause rule of the history table above. The changes:

- Added (4):
  - `kernel-form-pk-mid` (then `*:pk_tfm_own`, 1e1..1e2): on A seed 1,
    births/nu, exponential kernels stay within 7.2e-4 and 6.4e-4 of their
    own PK at 31.6 and 100 rad/s, while `two_moment` reaches 1.01e-2 and
    `binned_moment` 1.07e-2 at 100 rad/s;
  - `kernel-form-pk-ifp` (then `*:pk_ifp`, 1e1..1e4): the IFP-parameter PK
    has the same one-pole form;
  - `kernel-form-regional` (then `*:pk_worth`, 1e1..1e4): with exponential
    kernels the regional modes are 0.08-0.26% off their worth-weighted
    PK from 31.6 to 100 rad/s; with `two_moment` 0.15-1.1% there and
    4.8-5.2% at 316 rad/s;
  - `regional-higher-modes` (`*:pk_worth`, 1e0..1e4): the axial-half
    figures above, with exponential kernels, so no kernel form.
- Narrowed to `{comparison: none}` (4), each with its bound:
  - `eigen-vs-fixed-source-moments` (was `R1:cross_mesh_A`, 1e0..1e4):
    at most 5.05e-3 of K, below the 2% cross-mesh floor;
  - `binning-shape` (was `R1:cross_mesh_A`, 1e3..1e4): the
    tilt-vs-shift spread, at most 6.0e-3;
  - `born-type-independence` (was `*:pk_*`, 1e3..1e4) and
    `r1-family-summed-delayed-kernel` (was `R1:*`, 1e3..1e4): with
    open-loop bounds, which `3a48918` replaced by closed-loop ones
    (below).
- Unchanged: the two mesh-A Lambda-bias pairs (IFP and cross mesh), the
  three beta entries, `kernel-form-high-omega` and `r1-pooled-shapes`.

**From `p5-r3` to `p5-r4`** (`3a48918`, REV-dccc277-01/-02; register
`6778fd39…`, 21 entries). Every change is recorded in the entry's
`notes`, with its pre-change match and the evidence in
`p5-r4/evidence/attribution/`.

- **The rule**: the summed-effects rule of the history table above.
- **Kernel-form entries restricted to mesh A** (reverted in `c06aea7`,
  below). Their effect, the element-kernel-form part
  `(K - PK) - (K_exp - PK_exp)`, was quoted as 0.81%, 2.4% and 13.5%
  on A (1e1..1e2, 1e2..1e3, 1e3..1e4 rad/s), the dominant part there, and
  as 0.24%, 0.45%, and 2.4% on R1, which the other R1 entries did not
  need under that rule. The `p5-r4` probe divided these terms by the
  comparator's own |K|; in the candidates' metric the R1 value at
  1e3..1e4 is 2.54-2.56% (REV-3a48918-02). The matches then:
  - `kernel-form-pk-mid`: `A:pk_tfm_own` 1e1..1e2;
  - `kernel-form-high-omega`: `A:pk_tfm_own` 1e2..1e4;
  - `kernel-form-pk-ifp`: `A:pk_ifp` 1e1..1e4;
  - `kernel-form-regional`: `A:pk_worth` 1e1..1e4.
- **`r1-pooled-shapes` extended to 1e1..1e2** (parked in `c06aea7`,
  below). Its effect is the larger of own against pooled shapes and the
  pooled matrix against the replica mean, as a displacement of K: 0.49%,
  0.92% and 2.66% on the largest `R1:pk_tfm_own` candidates of
  `p5-r4`.
- **Added (4)**, each with its quantified effect and next discriminating
  experiment:
  - `element-mean-time-dispersion` (`*:pk_*`, 1e1..1e4), the dominant R1
    term (the decomposition under "TFM against PK" above). The TFM's
    flight time is spread over the mesh elements, while the matched PK
    forms carry one generation time. R1 resolves that spread across its
    elements; A keeps most of it inside them, where it shows as kernel
    form. Part of the R1 spread is the noise of sparse element means.
    Next experiments:
    - more replicas (R = 10) or the pooled moments, which shrink the
      noise part: the pooled-moment exponential operator departs by
      0.67%, 1.64%, and 7.4%, against 0.98%, 2.4%, and 10.3% per
      replica (`c06aea7` corrected the entry's 0.68%, the pooled-matrix
      operator's value);
    - P7's time-binned R1 kernel from a 2e7-history fixed-source run,
      whose element means carry far less noise;
    - a modal decomposition of `K_hat(i omega)` on R1, or the P6b V8 slab
      series with element-resolved flight times, for the physical
      remainder.
  - `r1-lambda-vs-ifp` (`R1:pk_ifp`, 1e2..1e4). R1 `Lambda_c^op` is
    +1.2% above `Lambda_c,IFP` (z 1.98 unpaired, 2.2 paired); through
    the PK forms that is 0.74% (1e2..1e3) and 1.2% (1e3..1e4). Next:
    R = 10 replicas (about 3 sigma); P6b V7.
  - `beta-tfm-vs-ifp-high` (`*:pk_ifp`, 1e2..1e3; extended to 1e3..1e4
    in `c06aea7`). The beta difference still moves PK(IFP) near the
    prompt break frequency: 1.1% (R1) and 0.61% (A). Next: P6b V7; a
    continuous-energy IFP run with R = 10.
  - `mesh-representation-of-flight-times` (`R1:cross_mesh_A`, 1e2..1e4).
    A holds the flight-time spread inside its element kernels, R1 as the
    dispersion of its element means. Beyond the uniform-mean residuals
    `(K_A - PK_A) - (K_R1 - PK_R1)` is 0.57% and 2.37% of the R1
    reference on the largest candidates, beside the A Lambda bias (4.19%
    and 6.04%). Next: P7, which
    puts the within-element shape on R1 too; a mesh-refinement trend
    A -> R1.
- **Requantified** in the candidates' metric (still `{comparison: none}`):
  - `eigen-vs-fixed-source-moments`: it acts through the `Lambda_c^op`
    shift of the A primary, part of the A Lambda bias. On the cross-mesh
    comparison it is 0.34% (1e2..1e3) and 0.47% (1e3..1e4); on A
    against PK(IFP) 0.33% and 0.50%; on A against its own PK 0.0075%,
    0.019% and 0.11%. It registers no candidate, so that the A Lambda
    bias is not counted twice.
  - `binning-shape`: 0.018%, 0.050% and 0.26% on A against its own PK,
    and at most 0.23% on A against R1.
- **Closed-loop bounds** (REV-dccc277-02), replacing the open-loop ones;
  the narrowing did not depend on the open-loop numbers:
  - `born-type-independence`. A born-type error shifts the generation
    time by delta = (delayed-born birth share 0.646%) x (importance
    ratio 1.103) x (prompt-born minus share-weighted delayed-born mean
    absorption time, 2.18e-5 s) = 1.55e-7 s. The born-type absorption
    times stand in for the production flight times. Through the PK forms
    delta moves K by 0.14%, 0.18%, and 0.30% on R1 (0.14%, 0.18% and
    0.28% on A) in 1e1..1e2, 1e2..1e3, and 1e3..1e4 rad/s
    (`born_type_closed_loop.json`). The open-loop bound's 6e-5 s, as
    delta = 0.0065 x 1.08 x 6e-5 s = 4.2e-7 s, gives 0.39%, 0.50% and
    0.81% on R1 (0.37%, 0.48%, and 0.75% on A). Before, the bound read
    "about 0.65% x omega dt, 4e-4 at 1e3 rad/s and 4e-3 at 1e4 rad/s",
    which is open loop; the verifier's closed-loop value is about 0.7%
    from 300 rad/s up. The effect acts on the absolute comparisons
    (`pk_ifp`) only: the TFM-own PK follows `Lambda_c^op`, so the
    TFM-against-own-PK departure is insensitive to it to first order. It
    acts alike on A and R1, and it stays below every candidate's size
    beyond the floor (0.39% against 0.91-0.99% on R1 at 1e1..1e2).
  - `r1-family-summed-delayed-kernel`. Measured closed loop: removing the
    delayed flight kernel entirely (`delayed_kernel: instantaneous`, the
    R1 primary otherwise unchanged) moves the R1 K by at most 2.3e-5 of
    itself (`attribution_R1.json`,
    `r1_delayed_kernel_removed_closed_loop`). The delayed production
    responds through `H_f(s) = lambda_f/(lambda_f + s)`, which suppresses
    its flight-time structure wherever that structure matters. The open-loop note said
    "below about 5e-3 at 1e4 rad/s".
- `p5-r4` exits 0 on both cases, with 33 and 41 candidates, all
  registered.

**From `p5-r4` to `p5-r5`** (`c06aea7`, REV-3a48918-01/-02; register
`c7c920f0…`, 21 entries). Each change is recorded in the entry's `notes`
with its pre-change match; the evidence is in
`p5-r5/evidence/attribution/`.

- **The rule**: the component-and-residual rule above.
- **The kernel form registered on R1.** The four kernel-form entries match
  both meshes again:
  - `kernel-form-pk-mid`: `*:pk_tfm_own`, 1e1..1e2;
  - `kernel-form-high-omega`: `*:pk_tfm_own`, 1e2..1e4;
  - `kernel-form-pk-ifp`: `*:pk_ifp`, 1e1..1e4;
  - `kernel-form-regional`: `*:pk_worth`, 1e1..1e4.

  KF is a component of every PK-type candidate on both meshes: 0.24%,
  0.44% and 2.54% on R1 and 0.81%, 2.39%, and 13.5% on A (births/nu);
  up to 0.24%, 0.45%, and 2.56% and 0.81%, 2.41%, and 13.6% over the
  four PK observables. The notes also correct the `p5-r4` probe metric
  (REV-3a48918-02).
- **`r1-pooled-shapes` parked** as `{comparison: none}`. Own-against-pooled
  shapes and the pooled-matrix estimate against the replica mean are
  displacements of K under a configuration change (0.49%, 0.91% and
  2.6%), not parts of K - PK. Under the previous rule they stood in for
  the R1 kernel form. The shape-source spread stays reported under
  `reporting.systematics` (`shape_source`), and `|pooled - mean|` enters
  the uncertainty band above 100 rad/s (owner decision 2026-10-04).
- **`beta-tfm-vs-ifp-high` extended to 1e3..1e4.** Its BETA component,
  `mean_r [PK(beta_op,r, Lambda_c,r) - PK(beta_IFP,r, Lambda_c,r)]`, is
  0.19% (R1) and 0.095% (A) of PK(IFP) at 1e3..1e4. Left unregistered,
  it took the R1 production/src residual at 1e3..1e4 to a factor of 1.009 above the floor.
- **Numbers corrected** in the `element-mean-time-dispersion` notes: the
  kernel-form part is 0.24%, 0.44%, and 2.54% on R1 and 0.81%, 2.39%
  and 13.5% on A (births/nu). The dispersion is unchanged to rounding:
  0.95%, 2.36%, and 10.3% (R1), 0.12%, 0.30%, and 1.67% (A). The
  pooled-moment exponential operator reads 0.67%.
- `p5-r5` exits 0 on both cases, with 33 and 41 candidates, all
  registered.

**From `p5-r5` to `p5-r6`** (`502693c`, REV-c06aea7-01/-02; register
`6c27b338…`, 21 entries, the matches of `c06aea7`).

- **The attribution evidence from committed code** (REV-c06aea7-02).
  Until `502693c` the decomposition, the attribution table and the
  closed-loop born-type bound came from the implementer's scripts in the
  gitignored `p5-r4/evidence/attribution/` and
  `p5-r5/evidence/attribution/`. The standalone tool
  `tools/tfm_c_attribution.py` now derives them. It runs no transport and
  imports no `openmc`; it builds its operators with the `msrnoise.tfm`
  API, which never imports it. Its subcommands:
  - `decompose --case CASE --run RUN --out-dir OUT` (one case run): it
    rebuilds, from the case's pinned exports, the decomposition operators
    of the TFM-against-PK departure and writes their replica means
    (`attribution_arrays_<mesh>.npz`) and a summary in the candidates'
    metric (`attribution_<mesh>.json`). The operators are the exponential
    element kernels, one common mean time per replica, exponential
    kernels on the pooled moments, the pooled-matrix exponential operator
    and, on R1, the primary without its delayed flight kernel;
  - `table --run-root ROOT --arrays DIR --register REGISTER --out-dir OUT`
    (both runs, `ROOT/A` and `ROOT/R1`, the decompose outputs of both
    meshes in `DIR`, and a register): the exact additive decomposition of
    every candidate's own discrepancy and the register rule's verdict on
    each (`attribution_table.json`);
  - `born-type --case-a CASE_A --run-root ROOT --out-dir OUT`: the
    closed-loop born-type estimate and bound through the matched PK forms
    (`born_type_closed_loop.json`).

  The tool verifies its inputs: the exports by their npz pins, the run's
  `physics_sha256` against the case's (the register pin may differ), and
  the register by its file sha256, which it records beside the run's own
  pin. Every output records the tool and the code (sha256, git HEAD and
  dirtiness), the inputs' sha256, the host and the thread environment;
  each subcommand writes its manifest (`decompose_<mesh>_manifest.json`,
  `table_manifest.json`, `born_type_manifest.json`) last. Outputs are
  append-only: a directory that already holds a subcommand's outputs is
  refused. Exit codes: 0 done, 1 (`table`) some candidate fails the rule,
  2 any invalid execution, usage errors included. Bitwise
  reproducibility holds at a fixed BLAS thread count (the TRIGA runs use
  12):

  ```bash
  export OMP_NUM_THREADS=12 OPENBLAS_NUM_THREADS=12 MKL_NUM_THREADS=12
  ROOT=00runs/tfm_c/2026-10-04/p5-r5 OUT=00runs/tfm_c/<date>/<fresh>
  .venv/bin/python tools/tfm_c_attribution.py decompose --case configs/tfm/triga_p3_A.yaml --run $ROOT/A --out-dir $OUT
  .venv/bin/python tools/tfm_c_attribution.py decompose --case configs/tfm/triga_p3_R1.yaml --run $ROOT/R1 --out-dir $OUT
  .venv/bin/python tools/tfm_c_attribution.py table --run-root $ROOT --arrays $OUT --register configs/tfm/registers/triga_p3.yaml --out-dir $OUT
  .venv/bin/python tools/tfm_c_attribution.py born-type --case-a configs/tfm/triga_p3_A.yaml --run-root $ROOT --out-dir $OUT
  ```

- **The reproduction** (`00runs/tfm_c/2026-10-05/attribution-p5-r5/`,
  compared with `p5-r5/evidence/attribution/` in
  `compare_vs_p5_r5_evidence.json`). The implementer ran these four
  commands on the `p5-r5` runs, with the cases and the register of
  `502693c`, at `2358203` with these files and the tool not yet
  committed (the manifests' `code.repo`; the tool's sha256 `51a43bfc…`
  equals the commit's):
  - arrays: all 17 (A) and 19 (R1) keys are bitwise equal, and none is
    added;
  - table: 74 of 74 candidates pass, the same candidates, and every row
    is identical in every field, under the register `6c27b338…` (the
    `p5-r5` evidence used `c7c920f0…`, the runs' pin; the table records
    both, with `register_matches_the_runs_pin` false);
  - born-type: the bound (4.212e-7 s) is identical. For the estimate the
    tool takes the delayed-born birth share from the exports, 0.0064638,
    where the `p5-r5` evidence used the rounded 0.00646. delta becomes
    1.5516e-7 s against 1.5507e-7 s (+0.059%), and the PK-form effects
    move by 0.058-0.059% of themselves: 0.142%, 0.184%, and 0.299% on R1
    (0.136%, 0.178%, and 0.279% on A) in 1e1..1e2, 1e2..1e3 and
    1e3..1e4 rad/s. At the precision quoted above they are unchanged;
  - `decompose` took 26.5 s (A) and 296.3 s (R1)
    (`attribution_<mesh>.json`, `wall_s`).
- **The register header** (REV-c06aea7-01). It now says that the
  register written before the first run stated no rule and that every
  rule was written after results, and it names the replaced rules (the
  single-cause rule after `p5-r1`, the summed-effects rule after
  `p5-r3`). One figure of the `eigen-vs-fixed-source-moments` note is
  corrected, 0.33% to 0.34% (its cross-mesh value at 1e2..1e3,
  "Requantified" above). The entries and their matches are unchanged.
- **`p5-r6/A`**: case A rerun with the new pin: exit 0, 75.4 s,
  745 MiB, and its arrays bitwise equal to those of `p5-r5/A` (above,
  "Runs"). The R1 case changes only its register pin and was not rerun.

The attribution rule, the entry changes and the attribution numbers are
post-results choices, which the verifier accepts or rejects. The numbers
in the notes come from:

- the runs `p5-r1`, `p5-r4` and `p5-r5`;
- the two probes in `p5-r2/evidence/probes/`;
- the attribution evidence in `p5-r4/evidence/attribution/` and
  `p5-r5/evidence/attribution/`, the latter reproduced from committed
  code in `00runs/tfm_c/2026-10-05/attribution-p5-r5/`.

`p5-r2` reproduces `p5-r1` bitwise, `p5-r4` and `p5-r5` reproduce
`p5-r3`'s arrays bitwise, and `p5-r6/A` reproduces `p5-r5/A`'s.

**Labels and records.** The manifests carry `applicability:
solid_fuel_workflow_verification` at the top level, in `reporting` and in
every operator record, and the npz carries it as the array
`applicability`. They also record the born-type independence assumption
(`born_type_independence_assumption`), the thread environment (12 for
`OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and `MKL_NUM_THREADS`; `match`
true), the wall time and the peak RSS, and, per replica operator, both
parameter conventions with their difference
(`parameters.<label>[].parameters`) and the V6 rows
(`reporting.identity.<label>.<replica>`).

**Corrections to the TFM-B P2 kernel-form reading.** The card asks P5 to
correct two statements of "TFM-B P2 status" (Time-matrix check (i) and
open item 4) and of orientation section 10.5. Both statements are left in
place as the record of the P2 analysis, with a pointer here.

- **The open-loop ranking at 1e4 rad/s does not hold in band.** P2
  compared open-loop transfer functions, global and per element, with the
  binned one over 0.1-1e4 rad/s. Its largest errors, at 1e4 rad/s, ranked
  the exponential kernel above the moment-matched gamma kernel (14.2%
  against 22.6% globally). In the
  closed loop, which amplifies a kernel error by about `1/|1 - mu(i omega)|`
  (about 110 at 100 rad/s, card cross-check 2), the ranking reverses:
  - the card's cross-check 3 (uniform-nu births, mean of seeds 1-5,
    against the time-shifted binned kernel): `two_moment` 3.8e-4 at
    100 rad/s and 1.35e-2 at 1e3 rad/s, gamma everywhere 4.6e-4 and
    3.6e-2, exponential 1.05e-2 and 0.128;
  - P5 on all observables of the A case (table above): `two_moment`
    3.4e-3 at 100 rad/s and 7.9e-3 at 1e3 rad/s against the
    `binned_moment` primary, exponential 1.06e-2 and 0.124; `two_moment`
    is closer at all 61 grid points.
  The exponential kernel stays a diagnostic.
- **The raw uniform-in-bin binned kernel is not a reference.** It puts a
  uniform density in each of its 71 time bins, which overstates the
  element mean times by +0.889% (production-weighted, P2a) and M2 by
  +2.7% (card cross-check 2). Against the M1-matched `binned_moment`
  kernel of the same run it is 6.8e-4 off at 10 rad/s, 5.3e-3 at
  100 rad/s and 7.6e-3 at 1e3 rad/s (P5, A), and on the manufactured V5
  slab 5.1e-3 off the exact kernel at 10 rad/s, where `binned_moment` is
  2.3e-5 off (P3). The mesh-A kernel of reference is therefore
  `binned_moment>two_moment` (M1 tilt), with these limits:
  - its in-bin shape is not known: the tilt-vs-shift spread (2.3e-4 at
    100 rad/s, 2.5e-3 at 1e3, 6.0e-3 at 1e4) is its binning-shape
    systematic, and M2 is not matched (backlog);
  - it comes from one fixed-source run of another build, without
    replicas, so its statistical error is not in sigma; the
    eigenvalue-vs-fixed-source mismatch (4.2e-4 at 10 rad/s, 3.3e-3 at
    100) is reported;
  - the V6 kernel check holds it to `two_moment` from the same run's
    moments within 3.2e-6 (omega <= 10 rad/s) and 1.6e-4 (omega <=
    100 rad/s), so in band the binned shape adds little beyond M0..M2.

**Evidence.**

- Runs of record: `p5-r5/{A,R1}` (`manifest.json`, `tfm_kernel.npz`,
  `resolved_config.json`) with `p5-r5/evidence/` (`run_p5.sh`,
  `commands.log`, `{A,R1}.log`, `sha256sums.txt`, `code/`,
  `compare_r4_vs_r5.json`, `compare_runs.py`, the implementer's
  `summarize_p5.py` with its `summary.json`, and `attribution/`: the
  attribution probe with the corrected metric, the attribution table
  under the component-and-residual rule, `attribution_{A,R1}.json`,
  their arrays and `born_type_closed_loop.json`).
- The attribution evidence from committed code:
  `00runs/tfm_c/2026-10-05/attribution-p5-r5/` (the outputs of
  `tools/tfm_c_attribution.py` on the `p5-r5` runs, their four manifests
  and `compare_vs_p5_r5_evidence.json`).
- The rerun with the `502693c` register pin: `p5-r6/A`, with
  `p5-r6/evidence/` (as for `p5-r5`, and `compare_r5_vs_r6_A.json`).
- History: `p5-r4` (the runs of record at `3a48918`, with
  `compare_r3_vs_r4.json` and the first attribution evidence), `p5-r3`
  (until `3a48918`, with `compare_r2_vs_r3.json`), `p5-r2` (the probes in
  `evidence/probes/`) and `p5-r1`.
- The doc writer's probes read these artifacts only, with 4 OpenBLAS
  threads (`00runs/tmp/TASK-20261002-02/P5/doc-writer/1/`):
  - `d01`: the claim-band edge and the PK parameter ratio;
  - `d02`: the Lambda term;
  - `d03`: the per-omega systematic spreads;
  - `d04`: the PK band tables;
  - `d05`: `p5-r1` against `p5-r2`;
  - `d06`: the snippet above;
  - `d07`: the assembled complex step on `p5-r4`;
  - `d08`: the kernel-check and eigenvalue-vs-fixed-source spreads with
    their stated references;
  - `d09`: the case hashes with omitted and written-out defaults;
  - `d10`: the `p5-r4` attribution table summary;
  - `d11`: the `p5-r5` attribution table summary (components, residuals);
  - `d12`: the same table's largest-candidate and group-maximum
    residuals, read from the committed tool's reproduction and checked
    row for row against the `p5-r5` evidence.

  The gate values were read from the manifests directly (`gates.py`,
  `gates3.py`, `d07`).
- Not re-run by the doc writer: the cases themselves (the verifier reruns
  them in a fresh directory), the attribution tool's subcommands (only
  its `--help`, a usage error and an append-only refusal, exits 0, 2 and
  2) and the test suite.

**Remaining.**

- P6b, the V7/V8 gates: done 2026-10-05 ("P6b" below).
- P7 (authorized 2026-10-04, on `tnas`, the P2 time edges kept): the R1
  time-binned kernel from the union of the five P3 banks; then the R1
  case is rerun with `binned_moment>two_moment`, and the claim band and
  the register are updated. P7 stopped on 2026-10-06, and P7b/P7c
  supersede it ("P7" below).
- P8 (owner 2026-10-04): WP5 comparability, RAPID-comparable scalars and a
  RAPID-slow diagnostic kernel, reported beside ours (the notation map is
  orientation section 12.8).
- Queued after TFM-C (owner 2026-10-04): a card for a deterministic
  flowing-fuel manufactured TFM, with TFM neutron kernels and the FV
  advection/decay/return precursor operator, gated against
  `flowing.solve_coupled`.

### P6b: the V7/V8 gates on the P6a multigroup runs (commits `53b2669`, `3f9537f`)

P6b scores the preregistered V7 and V8 gates of the card (P6) on the P6a
exports `00runs/tfm_c_mg/2026-10-03/p6a-r1/{v7,v8}`. It runs no transport.
V7 has three gates. V8 has three gates and one identity: its FV
comparison telescopes to its series gate, so it is recorded as an
identity of that gate, with no verdict of its own (owner decision
2026-10-06, REV-1c8c250-01; below). **Every V7 and V8 gate passes, and
the identity holds.** The agreement verifies the TFM-C solver
chain and the transport-vs-diffusion modeling against an independent
OpenMC multigroup transport case. It says nothing about nuclear data: the
MG library is derived from `msr_1g_baseline` (manifest `applicability`).

The commit is `53b2669` on branch `tfm-c` (parent `ad3c8ef`, the P5
merge):

- `tools/tfm_c.py`: the subcommand `mg-gates` (`mg_gates`, line 1975). V7
  is `_v7` (line 1610). V8 is `_v8` (line 1804), with the element moments
  in `_moment_sets` (line 1750). The fixed-source report is `_fs_report`
  (line 1547). The constants (lines 1411-1491) were fixed before the first
  scoring run, and every output records them: `preregistered`,
  `owner_decisions` (`OWNER_DECISIONS`, line 1437) and
  `implementer_choices` (`IMPLEMENTER_CHOICES`, line 1448).
- `src/msrnoise/tfm/compare.py`: the Holm-Sidak step-down (`holm_sidak`,
  line 380; `_holm_sidak_t2`, line 416; `_step_down`, line 641) and
  `hotelling_band(..., procedure='holm_sidak')` (line 682; `PROCEDURES`,
  line 147). The default `procedure='sidak'` leaves every earlier record
  unchanged: `_family_record` (line 600) adds the procedure key and text
  only for the step-down.
- `src/msrnoise/tfm/manufactured.py`: `SlabSeriesTFM` (line 494), the TFM
  of the homogeneous one-speed reflecting slab, built from the P6a series
  in `msrnoise.analytical` (transport or diffusion).
- `src/msrnoise/tfm/uncertainty.py`: `ReplicaPool` (line 381), the
  replica pool of `replica_kernels`, made public (REV-502693c-01). `_Pool`
  stays an alias (line 487). `tools/tfm_c_attribution.py` now imports
  `ReplicaPool` (line 182).
- `src/msrnoise/tfm/__init__.py`: re-exports `holm_sidak`, `PROCEDURES`,
  `SlabSeriesTFM` and `ReplicaPool`.

Then come the docs `08273e3`, the tests `dfe1a57`
(`tests/test_tfm_c_p6b.py`) and the review repair `3f9537f` (P6b round 1,
REV-1c8c250-01 and -02):

- `tools/tfm_c.py`: the V8 FV comparison is recorded as an identity
  (`_v8`, lines 1996-2021 at `3f9537f`), with its FV evidence
  (`_fv_evidence`, line 1818) and its tolerances (`IDENTITY_PRED_RTOL`,
  `IDENTITY_T2_RTOL`, lines 1437-1438). `mg_gates` (line 2104) counts
  only the gates in its verdict.
- `src/msrnoise/tfm/compare.py`: under `procedure='holm_sidak'` an
  observable's `pass` follows the step-down, and the single-step verdict
  is kept as `pass_single_step` (lines 816-826 at `3f9537f`; the
  docstring at 719-727).

No threshold, history count, model or schema changed, and `run_tfm` and
its schema are untouched. Line numbers in this section refer to
`53b2669` unless marked `3f9537f`. Usage (`docs/reference/tfm_c_tools.md`, "TFM-C multigroup
campaign"):

```bash
.venv/bin/python tools/tfm_c.py mg-gates --campaign-dir 00runs/tfm_c_mg/2026-10-03/p6a-r1/v7 \
    --config configs/tfm/mg_v7_infinite_1g.yaml --out-dir 00runs/tfm_c_mg/<date>/<fresh>/v7
```

**Inputs, outputs and refusals** (`mg_gates`).

- The campaign record `campaign.json` must be a TFM-C P6 production
  campaign of V7 or V8, and its config sha256 must equal the given
  config's.
- Its `budget_source` must be `config`, and its seeds, particles, inactive,
  active, and batches must be the config's (TASK-20261223-01), else exit 2
  with nothing written.
- The constants in the deck's `mg_model.json` must equal the material's.
  The references need one family and k_inf = 1 (`msr_1g_baseline`).
- The ten eigenvalue exports are opened and checked as a replica set
  (`validate.open_artifact`, `check_replicas`); at least 10 replicas are
  required. Each fixed-source kernel is bound on its own mesh
  (`bind_fixed_source`).
- The outputs are `gates.json`, `gates_arrays.npz` and `manifest.json`,
  the manifest written last, and they are append-only.
- `gate_summary` maps each gate to its verdict (true or false). An
  identity maps instead to what it is an identity of, `independent:
  false` and whether it `holds` (`gate_summary_definition`). `n_gates`
  counts the gates and `identities` lists the identities (V7: 3 and none;
  V8: 3 and `V8.field_fv`). `passed` means every gate passes.
- Exit codes: 0 when every gate passes, 1 when a gate fails, 2 on any
  invalid execution, usage errors included. An identity that does not
  hold to its tolerances is a broken computation, so it exits 2 and is
  never a verdict (`identity_tolerances`).
- The manifest records the inputs by sha256: the campaign record, the
  config, the material, the deck model, each export's npz and manifest,
  the replica-set record, and the kernels with their binding checks. It
  also records the tool, the code snapshot, the host, the python and
  numpy versions, `argv` and the wall time.

**Owner decisions of 2026-10-05.** They were taken by AskUserQuestion,
after an explanation of the literature and before any V7/V8 gate was
scored (card execution record):

- **O1: the z of V8's element-moment rule uses the replica-scatter se.**
  - The independent replicas carry the real variance. OpenMC's batch std
    is the apparent variance: generation correlation makes it understate
    the near-diagonal M0 variance on `X20` by up to a factor of 6.8, and a
    per-replica z built on it reaches \|z\| = 7.1 (P6a record).
  - With the replica se, z follows t(9) (R = 10). The card's normal-theory
    thresholds are mapped to the same two-sided tail probabilities under
    t(9): "at most 1% with |z| > 3.3" (p 9.67e-4) becomes 4.81, and "none
    with |z| > 5" (p 5.73e-7) becomes none above 12.4.
  - The exact t(9) quantiles are 4.805 and 12.422 (`gates.json`
    `V8.element_moments.thresholds_t9_exact`). The rule applies the owner's
    rounded values, and no z lies between a rounded and an exact value in
    any of the six sets.
  - This is a post-results clarification: the diagnostics existed.
- **Family scope: per gate, with the Holm-Sidak step-down.** The
  gate-level false-fail is held at 1% over all 13 x m gate points of a
  gate (`family_scope='gate'`), and the step-down procedure is used, which
  the owner chose for power (a small P4 addition).
- Also applied, from the records before P6b:
  - O2: V7's beta_hat uses the track-length ratio;
  - O3: the V7 and V8 fixed-source runs share seed 101, so their kernels
    are never pooled. Each campaign uses its own kernel, for reports only.
- **2026-10-06, the V8 FV comparison is an identity** (AskUserQuestion, on
  the P6b round-1 suggestion REV-1c8c250-01). The verifier classified the
  card's FV criterion as an algebraic identity of the series gate: its
  predicted deviation telescopes, so the FV solution cancels and the
  comparison passes or fails with the series gate whatever FV returns. It
  is relabeled as an identity, not a separate passing gate, in the gate
  record, `gate_summary` and these docs. The real FV evidence is reported
  beside it (below), and no new gate is added after results
  (`owner_decisions['REV-1c8c250-01']`, `tools/tfm_c.py` line 1455 at
  `3f9537f`).

**The Holm-Sidak step-down, and what it changes** (`HOLM_SIDAK_DEFINITION`,
line 367).

- The procedure:
  - the n = 13 m gate points of a family are ordered by T2, largest
    first;
  - the k-th is rejected while its T2 exceeds the critical T2 of a family
    of n - k + 1 points (`hotelling_critical`), and the procedure stops at
    the first point not rejected;
  - the adjusted p-values
    `p~_(k) = max_{j <= k} 1 - (1 - p_(j))^(n - j + 1)` are reported.
- Step 1 is the single-step Sidak test. The gate verdict (pass = no point
  rejected) is therefore exactly the single-step verdict, and the
  gate-level false-fail rate is the single-step family's, 1%.
  `hotelling_band` raises `RuntimeError` if the two verdicts ever differ
  (line 792).
- **The step-down therefore adds no power to a gate's pass/fail
  decision.** Once a gate fails, it rejects every point the single-step
  test rejects, and possibly more: it locates the discrepancies. The
  implementer recorded this beside the owner's power rationale (card,
  "P6b implemented").
- What the decision does change is the family scope. A family per gate
  (13 m points) replaces a family per observable (13 points,
  `family_scope='observable'`). For V8 (m = 20) this raises the critical
  T2 from 44.98 to 105.14 and holds the gate's false-fail at 1%, where a
  family per observable gives `1 - 0.99^20` = 18%. For V7's gate
  (m = 1) the two scopes coincide.
- Per observable (REV-1c8c250-02, `3f9537f`): under the step-down an
  observable's `pass` means that the step-down rejects none of its gate
  points (`n_rejected == 0`). The single-step verdict, every gate point
  at or below the first-step critical T2, is kept as `pass_single_step`.
  Until `3f9537f` the `pass` was the single-step verdict beside the
  step-down's `n_rejected`, so an observable could read `pass: true,
  n_rejected: 1`. The gate's `pass` is the same under both procedures.
- In the P6b runs every gated family passes, so the step-down rejects
  nothing on a gate. On the one reported comparison that fails (V7 `B4`
  against the exact response, below) it rejects 18 points, the same 18
  the single-step test rejects (`d01`).

**V7: the 1-G infinite medium** (`configs/tfm/mg_v7_infinite_1g.yaml`).

- Setup (P6a): a reflective 20 x 100 x 100 cm box with meshes `B1` (one
  bin) and `B4` (4 bins of 5 cm), 10 replicas of 1e7 active histories,
  and one fixed-source run of 1e7 histories.
- Material (`gates.json` `constants`): Sigma_t = 1/3 /cm,
  Sigma_a = nu_Sigma_f = 0.01 /cm, v = 2.2e5 cm/s, beta = 0.0064 and
  lambda = 0.0784 /s. So k_inf = 1 and
  T = Lambda = 1/(v Sigma_a) = 4.5455e-4 s.

| V7 gate | definition | value | limit | verdict |
|---|---|---|---|---|
| `V7.beta_lambda` | per replica: `beta_hat = delayed_nu_fission_global / sum(<mesh>_nu_fission_tl)` on `B1` and `B4` (track length, O2), `lambda_hat = decay_rate / delayed_nu_fission_global`; max \|x/x_exact - 1\| | beta 1.07e-14; lambda 1.44e-14 | 1e-12 | pass |
| `V7.scalars` | MC against exact, `\|mean - exact\| <= t se`, Sidak over the 5 scalars (alpha 2.01e-3 per scalar) | max \|t\| 2.52 (T_hat) | t(9) 4.294 | pass |
| `V7.field_B1` | Hotelling T2: the closure-B absorption mode on `B1`'s production detector against `g_uniform_1g x Sigma_a` (phi0 = 1), own shapes, R = 10, the 13 gate omegas, m = 1 | max T2 7.11 (0.01 rad/s); 0 rejected | 44.98 | pass |

| V7 scalar (on `B1`, per replica) | exact | replica mean | relative difference | t |
|---|---|---|---|---|
| k_TFM, the Perron root of K(0) | 1 | 1.0000930 | +9.30e-5 | 0.99 |
| T_hat = M1/M0 [s] | 4.5455e-4 | 4.54652e-4 | +2.35e-4 | 2.52 |
| R_hat = M0 M2/(2 M1^2) | 1 | 1.000143 | +1.43e-4 | 1.14 |
| Lambda_TFM, P3 convention [s] | 4.5455e-4 | 4.54610e-4 | +1.42e-4 | 2.27 |
| beta_eff, operator convention | 0.0064 | 0.0063857 | -2.24e-3 | -1.93 |

- **beta and lambda.** From the collision moments, beta would be off by up
  to 5.3e-11 (`B1` about +5.2e-11, `B4` about -4.5e-12;
  `collision_beta_over_beta_minus_1 (diagnostic)`), above the 1e-12
  limit. The P6a record therefore fixed the track-length ratio (O2). The
  exported decay constant equals `decay_rate / delayed_nu_fission_global`
  exactly.
- **Scalars.** T_hat and R_hat come from the total nu-fission moments,
  and on one bin beta_eff equals the P3-convention beta to 2.6e-18.
  `sum M` equals k to rounding (`k/sum M - 1` within 2.2e-16).
- **The field gate's observable** (implementer choice). Closure B is exact
  in the 1-G infinite medium. For closure B, births = N(s) x production,
  so the births detector repeats the production test: its T2 differs by
  at most 4.9e-7 relative, and it is reported, not counted as a second
  family member. The gate's adjusted p-value is at least 0.736, and the
  per-point |t| on log-gain and on phase are at most 2.20 and 2.19.
- **Reported on `B1`.** The nu and source modes on births and production,
  against the exact infinite-medium PK form (Lambda = T), give at most
  T2 13.89 (0.01 rad/s), against the 52-point critical value 67.33; they
  are not gated. Replica statistics: the pooled-vs-mean bias flag fires
  at 0 of 366 points (at most 0.92 se), the jackknife bias is at most
  1.2e-3 se, and the backward error is at most 1.9e-14.

**`B4`, reported with the series kernel-form term** (`reports.B4`). `B4`
is a reflecting slab of L = 20 cm (4 bins of 5 cm). The uniform modes
excite only the flat mode, so the exact response is the infinite
medium's.

- `SlabSeriesTFM` on `B4` with exact element kernels reproduces that
  response to 5.95e-12 (relative to the absolute maximum).
- The series kernel-form term is the transport series TFM with
  `two_moment` kernels minus the exact response. It is at most 5.3e-6 of
  the response's absolute maximum, but up to 128.5 se.
- Against the exact response, the MC kernel reaches T2 1.40e5 at
  1e4 rad/s. 18 of the 78 gate points (3 per observable, at 1e3, 3162 and
  1e4 rad/s) exceed the first-step critical value 75.47.
- Against the exact response plus the kernel-form term, the largest T2 is
  13.93 at the gate omegas (13.93 on the full grid, at 1.58 rad/s), and
  nothing is rejected. The `two_moment` kernel form is the whole of the
  high-frequency difference, and the budget closes with it. The card
  makes this a report, not a gate.

When the config names no fixed-source mesh `B1` (or `X20` for V8),
`mg-gates` records the reason in `reports.fixed_source_B1` (or
`fixed_source_X20`): "not run: the config names no fixed-source mesh", or
"not run: the config names the fixed-source meshes [...], not B1". It
recorded `null` before (T9, `8ad86144`). The V7 config lists the meshes B1
and B4 and V8's lists X20 and X50, and both name a fixed-source kernel
for B1 and X20, so their records do not change. V7's record is
byte-identical (the implementer's precheck, card execution record
2026-11-24); for V8 the verifier ran a reduced-term scoring whose
outputs were byte-equal (review r1 of P4).

**Fixed-source binned F** (`reports.fixed_source_B1`; one run of 1e7
histories, seed 101, no replicas; reported, not gated). The summed
histogram's F(s) is compared with 1/(1 + sT):

| quantity | edges A (71 bins, 10/decade), uniform in bin | edges A, M1 tilt (`binned_moment`) | edges B (321 bins, 40/decade), uniform | edges B, M1 tilt |
|---|---|---|---|---|
| max \|F - 1/(1 + sT)\| | 3.10e-3 | 3.34e-3 | 1.09e-4 | 3.45e-4 |
| max binning term | 3.38e-3 (1585 rad/s) | 3.36e-3 (3162 rad/s) | 2.12e-4 (1585 rad/s) | 2.12e-4 (3162 rad/s) |
| max \|F - binned exact\| (approximate se) | 2.83e-4 (2.45) | 2.82e-4 (2.43) | 2.88e-4 (4.33) | 2.87e-4 (4.32) |

- The binning term is the same transform applied to the bin masses of the
  exact exponential, minus 1/(1 + sT): the cost of the in-bin shape on
  these edges.
- The run's own mean time is T_hat/T - 1 = -4.98e-4.
- The approximate se comes from the per-bin batch std, with the bins
  treated as independent, so it understates under generation correlation
  (the record's definition).

**IFP: not run.** OpenMC MG transport records no IFP lineage (P6a pilot
probe; `reports.ifp`).

**V8: the 1-G reflecting slab** (`configs/tfm/mg_v8_slab_1g.yaml`).

- Setup (P6a): a reflective 100 cm box with meshes `X20` (5 cm bins) and
  `X50` (2 cm bins) in one run, 10 replicas of 3e7 active histories (1e5
  per batch, 100 inactive batches), and a fixed-source run of 1e7
  histories on `X20`.
- Observables (implementer choice): the nu mode (`production_scaling`,
  every production type) on x in [0, 10] cm, and births detectors on the
  ten 10 cm regions (the P6a CI partition), on `X20` and on `X50`.
  - Production detectors would repeat the births T2, because births =
    N(s) x production in every bin for the nu mode.
  - One gate per comparison covers both meshes: m = 20 observables and
    260 gate points. The first-step critical T2 is 105.14 (alpha 3.87e-5
    per point), and the false-fail is 1% (Sidak; union bound 1.005%).
- References:
  - the series TFM: `SlabSeriesTFM(model='transport')` on the same mesh,
    with `two_moment` kernels built from the series per-birth moments
    (2^20 modes), the same kernel form as the MC operator, and transfers
    of 2^17 modes;
  - X_T and X_D: the continuous (mesh-free) transport and diffusion series
    responses (`SlabSeriesTFM.continuous_response`, line 668; diffusion
    with D = 1/(3 Sigma_t));
  - TFM_exact: the mesh TFM with the exact element transfers;
  - FV: `ManufacturedTFM(slab_1d(100, n)).fv_response`
    (`operators.noise_block` with `perturbations.fission_forcing`) on the
    TFM bins as cells, reflecting.

| V8 gate | definition | value | limit | verdict |
|---|---|---|---|---|
| `V8.element_moments` | O1 rule per (mesh, moment), 6 sets (table below) | share above 4.81 at most 0.25% (`X20` M1, M2); none above 12.4 (max \|z\| 7.67) | <= 1%; none | pass |
| `V8.series_tail` | `\|M(2^20) - M(2^18)\|` / replica se on every element the O1 rule uses | at most 9.2e-7 (`X50` M0) | 1e-3 | pass |
| `V8.field_series_tfm` | Hotelling T2 of the MC kernel against the series TFM (same mesh, `two_moment`), m = 20 | max T2 53.30 (`X50` births[80-90 cm], 1e4 rad/s); 0 rejected | 105.14 | pass |
| `V8.field_fv` (**identity** of `V8.field_series_tfm`, not a gate) | Hotelling T2 of the measured TFM - FV against the predicted deviation, m = 20; the prediction telescopes to `TFM_2m - FV`, so the statistic is the series gate's (not independent evidence) | T2 equal to the series gate's to 2.9e-12; prediction identity 3.5e-17 | holds to 1e-8 (T2) and 1e-12 (prediction), else exit 2 | holds (no verdict) |

**Element moments (O1 rule).** The per-birth element moments
`G_n = M_n/s_b` (s_b the exported birth fraction) of the total nu-fission
moments are compared with `analytical.slab_element_moments` (transport,
2^20 modes). An element enters where its replica se is below 10% of
\|series\|: all 400 on `X20`, and 2500, 2500 and 2499 on `X50`. The counts,
with the t(9) expectation for independent elements in parentheses:

| mesh, moment | elements | max \|z\| | \|z\| > 3.3 | \|z\| > 4.81 (rule: share <= 1%) | \|z\| > 5 | \|z\| > 12.4 (rule: none) |
|---|---|---|---|---|---|---|
| `X20` M0 | 400 | 4.77 | 2 (3.69) | 0 (0.38) | 0 (0.30) | 0 (2.3e-4) |
| `X20` M1 | 400 | 4.91 | 5 (3.69) | 1 = 0.25% (0.38) | 0 (0.30) | 0 |
| `X20` M2 | 400 | 4.92 | 4 (3.69) | 1 = 0.25% (0.38) | 0 (0.30) | 0 |
| `X50` M0 | 2500 | 7.41 | 23 (23.07) | 3 = 0.12% (2.40) | 1 (1.85) | 0 (1.5e-3) |
| `X50` M1 | 2500 | 6.97 | 21 (23.07) | 4 = 0.16% (2.40) | 4 (1.85) | 0 |
| `X50` M2 | 2499 | 7.67 | 27 (23.07) | 6 = 0.24% (2.40) | 6 (1.85) | 0 |

- The counts above 3.3 follow t(9). Under N(0, 1) about 0.39 (`X20`) and
  2.42 (`X50`) would be expected above 3.3, and 2e-4 and 1.4e-3 above 5.
- The card's literal normal-theory rule with the replica se would fail on
  `X20` M1 (1.25% above 3.3), on `X50` M2 (1.08%) and on all three
  `X50` sets ("none above 5": 1, 4, and 6). The O1 record anticipated this
  (about 1.85 exceedances per moment on `X50`).
- `X50` M1 and M2 have 4 and 6 elements above 4.81, against 2.40
  expected. The expectations treat the elements as independent, but the
  elements of a mesh share the same ten replicas.
- **Series tail.** The M0 tail estimates are at most 1.4e-11 (`X20`) and
  3.5e-11 (`X50`), that is 2.7e-7 and 9.2e-7 se. For M1 and M2 the 2^18
  and 2^20 sums are equal (estimate 0). The a priori bound at 2^20 (M0,
  s = 0) is 3.7e-12 (`X20`) and 9.3e-12 (`X50`) in `p6b-r3`. In
  `p6b-r2` and `p6b-r1` it is 7.1e-12 and 1.8e-11, 1.92x larger: the
  old g was set by roundoff in `slab_mode_green`'s values
  (REV-ab2cb97-01; P6a, "Truncation"). The bound is reported only: the
  gate reads the estimate. The estimate also contains the tail of
  the 2^18 sum: for a 1/N^2 tail, the tail of M(2^20) is 1/15 of it.

**The field gate and the FV identity.**

- **Against the series TFM.** At the gate omegas the largest T2 is 53.30,
  at 1e4 rad/s on `X50` births[80-90 cm]; it is the first step, not
  rejected (adjusted p-value 0.107). Over the full grid the per-point |t|
  reach 4.03 on log-gain and 7.94 on phase; they are reported, not
  gated. On the full 61-point grid the largest T2 is 98.97, at 7943 rad/s
  on `X50` births[90-100 cm], which is not a gate omega (see "The `X50`
  per-replica bias" below).
- **The series gate discriminates transport from diffusion.** The
  verifier's independent check (P6b round-1 review) put the same MC
  replicas against a two-moment TFM built from the diffusion series.
  That reaches gate T2 up to 20412, and 81 of the 260 gate points are
  rejected, from 100 rad/s up.
- **Against FV: an identity, not a gate** (owner 2026-10-06,
  REV-1c8c250-01; `gates.V8.field_fv`, `kind: identity`,
  `identity_of: V8.field_series_tfm`, `independent: false`,
  `pass: null`, `holds: true`).
  - The predicted deviation is
    `(X_T - X_D) + (TFM_exact - X_T) + (TFM_2m - TFM_exact) + (X_D - FV)`:
    the card's sum of the transport-minus-diffusion term, the TFM mesh
    term, the kernel form and the FV O(dx^2) term.
  - The sum telescopes to `TFM_2m - FV`. The identity holds to 1.9e-18
    (`X20`) and 3.5e-17 (`X50`), relative to the absolute maximum.
  - So the measured `TFM - FV` minus the prediction is `K_MC - TFM_2m`.
    The FV solution cancels exactly, and the statistic is the series
    gate's: its T2 equals the series gate's to 2.9e-12 relative, with the
    same verdict and the same (no) rejected points
    (`identity_checks`). It cannot pass or fail on its own, and it says
    nothing about the FV solver: an FV that returned anything would still
    "pass".
  - The record keeps the computation (`computation`: gate T2 max 53.30
    against 105.14, 0 rejected). It checks the identity to
    `IDENTITY_T2_RTOL` = 1e-8 and `IDENTITY_PRED_RTOL` = 1e-12. If the
    identity does not hold, the run is invalid (exit 2), never a verdict.
  - Until `3f9537f` the record and these docs listed `V8.field_fv` as a
    separate passing gate (`p6b-r1`).
- **The FV evidence** (`gates.V8.field_fv.fv_evidence`; reported, not
  gated). This is the FV dx^2 term `X_D - FV`: the diffusion series
  minus the msrnoise FV (`noise_block` with `fission_forcing`) on the TFM
  bins as cells, on the 20 V8 observables.

  | | `X20` (20 cells, h = 5 cm) | `X50` (50 cells, h = 2 cm) |
  |---|---|---|
  | max \|X_D - FV\| | 3.75e-3 | 6.00e-4 |
  | max \|X_D - FV\| / se | 100.4 | 16.4 |
  | FV backward error | 2.6e-16 | 2.6e-16 |

  - The ratio \|term_X20\| / \|term_X50\| over the 610 (omega,
    observable) points has median 6.2483 (5th-95th percentile
    5.986-6.2499, range 4.990-6.24997), and the ratio of the maxima is
    6.24997. Second order predicts (h20/h50)^2 = 6.25, and the median
    order is 1.9997.
  - The FV evidence is therefore this deterministic second-order
    convergence against the diffusion series. P6a's
    `test_series_fv_vs_diffusion_order` (`tests/test_tfm_c_p6.py`; order
    1.9987-2.0000, "P6a" above) also checks it in CI.
  - The term itself is up to 100 se on `X20` (16 se on `X50`), so it is
    not negligible for an MC comparison. The verifier's non-telescoping
    variant replaced it with an FV-only Richardson estimate from h and
    h/2, which would leave 5.18 se on `X20` and 0.20 se on `X50`. That
    would be a post-results change and was not adopted ("no new gate
    after results").

| term (max over the 61 omegas and 10 detectors) | `X20` max abs | `X20` max / se | `X50` max abs | `X50` max / se |
|---|---|---|---|---|
| transport - diffusion, X_T - X_D | 2.00e-3 | 87.3 | 2.00e-3 | 92.3 |
| TFM mesh term, TFM_exact - X_T | 5.46e-3 | 36.9 | 9.02e-4 | 6.18 |
| kernel form, TFM_2m - TFM_exact | 1.54e-3 | 344.7 | 1.50e-3 | 371.0 |
| FV dx^2 term, X_D - FV | 3.75e-3 | 100.4 | 6.00e-4 | 16.4 |

- The magnitudes are absolute, in the units of K, and se is the complex
  replica se of K.
- The maxima of the mesh term and of the FV term fall from `X20` to `X50`
  by 6.05 and 6.25, against (5/2)^2 = 6.25 for the bin width squared (the
  FV term point by point above).
- The kernel form reaches 345-371 se. The series TFM of the gate must
  therefore carry the MC operator's kernel form, as the card prescribes;
  the exact-kernel TFM would be rejected.
- **Informativeness** (card: the predicted transport-minus-diffusion term
  must exceed 5 se somewhere in the band, expected at omega >= 300 rad/s).
  The term exceeds 5 se at 109 (`X20`) and 110 (`X50`) of 610 points,
  the lowest such omega being 631 rad/s. It reaches 87.3 and 92.3 se at
  1e4 rad/s on births[20-30 cm], a gate omega. The transport-vs-diffusion
  check is informative.
- **Series truncation** (reported). `|X(2^17) - X(2^15)|`/se is at most
  2.8e-6 for the continuous transport response (both meshes) and 3.2e-6
  and 3.0e-6 for the exact-kernel TFM. The `two_moment` TFM with moments
  of 2^18 instead of 2^20 modes moves by 3.3e-8 and 3.5e-8 se. All are
  below the card's 1e-3 se.
- **Cross-mesh check.** The continuous transport response on the same
  physical detectors, integrated on the `X20` and on the `X50` bins,
  agrees to 2.4e-14.
- **Backward errors.** Below 1e-13 for the replica solves and the series
  operators, and at most 2.6e-16 for the FV.

**Static fields: flat, so uninformative.** The replica mean of
`s_b L/h_b - 1` (the birth fraction against a flat one) is at most
1.09e-3 (`X20`) and 1.19e-3 (`X50`), or 1.11 and 1.27 se. As the card
states, the WP5 static-comparison exit item stays uninformative in this
card.

**The `X50` per-replica bias** (reported; no gate changes).

- Pointwise, the replica mean departs from the series `two_moment` TFM by
  up to 5.65 se on `X50` (1.94 on `X20`). The maximum lies at 7943 rad/s
  on births[90-100 cm], the point of the full grid's largest T2 (98.97).
  At that point the pooled-matrix estimate lies 1.96 se (`X50`) and
  0.53 se (`X20`) from the series. Over the whole grid it lies at most
  2.02 se (`X50`, at 1e4 rad/s) and 1.73 se (`X20`, at 0.50 rad/s) from
  it (REV-5027446-01; until the round-1 repair this text gave the grid
  maxima as the point values).
- The P4 bias flag (\|pooled - mean\| > se) fires at 17 of 610 `X50`
  points, at 1995-1e4 rad/s, with a maximum of 3.94 se. On `X20` it fires
  at 8 points, at 3162-1e4 rad/s, with a maximum of 1.68 se.
- These are the far detectors at the top of the band, where the response
  is tiny. On births[90-100 cm], \|K\| is 4.0e-9 at 1e4 rad/s, against
  12.2 at 1e-2 rad/s and 0.10 on births[0-10 cm] at 1e4 rad/s. There the
  replica mean and the series differ at 1e4 rad/s by 21% (`X50`) and
  14% (`X20`).
- The pattern is that of the TRIGA R1 pooled-vs-mean finding (P4, P5):
  where the flag fires, the pooled estimate lies closer to the reference
  than the replica mean (at 8 of the 8 flagged `X20` points and 17 of the
  17 `X50` points). `X50` has bins narrower than `X20` by a factor of 2.5 with the
  same histories.
- The point estimate stays the preregistered replica mean (the card's
  settled rule). The gate-omega T2 stays below the critical value, and
  the 7943 rad/s point is not a gate omega.

**Fixed-source binned F on `X20`** (`reports.fixed_source_X20`; O3: its
own kernel only; reported).

- Its mean time is T_hat/T - 1 = -9.3e-5.
- On edges A, \|F - 1/(1 + sT)\| is at most 3.32e-3 against a binning term
  of 3.38e-3, and the MC lies 1.21e-4 (1.06 approximate se) from the
  binned exact transform.
- On edges B the values are 2.22e-4, 2.12e-4, and 1.25e-4 (1.43 se).
- IFP: not run.

**Implementer choices** (`implementer_choices` in every output). They
were fixed before the first scoring run (implementer `PROGRESS.md`, M0),
for the verifier to accept or reject:

- Scoring path: `tools/tfm_c.py mg-gates`, within the card's P6 paths
  (the MG tool, the registry and the analytical series). `run_tfm` and
  its schema are untouched.
- Omega: the 61-point reporting grid 1e-2..1e4 rad/s. The gate points are
  the 13 preregistered gate omegas, matched by value.
- Kernels: pooled grouping, critical normalization, `two_moment`
  eigenvalue-moment kernels with own shapes, the element delayed kernel
  and a `two_moment` absorption kernel.
- V7: the gate observable (closure B on `B1`'s production detector,
  m = 1) and the reports listed above (nu and source modes against PK,
  `B4`, the fixed-source F).
- V7 scalars: k_TFM is the Perron root; T_hat and R_hat come from the
  total nu-fission moments; Lambda_TFM is in the P3 convention and
  beta_eff in the operator convention (equal to P3 on one bin).
- V7 parameters: beta_hat on `B1` and on `B4`, and lambda_hat as the
  exported decay constant `decay_rate / delayed_nu_fission_global`, per
  replica.
- V8: the observables above; one gate per comparison over both meshes
  (m = 20); the series TFM on the same mesh with the same kernel form; the
  FV prediction with its telescoping identity (since `3f9537f` recorded as
  an identity of the series gate, owner 2026-10-06); informativeness as
  \|X_T - X_D\| > 5 se anywhere on the 61-point grid, per mesh; the
  per-birth moments `G_n = M_n/s_b` per (mesh, moment), with the gate
  requiring all six sets; the tail estimate `|M(2^20) - M(2^18)|`.
- After the development runs only report-only records were added; no gate
  definition changed (`PROGRESS.md` M3, M4). The additions are the V8
  series truncation, the exact t(9) thresholds, informativeness on the
  gate omegas, the continuous cross-mesh check, the `B4` series moments
  at 2^20 modes, and the births form of `continuous_response`.

**Low-severity finding (backlog).** `analytical.slab_series_response`
forms the births of a regional weight from the cosine series of the
region's indicator itself. Their bin integrals converge only like 1/N,
while the production terms fall like 1/B^3 (a 1/N^2 tail). On a
development run (implementer `dev/v8_b`) the births truncation estimate
`|X(2^17) - X(2^15)|` reached 0.29 se.
`SlabSeriesTFM.continuous_response` therefore forms the births as N(s) x
production + q (manufactured.py line 711), the identity of the continuous
equations, and the estimate falls to 2.8e-6 se (above).
`analytical.py` is unchanged. Documenting its births tail, or adopting
the identity there, is a backlog item (`.collab/backlog.md`).

**`ReplicaPool` (REV-502693c-01).**

- `tools/tfm_c_attribution.py` imports the public name instead of the
  private `_Pool`.
- The P5 attribution evidence is unchanged. With `ReplicaPool`, the
  decompositions of A and R1 reproduce
  `00runs/tfm_c/2026-10-05/attribution-p5-r5/attribution_arrays_{A,R1}.npz`
  bitwise (implementer `dev/attr_{A,R1}`). The table regenerated with
  the new tool (`attribution-p5-r5-table3/attribution_table.json`) is
  byte-identical to `attribution-p5-r5-table2`, 74 of 74 candidates. The
  doc writer compared these files.
- The tool's sha256 is now `7f4edef9…`. At `53b2669` the P5 test that
  pinned the current tool's sha256 to the table2 evidence manifest
  therefore failed by construction. Since `dfe1a57` the tool sha256 that
  each table manifest records is a history pin: table2 records the tool
  of `bfeac74..ad3c8ef` (`e54a3c29…`), table3 that of `53b2669`
  (`7f4edef9…`).

**Runs of record** (`00runs/tfm_c_mg/2026-10-12/p6b-r3/{v7,v8}`, code
`7560c60`; TASK-20261011-01 H1b, REV-ab2cb97-01).

- Both exit 0 ("every gate passes"; `v7.log`, `v8.log`), on host `owl`
  with the native kernel and `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`
  and `MKL_NUM_THREADS` = 12. That is `p6b-r2`'s setting, which a bitwise
  comparison needs (card H1b: at 6 threads 94 values and 43 arrays differ
  from `p6b-r2` in their last bits). The wall times are 3.9 s (V7) and
  45.0 s (V8) (manifest `wall_time_s`).
- They were made at `7560c60` with a clean tree (`code_head.txt`; empty
  `code_uncommitted.diff`) and its `src` on `PYTHONPATH` (manifest
  `code_snapshot`: `msrnoise_imported_from` is the tree's,
  `repo_tracks_this_tool` true). The 18 sha256 values of
  `code_sha256.txt` equal the files of `7560c60` (doc writer's check),
  e.g. `tools/tfm_c.py` `05d6f76c…` and `analytical.py` `45afd704…`.
- Outputs: V7 `gates.json` `d38eb76b…`, `gates_arrays.npz` `04792e89…`
  (both `p6b-r2`'s); V8 `7e428cd7…`, `de120609…` (manifest `outputs`).
- Against `p6b-r2` (`p6b-r3/compare_r2_r3.json`, `compare_r2_r3.py`):
  - every array is bitwise equal (66 of 66 V7, 89 of 89 V8), and V7
    `gates.json` is byte-equal;
  - V8 `gates.json` differs in exactly four values, the M0
    `uniform_bound_at_N_max` of `X20` and `X50` under
    `gates.V8.series_tail.per_mesh` and under `reports.<mesh>.series_tail`:
    7.147981767015008e-12 to 3.722937036434532e-12 (`X20`) and
    1.786995441753752e-11 to 9.307342591086331e-12 (`X50`), a ratio of
    1.9199845974 on both;
  - every gate passes in both, and `gate_summary` is equal.
- Each new value equals `4 g (L/pi)^3 nu_sigma_f/(L h N^2)` with
  g = 1.01 x 1.5708104261652134, the 50-digit supremum of |G_n| B_n, at
  n = N + 1 (L = 100 cm, h = 5 and 2 cm, N = 2^20, s = 0), to 2.2e-16
  and 4.4e-16 relative (`run_record.json`, `readings.A6`; the doc
  writer's mpmath check gives the same).
- The base `a6c629c`, run first with the same setting from a clean
  clone, reproduces `p6b-r2` bitwise (`gates.json` byte-equal, arrays
  bitwise; card reading (b), case (i)). The tip differs from the base in
  the four values only. The manifests differ only in the run fields
  (date, wall time, load average), the paths, the repo head, the
  `analytical.py` sha256 and V8's `outputs` (reading (a);
  `run_record.json`, `readings`; the base outputs stay in the
  implementer's scratch).
- The doc writer's checks (`00runs/tmp/TASK-20261011-01/H1b/doc-writer/1/`,
  not of record): `check_records.py` repeats the comparison with
  `p6b-r2` with its own code and finds the same. `probe_bounds.py` calls
  `slab_series_tail_bound` on the V8 meshes (N = 2^20, s = 0) and gives
  the `p6b-r3` values bitwise at `7560c60` and the `p6b-r2` values at
  `a6c629c`.
- Tests (`c8869d3`; approved in H1b review round 1, P6a, "H1b tests of
  the bound"):
  - `tests/test_tfm_c_p6b.py` pins `p6b-r3` as the committed scoring
    (`P6B`; `RUN_TOOL['p6b-r3']` is the `tools/tfm_c.py` sha256 at
    `7560c60`) and keeps `p6b-r2` as history (`P6B_R2`).
  - `test_real_p6b_r2_is_history_reproduced_by_r3` checks that every
    array is bitwise equal and that V7 `gates.json` is byte-equal. V8
    `gates.json` must differ exactly at the four paths, with
    `gate_summary` equal.
  - It also checks the four values. `p6b-r3`'s are the formula with
    g = 1.01 r(N + 1) from the decimal reference of
    `tests/test_backlog_20261011_tailbound.py`, and `p6b-r2`'s are the
    formula with the old g, both to 1e-12. p6b-r2/p6b-r3 must be
    1.91998 +- 1e-5.
  - `tests/test_git_env_hygiene.py` now stubs the file that
    `p6b._real_root()` looks for, `p6b-r3/v8/manifest.json`, in its
    sentinel tree.
  - The doc writer's runs at `c8869d3` and `618413b` (6 threads): the
    three `test_real_p6b_*` nodes pass.

**History: `p6b-r2`** (`00runs/tfm_c_mg/2026-10-06/p6b-r2/{v7,v8}`, code
`3f9537f`; the runs of record until `7560c60`). Its four M0 bound values
come from the old g (above); its other gate values and its arrays are
`p6b-r3`'s.

- Both exit 0 ("every gate passes"), on host `owl` with 12 threads. The
  wall times are 3.9 s (V7) and 43.7 s (V8).
- The runs were made at `dfe1a57` plus the uncommitted repair
  (`p6b-r2/code_head.txt`, which records the pre-rewrite ID `f93b722`;
  see `docs/HISTORY_REWRITE.md`). `p6b-r2/code_uncommitted.diff` equals
  `git diff dfe1a57 3f9537f` over `src`, `tools` and `configs` byte for
  byte (doc writer's check).
- Outputs: V7 `gates.json` `d38eb76b…`, `gates_arrays.npz` `04792e89…`;
  V8 `bc206c63…`, `de120609…` (manifest `outputs`).
- Against `p6b-r1` (`p6b-r2/compare_r1_r2.json`, `compare_r1_r2.py`):
  - every array is bitwise equal (66 of 66 V7, 89 of 89 V8), so the npz
    sha256 values are unchanged;
  - every gate value and verdict is unchanged, and `passed` is true in
    both;
  - the JSON differs only by the round-1 repair: `V8.field_fv` becomes
    an identity record (its gate fields move to `computation`, and
    `definition`, `identity_checks` and `fv_evidence` are added);
    `gate_summary` maps it to the identity; the per-observable
    `pass_single_step` fields, `owner_decisions['REV-1c8c250-01']`,
    `gate_summary_definition`, `n_gates`, `identities` and
    `identity_tolerances` are added; and `implementer_choices.V8_fv` is
    reworded.

**History: `p6b-r1`** (`00runs/tfm_c_mg/2026-10-05/p6b-r1/{v7,v8}`, code
`53b2669`; the runs of record until `3f9537f`).

- Both exit 0, in 3.9 s and 48.1 s.
- They were made at `ad3c8ef` plus the uncommitted change, and
  `p6b-r1/code_uncommitted.diff` equals `git diff ad3c8ef 53b2669` byte
  for byte. The recorded `tools/tfm_c.py` sha256 `453524aa…` is the
  commit's.
- Outputs: V7 `gates.json` `941c14c0…`, `gates_arrays.npz` `04792e89…`;
  V8 `f117435e…`, `de120609…`. There `V8.field_fv` is listed as a
  passing gate (the pre-repair record).

**Evidence.**

- The implementer's reruns:
  - into a scratch `repro/`: `gates.json` and `gates_arrays.npz`
    bitwise equal to `p6b-r1`;
  - under `OPENBLAS_CORETYPE=Haswell` (`haswell/`): the same verdicts,
    with the gate maxima equal to 5e-10 relative (V7 field 7.11300;
    V8 53.29996);
  - the P5 A case through `run_tfm` (`p5check/A`): 64 of 64 npz arrays
    bitwise equal to `p5-r6/A`, with the same `case_sha256` (only
    `source_sha256` differs). The default `sidak` path is unchanged.
  - Full suite (implementer's report): native 2108 passed, 1 failed (the
    tool-sha pin above), 3 xfailed; Haswell the same.
  - The scratch is `00runs/tmp/TASK-20261002-02/P6b/implementer/1/`.
- The P6b round-1 review re-derived every V7 and V8 gate with
  independent code from the raw P6a exports and found the same values and
  verdicts (`.collab/reviews/2026-10-05-tfmc-p6b-claude__claude-opus-5-5-r1.md`).
- The doc writer's round-1 checks (`.../P6b/doc-writer/2/`):
  - `p6b-r2` provenance (above);
  - the `REV-5027446-01` point values (1.96 and 0.53 se at 7943 rad/s)
    and the pooled-closer counts (8/8, 17/17), read from
    `p6b-r2/v8/gates_arrays.npz`.
- The doc writer's checks on `p6b-r1`, in
  `00runs/tmp/TASK-20261002-02/P6b/doc-writer/1/`, with 12 threads on a
  loaded host (load average 60-78, so V8 took 1398 s):
  - `mg-gates` re-run for V7 and V8, both exit 0, with `gates.json` and
    `gates_arrays.npz` bitwise equal to `p6b-r1`;
  - exit 2 for a usage error, for an existing output directory and for a
    config whose sha256 differs from the campaign's;
  - V7 re-run once more with the `openmc` and `h5py` imports blocked:
    exit 0 and the same `gates.json`, so `mg-gates` needs neither;
  - `d01_p6b_values.py` (output `d01_p6b_values.json`), which reads the
    run artifacts only and gives every number in this section;
  - the provenance comparisons above.
- Not run by the doc writer: the test suite, and the Haswell runs.

**Remaining.**

- P7 (authorized 2026-10-04): the continuous-energy time-binned kernel on
  R1, from the union of the five P3 banks. It runs on `tnas` and keeps the
  P2 time edges (0, then 1e-8..0.1 s at 10 per decade). Then the R1 case
  is rerun with `binned_moment>two_moment`, and the claim band and the
  register are updated. P7 stopped on 2026-10-06, and P7b/P7c supersede
  it ("P7" and "P7b3" below).
- P8 (owner 2026-10-04): WP5 comparability. RAPID-comparable scalars and
  a RAPID-slow diagnostic kernel are reported beside ours.
- Queued after TFM-C: the flowing-fuel manufactured TFM card.

### P7: CE time-binned kernel on R1 (commit `702cac3`; stopped 2026-10-06, superseded by P7b and P7c)

**Superseded.** P7 stopped on 2026-10-06 at a preregistered P1 refusal:
the R1 kernels fail the moment bounds. The reason is a convention in
OpenMC. It restarts the lifetime clock of every (n,xn) secondary and
every split particle, but not their time. The owner chose to fix OpenMC
(below), so P7b replaces the build and P7c reruns these runs on it. The
P7 tool and the run tree `00runs/tfm_c/2026-10-06/p7-r1/` stay as
history. The tree is never modified, and P7c is paired with it (same
seeds, histories, source and tallies). The numbers below are kept as
that history. They come from `p7-r1/evidence/summary.json`,
`p7-r1/coverage_R1/coverage.json` and `p7-r1/evidence/sha256sums.txt`
unless another source is named.

**Tool** (`702cac3`): `tools/tfm_c.py fixed-source
generate|run|export|coverage` and the readers producer
`TFM_C_CE_FIXED_SOURCE`. The same commit makes `mg-gates` exit 2 on a
broken identity (REV-73dcc18-01).

**Runs.**

- Host and build: `tnas` (i7-8700K), 12 threads, the P3 build. Its
  libopenmc sha256 is `d02cc69b…`, the printed commit `1f95c65b9`, the
  executable `c9cf7cfe…` and the cross-section index `2789cb61…`, equal
  to the exports'.
- Source: the union of the five P3 final banks at t = 0 (`source.h5`
  `81caf3b3…`), with the P2 per-element time edges (72 edges, 71 bins).
  `tallies.xml` is `169de19b…` in every run. `settings.xml` sets
  fixed-source mode, `create_fission_neutrons` false and 2e5 particles
  x 218 batches.
- The coverage preflight required 4.34e7 histories, so that the largest
  projected no-kernel share is <= 0.8 x 1e-3 (predicted 7.98e-4). The
  runs used 2e5 x 218 = 4.36e7 histories per seed, projected at 5267 s.
- Pilot: seed 700, 2e6 histories, 242 s.
- Seeds 701 and 702: 5410 s and 5419 s wall (8.06e3 and 8.05e3
  histories/s), peak RSS 2.94e9 bytes.

**Exports** (seed 701 / seed 702):

| | mesh A | mesh R1 |
|---|---|---|
| `sum A = M0`, worst element (limit 1e-12) | 4.6e-15 / 3.5e-15 | 2.0e-15 / 2.0e-15 |
| moment bounds, worst element (limit 1e-10; negative is inside) | -6.5e-3 / -1.1e-2 | **0.176 / 0.578** |
| no-kernel share, preview max (limit 1e-3) | 4.5e-7 / 0 | 6.51e-4 / 6.34e-4 |
| eigenvalue-vs-fixed-source z, global mean time | 5.55 / 5.89 | 5.73 / 6.09 |
| (n,xn) secondaries per source neutron | 2.5998e-4 / 2.5936e-4 | (the same runs) |

The P1 check (`p7-r1/p1_checks/`) passes both A kernels. It refuses both
R1 kernels on `kernel_containment` ("moment containment violated by
0.176" and "0.578"), so the binding check is never reached. The
violations sit in single-history elements. Seed 701 has one, with a
production share of 6.5e-11; seed 702 has five, with shares of 1.9e-11
to 2.1e-10 (card execution record). A strict `run_tfm` of the R1 case
with the 701 kernel exits 2 (P7 implementer's record). There was also a
second blocker: a case then held one fixed-source binding, so the R1
rerun could not bind the R1 kernel to the primary and a mesh-A kernel to
the cross mesh at once.

**Cause** (card P7b, facts 1-3, `upstream/develop` `3cded0fbe`; the
convention and its fix are described in "OpenMC secondary clock (TFM-C
P7b1, 2026-10-06)" above).

- `Particle::from_source` sets `lifetime() = 0` for every site and
  `time()` to the site's time.
- `create_secondary` and `split` copy `time` but not the clock.
  `create_secondary` has one neutron caller: the `yield - 1` identical
  copies of an (n,xn) reaction with an integral yield. `split` is called
  only by weight windows.
- So such a neutron's lifetime restarts while its time does not, and its
  tallied lifetime moments can fall below the time-bin lower bounds of
  its own histogram.
- A non-integral yield multiplies the weight instead, and the clock is
  kept.
- Fission-born neutrons in fixed-source mode do not take this path (P7
  had `create_fission_neutrons` false).

**Scratch what-if** (not of record; P7 implementer scratch
`00runs/tmp/TASK-20261002-02/P7/implementer/1/eval/`). The P1
containment bound was relaxed in-process only, and an R1 case with
`binned_moment>two_moment` was run with each kernel.

- Every V6 gate passes.
- The R1 kernel check, under mesh A's thresholds, is 2.37e-5
  (omega <= 10 rad/s) and 5.52e-4 (omega <= 100 rad/s) with kernel 701.
- The no-kernel share is 6.51e-4 (701).
- One candidate is unregistered: `R1:pk_ifp` `Lambda_c` (a scalar).
- The offline claim band, A against R1 `binned_moment`, is
  0.01-39.8 rad/s plus points at the grid's top (701: 1e4 rad/s; 702:
  7943-1e4 rad/s). P5's band is 0.01-31.6 rad/s
  (`claim_offline_70{1,2}.json`).
- R1 `binned_moment` departs from the P5 `two_moment` primary by up to
  0.80% / 0.85% (1e1..1e2 rad/s), 2.50% / 2.60% (1e2..1e3) and
  3.54% / 3.55% (1e3..1e4).
- The band's relative half-width above 100 rad/s falls from 3.64% and
  4.66% (P5) to 1.45% and 1.03% (701).
- The pooled-minus-mean bias, in replica se, falls from 1.13, 14.2 and
  36.6 (P5; 1e1..1e2, 1e2..1e3, 1e3..1e4) to 0.008, 0.058, and 0.10
  (701).
- The 701 and 702 replica means of K differ by at most 6.2e-5
  (omega <= 10 rad/s), 5.1e-4 (10-100 rad/s) and 1.3e-3 (>= 100 rad/s),
  relative. That is at most 1.07 and 2.11 replica se in 1e2..1e3 and
  1e3..1e4 rad/s (doc-writer `d07`, from the what-if npz files).
- Cost: 1 h 42 min on a contended host and 5.1 GB per R1 case (P7
  implementer's record).

**Owner decisions, 2026-10-06** (card execution record).

- (1) The bounds refusal is a physics error, to be fixed in OpenMC. An
  (n,xn) secondary and a split particle continue their parent's
  generation, so they inherit its lifetime clock. MCNP KOPTS and
  Kiedrowski, LA-UR-10-01700, treat n,2n and splitting as branches
  "within the original generation". OpenMC already keeps the clock for
  non-integral yields.
- (2) Add a cross-mesh binding, `reporting.cross_mesh.fixed_source`, so
  that one run of record gives the claim band and the attribution (done
  in P7b3, below).
- (3) The cross mesh uses a CE mesh-A kernel from the same runs (build
  and source) as the R1 kernel, with P5's band kept as history. This
  was decided for the P3 build; under P7b it means the new build. Case A
  keeps its P2 kernel (Q3).
- (4) Register `R1:pk_ifp` `Lambda_c` under the component-and-residual
  rule, apply mesh A's kernel-check thresholds (1e-4 / 2e-3) to R1, and
  let the two replicas' kernel spread enter the band's sigma (done in
  P7b3, below; Q4).

**The fix plan** (phase P7b, card P7b; P7b3 is owner-approved to run in
parallel with P7b1/P7b2):

| phase | content |
|---|---|
| P7b1 | an upstream OpenMC PR branch off `upstream/develop`: by default, neutron (n,xn) copies and split neutrons inherit the lifetime clock; fission-born secondaries reset; photons are excluded. Its tests include IFP Lambda splitting invariance. The owner opens the issue and PR |
| P7b2 | `tfm-tallies-p7b`: the fork rebased on P7b1, plus a TFM-only opt-in that also inherits the birth position, and a new build in a new prefix (`openmc-p7b/`). The P3 prefix stays unchanged |
| P7b3 | `run_tfm`: the cross-mesh binding, fixed-source kernel replica sets and the kernel term in the band (below) |
| P7b4 | the tools for the new build, a neutrality check, the measurement (d) of the convention's effect on the P3 eigenvalue moments, and the preregistered P3/P5 rerun rule |
| P7c | the P7 rerun on `tnas` on the new build, opt-in on, paired with p7-r1 (seeds 701 and 702, both meshes); the R1 case of record with both bindings; the register |

### P7b3: `run_tfm` cross-mesh binding, kernel replica sets and the kernel term in the band (commit `79aca6a`)

P7b3 is the msrnoise part of P7b. It runs no OpenMC. The commit is
`79aca6a` on branch `tfm-c` (parent `c57c81b`). It changes six files:
`schemas/tfm_case.schema.json`, `config.py`, `tfm/validate.py`,
`tfm/uncertainty.py`, `workflows/run_tfm.py` and
`workflows/tfm_exports.py`. It implements owner decisions (2) and (4) of
2026-10-06 and question Q4 ("P7" above). No `configs/tfm/` file changes;
the case keys, loader rules and outputs are in `docs/reference/tfm.md`, "TFM kernel
cases" ("Fixed-source bindings").

**The binding** (card C1). A fixed-source binding is one kernel, as in
P5, or a kernel replica set (C2). It can sit in two places, one per
mesh:

- `source.fixed_source`, as before, on `source.mesh` (the primary and
  the variants) or on another mesh (then only the cross-mesh operator
  uses it);
- `reporting.cross_mesh.fixed_source`, new, on the cross mesh only. Its
  `mesh` defaults to `cross_mesh.mesh` and may not differ from it. Only
  the cross-mesh operator uses it, never the primary, the variants or
  the V6 kernel check. The cross-mesh default `kernel_policy` becomes
  `binned_moment>two_moment`. Its fallback sensitivity is recorded
  beside its binding record (`inputs.cross_mesh_fixed_source`).

So one case can bind a kernel on R1 to the primary and a kernel on A to
the cross mesh: the P7c case of record (`source.fixed_source` the R1
set, `reporting.cross_mesh.fixed_source` the A set; card E7). The loader
refuses, each with a `ConfigError` (exit 2):

- a cross binding whose `mesh` is not `cross_mesh.mesh`;
- a cross binding beside a `source.fixed_source` on the cross mesh;
- a binned cross-mesh `kernel_policy` with no binding on that mesh;
- duplicate ids across replicas, gate records, the bindings' ids and
  their kernels' ids;
- a kernel set with fewer than two kernels;
- a repeated sha256 among all of these.

The cross binding is reporting: it enters `case_sha256`, not
`physics_sha256`. A source kernel set enters `physics_sha256` as its
kernels' sha256 in set order, with the mesh. The doc writer's probe
`d04` confirms these rules on the implementer's synthetic smoke inputs:

- each refusal message;
- exit 2 with no output directory for three of them through the CLI;
- reordering or removing the cross binding changes `case_sha256` only;
- reordering a source set changes both hashes, and renaming its ids
  only `case_sha256`.

**Kernel replica sets** (C2). `fixed_source: {id, mesh, replicas: [{id,
path, sha256}, ...]}` holds the kernels of independent fixed-source
runs. `tfm.validate.bind_fixed_source_set` binds them, with the record
kind `fixed_source_kernel_set_binding`. Each check below is a refusal
(`TFMDataError`, exit 2). A value that a kernel does not record counts as
a refusal, because independence must be shown.

| check | refused unless |
|---|---|
| `kernel_set_inputs` | at least two kernels, each a fixed-source kernel with time and moment tallies on the mesh; eigenvalue replicas with time moments on the mesh; unique labels and ids |
| `kernels_validated` | every kernel passes its own P1 checks: `integrity` and `kernel_containment` (`sum A = M0` to 1e-12 elementwise, moment bounds 1e-10) |
| `kernel_set_distinct` | seeds and statepoint sha256 known and pairwise distinct |
| `kernel_set_histories` | equal histories, and equal budgets apart from the seed |
| `kernel_set_source` | one `source.h5` sha256 (`source_file.sha256`, else the run's `source.h5` input) |
| `kernel_set_build` | one build: libopenmc sha256 and printed commit equal (a gate-record link does not count inside a set) |
| `kernel_set_mesh` | one mesh: the mesh descriptors' sha256 and dims equal |
| `kernel_set_time_edges` | one set of time edges on every axis, bitwise |
| `kernel_set_tally_layout` | one tally layout |
| `inputs_validated`, `compatibility_*` | the replicas validated and compatible with the kernels (deck, cross sections, mesh; builds equal or linked by pinned gate records), as in `bind_fixed_source` |
| `pooled_kernel_containment` | the pooled kernel: `sum A = M0` per element and globally to max(1e-12, the kernels' own limits); bounds 1e-10; no element with A but no M0 |
| `no_kernel_share` | in every replica, the production share in elements without pooled fixed-source production is <= 1e-3 |

The equal-histories and tally-layout rules and the pooled-containment
tolerance are definitions the implementer chose (judgment calls, below).
The single-kernel `bind_fixed_source` is unchanged.

**The pooled kernel** (`tfm.validate.PooledKernel`) is the point kernel
of a set. The binding, the operators and the V6 gates use it as they use
one kernel.

- Each tally field's mean is the histories-weighted mean of the kernels'
  means. Every export is per source neutron, so this is the pooled
  tally. With equal histories, which the set requires, it is the plain
  mean `sum_k m_k / n`, summed in set order (weights 0.5 and 0.5 in the
  what-if below).
- The std is `sqrt(sum_k w_k^2 std_k^2)`, for independent runs.
- Meta fields (time edges, mesh descriptors), equal across the set, are
  the first kernel's.
- The no-kernel share is computed on the pooled support: an element
  counts as tallied when any kernel tallied it. Each kernel's own share
  is recorded (`values.per_kernel`), never refused.
- One binding per kernel (`members`, record kind `fixed_source_binding`,
  each kernel alone, without the share refusal) serves the per-kernel
  evaluations.

**Per-kernel V6 rows** (reported, not gated). With a set on
`source.mesh` and a primary policy that has a binned form, `run_tfm`
solves the primary again for each kernel alone. It uses the primary's
operator configuration and every replica, with shapes as the primary's.
The results go to npz `kernel_set_K[kernel, replica, omega, detector,
mode]` and to the manifest's `reporting.kernel_set`:

- `identity_per_kernel`: the full V6 row of each replica;
- `kernel_check_per_kernel`: the kernel check per band, with npz
  `kernel_set_kernel_check_K`;
- `Lambda_c_op_s_per_kernel`;
- `kernel_mean_vs_pooled_kernel_mean`: each Kbar_kappa against the
  pooled kernel's replica mean, by `systematic_spread`;
- `rel_se_ker_per_observable_per_band`;
- per kernel, its npz sha256, its share and its backward error.

The V6 gates, the kernel check, the band's point estimate and the claim
band use the pooled kernel. The per-kernel solves' backward errors, the
kernel-check solves' included, enter the `backward_error` gate.

**The `no_kernel_share` gate over both bindings.** The V6 gate takes the
pooled-support share of a set, with each kernel's share under
`per_kernel`. With a `source.fixed_source` and a cross binding, the gate
is the maximum over both (the cross binding's shares under
`cross_mesh`). With only a cross binding, it gates that one
(`binding: reporting.cross_mesh.fixed_source`).

**The band** (card C3; owner decision (4), Q4). P4's rule "never folded
into sigma" (`uncertainty.EXCLUDED`, `binned_kernel`: one fixed-source
run) changes for the band, for a binned primary with a kernel set of at
least two kernels on `source.mesh`. Per point (omega, detector, mode) of
the primary:

- Kbar_kappa is the replica mean of K with kernel kappa alone;
- `se_ker = sqrt(sum_kappa |Kbar_kappa - mean_kappa Kbar|^2 /
  (n_kappa (n_kappa - 1)))` in the complex plane, which is
  `|Kbar_1 - Kbar_2| / 2` for two kernels (`uncertainty.kernel_set_se`);
- half-width = `k_stat sqrt(se_rep^2 + se_ker^2) + sys`, where se_rep is
  the replica se with the pooled kernel. `sys = |pooled - mean|` for
  omega strictly above `pooled_bias_above_rad_s`, and 0 at and below
  (`k_stat` 2 and 100 rad/s in the TRIGA cases).

The pooled kernel is the point kernel. se_ker is added in quadrature
with se_rep, and the systematic term linearly, as in P5. The claim band
still compares replica means, which use the pooled kernel. The band
record carries `kernel_term`: `uncertainty.KERNEL_TERM` with the owner
decision and the rule it supersedes, the kernel ids and the set id, and
`se_ker/se_rep` and `se_ker/|mean|` per observable and band. The npz
adds `stats_band_se_ker`, `stats_band_se_ker_over_se_rep` (omega,
detector, mode), `stats_band_kernel_K_mean[kernel, omega, detector,
mode]` and `stats_band_kernel_ids`. The replica statistics themselves
(`field_stats`, `kernel_uncertainty`, `stats_K_*`) still exclude the
kernel term. Without a source-mesh kernel set the band is computed as in
P5. A set bound to the cross mesh gives no per-kernel solves and no
kernel term, because the band is the primary's.

**New outputs.**

- npz: `kernel_set_K`, `kernel_set_ids` and `kernel_set_kernel_check_K`;
  the four `stats_band_*` arrays above.
- manifest: `inputs.fixed_source` of a set (`kernel_set` with each
  kernel's id, path, npz sha256 and P1 checks; `pooled_kernel`;
  `binding`; `members`); `inputs.cross_mesh_fixed_source` (the cross
  binding's record and fallback sensitivity); `reporting.kernel_set`;
  `reporting.statistics.band.kernel_term`; and
  `reporting.cross_mesh.fixed_source`, which records the cross binding's
  id, kernel and use.

**Backward compatibility** (card C4). The runs of record are in
`00runs/tfm_c/2026-10-06/p7b3-r1/`. They ran on owl at 12 threads
(`evidence/commands.log`), from the worktree at `c57c81b` plus a tracked
diff whose sha256 is `cb9cd429…` (`evidence/code/`). The doc writer
checked that this diff is byte for byte `git diff c57c81b 79aca6a`.
The cases' configs and register are the committed ones.

- A: exit 0 in 64.2 s with a peak RSS of 0.73 GiB. Its 66 npz arrays
  equal `00runs/tfm_c/2026-10-05/p5-r6/A`'s bitwise except
  `source_sha256` (`case_sha256` `e0b6f032…`, `physics_sha256`
  `7848af58…`). Apart from provenance fields (time stamp, wall time,
  RSS, hashes, repo), the manifest differs only in the register's
  run-root path (`evidence/compare_p5r6_vs_p7b3r1_A.json`, 64 arrays
  compared besides the two provenance hashes; doc-writer `d01`). It
  has 33 candidates, none unregistered.
- R1: exit 0 in 840 s with a peak RSS of 2.17 GiB. Its 65 npz arrays
  equal `00runs/tfm_c/2026-10-04/p5-r5/R1`'s bitwise except
  `source_sha256` and `case_sha256`. `physics_sha256` is unchanged
  (`fc1a3233…`). `case_sha256` is `cdbea285…` against `f446e2af…`: the
  R1 config was re-pinned from register `c7c920f0…` to `6c27b338…`
  (`502693c`) after `p5-r5`. The pre-P7b3 loader (`c57c81b`) gives
  `cdbea285…` on the same config (doc-writer `d06`; implementer
  `evidence/hashes_c57c81b.txt`). Apart from provenance fields, the
  manifest differs only in the register's path and sha256
  (`evidence/compare_p5r5_vs_p7b3r1_R1.json`). The candidate list is
  equal, 41 candidates, none unregistered.
- The other workflows ran from master `8da6402` (a `git archive` copy)
  and from the new code, at 6 threads (`workflows/`): four `run_case`
  cases, `verify_review`, three `run_noise` examples and the V5
  `run_tfm` case. All 9 exit 0 on both trees. Every npz array is
  bitwise equal except `source_sha256`. The manifests and resolved
  configs differ only in absolute code-tree paths
  (`workflows/compare_master_vs_new.json`). The V5 `case_sha256` and
  `physics_sha256` are unchanged (`2e910dee…`, `dcee11b9…`).
- Suites (the implementer's runs at 6 threads,
  `evidence/pytest_{native,haswell,wheel}.txt`): native, Haswell and the
  installed wheel each give 3175 passed, 42 skipped, 3 xfailed and
  1 failed. The failure,
  `tests/test_tfm_c_p1.py::test_registry_keys_and_refused_triples`, has
  existed since P7 (`702cac3`). The P1 test's `REGISTERED` set lacks the
  producer `TFM_C_CE_FIXED_SOURCE`, and `c57c81b` fails it too. The test
  author updates it in this phase.

**What-if** (scratch, **not of record**). This is case A with
`source.fixed_source` set to the p7-r1 mesh-A set {`fs701`, `fs702`}
(P3 build; both pass P1 on A) and everything else as in
`triga_p3_A.yaml`. Its config copy is
`p7b3-r1/evidence/smoke/whatif_A_set.yaml`, and its output is in the
implementer's scratch
`00runs/tmp/TASK-20261002-02/P7b3/implementer/1/whatif/A_set/`. It is
neither the P7c case nor a planned configuration, since case A
keeps its P2 kernel (Q3). Its numbers are read from that output by
doc-writer `d02` and `d03`.

- The run exits 0, and every V6 gate passes. Every binding check passes,
  `kernel_set_*` and `pooled_kernel_containment` included.
- Kernel check (pooled kernel): 1.69e-6 (omega <= 10 rad/s, limit 1e-4)
  and 1.51e-4 (omega <= 100 rad/s, limit 2e-3). Per kernel: 1.65e-6 /
  1.73e-6 and 1.49e-4 / 1.53e-4.
- No-kernel share on the pooled support: 0. Per kernel: 4.5e-7 (`fs701`,
  one replica) and 0.
- Per-kernel backward error: at most 1.96e-15.
- se_ker/se_rep, maximum over observables per band (1e-2..1e-1 through
  1e3..1e4 rad/s): 5.6e-5, 2.7e-4, 2.3e-3, 2.3e-2, 0.34, and 1.08.
  se_ker/|mean| is at most 4.4e-4 (1e3..1e4).
- The kernel term widens the half-width by factors of at most 1.000003
  below 10 rad/s, 1.0003 in 1e1..1e2, 1.052 in 1e2..1e3 and 1.47 in
  1e3..1e4 rad/s.
- Each Kbar_kappa departs from the pooled kernel's replica mean by at
  most 3.2e-4 (`kernel_mean_vs_pooled_kernel_mean`).
- The doc writer's hand recomputation from the npz (`d03`):
  `|Kbar_1 - Kbar_2|/2` from `kernel_set_K` equals `stats_band_se_ker`
  to 1.3e-16 relative to its maximum. The half-width
  `2 sqrt(se^2 + se_ker^2) + sys` equals `stats_band_half_width` to
  1e-19, relative to its maximum.

**Judgment calls by the implementer** (its scratch record
`00runs/tmp/TASK-20261002-02/P7b3/implementer/1/PROGRESS.md` and
`79aca6a`). The card states the rules; these are the implementer's
definitions or readings of them. The last two are its questions for the
verifier.

- **Equal histories.** A kernel's histories are particles per batch x
  batches of its statepoint budget. The whole budget except the seed
  must also be equal. A kernel without a recorded budget is refused.
- **Tally layout.** One layout means one producer key, one field layout
  (each field's name, mesh, dims, keys, kind and dtype) and one
  `tallies.xml` sha256. The sha256 comes from the manifest's
  `run_inputs_sha256`, else from the kernel run's `run_info` inputs,
  with the `run_info` file re-verified against the sha256 its manifest
  records. An unknown `tallies.xml` is a refusal.
- **Pooled-containment tolerance.** `sum A = M0` holds to the larger of
  1e-12 and the kernels' own containment limits; the bounds to the P1
  1e-10. For CE kernels the limit is 1e-12. Only the MG fixed-source
  producer carries a looser, roundoff-derived limit.
- **The cross binding in the share gate.** The card defines the V6
  `no_kernel_share` gate for "the binding". With two bindings, the
  implementer gates the maximum over both.
- **Per-kernel evaluation of the primary only.** Per-kernel solves cover
  the primary's replica operators, not the variants, the cross-mesh
  operator or the pooled and leave-one-out estimates. se_ker is
  therefore a term of the primary's band. A cross-mesh set gets neither
  per-kernel rows nor a kernel term, and the R1 case of record will
  carry two extra evaluations of its primary.

The implementer listed 31 mutants of the new logic before any run
(L1-L8 loader and schema, K1-K13 kernel set, W1-W10 workflow and band)
for the test author's CI tests (card C5).

**Doc-writer checks** (`00runs/tmp/TASK-20261002-02/P7b3/doc-writer/1/`):

- `d01_c4.py`: the C4 npz and hash comparisons above;
- `d02_whatif.py`, `d03_band_hand.py`: the what-if values and the hand
  recomputation of the band;
- `d04_loader.py`, `d05_two_bindings.py`: the loader refusals, the CLI
  exits and the hash behavior on the implementer's synthetic smoke
  inputs (YAML copies edited in `d04/`);
- `d06_hashes.py`: the config hashes under `c57c81b` and `79aca6a`;
- `d07_p7_whatif.py`: the P7 what-if kernel spread ("P7" above).

Not run by the doc writer: the TRIGA cases themselves, which the verifier
reruns, and the test suite.

**Remaining.** P7b1 ("OpenMC secondary clock" above), P7b2 and P7b4,
then P7c with the R1 case of record
(`source.fixed_source` the new R1 set, `reporting.cross_mesh.fixed_source`
the new A set, the band with the kernel term) and the register (card
P7c, E7-E9).

### P7b4: tools for the build of record, neutrality and the convention measurement (commits `095664d`, `a3680f8`)

P7b4 prepares P7c. It teaches `tools/tfm_c.py` the build of record of
P7b2 ("OpenMC fork build `tfm-tallies-p7b`" above), shows that the build
is neutral on the TRIGA inputs, and measures (d), the effect of the new
convention on the P3 eigenvalue moments. The card sections are "P7b4"
(the base text) and "P7b4 addendum" (2026-10-09, written before any
P7b4 code); where they differ, the addendum governs.

- **Commits** on `tfm-c`, base `be58928`:
  - `095664d` (feat): `tools/tfm_c.py` (+1805/-26), `tfm/readers.py`
    (+21/-4, the version-2 CE kernel entry) and `tfm/validate.py`
    (+255/-1, `_check_ce_v2` and `load_build_link`);
  - `a3680f8` (fix): `tools/tfm_c.py` (+34/-1), the owner's N2
    reclassification (below).
- **Runs of record:** `00runs/tfm_c/2026-10-09/p7b4-r1/`. Transport ran
  on tnas at 12 threads (about 46 min of the 3 h cap); exports and
  comparisons ran on owl. The records are in `records/`:

  | record | file | sha256 | tool (`tools/tfm_c.py`) |
  |---|---|---|---|
  | N0 | `records/n0/n0.json` | `da6be9ed…` | `b4dff47c…` (`095664d`) |
  | D3 neutrality (N0 + N1) | `records/neutrality/manifest.json` | `bb97be3b…` | `b4dff47c…` |
  | X0 | `records/x0/x0.json` | `02a777d5…` | `b4dff47c…` |
  | N2, first record | `records/classification/classification.json` | `b4f76f3a…` | `b4dff47c…` |
  | N2 after the owner's decision | `records/classification_r2/classification.json` | `6b8ef3e8…` | `05d6f76c…` (`a3680f8`) |
  | N3 and the D4 record | `records/convention/manifest.json` (arrays `f54de26a…`) | `1d8ffaac…` | `05d6f76c…` |

- **Sources:** these records and the run records they cite, the
  commits, and `--help` of every subcommand. The implementer's record
  (`00runs/tmp/TASK-20261002-02/P7b4/implementer/1/PROGRESS.md`) was
  checked against the record files (doc-writer).

**The tooling (D1-D5).**

- **The opt-in names** (addendum G-2, G-3).
  - The element is
    `<secondary_birth_inheritance>true|false</secondary_birth_inheritance>`,
    a child of `<settings>`, in lower case.
  - The statepoint root attribute `secondary_birth_inheritance` is an
    int8, read with h5py; `> 0` means on. A statepoint without it is not
    of the build of record and is refused wherever the tool expects that
    build.
  - The `.venv` openmc Python (0.16.1.dev53+g1f95c65b9, the P3 build's)
    does not know the setting: `openmc.Settings` drops the element. The
    tool therefore adds the element as one line of text and never passes
    such a settings.xml through `openmc.Settings`.
- **The one-element rule** (D1, D2, D3). The final settings.xml is its
  source file plus exactly one added line
  `<secondary_birth_inheritance>X</secondary_birth_inheritance>` (X
  `true` or `false`; difflib: 1 insertion, 0 deletions, any indentation).
  Its ElementTree equals the source tree plus that one child of the root,
  with no attributes, children or other text (C14N compared). The tool
  checks it before writing and again on the bytes read back, and records
  the diff.
- **The pins** (D1).
  - The build record `00runs/tfm_c/2026-10-08/p7b2-build/build_record.json`
    is pinned by a constant sha256, `8356a9ce…`
    (`BUILD_RECORD_SHA256` in `tools/tfm_c.py`,
    `BUILD_LINK_BUILD_RECORD_SHA256` in `tfm/validate.py`).
    `--build-record PATH` is required and its file must have that sha256.
    A new build
    record (P7b2's rename rule) therefore needs a code change
    (implementer's note).
  - From the record the tool takes the executable `fedd2d93…`, the
    libopenmc `5bf20918…` (`sha256.prefix_bin`, `sha256.prefix_lib`) and
    the printed commit `407ddfefc…` (`branch_head`). It refuses a record
    whose `openmc_v_prefix` prints another commit, or whose opt-in
    element has another name.
  - `generate` copies the three values into the spec, so `run` on tnas
    needs no build record (`00runs/` is not synced). `run` hashes what it
    executes: the executable, the libopenmc that `ldd` resolves in the
    run's own environment, and the commit printed by `--version`. It
    refuses any other value.
  - The neutrality and eigen-rerun wrappers make the same pre-run check
    and also require `OMP_NUM_THREADS=12` and the ENDF/B-VII.1 library
    `2789cb61…`. After the run they compare the binary that the run
    recorded with the pins. `fixed-source run` requires
    `OMP_NUM_THREADS` to be set and records it, as in P7.
- **The version-2 CE kernel** (D1).
  - `fixed-source generate` now writes version-2 specs only. It takes
    `--birth-inheritance on|off` and `--build-record PATH`, both
    required. The spec records the flag
    (`secondary_birth_inheritance`, a bool), the one-element diff
    (`settings_opt_in`) and `expected_build` (the build record and the
    three pins). A version-1 spec (p7-r1) keeps the P7 rule: the build
    must be the source exports'.
  - `fixed-source export` of a version-2 run refuses a statepoint that
    has no attribute or whose attribute differs from the spec's flag. It
    records the attribute (`statepoint_opt_in_attribute`).
  - The export's convention notes (since `525c935`, TASK-20261011-01
    H3; REV-525e8dd-01, REV-702cac3-01): the `note` of
    `per_time_bin_edges_B` (also under `containment`) and of
    `secondaries` follow the kernel's version and flag. The export
    code changes only these strings (the diff of `525c935`).
    - Version 1 (P7, the P3 build): the P7 notes, byte for byte. An
      (n,xn) secondary restarts `p.lifetime()` but not `p.time()`, so
      its tau < t and it can only push M1 below the lower bound.
    - Version 2: the build of record keeps the lifetime clock of (n,xn)
      and split neutrons whatever the opt-in (P7b1; P7b2, "The
      opt-in"). The notes say that their tau equals t, as for the t = 0
      source neutrons, so they do not push M1 below the lower bound,
      and give the flag's effect: on, a secondary takes the birth point
      and cell of the source neutron that started its chain (MeshBorn
      is that neutron's element); off, its own (the element of the
      (n,xn) or split site). The secondaries note adds that
      `secondary_neutrons_per_source_neutron` = (n,2n) + 2 (n,3n) +
      3 (n,4n) counts MT 16, 17, and 37 only, not the other reactions
      with a neutron yield > 1 (e.g. MT 24, 41, and 5 in the TRIGA
      nuclides; REV-702cac3-01). The tally `fs_nxn` still scores
      (n,2n), (n,3n), and (n,4n) only: tallying the others would need
      new transport runs (card question Q11, default "note only").
    - Decided after the results (owner, 2026-10-12, on the first H3
      implementation). The card's B121 rule kept the P7 notes for a
      version-2 kernel with the opt-in off ("inheritance off, today's
      note"). Those notes are false on the build of record, and the
      owner chose the notes above (Q-H3-2, variant B). The card did not
      say which versions carry the B113 sentence, while B121 keeps the
      version-1 notes byte for byte; the owner put it on version-2
      notes only (Q-H3-3).
    - The six version-2 kernel manifests of `p7c-r1` (`pilot`,
      `fs_seed701`, and `fs_seed702`, each `export_A` and `export_R1`;
      opt-in on) were exported before `525c935` and keep the P7 notes,
      which do not describe their build. They are not rewritten: the
      build link pins the four production manifests by sha256
      (`p7c-r1/build_link/manifest.json`, `kernels`). Their numbers do
      not depend on the notes.
  - Registry: `TFM_C_CE_FIXED_SOURCE_V2` = (`TFM-C P7`,
    `ce fixed-source kernel`, 2), with the layout of version 1.
    `_check_ce_v2` requires the manifest's `build_record {path, sha256}`
    (the file's sha256 when it is on disk) and a bool
    `secondary_birth_inheritance` equal to the recorded attribute. With
    the run spec verified, the spec must be a version-2 spec with the
    same flag and build record, and the run's binary its expected build.
    Version 1 (the p7-r1 kernels) still reads and is still refused by
    containment.
  - Preview (implementer's scratch, `smoke/fsgen701`, not of record):
    a version-2 generate for seed 701 writes `source.h5` (`81caf3b3…`)
    and `tallies.xml` (`169de19b…`) equal to p7-r1's, and a settings.xml
    equal to p7-r1's (`aa0a33a3…`) plus the one line (doc-writer
    recheck of the hashes). A re-export of p7-r1's `fs_seed701` run with
    the P7b4 code gives npz files equal to p7-r1's `export_R1` and
    `export_A` (`v1reexport/`, same scratch).
- **D2, `eigen-rerun generate|run|export`.** A wrapper around the
  unchanged `tools/tfm_b_p3.py`:
  - `generate` runs `tfm_b_p3.py generate` into a fresh run directory and
    refuses unless the four inputs equal the reference run's
    `inputs_sha256` (`--reference-run-dir`, reprov `eig_seed1`). It then
    adds the element and rewrites `tfm_b_spec.json` atomically. The JSON
    diff against generate's spec (kept as `tfm_b_spec.generate.json`) is
    exactly two paths, `inputs_sha256.settings.xml` and
    `settings_opt_in`, and is recorded;
  - `run` makes the pre-run check, runs `tfm_b_p3.py run` (tnas), then
    the post-run check and the attribute check;
  - `export` (owl) checks the copied-back run directory, runs the
    unchanged `tfm_b_p3.py export` and writes the wrapper record last.
- **D3, `neutrality generate|run|n0|manifest`.** `generate` copies the
  clean-base or the born inputs byte for byte, with the element
  (`--birth-inheritance on|off` and the build record) or without it
  (`none`, the P3 build, for N0). `run` makes the pre-run check, runs
  `tools/tfm_b.py run`, then the post-run and attribute checks. `n0`
  writes the N0 record, and `manifest` writes the D3 neutrality manifest
  from N0 and the four N1 runs, last.
- **`compare-exports`** (X0), **`classify`** (N2) and **`convention`**
  (N3 and the D4 record) run on owl with no transport. `classify` requires
  `--x0` (argparse and the function; T8, card TASK-20261124-03 P4,
  `8ad86144`): without the X0 record the old export is not bound to the
  X0 reading. It was optional before, and both N2 records of record carry
  `x0` (the implementer's precheck).
- **D5, `build-link`** writes the build-link record (kind
  `tfm_c build link`, phase `TFM-C P7b`). `validate.load_gate_record`
  dispatches that kind to `validate.load_build_link`, so
  `python -m msrnoise.tfm --gate-record` and `run_tfm`'s
  `source.gate_records` take it unchanged. The loader returns a
  `GateRecord` that covers the build of record and pins the kernel
  manifests. It refuses the record unless:
  - its sha256 equals the pin;
  - the build record is `8356a9ce…` (and its file, when on disk, has
    that sha256 and names the record's build);
  - the cited D3 manifest has its recorded sha256, passed, and names
    the record's build (executable, libopenmc, build record, printed
    commit) and the clean-base reference `d8c9a539…`;
  - the cited D4 record has its recorded sha256 and the verdict
    "P3/P5 stand";
  - `secondary_birth_inheritance` is a bool;
  - every pinned kernel manifest is on disk with its sha256, is a
    version-2 CE kernel, and carries the record's build record, opt-in
    and build.

  `_compatibility` then links these kernels and the reprov exports of
  `gates_v2_p3` through the common reference `d8c9a539…`. Since DM7b
  (2026-12-09, owner: "yes, store relative paths") `build-link` stores the
  paths of the build record, neutrality, convention, kernels, and an
  absolute clean-base statepoint as
  `00runs/...` when the output lies under the same root, and the loader
  resolves a missing recorded absolute path by its `00runs/` tail; the
  record of record `p7c-r1/build_link` keeps its absolute paths
  (`docs/DATA_MANAGEMENT.md` 7.9). P7b4 writes no
  build-link record of record; P7c does (E6). The implementer's loader
  smoke tests (scratch `smoke/t1`, not of record) load a good record and
  refuse the verdict "rerun", a wrong reference, an opt-in mismatch, a
  wrong commit, a wrong build-record sha256, no kernels and a failed
  neutrality.
- **What `convention` refuses** (implementer's note). It refuses inputs
  of the wrong kind, an X0 reading other than bitwise or E, an "old"
  export that does not follow the X0 reading, exports other than those
  N2 classified, and replica sets that are not five distinct seeds. It
  records, but does not refuse, the N0, D3 and N2 passes: its verdict
  reads only the N3 rule and the P1 check of the on export. A failed N2
  record therefore does not stop `convention`; the preregistered rule
  makes N2 a stop for the phase, not for the tool. `build-link` refuses
  a D3 manifest that did not pass and a D4 verdict other than
  "P3/P5 stand".

**R-BANK** ("the final source bank is bitwise equal", addendum). Both
statepoints have a `source_bank` of 10000 sites with the same dtype (the
84-byte, 8-field file type with `r`, `u`, `E`, `time`, `wgt`,
`delayed_group`, `surf_id` and `particle`, unchanged since the P3
build), their `tobytes()` are equal in
file order, and neither has a `birth_mesh_bin` dataset. Attributes, other
datasets and file bytes are not compared. The four new `SourceSite`
fields are memory only, so a statepoint cannot show them.

**N0, host control** (`records/n0/n0.json`; tnas, 12 threads, the P3
prefix: executable `c9cf7cfe…`, libopenmc `d02cc69b…`, printed commit
`1f95c65b9…`; the clean-base inputs byte for byte, no element; 137.2 s;
statepoint `aa720a44…`). Every reference of record ran on owl at 36
threads, so N0 tests the host and the thread count alone.

- R-BANK against the clean base `d8c9a539…`: bitwise.
- `k_combined` 0.9947313581055552 against 0.9947313581055373: 1.81e-14
  relative (class E, limit 1e-12).
- `ifp-denominator`, `ifp-beta-numerator` and `ifp-time-numerator`:
  equal (0.0).
- Recorded, not gated: the `k_combined` standard deviation differs by
  4.31e-11 relative.
- **Pass**, so N1 and N2 keep the references of the base text.

**X0, exporter control** (`records/x0/x0.json`; owl, no transport). The
tfm-c `tools/tfm_b_p3.py export` of the reprov seed-1 statepoint
(`a82e2592…`), reprov's own step-3 command, into
`p7b4-r1/x0_reprov_seed1/export`. Every one of the 65 arrays of the npz
and of the h5 is bitwise equal to reprov's, and both files are equal
(npz `d6e4da7e…`, h5 `47070937…`). **Reading: bitwise**, so "old" for N2
and N3 is the reprov export (manifest `9c5a9111…`), as P5 binds it.

**N1, neutrality** (`records/neutrality/manifest.json`; tnas, 12
threads, the build of record; four runs of 135-144 s: the clean-base and
born inputs, each with the opt-in off and on). All 40 gated criteria
pass, and the manifest's `pass` is true.

- R-BANK: all four banks are bitwise equal to the clean base
  (`d8c9a539…`), the two born runs also to the P3 born run
  (`ea35cee7…`), and each on run to its off run.
- `k_combined` within 1.61e-14 of its reference; `beta_eff`,
  `ifp-denominator` and `ifp-beta-numerator` equal (0.0).
- Lambda = `ifp-time-numerator / (ifp-denominator x k_combined)`:
  Lambda(new)/Lambda(ref) - 1 = +1.3758e-8 in all four runs, inside
  [-1e-12, 1e-4] (QD2). This is the clock (CLK) alone: (n,xn) copies now
  continue the clock and add time. The P7b fact-10 estimate was about
  1e-7.
- On vs off: every IFP score equal within 1.30e-16, `k_combined` within
  4.24e-15. The opt-in does not touch the clock.
- Born tally 2 (`[DelayedGroupBorn(0..6), MeshBorn, Mesh]` x nu-fission):
  off against the P3 born run, per bin, 1.21e-15; on, summed over
  MeshBorn, 6.22e-16 per (born type, Mesh bin), and summed over both
  6.17e-16 per Mesh bin; on vs off summed over MeshBorn 4.15e-16.
  Recorded: the opt-in re-attributes a share of 6.24e-5 of the tally
  between its bins (`sum|on - off| / (2 sum off)` over the (born type,
  MeshBorn, Mesh) bins).

**N2, the seed-1 reruns** (eigen-rerun; tnas, 12 threads, the build of
record).

- Runs: the reprov seed-1 inputs regenerated byte for byte (four inputs
  equal to reprov's `inputs_sha256`) plus the element, `false` or `true`
  (one added line each; spec JSON diff the two paths). Off: 707.6 s,
  statepoint `337de074…`; on: 703.2 s, statepoint `cd9940b5…`. The
  attribute equals the flag in both (int8 0 and 1).
- Exports (owl, the unchanged `tfm_b_p3.py export`): manifests
  `5e3eff98…` (off) and `48a69379…` (on). `python -m msrnoise.tfm` on
  each exits 0 with 0 refusals and 0 warnings (P1 records `6ff41f00…`,
  `c6aee457…`).
- R-BANK: off against reprov seed 1 (`a82e2592…`) bitwise; on against off
  bitwise.
- Status-3 columns: 0 on A and R1, old, off and on. Seed 1 has none at
  P3 (G-15), so this record has no power (QD3).
- **The classification.** Every exported array family has a class fixed
  in the addendum before any run: E (equal, `max|d|/max|old| <= 1e-12`),
  M (CLK monotone, `new >= old - 1e-12 x max|old|`), R (recorded) or
  bitwise. The DelayedGroupBorn rows are E in both conventions, because
  in the TRIGA deck the tag copy cannot act (no delayed-born (n,xn), no
  splits) and K8 is multigroup only; any DGB difference is a stop.
- **First record** (`classification`, `b4f76f3a…`): 144 gated checks,
  138 pass, **6 fail; stop**. The six are the `*_std` arrays of the
  three global tallies, in both arms:

  | array | off vs old | on vs off | class E limit |
  |---|---|---|---|
  | `decay_rate_std` | 3.37e-12 | 2.44e-12 | 1e-12 |
  | `delayed_nu_fission_global_std` | 2.44e-12 | 2.33e-12 | 1e-12 |
  | `k_combined_std` | 3.87e-11 | 5.06e-11 | 1e-12 |

  Everything else passes. Every mean is E (largest 1.24e-14,
  `decay_rate_mean`, off vs old); every M check passes (the IFP time
  numerator rises by 1.3758e-8 relative); all 41 gated DelayedGroupBorn
  rows pass (largest 1.93e-13); both banks are bitwise. The largest
  gated E value of the other std arrays is 1.93e-13 off vs old
  (`bt_absorption_mom_std`) and 2.13e-13 on vs off
  (`inverse_velocity_std`). (The card's execution record gives
  "mesh-tally std <= 1.9e-13"; that is the off-vs-old value.)
- **The preregistered rule** (addendum, "Array classification"): the
  row "`k_combined_mean`, `k_combined_std` | statepoint | E | E"; the row
  "every `*_std` | as its mean | E where the mean is E | E where the mean
  is E; elsewhere R"; and "An array or slice that fails its class is a
  stop."
- **Implementer's reading** (not a gate): roundoff of the variance
  estimator `sqrt((S2/n - m^2)/(n - 1))` under another summation order,
  amplified where the relative se is small. On vs off is the same host,
  threads and build, and N0 on the P3 build shows a `k_combined` std
  difference of 4.31e-11 between tnas and owl.
- **Owner decision, 2026-10-09, after the results** (AskUserQuestion,
  "Record these 3 only"): `k_combined_std`, `decay_rate_std` and
  `delayed_nu_fission_global_std` move from class E to class R
  (recorded), in both arms. The original class and the values above are
  kept as history. Every other N2 check stays gated, the mesh-tally std
  arrays included, and N3 runs as preregistered.
- **The fix** `a3680f8`: `N2_RECORDED_STD` names the three keys exactly,
  and `_reclassified` keeps the original class E, the limit and the
  pass. No other class changes.
- **Second record** (`classification_r2`, `6b8ef3e8…`; the same exports,
  no transport): **pass**, 138 of 138 gated checks (144 less the three
  arrays in two arms: 109 E, 15 M, 14 bitwise). The three arrays are
  recorded as "R (was E)" with the values above (3.3749e-12, 2.4420e-12;
  2.4378e-12, 2.3345e-12; 3.8748e-11, 5.0616e-11). The first record is
  kept.

**N3, the (d) measurement and the rerun rule**
(`records/convention/manifest.json`; owl, 12 threads, 165 s, no
transport).

- Delta_on = Q(new, opt-in on) - Q(reprov seed 1), and Delta_off the same
  with the opt-in off (the clock alone, reported). The configuration:
  pooled grouping, critical normalization, `two_moment` kernels with own
  shapes, element delayed kernels, on A and R1; K at the 61 reporting
  points for modes `nu` and `src` and detectors births and production.
- se: the 5-replica standard error of the same quantity and
  configuration over the reprov exports, `sd(ddof 1)/sqrt(5)`; for K the
  complex se per point.
- **Rule** (preregistered; Q5: the on arm is judged): P3 and P5 stand iff
  every |Delta_on| <= 0.1 se, for K the complex |Delta K| <= 0.1 x the
  complex se at every point and observable, on both meshes, and the P1
  check of the on export does not refuse.

| mesh | quantity | old | Delta_on | Delta_on/old | se | \|Delta_on\|/se | \|Delta_off\|/se |
|---|---|---|---|---|---|---|---|
| A | k_TFM | 0.99495 | -1.11e-16 | -1.12e-16 | 2.144e-4 | 5.18e-13 | 1.55e-12 |
| A | beta (P3) | 7.247e-3 | -5.26e-9 | -7.26e-7 | 4.641e-5 | 1.13e-4 | 2.80e-13 |
| A | Lambda_TFM (P3) [s] | 5.508e-5 | 3.99e-10 | 7.24e-6 | 6.798e-8 | 5.87e-3 | 8.05e-6 |
| A | Lambda_c^op [s] | 5.480e-5 | 3.97e-10 | 7.24e-6 | 6.202e-8 | 6.40e-3 | 8.78e-6 |
| A | Lambda_IFP [s] | 5.119e-5 | 7.04e-13 | 1.38e-8 | 3.254e-7 | 2.16e-6 | 2.16e-6 |
| A | K (max over 244 points) | | | | | 3.89e-3 | 7.11e-6 |
| R1 | k_TFM | 0.99495 | 0 | 0 | 2.144e-4 | 0 | 0 |
| R1 | beta (P3) | 7.256e-3 | -1.62e-7 | -2.24e-5 | 4.634e-5 | 3.50e-3 | 7.49e-14 |
| R1 | Lambda_TFM (P3) [s] | 5.181e-5 | 4.65e-10 | 8.97e-6 | 7.853e-8 | 5.92e-3 | 6.65e-6 |
| R1 | Lambda_c^op [s] | 5.155e-5 | 4.62e-10 | 8.97e-6 | 7.437e-8 | 6.22e-3 | 6.99e-6 |
| R1 | Lambda_IFP [s] | 5.119e-5 | 7.04e-13 | 1.38e-8 | 3.254e-7 | 2.16e-6 | 2.16e-6 |
| R1 | K (max over 244 points) | | | | | 1.82e-2 | 1.59e-5 |

- K maxima: A on arm 3.89e-3 (births, nu, 1259 rad/s); R1 on arm
  1.82e-2 (production, src, 5012 rad/s; the four observables agree to
  three digits). Off arm at most 1.59e-5 (R1, production, src,
  7943 rad/s).
- The off arm, the clock alone, is at most 1.6e-5 se. The on arm adds
  the birth re-attribution: Lambda_TFM and Lambda_c^op rise by 7.24e-6
  (A) and 8.97e-6 (R1) relative, and the R1 beta falls by 2.24e-5
  relative. Lambda_IFP depends on no born filter, so both arms move it
  by +1.38e-8, the N1 value.
- P1 checks of both exports: 0 refusals, on the command line and in
  process.
- **Verdict: "P3/P5 stand"**, failed: none. The largest |Delta_on|/se is
  1.82e-2 against 0.1.
- The claim band recomputed with the Delta (reported, not gated; P5's R1
  case `p5-r5/R1`): [0.01, 31.6] rad/s, 36 points, as recorded. It is
  unchanged with the R1 side shifted and with both sides shifted (the A
  side approximately: the A binned kernel is not recomputed).

**What P7c may now do.** The verdict is the one P7c needs (card: P7c
starts only on "P3/P5 stand"), so P3 and P5 stand and are not rerun. P7c
runs on the build of record with the opt-in on:

- `fixed-source generate --birth-inheritance on --build-record PATH`
  (the P7b2 build record) from the five reprov exports, for the pilot
  (seed 700) and seeds 701 and 702 on A and R1;
- `fixed-source run` on tnas with the build of record by its full path;
- `fixed-source export`, which writes version-2 kernels;
- `build-link` with the D3 manifest (`records/neutrality`) and the D4
  record (`records/convention`) of this phase, pinning the four kernel
  exports (E6);
- the R1 case of record through `run_tfm` with the build-link record in
  `source.gate_records` (E7).

The register's `secondary-convention` entry (E8) carries the N3
magnitude above.

**Independent tests (test author; commits `ce633cc` and `bee5669`).**
Sources: the commits and the test author's records in
`00runs/tmp/TASK-20261002-02/P7b4/test-author/1/` (`PROGRESS.md`,
`mutation_final.json`, `mutation_ci_*.json`, `mutation_round1.json`,
`mutation_r1_*.json`, `final_*.log`, `r1_full_*.log`, `full_n3.log`,
`ci_like.xml`).

- **`tests/test_tfm_c_p7b4.py`**, new: 293 tests at `ce633cc`, 303 at
  `bee5669` (doc-writer `--collect-only` at each). Every expected value
  is derived in the module from the card, not read from the code under
  test. It covers:
  - the one-element rule (text and tree rules judged separately), the
    required flag on every subcommand, the build-record pins, and
    `fixed-source run` against a fake OpenMC executable and a stubbed
    `ldd`;
  - the version-2 export's attribute checks, and the 702cac3
    `fixed-source export` path with a stubbed statepoint reader;
  - R-BANK field by field, the E and M classes, the Lambda rule and an
    independent N2 classifier of the addendum table, the three
    reclassified arrays included;
  - X0, the N3 rule on synthetic exports, the D2 wrapper, D3 and N0, the
    build-link refusals one by one, the registry, and `_compatibility`
    with both records.
- **Registry tests retargeted** (`ce633cc`): `tests/test_tfm_c_p1.py` and
  `tests/test_tfm_c_p7b3.py` now register version 2 of
  (`TFM-C P7`, `ce fixed-source kernel`); versions 0 and 3 and the
  phase `TFM-C P7b4` stay unknown. These were the two failures of the
  implementer's suite runs (3838 passed, 2 failed, 46 skipped,
  2 xfailed; card execution record).
- **Real data.** Eleven tests at `bee5669` (nine at `ce633cc`) skip
  without `00runs/`. With it they re-derive:
  - the D3 manifest's reference and commit, the build-record pins and a
    build link over the records of record;
  - N1 from the statepoints and R-BANK of the N2 reruns;
  - N2 from the three exports (the first record's six failures are
    exactly the three std arrays in both arms, and the second record
    passes);
  - X0, and N3 from the convention arrays;
  - since `bee5669`: p7-r1's `coverage_R1/coverage.json` through
    `fixed-source coverage` (`ce_fs_coverage`), with its model
    re-derived, and the convention record's claim band through
    `_claim_band_with_delta`, with its spreads re-derived.

  With `MSRNOISE_P7B4_N3_FULL=1` one of them also recomputes the K
  fields of the five replicas and the two reruns from the seven exports
  and requires them equal to the convention arrays to rtol 1e-12. It
  passed in 204 s (`full_n3.log`, run on an earlier copy of the module).
- **Suites at `ce633cc`** (exit 0, native and
  `OPENBLAS_CORETYPE=Haswell`):
  - the worktree with the data: 4132 passed, 47 skipped, 2 xfailed
    (887 s and 898 s; 7 warnings, the existing P6 ones);
  - a clone without `00runs/`: the test author's 4049 passed,
    129 skipped, 2 xfailed (885 s and 771 s; `final_clone_*.log`) ran
    the module before its last test,
    `test_eigen_rerun_wrapper_without_openmc`, was added. At `ce633cc`
    the r1 verifier's clone gives 4050 passed, 129 skipped, 2 xfailed
    on both kernels (REV-534bfaf-01).
- **Suites at `bee5669`** (native, exit 0; `r1_full_wt.log`,
  `r1_full_clone.log`):
  - the worktree with the data: 4142 passed, 47 skipped, 2 xfailed
    (995 s; the same 7 warnings);
  - a clone without `00runs/`: 4058 passed, 131 skipped, 2 xfailed
    (904 s).

  The module alone, native and Haswell, gives 302 passed and 1 skipped
  in the worktree and 292 passed and 11 skipped in the clone
  (`PROGRESS.md`).
- **CI cost.** With h5py and openmc hidden and no `00runs/`, the module
  runs in about 10-13 s:
  - 9.74 s for 292 tests with 51 skipped (`ci_like.xml`, before the last
    `ce633cc` test was added);
  - 10.03-12.59 s in the 115 CI-like mutant runs of `ce633cc`
    (`mutation_ci_all.json`);
  - 11.91-12.79 s for 303 tests with 56 skipped in the 8 CI-like runs
    of `bee5669` (`mutation_r1_ci.json`).
- **Mutants of `ce633cc`** (`mutation_final.json`; the test file run on
  an export of `a3680f8` with one edit per mutant). There are 115
  mutants, and only one survives:
  - all 77 variants of MD1-MD48 are killed;
  - of the test author's own T01-T43 (38 of them), all are killed except
    T17. T17 is equivalent: the "source already holds the element"
    branch of the tree rule is subsumed by the element count and the
    C14N comparison;
  - an earlier pass left six own mutants alive (T08, T11, T12, T26, T34,
    T39; `mutation_all.json`). The tests were strengthened and all six
    are now killed.
- **CI-like kills.** With h5py and openmc hidden (`mutation_ci_all.json`,
  `mutation_ci_d2.json`), 23 killed mutants die only in the local runs:
  - MD1b, MD2e, MD5, MD6, MD9, MD22-MD24, MD34 and MD41-MD43;
  - T02-T04, T14, T36-T40, T42 and T43.

  The added test `test_eigen_rerun_wrapper_without_openmc` makes MD7,
  MD38 and MD39 die in CI-like runs as well.
- **R73**, the 702cac3 review item 8: removing the `mg-gates` identity
  raise (REV-73dcc18-01). It is killed only by the real-data test
  `test_tfm_c_p6b::test_real_v8_broken_fv_identity_exits_2`, which checks
  the message; a second guard still exits 2 (`mutation_r73.json`).
- **Round-1 repair `bee5669`** (`tests/test_tfm_c_p7b4.py` +249/-10;
  the r1 review's REV-ce633cc-01 to -04). The r1 verifier's surviving
  mutants MD18a, V04, V30, V31, V36, V43, V50, V56, V59 and V60 each get
  a killing test:
  - V04, the N1 on-vs-off leak check of the IFP time numerator: two leak
    cases of the D3 manifest test (REV-ce633cc-01);
  - MD18a: the version-2 build-record check without a run spec;
  - V36: R-BANK's 84-byte itemsize (an 88-byte bank);
  - V43: `eigen-rerun export` refuses an export of another statepoint;
  - V56, V59, V60: the clean-base, reprov seed-1 and born statepoint
    constants against the card values;
  - V30, V50 (coverage) and V31 (claim band): the two real-data tests
    above (REV-ce633cc-03).

  `test_real_x0_is_bitwise` now compares resolved paths
  (REV-ce633cc-04). With the `bee5669` module, all 12 round-1 mutants
  (these ten and the verifier's V57 and V58) are killed locally
  (`mutation_round1.json`). Of the 8 run CI-like
  (`mutation_r1_ci.json`), MD18a, V56, V57, V59 and V60 are killed, and
  V04, V36 and V43 survive: their killing tests skip there.
- **`ce_fs_coverage` and `_claim_band_with_delta`.** At `ce633cc` no
  test called them. Since `bee5669` they have real-data tests only,
  which skip without `00runs/` (and so in CI).

**Review.** Round 1 (2026-10-09,
`.collab/reviews/2026-10-09-tfmc-p7b4-claude__claude-opus-5-5-r1.md`):
approve-with-suggestions, with one suggestion (REV-ce633cc-01) and
nits. The repairs are `bee5669` (tests) and this text (REV-534bfaf-01).
Round 2 (2026-10-09,
`.collab/reviews/2026-10-09-tfmc-p7b4-claude__claude-opus-5-5-r2.md`):
approve; merged into master at `067da3e`.

### P7c1: the P7 rerun on the build of record (run tree `p7c-r1`; no code commit)

P7c1 reruns P7 on the build of record of P7b2 with the birth-inheritance
opt-in on, paired with p7-r1, and produces the four CE kernels and the
build link that P7c2's R1 case of record will bind. The card sections
are "P7c" (the base text) and "P7c addendum" (2026-10-09, written before
any P7c run); where they differ, the addendum governs. The addendum
splits P7c into P7c1 (transport, E1-E6, E10) and P7c2 (the case of
record, the register, E7-E9). P7c1 changes no code: its output is the
run tree.

- **Run tree:** `00runs/tfm_c/2026-10-09/p7c-r1/`, 115 files listed in
  `evidence/sha256sums.txt` (sha256 `525e8dd0…`; `sha256sum -c` passes,
  doc-writer recheck). The date is the local (EDT) date of generation;
  the runs ran on 2026-10-10 UTC.
- **Records** (`evidence/` unless stated):
  - `gates_pilot.json`: the pilot rule;
  - `gates_production.json`: the first evaluation of E1-E5, which
    failed E4 on R1 (history). It also marks E3 `pass: false` on all
    four kernels, with `p1_no_kernel_share_status` null: the P1 binding
    part had not run, because no build link existed yet;
    `gates_production_r2.json` completes it;
  - `gates_e4_r2.json` and `gates_production_r2.json`: E4 and E1-E5
    under the owner's reclassification;
  - `gates_e6.json` (history) and `gates_e6_r2.json`: E6;
  - `p7r1_history.json`: p7-r1's `sha256sum -c` at the start, at the
    stop and at the end;
  - `changes_vs_p7_r1.json` (E10, top of the tree, sha256 `48a9f3c8…`);
  - `build_link/manifest.json` (sha256 `4827a482…`).
- **Sources:** these records, the run records they cite, and the
  implementer's record
  `00runs/tmp/TASK-20261002-02/P7c1/implementer/1/PROGRESS.md`, whose
  numbers were checked against the records (doc-writer).

**Code and pins.**

- The tools ran from a `git archive` of master `b08d278`
  (`tools`, `src`; 58 files, list `evidence/code.sha256`), with
  `PYTHONPATH` set to its `src`. Its `tools/tfm_c.py` is `05d6f76c…`,
  the P7b4 tool of the convention record; `tools/tfm_b.py`,
  `tools/tfm_b_p3.py`, `tools/tfm_provenance.py`, `tfm/validate.py` and
  `tfm/readers.py` have the sha256 the addendum names (H-1). Master moved
  during the runs (`15c34b8`, nothing under `tools/`, `src/msrnoise/tfm/`
  or `configs/tfm/`); the runs used the snapshot.
- The build of record, from the P7b2 build record `8356a9ce…`:
  executable `fedd2d93…`, libopenmc `5bf20918…`, printed commit
  `407ddfefc…`. Every run record and every kernel manifest has these
  three values, with `build_check.equal` true and spec version 2.
- Cross sections: ENDF/B-VII.1, `cross_sections.xml` `2789cb61…`, on owl
  and tnas.

**The commands** (`R=00runs/tfm_c/2026-10-09/p7c-r1`,
`E=00runs/tfm_b_p3/2026-10-02/reprov`, `BR` the build record, `P7B` the
build of record by its full path; the card addendum's "P7c1 — the
commands"):

```bash
EXP="$E/eig_seed1/export $E/eig_seed2/export $E/eig_seed3/export $E/eig_seed4/export $E/eig_seed5/export"
# owl: generate (pilot 1e5 x 20, seed 700; production 2e5 x 218, seeds 701 and 702)
.venv/bin/python tools/tfm_c.py fixed-source generate --exports $EXP --out-dir $R/pilot/run --meshes A,R1 \
    --particles 100000 --batches 20 --seed 700 --birth-inheritance on --build-record $BR --label pilot
.venv/bin/python tools/tfm_c.py fixed-source generate --exports $EXP --out-dir $R/fs_seed701/run --meshes A,R1 \
    --particles 200000 --batches 218 --seed 701 --birth-inheritance on --build-record $BR --label <label>
# tnas: run, from the code snapshot, by evidence/run_p7c1.sh
.venv/bin/python <snapshot>/tools/tfm_c.py fixed-source run --run-dir ~/git/noisedt-sim/$R/<run>/run --openmc-binary $P7B
# owl: export both meshes, coverage, build link, P1 checks
.venv/bin/python tools/tfm_c.py fixed-source export --run-dir $R/<run>/run --mesh R1|A --out-dir $R/<run>/export_<mesh>
.venv/bin/python tools/tfm_c.py fixed-source coverage --exports $EXP --mesh R1 --pilot $R/pilot/export_R1 --out-dir $R/coverage_R1
.venv/bin/python tools/tfm_c.py build-link --build-record $BR \
    --neutrality 00runs/tfm_c/2026-10-09/p7b4-r1/records/neutrality \
    --convention 00runs/tfm_c/2026-10-09/p7b4-r1/records/convention --birth-inheritance on \
    --kernels $R/fs_seed701/export_A $R/fs_seed701/export_R1 $R/fs_seed702/export_A $R/fs_seed702/export_R1 \
    --out-dir $R/build_link
.venv/bin/python -m msrnoise.tfm $EXP --replica-set --fixed-source $R/<kernel> \
    --gate-record 00runs/tfm_b_p3/2026-10-02/gates_v2/manifest.json=c2865f0e... \
    --gate-record $R/build_link/manifest.json=4827a482... --output-dir $R/p1_checks/<seed>_<mesh>
# negative control: the R1 kernel of seed 701 with gates_v2_p3 alone
.venv/bin/python -m msrnoise.tfm $EXP --replica-set --fixed-source $R/fs_seed701/export_R1 \
    --gate-record 00runs/tfm_b_p3/2026-10-02/gates_v2/manifest.json=c2865f0e... \
    --output-dir $R/p1_checks/control_without_link
```

Every export, P1 check, the coverage run and the build link exit 0, and
the negative control exits 2 (`evidence/exit_codes.json`).

**Inputs** (`evidence/h3_input_check.txt`). For the pilot and both
production runs, `geometry.xml`, `materials.xml`, `source.h5`
(`81caf3b3…`) and `tallies.xml` (`169de19b…`) are byte-equal to p7-r1's.
Each `settings.xml` is p7-r1's plus one line,
`<secondary_birth_inheritance>true</secondary_birth_inheritance>`
(sha256 `dfa8e81e…`, `7946e7f7…`, `63abd2b7…`).

**The tnas runs.**

- Before: p7-r1 checks 53/53; the owner's rsync (exit 0, 0 deletions,
  `evidence/rsync1.log`); then on tnas both prefixes' hashes, `-v`
  (`407ddfefc…`), `ldd` and the cross-section sha256
  (`evidence/tnas_checks.txt`). The run directories and the snapshot
  went to the same absolute paths on tnas, with equal sha256 lists.
- The run script `evidence/run_p7c1.sh` sets
  `OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=12` and makes the preflight
  before each run (no `Runner.Worker`, 1-minute load below 2, no
  `openmc` threads). Every preflight passed at the first try.
- Runs, in sequence (tnas clock, UTC):

  | run | histories | wall [s] | histories/s | peak RSS [B] |
  |---|---|---|---|---|
  | pilot (seed 700) | 2e6 | 234.7 | 8520 | 2.94e9 |
  | 701 | 4.36e7 | 5355.0 | 8142 | 2.94e9 |
  | 702 | 4.36e7 | 5349.3 | 8151 | 2.94e9 |

  tnas was occupied from 01:20:42Z to 04:28:25Z, 3.13 h; transport took
  3.04 h. No CI job was seen: `Runner.Worker` was 0 at every preflight
  and in all 184 one-minute samples (`evidence/ci_watch_*.log`).
- Each run's new files were copied back into its owl run directory at
  the same absolute path, with equal sha256 lists
  (`evidence/copyback_*`), and exported on owl.
- p7-r1's `sha256sum -c` gives 53/53 at the start, at the stop and at
  the end (`p7r1_history.json`, list `278f6788…`).

**The pilot** (`gates_pilot.json`): pass.

- `run_info.json`: return code 0, the build check equal, spec version
  2, the pins; both exports exit 0 with the statepoint attribute 1.
- E1: `sum A = M0` within 9.5e-15 (A) and 1.9e-15 (R1) per element,
  6.2e-15 globally.
- E2: worst violation -8.43e-3 (A) and -1.03e-5 (R1) per element,
  -2.82e-2 globally; the per-time-bin M1 values -3.7e-4 below and
  -1.1e-3 above; no counts. Negative is inside the bounds. The pilot's
  `kernel_containment` came from a P1 check of each pilot kernel alone
  (the addendum names no pilot P1 command; implementer's choice).
- E4 on R1 against p7-r1's pilot export: every gated row passes (for
  example `hist_B_mean` 5.3e-16, `A_mean.sum(axis=1)` 2.9e-16,
  `M_mean[0].sum(axis=1)` 1.9e-16; the global M1 and M2 rise by
  6.25e-9 and 1.26e-9).
- Projection: 2 x 4.36e7 / 8520.5 histories/s = 10234 s, 2.84 h,
  against the 6.4 h cap; peak RSS 2.94e9 B against 8e9 B.
- Coverage with the P7c pilot (reported): 4.343e7 histories required
  (p7-r1: 4.344e7); the runs keep 4.36e7 for the pairing.

**Gates E1-E5 of the production kernels** (`gates_production_r2.json`;
"old" is p7-r1's export of the same seed and mesh):

| item | 701 A | 701 R1 | 702 A | 702 R1 | limit |
|---|---|---|---|---|---|
| E1 `sum A = M0`, per element | 5.1e-15 | 2.0e-15 | 2.5e-15 | 2.0e-15 | 1e-12 |
| E1 `sum A = M0`, global | 1.3e-14 | 1.3e-14 | 4.5e-15 | 4.5e-15 | 1e-12 |
| E2 worst violation, per element (p7-r1) | -6.5e-3 (-6.5e-3) | -5.6e-6 (**0.176**) | -1.1e-2 (-1.1e-2) | -1.4e-5 (**0.578**) | 1e-10 |
| E3 no-kernel share, preview max (p7-r1) | 4.5e-7 (4.5e-7) | 6.514e-4 (6.514e-4) | 4.5e-7 (0) | 6.358e-4 (6.338e-4) | 1e-3 |
| E5 z, global (p7-r1) | 5.5465 (5.5465) | 5.7309 (5.7309) | 5.8912 (5.8910) | 6.0868 (6.0868) | reported |

- E2 also: the global worst violation is -2.82e-2 in every kernel, the
  per-time-bin M1 values are negative, no count is nonzero, and the P1
  `kernel_containment` check passes; nothing falls between 1e-12 and
  1e-10. The R1 kernels that p7-r1 refused now lie inside their bounds.
- E3: the P1 binding check's `no_kernel_share` passes for all four
  kernels.
- E5: every z (global, dominant element, second moment) is within 0.05
  of p7-r1's.

**E4, the pairing with p7-r1** (per kernel, against p7-r1's export of
the same seed and mesh).

- Gated rows that pass on both meshes, at the first evaluation and
  after the decision:
  - `hist_B_mean` (the global TimeB histogram): 7.1e-16 (701) and
    8.9e-16 (702);
  - the (n,2n) rate 2.1e-16 and 0.0, (n,3n) 0.0 and 0.0, (n,4n) exactly
    0.0 in both; the secondaries per source neutron 2.5998e-4 (701) and
    2.5936e-4 (702), within 2.1e-16 and 0.0;
  - `global_moments_mean[0]` 1.8e-15 and 1.6e-15; the global M1 and M2
    rise (class M) by 7.28e-9 and 1.38e-9 (701), 7.39e-9 and 1.69e-9
    (702);
  - `time_bin_moments_B_mean[0]` E, `[1]` and `[2]` M;
    `M_mean[1].sum(axis=1)` and `M_mean[2].sum(axis=1)` M;
  - the time edges and mesh descriptors bitwise.
- On mesh A every row passes, `A_mean.sum(axis=1)` within 4.8e-16
  (701) and 6.4e-16 (702), `M_mean[0].sum(axis=1)` within 2.0e-16 and
  6.1e-16.
- Recorded (R): the birth re-attribution share 3.6e-5 / 3.9e-5 (A) and
  1.75e-4 / 1.75e-4 (R1), below the 2.6e-4 expected at most; the std
  arrays.

**The E4 stop on R1** (2026-10-10).

- **Preregistered** (card P7c addendum, "amended gates", E4):
  "`A_mean.sum(axis=1)` (summed over MeshBorn; (d, j)): E" and
  "`M_mean[0].sum(axis=1)`: E", with class E
  `max|new - old| / max|old| <= 1e-12`; "A failure of any gated item
  stops the phase".
- **Measured** (`gates_production.json`): on R1,
  `A_mean.sum(axis=1)` 5.26e-6 (701) and 2.58e-5 (702), and
  `M_mean[0].sum(axis=1)` 1.62e-6 and 3.56e-6. Every other R1 row and
  every global row passes (at most 1.8e-15). The phase stopped; 702,
  already running when the failure was seen, was completed, and the
  build link, the P1 binding checks, E6 and E10 waited.
- **Cause** (measured after the result,
  `evidence/e4_r1_out_of_mesh_accounting.txt`):
  - mesh R1 covers the core only, [-26, 26]^2 x [-40, 20] cm, while A
    is [-90, 90]^2 x [-40, 40] cm; every source site lies inside both;
  - in p7-r1 an (n,xn) copy made outside R1 was born where it was made,
    outside R1, and scored in no R1 born bin. R1's `sum A` fell short of
    the global M0 by 1.097e-8 (701) and 3.847e-8 (702);
  - with the opt-in the copy inherits its parent's birth position,
    which lies inside R1. The rise of `sum A`, relative to the global
    M0, is 1.097e-8 and 3.847e-8: the old deficit, ratio 1.0000010
    (701) and 0.99999992 (702). The new deficit is -1.3e-14 and
    4.7e-15;
  - the rise and the new deficit are one check, not two: rise -
    deficit_old = sum A_new/G0_old - 1, which, given the global-M0 E
    row, equals -deficit_new. So the ratio above restates "the new
    deficit is about 0" and is no separate evidence of the cause;
  - the independent evidence is the verifier's own measurement (round 1,
    2026-10-10,
    `.collab/reviews/2026-10-10-tfmc-p7c1-claude__claude-opus-5-5-r1.md`;
    `code/v_born_support.py`, `code/v_mechanism.py` and their JSON
    outputs in `00runs/tmp/TASK-20261002-02/P7c1/verifier/1/`). All
    50000 source sites lie inside R1, and `create_fission_neutrons` is
    false, so only secondaries can be born elsewhere. Under the opt-in
    the born support is exactly the set of mesh elements that hold
    source sites: 26 on A and 602 on R1, with no mass elsewhere. p7-r1's
    born support is larger, 29 elements on A and 606 / 607 on R1. The
    born mass p7-r1 puts outside R1, 1.0970242e-8 / 3.8473222e-8 of the
    global M0, equals its R1 deficit to about 1e-14 and lies in one
    mesh-A element, 228 (x and y in [0, 22.5] cm, z in [20, 40] cm,
    above the core); in P7c1 it is 0.0 (doc-writer recheck of the
    element from the A exports);
  - the change only increases: 7 (701) and 13 (702) (d, j) elements of
    `sum_b A` rise, and none falls beyond 1e-12 of `max|old|`. The
    elements lie in the top layers and at the y = +26 cm edge of R1
    (implementer's reading of the element indices);
  - on A the deficit was at roundoff in both runs, and p7-r1's pilot had
    none on R1 (-7.3e-15, doc-writer check), so the pilot E4 passed.
- **Owner decision, 2026-10-10, after the results** (AskUserQuestion,
  "Reclassify R1 rows as monotone"): on mesh R1 only, the two MeshBorn
  rows move from class E to class M (`new >= old - 1e-12 x max|old|`,
  no decrease), and an accounting row is added. The original class E
  and the values above are kept as history. Every other E4 row, and
  mesh A, stay as preregistered.
- **Accounting row** (implementer's readings, fixed before the
  re-evaluation): the rise equals p7-r1's deficit,
  `|rise - deficit_old| <= 1e-12` in units of the old global M0, and
  the new deficit `|1 - sum A_new / G0_new| <= 1e-12`. The M0 analogue
  is recorded beside it.
- **Re-evaluation** (`gates_e4_r2.json`, gate script r2; no new
  transport): pass on all four kernels. The R1 rows are class M with
  0 violations (smallest relative change -6.0e-16 / -3.0e-16 for A,
  -2.0e-16 for M0). The accounting row: |rise - deficit| 1.1e-14 (701)
  and 3.1e-15 (702); new deficit -1.3e-14 and 4.7e-15. The first
  evaluation stays as history (`gates_production.json`).

**E6, the build link, read from the records** (`gates_e6_r2.json`):
pass, (a)-(f).

- (a) `build-link` exits 0 and prints "build link verified: 4 kernels,
  reference d8c9a539…"; the record is `build_link/manifest.json`
  `4827a482…`.
- (b) Its fields: kind `tfm_c build link`, phase `TFM-C P7b`, build
  record `8356a9ce…`, the build (`5bf20918…`, `407ddfefc…`,
  `fedd2d93…`), the D3 neutrality `bb97be3b…` (pass), the reference
  `d8c9a539…`, the D4 convention `1d8ffaac…` ("P3/P5 stand"), the opt-in
  true, and exactly the four production kernels, no pilot.
- (c) The cited records: D3 `pass` true; D4 verdict "P3/P5 stand",
  `failed` [], N0, D3 and N2 (`6b8ef3e8…`) passes, X0 bitwise, and the
  on export's P1 pass.
- (d) Each kernel manifest: version 2, phase `TFM-C P7`, kind
  `ce fixed-source kernel`, the build record, the opt-in true and the
  attribute 1, `build_check.run` equal with spec version 2, the run
  binary equal to the pins, 12 threads, host tnas.
- (e) The P1 binding check of each kernel with both gate records exits
  0, refused false. Every kernel and binding check passes,
  `kernel_containment`, `kernel_validated` and `no_kernel_share`
  included; `compatibility_build` is in mode `gate_records` with the
  common reference `d8c9a539…`; the links name gates_v2_p3 for every
  replica and the build link for the kernel; both gate records load.
- (f) The negative control, gates_v2_p3 alone, exits 2, refused on
  `compatibility_build`: "builds differ … not pinned by a passing gate
  record covering their build". The link carries the binding.
- **A fix of the implementer's gate script.** The first E6 evaluation
  (`gates_e6.json`, script r2) failed (e) on its two link fields only.
  The script looked the links up by bare labels, while
  `validate._compatibility` keys them `<i>:<label>` over the kernel and
  the replicas; the record itself already showed the right links. The
  r3 script (`evidence/p7c1_gates_r3.py`) changes only that lookup and
  adds one stricter field, "links: no other keys". `gates_e6.json` is
  kept as history. This was a defect of the evaluation script, not a
  gate failure.

**E10** (`changes_vs_p7_r1.json`, `48a9f3c8…`, written last). It records
the builds (old: the P3 build, `c9cf7cfe…`, `d02cc69b…`, `1f95c65b9…`;
new: the build of record), the conventions, the inputs per run with the
`settings.xml` diff, the tool code (old `96d792f1…` and `c6908556…`; new
the snapshot), every E1-E5 value, the gate verdicts, the P1 results old
against new (p7-r1: A pass, R1 refused on `kernel_containment` at 0.176
and 0.578; now every result passes), the post-results reclassification
with the first record's sha256, and p7-r1's history.

**What P7c2 may now do.** Bind the R1 set {701, 702} as
`source.fixed_source` and the A set as
`reporting.cross_mesh.fixed_source` in the R1 case of record, with the
build link `4827a482…` in `source.gate_records`, and run E7-E9 (card
P7c addendum).

**Independent tests (test author; commit `4c27ff2`).** Sources: the
commit and the test author's record in
`00runs/tmp/TASK-20261002-02/P7c1/test-author/1/` (`PROGRESS.md`,
`runs/*.log`).

- **`tests/test_tfm_c_p7c.py`**, new: 125 tests (doc-writer
  `--collect-only` at `4c27ff2`). What it tests is the run tree, bound by
  its sha256 list and by p7-r1's. Every expected value is derived with
  independent numpy from the card and the exports, never from the tools:
  - E1 per element and globally; E2's time-bin bounds per element,
    globally and per time bin of edges B (with the power that the same
    rule refuses p7-r1's R1 kernels); E3 recomputed from the five
    reprov exports and checked against the P1 records;
  - E4 against p7-r1, every npz key in exactly one class, under the
    owner's R1 reading. The accounting is gated on both the A and the M0
    totals and on |new deficit|, which is stricter than the
    implementer's record, where the M0 analogue is only recorded. The R1
    class-E history (5.26e-6 / 2.58e-5, 1.62e-6 / 3.56e-6) is recomputed
    and must fail class E;
  - E6 (a)-(f), with a `build-link` rerun from the records and the
    negative control; the E10 fields.
- **Data and CI.** 120 tests need `00runs/` and skip without it, before
  any path is built. Without the data the module gives 5 passed and 120
  skipped in 0.4 s. With it, 119 pass and the 6 tests of
  `MSRNOISE_P7C1_FULL=1` (the statepoint hashes of both trees and the
  P1 CLI reruns) skip. With that variable set, all six pass natively,
  and the whole module passes under Haswell (125 passed, 186 s;
  `runs/module_full_haswell.log`).
- **Suites** (exit 0, native and `OPENBLAS_CORETYPE=Haswell`,
  `OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=6`, `PYTHONPATH` set to the
  checkout's `src`; `runs/*.log`):
  - a clone without `00runs/`: 4286 passed, 290 skipped, 3 xfailed
    (879 s and 829 s);
  - the worktree with the data: 4484 passed, 92 skipped, 3 xfailed
    (1068 s and 981 s; 7 warnings, the existing P6 ones).

  A first clone run that imported the main checkout's editable package
  failed only `tests/test_tfm_c_p3.py::test_ci_manifest_contents`, a
  layout artifact (`runs/clone_native_editable_pkg.log`); the runs above
  set `PYTHONPATH` instead.
- **Data mutants.** The card's DM1-DM10 and the test author's own are
  tests of the module. They are applied in memory to the loaded real
  records, and synthetic stand-ins of DM1, DM2a, DM3-DM6 and DM10 run in
  CI. Each test asserts its mutant's outcome, so the passing module
  shows:
  - DM1 (one element of `A_mean.sum(axis=1)` x (1 + 1e-11)) is killed on
    the class-E rows (mesh A, the pilot). On R1 production it survives
    by the owner's reclassification: class M plus the accounting admits
    that rise. There, DM1b (a decrease) and DM1c (a rise beyond the
    deficit) are killed;
  - DM2 as written (the global M1 x (1 - 1e-11)) survives, equivalent:
    the clock rise of the global M1 is +7.3e-9 relative, so the mutated
    record still satisfies class M. DM2a and DM2b (M1, and M2, 1e-11
    below p7-r1's) are killed;
  - DM3 (two born bins swapped) and DM10 (every std x (1 + 1e-9)) are
    controls and pass;
  - DM4-DM9 are killed, and so are the own mutants: DM5b, six E4
    variants, an E3 kernel hole, four E6 (e) and three E6 (f) variants.

**Review.** Round 1 (2026-10-10,
`.collab/reviews/2026-10-10-tfmc-p7c1-claude__claude-opus-5-5-r1.md`):
approve, with no bug or suggestion and seven nits; P7c1 was merged into
master at `d83890a`.

### P7c2: the R1 case of record and the register (commits `a49a391`, `c76c05d`)

P7c2 binds the P7c1 kernels in the R1 case of record, extends the
register, re-pins case A and reports E9 (card "P7c" and its addendum,
P7c2). It ran no transport.

- **Commits** on branch `tfm-c-p7c2`, base master `7d3d6f3`:
  - `a49a391` (feat): `configs/tfm/triga_p3_R1.yaml` (the case of
    record), `configs/tfm/triga_p3_A.yaml` (the register pin only) and
    `configs/tfm/registers/triga_p3.yaml` (two entries appended);
  - `c76c05d` (feat): the owner's post-results notes update of one
    register entry, and the register re-pinned in both configs (below).
- **Runs of record:**
  `00runs/tfm_c/2026-10-09/p7c-r1/r2/{A,R1,A_set,attribution}` (list
  `evidence_p7c2/sha256sums_r2.txt`, sha256 `94275cbb…`). The
  first-round runs `p7c-r1/{A,R1,A_set,attribution}` (list
  `evidence_p7c2/sha256sums.txt`, `87581207…`) are history; every npz
  array of r2 equals theirs (below). Both lists verify (`sha256sum -c`,
  doc-writer recheck). The runs ran on owl at 12 threads
  (`OMP_NUM_THREADS = OPENBLAS_NUM_THREADS = MKL_NUM_THREADS = 12`),
  with the code of `7d3d6f3`. Their manifests record `repo.head`
  `7d3d6f3` (first round) and `a49a391` (r2), each dirty with three
  modified tracked files; the r2 case and register sha256 equal the
  committed files at `c76c05d` (the test author's tests, below).
- **Records** (`p7c-r1/evidence_p7c2/`, the r2 versions in `r2/`):
  `e7_e9_report.json` (`r2/e7_e9_report_r2.json`), `e8_gate.json`
  (`r2/e8_gate_r2.json`), `a_repin_gate.json`
  (`r2/a_repin_gate_r2_vs_p5r6.json`) and the first-against-r2
  comparisons `r2/compare_*_first_vs_r2.json`. The implementer's record
  is `00runs/tmp/TASK-20261002-02/P7c2/implementer/1/PROGRESS.md`; its
  numbers were checked against these files (doc-writer).

**The R1 case of record** (E7; `triga_p3_R1.yaml` at `c76c05d`).

- Primary `binned_moment>two_moment` with pooled shapes on the fallback
  elements, bound to the P7c R1 kernel set: `source.fixed_source`
  `p7c_ce_R1` = {`fs701_R1`, `fs702_R1`}, pinned by their npz sha256.
  The set's spread enters the band as the kernel term. P5's binding of
  the P2 fixed-source check on mesh A is gone from R1.
- Cross mesh A (`binned_moment>two_moment`, pooled shapes) bound to the
  P7c A set `p7c_ce_A` = {`fs701_A`, `fs702_A`}
  (`reporting.cross_mesh.fixed_source`), for the A-against-R1 comparison
  and the OD-3 claim band.
- `source.gate_records`: gates_v2_p2, gates_v2_p3 and the build link
  `build_link_p7c` (`p7c-r1/build_link/manifest.json`, `4827a482…`).
- Variants, in order: `two_moment`, `binned`, `binned_shift`,
  `two_moment_own` (`kernel_policy: two_moment`, own shapes),
  `exponential`, `family`, `blind`. `lambda_conventions` takes
  `eigen_variant: two_moment` and rtol 1e-4; the kernel check takes mesh
  A's bands, 1e-4 at omega <= 10 rad/s and 2e-3 at omega <= 100 rad/s.
  Every other threshold is P5's.
- R1 r2: exit 0, 5452 s, peak RSS 4.42e9 B; `case_sha256` `22ebab49…`,
  `physics_sha256` `8bb0fad6…`.

**E7, the V6 gates of R1** (`r2/e7_e9_report_r2.json`): exit 0, every
gate passes.

| gate | value | limit |
|---|---|---|
| `identity_parameters` | 4.4e-15 | 1e-10 |
| `identity_k` | 5.6e-16 | 1e-12 |
| `residue_delay` | 2.06e-13 | 1e-12 |
| `residue_flight` | 5.6e-16 | 1e-10 |
| `lambda_conventions` | 7.8e-8 | 1e-4 |
| `pk_tfm_own` | 1.31e-3 | 2e-3 |
| `kernel_check` (pooled kernel), omega <= 10; <= 100 rad/s | 1.48e-5; 4.35e-4 | 1e-4; 2e-3 |
| `additivity` | 1.36e-15 | 1e-13 |
| `backward_error` | 9.95e-14 | 1e-12 |
| `no_kernel_share` (R1 pooled support; cross A set) | 4.15e-4; 4.5e-7 | 1e-3 |
| `discrepancy_register` | 46 candidates, 0 unregistered | 0 |

Both bindings hold every check (`inputs.fixed_source.binding` and
`inputs.cross_mesh_fixed_source`: the build, the kernel set, the pooled
containment, `no_kernel_share`; `no_kernel_fallback` is information).
The what-if values were 2.4e-5 and 5.5e-4 for the kernel check ("P7"
above).

**E8, the register** (`configs/tfm/registers/triga_p3.yaml`, 23
entries; sha256 `8473c623…` at `a49a391`, `48fc20ea…` at `c76c05d`).
Two entries were appended before the run of record, and nothing else
changed before results:

- `r1-lambda-vs-ifp-scalar`, matching `R1:pk_ifp` / `Lambda_c` /
  `scalar`. Its id starts with `r1-lambda-vs-ifp`, so the attribution
  tool assigns it the LAMBDA component. Cause hypothesis: the binned
  primary takes its element means from the P7c fixed-source runs, whose
  global mean time lies about 1% above the eigenvalue means. Next
  experiment: R = 10 eigenvalue replicas on the build of record.
- `secondary-convention`, matching nothing (`comparison: none`). It
  records that the case binds kernels of the build of record to
  replicas of the P3 build through the build link, with the N3
  magnitude quoted from the convention record (`1d8ffaac…`). Next
  experiment: a P3 rerun on the build of record, then P5 on it.

Attribution (`tools/tfm_c_attribution.py decompose`, `table` and
`born-type` on A and R1, `r2/e8_gate_r2.json`): `table` exits 0, 79 of
79 candidates pass the rule (33 on A, 46 on R1), the register matches
both runs' pin, and the decomposition is exact to 2.06e-16 (limit
1e-12). `born-type` is reported. No candidate was unregistered, so the
post-results registration path was not taken.

**The R1 candidates against P5** (`reporting.register.candidates` of
`00runs/tfm_c/2026-10-04/p5-r5/R1/manifest.json` against
`r2/R1/manifest.json`, and the rows of
`r2/attribution/attribution_table.json`; doc-writer comparison). R1 has
46 candidates, against 41 at P5. All 41 remain, with the same
registering entries, and five are new:

- `R1:pk_ifp` / `Lambda_c` / `scalar`, registered by the new entry
  `r1-lambda-vs-ifp-scalar` alone. Its LAMBDA component is the whole
  discrepancy (1.995%), with no residual.
- Four `R1:cross_mesh_A` candidates in 1e1..1e2 rad/s (births and
  production x nu and src), flagged at 79.4 and 100 rad/s, of size
  2.86% to 2.88% (`max_rel_absmax`, floor `eps_rel` 2e-2). No new
  entry registers them: the P5 entry `A-lambda-bias-cross-mesh` does,
  whose match (`band: '1e[123]..1e[234]'`, unchanged since P5) already
  covered that band. Its cause text speaks of the A-against-R1 spread
  above about beta/Lambda (~130 rad/s). The four pass the rule on their
  own components: LAMBDA is 2.84% to 2.87%, the residual is at most
  0.30 of the floor at every grid point, and LAMBDA is 6.5 to 6.6 times
  half the size beyond the floor (rule (c)).

**Case A, re-pinned** (`a_repin_gate.json`, and for r2
`r2/a_repin_gate_r2_vs_p5r6.json`): pass. Only the register pin changed
in `triga_p3_A.yaml`. Against `00runs/tfm_c/2026-10-05/p5-r6/A`:

- all 64 npz arrays other than `case_sha256` and `source_sha256` are
  bitwise equal;
- `physics_sha256` is `7848af58…`, as before;
- the 33 candidates are equal;
- the manifest differs only in the register-derived leaves (path,
  sha256, `n_entries` 21 to 23, and `unused_entries` with the two new
  entries).

Every V6 value of A therefore stands. A r2: exit 0, 71 s.

**E9, reported** (`r2/e7_e9_report_r2.json`).

- **(i) The claim band:** [0.01, 39.81] rad/s and the single point
  1e4 rad/s, 38 points (`reporting.cross_mesh.claim_band`). P5's band
  [0.01, 31.6] rad/s, 36 points, stays as history; the P7 what-if gave
  [0.01, 39.8] rad/s plus top-grid points. Per observable the largest
  gain spread is 5.3% and the largest phase spread 0.031 rad, both
  outside the band (at 501 and 126 rad/s); production/src has 40
  claimed points, the other observables 38.
- **(ii) The band half-widths**, the largest over observables: 1.66%
  of |K| up to 100 rad/s, 1.46% in 1e2..1e3 rad/s and 1.03% in
  1e3..1e4 rad/s. The kernel term `rel_se_ker` is 2.5e-4, 6.6e-4 and
  6.6e-4 in those bands; `se_ker/se_rep` is 0.048, 0.56 and 1.06. The
  statistical half-width widens by the factors 1.001, 1.145, and 1.456.
  Below 10 rad/s the kernel term is at most 3.1e-5. P5's half-widths above
  100 rad/s were 3.64% and 4.66% ("P7" above).
- **(iii) Both kernel spreads.**
  - (a) The R1 set's, in the band. The 701 against 702 difference of
    the replica means, pointwise relative, is 6.2e-5 at omega <= 10,
    5.04e-4 in 10..100 and 1.33e-3 above 100 rad/s (the P7 what-if:
    6.2e-5, 5.1e-4, 1.3e-3). Each kernel's own check is 2.37e-5 /
    5.52e-4 (701) and 1.92e-5 / 5.08e-4 (702). Lambda_c^op is
    5.1586e-5 s (701) and 5.1631e-5 s (702) per kernel, and 5.1711e-5 s
    with the pooled kernel (the primary).
  - (b) The A set's, reported only (the auxiliary case
    `p7c-r1/r2/A_set`, config `A_set.config.yaml`: case A bound to the
    P7c A set, with the build link and `require_registered: false`; exit
    0, every gate passes). Its kernel term `rel_se_ker`, the largest
    over the cross-mesh observables (births and production x nu and
    src, the set the card names), is 1.53e-5, 1.19e-4, 3.24e-4 and
    3.26e-4 in 1e0..1e1, 1e1..1e2, 1e2..1e3, and 1e3..1e4 rad/s, with
    `se_ker/se_rep` 2.4e-3, 0.023, 0.33 and 1.08
    (`r2/A_set/manifest.json`,
    `reporting.statistics.band.kernel_term.per_observable_per_band_max`;
    doc-writer recomputation from `r2/A_set/tfm_kernel.npz`). Over all
    twelve observables of case A it is 1.58e-5, 1.23e-4, 3.41e-4 and
    4.43e-4 (`per_band_max_over_observables`, set by
    `absorption/nu_upper` up to 1e3 rad/s and `births/nu_upper` above),
    beside the P3-build A set's 1.57e-5, 1.22e-4, 3.40e-4, and 4.44e-4
    over the same twelve (card, H-9). The 701 against 702 difference
    over the cross-mesh observables is 3.1e-5, 2.39e-4, and 6.52e-4
    (<= 10, 10..100, >= 100 rad/s). Per replica the A_set K at the
    cross-mesh observables equals the R1 run's `cross_mesh_K` to
    3.6e-15, so the A set's spread there is the cross mesh's.
- **(iv) R1 binned against two_moment.** The primary departs from the
  `two_moment` variant by at most 0.74% (1e1..1e2 rad/s), 1.25%
  (1e2..1e3) and 2.37% (1e3..1e4), relative to max|K| per band; the P7
  what-if, one kernel against P5's two_moment primary, gave 0.80% /
  0.85%, 2.50% / 2.60% and 3.54% / 3.55%. Lambda_c^op of the
  primary lies 0.768% above the `two_moment` variant's, on average over
  the replicas (0.07% to 1.05%). The `two_moment` variant reproduces
  P5's R1 primary (`p5-r5/R1`) bitwise.
- **(v) Pooled against mean:** `stats_K_pooled_minus_mean_over_se`, the
  largest per band, is 0.0085 (1e1..1e2 rad/s), 0.050 (1e2..1e3) and
  0.088 (1e3..1e4) replica se; the P7 what-if gave 0.008, 0.058 and
  0.10, P5 1.13, 14.2, and 36.6. The pooled bias enters the band at 20
  frequencies, 126 rad/s to 1e4 rad/s.
- **(vi) The fallback sensitivity:** with the fallback kernel
  `exponential` instead of `two_moment`, K changes by at most 3.05e-4
  on the R1 binding (2.1e-4 to 3.05e-4 per replica) and not at all on
  the cross binding.
- **QC5:** the A case's Lambda_c^op replica mean is 5.4915e-5 s and the
  R1 run's cross-mesh `values_cross` mean 5.5069e-5 s, 0.279% apart.
  The attribution takes the cross-mesh LAMBDA component from case A, as
  the tool computes it.

**Owner decision 1, 2026-10-10, after the results: the pooled-kernel
limit of the band's kernel term** (AskUserQuestion, "Record now,
revisit in a later card").

- **The definition** (P7b3, owner decisions of 2026-10-06): the point
  kernel of a kernel set is the pooled kernel, and the band's kernel
  term is `se_ker = |Kbar_1 - Kbar_2|/2`, the spread of the per-kernel
  replica means, in quadrature with the replica se.
- **What the run of record shows:** the pooled kernel's K lies outside
  its two kernels. It departs from the mean of the 701 and 702 per-kernel
  K by 1.2e-3 of max|K| in 1e2..1e3 rad/s, 2.3 times their difference
  (5.3e-4). The pooled Lambda_c^op, 5.1711e-5 s, lies above both
  per-kernel values. (Doc-writer recomputation from `r2/R1/tfm_kernel.npz`:
  1.21e-3 against 5.31e-4, ratio 2.28.) So se_ker does not cover the
  pooled solve's departure.
- **Decision:** recorded as a known limit of the kernel term, not
  repaired now. The kernel-term definition, and the likely cause (the
  pooled support bins more elements, so single-kernel solves fall back
  to two_moment there; unverified), are to be revisited in a later card,
  before any claim relies on the band above 100 rad/s (backlog).

**Owner decision 2, 2026-10-10, after the results: a notes-only
register update** (AskUserQuestion, "Notes-only update").

- **The preregistered text** of `r1-lambda-vs-ifp-scalar` (`a49a391`)
  quotes the P7 what-if, one kernel per case: R1:pk_ifp Lambda_c
  +1.75% / +1.84% against IFP, z 2.89 / 3.05.
- **The run of record:** Lambda_c 5.1711e-5 s against IFP 5.0699e-5 s,
  +1.995%, z 3.30 (`r2/R1/manifest.json`,
  `reporting.pk.scalars.Lambda_c`), registered by this entry and passing
  the rule.
- **Decision:** append the run-of-record value to the entry's notes,
  marked as a post-results notes update; the preregistered estimate,
  the match and the cause hypothesis stay unchanged (`c76c05d`). The
  register (`48fc20ea…`) was re-pinned in both configs, and A, R1, A_set
  and the attribution were rerun into `p7c-r1/r2/`.
- **Which run is of record:** the post-results paragraph cites the
  first-round paths `p7c-r1/R1` and
  `p7c-r1/attribution/attribution_table.json`, which ran with the
  preregistered register (`8473c623…`). The run of record for the
  committed configs (register `48fc20ea…`) is `p7c-r1/r2/` (until
  P8b, whose runs `p8-r1` repeat these values; "P8b" below). The quoted
  values are the same in both rounds (next item), and the test
  author's tests check both. The register text stays as committed.
- **r2 against the first round** (`r2/compare_*_first_vs_r2.json`):
  every npz array is bitwise equal except `case_sha256` (A 65 of 65,
  R1 79 of 79, A_set 72 of 72), `source_sha256` is equal, and the
  manifests differ only in provenance and the register's path and
  sha256. The attribution arrays are byte-identical and the table rows
  equal. R1 r2 passes every gate, `table` gives 79 of 79 with
  exactness 2.06e-16, and A r2 passes the p5-r6/A re-pin gate.

**Suites** (implementer, with the data, native and Haswell; its
`PROGRESS.md`): 13 tests that pin the P5-era configs and register (the
addendum's H-11 list and others like them) fail by design and are
assigned to the test author; everything else passes. The npz outputs of
the shipped workflows are byte-identical to `7d3d6f3`'s
(`evidence_p7c2/workflows_compare_base_7d3d6f3_vs_head.json`).

**Independent tests (test author; commit `e8685b1`).** Sources: the
commit and the test author's record in
`00runs/tmp/TASK-20261002-02/P7c2/test-author/1/` (`PROGRESS.md`,
`suites/*.log`, `mut/r3/results.json`, `mut/r4/results.json`,
`mut/p7c1/`).

- **`tests/test_tfm_c_p7c2.py`**, new: 74 tests, 57 that run without
  `00runs/` and 17 real-data tests that skip without it (doc-writer
  runs at `e8685b1`: 57 passed and 17 skipped in a clone without the
  data, 74 passed with it). The expected values come from the card, the
  committed configs and the run tree, with independent numpy:
  - without the data: the E7 layout of `triga_p3_R1.yaml`; R1 equal to
    its P5-era config (`7d3d6f3`) outside that layout; A differing from
    its P5-era file in the register-pin line alone; both cases' loader
    digests; the register schema and history (the committed register
    begins with the bytes of the P5 register, `6c27b338…`, and without
    the post-results paragraph it is the `a49a391` file, `8473c623…`);
    the scalar entry, which registers exactly `R1:pk_ifp` / `Lambda_c` /
    `scalar` with the LAMBDA component; `secondary-convention`, which
    matches nothing and quotes the convention record at 3 significant
    digits; in-memory mutants of the configs and the register, which
    fail the same checks. The git-history parts skip without the
    commits;
  - with the data: the V6 gates of `r2/R1` that the stored arrays
    allow, recomputed from its npz and records (`kernel_check`,
    `pk_tfm_own`, `additivity`, `lambda_conventions`,
    `identity_parameters`, `no_kernel_share`, and each candidate's
    registering entries); `identity_k` and `backward_error` are only
    bounded by the recorded maxima, and the residue gates only by their
    limits. Also the bindings by id and npz sha256 and the band kernel
    term of the two R1 kernels; E8's 79 candidates re-judged under the
    component-and-residual rule with the P5 test module, and the table
    (79 of 79); the post-results values (+1.995%, z 3.30) in both
    rounds; the A re-pin, bitwise against `p5-r6/A`; the A_set identity
    to 1e-12 of max|ref|; r2 equal to the first round bitwise apart from
    the register-derived fields; the claim band, reported only (38
    points, [0.01, 39.81] rad/s and 1e4 rad/s).
- **Retargeted pins.** The 13 tests that failed by design (Suites,
  above) pass again. Each keeps its original claim against its own
  frozen record, and the committed files are pinned beside it:
  - `tests/test_tfm_loader_binned_binding.py`: `SHIPPED` holds the
    committed cases and `SHIPPED_P5_ERA` the P5-era configs (from
    `7d3d6f3`); in L9 the `b57263d` loader refuses the R1 case of
    record (`BASE_REFUSES`: its schema has no
    `reporting.cross_mesh.fixed_source`);
  - `tests/test_tfm_c_p7b3.py`: the P5-case loader hashes and the P7b3
    runs of record are compared with the P5-era configs;
  - `tests/test_tfm_c_p5.py`: the P5 records pin `P5_REGISTER_SHA`
    (`6c27b338…`, the register at `7d3d6f3`), and a new test checks that
    it is the committed register without the two P7c2 entries.
- **Review findings closed by the tests** (`Fixes` in `e8685b1`):
  - REV-4c27ff2-01: `_rel00` in `tests/test_tfm_c_p7c.py` takes the
    last `00runs/` of a path;
  - REV-4c27ff2-02: the E4-history test binds the first evaluation's
    record (`evidence/gates_production.json`) by its listed sha256, and
    its two R1 rows must fail class E;
  - REV-4c27ff2-03: two synthetic tests, for E2's counts (GM6) and for
    E3's largest share over the seeds (GM10);
  - REV-6d79609-01 (P7b3): a synthetic p7b3 test reads the cross set's
    share with either member first (V22b). Its kill rests on that test:
    on the data of record both A kernels have the same own share as the
    pooled set in every replica, at most 4.48e-7 (`r2/R1/manifest.json`,
    `inputs.cross_mesh_fixed_source`; doc-writer check).
- **Mutants** (`mut/r3/results.json`, `mut/r4/results.json`: each one
  edit of a `git archive c76c05d` export, the selected tests run with
  and without the data):
  - the implementer's CM1-CM30 and the addendum's DM11-DM15 are
    killed. CM1-CM22 and CM25-CM30, 43 variants, fail in both layouts
    (DM11, DM12 and DM13 are CM13, CM16 and CM2). CM23 (DM15, the
    A_set K x (1 + 1e-10) at one point) and CM24 (DM14, one A
    candidate's `registered_by` changed) are data mutants: in-memory
    controls in the A_set identity and A re-pin tests, killed only with
    `00runs/` present;
  - the test author's X1-X7 are killed in both layouts. S1 and S2 (V22b,
    the cross set's share read from its first or second member) are
    killed by the new p7b3 test; S3 (the source set's share from its
    first member) survived r3 and is killed in r4 by a second new p7b3
    test;
  - of the P7c1 test nits, GM6 and GM10 are killed by the new synthetic
    tests and V8 only by the real-data E4-history test (`mut/p7c1/`).
- **Suites** (owl, exit 0, native and `OPENBLAS_CORETYPE=Haswell`,
  `PYTHONPATH` set to the checkout's `src`, 6 or 4 OpenBLAS threads;
  `suites/*.log`):
  - a clone without `00runs/`: 4350 passed, 307 skipped, 3 xfailed;
  - the worktree with the data: 4565 passed, 92 skipped, 3 xfailed
    (7 warnings);
  - the touched modules (`test_tfm_c_p5`, `test_tfm_c_p7b3`,
    `test_tfm_c_p7c`, `test_tfm_c_p7c2`,
    `test_tfm_loader_binned_binding` and `test_git_env_hygiene`): 553
    passed and 6 skipped with the data, 400 passed and 159 skipped
    without it. The doc-writer's native rerun gives the same counts
    (the five TFM modules 508/6 and 355/159, `test_git_env_hygiene.py`
    45 in both layouts).
- **Not run:** the git-based tests in the mutation exports, the CI
  wheel step and the opt-in `MSRNOISE_P7C1_FULL` tests.

**Review.** Round 1 (2026-10-10,
`.collab/reviews/2026-10-10-tfmc-p7c2-claude__claude-opus-5-5-r1.md`):
approve-with-suggestions, with no bug, two suggestions and two nits.
Its R1 rerun from a clean clone at `5afa09a` is bitwise equal to
`r2/R1` (80 of 80 arrays), and A and R1 pass every V6 gate under
`OPENBLAS_CORETYPE=Haswell`. The suggestions REV-3cdf470-01 (the A
set's kernel term over the cross-mesh observables) and REV-3cdf470-02
(the R1 candidates new against P5) and the nit REV-5afa09a-01 (the gate
re-derivation wording) were fixed in `eae2213`. The nit REV-c76c05d-01
(the register's post-results notes cite the first-round paths) stays
open, in the backlog. Round 2 (2026-10-11,
`.collab/reviews/2026-10-11-tfmc-p7c2-claude__claude-opus-5-5-r2.md`):
approve; P7c2 was merged into master at `cb4a0d6`.

### P8a: WP5 comparability, the library and its wiring (commit `2deb7d1`)

P8a adds the WP5 comparability library and wires it into the exports
case workflow (card "P8 — WP5 comparability", P8a). It ran no transport,
and no committed config uses it yet. The definitions, with their
locators in the papers, are orientation section 12.9
(`docs/TFM_NORMALIZATION_ORIENTATION.md`). The case keys, loader rules
and outputs are in `docs/reference/tfm.md`, "WP5 comparability". Everything P8
computes is reported, never gated.

- **Commits** on branch `tfm-c-p8a`, base master `1437e08`:
  - `2deb7d1` (feat): `src/msrnoise/tfm/wp5.py` (new),
    `tfm/__init__.py` (the exports and a "Phase P8" docstring
    paragraph), `workflows/{tfm_exports,run_tfm}.py`,
    `schemas/tfm_case.schema.json` (`$defs/reporting/properties/wp5`)
    and `config._tfm_p5_blocks`. That is six files
    (`git diff --stat 1437e08 2deb7d1`); `operator.py`, the other `tfm/`
    modules, `tools/` and `configs/` are unchanged;
  - `e271641` (merge, orchestrator): master `720b960` merged into the
    branch, before the S021 records rerun `p8a-d0`;
  - `ab45a69` (docs): this section, orientation 12.8-12.9, README and
    VERIFICATION;
  - `f661e86` (test): `tests/test_tfm_c_p8.py` and the records pin
    retargeted to `p8a-d0` (below);
  - `c0f46dd` (docs): the test record below, the register for the
    landing and nits;
  - `6027e1c` (merge, orchestrator): master `25e5194` merged into the
    branch, the tree that review round 1 checked (tree `232b362c`);
  - `30a8f0c` (docs): the review round 1 doc nits;
  - `38abaf9` (fix, REV-2deb7d1-01): the library guard in
    `tfm/wp5.py` alone (below). It moves the source hash, so the S021
    records were rerun into `p8a-d1` (below);
  - `b0aec58` (test, REV-f661e86-01 to -04): the added tests, among them
    the guard's, and the records pin retargeted to `p8a-d1` (below);
  - `51f44d2` (docs): their record here;
  - `1322447` (docs): the review round 2 nit and record.
- **The owner's answers** (2026-10-11, card execution record), binding
  on P8a:
  - OQ-P8-1, "As the papers": the variant below, with our
    family-resolved delayed production kept and no per-region tRAPID
    family fractions;
  - OQ-P8-5, "Pooled value of record", not the default (below);
  - OQ-P8-7, "Cases of record opt in" (P8b);
  - OQ-P8-2, -3, -4, -6, -8, and -9, the defaults: l_eff by reading R-a,
    with R-b and R-c recorded; tRAPID's `l_eff/k_p`, with
    `Lambda_c^op/k_p` beside it; the informative band by OD-3's 2% and
    0.02 rad, with the R1 headline; the P8a/P8b split; the extras
    included; the AGENTS.md module-list patch asked at the landing;
  - OQ-P8-9, asked again on 2026-10-11: "Apply it". After the P8a
    landing the orchestrator commits the doc writer's patch
    (`AGENTS-wp5.patch`, sha256 `00baa7ee…`) on master as a docs commit
    of its own and reruns the CI mirror. Declined: "Wait for P8b" and
    "Don't add it".

**The library** (`msrnoise.tfm.wp5`; numpy and scipy only, exported from
`msrnoise.tfm`):

| name | role |
|---|---|
| `operator_blocks(op)` | the blocks `A_pp`, `A_pd`, `A_dp`, `A_dd` of the unnormalized K0, from the per-type entries |
| `rapid_scalars(op, ds=None, *, check=True)` | the scalars of 12.9, with W1, W2, C1 and the k_d resolution record; `ds` supplies the IFP values |
| `rapid_slow_operator(op, l_eff=None, *, prompt_born='exponential', delayed_born='instantaneous')` | a derived `RapidSlowOperator`; `prompt_born` is `exponential` or `element`, `delayed_born` `instantaneous` or `element`; `l_eff` defaults to the operator's `l_eff_s` |
| `RAPID_SLOW_FLAVORS` | the three flavors: `rapid_slow`, `rapid_slow_prompt_only`, `rapid_slow_delayed_only` |
| `evaluate_replica(op, omega, modes, detectors, *, ds=None, ...)` | one primary operator: the scalars, the three flavors solved, their split complex-step residues, W3-W5, PK(tfm_own) where every observable has a PK form, and the overflow sensitivity |
| `informative_band(k_slow, k_ref, omega, *, gain_max, phase_max, detectors, modes, ...)` | the claim rule, with the headline run that contains 0.01 rad/s |
| `overflow_sensitivity(op, fixed_source, overflow_bin_s)` | the readings O0-O3 of the overflow bins |
| `WP5_DEFINITIONS` | every definition with its locator, copied into the record |

`wp5.summarize`, not exported, builds the record and the `wp5_*` arrays
of a replica set.

**The library guard** (`38abaf9`, REV-2deb7d1-01). Until `38abaf9` the
library refused only a non-pooled grouping, and a derived operator where
it takes a primary; the loader alone enforced the other WP5 rules. A
library call on an instantaneous or unnormalized primary therefore ran
without an error, and its numbers no longer meant what orientation 12.9
defines (the verifier's probe in review round 1). Since `38abaf9` the
library refuses the loader's inputs itself, with a plain `ValueError`
whose message starts with the entry point's name, before any Perron
pair, solve or complex step:

- `operator_blocks`, `rapid_scalars`, `rapid_slow_operator`,
  `overflow_sensitivity` and `evaluate_replica` refuse an operator that
  is not pooled, critical and `delayed_kernel='element'`
  (`wp5.PRIMARY_RULE`, checked by `_require_primary`). `operator_blocks`
  accepts a derived operator, which inherits its primary's options; the
  other four refuse one, as before;
- `evaluate_replica` refuses absorption modes and detectors and
  `production` detectors with `delayed_production='kinetics'`
  (`_require_observables`);
- `informative_band` refuses bounds that are not finite and > 0.

These are the loader's `reporting.wp5` rules (`config._tfm_p5_blocks`).
Its other rules have no counterpart on an operator, so the library does
not mirror them: the manufactured-source rule, the unknown ids and the
schema's shapes. Valid inputs are unchanged. The A smoke rerun with the
guard, `00runs/tfm_c/2026-10-11/p8a-smoke-r3/A` (source `17a2b446…`,
the `38abaf9` tree; exit 0 in 71 s), equals `p8a-smoke-r2/A` bitwise in
79 of its 80 npz arrays, `source_sha256` being the one that differs,
and its `reporting.wp5` record is equal (doc-writer comparison). The
implementer's own checks (the synthetic exports case, V5 `run_tfm`, the
A2 hashes) and mutants MG1-MG13 are in the card's execution record, and
its mutants in
`00runs/tmp/TASK-20261002-02/P8a/implementer/1/mutants_P8a_REV-2deb7d1-01.md`.

**The derived operator, beside an unchanged primary.** The RAPID-slow
kernel depends on the born group of the column, which the primary
operator's kernel cannot (orientation 12.6). `RapidSlowOperator` is
therefore a `TFMOperator` subclass built from the primary:

- It shares the primary's attributes, read-only: the entries of K0, k,
  x0, psi and the decay constants. It keeps the primary's type blocks
  for `G_x0()`, so the modes' sources and direct terms are the
  primary's.
- Its own type blocks are the primary's, split by the column's born
  group (`op.state_group[b.cols]`). A prompt-born sub-block gets
  `kernels.exponential` with mean l_eff on its unique elements, a
  delayed-born sub-block `kernels.Instantaneous`, and an `element`
  sub-block the primary's kernel object with its subset of `kidx`.
- It has its own evaluation caches and carries no absorption data. Its
  flight kernels are the sub-blocks' kernels, so its production
  detectors count production at the fission instant through `F^(h)`.
- The unchanged solver and residue check take it: `tfm.solve`,
  `parameters()`, `residue()`, `K1()` and
  `verification.complex_step_residue` (the card's construction
  contract). `operator.py` was not edited.
- The primary is never modified. On the A smoke every pre-existing npz
  array equals `r2/A`'s bitwise, apart from the two hashes (below).

**The flavors** (orientation 12.9, table): `rapid_slow`, the variant of
record (exponential on the prompt-born columns, F = 1 on the
delayed-born columns), and the two partial flavors, each with one of
the two simplifications.

**The identities and C1** (limits in orientation 12.9).
`rapid_scalars` evaluates W1, W2 and C1, per replica and on the
pooled-matrix primary. `evaluate_replica` evaluates W3a and W3b per
flavor, and W3c, W4 and W5, per replica. A broken identity raises
`TFMDataError` and `run_tfm` exits 2 with nothing published; C1 is
recorded with `holds` and never raised.

**The k_d reporting rule under OQ-P8-5** (a decision record).

- **Original definition** (the addendum's default, (b)): the replica
  mean of k_d is the point estimate, with the localization flag and the
  pooled-matrix value beside it. The third option, (c), k_d on mesh A
  only, was declined as well.
- **The owner's decision**, 2026-10-11 ("Pooled value of record"),
  after the planner's probe values (card H-11, scratch) were known and
  before any P8a code: the pooled-matrix k_d is the k_d of record where
  it is resolved; the replica mean, its localization flag and the
  per-replica values are reported beside it.
- **Implementation:** no new criterion was needed. The addendum's flag
  (resolved when `PR(D) >= 0.5 PR(P)`) runs on the pooled-matrix
  operator (card execution record, "P8a implemented"). `summarize` sets
  `scalars.k_d.of_record` to the pooled-matrix k_d when that operator's
  own flag holds, and otherwise to null, with `of_record_basis`.
  `replica_mean_localization` counts the resolved replicas ("resolved in
  every replica", or "localized in n of R replicas").
- **New result** (P8a smokes, not of record; values in the table
  below): the pooled k_d is resolved on both meshes and is the k_d of
  record of each smoke. On R1 the replica mean, 2.087, averages five
  replica values of which four are localized; it is reported, not
  quoted as a k_d of the deck. P8b gives the values of record.

**The informative band** (orientation 12.9): the OD-3 claim rule on the
replica means of `rapid_slow` and of the primary, headline on the R1
case of record, with the A band, the per-replica runs, the partial
flavors, `rapid_slow` against PK(tfm_own) and, on R1, the intersection
with the claim band reported beside it. Nothing is decided from it.

**The extras** (OQ-P8-8, included): the two partial flavors,
`rapid_slow` against PK(tfm_own) where every wp5 observable has a PK
form, and the overflow-bin sensitivity of l_eff (O0-O3, orientation
12.9).

**Wiring.**

- `run_tfm` (`_run_exports`): with `reporting.wp5`, `on_op` forwards
  the primary's pooled-matrix operator (kind `pooled`) to
  `ExportsEvaluation.on_pooled`. Without it, every kind other than
  `replica` is still dropped there, as before (card H-7).
- `tfm_exports.ExportsEvaluation`:
  - on the primary of every replica (the main solve, not the
    per-kernel solves of a kernel set), `_wp5_replica` calls
    `wp5.evaluate_replica`. It passes fresh mode and detector objects
    (`build_modes`, `build_detectors`), the case's `max_backward_error`
    and the operator's own fixed-source binding;
  - `on_pooled` calls `wp5.rapid_scalars`, with W1 and W2 checked;
  - `finish` writes `reporting.wp5` and the `wp5_*` arrays before the
    candidates and the gates. It refuses (`TFMDataError`) when the
    evaluated replicas differ from the replica set, and (`RuntimeError`,
    exit 2) an array whose name does not start with `wp5_`.
- Nothing on the WP5 path appends a discrepancy candidate or a gate.

**Acceptance A1-A6.** These are the implementer's evidence (card
execution record, "P8a implemented"; the implementer's `PROGRESS.md` in
`00runs/tmp/TASK-20261002-02/P8a/implementer/1/`). The verifier reruns
them.

- **A1**, synthetic: four synthetic systems against the implementer's
  own numpy assembly of tRAPID Eq. (43): K to 6.4e-14 and the scalars to
  7e-16; the 1-bin closed forms exact; W1-W5 near 1e-16, with W3a at
  most 1.4e-13.
- **A2**, the loader: without `reporting.wp5`, cases A, R1, V5 and a
  synthetic exports case give the `sha256` and `physics_sha256` of
  `1437e08`; 20 of 20 refusals. A doc-writer probe agrees on the three
  committed cases (`docs/reference/tfm.md`, "Hashes").
- **A3**, a synthetic exports case with and without `reporting.wp5`: 62
  of 63 arrays bitwise equal, only `case_sha256` differing, and 14 new
  `wp5_*` arrays.
- **A4**, the shipped workflows: 13 of them (the four `run_case` cases,
  V5 `run_tfm`, the three `run_noise` cases, the four CI `run_benchmark`
  definitions and `verify_review`) bitwise equal to `1437e08`'s apart
  from `source_sha256`.
- **A5**, the real-data smokes: below.
- **A6**, the suites:
  - with the data, native and `OPENBLAS_CORETYPE=Haswell`: 4739
    passed, 54 skipped, 3 xfailed and 2 failed. Both failures are
    `tests/test_literature_p4c_figures.py::test_record_r3_is_this_definition_and_matches_the_own_truths`
    (`[jonsson2011_2g_final]`, `[jonsson2011_2g_final_haswell]`). It
    pins the S021 record's `source_sha256` to the package's source hash,
    so any `src/` change fails it;
  - a CI-like clone without `00runs/`, native and Haswell: 4482
    passed, 313 skipped, 3 xfailed;
  - the installed wheel: the same counts, and `run_noise` from the wheel
    exits 0.
- **After the merge** `e271641` (the implementer's second round, under
  the owner's hygiene-card decision Q7 to keep the live
  `source_sha256` pin): both S021 definitions rerun on the landing tree
  into `00runs/benchmarks/2026-10-11/p8a-d0/`. All four runs exit 1, as
  by design, and every npz array equals the records bitwise except
  `source_sha256` (`49bdddb2…`, the `e271641` source; doc-writer
  recomputation of the hash). The test author retargeted the
  record-pin tests to that rerun in `f661e86` (below).
- **After the guard** `38abaf9`, which moves the source hash to
  `17a2b446…` (doc-writer recomputation from `git archive 38abaf9`;
  `b0aec58` has the same source tree): both definitions rerun into
  `00runs/benchmarks/2026-10-11/p8a-d1/`, on the worktree at `6027e1c`
  with the guard not yet committed (its `source.txt`). All four runs
  exit 1, as by design; every npz array equals `p4c-r3`, `p4d-d0` and
  `p4d-r1` bitwise except `source_sha256`, which is the new hash
  (`compare_vs_records.json`, sha256 `013f5ee4…`, `all_ok` true).
  `p8a-d1` replaces `p8a-d0` as the live-hash record; the tests read it
  since `b0aec58`.

**The smokes (A5): scratch, not of record.** They ran on owl at 12
threads (`OMP_NUM_THREADS = OPENBLAS_NUM_THREADS = MKL_NUM_THREADS =
12`), native kernel. P8b produces the values of record; nothing here is
quoted as a value of the deck. The P8b runs of record reproduce these
values bitwise ("P8b" below, "Equal to the P8a smokes").

- **Case A** (`00runs/tfm_c/2026-10-11/p8a-smoke-r2/`): the auxiliary
  config `triga_p3_A_wp5_aux.yaml` (sha256 `a0031119…`) is
  `configs/tfm/triga_p3_A.yaml` with absolute paths and the P8b block
  (`docs/reference/tfm.md`, "WP5 comparability"). `run_tfm` exits 0 in 68 s, peak
  RSS 7.8e8 B, with every V6 gate passing. Its `source_sha256`,
  `a76b222b…`, is the source tree of `2deb7d1` (doc-writer
  recomputation). The first A smoke, `p8a-smoke/A`, ran on the
  uncommitted tree (`source_sha256` `da3891f9…`); its npz arrays equal
  those of `p8a-smoke-r2/A` bitwise except `source_sha256`, and its
  `reporting.wp5` record is equal (doc-writer comparison).
  - Against `00runs/tfm_c/2026-10-09/p7c-r1/r2/A`
    (`A_g3g4_vs_r2.json`): 64 of 66 npz arrays bitwise equal, the two
    exceptions being `case_sha256` and `source_sha256`, plus 14 new
    arrays, all `wp5_*` (G3). The manifests and resolved configs are
    equal once the run-dependent keys, `reporting.wp5` and nine
    absolute input and register path strings are removed (G4). The 33
    candidates are equal and none is unregistered; the gates and
    `physics_sha256` (`7848af58…`) are equal.
- **R1** (`00runs/tfm_c/2026-10-11/p8a-smoke/R1_script/`, by the
  implementer's script `drivers/r1_smoke.py`, no `run_tfm`): `wp5` on
  the five primary operators of the committed R1 config and on its
  pooled-matrix primary. The primary K and the pooled K are bitwise
  equal to `r2/R1`'s. 1635 s, peak RSS 2.67e9 B; the WP5 evaluation
  took 195-201 s per replica (`r1_smoke.log`). The script ran on the
  uncommitted tree of the first A smoke, before a reflow of string
  literals in `wp5.py` (implementer's `PROGRESS.md`); it was not rerun
  on `2deb7d1`, nor with the guard of `38abaf9`, which changes no valid
  result (the A smoke rerun `p8a-smoke-r3` and the guard's bitwise test,
  above and below).

Identities and C1 on the smokes (largest over replicas and the pooled
matrix; every one holds):

| | A | R1 | limit |
|---|---|---|---|
| W1 | 4.4e-16 | 2.2e-16 | 1e-12 |
| W2 | holds | holds | every check |
| W3a (each flavor) | 1.81e-13 | 1.81e-13 | 1e-12 |
| W3b | 4.4e-16 | 4.4e-16 | 1e-10 |
| W3c | 2.2e-16 | 2.2e-16 | 1e-12 |
| W4 | 4.9e-16 | 9.2e-16 | 1e-12 |
| W5 | 9.88e-14 | 9.82e-14 | 1e-12 |
| C1 | 4.27e-5 | 1.79e-4 | 1e-3 |

The scalars on the smokes: replica mean (se) and the pooled-matrix value
(`reporting.wp5.scalars` of `p8a-smoke-r2/A/manifest.json`;
`p8a-smoke/R1_script/wp5_R1.json`). IFP has no pooled value; its
values are the same five exports' on both meshes.

| scalar | A, mean (se) | A, pooled | R1, mean (se) | R1, pooled |
|---|---|---|---|---|
| `k` | 0.995447 (2.1e-4) | 0.995447 | 0.995447 (2.1e-4) | 0.995447 |
| `k_p` | 0.988353 (2.3e-4) | 0.988353 | 0.988310 (2.3e-4) | 0.988310 |
| `k_d` | 1.0991 (8.5e-3); resolved in 5 of 5 | 1.09338, resolved (PR ratio 0.971): of record | 2.087 (0.43); localized in 4 of 5 | 1.09996, resolved (PR ratio 0.908): of record |
| `k_d_prompt_shape` | 1.0902 (7.0e-3) | 1.0902 | 1.0958 (7.0e-3) | 1.0958 |
| `beta_prompt_method` | 7.1267e-3 (4.6e-5) | 7.1265e-3 | 7.1702e-3 (4.6e-5) | 7.1694e-3 |
| `beta_op` | 7.1267e-3 (4.6e-5) | 7.1264e-3 | 7.1711e-3 (4.6e-5) | 7.1693e-3 |
| `beta_ifp` | 7.0704e-3 (9.9e-5) | | 7.0704e-3 (9.9e-5) | |
| `l_eff_s` (R-a) [s] | 5.4943e-5 (2.0e-8) | 5.4944e-5 | 5.1763e-5 (4.6e-8) | 5.1767e-5 |
| R-b [s] | 5.4303e-5 | 5.4304e-5 | 5.1157e-5 | 5.1162e-5 |
| R-c [s] | 3.717e-3 | 3.779e-3 | 2.922e-2 | 5.262e-2 |
| `Lambda_c_op_s` [s] | 5.4915e-5 | 5.4916e-5 | 5.1711e-5 | 5.1715e-5 |
| `Lambda_eff_rapid_s` [s] | 5.5591e-5 (9.5e-9) | 5.5591e-5 | 5.2375e-5 (4.2e-8) | 5.2379e-5 |
| `Lambda_ifp_s` [s] | 5.0930e-5 (3.3e-7) | | 5.0930e-5 (3.3e-7) | |
| `alpha_rapid_per_s` [1/s] | -128.20 (0.83) | -128.19 | -136.90 (0.84) | -136.87 |
| `alpha_op_per_s` [1/s] | -129.19 | -129.18 | -138.05 | -138.00 |
| `alpha_pk_per_s` [1/s] | -129.78 | -129.77 | -138.68 | -138.63 |
| `alpha_ifp_per_s` [1/s] | -138.87 (2.43) | | -138.87 (2.43) | |

- Per replica, `(k/k_p)(1 - beta^op) - 1` lies in -3.1e-7..1.1e-7 on A
  and -1.31e-6..-5.8e-7 on R1, and `beta_prompt_method/beta^op - 1` in
  -4.3e-5..1.6e-5 and -1.79e-4..-8.2e-5 (C1). `k/k_p` is 1.00718 (A)
  and 1.00722 (R1).
- `l_eff/Lambda_c^op` is 1.00051 (A) and 1.00100 (R1). R-c, Eq. (37) as
  printed, is 67.6 (A) and 564.5 (R1) times R-a on the replica means,
  which is why it is recorded and not read as a mean.
- R1's per-replica k_d are 3.645, 1.579, 1.843, 1.107, and 2.263; only
  seed 4 is resolved (PR ratio 0.783, the others 0.003 to 0.018). On A
  every replica is resolved (0.909 to 0.987).
- Paired per-replica ratios (mean, se): `Lambda_eff_rapid/Lambda_IFP`
  1.0917 (0.0069) on A and 1.0285 (0.0063) on R1;
  `alpha_rapid/alpha_ifp` 0.924 (0.020) and 0.987 (0.021).

The informative band on the smokes (`reporting.wp5.rapid_slow`):

- **`rapid_slow` against the primary:** on R1 and on A the headline is
  [0.01, 158.5] rad/s, 43 of the 61 grid points. No other run is within
  the rule, and each replica's own band is the same run (5 of 5
  replicas informative at each of the 43 points, 0 above). The phase
  spread ends it. At 158.5 rad/s the largest phase spread over the
  observables is 0.0156 rad on R1 and 0.0195 rad on A; at 199.5 rad/s
  it is 0.0236 and 0.0286 rad, with gain spreads of 1.30% and 1.34%
  (`wp5_phase_spread`, `wp5_gain_spread`; doc-writer read of the npz).
- **On R1, the intersection with the claim band** (38 points) is 37
  points, the run [0.01, 39.81] rad/s from 0.01 rad/s; the claim band's
  point 1e4 rad/s is not informative.
- **The partial flavors:** `rapid_slow_prompt_only` has the same band,
  [0.01, 158.5] rad/s. `rapid_slow_delayed_only` is informative at all
  61 points, with gain spreads of at most 2.4e-5 (A) and 2.1e-5 (R1)
  and phase spreads of at most 1.2e-5 and 1.1e-5 rad. On these smokes
  the band's end therefore comes from the prompt-born exponential, not
  from the instantaneous delayed-born columns.
- **`rapid_slow` against PK(tfm_own)** (reported, never the band): within
  the rule at all 61 points, with gain spreads of at most 1.1e-3 (A) and
  1.6e-3 (R1) and phase spreads of at most 2.7e-4 and 5.7e-4 rad.

The overflow-bin sensitivity on the smokes (`overflow_sensitivity`;
the edge 1e-3 s is edge index 51, with 20 bins at and above it, the
last edge 0.1 s): `l_eff^(O)/l_eff_s`, replica means.

| reading | A | R1 |
|---|---|---|
| O0, the bins as they are (midpoint means) | 1.0089 | 1.0087 |
| O1, their mass at 1e-3 s | 0.9316 | 0.9405 |
| O2, their mass at 0.5005 s | 44.66 | 39.53 |
| O3, dropped, the rest renormalized | 0.8508 | 0.8750 |
| weighted histogram mass at and above 1 ms | 0.48% | 0.40% |
| share of the O0 first moment at and above 1 ms | 16.3% | 14.4% |

On these smokes, timing the content of the bins at and above 1 ms at
the overflow bin's midpoint (O2) makes l_eff 40-45 times larger, and
timing it at the bin's lower edge (O1) makes it 6-7% smaller. Neither
paper states how RAPID times that bin (orientation 12.8). How the
overflow bin enters tau and l_eff is one of the owner's action items for
the WP5 exchange (card execution record, 2026-10-04).

**Cost for P8b** (card execution record): about 200 s of WP5 per R1
replica, against the card's estimate of 2-5 min for the whole case, so
the R1 run of record takes about 1.8-1.9 h.

**Independent tests (test author; commit `f661e86`).** Sources: the
commit and the test author's record in
`00runs/tmp/TASK-20261002-02/P8a/test-author/1/` (`PROGRESS.md`,
`scratch/full_{native,haswell}.log`, `scratch/ci_{native,Haswell}.log`,
`scratch/mut/results.json`).

- **`tests/test_tfm_c_p8.py`**, new: 78 tests. None needs `00runs/`,
  OpenMC or h5py. Every expected value is derived in the module, with no
  msrnoise call in the derivation:
  - exact-rational references (`fractions.Fraction`) on a 1-bin pooled
    system (2 states): k by the quadratic closed form, `k_p = a_pp`,
    `k_d = a_pd`, l_eff = T_0 in all three readings, beta^op, and the
    RAPID-slow K by the explicit 2 x 2 inverse for the source and nu
    modes. C1 holds there (7.3e-5 against 1e-3); with three times the
    delayed production of the delayed-born births it is -1.4e-2,
    recorded with `holds: false` and not raised;
  - a 2-bin asymmetric system (4 states): P, P*, R-a, R-b and R-c (R-c
    lies outside the T_0 range, so as l_eff it breaks W2), Lambda_c^op
    with distinct delayed means, and the K of each flavor and of the
    primary by exact Gaussian elimination
    (`test_two_bin_flavors_against_the_exact_solve`, 4 cases);
  - the flavors: `rapid_slow_prompt_only` equals the primary to 1e-13
    when every element kernel is exponential with one common mean, and
    the element/element flavor equals it to rounding, not bitwise;
  - W1-W5: the recorded values, and each broken identity raising
    `TFMDataError` with its name and value (W3 at +5e-12, -5e-12 and
    NaN);
  - the k_d flag: a localized 4-bin system (PR ratio 0.256, unresolved,
    and resolved under a 0.05 threshold), a spread one (0.971), and a
    status-3 system whose delayed-born bin set differs, where k_d is not
    defined;
  - the informative band: the strict rule on exactly representable
    spreads, the headline anchored at 0.01 rad/s by value, `summarize` on
    constructed replicas and the intersection with a claim band;
  - OQ-P8-5: `scalars.k_d.of_record` is the pooled value only where the
    pooled operator's flag holds, and otherwise null with its basis (no
    pooled estimate, not defined, not resolved);
  - the overflow sensitivity in closed form on three edge grids, with
    the 1 ms edge at index 5, 51, and 52, located by value;
  - the loader and the schema: 21 refusals
    (`test_wp5_refusals_are_config_errors`), plus the
    `production_kinetics` detector and the manufactured source; no
    default key without `reporting.wp5`; `physics_sha256` equal with and
    without it; a refusal exits 2 and writes nothing;
  - A2: the three committed cases hash to the `1437e08` values (pinned,
    `test_committed_cases_hash_as_at_1437e08`, 3 cases). With `1437e08`
    in the repository, the resolved configs and a P5-style synthetic
    exports case also equal those of the `1437e08` loader, run from a
    `git archive` (`test_resolved_configs_and_hashes_equal_the_1437e08_loader`,
    skipped in a shallow clone);
  - `run_tfm` on the P5 synthetic exports case, with and without
    `reporting.wp5`: A3 (`test_a3_with_and_without_wp5`: every non-`wp5_`
    array bitwise, the manifests equal once the G4 keys and
    `reporting.wp5` are removed, the candidates equal); C3 (the record's
    k, beta^op, beta_p3, Lambda_c^op and Lambda_TFM_p3 per replica
    bitwise the manifest's primary operators); the pooled scalars from
    the pooled-matrix operator; the informative band recomputed from the
    npz; the WP5 solves kept out of the `backward_error` gate (MW26); a
    broken identity exiting 2 with nothing published (MW18); and no k_d
    of record without `reporting.statistics`.
- **The records pin, retargeted.** In `tests/test_literature_p4c_figures.py`
  and `tests/test_literature_p4d_figures.py` the live-hash records tests
  (`LIVE_DIR`, two nodes each) read `00runs/benchmarks/2026-10-11/p8a-d0/`
  (`p8a-d1` since `b0aec58`, below)
  and still compare it with the frozen `p4c-r3` and `p4d-r1` records,
  whose claims are kept. The docstrings record the duty (owner
  2026-10-11, hygiene card Q7): every `src/` landing reruns both S021
  definitions on the landing tree, native and Haswell, and retargets
  `LIVE_DIR`.
- **Mutants** (`scratch/mut/results.json`): each mutant edits a copy of
  the source tree, and the module runs against it, in its 77-test state
  before the PK-form test was added. 63 of 63 are killed: the card's
  MW1-MW26 (MW7 and MW14 in two variants each), the implementer's
  MI1-MI25 and the test author's OM1-OM8, OM11 and OM12.
- **Suites** (owl, 4 OpenBLAS threads, native and
  `OPENBLAS_CORETYPE=Haswell`, exit 0):
  - the worktree, with the main checkout's `00runs/` visible: 4868
    passed, 100 skipped, 3 xfailed native, with the module at 77 tests,
    and 4869 passed, 100 skipped, 3 xfailed under Haswell, with 78;
  - a CI-like shallow clone without `00runs/`: 4619 passed, 350 skipped,
    3 xfailed, both kernels. There the A2 `git archive` test and the
    four records nodes skip;
  - the module alone, final: 78 passed in 14.8 s. The doc writer's
    rerun at `f661e86` gives 78 passed in 14.5 s native, and with the
    two records modules 144 passed and 3 opt-in skipped under Haswell.

**Independent tests, review round 1 (test author; commit `b0aec58`;
Fixes REV-f661e86-01 to -04).** Sources: the commit and the test
author's record in `00runs/tmp/TASK-20261002-02/P8a/test-author/2/`
(`PROGRESS.md`, `scratch/{mods,full,ci}_{native,Haswell}.log`,
`scratch/mut/results_mutants_r{0,1}.json`).

- **`tests/test_tfm_c_p8.py`** grows from 78 to 127 tests, 61
  functions. The 49 new ones:
  - `run_tfm` with and without `reporting.wp5` on a kernel-set case
    shaped like R1 (REV-f661e86-01): a set of three CE kernels on the
    source mesh, hence per-kernel operators, a cross mesh with its own
    set, and a claim band
    (`test_kernel_set_case_a3_labels_and_claim_band_intersection`). Both
    runs exit 0. WP5 runs on the four replica primaries only, not on the
    per-kernel operators. A3 holds, `kernel_set_K` included. The
    record's labels are the four replicas, C3 holds per replica, and the
    claim-band intersection and the overflow sensitivity on the set's
    binding are recomputed;
  - `vs_pk_own` (REV-f661e86-02): the spreads of `rapid_slow` against
    PK(tfm_own), recomputed from the replica means of `wp5_rapid_slow_K`
    and `wp5_pk_own_K`, which differ from the primary's own spreads;
  - the four branches of REV-f661e86-03: `on_pooled` checks W1 and W2 on
    the pooled-matrix operator, and a broken pooled identity exits 2
    through `run_tfm`; the headline run reaches both ends of the grid; an
    overflow edge at the last time edge is not computable; an O3 entry
    with no mass below the edge keeps `T_0`;
  - the library guard of `38abaf9`:
    - each of the five entry points refuses each of four primaries
      (`normalization: none`, `delayed_kernel: instantaneous`, the
      `family` and `blind` groupings): exactly a `ValueError`, not one
      of its subclasses, with the entry's name first and before any
      work (`test_library_refuses_a_primary_outside_the_wp5_rule`, 20
      cases);
    - the four entry points that take a primary refuse a derived
      operator, and `operator_blocks` of a derived operator gives its
      primary's blocks bit for bit;
    - `evaluate_replica` refuses the loader's three observables and
      accepts every other one;
    - `informative_band` refuses bounds that are not finite and > 0;
    - every loader refusal with an operator counterpart is a
      `ConfigError` at load and a `ValueError` in the library
      (`test_loader_and_library_refuse_alike`, 10 cases, plus the
      `production_kinetics` detector);
    - valid inputs give bitwise the results of the `6027e1c` tree, run
      from a `git archive`
      (`test_valid_inputs_are_bitwise_as_before_the_guard`; it skips
      without that commit).
- **The records pin, retargeted again.** `LIVE_DIR` is
  `2026-10-11/p8a-d1` in both records modules. In
  `tests/test_literature_p4d_figures.py` the frozen `p4d-r1` test,
  `test_record_runs_are_this_definition_and_match_the_own_truths`, is
  `@records` only again, and the live-hash checks are in their own test,
  `test_live_record_is_this_source_tree_and_the_frozen_arrays`
  (REV-f661e86-04), as in the P4c module.
- **Mutants** (`scratch/mut/results_mutants_r{0,1}.json`): 97 of 97 are
  killed against the 127-test module. They are the 63 of round 0,
  rerun; the implementer's MG1-MG13 for the guard (22 variants; MG13b is
  killed only through `run_tfm`); the verifier's VM3, VM9, VM10, VM11,
  VM15 and VM17, applied to confirm the kills; and the test author's
  OG1-OG6.
- **Suites** (owl, 4 OpenBLAS threads, exit 0, the test author's
  logs):
  - the touched modules and the hygiene scan: 240 passed, 3 skipped,
    native and Haswell;
  - the worktree, with the main checkout's `00runs/` visible: 4920
    passed, 100 skipped, 3 xfailed, native and Haswell;
  - a CI-like shallow clone of `38abaf9`, with the `b0aec58` tests then
    uncommitted in it, and without `00runs/`: 4667 passed, 353 skipped,
    3 xfailed, both kernels. There the P8 module gives 125 passed and 2
    skipped, its two git-backed tests. The verifier's committed CI-like
    clone at `51f44d2` gives the same counts (review round 2, below);
  - the doc writer's rerun at `b0aec58`, native: the P8 module and the
    two records modules, 195 passed and 3 opt-in skipped.

**Review.** Round 1 (2026-10-11,
`.collab/reviews/2026-10-11-tfm-c-p8a-claude__claude-opus-5-5-r1.md`,
on `6027e1c`): approve-with-suggestions, with no bug. The verifier
re-derived the scalars and the RAPID-slow K with its own numpy on eight
synthetic systems, on the A smoke from the raw exports and on the R1
scalars, and reran A2-A4, the listed mutants (63 of 63 killed) and the
suites. Its findings:

- two suggestions to the test author: no `run_tfm` test with
  `reporting.wp5` on a kernel-set case like R1 (REV-f661e86-01), and
  `vs_pk_own` untested (REV-f661e86-02);
- nits: four untested branches and the p4d records test that couples
  the frozen claims to the live record (test author, REV-f661e86-03,
  -04); the library refusing only a non-pooled grouping
  (implementer, REV-2deb7d1-01); the execution record's mutant count
  (orchestrator, REV-6027e1c-01); and five doc nits: the clipped `T_0`
  qualifier in 12.9 (REV-ab45a69-01), Laureau's subscript in 12.8
  (REV-ab45a69-02), the commit lists (REV-c0f46dd-01), the declined
  option (c) in the k_d records (REV-c0f46dd-02) and the register's
  Changes formatting (REV-c0f46dd-03).

The repairs: the five doc nits in `30a8f0c`; REV-2deb7d1-01 in `38abaf9`
(the library guard above), with the records rerun `p8a-d1`; REV-f661e86-01
to -04 in `b0aec58`; their record here and in the register in
`51f44d2`. REV-6027e1c-01 is the orchestrator's, fixed in the card.

Round 2 (2026-10-11,
`.collab/reviews/2026-10-11-tfm-c-p8a-claude__claude-opus-5-5-r2.md`,
on `51f44d2`, tree `06497bee`): approve, with no bug and no suggestion.
Every round 1 finding is verified against its fix. The verifier's own
runs, all exit 0:

- the suites: 4920 passed, 100 skipped, 3 xfailed in the worktree,
  native and Haswell; 4667 passed, 353 skipped, 3 xfailed in a committed
  CI-like clone at `51f44d2` (`--no-local --depth 1`, no `00runs/`),
  native and Haswell; the same counts from the wheel, native;
- the mutants: the test author's 97, rerun against the 127-test module,
  97 of 97 killed; its own guard mutants VG1-VG5, 4 killed and VG5
  equivalent through the public API;
- the guard probe, the synthetic re-derivation (byte-identical to round
  1's), case A with the P8b block, the 15 shipped workflows, the records
  `p8a-d1` and the AGENTS.md patch, each as recorded in the review.

Its one new nit, REV-51f44d2-01 (doc writer), is fixed in
`1322447`: the A smoke's 79 of 80 arrays (above), the test
author's CI-like clone named with its uncommitted tests, and a ragged
line in the register.

Round 3 (2026-10-11,
`.collab/reviews/2026-10-11-tfm-c-p8a-claude__claude-opus-5-5-r3.md`,
on `1322447`, tree `3ea032cf`): approve. REV-51f44d2-01 is verified
fixed, and no finding of any severity is open. P8a was merged into
master at `a053cba`.

### P8b: the TRIGA cases opt in, the WP5 numbers of record (commit `4e80b65`)

P8b adds the `reporting.wp5` block to both TRIGA configs and reruns them
as the runs of record (card "P8 — WP5 comparability", P8b; owner,
OQ-P8-7, "Cases of record opt in", 2026-10-11). It ran no transport and
changes nothing under `src/` or `tools/`. Every number below is reported
only: no V6 gate, discrepancy candidate, register entry or claim band
uses it (`reporting.wp5.used_by`). The definitions are orientation 12.9.

- **Commits** on branch `tfm-c-p8b`, base master `fc24ac3`:
  - `4e80b65` (feat): the block of the card, byte for byte, directly
    before `register:`, at l. 159-165 of `configs/tfm/triga_p3_A.yaml`
    (sha256 `43045de2…`) and l. 211-217 of
    `configs/tfm/triga_p3_R1.yaml` (`054d0341…`); nothing else;
  - `592afa6` (docs): this section, orientation 12.9, `README.md`,
    `docs/VERIFICATION.md` and the register;
  - `843f070` (test): the test author's real-data tests and the
    retargeted config pins (below);
  - `35f87c3` (docs): the owner decision P8b-G1 (below);
  - `fffed2c` (test, REV-843f070-01): the partial flavors' K by the
    independent assembly (below);
  - `5095e4a` (docs): the review round 1 doc nits and record.
- **Merge:** `f7aac78` (orchestrator, `--no-ff`), master `fc24ac3` and
  the branch head `5095e4a`; tree `9b719874`, equal to `5095e4a`'s tree
  and to the verifier's merge-tree (review round 2).
- **Runs of record:** `00runs/tfm_c/2026-10-11/p8-r1/{A,R1,attribution}`,
  with `A_haswell` (B6) and `evidence/`. The list
  `evidence/sha256sums.txt` (sha256 `46eca08f…`) covers the 47 other
  files of the tree (B7; `sha256sum -c`, 47 OK, doc-writer recheck).
  They replace `p7c-r1/r2/{A,R1,attribution}` as the runs of record of
  both TRIGA cases; r2 stays as history and as the bitwise reference of
  G3-G7 (card, "What stays as history").
- **The B4/B5 record** is `evidence/wp5_report.json` (sha256
  `e9679334…`). It comes from the implementer's evidence script, which
  is committed nowhere; the file records the script's sha256
  (`c837f30b…`) and the sha256 of its 13 inputs (the three runs' files
  and four evidence records).
- **Host, threads, code** (`evidence/commands.log`, the manifests): owl
  (36 cores), native OpenBLAS kernel (B6 apart), 12 threads
  (`OMP_NUM_THREADS = OPENBLAS_NUM_THREADS = MKL_NUM_THREADS = 12`).
  `source_sha256` is `17a2b446…`, the source tree of `38abaf9` (`src/`
  is unchanged from `38abaf9` to `4e80b65`). The manifests record
  `repo.head` `fc24ac3`, dirty with two modified tracked files: the two
  configs, then uncommitted, whose sha256 equal the files committed in
  `4e80b65` (doc-writer check with `git show`). The cases ran from byte
  copies of the configs in the implementer's scratch run root, the
  P5/P7b3/P7c2 precedent (card execution record).

| run | exit | wall time | peak RSS |
|---|---|---|---|
| `A` | 0 | 72 s | 7.95e8 B |
| `R1` | 0 | 6300 s (1 h 45 min) | 4.52e9 B |
| `A_haswell` (B6) | 0 | 97 s | 7.83e8 B |
| `decompose` A; R1 | 0; 0 | 35 s; 247 s | 7.9e8 B; 1.8e9 B |
| `table` | 0 | 0.6 s | 5.6e7 B |

The `run_tfm` rows are the manifests' `wall_time_s` and
`peak_rss_bytes`; the tool rows are the elapsed time and maximum RSS of
`/usr/bin/time` in `evidence/p8b_*.log` (KiB there, converted). The
card's execution record gives A 73 s and R1 "4.41 GB": these are the
log's elapsed 1:12.65 and its 4410412 KiB, the same peak as the
manifest's 4516261888 B. R1 took 847 s more than r2 (5452 s), within
the card's 1.5-2 h and its stop limits (3 h, 8 GB).

**Commands** (`R=00runs/tfm_c/2026-10-11/p8-r1`): the card's P8b
commands and B6's Haswell run. The runs took the configs from the run
root by absolute path (`evidence/commands.log`).

```bash
export OMP_NUM_THREADS=12 OPENBLAS_NUM_THREADS=12 MKL_NUM_THREADS=12
.venv/bin/python -m msrnoise.workflows.run_tfm configs/tfm/triga_p3_A.yaml --output-dir $R/A
.venv/bin/python -m msrnoise.workflows.run_tfm configs/tfm/triga_p3_R1.yaml --output-dir $R/R1
.venv/bin/python tools/tfm_c_attribution.py decompose --case configs/tfm/triga_p3_A.yaml --run $R/A --out-dir $R/attribution
.venv/bin/python tools/tfm_c_attribution.py decompose --case configs/tfm/triga_p3_R1.yaml --run $R/R1 --out-dir $R/attribution
.venv/bin/python tools/tfm_c_attribution.py table --run-root $R --arrays $R/attribution --register configs/tfm/registers/triga_p3.yaml --out-dir $R/attribution
OPENBLAS_CORETYPE=Haswell .venv/bin/python -m msrnoise.workflows.run_tfm configs/tfm/triga_p3_A.yaml --output-dir $R/A_haswell
```

**The guards and the acceptance** (`evidence/wp5_report.json`, `guards`
and `summary`: every item true except `G4_literal`; its G1 reads the
configs against the phase base `fc24ac3`). The doc writer rechecked G1,
G3-G7 and B7 from the run files with its own code.

| item | check | result |
|---|---|---|
| G1 | the configs differ from `1437e08` only by the block; no other file under `configs/` changes | fails as written on its second clause; passes under the owner decision P8b-G1, "P8b's own change" (below): deleting the 7 lines gives the `1437e08` bytes of both files, the P8b commit changes only the two configs, and the register is `48fc20ea…` at `1437e08`, `fc24ac3` and `4e80b65` |
| G2 | `physics_sha256` unchanged | A `7848af58…`, R1 `8bb0fad6…`; `case_sha256` A `a39ce04b…` -> `0de5fc62…`, R1 `22ebab49…` -> `2e0d90ec…` (the worktree loader gives the same, doc-writer check) |
| G3 | npz arrays against `r2` | A 64 of 66 and R1 78 of 80 bitwise, `case_sha256` and `source_sha256` excepted; 14 new arrays each, all `wp5_*` |
| G4 | manifests against `r2` | fails as written on one leaf; passes under the owner decision P8b-G4 (below) |
| G5 | candidates | A 33 and R1 46, the lists equal to r2's (comparison, observable, band, `registered_by`); none unregistered |
| G6 | claim band | [0.01, 39.81] rad/s plus 1e4 rad/s, 38 points; `claim_claimed` bitwise r2's |
| G7 | attribution | `decompose` and `table` exit 0; 79 of 79 pass, exactness 2.06e-16; the decompose arrays bitwise r2's (A 17, R1 18); every table row equal, the top-level `register` and `run` paths differing |
| B1 | G1 and G2 | pass, G1 under the owner decision P8b-G1 |
| B2 | exits, V6 gates, W1-W5, C1 | both exit 0; 11 of 11 gates pass, every gate record equal to r2's (G4), so P7c2's E7 table stands (R1 `backward_error` 9.95e-14, `residue_delay` 2.06e-13); W1-W5 and C1 hold (below) |
| B3 | G3-G7 | pass, G4 under the owner decision P8b-G4 |
| B4 | C2 | holds (below) |
| B5 | the report | written (below) |
| B6 | case A under `OPENBLAS_CORETYPE=Haswell` | pass (below) |
| B7 | `evidence/sha256sums.txt` | covers the tree, 47 of 47 |

**Owner decision P8b-G1, 2026-10-12, after the results**
(AskUserQuestion, "P8b's own change (Recommended)"; card execution
record).

- **The definition** (card, G1): the two TRIGA configs differ from
  `1437e08` only by the added block, so that deleting the added lines
  reproduces the `1437e08` bytes; no other file under `configs/`
  changes; and the register stays `48fc20ea…`.
- **The result as written:** the first and third clauses hold. The
  second fails when read against `1437e08`: since then `configs/`
  also gained `configs/benchmarks/jonsson2011_2g_finite_u.yaml`, added
  by TASK-20261003-01 P4d at `31eb6fd` (merged at `6777156`), after
  `1437e08` and before the P8b base `fc24ac3`. The implementer read G1
  against `fc24ac3` (`evidence/g1_g2.json`), which G1 as written does
  not say; the test author reported the literal failure (card
  execution record).
- **Decision:** G1 passes with that clause read as P8b's own change:
  the P8b commit (`fc24ac3..4e80b65`) changes only the two TRIGA
  configs; `configs/tfm/` is otherwise as at `1437e08`; and the
  benchmark definition, which predates the P8b base, is the only other
  `configs/` change since `1437e08`.
- **Declined:** narrowing the clause to `configs/tfm/` ("Only
  configs/tfm/"); holding P8b.
- **New result:** G1 passes. `git diff --name-only fc24ac3 4e80b65`
  lists only the two configs, `git diff --name-only 1437e08 4e80b65 --
  configs/tfm` the same two, and `git diff --name-only 1437e08 fc24ac3
  -- configs` only the benchmark definition (doc-writer check); the two
  TRIGA configs and the register are byte-identical at `1437e08` and
  `fc24ac3`. The test `test_g1_from_git_history` of
  `tests/test_tfm_c_p8b.py` (`843f070`) asserts exactly this.

**Owner decision P8b-G4, 2026-10-11, after the results**
(AskUserQuestion, "Accept the prefix mapping (Recommended)"; card
execution record).

- **The definition** (card, G4): the manifests are equal as JSON
  values once `timestamp_utc`, `wall_time_s`, `peak_rss_bytes`, `repo`,
  `source_sha256`, `case_sha256`, `artifacts_sha256` and
  `reporting.wp5` are removed; any other differing leaf fails.
- **The result as written:** it fails on one leaf in each case,
  `reporting.register.register.path`, the register's absolute path. r2
  ran from P7c2's scratch run root
  (`.../P7c2/implementer/1/runroot_p7c2_r2/`), P8b from its own
  (`.../P8b/implementer/1/runroot/`). The register's
  sha256 is `48fc20ea…` in both. Every other leaf is equal,
  `verification.gates` and `verification_passed` included, and so are
  the resolved configs once `reporting.wp5` is removed (doc-writer
  recheck). The implementer wrote a run-root mapping into its record
  before the runs (card execution record); G4 as written has none.
- **Decision:** G4 passes with that leaf allowed to differ only by the
  run-root prefix, the register sha256 equal.
- **Declined:** dropping every absolute path field from G4 (the
  register then checked by its hash only); rerunning A and R1 inside
  P7c2's scratch run root (against the scratch isolation rule); holding
  P8b.
- **New result:** G4 passes on both cases (`guards.G4`: `pass` true,
  `pass_literal` false).

**The identities and C1** (`reporting.wp5.identities` and
`consistency` of each manifest; the largest over the replicas and the
pooled-matrix primary; every one holds):

| | A | R1 | A, Haswell | limit |
|---|---|---|---|---|
| W1 | 4.4e-16 | 2.2e-16 | 2.2e-16 | 1e-12 |
| W2 | holds | holds | holds | every check |
| W3a (each flavor) | 1.81e-13 | 1.81e-13 | 1.81e-13 | 1e-12 |
| W3b | 4.4e-16 | 4.4e-16 | 4.4e-16 | 1e-10 |
| W3c | 2.2e-16 | 2.2e-16 | 2.2e-16 | 1e-12 |
| W4 | 4.9e-16 | 9.2e-16 | 2.5e-16 | 1e-12 |
| W5 | 9.88e-14 | 9.82e-14 | 9.93e-14 | 1e-12 |
| C1 | 4.27e-5 | 1.79e-4 | 4.27e-5 | 1e-3 |

**The scalars of record** (`reporting.wp5.scalars` of
`p8-r1/{A,R1}/manifest.json`): replica mean (se) and the pooled-matrix
value. IFP has no pooled value; its values are the same five exports'
on both meshes.

| scalar | A, mean (se) | A, pooled | R1, mean (se) | R1, pooled |
|---|---|---|---|---|
| `k` | 0.995447 (2.1e-4) | 0.995447 | 0.995447 (2.1e-4) | 0.995447 |
| `k_p` | 0.988353 (2.3e-4) | 0.988353 | 0.988310 (2.3e-4) | 0.988310 |
| `k_d` | 1.0991 (8.5e-3); resolved in 5 of 5 | 1.09338, resolved (PR ratio 0.971): of record | 2.087 (0.43); localized in 4 of 5 | 1.09996, resolved (PR ratio 0.908): of record |
| `k_d_prompt_shape` | 1.0902 (7.0e-3) | 1.0902 | 1.0958 (7.0e-3) | 1.0958 |
| `beta_prompt_method` | 7.1267e-3 (4.6e-5) | 7.1265e-3 | 7.1702e-3 (4.6e-5) | 7.1694e-3 |
| `beta_op` | 7.1267e-3 (4.6e-5) | 7.1264e-3 | 7.1711e-3 (4.6e-5) | 7.1693e-3 |
| `beta_ifp` | 7.0704e-3 (9.9e-5) | | 7.0704e-3 (9.9e-5) | |
| `l_eff_s` (R-a) [s] | 5.4943e-5 (2.0e-8) | 5.4944e-5 | 5.1763e-5 (4.6e-8) | 5.1767e-5 |
| R-b [s] | 5.4303e-5 | 5.4304e-5 | 5.1157e-5 | 5.1162e-5 |
| R-c [s] | 3.717e-3 | 3.779e-3 | 2.922e-2 | 5.262e-2 |
| `Lambda_c_op_s` [s] | 5.4915e-5 | 5.4916e-5 | 5.1711e-5 | 5.1715e-5 |
| `Lambda_eff_rapid_s` [s] | 5.5591e-5 (9.5e-9) | 5.5591e-5 | 5.2375e-5 (4.2e-8) | 5.2379e-5 |
| `Lambda_ifp_s` [s] | 5.0930e-5 (3.3e-7) | | 5.0930e-5 (3.3e-7) | |
| `alpha_rapid_per_s` [1/s] | -128.20 (0.83) | -128.19 | -136.90 (0.84) | -136.87 |
| `alpha_op_per_s` [1/s] | -129.19 | -129.18 | -138.05 | -138.00 |
| `alpha_pk_per_s` [1/s] | -129.78 | -129.77 | -138.68 | -138.63 |
| `alpha_ifp_per_s` [1/s] | -138.87 (2.43) | | -138.87 (2.43) | |

- **k_d of record** (OQ-P8-5, "Pooled value of record"): the
  pooled-matrix k_d, resolved on both meshes, 1.09338 (A) and 1.09996
  (R1) (`scalars.k_d.of_record`). On R1 the replica mean, 2.087,
  averages 3.645, 1.579, 1.843, 1.107, and 2.263, of which only seed 4 is
  resolved (PR ratio 0.783, the others 0.003 to 0.018); it is reported,
  not quoted as a k_d of the deck. On A every replica is resolved
  (0.909 to 0.987).
- Per replica, `(k/k_p)(1 - beta^op) - 1` lies in -3.1e-7..1.1e-7 on A
  and -1.31e-6..-5.8e-7 on R1, and `beta_prompt_method/beta^op - 1` in
  -4.3e-5..1.6e-5 and -1.79e-4..-8.2e-5 (C1). `k/k_p` is 1.00718 (A)
  and 1.00722 (R1).
- `l_eff/Lambda_c^op` is 1.00051 (A) and 1.00100 (R1). R-c, Eq. (37) as
  printed, is 67.6 (A) and 564.5 (R1) times R-a on the replica means;
  it is recorded and not read as a mean.
- Paired per-replica ratios (mean, se): `Lambda_eff_rapid/Lambda_IFP`
  1.0917 (0.0069) on A and 1.0285 (0.0063) on R1;
  `alpha_rapid/alpha_ifp` 0.924 (0.020) and 0.987 (0.021);
  `beta_prompt_method/beta_ifp` 1.009 (0.017) and 1.015 (0.017).

**C2, mesh A against R1, per replica** (B4; `evidence/wp5_report.json`,
`B4.C2`, recomputed by the doc writer from the two manifests' scalars):

| seed | k_A/k_R1 - 1 | k_p,A/k_p,R1 - 1 | l_eff,A/l_eff,R1 | Lambda_c,A/Lambda_c,R1 | ratio of the two - 1 | k_d A | k_d R1 |
|---|---|---|---|---|---|---|---|
| 1 | 2.2e-16 | 8.71e-6 | 1.0635 | 1.0639 | -3.04e-4 | 1.125 | 3.645 |
| 2 | 0 | 4.85e-5 | 1.0618 | 1.0623 | -4.81e-4 | 1.089 | 1.579 |
| 3 | -3.3e-16 | 8.30e-5 | 1.0588 | 1.0594 | -6.14e-4 | 1.107 | 1.843 |
| 4 | -3.7e-8 | 3.78e-5 | 1.0626 | 1.0633 | -6.55e-4 | 1.074 | 1.107 |
| 5 | -2.9e-8 | 4.12e-5 | 1.0606 | 1.0610 | -4.12e-4 | 1.101 | 2.263 |
| limit | 1e-6 | 1e-3 | | | 1e-2 | none | none |

The largest values are 3.65e-8, 8.30e-5, and 6.55e-4, so C2 holds: mesh
A biases l_eff as it biases `Lambda_c^op`. k_d has no A-against-R1
bound (card C2).

**The informative band** (`reporting.wp5.rapid_slow.informative_band`;
`wp5_informative`, `wp5_gain_spread` and `wp5_phase_spread`, which the
doc writer recomputed from the replica means of `wp5_rapid_slow_K` and
`K`, mask equal):

- **Headline, the R1 case of record:** [0.01, 158.5] rad/s, 43 of the
  61 grid points. No other run is within the rule. Each replica's own
  band is the same run (5 of 5 replicas informative at each of the 43
  points, 0 above). Case A, beside it, has the same band.
- The phase spread ends it. At 158.5 rad/s the largest phase spread over
  the observables is 0.0156 rad on R1 and 0.0195 rad on A; at
  199.5 rad/s it is 0.0236 and 0.0286 rad, with gain spreads of 1.30%
  and 1.34%.
- **On R1, the intersection with the claim band** (38 points) is 37
  points, the run [0.01, 39.81] rad/s from 0.01 rad/s; the claim band's
  point 1e4 rad/s is not informative
  (`rapid_slow.intersection_with_claim_band`).

The per-decade maxima over the four observables (`per_band`):

| decade [rad/s] | R1 gain | R1 phase [rad] | A gain | A phase [rad] |
|---|---|---|---|---|
| 1e-2..1e-1 | 7.2e-6 | 4.8e-6 | 8.3e-6 | 4.5e-6 |
| 1e-1..1e0 | 1.5e-5 | 1.7e-5 | 1.7e-5 | 9.9e-6 |
| 1e0..1e1 | 1.5e-4 | 1.1e-4 | 1.8e-4 | 3.1e-5 |
| 1e1..1e2 | 8.1e-3 | 5.6e-3 | 8.9e-3 | 7.6e-3 |
| 1e2..1e3 | 6.29e-2 | 0.113 | 7.21e-2 | 0.131 |
| 1e3..1e4 | 0.203 | 0.119 | 0.240 | 0.142 |

- **The partial flavors:** `rapid_slow_prompt_only` has the same band,
  [0.01, 158.5] rad/s, on both meshes. `rapid_slow_delayed_only` is
  informative at all 61 points, with gain spreads of at most 2.4e-5 (A)
  and 2.1e-5 (R1) and phase spreads of at most 1.2e-5 and 1.1e-5 rad.
  The band's end therefore comes from the prompt-born exponential, not
  from the instantaneous delayed-born columns.
- **`rapid_slow` against PK(tfm_own)** (reported, never the band):
  within the rule at all 61 points, with gain spreads of at most 1.1e-3
  (A) and 1.6e-3 (R1) and phase spreads of at most 2.7e-4 and
  5.7e-4 rad.
- **The declared Lambda_c of `rapid_slow`** (replica means,
  `rapid_slow.declared_Lambda_c_s`): 5.4552e-5 s (A) and 5.1391e-5 s
  (R1), against the primary's 5.4915e-5 s and 5.1711e-5 s.

**The overflow-bin sensitivity** (`reporting.wp5.overflow_sensitivity`;
computed in every replica: the edge 1e-3 s is edge index 51, with 20
bins at and above it and the last edge at 0.1 s). `l_eff^(O)/l_eff_s`,
replica means:

| reading | A | R1 |
|---|---|---|
| O0, the bins as they are (midpoint means) | 1.0089 | 1.0087 |
| O1, their mass at 1e-3 s | 0.9316 | 0.9405 |
| O2, their mass at 0.5005 s | 44.66 | 39.53 |
| O3, dropped, the rest renormalized | 0.8508 | 0.8750 |
| weighted histogram mass at and above 1 ms | 0.48% | 0.40% |
| share of the O0 first moment at and above 1 ms | 16.3% | 14.4% |

Timing the content of the bins at and above 1 ms at the overflow bin's
midpoint (O2) makes l_eff 40-45 times larger, and timing it at the
bin's lower edge (O1) makes it 6-7% smaller. Neither paper states how
RAPID times that bin (orientation 12.8); it is one of the owner's action
items for the WP5 exchange (card execution record, 2026-10-04).

**B6, case A under `OPENBLAS_CORETYPE=Haswell`** (`p8-r1/A_haswell`;
`evidence/wp5_report.json`, `B6`): exit 0, every V6 gate and W1-W5 pass
(table above). The informative mask and the two partial flavors' masks
equal the native ones, so no grid point differs (doc-writer recheck of
`wp5_informative` and `wp5_flavor_informative`). The largest difference
from native, relative to max|K| of the native run, is 5.2e-15 for
`wp5_rapid_slow_K` and 9.6e-16 for `K`.

**Equal to the P8a smokes** (doc-writer comparison). A's npz arrays
equal `00runs/tfm_c/2026-10-11/p8a-smoke-r3/A`'s bitwise in 79 of 80,
`case_sha256` the one that differs (the smoke ran an auxiliary config),
and its `reporting.wp5` record is equal. R1's `omega` and 14 `wp5_*`
arrays equal `p8a-smoke/R1_script/wp5_R1.npz` bitwise, and its
scalars, k_d resolution, RAPID-slow, overflow and identity records equal
`wp5_R1.json`. The P8a smoke tables ("P8a" above) therefore show the
values of record; they stay labeled there as smokes.

**Suites and shipped workflows**, first the implementer's evidence,
before the test author's retargets (`evidence/suites_summary.txt`,
`shipped_workflows_vs_fc24ac3.json`); the suites after the retargets
follow under "Independent tests":

- the full suite in the worktree, with the main checkout's data, at 6
  threads, before the retargets: 13 failed, 4948 passed, 59 skipped, 3
  xfailed, native and Haswell. All 13 pin the committed TRIGA configs:
  the card's H-10 tests and three P8a A2 tests in
  `tests/test_tfm_c_p8.py` (`test_committed_cases_hash_as_at_1437e08`, A
  and R1, and
  `test_resolved_configs_and_hashes_equal_the_1437e08_loader`). They
  fail by design and are the test author's to retarget (card, P8b Roles;
  orchestrator scope note in the execution record);
- 14 shipped workflow runs (the four `run_case` cases, V5 `run_tfm`,
  the three `run_noise` cases, five `run_benchmark` steps and
  `verify_review`) bitwise equal to `fc24ac3`'s, at 4 threads
  (`all_bitwise_ok` true).

**Independent tests (test author; commits `843f070` and `fffed2c`).**
Sources: the commits and the test author's records in
`00runs/tmp/TASK-20261002-02/P8b/test-author/{1,2}/` (`PROGRESS.md`,
`{wt,cl}_{native,haswell}.log`, `final_mods_{native,Haswell}.log`,
`mut/data_mutants.log`).

- **`tests/test_tfm_c_p8b.py`**, new, with the helper
  `tests/tfm_p8b_configs.py`: 51 nodes at `843f070`, 53 since `fffed2c`
  (`pytest --collect-only`, doc-writer check). Without `00runs/` the
  config tests run: G1 (the block byte for byte, once, directly before
  `  register:`, the pre-P8b file once it is deleted; with the history,
  the P8b commit changes these two files only and `configs/tfm/` is
  otherwise as at `1437e08`), G2, and the implementer's config mutants
  DM1-DM5. With the data: B7, B1/G2 on the run records, G3-G7 against
  `p7c-r1/r2` (G4 with the owner's run-root mapping), B2, B5, B6, C2 and
  C3. Every real-data test skips before it builds a path without the
  data.
- **The scalars re-derived** with no msrnoise call: K0 from
  `tools/tfm_b_p3.grouped_operator` (pooled born types) on each export
  and on the replica-mean tallies, Perron pairs by `numpy.linalg.eig`,
  T_0 from the card's definition. The module records the measured
  agreement: k, k_p, k_d and l_eff to <= 7e-15 relative,
  `beta_prompt_method` to <= 6.3e-15 absolute.
- **DMW1, the RAPID-slow K by an independent tRAPID-form assembly**
  (dense numpy, per production type) on every A replica and R1 seed 1
  (all five R1 replicas with `MSRNOISE_P8B_ALL_R1=1`): pointwise and
  abs-max <= 4.2e-12 on A and 7.8e-12 on R1 seed 1, against the card's
  1e-9 (the module's record of the measured values).
- **The partial flavors and the primary by the same assembly**
  (`fffed2c`, REV-843f070-01;
  `test_real_partial_flavors_and_primary_k_by_the_same_assembly[A, R1]`,
  R1 with `MSRNOISE_P8B_ALL_R1=1` only). The G_i blocks come from
  `grouped_operator`; only the element-kernel values `F_i[d, b](s)` come
  from the library's primary operator. Pointwise, the primary and all
  three flavors agree to <= 4.2e-12 on every A replica and 7.8e-12 on
  R1 seed 1 (the opt-in run: 397 s, 2.7 GB).
- **The retargets** of the card's H-10 list, each keeping its claim:
  `SHIPPED` and `CASE` carry the new case sha256 (physics unchanged);
  the P7c2 layout and run-of-record tests read the configs at
  `c76c05d`; the `c57c81b`-loader test reads the A config at `c76c05d`
  (`tests/test_tfm_c_p7c2.py`, `test_tfm_c_p7b3.py`,
  `test_tfm_loader_binned_binding.py`). The three P8a A2 pins of
  `tests/test_tfm_c_p8.py` read the configs at `1437e08`.
- **Mutants:** the test author's 12 config mutants, on a `git archive`
  export of `4e80b65` with the tests, are killed, with a clean control
  (`test-author/1/PROGRESS.md`); the implementer's config mutants
  DM1-DM5 also run inside the module. The 34 data mutants, on stand-in
  run trees, are killed with a clean control (`mut/data_mutants.log`,
  `PROGRESS.md`):
  DMW1-DMW3 (8 variants), the implementer's DM6-DM16 (13 variants) and
  13 of the test author's own. In the review round the verifier's V13
  (one `wp5_rapid_slow_prompt_only_K` entry x (1 + 1e-3)), its twin,
  two own mutants and DMW1 (A, seed 5) are killed with `fffed2c`
  (`test-author/2/PROGRESS.md`); the new test's docstring names V13
  among the changes it fails on.
- **Suites** (owl, exit 0, native and `OPENBLAS_CORETYPE=Haswell`, the
  test author's logs):
  - with the `843f070` tests, then uncommitted: 4973 passed, 100
    skipped, 3 xfailed in the worktree with the main checkout's data,
    and 4720 passed, 353 skipped, 3 xfailed in a CI-like clone of
    `4e80b65` with the tests and without the data. After a last edit
    the six changed modules gave 446 passed in the worktree and 399
    passed, 47 skipped in the clone, both kernels;
  - with the `fffed2c` test: 4974 passed, 101 skipped, 3 xfailed in the
    worktree, and 4720 passed, 355 skipped, 3 xfailed in the CI-like
    clone at `35f87c3` with that test.

**Review.** Round 1 (2026-10-12,
`.collab/reviews/2026-10-12-tfm-c-p8b-claude__claude-opus-5-5-r1.md`,
on `4e80b65`, `592afa6`, `843f070` and `35f87c3`): approve, with no bug,
no suggestion and three nits. The verifier:

- reran A, A under Haswell and R1 from a clean `git clone --no-local`
  at `35f87c3`, 12 threads: 80 of 80, 80 of 80 and 94 of 94 npz arrays
  bitwise equal to `p8-r1`, `case_sha256` and `source_sha256` included,
  and the attribution likewise;
- re-derived G1-G7 with its own code (G1 and G4 under the owner
  decisions, whose facts it checked), the scalars from the
  `grouped_operator` K0 with numpy (<= 4.4e-15 relative on A,
  <= 1.04e-14 on R1), the RAPID-slow K by its own tRAPID-form assembly
  (<= 8.1e-12 pointwise and abs-max, every replica of both meshes), the
  partial flavors on A (<= 2.5e-12) and the informative band from the
  npz;
- ran the suites: 4973 passed, 100 skipped, 3 xfailed in the worktree at
  `35f87c3`, and 4693 passed, 380 skipped, 3 xfailed in a shallow
  (`--depth 1`) CI-like clone, both kernels; its 27 extra skips against
  the test author's non-shallow clone are tests that need git history.

The nits and their repairs: REV-843f070-01 (test author: the partial
flavors' K checked only through their masks), fixed in `fffed2c`;
REV-592afa6-01 (doc writer: the placeholders and the test author's
evidence) and REV-35f87c3-01 (doc writer: the CAPABILITIES G4 row
claimed B1-B7 pass as written), fixed in `5095e4a`.

Round 2 (2026-10-12,
`.collab/reviews/2026-10-12-tfm-c-p8b-claude__claude-opus-5-5-r2.md`,
on `fffed2c` and `5095e4a`): approve, with no bug and no suggestion. The
three round 1 nits are verified fixed. The verifier:

- found `fc24ac3..5095e4a` still changing nothing under `src/`,
  `tools/`, `.github/` or `pyproject.toml`, and under `configs/` only
  the two TRIGA configs; `p8-r1` still verifies (`sha256sum -c` all OK,
  48 files, none newer than the list), so no case was rerun;
- killed its round-2 data mutants on case A semantically with the new
  partial-flavor node: V13, its twin V13b on `delayed_only`, V15
  (`prompt_only` seed 5 x (1 + 1e-8)) and V16 (`delayed_only` seeds 1
  and 2 swapped); V17 on R1 is killed by that node only with
  `MSRNOISE_P8B_ALL_R1=1`, as the docs state, and otherwise by the hash
  pins alone. Its test-code mutants CM_A to CM_E of the new node are
  killed;
- measured that node: <= 4.13e-12 on every A replica and <= 7.78e-12 on
  every R1 replica with the opt-in, pointwise equal to abs-max;
- ran the suites: 4974 passed, 101 skipped, 3 xfailed in the worktree
  at `5095e4a`, and 4693 passed, 382 skipped, 3 xfailed in a shallow
  CI-like clone, both kernels; every run collects 5078 nodes and none
  fails;
- checked the merges with `git merge-tree --write-tree`: into master
  `fc24ac3`, clean, tree `9b719874` (`5095e4a`'s tree); against
  `backlog-20261011` at `7560c60`, clean, tree `6d32573c`; against
  `iet-book` at `6c0afe0`, clean, tree `a5712ba5`. On scratch merge
  commits of both, seven modules (`test_tfm_c_p8b`, `p8`, `p7c2`,
  `p7b3`, `loader_binned_binding`, `p5` and `git_env_hygiene`) give 613
  passed, 1 skipped (the opt-in R1 node).

Its one new nit, REV-5095e4a-01 (doc writer: ragged reflows left by
`5095e4a`), is fixed in the register commit after the merge: the
paragraphs it names are reflowed with no word changed. P8b was merged
into master at `f7aac78`.

### P1c: born-group kernels, jackknife kernel term and chunking (TASK-20261121-03; commit `99a37a1`)

The library side of the born-type resolution and the band repair of the
paper-H card. Definitions, data contract and the pooled-export rule:
`docs/TFM_NORMALIZATION_ORIENTATION.md` 12.5 and 12.6; keys, loader rules
and the chunk and merge commands: `docs/reference/tfm.md`, "TFM kernel cases".

Two decisions after the plan, both owner rulings of 2026-11-22:

1. Criterion L-1 as written compared case A with
   `00runs/tfm_c/2026-10-09/p7c-r1/r2/A`. Master itself already differs
   from that record (52 keys, K by a relative 6.7e-16; 14 `wp5_*` keys and
   another `case_sha256` from P8b). Original: bitwise equal to `p7c-r1/r2/A`
   except `case_sha256`. Decision: the reference is a master run and
   `00runs/tfm_c/2026-11-05/p8a-r2/A`. Result: the branch equals both
   bitwise (80 keys; implementer's `PROGRESS.md`, not a review record).
2. Chunking of flow and delayed-column cases is not implemented; see the
   README note. Owner ruling 2026-11-22, "Later, if P5 needs it".
   Original: chunking is extended to these cases in P1c. Declined option:
   "extend now". Decision: P1c's refusal stays; before P5's MSRE runs
   their `run_tfm` wall is projected, and chunking is extended only if a
   run projects above the 4 h job cap.

### Distinct worker build of record and the comparison record (TASK-20261013-04 P2)

The P7b2 source (`tfm-tallies-p7b` at `407ddfefc`) built with
`-march=native` on a worker is a different binary from the owl build by
construction: compiler, HDF5, and MPI differ, so its `libopenmc` sha256
differs. It is registered as its own named record, `NECLUSTER_BUILD` in
`tools/tfm_c.py`, beside `P3_BUILD`, never merged into it. `P3_BUILD`,
`BUILD_RECORD_SHA256`, every existing run record,
`configs/tfm/registers/triga_p3.yaml`, and the P7c2 case of record are
unchanged. Every run record on either build names its host and carries
its own `libopenmc` sha256 and printed OpenMC commit. A run names its
build explicitly: `--build necluster` selects `NECLUSTER_BUILD`, while
the owl P7b2 path is named by its `--build-record` file; any other name
is refused, and no run falls back to whichever build happens to be
installed.

Stochastic tallies qualify by agreement within Monte Carlo statistical
uncertainty, never bit for bit across hosts: the `k_combined` means
agree within 2 combined sigma, the same rule as the `two_sigma_test` in
`tools/tfm_b.py`. Deterministic quantities compare exactly: input file
shas, build pins, thread count (`OMP_NUM_THREADS=12`), and the
cross-section library sha256. Bitwise equality of the `k_combined`
bytes and of the source-bank bytes is reported through `class_bitwise`
and never accepts or rejects a case across hosts. A case that fails
within uncertainty stops for the owner; it is never re-run with
different seeds.

Status: the named entry and the comparison driver are committed, and the
comparison rerun `compare-20261014b` executed 2026-10-14 (overall pass
True), so the 12 neutrality value cells below are filled from its
`decision_table.json`
(`00runs/TASK-20261013-04/P2/compare-20261014b/decision_table.json`).
The `eigen-rerun` row stays pending (recorded skipped when the deck and
reference arguments are absent) and the TRIGA V6 row stays deferred. The artifact that fills it is the
`decision_table.json` written by `compare` of
`scripts/necluster_compare_builds.py` (card item `E3.7`; the comparison
set is the card's `OQ-2` default: the deterministic and boundary cases
used for the P7b4 record — `_CLEAN_INPUTS`, `NEUTRALITY_INPUTS`,
`CLEAN_BASE_SP_SHA256`, `BORN_SP_SHA256`, and the eigen reference
`REPROV_SEED1_SP_SHA256` in `tools/tfm_c.py` — plus the register's TRIGA
V6 identity gates).

| Case | Quantity | Owl build value | Cluster build value | Statistical uncertainty | Agreement | Verdict |
|---|---|---|---|---|---|---|
| `neutrality`, `clean_base`, opt-in off | input shas, build pins, thread count, library sha (exact) | host owl, libopenmc 5bf20918…, threads 12, library 2789cb61…, inputs byte-identical | host worker 0 of the earlier list, libopenmc 1fa00279…, threads 12, library 2789cb61…, inputs byte-identical | none (exact) | exact match | pass |
| `neutrality`, `clean_base`, opt-in off | `k_combined` mean | 0.99473136 ± 0.00100754 (host owl, libopenmc 5bf20918…) | 0.99336894 ± 0.00094083 (host worker 0 of the earlier list, libopenmc 1fa00279…) | both runs' standard deviations 0.00100754 / 0.00094083, 2 combined sigma 0.00275702 | abs difference 0.00136241 ≤ 2 sigma 0.00275702 | pass |
| `neutrality`, `clean_base`, opt-in off | `k_combined` and bank bytes (reported only) | k bytes differ, bank bytes differ (reported) | k bytes differ, bank bytes differ (reported) | none (reported, never acceptance) | reported only, never gated (E3.4) | reported (case pass) |
| `neutrality`, `clean_base`, opt-in on | input shas, build pins, thread count, library sha (exact) | host owl, libopenmc 5bf20918…, threads 12, library 2789cb61…, inputs byte-identical | host worker 0 of the earlier list, libopenmc 1fa00279…, threads 12, library 2789cb61…, inputs byte-identical | none (exact) | exact match | pass |
| `neutrality`, `clean_base`, opt-in on | `k_combined` mean | 0.99473136 ± 0.00100754 (host owl, libopenmc 5bf20918…) | 0.99336894 ± 0.00094083 (host worker 0 of the earlier list, libopenmc 1fa00279…) | both runs' standard deviations 0.00100754 / 0.00094083, 2 combined sigma 0.00275702 | abs difference 0.00136241 ≤ 2 sigma 0.00275702 | pass |
| `neutrality`, `clean_base`, opt-in on | `k_combined` and bank bytes (reported only) | k bytes differ, bank bytes differ (reported) | k bytes differ, bank bytes differ (reported) | none (reported, never acceptance) | reported only, never gated (E3.4) | reported (case pass) |
| `neutrality`, `born`, opt-in off | input shas, build pins, thread count, library sha (exact) | host owl, libopenmc 5bf20918…, threads 12, library 2789cb61…, inputs byte-identical | host worker 0 of the earlier list, libopenmc 1fa00279…, threads 12, library 2789cb61…, inputs byte-identical | none (exact) | exact match | pass |
| `neutrality`, `born`, opt-in off | `k_combined` mean | 0.99473136 ± 0.00100754 (host owl, libopenmc 5bf20918…) | 0.99336894 ± 0.00094083 (host worker 0 of the earlier list, libopenmc 1fa00279…) | both runs' standard deviations 0.00100754 / 0.00094083, 2 combined sigma 0.00275702 | abs difference 0.00136241 ≤ 2 sigma 0.00275702 | pass |
| `neutrality`, `born`, opt-in off | `k_combined` and bank bytes (reported only) | k bytes differ, bank bytes differ (reported) | k bytes differ, bank bytes differ (reported) | none (reported, never acceptance) | reported only, never gated (E3.4) | reported (case pass) |
| `neutrality`, `born`, opt-in on | input shas, build pins, thread count, library sha (exact) | host owl, libopenmc 5bf20918…, threads 12, library 2789cb61…, inputs byte-identical | host worker 0 of the earlier list, libopenmc 1fa00279…, threads 12, library 2789cb61…, inputs byte-identical | none (exact) | exact match | pass |
| `neutrality`, `born`, opt-in on | `k_combined` mean | 0.99473136 ± 0.00100754 (host owl, libopenmc 5bf20918…) | 0.99336894 ± 0.00094083 (host worker 0 of the earlier list, libopenmc 1fa00279…) | both runs' standard deviations 0.00100754 / 0.00094083, 2 combined sigma 0.00275702 | abs difference 0.00136241 ≤ 2 sigma 0.00275702 | pass |
| `neutrality`, `born`, opt-in on | `k_combined` and bank bytes (reported only) | k bytes differ, bank bytes differ (reported) | k bytes differ, bank bytes differ (reported) | none (reported, never acceptance) | reported only, never gated (E3.4) | reported (case pass) |
| `eigen-rerun` at the `REPROV_SEED1` reference | input shas, build pins, thread count, library sha (exact), and `k_combined` mean (within 2 combined sigma) | pending | pending | the rerun's standard deviation with the reference's | pending | pending (recorded skipped when the deck and reference arguments are absent) |
| TRIGA V6 identity gates, read from the register read-only | deferred | not run by this driver | not run by this driver | none | deferred | deferred (campaign-grade frequency-domain replica checks) |

The driver runs each case on both builds with the same inputs, the same
12 threads, and the same library, then writes the table:

```bash
python scripts/necluster_compare_builds.py generate --out-root DIR --gw-base GW ...  # plan.json, every run directory on both builds
python scripts/necluster_compare_builds.py run --plan DIR/plan.json
python scripts/necluster_compare_builds.py compare --plan DIR/plan.json  # decision_table.json; a failing case exits 3
```

Each step records its own JSON, so a later step resumes; `extract`
reads one run directory's values on either side. The owl side is named
by its `--build-record` file and the cluster side by `--build
necluster` of `neutrality generate` and `eigen-rerun generate` in
`tools/tfm_c.py`.

## Paper-H limits (TASK-20261121-03 P1a)

Phase P1a (commit `b488f93`, branch `paperh-limits`) adds transport tools
for the open-TFM limits paper; it is no transport of record. Usage is in
`docs/reference/tfm_c_tools.md`, "Born-type moments, replica runs, and the offset report".

### What P1a adds

1. `tools/tfm_b_p3.py generate --tally-set p3bt`: born-type moment
   tallies `bt_mom` (51) and `bt_del_mom` (52) on mesh A and `r1_bt_mom`
   (61) on R1, collision estimator, filters reused, no new mesh element.
2. `--source-points`: separate source points at batches 60, 70, ...,
   150; the final bank is `source.150.h5`.
3. `tools/tfm_c.py eigen-replica` (seeds 1 to 20) with the site layer of
   `tools/tfm_msre.py` P3a, the cap gate, and the reprov seed-1 inputs
   check.
4. `fixed-source generate --source-exports --born prompt
   --source-points`, and `--build necluster`.
5. `eg-control generate|run|export` and `offset-report`.

### Results

Evaluated on owl without transport (criteria preregistered in the card;
values from the implementer's notes, scratch, not of record):

1. T-1 passes. The default seed-1 inputs of `tfm_b_p3 generate` equal
   master's byte for byte (four files; the spec differs only in
   `generated` and the tool path and sha256). `eigen-rerun generate`
   for reprov seed 1 still passes its check. P7c's `fixed-source
   generate` command (exports 1 to 5, meshes A and R1, 200000 x 218,
   seed 701, birth inheritance on) reproduces `settings.xml`,
   `tallies.xml` and `source.h5` of `p7c-r1/fs_seed701/run` byte for
   byte.
2. T-4 passes. The spec records `bt_bytes` = 1,272,241,152 B
   (3,066,684,792 B total tally memory). `--born prompt` on the P7c
   source keeps 49689 sites and drops 311, none outside A or R1.
3. T-5 passes. `offset-report` on one group (eigenvalue exports 1 to 5,
   fixed-source 701 and 702, R1, type-blind slice) gives
   0.00815356482305848, 0.0017707773656856973,
   -8.092036220949106e-05 and 0.007808243782459306, bitwise equal to
   `fixed_source_offset_out.json`.
4. T-2 and T-3 pass on a worker smoke (not of record): necluster worker
   1, cluster build (libopenmc `1fa00279`, printed commit `407ddfefc`),
   record `00runs/tfm_c-h-p1a-smoke2-2026-11-22/outputs/judge.json`. The
   statepoint mapping check is 0.0 for every array (`mapping_all_zero`
   true), and the worst born-type sum against `nu_mom`, `del_mom` and
   `r1_mom` is 9.61e-16 relative to each moment order's abs max (bound
   1e-12; `max_rel`). The `--site tnas` smoke ran after the review
   (not of record): build `407ddfefc`; the fixed-source and eg runs with
   `--site tnas` and the eg export exit 0, the preflight passed and the
   reader cross-check is 0.0 (record
   `00runs/tfm_c/2026-11-22/h-p1a-tnas-smoke-out`; the 200 MB cap left
   the fixed-source statepoint on the host).

The four modules `test_tfm_b_p3`, `test_tfm_c_necluster`,
`test_tfm_c_p7c` and `test_tfm_c_p7c2` gave 258 passed and 6 skipped on
owl; `test_tfm_c_p7b3` and `test_tfm_c_p7b4` were not run there.

## Paper-H limits (TASK-20261121-03 P1d)

Phase P1d (commit `1acb8d6`, branch `paperh-limits-p1d`, on P1a's
head `b488f93` with master `2b25275` merged) adds the TRIGA tools for
the A1 runs: the `h-*` and pilot budgets, `pool-exports`, the tally
sets `ms` and `ms-r3blind` with `ms-analyze`, `fixed-source generate
--subset-sites`, the fixed-point statistics and words W1 to W6 of
`offset-report`, and `mg-reference`. It is no transport of record.
Usage is in `docs/reference/tfm_c_tools.md`, "TRIGA A1 tools: h budgets, pooling, mesh
series, subsets (TASK-20261121-03 P1d)". Only `tools/tfm_b_p3.py` and
`tools/tfm_c.py` changed; `tools/tfm_b.py` is untouched.

### Results

Criteria D-1 to D-5 are preregistered in the card (phase P1d). The
values below come from the implementer's notes (scratch, not of record;
`00runs/tmp/TASK-20261121-03/P1d/implementer/1/PROGRESS.md`) and await
the verifier's reruns.

1. D-1 passes on owl and on a worker. The default `tfm_b_p3 generate`
   (seed 1), `eigen-rerun generate` (reprov seed 1, `--build necluster`),
   P7c's `fixed-source generate` (seed 701) and `eigen-replica generate`
   (seed 7, `p3bt` with source points) give inputs byte-identical to
   master's or P1a's; the specs differ only in `generated` and the tool
   fields. `offset-report` on the T-5 configuration differs only in tool
   fields. On a worker (necluster worker 1, cluster build `407ddfefc`,
   12 threads, Haswell kernel) the default `p3` export arrays (65 keys)
   are bitwise equal to those of the master and P1a tools.
2. D-2 passes on the same worker. `pool-exports` of two `p3bt` runs with
   source points (1000 x 20 batches, 10 inactive, seeds 11 and 12)
   equals the hand sum over 56 tally arrays (maximum relative
   difference 0.0, bound 1e-14), and a pool of one run is bitwise equal
   to the run's export (75 arrays, equal key sets). A second job pooled
   two real reprov exports (seeds 1 and 2) and `msrnoise.tfm` opened
   plain and pooled exports without refusal (a provenance warning only,
   as for the plain export).
3. D-3 passes for `ms-r3blind` (seed 13, 1000 x 20, 10 inactive): the sum-check
   maxima are 5.35e-16 (seed 13) and 6.21e-16 (seed 14); pooled 5.2e-16;
   bound 1e-12. Births outside the mesh are at most 2.4e-15 on A, A',
   R1 and R2. (A first smoke of 2000 x 12 with 2 inactive was refused by
   OpenMC, since `ifp_n_generation` 10 exceeds the inactive count; the
   run above is the second.) The spec's F18 memory estimates (generate only, owl) are
   250,822,656 B for A', 2,529,924,096 B for R2 and 21,504,000,000 B
   for R3, equal to 7 n^2 x 2 x 24 B. The full `ms` set was not run:
   R3 type-resolved holds 2.5e10 B of tallies (about a 16 GB
   statepoint), too large for a smoke of 10 minutes.
4. D-4 passes on owl. `--subset-sites 10000` on P7c's seed-701
   `source.h5` (50000 sites) and P1a's `fs_prompt` `source.h5` (49689
   sites) with `--subset-seed 901` twice gives equal index sha256 and
   equal `source.h5` bytes; seed 902 differs. The indices are unique
   (10000 of 10000) and 76 delayed-born sites are kept.
5. D-5 passes on owl: `mg-reference` on `p6b-r3/v8` with campaign
   `p6a-r1/v8` reproduces `decomposition_max_abs` with maximum relative
   difference 0.0 on X20 and X50 (bound 1e-12); the stored term arrays
   equal the recomputed ones.

The six touched modules (`test_tfm_h_p1a`, `test_tfm_b_p3`,
`test_tfm_c_necluster`, `test_tfm_c_p7c`, `test_tfm_c_p7c2`,
`test_tfm_h_p1c`) gave 387 passed, 172 skipped (132 for absent data)
and 0 failed on a c01 worker in 154 s. An earlier run of 30 modules
found one failure, a P1a test pinning `TALLY_SETS` to `('p3', 'p3bt')`;
the new sets are in `ALL_TALLY_SETS`.

### Memory of the mesh series

The implementer's smoke gave a peak of 15.31e9 B for `ms-r3blind`,
about 3 times the tally estimate of 5.01e9 B. That reading was a
measurement artifact (review `.collab/reviews/2026-11-22-paperh-p1d-
claude__claude-opus-5-5-r1.md`, REV-bdda126-01): `tfm_b_p3 run` records
`RUSAGE_CHILDREN.ru_maxrss`, and on Linux the resident high-water mark
of the forking parent folds into the child's value at exec. The
implementer's driver ran every export in-process, so each later run
inherited the driver's size after the previous export. Per process, the
verifier measured on a c01 worker (the review's smoke, not of record):

| set | run peak (B) | ratio to tally estimate | export peak (B) |
|-----|--------------|-------------------------|-----------------|
| `p3bt` | 4.26e9 | 1.39 | 8.67e9 |
| `ms-r3blind` | 6.20e9 | 1.24 | 15.25e9 |
| `ms` | 26.18e9 | 1.048 | 93.15e9 |

On TACC the P1t0c runs gave 26.04e9 B for `ms` (1.042 times the
estimate, alone and in concurrent runs; not of record). The full `ms`
set therefore fits the 40e9 B limit of the card (CG') with a margin of
35 %, and the `ms-r3blind` fallback is not expected to be needed. The
export is the larger risk: it holds both readers' copies, and the `ms`
export peaked at 3.7 times the tally estimate.

Commit `369d75a` writes an export estimate into the spec of the `ms`
sets, `tally_memory.export_peak_estimate`: 24 B per result, plus 80 B
per result of the largest tally, plus 3e9 B. It is calibrated on three
measured export peaks, not a bound; it gives about 99.7e9 B for `ms`
(7 % to 9 % above the measured peaks). The card's node memory of a c01
worker (262,989,064 kB) fits two such exports at once. `tfm_b_p3
generate` warns when the estimate exceeds the node, and `eigen-replica
generate` refuses an `ms` or `ms-r3blind` set whose export estimate
exceeds the memory of the named build's node (MemTotal). Since
`8ad86144` (card TASK-20261124-03 P4, T4) it also refuses these sets for
a build whose node memory the estimate does not carry: the estimate
guards the sites `necluster` and (with `--build tacc`) `tacc`, so the
default build (`p7b2`, the build record) is refused. The message
(`tools/tfm_c.py`) reads "... the export memory estimate guards only the
sites ['necluster', 'tacc'] (tools/tfm_b_p3.py NODE_MEMORY_BYTES
['necluster'], tacc added by --build tacc; card F16, F34): not generated".
Before that it passed such a build unchecked. The `run_memory.json` method string
now says that the caller's own high-water mark enters `RUSAGE_CHILDREN`
and records the caller's size at the start of the run
(`ru_maxrss_self_at_run_start_bytes`); the value is the OpenMC run's peak
only when the caller was small.

### Judgment calls and limits

1. The pilot budgets `h-pilot-1e5` and `h-pilot-2.5e4` (P x 55 batches,
   50 inactive, seeds 1001 to 1999) are the implementer's reading of
   the card's "50 + 5 batches".
2. `ms` adds a type-blind row tally per mesh (`ms_row_<mesh>`, about
   8000 x 3 x 2 x 24 B on R3) so that the sum check has a reference
   of the same events on every mesh.
3. Subsets are chosen by sha256 keys of seed, file and site index.
4. A pooled export is refused as a fixed-source source.
5. The cluster gateway returns text only: a worker's smoke was marked
   failed because it would not return npz and `source.h5` files, which
   stay on the worker with their sha256. The smoke took 665.7 s of
   driver wall, 66 s over the 10-minute guideline.
6. `eigen-replica run|export` and `pool-exports` take an opt-in
   `--no-h5`. A pool of one reprov export takes more than 40 s on owl
   (compression) and runs on the cluster.

Further points of the review round:

1. `fixed-source generate --from-source-points` files must be listed by
   the given `--source-exports` (via `_source_point_owners`, as for
   `--source-points`); a file that no export lists is refused.
2. `pool-exports` reads each run's birth inheritance from every record
   that names it (statepoint attribute, spec opt-in, replica record). It
   refuses a run whose records disagree, a run for which it is not
   established, and runs that differ.

### Budget h-1e5-60 (TASK-20261127-01 P1)

The budget `h-1e5-60` of `tools/tfm_c.py eigen-replica generate` extends
the budget of record `h-1e5` from 20 to 60 runs (owner 2026-11-27, "Run
21-60 on c01"; implementation commit `b36d2825`). Its values are
h-1e5's: 100000 particles per batch, 150 batches, 50 inactive. Several
rules follow:

1. The tally sets `p3` and `p3bt` take seeds 21 to 60; seeds 1 to 20
   stay under `h-1e5`, which still admits 1 to 20 only.
2. The mesh series (`ms`, `ms-r3blind`) is refused at this budget.
3. `production_settings` follows the h-1e5 rule (build of record, birth
   inheritance on, `p3bt` with source points).
4. The generate record (`tfm_c_replica_generate.json`) of this budget
   alone records `extended_set`: `task`, `extends` (`h-1e5`) and
   `seeds` ([21, 60]), and its own `production_rule` text.
5. `h-1e5`, `h-5e4`, `h-2.5e4`, the pilot budgets and the default are
   unchanged, as are their seed rules.

Usage is in `docs/reference/tfm_c_tools.md`, "TRIGA A1 tools: h budgets, pooling, mesh
series, subsets (TASK-20261121-03 P1d)".

The cases that consume seeds 21-60 are `triga_h60_R1` and `triga_h60_A`
(`docs/reference/tfm.md`, "TRIGA 60-replica cases (TASK-20261127-01 P3a; local, not
CI)").

## Paper-H limits (TASK-20261121-03 P1t3)

Phase P1t3 (commit `2dc6870`, branch `paperh-limits-p1t3`, on P1d's head
`b5b408c`) adds the TACC build and a `--site tacc` layer to
`tools/tfm_c.py` and `tools/tfm_b_p3.py`; the node-side files
`scripts/tacc_node_runner.py` and `scripts/tacc_site.py` gain an opt-in
`--empty-node` (`helpers/noisedt_gw/README.md`, "TACC site (P1t1)"). It
is no transport of record. Usage is in `docs/reference/tfm_c_tools.md`, "TACC build in the
TRIGA tools (TASK-20261121-03 P1t3)".

### The TACC build

The P1t2 build of the P7b2 source (`tfm-tallies-p7b` at `407ddfefc`) on a
partition node is registered as `TACC_BUILD`, with `TACC_BUILD_NAME`
`'tacc'`, beside `NECLUSTER_BUILD` and never merged into it or into
`P3_BUILD`. It is a third binary by construction (compiler, HDF5 serial,
MPI off, `-march=native`). Values are those of the P1t2 record
`00runs/TASK-20261121-03/P1t2/build_record_tacc.json`, sha256
`53ea10c3...40fb3f7` as `TACC_BUILD_RECORD_SHA256` (cited from
`summary.json`, `build_values`).

| Build | `--build` | Executable sha256 | `libopenmc` sha256 | Printed commit |
|---|---|---|---|---|
| owl P7b2 / P3 | `p7b2` | `P3_BUILD` (unchanged) | `P3_BUILD` (unchanged) | `P3_BUILD` |
| necluster | `necluster` | `NECLUSTER_BUILD` (unchanged) | `1fa00279...` | `407ddfefc` |
| tacc | `tacc` | `a3c81ec1...` | `4ab46268...` | `407ddfefc` |

The abbreviations are the first eight hex digits; the full values are
`TACC_BUILD` in `tools/tfm_c.py`. The necluster and tacc libraries differ
by construction, so a result compares across them within Monte Carlo
uncertainty only, as in the necluster comparison above.

`--build tacc` is taken wherever P1a and P1d take `--build necluster`:
`eigen-replica generate` (all tally sets and budgets), `fixed-source
generate` and `eg-control generate`. `neutrality`, `eigen-rerun` and the
`tfm_msre.py` tools refuse it. The h budgets count as production on
`tacc` as on `necluster` (`H_RECORD_BUILDS`); the default budget's
production rule stays on `necluster` only. `prerun_check` pins the
executable, `libopenmc` and the printed commit: another binary under
`--build tacc` (the owl P7b2 or P3 build, for one) is refused, exit 2.

The `ms` and `ms-r3blind` generates under `--build tacc` also run P1d's
export-memory check against the TACC node: the spec's memory estimate
gains `tacc` in its node memory, fit and concurrency tables
(`TACC_NODE_MEMORY_BYTES` in `tools/tfm_c.py`, the smaller of the two
measured nodes' `MemTotal`, 527,314,408 kB, from the card's F34 entry and
the P1t0 records). `tools/tfm_b_p3.py` and every necluster record are
unchanged (merge `771f66b`).

### The `--site tacc` layer

`eigen-replica run`, `eg-control run` and `fixed-source run` take
`--site tacc` inside a unit of
a `tacc_node_runner.py run` chunk. Required options:

| Option | Content |
|---|---|
| `--node-index K` | the node index; records say `tacc node K` |
| `--env-record PATH` | `necluster_env_probe.py --site tacc` on that node class: site `tacc`, class `tacc-bergamo`, the P1t0 CPU model string; this node's own CPU model with `avx512f` is checked at run time |
| `--site-config-sha256 H` | the sha256 of the user-local site config (64 hex) |
| `--job-preflight FILE` | the chunk's `preflight.json` (the runner's `{job_preflight}`) |
| `--job-preflight-sha256 H` | its sha256 (the runner's `{job_preflight_sha256}`); the file's own sha256 must equal it |

Differences from `--site necluster`:

1. No cap check: `--cap-s`, `--project-from` and `--worker-index` are
   refused with `--site tacc` (owner 2026-11-21: no cap on TACC). The
   per-run timeout is the runner's `--unit-timeout`; node-hours are
   reported.
2. The per-run load and process polls are replaced by the job preflight,
   taken once per chunk before any unit and pinned by sha256. It must
   name `tacc node K`, be ok, hold the 1-minute load limit and no
   `openmc` process, and show the node empty (below). A preflight
   without the empty-node check is invalid input (exit 2: run the
   chunk with `tacc_site.py submit --empty-node`); a node that is not
   clear is a run not started (exit 3, with a refusal record). Under
   `--purpose production` (P1t4b, below) only our own processes are
   judged; the rest is recorded.
3. Every host field is `tacc node K`. Since P1t4b (owner 2026-11-22,
   "scrub and scan at fetch only") the tool does no scrubbing of its own
   (the P1t3 scrub of paths, user, account and domain, and the
   `platform.node()` relabeling, are removed): records written on the
   node keep the real node name and paths. `tacc_site.py fetch` was the
   one place that rewrote them (below); since 2026-11-26 (owner, "Tool:
   plain rsync, no scan") it copies them as they are, and a fetched tree
   keeps the site's values (`helpers/noisedt_gw/README.md`, "TACC site
   (P1t1)", working rule 5). The tool reads and
   pins the policy as `TACC_IDENTITY_POLICY`.
4. At the end of the run an occupancy sample is recorded (other users'
   process count and CPU share, counts only); it is reported, not judged.

### The empty-node rule

The partition forces `OverSubscribe`, so `sbatch --exclusive` does not
keep other jobs off a node (P1t0b; owner ruling 2026-11-22: check that a
node is empty before taking performance numbers). `tacc_node_runner.py
run --empty-node` takes two occupancy samples of 5 s in its preflight,
by the method of the P1t0b preview. The node is not empty when:

1. Slurm lists another user's job on the node, or
2. other non-system users' processes use more than 0.25 core in a
   sample, or
3. only when `/proc` hides other users: the residual busy cores (not
   ours, not system, not visible) exceed 2.0 in two consecutive samples.

An idle process of another user alone is reported, not judged. The
thresholds are `OTHER_CPU_LIMIT` and `RESIDUAL_LIMIT` in the runner.

### Privacy at fetch only (P1t4b)

Owner ruling 2026-11-22, "Yes, scrub and scan at fetch only" (card
TASK-20261121-03, the owner's chat and AskUserQuestion entry of that
date, asked because the node-side copies between the site and owl were
becoming complicated). It supersedes the node-side checks C-3 of P1t3 as
first written (a scrub on the node and a leak scan at `sync-in`):

1. Files on the site keep real paths. There is no node-side scrub and
   no resolver. `sync-in` ships its sources without a leak scan (a
   5-digit number from the work-root path matched in the numeric data
   file `openmc/data/BREMX.DAT` of the export interpreter copy; the file
   is kept, since gamma noise will need bremsstrahlung data, owner
   2026-11-22, and no allowance is needed).
2. Original rule of 2026-11-22, replaced 2026-11-26 by a plain rsync with
   no scrub and no scan: `tacc_site.py fetch` skips `__pycache__`, rewrites every text file's
   TACC values from `tacc.json` (the work and keep roots to
   `<tacc-work>` and `<tacc-keep>`, node K to `tacc node K`, the user,
   account, allocation and domain to labels), then runs both leak
   checks on the fetched tree. A private value left in text, a file name, an
   npz, h5 or gz file fails the fetch, exit 1, not of record. The scans read
   every `.npz` and `.h5` file by its decoded contents
   (`helpers/noisedt_gw/leak_decode.py`; the fetch refuses without it) and every
   `.gz` file decompressed; other binary formats are read as bytes. A file name
   that holds a value is written `<hit>` in the fetch record, and the rewrite
   covers `speed_partition` too. The fetch record lists each rewritten file with
   its node-side and fetched sha256, and `gather` accepts the pair.
3. The rule that no private TACC value reaches a tracked file or a
   message stands; since 2026-11-26 it is kept at commit and send, by
   `tacc_leakscan.py` on what is derived from a fetched tree, not at
   fetch. The rule's "owl record" part was dropped on 2026-11-26 (owner,
   "Tool: plain rsync, no scan"); the earlier text read: "The rule that
   no private TACC value reaches an owl record, a tracked file or a
   message is unchanged." As first written (2026-11-26): "never
   committed or shipped"; owner 2026-11-27, "Text only": the scan covers
   text (record, fixture, doc, card, review, text sent off owl); fetched
   binary exports copied off owl (e.g. as a gateway job input) are not
   scanned and go only to our own cluster.

### Purposes: production and speed (P1t4b)

Owner ruling 2026-11-22 (AskUserQuestion on clean TACC rates): speed
tests use the exclusive partition of the same nodes, production runs
the oversubscribed one, where other users are not a concern. The user-local
`tacc.json` gains the key `speed_partition` (placeholder in
`scripts/tacc.json.example`; never a tracked value). Both
`tacc_site.py submit` and `tacc_node_runner.py run` take
`--purpose production|speed`:

| Purpose | Partition | Empty-node check and in-run occupancy |
|---|---|---|
| `production` (default) | `partition` | recorded, `judged` false; never refuses, stops or marks a run for sharing |
| `speed` | `speed_partition` | judged; needs `--empty-node`; a node not empty exits 3 |

Under `production` the preflight's load and `openmc` tests count only
this user's processes (a leftover `openmc` of ours still refuses, exit 3);
the node's 1-minute load and other users' `openmc` processes are
recorded. `speed` keeps the full check described above. Commit `3f309ef`;
the owner's own-process ruling is in the card (2026-11-22, purpose
split entry).

### Layout `fill`, in-run occupancy and the export interpreter (P1t4b)

Commits `96a33ff` (implementation), then the fetch-only rounds
`f9eeeb7`, `11aafa3` and `7f37409`. No transport of record.

1. `--layout fill` (opt-in; `packed`, `socket` and `node` unchanged):
   m = floor(cores per socket / threads) units per socket placed as
   `packed` places them, then at most one leftover unit bound to every
   remaining core of the node (admitted only when at least `--threads`
   cores remain). The limit is the node's cores, not 240. With 12 threads
   this is 21 units (the 21 x 12 layout of the owner's ruling of
   2026-11-22, "Center on 21 x 12"); with 16 threads, 16 units (16 x 16,
   8 per socket on all 256 cores). More than 2m + 1 units (2m when no
   leftover unit fits) and threads below 1 are refused, exit 2.
   `prerun_check` still refuses a thread count other than 12
   (`RUN_THREADS`), so 16 x 16 and 2 x 128 are plain OpenMC units outside
   the TRIGA tools (owner 2026-11-22, accepting OQ-32 of the card).
2. `--sample-every S` (opt-in; needs `--empty-node`): a sampler thread
   takes an occupancy sample (5 s window, counts only) every S seconds
   from the preflight until the last unit ends, into `occupancy.jsonl`
   (listed in `SHA256SUMS`). Each unit's row in the chunk manifest gains
   its samples, the largest gap, the verdict and `clean` (preflight
   empty, verdict empty and the largest gap at most 3 S). Under
   `--purpose production` these are recorded, not judged.
3. Export interpreter. `scripts/tacc_export_requirements.txt` holds the
   25 base pins byte for byte plus the hash-pinned runtime closure of
   owl's `.venv` openmc package; `necluster_env.py spec --export` checks
   it and `necluster_env.py build --site tacc --spec FILE
   --openmc-python DIR` builds an environment from it with a copy of
   owl's `openmc` Python package (without `libopenmc.so`, per-file
   `SHA256SUMS`) as a path entry, so exports can be written on the node
   (owner 2026-11-22, default of OQ-31). `--site tacc` of
   `necluster_env.py` keeps real paths on the node; `scrub --site tacc`
   refuses, exit 2 (the fetch no longer scrubs either, since 2026-11-26).

### Packed runs (`--packed`, TASK-20261124-01 P1)

Owner 2026-11-24, "Pack 2 runs per worker" (original, owner 2026-10-28: one
of our jobs per worker). The `--site necluster` run commands of
`tools/tfm_c.py` (`eigen-replica`, `fixed-source` and `eg-control` `run`)
take an opt-in `--packed`: two runs share one c01 worker, each in its own
slot lease and each at 12 threads (`RUN_THREADS` is unchanged). The
checks, the preflight bound (1-minute load 44.0 or less, at most one
`openmc` process) and the cap-gate factor 1.25 are those of the MSRE
paragraph, "Packed runs" in `docs/MSRE_OPENMC_TFM.md`. Without `--packed`
the records are unchanged.

### Limits

1. A packing other than 12 threads per run is outside the TRIGA tools
   (`RUN_THREADS` in `prerun_check`); the layouts `packed` and `socket`
   keep their limits (at most 10 units per socket, 240 cores).
2. A `--site tacc` unit needs an env record from the probe run on its
   node; none of record exists yet.
3. The empty-node text above (the node is refused when not empty)
   holds under `--purpose speed`; under the default `production` only
   our own processes are judged. The default preflight therefore
   differs from P1t3's: it gains `purpose`, `ours`, `judged` and `rule`,
   and its `checks` count only our processes (owner ruling 2026-11-22),
   so the card's B4-1 statement that the default preflight equals the
   base's is superseded by the 2026-11-22 rulings; it still holds for
   the binding plans, `submit` and the necluster records.

## Paper-H TRIGA production replicas (TASK-20261121-03 P3-T; local, not CI)

Phase P3 of card TASK-20261121-03 has a TRIGA half and an MSRE half;
this section is the TRIGA half (the MSRE half is in
`docs/MSRE_OPENMC_TFM.md`, "Paper-H production-h replicas on deck c3").
It produced records and no code. Values are from
`00runs/TASK-20261121-03/P3/triga/p3t_verdicts.json` and
`rejudge_n10/rejudge_n10.json` (sha256 `193308f4`), and from the review
`.collab/reviews/2026-11-24-paperh-p3t-claude__claude-opus-5-5-r1.md`
(approve with suggestions), which recomputed every verdict with
independent code (per replica within 4.2e-15 relative).

### What ran

1. Twenty replicas, seeds 1-20, budget `h-1e5` (100000 particles, 150
   batches, 50 inactive), tally set `p3bt`, source points from batch 60,
   `secondary_birth_inheritance` on. Build of record `tfm-tallies-p7b`
   (printed `407ddfefc`, libopenmc sha256 `1fa00279`, 12 threads, probed
   Haswell kernel), one run per cluster worker. The workers were c01
   workers 0, 1, 2, 4, 5, 6, 7, 9, and 11.
2. Walls were 6594 to 7966 s against the 12600 s timeout, peak RSS at
   most 4.47e9 B, and the budget was 44.8 worker-hours (runs 42.1).
3. Seed 2 was run twice. The first export was refused: tally 8
   (delayed-nu-fission and decay-rate by delayed group) had NaN in one
   of 12 bins (family 6, decay-rate). OpenMC had scored it. The second
   run is finite and is the seed-2 replica; the first is not used.

### Results

| criterion | reading | value (limit) |
|---|---|---|
| R-1 | pass | 20 of 20 exports pass; BT sums at most 4.0e-14; mapping 0.0; pool-of-one identity bitwise for 20 of 20; replica-set check clean |
| R-4 | pass | pooled beta (R1) against IFP: replica-mean z -1.03 (2); TFM beta -0.30 % against IFP; paired z -1.14 |
| R-5 | family 5 a finding, family 3 recorded | see below |
| R-3 | stop under the original rule, recorded under the re-judgment | see below |
| R-6 | reported | Lambda_c^op +1.24 % against k Lambda_IFP, z 14.82 |
| R-7 | reported, both targets met | IFP beta_eff se 0.236 % (0.25 %); Lambda_eff se 0.072 % (0.15 %) |

R-7 is not in `p3t_verdicts.json`; its values are the review's
independent computation on the 20 replicas, kept in
`00runs/TASK-20261121-03/P3/triga/r7_records_review/agg.json` (sha256
`eb8a23b3`, `SHA256SUMS` beside it).

**R-5, per family (R1 pooled TFM beta against IFP).** All six families
have replica relative se at most 5 % for both estimates and are judged.
The z values for families 1 to 6 are 0.21, 1.35, -2.24, 0.78, -3.39,
and -1.27. Family 5 (TFM against IFP -1.88 %, z -3.39) is a finding;
family 3 (-1.59 %, z -2.24) is recorded. The family 5 entry goes into
the register `configs/tfm/registers/triga_h.yaml` that P5 creates.

### R-3: the cross-build comparison

The rule, preregistered: R-3 compares the new seeds 1-5 against the
reprov seeds 1-5 (n = 5 each) for six quantities, with
z = |mean_new - mean_old|/sqrt(se_new^2 + se_old^2); z at most 2 is
consistent, 2 to 3 is recorded with hypotheses, and z above 3 stops.
The reprov runs used the build `1f95c65b9`, 1e4 particles per batch
and inheritance off. Q-build compares the 20 new runs with the old
five on the global mean fission-to-fission time T, by the same z.

Result under the original rule: z was 1.59 for `k_combined`, 0.53 for
IFP beta_eff, 1.37 for IFP Lambda_eff, 0.98 for TFM beta (R1 pooled),
4.36 for TFM Lambda (R1 pooled, +0.72 %), and 3.39 for T (+0.57 %).
Q-build was 4.19 (+0.66 %). Both stopped the phase.

**Judgment made after the results (owner, 2026-11-24).** The owner
ruled that the old arm be ten seeds: reprov seeds 6-10 were run with
the reprov build (printed `1f95c65b97d0`, libopenmc `d02cc69b`, 36
threads as reprov, 1e4 x 150 with 50 inactive, `p3` tallies, inheritance
off, on the LAN host), and R-3 and Q-build were re-judged with the old
arm at n = 10. The new arm is unchanged (seeds 1-5 for R-3, all 20 for
Q-build), and a z above 3 would still stop. The original n = 5
statement is kept above. This is not a preregistered rule.

| quantity | z, original (n = 5) | z, re-judged (n = 10) |
|---|---|---|
| `k_combined` | 1.59 | 0.63 |
| IFP beta_eff | 0.53 | 0.58 |
| IFP Lambda_eff | 1.37 | 2.02 |
| TFM beta (R1 pooled) | 0.98 | 0.09 |
| TFM Lambda (R1 pooled) | 4.36 | 1.39 |
| T | 3.39 | 1.06 |
| Q-build (new 20) | 4.19 | 1.53 |

After the re-judgment the stop is lifted. IFP Lambda_eff (z 2.02) is
recorded; the other quantities and Q-build (+0.32 %) are consistent.
Hypotheses for the recorded value:

1. Statistics. The old arm's mean barely moves when seeds 6-10 are
   added (reprov 6-10 against 1-5: IFP Lambda z 0.27, TFM Lambda z
   1.99, T z 1.86), while its se falls by 43 %. The z of 2.02 is a
   smaller se, not a shift. The spread of T is 0.34 % in reprov seeds
   1-5 and 0.74 % in seeds 6-10. This is the hypothesis the records
   support.
2. The batch size (1e5 new, 1e4 old) and the birth-inheritance setting
   (on new, off old) differ between the arms and are not separated. A
   diagnostic at 1e4 per batch on the build of record, inheritance off
   (seeds 1, 2, 3, and 5; not of record), reads IFP Lambda z 0.04
   against the h-1e5 runs. That bounds the two conventions jointly and
   argues against both.

An earlier card entry read the inheritance setting as off in both arms;
the new runs have it on, and hypothesis 2 corrects that.

### No build or site effect

A first diagnostic (the 1e4 runs above) read z 3.10 for TFM Lambda
against reprov and 0.83 against h-1e5, and was first read as a build
effect. Two checks superseded that reading.

1. Code. The only default-on difference between the builds `1f95c65b9`
   and `407ddfefc` in the lifetime, time, and born-type tally code is
   that (n,xn) and split neutrons keep the parent's lifetime clock and
   delayed group. On a short run on the LAN host with both builds at
   12 threads and the same inputs, the source banks are bitwise equal,
   `k` differs by 2.5e-14, the global T by +7.44e-9, and Lambda_IFP by
   +9.1e-9: a code effect of about 1e-8, against the +0.86 % that
   was to be explained.
2. Data and site. All 148 data files the TRIGA runs read (143
   nuclides, 4 S(a,b) files, and `cross_sections.xml`) have equal
   sha256 in the cluster's copy and the development workstation's
   copy. Seeds 6-10 run with the
   build of record on the LAN host (1e4 x 150) differ from the cluster
   diagnostic by -0.16 % in TFM Lambda (z -0.36) and from reprov seeds
   1-5 by +0.79 % (z 1.99). Seed for seed, the reprov-build runs 6-10
   equal the build-of-record runs on the same machine (`k` within
   4.6e-14, Lambdas within 1.6e-8).

The gap therefore does not follow the build or the site. The
hypothesis the records support is that the reprov seeds 1-5 lie low by
chance and that their spread understates the true one. Batch size and
inheritance are bounded only jointly, by the 1e4 diagnostic above.

**Q-build for the next phase.** Paper-H P4 reads Q-build at the old arm
n = 10, z 1.53 (owner, 2026-11-24); the original-rule value 4.19 stays
recorded.

**Seed 4 diagnostic.** The diagnostic export of seed 4 was refused
(R1 born-type against P2 tallies, 3.41e-5). It is one destination bin
(973, R1 top layer, z 14-20 cm) in all six families, from one (n,xn)
neutron born above R1; with inheritance off, such a neutron counts in
the tally without the `MeshBorn` filter only.

### R-6: R1's known Lambda excess

The operator's Lambda_c^op equals k_TFM Lambda_TFM within 3.3e-9 per
replica, so R-6's +1.24 % (+1.2422 %, z 14.82, paired z 20.3) is R1's
Lambda_TFM/Lambda_IFP excess of +1.239 % plus k_TFM/k_combined
(+3.3e-5). It is the known excess: the P2 type-blind R1 ratio was
1.0124 +- 0.60 % (register entry `r1-lambda-vs-ifp-scalar`). Both
sides come from the same 20 exports, so there is no old-arm se.

### Records

- Verdicts: `00runs/TASK-20261121-03/P3/triga/p3t_verdicts.json`;
  run index `records_index_r2.json`; judge outputs
  `00runs/TASK-20261121-03-P3t-judge2-2026-11-24`.
- Re-judgment: `00runs/TASK-20261121-03/P3/triga/rejudge_n10/`
  (`rejudge_n10.json`, `rejudge.py`); reprov seeds 6-10:
  `reprov610_tnas_2026-11-24/` (statepoints stay on the LAN host).
- Diagnostics (not of record): `diag1e4_compare.json`, and
  `00runs/TASK-20261121-03/P3bd/` (`xs_compare.json`,
  `site_compare.json`, `tnas_seeds_2026-11-24/`).
- R-7: `r7_records_review/agg.json` in the same directory.
- Statepoints of the 20 runs stay on the cluster with their
  `SHA256SUMS`; a read-only job found all 763 listed files equal.

## Cluster kernels in the binding check (P4t)

Phase P4t of card TASK-20261121-03 (A1.9.13; implementation `720210d7`).
It changes `msrnoise` only: no tool, fork, build or pin changes.

### Why

The P4 binding check of the fixed-source kernels generated on the cluster
refused them in `provenance_chain`. Their manifests carry
`build_record: null`, since the cluster build has no P7b2-style record,
while version 2 required `{path, sha256}` and, with the spec read, a spec
`expected_build.build_record` equal to it. Every other kernel check
passed, but the binding checks (`binding_inputs`, `kernel_validated`,
compatibility, `no_kernel_share`) never ran on a cluster kernel. Source:
the card, A1.9.13, facts T1 and T2.

### The cluster path

A version-2 CE manifest whose `build_record` key is present and JSON null
takes the cluster path. Every other value takes the path of the P7b2
kernels, unchanged. On the cluster path the kernel passes
`provenance_chain` only if all of C1-C6 hold, each a refusal with its own
detail text (list: `docs/reference/tfm.md`, "TFM export checks",
`--cluster-build-record`):

| Item | Requirement |
| --- | --- |
| C1 | manifest run binary equal to the package copy of the cluster build, `build_check.run.equal` true |
| C2 | spec present and verified, `expected_build` the same build with `build_record` null |
| C3 | `run_info.json` present and verified, same binary |
| C4 | site run record beside `run_info.json`: necluster, of record, build check equal, CPU class c01 passed, spec, run_info and statepoint sha256 equal to the manifest's |
| C5 | environment record of the site run present with its recorded sha256, CPU class c01 |
| C6 | the redacted cluster build record, supplied by the caller, its sha256 the package pin, its three build values equal to C1's |

The constants are in `msrnoise.tfm.readers`: `TFM_C_NECLUSTER_BUILD`
(a copy of `NECLUSTER_BUILD` of `tools/tfm_c.py`; the package never
imports `tools/`) and `TFM_C_NECLUSTER_BUILD_RECORD_SHA256`
(`0474211e...`, the pin of `tools/mgxs_surrogate.py`,
`NECLUSTER_BUILD_RECORD_SHA256`). Owner ruling OQ-52 (2026-11-24): C6 is
required, not values only. The C6 file is the redacted build record of
the cluster build of record, shown by its label `<cluster build record>`.

### Interfaces

- CLI: `--cluster-build-record FILE`. Supplied while no opened kernel
  takes the cluster path, it is refused (exit 2, check record written).
- `validate.open_artifact(..., cluster_build_record=)`, keyword-only,
  default None; `validate.takes_cluster_path(path)` tells whether a
  kernel is a cluster kernel.
- `run_tfm`: `source.cluster_build_record: {path, sha256}`, applied to
  `source.fixed_source` (single and set) and to
  `reporting.cross_mesh.fixed_source` (`docs/reference/tfm.md`, "TFM kernel cases").
- Binding then runs unchanged; no gate record links a cluster kernel.
  A kernel that takes the cluster path gains `cluster_path` values in its
  `provenance_chain` record, also when no build record is supplied. The
  `cluster_build_record` entry of the check record and the run manifest
  input appear only when the input is given; a P7b2 kernel gains no key.

### Reading the chain

The chain files (spec, run_info, site run, env record) are read at their
recorded paths, which resolve on a cluster worker only. The re-judgment
of P4's P1 parts (P4t-R, after landing) therefore runs on a worker and
reads the originals; owner ruling OQ-53 (2026-11-24): no re-root option.
If a chain file is gone or changed, the run stops for the owner. Its
results are not part of this phase.

## Independent-source kernel sets and the identity analysis (P5t)

Phase P5t of card TASK-20261121-03 (A1.9.14; implementation `7358db2f`).
It changes `msrnoise` only: no tool, fork, build or pin changes. Owner
rulings of 2026-11-25: OQ-54 (the identity reference is a pinned
analysis) and OQ-55 (strict conditions for kernels on several sources).

### Why

The paper-H TRIGA case binds four fixed-source kernels (FS_1 to FS_4),
each from its own run and so its own `source.h5`, to the 20 eigenvalue
replicas. `bind_fixed_source_set` required one source for the set and
refused them. The V6 identity check needed a `gates_v2` record listing the
20 replicas; the nearest record has two false gates (neutrality and
`lambda_resolved_vs_IFP_2sigma`), which `load_gate_record` refuses. Source:
the card, A1.9.14 facts.

### Kernel sets across sources

- `sources: independent` with `source_sha256 {kernel id: sha256}` on the
  set. The check `kernel_set_source` then requires every kernel's source
  sha256 to be known and equal to its pin, and the pins to name the set's
  kernels exactly and to differ pairwise. The record values are `{mode,
  per_kernel, pins}`.
- The loader requires `kernel_term: jackknife` on the primary set. The
  jackknife pools are bound with the subset of the pins of their kernels.
- On the cross mesh the set is accepted only as the primary set's runs:
  kernel i has primary kernel i's statepoint and source sha256
  (`kernel_set_same_runs`), and the primary is independent with jackknife
  and the same number of kernels.
- Shared-source sets, and every record they write, are unchanged.
  `docs/reference/tfm.md`, "Independent-source kernel sets and the identity
  analysis", has the full rules.

### The identity analysis

`verification.identity.analysis {path, sha256}` replaces `gate_record`
(exactly one of the two). It is a `tools/tfm_b_p3.py analyze` result,
checked for its pin, kind `analysis`, phase `TFM-B P3`, and for holding
each case replica once and no other. The V6 identity values and
tolerances are unchanged. The analysis that P5c will build for the TRIGA
cases is expected to carry the two false gates named above. Whatever gates
an analysis has are recorded verbatim in the manifest's
`inputs.identity_analysis.gates_summary`; they are not waived, and no gate
is judged from the analysis, which links no build.

### Interfaces

- `validate.bind_fixed_source_set(..., sources='shared', source_pins=None,
  same_runs=None)`; `verification.identity_analysis(path, sha256)` and
  `verification.check_analysis_replicas(analysis, datasets)`.
- Outside this phase: `tools/tfm_c_attribution.py` reads
  `identity['gate_record']` and does not yet handle a case with an
  analysis (card, execution record).

## Paper-H cases of record (TASK-20261121-03 P5c; local, not CI)

Phase P5c of card TASK-20261121-03 wrote three TRIGA configs and the
register `configs/tfm/registers/triga_h.yaml` (sha256 `e6b14682...`, full
value `e6b1468211eab06759c0f15f0cce4a55ceb7c02025eef9afdfde836905cb1423`)
before any P5r run. No result is recorded here: the runs and their
readings come with P5r. The configs read pinned `00runs/` records, so they
are local, not CI. The kernels' provenance chain resolves on a cluster c01
worker only, so they run there.

Each config equals its base after `config.load_tfm_case` resolution except
the keys below. Every threshold, grid, region, mode, detector, reporting,
and wp5 block is the base's.

| Config | Base | Changed keys |
| --- | --- | --- |
| `triga_h_R1.yaml` | `triga_p3_R1.yaml` | list below |
| `triga_h_A.yaml` | `triga_p3_A.yaml` | list below (the base has no cross mesh) |
| `triga_p3_R1_sd1.yaml` | `triga_p3_R1.yaml` | `name`, `outputs.dir`, `source.fixed_source.support: common` (SD-1) |

For `triga_h_R1.yaml` and `triga_h_A.yaml`:

1. `name`, `description`, `outputs.dir` (`00runs/tfm_c/triga_h_R1`,
   `00runs/tfm_c/triga_h_A`).
2. `source.replicas`: the 20 P3-T run exports (seeds 1 to 20, h-1e5, on the
   cluster build of record), each pinned by the sha256 of its
   `tfm_b_matrices.npz`.
3. `source.fixed_source`: the P4 kernels FS_1..FS_4 on the case's mesh,
   with `born: prompt`, `kernel_term: jackknife`, `sources: independent`,
   and each kernel run's `source.h5` pinned in `source_sha256`.
   `triga_h_R1.yaml` also sets `reporting.cross_mesh.fixed_source` to
   FS_1..FS_4 on mesh A, independent, with its own pins.
4. `source.gate_records` removed (one build, so no record links it) and
   `source.cluster_build_record` added: `00runs/wp2_surrogate/2026-10-18/
   p3b-implementer-a2/build_record_necluster/build_record.json`, sha256
   `0474211e22f39eb3e2efd28b3e68d29a897e26de23293fd58fcfe843bf07ca84`.
5. `verification.identity.analysis`: the step-AR `tfm_b_p3 analyze` result
   `00runs/TASK-20261121-03/P5/identity_analysis/analysis.json`, sha256
   `08a0c9a279b7560b19bf7d3fb765cdf55dfe80721a5cd6642c0562c3a7edaa78`.
   No verdict is judged from it.
6. `born_kernels: resolved` (operator, and the cross-mesh operator on
   R1), and the variant `born_independent` added.
7. `reporting.register`: `registers/triga_h.yaml`, with the sha256
   above.

The `blind` grouping variant, and its systematics entry, are dropped from
both h cases. A blind grouping has no prompt-born group, so the loader
refuses it beside `born: prompt`. The owner accepted the drop on
2026-11-25, before any P5r result.

### Register rules

`triga_h.yaml` has 25 entries: the 23 ids and match patterns of
`triga_p3.yaml` in the same order, restated on the 20-replica numbers; the
R-5 family-5 entry (`r5-family-5-beta-vs-ifp`, REV-5e7558f-03); and one new
entry, `fs-independent-sources-kernel-term`. The attribution rule is the
one in `triga_p3.yaml`'s header. A candidate that no entry registers stops
P5r for the owner.

## E3: two-group injection columns (TASK-20261207-02; local, not CI)

### Purpose

Phase E2 defined the energy-resolved injection columns of
`msrnoise.tfm.InjectionColumns` and a manufactured two-group TFM whose
columns are exact (`docs/TFM_ENERGY_RESOLVED.md` 4). E3 asks whether
OpenMC in multigroup (MG) mode reproduces those columns in an infinite
two-group medium, and whether the energy-resolved continuation (model E,
the injection columns) separates from the born-type absorption mode
(model B) when a group-1 absorber is perturbed. The MG library comes from
a material YAML, so agreement verifies the transport tallies and the
column assembly, not nuclear data. Nothing here is a continuous-energy
result.

### Setup

1. Medium: the cross sections of `configs/materials/msr_2g_flowing.yaml`
   at `u = 0` (`material_overrides`; the MG library carries no flow),
   one delayed family, `chi = [1, 0]`. The box is 20 x 100 x 100 cm,
   every face reflective, which is an infinite medium; the mesh `B1`
   has one bin (`configs/tfm/mg_v7_infinite_2g.yaml`).
2. Group edges `[1.0e-5, 6.25e-1, 2.0e+7]` eV (group 0 is the highest
   energy). A group-g source is a point-wise energy at the geometric
   mean of the group bounds, uniform in the box, isotropic, at t = 0,
   with `create_fission_neutrons` false (one fixed-source run per
   group).
3. Budget (fixed before the runs): per injected group 10 batches of
   1.0e+7 particles, seeds 7301 (g = 0) and 7302 (g = 1), 12 threads.
4. Commands: docs/reference/tfm_c_tools.md, "TFM-C multigroup campaign" (`mg-generate`,
   `mg-fixed-source generate --inject-group`, `mg-run`,
   `mg-fixed-source export`, `mg-inject-assemble`, `mg-gates`).

### Exact reference

With `A = diag(sigma_a) + removal`, `V` the group speeds, `e_g` the unit
vector of the injected group, and `f_t nu_sigma_f` the production row of
type t (t = 0 prompt, weight `1 - beta`; t = 1 delayed, weight `beta`),
the column and the first time moment are

    J_t[g]  = (f_t nu_sigma_f) . A^-1 e_g
    M1_t[g] = (f_t nu_sigma_f) . A^-1 V^-1 A^-1 e_g .

The absorber moments are `sigma_a . (A^-1 V^-1)^m A^-1 e_g`, times
`m!`. The response to a group-1 absorber (strength `-eps` times
`sigma_a,1 phi_1` per unit birth rate of the exact steady state, eps = 1)
is a closed form in the infinite-medium point kinetics with the exact
injection and born-type columns (`infinite_absorber_response`). The tool
checks its reference against the E2 manufactured model before it scores
anything: columns and moments agree to 7.5e-19 relative and the
responses to 3.7e-13 (`gates.json` `reports.reference_identities`).

### Preregistered checks

| Check | Quantity | Pass | Resolved |
| ----- | -------- | ---- | -------- |
| E3-M1 | G = 1 neutrality of `mg-generate` | files equal | n/a |
| E3-M2 | budget and seeds above, wall <= 7200 s | equal | n/a |
| E3-M3 | `J_t[g]`, t in {0, 1}, g in {0, 1} | `abs(d) <= 0.2 %` | se <= 0.04 % |
| E3-M4 | first moments | `abs(d) <= 0.5 %` | se <= 0.1 % |
| E3-M5 | model E response, `abs(d) <= 0.2 %` of the abs-max | | se <= 0.04 % |
| E3-M5 | model B response differs by more than 5 % | | se <= 1 % |
| E3-M6 | host, executable and libopenmc sha256, printed commit | recorded | n/a |

Here `d = MG/exact - 1` for M3 and M4, and
`d = abs(K_MG - K_exact)/max_W abs(K_exact)` per detector (births, and
production at the fission instant) for M5, at
W = {1e-2, 1, 1e+2} rad/s. A check is resolved when its standard error
is at most delta/5 (owner 2026-11-27). An unresolved check is neither
a pass nor a failure and stops for the owner. The M3 and M4 standard
errors are the tally standard errors of the mean divided by the exact
value; M5's are delete-1 jackknife errors over the paired batches.
E3-M1 was run by comparing the E3 tool with the base tool at `df21c0f1`
on the two one-group configs (`m1_compare.py`, `m1.json` in the record
directory). Its definition is in `record.json`, `E3-M1`.

### Results

Source: `00runs/TASK-20261207-02/E3/record/record.json` (sha256
`4b5d6375`; every check passes, `stop_for_owner` false) and the gates
record `00runs/TASK-20261207-02/E3/r1-back/gates/gates.json`. Host
tnas; the P3 build prints commit `1f95c65b9`; executable sha256
`c9cf7cfe`, libopenmc sha256 `d02cc69b`. The runs took 697.6 s (g = 0,
seed 7301) and 417.7 s (g = 1, seed 7302).

1. E3-M1 passes: 108 files are bitwise equal and 22 JSON files are equal
   after masking the generated time and tool fields.
2. E3-M3 passes and is resolved: the largest `abs(d)` over the four
   columns is 1.14e-4 (0.011 %), the largest standard error is 1.06e-4
   (0.011 %), and the largest `abs(d)/se` is 1.12.
3. E3-M4 passes and is resolved: largest `abs(d)` 2.42e-4 (0.024 %),
   largest standard error 2.59e-4, largest `abs(d)/se` 1.13.
4. E3-M5, model E: largest `abs(d)` 7.4e-6 of the abs-max, largest
   standard error 1.62e-4, largest `abs(d)/se` 0.43. Passes and is
   resolved.
5. E3-M5, model B: the response differs from exact pointwise by 11.10 %
   at 1e-2 and 1 rad/s and 11.096 % at 100 rad/s (births and production
   alike); relative to the abs-max the largest difference is 0.111
   (11.10 %). The discrimination passes and is resolved (largest standard
   error 4.8e-6). Model B built from the exact columns gives 0.111 as
   well, so the difference is not sampling noise.
6. E3-M2 and E3-M6 pass: budget and seeds as preregistered, the build
   equals the P3 pin.

Reported, not judged (`gates.json`): the second moments differ from
exact by at most 4.2e-4, with standard errors up to 4.9e-4; the
absorption moments (zeroth) by at most 1.3e-4.

### Judgment calls

Several choices in this code are judgment calls and are open to review.

1. The injection energy is the geometric mean of the group bounds. An MG
   library has no within-group spectrum, so any energy inside the group
   gives the same columns; the tool checks that it maps back to its
   group.
2. The source is uniform over the box, so the source fraction of the
   one-bin mesh is 1.
3. M5 evaluates both models on the born-type TFM operator built from the
   MG columns (types weighted by their chi, grouping `family`,
   normalization `critical`, two-moment kernels, lambda from the
   material), and compares with the closed form. The operator's `k` is
   1.037875 against the exact 1.037993 (`gates.json`, `reports`); that
   offset is reported, not judged.

## E4a: injection tallies and the derivative set (TASK-20261207-02; local, not CI)

### Purpose

Phase E3 tested the injection columns in a two-group multigroup medium
(section "E3: two-group injection columns"). E4 builds the continuous-energy
(CE) counterpart for TRIGA R1 and MSRE c3. E4a, on master (merge
`f6c1515a`; code commit c36a5410), covers the eigenvalue-run side:
the added tallies, the B-10 cross-section table, the derived decks, and the
comparers. Injection sources and their assembly are E4b's. Smoke records
are development runs under `00runs/TASK-20261207-02/E4a/`, not of record.
Commands and options: `docs/reference/tfm_c_tools.md`, "Energy-resolved injection runs
(TASK-20261207-02 E4)".

### What the tallies are

1. Item 1 (the F24 answer). The `f24` record re-reads the npz key lists of
   the 20 pinned paper-H exports (seeds 1-10 of each case; each npz sha256
   checked against the case config's pin). MSRE c3 exports carry
   `C2_bt_absorption_mom_mean` (shape 7, 3, 336, 336) and the C1
   counterpart (7, 3, 98, 98); TRIGA exports carry
   `bt_absorption_mom_mean` on mesh A only (7, 3, 256, 256) and none on R1
   (`00runs/TASK-20261207-02/E4a/f24/f24.json`, sha256 `af479c04`). Hence
   the opt-in `--inject-tallies i3` adds the R1 born-type absorption
   moments on TRIGA and repeats the MSRE C2 ones.
2. Absorber-material rate. Inside the absorber materials (TRIGA fuel
   4672, 4694, 4716; MSRE salt 11 and baskets 32) a track-length flux
   tally in `i3` groups, weighted by an `EnergyFunctionFilter` of the B-10
   `absorption` cross section, gives the absorber rate per unit B-10 atom
   density and per source neutron of the eigen run; the same on 50
   equal-lethargy bins per group gives the injection spectra. Material 32
   holds B-10 at `PHI_32` times the salt's, so its rate enters with weight
   `PHI_32`.
3. B-10 table. The `absorption` cross section of B-10 is read from the
   run's own `cross_sections.xml` (the library of record), linear in
   temperature between the two bracketing library temperatures at the
   absorber's temperature (TRIGA 293.6 K, MSRE 922.039 K; a library
   temperature within 1 K is taken alone), on the union of the two energy
   grids, linear-linear. The manifest carries `inject_tallies`.
4. Derivative set `wd`. On a derived deck with B-10 in every absorber
   material, one `TallyDerivative` in the B-10 atom density per material
   differentiates `nu-fission` tallied as `[DelayedGroupBorn, MeshBorn,
   Mesh]`, with the unfiltered score beside it (identity check) and the
   global `(n,2n)` and `(n,3n)` rates. OpenMC resets a derivative at each
   source site, so in eigenvalue mode it is the derivative of one
   generation at fixed fission source; the direct worth is assembled from
   the derivative of the born-type matrix, not from this uniform
   reading (card reading R-9). The manifest carries `wd_deck`.
5. Derived deck. `tfm_c.py inject-deck` adds B-10 at density `N` to the
   absorber materials and leaves every other nuclide input density
   unchanged. The run densities differ slightly: `inject-deck` writes
   `units="sum"` densities from Python atomic masses, while libopenmc
   converts the base deck's g/cm3 materials with the library AWR. The
   derived deck's run densities differ from the base deck's by up to
   9.04e-6 relative (TRIGA Fuel) and 6.94e-6 (MSRE salt); E4-A4 passes
   as preregistered (review REV-31b1fdf-01).
   Where material 32 already holds B-10 (2.409e-06 atoms/(b cm), card
   record I-1, orchestrator ruling), the injected `PHI_32 N` is added on
   top and V-R uses the total, since the derivative is taken at the deck's
   base state.

6. Records. The commands of `scripts/tfm_energy_ce.py` write their sums
   file as `SHA256SUMS.txt` (`sha256sum -c` format; the gateway returns
   only text and numeric files, so an extensionless name was refused).
   Records run on owl before this change carry `SHA256SUMS`; the two
   E4a `wd-check` records returned through the gateway carry no sums file.
   `wd-check` judges V-R per group as `|nuc - pred| <= 2e-3 |nuc|` and the
   identity per absorber material as `|sum dk - dkg| <= 1e-12 |dkg|`. The
   recorded `rel` is a reading only: 0 for 0/0, `Infinity` for x/0 (the
   inequality fails), and a NaN or other non-finite value fails (fix `217bfdc1`).

### Preregistered checks and status

The checks are those of the card's "Acceptance E4a" (E4-A1 to E4-A10).
Values below are quoted from the card's execution record (entry of
2026-12-09, E4a implementer 1); the review of the phase carries the
verified values.

| Check | Item | Status |
| ----- | ---- | ------ |
| E4-A1 | defaults byte-identical | bytes equal |
| E4-A2 | additivity of `tallies.xml` | pass |
| E4-A3 | B-10 table against `openmc.data` | max relative 2.36e-16 (bound 1e-12); `B10.h5` sha256 `bbd20666` |
| E4-A4 | derived decks | pass; TRIGA `12756dcb`, MSRE `b64a207d` |
| E4-A5 | `f24` record | item 1 above |
| E4-A6 | `vi1` comparer | pass |
| E4-A7 | c01 smokes (workers 3, 4, 5) | reading (ii) passes with margin at least 45.9x; reading (i), bit equality, fails as expected |
| E4-A8 | refusals | 15 refusals with stated messages |
| E4-A10 | derivative check on a toy | pass at 6e7 histories per run: d = -6.7189e-03 (bound 2 %), se 2.791e-03 (bound 0.4 %) |

E4-A10 compares the derivative tally of the whole-sphere `nu-fission` of
a fuel-salt sphere (c3 composition, B-10 at a test density, a point
source at the centre) with the central difference of paired fixed-source
runs at the density `-+` 10 %. The toy inputs come from
`scripts/tfm_energy_ce.py toy-generate` and the judgment from `toy-judge`.
The bounds, |d| <= 2 % and se <= 0.4 %, are those of the card and were not
changed.

1. The first run, at 1e7 histories per run, was unresolved: d = -1.70e-2
   with se 9.12e-3, above the bound of 4e-3 on se.
2. The owner ruled "Rerun at 6e7" (2026-12-09). The rerun used
   3.0e+6 particles x 20 batches per run (`toy-generate --particles
   3000000`), seed 7401, on a c01 worker (necluster worker 0), with walls
   of 734 to 1178 s per run. It passes: d = -6.7189e-03, se = 2.791e-03.
3. The record is `00runs/TASK-20261207-02/E4a/toy_judge_6e7/`
   (`toy_judge.json` sha256 `d12af87b`).

E4-A9 (landing suite and cross-kernel run) belongs to the landing of the
phase and is not stated here.

## E4b: injection runs, assembly, and the FR-E reading (TASK-20261207-02; local, not CI)

### Purpose

E4b, on branch `mgtfm-e4b` (code commit `68ebef1f`; not yet on master),
completes the tooling of the continuous-energy (CE) injection columns:
the fixed-source injection sources of TRIGA R1 and MSRE c3, their export
and assembly into the arrays that `msrnoise.tfm.energy.InjectionColumns`
reads, the V-I2 and V-I3 runners, and `fre`, the command that builds the
closure-E and closure-B responses and the static worths from them.
Commands and options: `docs/reference/tfm_c_tools.md`, "Energy-resolved injection runs
(TASK-20261207-02 E4)", subsection "E4b". The runs below are development
smokes, not of record.

### Post-results decisions

Four rulings of the owner on 2026-12-10, each after a smoke result and
none preregistered:

1. Export identity (c), `nu-fission` equal to prompt plus delayed. The
   check was the tool's own; its original tolerance was a relative
   1.0e-12. The smoke exports read 3.5e-8 (TRIGA) and 2.4e-7 (MSRE) at
   group 0, so every export was refused. Ruling: record it, judge at
   1.0e-6 ("Record, judge at 1e-6"; declined: record only). Identities (a)
   and (b) stay at 1.0e-12 and (d) exact. Result: all smoke exports
   pass, the largest readings being those above.
2. Closure E with CE production into bins that have no birth state of
   the type's group. Original behavior of `InjectionMode`: refuse. The
   smoke operators had such production (TRIGA 1.42e-4 of the production,
   MSRE 2.9e-10), so `fre` was refused. Ruling: an opt-in drop,
   `missing_states='drop'`, with the dropped share recorded and a bound of
   1.0e-3 of the production ("Drop, record, bound 1e-3"; declined: fold
   into the nearest state, truncate in the tool). The default is
   unchanged. Result in `fre` on the smoke columns: dropped share 1.42e-4
   (P-glob) and 2.48e-4 (P-low) on TRIGA, 2.9e-10 and 0 on MSRE.
3. Closure B with absorber rate in bins that have no birth state. Original
   behavior (the card's F20): refuse. On the MSRE smoke set the share is
   5.4e-8 of the region's rate, rate slivers at the roundoff level in
   material 11 of about 20 bins. Ruling: leave out the rate when its
   share is at most 1.0e-6, record it, and refuse above ("Ignore below
   1e-6, record"; declined: keep the refusal). Result: MSRE 5.4e-8
   (P-glob) and 7.5e-17 (P-low), TRIGA 0.
4. Seed rule R-7. Original: `74000 + 10 s + g` (TRIGA) or `75000 + 10 s + g`
   (MSRE), plus `100 i` for part `i` and plus 500 for a rerun; part 0 of
   seed `s >= 11` then equals part 1 of seed `s - 10`. Ruling: fix it
   now ("Fix R-7 now"; declined: keep it and use seeds 1-10 only). The new
   rule keeps `base + 10 s + g` for part 0 of a first run with `s <= 99`
   and uses `10^9 + 10^8 r + 10^7 rerun + 10^5 part + 10 s + g` otherwise,
   injective over the tested set (28656 distinct seeds); the seeds of
   the smokes (seed 1) are unchanged.

The records of `fre`, `vi2`, and `vi3` carry their sums file as
`SHA256SUMS.txt`, as those of E4a (E4a, item 6); the smoke records
run on owl before that change carry `SHA256SUMS`.

### Closure E and the dropped share

`InjectionMode(columns, strengths, missing_states='drop')` leaves out of
the source `q_E` (the next generation) the production, per type, that
lands in bins with no state of the type's birth group. The share is
`sum_t sum_(d without a state of g(t)) sum_j |a_j| P[t,d,j]` over
`sum_t sum_d sum_j |a_j| P[t,d,j]` with moment 0 on the used sites. It is
stored as `mode.dropped_share` after `check` and appears in `describe()`
with the bound `DROPPED_SHARE_MAX = 1.0e-3`; a larger share raises. The
direct production term still counts every bin. The default
(`'refuse'`) and its `describe()` output are unchanged.

### Choices in `fre`

1. Forward solve. The automatic route uses the adjoint solve when there
   are fewer detectors than modes. On the TRIGA smoke operator it fell
   back to a plain LU near DC and its componentwise backward error
   against the undeflated system read 1.0; the forward solve reads at
   most 8.9e-14 and the two agree within 2.2e-13 of the abs max (a
   development probe, not of record). `fre` therefore sets `adjoint=False`
   and records the solve, the deflated count, and the plain fallbacks.
   Before the change the TRIGA record reads `backward_error_max` 1.0
   (`00runs/TASK-20261207-02-E4b-tinj-sync-2026-12-10-t2/fre/fre.json`,
   tool sha256 `55f25aa4`); after it the rerun reads 2.34e-15
   (`00runs/TASK-20261207-02-E4b-fre-t-out-2026-12-10-t1/outputs/fre.json`,
   sha256 `69b08ae4`, tool sha256 `ce874679`). No record holds an MSRE
   `fre` on the changed script; the MSRE record before the change reads
   9.0e-15 (`00runs/TASK-20261207-02-E4b-minj-sync-2026-12-10-t2/fre/fre.json`).
2. The eigen exports of E4a carry keys that the strict reader of
   `msrnoise.tfm` refuses (`inj_*`, `wd_*`, `r1_bt_absorption_mom_*`);
   `fre` opens them through a view without those keys. Registering them
   in the reader would be a change under `src/`, not made here.
3. The derivative arm's `w_dir` uses dK only on states whose born bin has
   a birth of its group in the derivative run; the share of `x0` on other
   states is recorded (MSRE smoke 2.2e-7).

### Checks and development readings

Values from the smoke records
`00runs/TASK-20261207-02-E4b-{tinj,minj}-{out,sync}-2026-12-10-t2` (`vi2`,
`vi3`, `fre` and the run logs) and from the TRIGA `fre` rerun
`00runs/TASK-20261207-02-E4b-fre-t-out-2026-12-10-t1`. The E4-B1 values
are the `source_check` blocks of the `-sync-` runs' `run_records/*_spec.json`
(`m_g{0,1,2}__msre_dc_spec.json`, `t_g{0,1,2}__tfm_c_ce_spec.json`). The
E4-B2, B5, B6b, and B7 rows are checks on synthetic fixtures and defaults,
run by the tests, whose values are not in these records.

| Check | Item | Status |
| ----- | ---- | ------ |
| E4-B1 | source content (`generate`, TRIGA and MSRE, g0 to g2) | pass; share max relative 0 and spectrum max relative 2.22e-16 for MSRE g0 to g2 and TRIGA g0, g1 (TRIGA g2: 1.11e-16) |
| E4-B2 | normalization, pooling, `InjectionColumns` on a synthetic fixture | exact 2.3e-16, pooling 1.2e-16, M0 = P 0 (bounds 1e-14, 1e-13) |
| E4-B3 | V-I2, bitwise | pass on both smoke sets |
| E4-B4 | V-I3 | TRIGA pass (thin share 4.2e-4); MSRE 3.18e-2 above 1e-2 at the smoke budget, a reading |
| E4-B5 | exact columns of medium M2 read back by `fre` | closure E 4.5e-16 and 5.1e-16, closure B 4.5e-16 and 7.2e-16 (g0, g1; bound 1e-10); worth against the dense adjoint 2.2e-16 and 4.4e-16 |
| E4-B6 | smokes on c01 | complete; particles per second in the table below |
| E4-B6b | `w_dir` against the exact derivative on M2 | 3.53e-11 (g0) and 2.27e-9 (g1) relative (bound 1e-7) |
| E4-B7 | defaults byte-identical | equal, except the tool-identity keys of the record |

E4-B8 (landing suite and cross-kernel run) belongs to the landing of the
phase and is not stated here.

OpenMC's active calculation rate of the smokes, in particles per second
("Calculation Rate (active)" of each `run_stdout.log`, transport only;
1e4 particles x 10 batches per sub-run, 12 threads, two packed jobs on
necluster worker 0, build `407ddfefc`, development reading, not of
record):

| Reactor | g0 | g1 | g2 |
|---------|------|-------|-------|
| TRIGA R1 | 5427 | 8182 | 10788 |
| MSRE c3 | 14496 | 25022 | 29457 |

The first attempt (records `...-{tinj,minj}-sync-2026-12-10-t1`) read
5522, 8356, 10862 (TRIGA) and 14026, 25122, 30042 (MSRE). One seed each: the readings
of `fre` below are one-seed development readings and are not judged.
TRIGA: `D_r` 0.506, `w_E` -312.8, `w_B` -207.8, `w_dir` -466.8, `d_W`
-0.33; MSRE: `D_r` 0.524, `d_W` -0.038. Smoke records: the t2 directories named above.

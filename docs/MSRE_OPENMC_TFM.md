# MSRE-OpenMC decks and the TFM path

> The MSRE cases with a 9.4 s core transit correspond to 981 gpm on the
> model's core salt, not to the reactor's 1200 gpm.

Date: 2026-10-13 (card TASK-20261012-04, phase P0); the P1 sections
2026-10-15.
This note records the MSRE OpenMC work of card TASK-20261012-04,
whose first use is TFM-C kernels of the MSRE (owner, 2026-10-12): the
owner's deck c0 and the decks c1 and c2 generated from it (phase P0),
and the intake, the salt volumes, and the eigenvalue baselines of the
deck of record c2 (phase P1). The later phases of the card add their
own sections (the exports and the kernels). Since phase P12 (2026-11-23)
the deck of record is c3; the sections of P1 to P10 report deck c2, and
the c3 records are in "Deck c3 and the records of record (P12)", the last
section.

**Licensing.** The four decks c0 to c3 are offered under MPL-2.0 (owner,
2026-11-27). Originally (owner, 2026-10-12: "Exclude until confirmed")
none was offered until the origin and terms of c0 were confirmed.
Since 2026-11-20 (card TASK-20261120-02 findings) the origin is known in
part: c0 was generated with CoreForge
(github.com/UT-Computational-NE/coreforge, BSD-3-Clause, Copyright (c)
2024, UT Computational NE), with the fuel-salt uranium scaled by the
owner (next paragraph), and the BSD-3 notice is retained
(`reactors/LICENSE-coreforge`). Cole Gentry supplied the deck at the
owner's request (owner, 2026-11-21). Kevin Clarno, a CoreForge
co-author, confirmed the release, and the owner moved the decks into the
MPL-2.0 grant with the notice kept ([README](../README.md), "License",
"Reactor decks"). Credit CoreForge only, cited as C. A. Gentry, N. P.
Luciano, and K. T. Clarno, "CoreForge: A Python Library for Reactor
Model Construction," Trans. Am. Nucl. Soc. 132(1), 1016 (2025), with
the repository. c1, c2, and c3 are this repository's derivatives of c0
(c3 is the P11a c2-sa variant of c2 byte for byte). Each
deck's record is `docs/decks/MSRE-OpenMC_c{0,1,2,3}.md`.

**The salt of c0 (finding, 2026-11-20; origin, owner 2026-11-21).**
c0's salt is CoreForge's pre-fix (before `22125fc`, 2026-09-24) default
salt with every uranium isotope scaled by 1.55 and no fluorine added
(uranium atom fraction 0.002449 against 0.00158). The owner made this
scaling to make the model critical; it is not a CoreForge recipe. Its
fluorine is 0.61% short of stoichiometric. The extra uranium is the
shortfall: 4 x 8.7113e-4 / 1.00087 = 0.003482 = 0.569322 - 0.565840
(fluorine needed by the metals minus fluorine in the deck). c2 carries
this salt (c1 uses the TM-728 design salt). Phase P11 of
TASK-20261012-04 measures its impact on the MSRE
kernels (P11a has landed: "Salt variants of c2 (P11a; local, not CI)");
no value of record has changed.

The note has five parts: what the MSRE work produces (What the
artifact is), where it sits in the card (Role in the plan), what it
leaves out (What it does not do), the decks (The decks c0, c1, and c2;
P0), and the intake of c2 with its salt volumes and baselines (Intake
and baselines (P1)).

## What the artifact is

The MSRE work produces three kinds of artifact:

1. **Decks.** `reactors/MSRE-OpenMC_c1/` and `reactors/MSRE-OpenMC_c2/`,
   generated from the owner's c0 by `scripts/msre_deck_c1.py` (P0; The
   decks c0, c1, and c2, below). Every check and run from P1 on uses
   c2, the deck of record.
2. **A tool.** `tools/tfm_msre.py` (P1, `9c32b3d`, with the fix
   `8622158`), a standalone script like the TRIGA TFM tools: the
   package `msrnoise` never imports it, and it imports
   `tools/tfm_b.py`, `tools/tfm_c.py`, and
   `tools/tfm_provenance.py` unchanged. In P1 it has three
   subcommands: `intake` (the provenance, nuclear data, and geometry of
   c2), `volumes` (the salt volume in every bin of the two meshes C1
   and C2), and `baseline generate|run|record` (the eigenvalue runs and
   their record). The card adds the eigenvalue TFM exports (P2) and the
   delayed-born columns (P7) to the same tool.
3. **Records.** JSON and npz files under `00runs/tfm_msre/`
   (gitignored), one directory per record, each with a `manifest.json`
   written last. They are derived from the deck and are not committed
   (card question Q11); later configs refer to them by path and sha256.

The P1 records answer three questions about c2 before any TFM tally
runs:

1. Is the deck the one of record, complete in nuclear data, and
   classified cell by cell (criteria I1-I3)?
2. How much salt lies in each bin of the two meshes on which the TFM
   will be built (I4)?
3. What does OpenMC give for the deck's eigenvalue, its effective
   delayed neutron fraction and generation time, and its source
   convergence, and at what cost (I5-I7)?

## Role in the plan

The card builds TFM-C kernels `K[omega, detector, mode]` of the MSRE,
first with static fuel and then with the fuel flowing, to the
verification standard of the TRIGA work
([TRIGA_OPENMC_TFM.md](TRIGA_OPENMC_TFM.md), "TFM-C status"). Its
phases, in card order:

| Phase | Content | Current state |
| --- | --- | --- |
| P0 | the decks c1 and c2 | master (`d0dd5ab`) |
| P1 | intake, salt volumes, and eigenvalue baselines of c2 | master since `56593cd` (`9c32b3d`, `8622158`; reviews r1, r2) |
| P2 | the MSRE eigenvalue TFM tool, its readers, and a pilot | master (merge `95e6f6b`; pilot `00runs/tfm_msre/2026-10-15/p2-r1/`) |
| P3 | production eigenvalue runs, their check record, and neutrality | master (`58f9b17`) |
| P4 | static MSRE kernels through `run_tfm` | master `5a91d82` (branch `msre-p4`, `2408112` to `5c3c8e5`; see "Static-fuel kernels (P4)") |
| P5 | precursor transport on the TFM bins and the manufactured flowing TFM | master (`8bd99f5`) |
| P6 | flow in the case workflow and the V9 CI case | master (`d8bbb28`) |
| P7 | delayed-born columns from uniform-in-fuel fixed-source runs | master (P7a `40eae69`, P7b `fd9083a`; see "Delayed-born columns (P7)") |
| P8 | flowing MSRE kernels and the circulation reactivity loss | master (P8a `6f0f703`, P8 `cc875c2`; see "Flowing fuel (P8; local, not CI)") |
| P9 | WP5 comparability of the static case (reported) | master (`fdbb6b0`; see "WP5 comparability (P9; local, not CI)") |
| P10 | continuous-energy time-binned kernels and their binding in static cases | master (P10a `940a265`, P10b `7c4b8ff`; see "Time-binned kernels (P10a; local, not CI)" and "Binned static kernels (P10b; local, not CI)") |

P1's results enter the later phases as follows:

1. The fueled bins of each mesh (Intake and baselines (P1), "Fueled
   bins") are the bins that may hold salt and births: P2 requires
   exactly zero births in every other bin, P6 refuses a flow region
   with a bin outside them, and P7 places one uniform-in-fuel source in
   every fueled C2 bin.
2. The salt volumes per bin set the flow network: the ring flow
   fractions, the residence times, and the emission spread (P6, P8;
   [TFM_NORMALIZATION_ORIENTATION.md](TFM_NORMALIZATION_ORIENTATION.md),
   13.4). From P6 on they include the salt of the sample-basket
   mixture (owner, 2026-10-14; "Decisions made after the results",
   below).
3. I5's source-convergence reading fixes P3's inactive batches at 50.
4. I6's prompt-only k_p is the OpenMC value with which P3 compares the
   TFM's prompt multiplication; I5's k, IFP beta_eff, and Lambda_eff
   are the deck's baseline beside it.
5. I5's measured rates give the cost projections of P2 and P3 (I7).

The TFM keeps the bounded role it has in WP5: an independent
verification and a fast surrogate, never the primary workflow. The
flowing kernels of P8 will be a model, OpenMC static-fuel neutronics
plus a prescribed precursor flow, and labeled as such.

## What it does not do

1. **No TFM tallies.** The P1 runs tally only the global IFP and decay
   tallies; the mesh-resolved fission matrices are P2's and P3's.
2. **No flow.** OpenMC transports neutrons in a static medium. P1's k,
   beta_eff, and Lambda_eff are static-fuel values; the circulating
   fuel enters only through the precursor transport of P5 to P8.
3. **Zero power.** No temperature or density feedback. The salt of c2
   is c0's at 922.039 K with c0's density, which is not adjusted to
   that temperature (CR1, CR2).
4. **Not the as-run MSRE.** c2 carries c0's salt, CoreForge's
   default from before the mixing fix `22125fc` with the uranium scaled
   by the owner for criticality (fluorine 0.61% short; see
   "The salt of c0" above), with the TM-728 corrections CR2-CR7 and
   every rod above the fuel. Its eigenvalue describes this deck; no
   comparison with a measured critical state is drawn.
5. **Salt is material 11 in P1.** The salt in the basket mixture
   (material 32) is recorded per bin beside it and enters the flow
   volumes only from P6 on (owner, 2026-10-14).
6. **No ray-traced volumes of record.** `volumes --method rays` reruns
   the first, ray-traced method, which is history (Intake and
   baselines (P1), "History: the ray-traced volumes").
7. **One library in transport.** Only ENDF/B-VII.1 runs; the other two
   libraries are checked for coverage only, and both lack `C0`.
8. **Not in CI.** No CI step runs an intake, a volume computation, or
   an eigenvalue run of the MSRE, and the package imports neither the
   tool nor `openmc`.

## The decks c0, c1, and c2

### Summary

| Deck | Path | What it is | Fuel salt | Use |
| --- | --- | --- | --- | --- |
| c0 | `reactors/MSRE-OpenMC_c0/` | the owner's deck as committed in `ba60ff0`, kept byte-identical | c0's salt at 900 K | history |
| c1 | `reactors/MSRE-OpenMC_c1/` | c0 with the corrections CR1-CR7 (design values of ORNL-TM-728), generated in `b466266` | the design salt of CR1 at 922.039 K | the design-value variant |
| c2 | `reactors/MSRE-OpenMC_c2/` | c0 with CR2-CR7 and c0's salt kept, generated in `87def00` | c0's salt at 922.039 K | the deck of record from P1 on (owner, 2026-10-13) |

The decks c1 and c2 share one geometry file (sha256 `da785618…`) and
differ only in `materials.xml`: the salt (material 11) and the salt
part of the sample-basket mixture (material 32). Both are generated
artifacts: `scripts/msre_deck_c1.py` writes them from c0, which it
pins by its five sha256, and they are never edited by hand. Every
changed element, with its old and new value and its source, is listed
in the corrections record of each deck (Records, below). The
provenance lives in this note and in those records, not in the XML.

### The deck of record: a decision after the c1 results

The card fixed the deck of record before any run, and the owner changed
it after the first eigenvalue results:

1. **Original definition** (card, D0 and P0): c1, the deck with every
   correction CR1-CR7, is the deck of record for every run from P1 on.
   Its eigenvalue (DT2, below) is k = 1.04091 +- 0.00030, in the
   preregistered band 0.02 < |k - 1| <= 0.05 ("recorded, P1
   proceeds").
2. **Owner decisions** (2026-10-13, after that result):
   - "c0 salt + c1 fixes": a deck c2 with c1's geometry, temperature,
     rod, basket, and shield corrections and c0's salt. Declined: "c1
     design values, proceed" and "Hold P1 for as-run data".
   - "c0 salt exactly, 922 K (Recommended)": c0's composition with its
     0.61% fluorine deficit and its U-234 and U-236, and c0's density
     2.3275 g/cm^3, at 922.039 K. Declined: "c0 salt, F balanced" and
     "c0 salt at 900 K".
   - Thermal shield, "Mix everywhere": the steel-water mixture of CR6
     also fills the shield's top slab. Declined: "Water only on top
     (Recommended)".
   - P1 runs on c2; c1 stays as the design-value variant.
3. **New result**: c2 gives k = 0.99070 +- 0.00029, within
   |k - 1| <= 0.02.

The decision chose a deck and changed none of P0's checks; the card's
later addendum widened its Read-only and Licensing items to admit c2
(owner, 2026-10-13). The DT2 bands
applied to c2 are the bands preregistered for c1, unchanged (Transport
checks, below).

### Source of the corrections

R. C. Robertson, "MSRE Design and Operations Report, Part I:
Description of Reactor Design", ORNL-TM-728, January 1965, in the
owner's library (`lit:msr/MSRE/MSRE Design and Op Report.pdf`).
Locators give the printed page, then the PDF page. TM-728 is the design
basis of the reactor, not the as-run record: it does not give the salt
as loaded, its measured density and temperature, or the critical rod
positions.

### The corrections CR1-CR7

Each correction below gives its source, the values in c0, the values
in c1, what it leaves out, and whether c2 takes it. Material and
element numbers are those of the deck files.

#### CR1 fuel salt (material 11)

- **Source.** TM-728 Table 2.1 (p. 9, PDF 40): LiF (99.99+% Li-7) 65,
  BeF2 29.1, ZrF4 5, and UF4 0.9 mol%; density 134 lb/ft^3 at 1200 F.
  Table 5.4 (pp. 101-102, PDF 137-138): initial critical concentration
  U-235 0.291 and U 0.831 mol%.
- **c0.** Read stoichiometrically from its atom fractions,
  LiF-BeF2-ZrF4-UF4 = 74.654-22.453-2.329-0.564 mol%, fluorine 0.61%
  below stoichiometric (ratio 0.99388), U-235 31.627 at% of uranium,
  with U-234 and U-236 (0.283 and 0.145 at% of uranium, computed here
  from `materials.xml`), Li-7 99.99417 at% of lithium; 2.3275 g/cm^3,
  0.090983 atoms/(b cm), 900 K.
- **c1.** LiF-BeF2-ZrF4-UF4 = 65.04526-29.12026-5.00348-0.83100 mol%:
  the carrier ratio 65:29.1:5 of Table 2.1, scaled by
  (100 - 0.831)/(100 - 0.9) = 1.0006963, with UF4 at the initial
  critical 0.831 mol% of Table 5.4. Fluorine is stoichiometric. U-235
  is 0.291/0.831 = 35.018 at% of uranium, the rest U-238. Lithium and
  zirconium keep c0's isotopic ratios (Li-7 99.99417 at%, inside
  Table 2.1's "99.99+%"). Density 2.14647 g/cm^3 (134 lb/ft^3), 0.076674
  atoms/(b cm), 922.039 K (CR2). Against c0 the density falls by 7.8%
  and UF4 rises from 0.564 to 0.831 mol%.
- **Left out.** U-234 and U-236: TM-728 gives no value for them, so c1
  has none (card question Q16).
- **c2.** Not applied. c2 keeps c0's material 11 exactly (nuclides,
  atom fractions, and density) and changes only its temperature, to
  922.039 K (CR2). The density is not adjusted for the temperature
  change.

#### CR2 temperatures

- **Source.** TM-728 Table 2.1 (p. 9, PDF 40) and Table 5.4 (p. 102,
  PDF 138): 1200 F, the design mean temperature.
- **c0.** The salt (11), graphite (15), INOR-8 (16), Inconel (17),
  thimble gas (18), poison (21), and helium (22) at 900 K; the can (26)
  at 300 K; the vessel (27) at 299.9 K. The ex-vessel materials 28-31
  at 300 K.
- **c1.** Every material inside and including the vessel (11, 15, 16,
  17, 18, 21, 22, 26, and 27), and the new basket material 32, at
  922.039 K (1200 F is 922.0389 K). The ex-vessel materials 28-31 stay
  at 300 K. ENDF/B-VII.1 tabulates the nuclides at 900 and 1200 K and
  `c_Graphite` at 800 and 1000 K, which bracket 922 K (read from the
  library files); the deck's settings interpolate in temperature
  (tolerance 200 K).
- **Left out.** The gas densities at temperature (materials 18 and 22
  keep c0's densities) and the furnace-annulus air (material 28), which
  stays at 300 K.
- **c2.** Applied, the salt included.

#### CR3 control rods

- **Source.** TM-728 Table 5.4 (pp. 101-102, PDF 137-138): the poison
  elements (70 wt% Gd2O3 and 30 wt% Al2O3 in Inconel cladding) and the
  59.36-in (150.774 cm) poison section. c0's poison material and rod
  radii equal these. The rod state is the card's default for question
  Q17.
- **c0.** In each of the four thimble universes above the core, a gas
  cell overlaps the poison cell and precedes it in the file (universe
  1336: cells 4283 and 5000; 1337: 4293 and 5001; 1338: 4303 and 5002;
  1339: 4313 and 5003). OpenMC's geometry debug mode stops on the pair
  in universe 1337 (DT1, below), and the point sampler finds all four
  (DK5). Read with OpenMC's cell search, which takes the first cell in
  file order that holds the point, c0 has no poison below z =
  203.9365 cm, 8.96 cm above the top of the fuel (card, fact D7): every
  rod is out of the fuel.
- **c1.** The gas cells 5000, 5002, and 5003 are removed (5001 goes with
  the basket position, CR5). Each of the three rod thimbles (universes
  1336, 1338, and 1339, centered at (+5.08, +5.08), (-5.08, -5.08), and
  (-5.08, +5.08) cm) holds one explicit rod: thimble gas inside
  r = 1.0033 cm, then Inconel cladding, helium, poison, helium, and
  Inconel cladding to r = 1.4478 cm (outer radii 1.0541, 1.0668,
  1.3716, 1.3970, and 1.4478 cm), over z in [z_tip, z_tip +
  150.774 cm] and cut at the thimble top, 237.846 cm; thimble gas fills
  the rest of the thimble. The rod state is z_tip = 203.9365 cm for
  all three rods, c0's own plane for rod 1 (surface 60000), so each
  rod's poison spans 203.9365-237.846 cm. Rods 2 and 3 gain the tip
  planes 60002 and 60003; c0's plane 60001 is removed.
- **Left out.** The rod hose, the thimble offset bends, and the access
  nozzle. The generator takes another rod state through `--rod-tips`
  (one z_tip per rod in [6.35, 237.846) cm); a rod inserted below the
  lattice top continues into the in-core thimble gas, but no deck uses
  that.
- **c2.** Applied (the geometry of c1).

#### CR4 rod thimbles above the core

- **Source.** TM-728 p. 107 (PDF 143): above the core the thimbles are
  2-in sched-40 INOR-8 pipe; ASME B36.10M gives NPS 2 Sch 40 an outer
  diameter of 2.375 in and a wall of 0.154 in, so r = 2.62509-3.01625
  cm. The in-core part is tubing of 2.0-in OD and 0.065-in wall, which
  c0's in-core thimble (r = 2.3749-2.54 cm) already equals.
- **c0.** Above the core, the parent cells 4289, 4309, and 4319 clip
  the thimble universes at r = 2.54 cm (cylinders 56618, 56652, and
  56669), so the thimble's outer INOR-8 shell (radii 2.54-2.705 cm) is
  never reached there, and the upper-head salt meets the thimble's inner
  layers at r = 2.54 cm.
- **c1.** The cylinders 56618, 56652, and 56669 move from r = 2.54 cm
  to 3.01625 cm. Every cell that references them (the parents, the
  upper-head salt 4320, the vessel head 4322, and the air 4324) takes
  the new radius. A new cylinder 60004 (r = 2.62509 cm, the pipe bore)
  bounds the thimble gas. The pipe wall is c0's cells 4287, 4307, and
  4317 (2.62509-2.7051 cm) and 4288, 4308, and 4318 (INOR-8 from
  2.7051 cm to the parent cylinder at 3.01625 cm).
- **Left out.** TM-728 changes from tubing to pipe about 5 ft above the
  thimble bottom (near z = 158.75 cm); c1 makes the change at the
  lattice top (170.027 cm) and keeps c0's in-core tubing.
- **c2.** Applied.

#### CR5 sample baskets

- **Source.** TM-728 Fig. 5.7 (p. 82, PDF 117): the four central
  lattice positions hold three control rods and three sample baskets
  of graphite and INOR-8. Pages 80-83 (PDF 116-118, Fig. 5.8): three
  120-degree baskets fill the 2-in position; each basket is 1/32-in
  perforated INOR-8 plate holding four INOR-8 rods of 0.250-in diameter
  and five graphite bars of 0.250 x 0.470 in. The position is the card's
  default for question Q18, (+5.08, -5.08) cm.
- **c0.** A rod thimble in all four central positions: gas inside
  INOR-8 tubing in the core, and the rod layers above it.
- **c1.** In the lattice (z in [0, 170.027] cm), r < 2.54 cm about
  (+5.08, -5.08) cm is one homogenized material, 32 (`Sample_Baskets`,
  with `c_Graphite`), of c0's INOR-8 (16), graphite (15), and the deck's
  salt (11) at the volume fractions 0.30968, 0.56102, and 0.12930, at
  922.039 K. The fractions take 12 rods and 15 bars and, for the walls,
  the outer arc plus two radii per basket, over a circle of 1-in radius.
  The cells 2336, 2337, 2340, and 2341 of lattice universe 729 take
  material 32; the rest of the position is salt, as in c0. Above the
  lattice top the position is upper-head salt: the parent cell 4299,
  its universe 1337 (10 cells and 8 cylinders), the parent cylinder
  56635, and its exclusion terms in the cells 4320, 4322, and 4324 are
  removed.
- **Left out.** The perforations; the mixture fills r < 2.54 cm over
  the whole lattice height.
- **c2.** Applied, with c2's own salt (c0's composition and density) as
  the mixture's salt. That choice was made when c2 was generated: the
  owner's decision names the salt of material 11, not the basket
  mixture.

#### CR6 thermal shield

- **Source.** TM-728 pp. 125-126 (PDF 162-163): the shield is 16 in
  thick, half iron and half water (stainless-steel plates, 1-in
  carbon-steel balls, and cooling water); the correction reads the
  halves as volume fractions.
- **c0.** Material 31, pure water (1.0 g/cm^3, `c_H_in_H2O`) at 300 K.
  It fills cell 4327: the annulus r = 120.65-156.21 cm over the model's
  height, and the top slab z = 255.626-291.186 cm inside r = 120.65 cm.
- **c1.** A 50/50 volume mixture of c0's stainless-steel material 30
  (named `Shell`, 7.9 g/cm^3) and c0's water, at 300 K, with
  `c_H_in_H2O` kept. The mixture fills both parts of cell 4327, the
  top slab included.
- **Left out.** The carbon-steel balls take c0's stainless composition,
  and no outer plate is added.
- **c2.** Applied, the top slab included (owner, 2026-10-13: "Mix
  everywhere").

The mixtures of CR5 and CR6 are written as atom densities summed from
their parts, computed with the `openmc` Python API and the atomic
masses of `openmc.data`. The card's execution record notes a
difference of 8.3e-4 relative between these masses and the library's
atomic weight ratios on the basket graphite, which it calls negligible
(a value from the card, not re-derived here).

#### CR7 everything else

- `settings.xml`, `tallies.xml`, and `plots.xml` are byte-identical to
  c0's.
- Every other cell, surface, lattice entry, and material is as in c0,
  apart from the temperatures of CR2. That includes the graphite
  (1.86 g/cm^3 with 0.8 ppm boron, inside the 1.83-1.89 g/cm^3 and
  0.00008 wt% of TM-728 Table 5.3, p. 87, PDF 123), the poison, the
  INOR-8, and the structure outside the vessel.

#### What none of the decks corrects

1. The gas densities at temperature (materials 18 and 22).
2. The furnace-annulus air (material 28), at 300 K.
3. The rod hose, the thimble offset bends, and the access nozzle.
4. The thermal shield's outer plate.
5. The as-run state: the salt as loaded (with its U-234 and U-236),
   its measured density and temperature, and the critical rod
   positions. That record is not in the repository (card question
   Q16); c1 uses TM-728's design values and c2 c0's salt. A deck
   built from it would need a new name, since c2 is taken.

In c2, in addition, the salt itself is not corrected (CR1 is not
applied).

### Checks without transport (DK1-DK5)

These run on owl, without `libopenmc`: the generator's `check` mode
parses the decks with the stdlib XML parser and the `openmc` Python
API. Results of record: `00runs/tfm_msre/2026-10-13/p0-r2/check-c1-r2/`
and `check-c2-r2/` (the committed script, `87def00`), and
`p0-r1/check-r2/` for c1 at `b466266`. Every check passes on both
decks.

| Check | What it tests | c1 | c2 |
| --- | --- | --- | --- |
| DK1 | c0's five files keep their sha256 before and after | pass | pass |
| DK2 | two regenerations are byte-identical to each other and to the committed deck, and the corrections record regenerates equal | pass | pass |
| DK3 | the element-level comparison of c0 and the deck finds exactly the 69 elements of the corrections record (cells: 28 changed, 14 removed; surfaces: 3 changed, 3 added, 10 removed; materials: 10 changed, 1 added), the order of the common elements kept | pass | pass |
| DK4 | the arithmetic read back from the XML | mol% within 2.2e-16 relative (tolerance 1e-9); fluorine over stoichiometric 1 exactly (1e-12); U-235/U within 1.1e-16 (1e-12); Li and Zr isotopics as c0's; 2.14647 g/cm^3; basket fractions within 4.4e-16 (1e-9); temperatures as CR2 | the salt equals c0's except its temperature; basket and shield fractions within 4.4e-16 (1e-9); temperatures as CR2 |
| DK5 | 200,000 sampled points (seed 20261012): no point in two cells of one universe or in none; c0's material outside the corrected regions; the prescribed material inside them | no overlap or hole; 81,516 points outside, 0 differ; 0 differ inside | as c1 |

The sample of DK5 puts 100,000 points uniformly in the model, 80,000 in
the four central cylinders (r <= 3.1 cm, z in [-25, 237.846] cm), and
20,000 in the downcomer and the heads. On c0 the same sampler finds the
four overlapping pairs of CR3, with 219, 399, 412, and 387 points.

### The same checks in the test suite

`tests/test_msre_deck_c1.py` (`7dce550`) repeats DK1-DK5 with
references of its own, derived from the correction text of the card,
the TM-728 values it quotes, and c0's XML. It runs the generator only
as a subprocess and never takes the corrections record as the
reference:

1. DK1: c0's five sha256 and git blob ids, at the start and the end of
   the module and around the regeneration.
2. DK2: both variants regenerated into a temporary directory equal the
   committed decks byte for byte, their corrections records carry the
   sha256 of the records of record, and nothing under `reactors/`
   changes. The committed decks are also pinned by their sha256.
3. DK3: its own element diff of c0 against each deck, 69 elements per
   variant, with the content each correction prescribes; c2's geometry
   is c1's bytes, and c1 and c2 differ only in the salt and the basket
   mixture. Where a corrections record is available, its entries equal
   the diff.
4. DK4: its own salt arithmetic (CR1 for c1; c0's salt at 922.039 K
   for c2), the temperatures, and the CR5 and CR6 mixtures recovered as
   volume fractions.
5. DK5: its own point locator (numpy only), which agrees with
   `openmc.Geometry.find` on 1500 sampled points and the feature probes
   of each of c0, c1, and c2. It samples 20,000 points (seed 20261012,
   in the proportions of the 200,000-point sample above) plus probes at
   every corrected feature, and on c0 it finds exactly the four
   overlapping pairs.

With `MSRNOISE_MSRE_P0_FULL=1` the module also runs DK5 on 200,000
points, a second regeneration of each variant, and the generator's
refusal of a non-empty deck directory. `tests/test_license.py` (T3)
requires README "License" to name c0, c1, and c2, each a directory
holding the five deck files. At `7dce550` the module and the license
tests give 76 passed and 2 skipped (the two opt-in tests) on the native
and the Haswell OpenBLAS kernels, and 78 passed with
`MSRNOISE_MSRE_P0_FULL=1`. Each of 62 mutants, 57 edits of the decks
c0, c1, and c2 and 5 of the generator, makes at least one test fail.
The tests run with the suite, or alone:

```bash
.venv/bin/python -m pytest tests/test_msre_deck_c1.py tests/test_license.py -q
MSRNOISE_MSRE_P0_FULL=1 .venv/bin/python -m pytest tests/test_msre_deck_c1.py -q
```

**What CI runs and what it skips.** The CI environment installs the
package with its test extra only, so it has neither the `openmc` Python
package nor the records under `00runs/`. There the module skips:

1. DK2's regeneration of both variants, the check that it leaves
   `reactors/` unchanged, and the comparison of the regenerated
   records with the decks;
2. the locator's comparison with `openmc.Geometry.find` (c0, c1, and
   c2) and the check of its embedded atomic masses against
   `openmc.data`;
3. the comparison with the records of record, which needs `00runs/`;
4. the two opt-in tests.

It runs DK1, the sha256 pins of the committed decks in place of the
regeneration, the card-derived DK3, DK4 (with the AME2020 atomic masses
embedded in the module), and DK5 on 20,000 points with the c0 overlap
check, and the license tests run T3. In CI the decks are therefore held
to their committed bytes and to the independent checks, but the
generator itself does not run: a change to `scripts/msre_deck_c1.py`
is checked only where `openmc` is importable, as in the repository's
`.venv`. Without `openmc` and without the records the module and the
license tests give 65 passed and 13 skipped (a scratch run at `7dce550`
on 2026-10-13 with `openmc` hidden, not of record).

### Transport checks (DT1, DT2)

All transport runs ran on the LAN host tnas with the OpenMC build of
record, `openmc-p7b/bin/openmc` called by its full path (sha256
`fedd2d93…`, `libopenmc.so` `5bf20918…`, printing version 0.16.1-dev67
and commit `407ddfefce34…`), as pinned by the build record
`00runs/tfm_c/2026-10-08/p7b2-build/build_record.json` (`8356a9ce…`),
with ENDF/B-VII.1 (`cross_sections.xml`, `2789cb61…`) and 12 threads
(`OMP_NUM_THREADS` = `OPENBLAS_NUM_THREADS` = 12). Every settings file
carries `<secondary_birth_inheritance>true</secondary_birth_inheritance>`.
Before each run the 1-minute load was below 2, and neither a CI runner
worker nor an `openmc` process was running; no CI job ran during the
runs. The run records name the host, the binary and library sha256,
and the printed commit.

- **DT1, geometry debug.** `openmc --geometry-debug` with 5000
  particles and 10 batches (5 inactive). On c1 and c2: exit 0, no
  overlap reported, and 0 lost particles. OpenMC lists 660 cells with
  fewer than 10 overlap checks; none of them is a corrected cell. On c0
  OpenMC prints "ERROR: Overlapping cells detected: 4293, 5001 on
  universe 1337", and the process then ends on signal 11 (SIGSEGV),
  which the run record stores as the return code -11; that is not an
  exit status OpenMC chose. The check detects c0's overlaps, as the
  card expected.
- **DT2, eigenvalue.** The deck settings with 100,000 particles and
  150 batches (50 inactive), seed 1, iterated fission probability (IFP)
  over 10 generations, and the global IFP and decay tallies of
  `tools/tfm_b.py`, run by `tools/tfm_b.py run` unchanged. The
  preregistered reading of |k - 1| for c1: <= 0.02 is consistent with
  TM-728's design initial-critical loading; 0.02-0.05 is recorded and
  P1 proceeds; above 0.05 the work stops for the owner. c0's values are
  history. c2 is read against the same bands, without the design-loading
  interpretation, since it does not carry the design salt.

| Deck | k (combined) | Reading of \|k - 1\| | beta_eff (IFP) | Lambda_eff (s) | Leakage fraction | Lost | Wall time (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| c0 | 1.00046 +- 0.00030 | history | 0.006941 +- 0.000105 | 3.225e-4 +- 4.2e-7 | 0.03783 | 0 | 2211 |
| c1 | 1.04091 +- 0.00030 | 0.02-0.05: recorded, P1 proceeds | 0.006961 +- 0.000100 | 2.569e-4 +- 3.5e-7 | 0.03950 | 0 | 1810 |
| c2 | 0.99070 +- 0.00029 | <= 0.02 | 0.006912 +- 0.000107 | 3.222e-4 +- 4.7e-7 | 0.03967 | 0 | 2204 |

The k uncertainty is OpenMC's combined estimate. The uncertainties of
beta_eff and Lambda_eff are first-order propagations of the IFP tally
standard deviations with covariances neglected, reported only. beta_eff
is the IFP beta numerator over the denominator; Lambda_eff is the IFP
time numerator over the denominator times k. The leakage fraction is
OpenMC's global leakage tally. Every DT2 run logs one warning type, the
negative probability-table values of Ar-36 at 294 and 600 K. Records:
`00runs/tfm_msre/2026-10-13/p0-r1/dt_record-r2/dt_record.json` (c0 and
c1) and `p0-r2/dt_record-r2/dt_record.json` (c2).

### Reading the three eigenvalues

Several features are noteworthy:

1. c1, the deck with every design value, is 4.1% above critical with
   every rod out of the fuel. c0 is 0.046% above and c2 0.93% below.
2. Along the path c0 -> c2 -> c1, CR2-CR7 with c0's salt change k by
   -0.00976 +- 0.00042, and CR1 (with the basket's salt) then changes it
   by +0.05021 +- 0.00042 (differences of independent runs, standard
   deviations added in quadrature; computed here from the records). The
   reading recorded in the card with the c2 runs (execution record,
   2026-10-13) is that c1's excess comes from its salt and not from the
   geometry and temperature corrections. That is an inference from
   three eigenvalues along one path, not a demonstrated attribution:
   CR1 alone on c0 was not run.
3. c1's Lambda_eff is 20% below c0's, while c2's equals c0's within
   0.1%. The three beta_eff values span 0.006912-0.006961, a spread of
   0.7%, inside their first-order standard deviations of about 1.5%.
4. For orientation only: TM-728 Table 5.4 lists an effective delayed
   neutron fraction of 0.0067 (static fuel) and a prompt neutron
   lifetime of 2.40e-4 s for its design state. These are design
   values from another method and loading; no comparison is drawn.

### Regenerating and checking the decks

The generator has five modes, `generate`, `check`, `dt-prepare`,
`dt-debug-run`, and `dt-record`. The usage lines of `--help`,
`generate --help`, and `check --help` (verbatim; the help text prints
the default paths as absolute paths of the checkout):

```text
usage: msre_deck_c1.py [-h]
                       {generate,check,dt-prepare,dt-debug-run,dt-record} ...
usage: msre_deck_c1.py generate [-h] [--c0 C0] [--variant {c1,c2}] [--out OUT]
                                --record-dir RECORD_DIR [--rod-tips Z1 Z2 Z3]
usage: msre_deck_c1.py check [-h] [--c0 C0] [--c1 C1] --record RECORD
                             --check-dir CHECK_DIR [--n-points N_POINTS]
                             [--seed SEED] [--only ONLY]
```

Every mode exits 2 on invalid input or any other error. `check` and
`dt-record` exit 0 when every check passes and 1 when one fails (a
`check` of a salt variant or of c3 whose c0 is not the pinned deck, DK1,
exits 1 like the c1 and c2 `check`, with `check.json` and `manifest.json`
written, `DK1_before` false and the other checks not run; it exited 2
with no record before, card TASK-20261124-03 P5, M11);
`generate` and `dt-prepare` exit 0 on success. `dt-debug-run` writes
its run record first, with OpenMC's return code (`dt_run_info.json`,
which `dt-record` reads), and then exits 0 if OpenMC returned 0 and 1
otherwise, a signal included. OpenMC runs in the caller's environment
without its `GIT_*` variables and with `OPENMC_CROSS_SECTIONS` set to
the library. The rule is the owner's decision of 2026-10-16 on
REV-63043ee-02 (`59bf4b8`); the usage lines above are unchanged, and
`msre_deck_c1.py --help` now lists the rule on the `dt-debug-run`
line ("record first; exit 1 when OpenMC returns nonzero") and in its
Modes text; `dt-debug-run --help` prints only its usage and options.
Until then the mode exited 0 whatever OpenMC
returned: the DT1 run on c0 of record returned -11 (a signal) and the
mode exited 0, which stays as the record of that run; the same run now
exits 1, with the same record.
Outputs are append-only: `--out`, `--record-dir`,
and `--check-dir` must be fresh (absent or empty) directories. The
default `--out` is `reactors/MSRE-OpenMC_<variant>`, which exists, so a
regeneration writes elsewhere and is compared with the committed files:

```bash
.venv/bin/python scripts/msre_deck_c1.py generate --variant c2 \
    --out 00runs/<fresh>/c2/deck --record-dir 00runs/<fresh>/c2/record
sha256sum 00runs/<fresh>/c2/deck/*.xml reactors/MSRE-OpenMC_c2/*.xml
```

`--variant c1` (the default) writes c1 the same way. `--check` (an
alias of `check`) runs DK1-DK5 on the deck that a corrections record
names, by default `reactors/MSRE-OpenMC_<variant>` (`--deck` names
another directory); a clone without `00runs/` takes the record of a
fresh `generate`:

```bash
.venv/bin/python scripts/msre_deck_c1.py --check \
    --record 00runs/<fresh>/c2/record/corrections.json \
    --check-dir 00runs/<fresh>/c2/check
```

`--n-points` sets the DK5 sample (default 200,000; a smaller sample
scales every block), `--seed` its seed (default 20261012), and `--only`
a subset of DK2-DK5 (DK1 always runs). The point sampler of the full
check took 52-125 s per deck on owl in the records.

The transport checks use three more modes. `dt-prepare --deck <deck>
--kind debug|eigen --out-dir <fresh>` writes a DT1 or DT2 run
directory. On tnas, after the owner's rsync and with the variables
above set, `dt-debug-run --run-dir <dir> --openmc-binary <full path>`
runs DT1, and `tools/tfm_b.py run --run-dir <dir> --openmc-binary <full
path>` runs DT2. Back on owl, `dt-record --dt1-c2 <dir> --dt2-c2 <dir>
--record <corrections.json> --out-dir <fresh>` writes the readings
(DT1 and DT2 of each deck given; the c0 and c1 options are
`--dt1-c0`, `--dt2-c0`, `--dt1-c1`, and `--dt2-c1`). The scripts of
record are `00runs/tfm_msre/2026-10-13/p0-r1/evidence/run_p0.sh` and
`p0-r2/evidence/run_p0r2.sh`.

### Records

All under `00runs/tfm_msre/2026-10-13/` (gitignored), with sha256:

| Record | Contents | sha256 |
| --- | --- | --- |
| `p0-r1/corrections.json` | c1: the 69 corrected elements, sources, simplifications, derived values | `461f27fb…` |
| `p0-r2/corrections.json` | c2: as c1, with CR1 recorded as not applied and the owner's shield decision | `968e3ece…` |
| `p0-r1/check-r2/check.json` | DK1-DK5 on c1, script of `b466266` | `0e31e0b0…` |
| `p0-r2/check-c1-r2/check.json` | DK1-DK5 on c1, script of `87def00` | `ed9ed2bb…` |
| `p0-r2/check-c2-r2/check.json` | DK1-DK5 on c2, script of `87def00` | `24309dc4…` |
| `p0-r1/dt_record-r2/dt_record.json` | DT1 and DT2 on c0 and c1 | `24e5c267…` |
| `p0-r2/dt_record-r2/dt_record.json` | DT1 and DT2 on c2 | `5cc8d482…` |

Not every record was written by a committed script. The corrections
records and the tnas run directories were written by snapshots of the
script taken before its commits: `p0-r1/corrections.json` by
`0db56a61…` and `p0-r2/corrections.json` by `5e918622…` (the
`script.sha256` of each manifest), and the run directories by the same
snapshots (`dt-prepare` and `dt-debug-run`; the copies in
`p0-r1/code/` and `p0-r2/code/`, listed in `evidence/code.sha256`).
The snapshots differ from the scripts of `b466266` and `87def00` only
in `dt-record`, its reading functions and options, and not in
`generate`, `check`, `dt-prepare`, or `dt-debug-run` (a diff of each
snapshot against its commit). The committed scripts reproduce both
corrections records byte for byte (below).

The first-round records next to the `-r2` ones (`check/`, `check-c1/`,
`check-c2/`, and `dt_record/`) also come from the snapshots: the check
records name them by sha256, and the DT records, which name no script,
carry the snapshots' reading text. The check records equal their `-r2`
successors apart from paths, times, and the script's sha256. The DT
records hold the same numbers, but their reading text calls c0's and
c2's eigenvalues consistent with the design loading, which the `-r2`
records correct.
With the committed script at `87def00`, a regeneration of both decks
reproduces the decks and both corrections records byte for byte, its
`--check` passes on both decks with the same results as the records,
and `dt-record` reproduces both `-r2` DT records apart from their write
time (scratch runs on 2026-10-13, not of record).

## Intake and baselines (P1)

*Deck c2; superseded by c3 for results of record (P12). The values
below stay as they were; the c3 records are in "Deck c3 and the
records of record (P12)" at the end of this note.*

P1 ran on 2026-10-14 and 2026-10-15 on the deck of record c2, with
`tools/tfm_msre.py` as committed in `9c32b3d` (sha256 `7bcf55fe…`).
The fix `8622158` (sha256 `e37d7c99…`) changes only the help text, the
default of `--cap-s` of `baseline run` and `baseline record` (now the
owner's 5 h), and a guard in check (d) for bins without material-11
salt; with it the volume record and the baseline record regenerate
unchanged ("The same checks in the test suite", below).
The intake and the volumes ran on owl without transport, and the two
eigenvalue runs on the LAN host tnas with the OpenMC build of record.
Every criterion passes. Several of its rules were set by the owner
after earlier results: the deck of record and two intake criteria after
P0's c1 eigenvalue, and the volume method, the fueled-bin rule, and the
time cap after P1's first, ray-traced volumes; one more answer changes
later phases. "Decisions made after the results", below, gives each
with its original rule and the result.

### Summary

| Criterion | What it establishes | Result of record | Record (`00runs/tfm_msre/2026-10-14/`) |
| --- | --- | --- | --- |
| I1 provenance | c2 is the deck of record, pinned, and unchanged | pass | `p1-r1/intake/`; after the phase `p1-r1/baseline/` |
| I2 nuclear data | the library of record covers c2 | pass: ENDF/B-VII.1, 78 of 78 nuclides, 2 of 2 S(a,b) tables | `p1-r1/intake/` |
| I3 geometry | counts, every salt cell classified, extent, the salt | pass | `p1-r1/intake/` |
| I4 salt volumes | salt per bin of C2 and C1 by exact methods | pass, every check; 298 of 336 C2 bins and 84 of 98 C1 bins fueled | `p1-r2/volumes/` |
| I5 eigenvalue | k, IFP beta_eff and Lambda_eff, convergence | k = 0.991361 +- 0.000154; beta_eff 0.006883 +- 0.000060; Lambda_eff 3.218e-4 s; P3 uses 50 inactive batches | `p1-r1/i5/`, `p1-r1/baseline/` |
| I6 prompt-only | k_p and the prompt method | k_p = 0.984639 +- 0.000220; 1 - k_p/k = 0.006781 +- 0.000270 | `p1-r1/i6/`, `p1-r1/baseline/` |
| I7 cost | rates and projections | tnas 13,887 s (3.86 h) of the 5 h cap | `p1-r1/baseline/` |

### The meshes C1 and C2

Both meshes are OpenMC `CylindricalMesh` objects with origin (0, 0, 0)
and one azimuthal bin [0, 2 pi) (card definition D2). The decks are
written in lowercase (c1, c2) and the meshes in capitals (C1, C2).

- **C2** has the r edges 0, 7, 14, ..., 63, 70.485, 71.12, and
  73.66 cm: 10 core rings, the can (70.485-71.12 cm), and the
  downcomer (71.12-73.66 cm). Its z edges are -25.0, -18.75, -12.5,
  -6.25, and 0 cm, then 170.027 j/20 cm for j = 1, ..., 19 (layers of
  8.50135 cm), and 170.027, 176.27025, 182.5135, 188.75675, and
  195.0 cm: 4 lower-head, 20 core, and 4 upper-head layers, 336 bins.
- **C1** has the r edges 0, 14, 28, 42, 56, 70.485, 71.12, and 73.66 cm
  (5 core rings, the can, and the downcomer) and the z edges -25.0,
  -12.5, and 0 cm, C2's core edges with even j (layers of 17.0027 cm),
  and 170.027, 182.5135, and 195.0 cm: 2 + 10 + 2 layers, 98 bins.
- C1 takes C2's doubles at every shared edge, so it is nested in C2
  exactly. The flat bin index is `d = ir + nr iz` (OpenMC's order, r
  fastest). The salt gap (70.168-70.485 cm) lies in the outermost core
  ring of both meshes.

### Intake (I1-I3)

`intake` writes `p1-r1/intake/intake.json` (sha256 `d5e3854b…`) in
about 5 s on owl. Its three criteria pass:

1. **I1 provenance.** c2's five files equal their pins in sha256 and
   git blob id (`geometry.xml` `da785618…`, `materials.xml`
   `fcd663ab…`; the other three are c0's bytes). The record names c0
   as the parent, c1 as the design-value variant (not taken in), P0's
   c2 corrections record (`p0-r2/corrections.json`, `968e3ece…`) with
   its generator commit `87def00`, the owner's deck decision of
   2026-10-13, and the origin "unconfirmed; not offered under MPL-2.0
   until confirmed (owner, 2026-10-12)" of all three decks. That is the
   2026-10-12 wording; the tool still writes it so that a new intake
   compares equal with the intake of record
   (`tests/test_tfm_msre_p1.py::test_records_intake_reproduces`). The decks
   are offered under MPL-2.0 since 2026-11-27 (`README.md`, "License"). The
   fifteen sha256 of c0, c1, and c2 are equal before the intake, at its
   end, and at the end of the phase (the baseline record).
2. **I2 nuclear data.** ENDF/B-VII.1 (`cross_sections.xml`,
   `2789cb61…`), the library of record, lists all 78 nuclides and both
   S(a,b) tables of c2, each with its data file. Every material
   temperature lies between two tabulated ones: the nuclides at
   922.039 K between 900 and 1200 K and at 300 K between 294 and 600 K,
   `c_Graphite` (materials 15 and 32) between 800 and 1000 K, and
   `c_H_in_H2O` (material 31) between 294 and 350 K. The record keeps
   the sha256 of the 80 data files; the I5 and I6 run records hash them
   again, and the baseline record finds them equal. ENDF/B-VIII.0 and
   VII.1's `cross_sections2.xml`, whose index files have the same
   sha256 (`88a561f9…`), lack natural carbon `C0`, so the eight
   materials that hold it (15, 16, 17, 26, 27, 30, 31, and 32) are not
   covered there. That is reported, as the card expected.
3. **I3 geometry.** The deck has 4317 cells, 16,212 surfaces, 14
   materials, and one lattice, 1334, 29 x 29 at a pitch of 5.08 cm from
   (-73.66, -73.66) cm; c0 had 4331 cells and 16,219 surfaces. All 2943
   cells that hold salt (materials 11 and 32) are classified, and none
   is left over:
   - 2926 lattice fuel cells;
   - 9 cells of salt below the rod thimbles (1929-1931, 1944-1946, and
     2321-2323);
   - the 4 basket-mixture cells 2336, 2337, 2340, and 2341;
   - the gap 4276, the downcomer 4278, and the heads 4320 (upper) and
     4321 (lower).

   P0's point check DK5 on c2 (200,000 points, no overlap and no hole;
   `p0-r2/check-c2-r2/check.json`, `24309dc4…`) is taken in by its
   sha256. The fuel occupies z in [-24.946817, 194.973817] cm, within
   1.73e-5 cm of the card's -24.9468 and 194.9738 cm (tolerance
   1e-4 cm), and r <= 73.66 cm; point probes 1e-6 cm inside each bound
   find salt, and both meshes enclose it. The salt, material 11, equals
   c0's material 11 as XML strings in every attribute and in all 14
   child elements (the density and 13 nuclides), except the
   temperature, 922.039 K against c0's 900 K; the parsed values differ
   by exactly 0.

One classification was a choice, made when the tool was written:
cell 2338, salt below z = 6.35 cm beside the basket mixture, counts as
lattice fuel and not as salt below a thimble, since c2 has no thimble
in the basket position.

### Salt volumes (I4)

The volume record holds, for every bin of C2 and of C1, the salt
volume V_11 (material 11) and the basket-mixture volume V_32
(material 32), the bin volume V_bin, the areas behind them, and the
checks. Both meshes are computed separately, never one from the other.
The core layers come from exact 2-D areas (method E) and the head
layers from the heads as solids of revolution (H-X). Both methods are
owner decisions made after the first, ray-traced volumes ("Decisions
made after the results", items 2 and 3). The run of record took 61 s
on owl, with no OpenMC run: `p1-r2/volumes/volume_record.json`
(`42bc9860…`) and `volumes.npz` (`ace9bbc0…`).

**Why the core layers are two-dimensional.** The precondition (P) of
the record shows that the core slab 0 < z < 170.027 cm is a piecewise
extrusion:

1. The universes reached from the lattice cell 4275 (1334 of them) use
   1320 x-planes, 1320 y-planes, 8976 planes without a z term, 4520
   quadrics that are all circles about an axis parallel to z, and 8
   z-planes. No cell carries a rotation or a translation.
2. All 8 z-planes lie at z_b = 6.349999999999994 cm, in the universes
   606, 611, 724, and 729 of the three rod positions and the basket
   position, where the rod thimbles begin.
3. The root cells that meet the slab inside r < 73.66 cm are 4275-4278
   (the lattice, the gap, the can, and the downcomer), bounded by the
   surfaces 1-6. The lower head's plane is tilted by 1.2e-16, so cell
   4321 reaches up to 9.0e-15 cm above z = 0 at r = 73.66 cm; the
   sliver holds at most 3.26e-11 cm^3, and OpenMC assigns it to the
   core cells, which come first in the file.
4. Every salt cell of the intake lies in one of the regions the method
   covers.

The salt of a core layer is therefore its height times the salt area
of one of two cross-sections, S_lo (0 < z < z_b) and S_hi
(z_b < z < 170.027 cm):

    V_m(ir, iz) = A_m(S_lo, ir) |[z_iz, z_iz+1] ∩ [0, z_b]|
                + A_m(S_hi, ir) |[z_iz, z_iz+1] ∩ [z_b, 170.027]|

**Method E.** For each cross-section and each ring of a mesh, the area
A_m of every material m is integrated element by element over the
lattice elements whose 5.08 cm box meets r < 70.168 cm:

1. Vertical lines at quadrature nodes in x are cut exactly by every
   curve: the element's lines and circles, the mesh's ring circles,
   and the cylinder r = 70.168 cm of cell 4275.
2. The material of each piece is found at its midpoint by a point
   locator of the deck's CSG (the first containing cell in file order,
   as in OpenMC).
3. The x integral is Gauss-Legendre on the map
   x = a + (b - a)(1 - cos pi u)/2 between breakpoints: the box
   edges, every vertical line, every circle tangency, and every
   pairwise intersection of the curves. The stated order is n = 16
   nodes per interval, and the values of record use 2n = 32.

The root cells 4276-4278 enter as exact annuli, so the downcomer bins
of the core layers equal pi (73.66^2 - 71.12^2) times the layer height.

**Method H-X.** The lower head (cell 4321) is the salt below z = 0
inside r < 73.66 cm and inside a sphere (r < 68.95829787234041 cm) or a
torus (beyond). The upper head (cell 4320) is the salt above
z = 170.027 cm, bounded in the same way, less three pipes of radius
rho = 3.01625 cm about the rod positions, centered
d = 7.184204896855323 cm from the axis, which reach above the top of
the head. In each bin

    V_11 = integral over r of w(r) r h(r) dr,

with h(r) the salt height inside the layer, w = 2 pi in the lower head
and w = 2 pi - 3 theta(r) in the upper one, where
theta(r) = 2 arccos((r^2 + d^2 - rho^2)/(2 r d)) for |r - d| < rho
(0 otherwise) is the arc angle that one pipe cuts from the circle of
radius r.
The breakpoints are the ring edges, the sphere-torus switch radius,
d +- rho, and the radii where the boundary crosses the layer edges; the
quadrature is the same, at orders 16 and 32. Offsets up to 1.5e-14 cm
(the sphere center's y and the plane's tilt) are ignored and recorded.

**Two fixes before the run of record.** In development runs, not of
record, two of the checks below found two defects of the method E
quadrature, which were fixed before the run of record. The stated
order, the tolerances, and the rest of the breakpoint definition did
not change; this is implementation history, not a change of criteria:

1. The element box's horizontal edges were missing from the
   breakpoints. The partition check (b-E1) found salt area moved
   between rings 0 and 1 by 1.8e-3 cm^2 and 1.7e-3 cm^2 missing in
   ring 9 (development notes). With the edges added it holds to about
   1e-15.
2. A circle tangency lying just outside an interval end (7.3e-4 cm from
   it, beside an intersection breakpoint) slowed the convergence: the
   order check (b-E2) gave 2.45e-10 on C2 and 1.42e-10 on C1, above
   its 1e-10 (development record `dev/vol_exact3` in
   `00runs/tmp/TASK-20261012-04/P1/implementer/1/`). Such intervals are
   now graded toward that end, in sub-intervals of lengths delta,
   delta, 2 delta, 4 delta, and so on, with delta the distance to the
   tangency.

**Checks of record.** Every check passes. Relative differences unless
stated; "judged" bins hold at least 1e-4 of the mesh's total salt.

| Check | What it compares | Tolerance | C2 | C1 |
| --- | --- | --- | --- | --- |
| (P) | the extrusion precondition above | as stated | pass | (shared) |
| (a) | the core-layer downcomer bins against 196,431.0 cm^3 | 1e-3 | 6.0e-8 | 6.0e-8 |
| (a') | the same sum against pi (73.66^2 - 71.12^2) x 170.027 = 196,431.0118106026 cm^3 | 1e-9 | 1.5e-16 | 1.5e-16 |
| (b-E1) | the areas of every ring, materials and void (the HOLE column left out), against the ring's area, both cross-sections; and the HOLE area itself (note below) | 1e-9 | 1.4e-15 | 1.1e-15 |
| (b-E2) | method E at orders 16 and 32, every area > 0 | 1e-10 | 2.9e-15 | 1.8e-14 |
| (b-E3) | closed forms: one standard element's salt, 5.750487933111993 cm^2; the basket disc, 20.268299163899912 cm^2; the rod discs below z_b, A_11(S_lo) - A_11(S_hi) per ring (0 elsewhere) | 1e-10 | 2.0e-15 | 2.6e-15 |
| (B) | V_32 against its closed forms per layer and ring, 3446.15810194041 cm^3 in all, exactly 0 elsewhere | 1e-9 | 1.1e-15 | 2.8e-15 |
| (T) | C2's core-ring salt within [578,546.0, 583,143.4] cm^3 | band | 581,269.07 cm^3 | (C2 only) |
| (h1) | the heads' salt boundary found by bisection with `openmc.Geometry.find` at 22 radii on 2 azimuths, against the formulas; the pipes probed at 0.9 rho (no salt) and 1.1 rho (salt) | 1e-9 cm | 4.3e-14 cm; pipes as expected | (shared) |
| (h2) | H-X at orders 16 and 32, every head bin with salt | 1e-10 | 1.2e-13 | 7.5e-15 |
| (h3) | each head's total against the ray-traced totals at N, 4N, and 16N (history, below) | 5e-3 | lower 1.6e-3, upper 1.2e-3 | lower 6.9e-5, upper 4.8e-4 |
| (c) | C2 summed into C1's bins against C1 | 1e-9 | V_11 2.1e-15, V_32 2.0e-15 | (shared) |
| (d) | every bin with V_32 > tau V_bin has V_11 > tau V_bin (tau below) | as stated | pass, 40 bins | pass, 10 bins |

Note on (b-E1) (card TASK-20261124-03 P5, implementation `4df5c10b`;
owner decision 2026-11-24, question OQ-11 (a), default accepted). The
original check summed the areas over every column, the HOLE column
included, so a ring area assigned to HOLE counted as covered. The check
now sums the materials and void only and passes only when that error is
at most 1e-9 and, in both cross-sections, the HOLE area `hole_area_cm2`
is at most 1e-9 of the area of the mesh's rings. The check's record states
both parts in its `definition` key. The volume records of record have `hole_area_cm2`
0.0, so the values in the table (1.4e-15 and 1.1e-15) are unchanged, and
they pass the new rule (the implementer's precheck, card execution
record 2026-11-24).

The (T) band holds every value within 5e-3 of each of the three
ray-traced totals, and (h3) is a check against gross errors. The exact
head totals are 258,979.1557 cm^3 (lower) and 256,856.4617 cm^3
(upper) on both meshes. Summed over the record, the salt is
1,293,535.70 cm^3: 581,269.07 in the core rings, 196,431.01 in the
downcomer, and 515,835.62 in the heads (0.399 of it; computed here from
the record).

**Fueled bins.** A bin is fueled when V_11 > tau V_bin with
tau = 1e-9, V_bin = pi (r_i+1^2 - r_i^2)(z_j+1 - z_j) from the edges
above, and V_11 from this record (the definition of 2026-10-14; item 4
below):

1. C2 has 298 fueled bins of 336: 200 core-ring, 20 downcomer, 39
   lower-head, and 39 upper-head bins. C1 has 84 of 98: 50, 10, 12,
   and 12.
2. Every bin that is not fueled holds exactly 0 cm^3: on C2 the 20 can
   bins of the core layers and 18 head-layer bins outside the heads'
   salt, on C1 the 10 can bins and 4 head-layer bins.
3. No bin lies near the threshold (tau V_bin < V_11 <= 1e-6 V_bin).
   The fueled bin with the least salt holds 2.44e-4 of its volume
   (C2 bin 6, 3.05 cm^3).
4. Counting the basket salt (V_11 + phi_32 V_32, below) gives the same
   set.

Since every unfueled bin holds exactly 0, the original rule, V > 0,
gives the same set on these volumes (computed here from the npz). As a
scratch check for this note, not of record, the P5 network builder
`tfm.flow.msre_network` accepts V_11 of record on both meshes and
refuses the ray-traced volumes of p1-r1 (4N), because their can bins
hold salt.

**The innermost ring.** The innermost ring's flow fraction,
f_0 = V_11(ring 0)/V_11(all core rings) over the core layers, is
0.0096002 on C2 and 0.0439402 on C1, so neither falls below 0.008, the
value below which the estimate of P5's well-mixed limit (FL5, reading
(iii), at the time scale 1e-10) exceeds 1e-6. The estimates are
8.25e-7 (C2, a factor of 1.21 below 1e-6) and 1.74e-7 (C1). With the
basket salt counted, f_0 is 0.0099118 and 0.0446725. These values are
reported. P1 judges nothing on them, and on c2's volumes reading (iii)
is reported only and never held to its 1e-6 limit (card addendum of
2026-10-13, section 5).

A zero salt total is recorded, not divided. The helper of the FL5
reading (iii) (`tools/tfm_msre.py`, `_fl5_iii`), used by the ray-traced
check (e) and by the exact-volume block alike, gives f_0 = 0.0, every
ring fraction 0.0, an estimate of infinity (JSON `null`) and the flag
raised when the core salt in all core rings is 0, and the estimate of
infinity with the flag raised when only ring 0 holds none (since
`5d94a81`, REV-63043ee-01). With nonzero ring-0 salt (both
denominators nonzero) the values are those of the expressions the two
sites held before, bit for bit; the values above are such cases. A
nonzero total with an empty ring 0 raised a division by zero before,
so it has no earlier values.

**The basket salt.** Material 32 holds c2's salt at the volume fraction
phi_32 = 0.1292957219416082 (P0's corrections record). Its 3446.158 cm^3
lie in 40 C2 bins (rings 0 and 1 of every core layer) and 10 C1 bins
(ring 0), and its salt is 445.57 cm^3, 3.4e-4 of the total. In those
bins it adds 1.07-3.42% to the material-11 salt on C2: 3.42% in ring 0
and 1.32% in ring 1, and 2.15% and 1.07% in the first core layer,
whose rings 0 and 1 also hold the salt of the rod discs below z_b. On
C1 it adds 1.77%, and 1.54% in the first core layer.
The record carries V_11, V_32, and V_salt-eq = V_11 + phi_32 V_32 per
bin. P1 counts V_11 only; from P6 on the flow network and P7's source
use V_salt-eq (item 6 below).

**History: the ray-traced volumes.** Since `4df5c10b` every record of
`volumes --method rays` has `of_record` false (before, true at the
default ray count), and its `definitions.of_record` says so (card
TASK-20261124-03 P5, M2); the volumes of record are the exact method's.
The method first preregistered
was ray tracing with `openmc.lib` (`Mesh.material_volumes`) on tnas,
at N = 4,000,000 and 4N = 16,000,000 rays per mesh, with the checks
(a)-(c) at 4N and one rerun at 16N = 64,000,000 rays if (b) or (c)
failed. The run (`p1-r1/volumes/`, record `15d49c36…`, 1703 s on tnas)
gave:

1. (a), the downcomer: 6.0e-8, pass.
2. (b), every judged bin within 5e-3 between ray counts: N against 4N,
   3.91e-2 on C2 (94 of 294 judged bins above 5e-3) and 8.51e-3 on C1
   (10 of 84); after the rerun, 4N against 16N, 1.44e-2 (100 of 294)
   and 9.72e-3 (29 of 84). A failure after the rerun is a stop, and the
   phase stopped.
3. (c), C2 summed into C1: 3.8e-4 at 4N and 2.0e-3 at 16N, pass.

The error is transverse. In the core layers each ring's area V/h is
the same in every layer within 4.3e-6 at 16N, except in the layer that
holds z_b, and the difference per ring changes sign from one ray count
to the next: the fixed grid of rays (spacings 0.147, 0.0735, and
0.0368 cm) aliases with the 5.08 cm lattice of channels, with no
regular order (card addendum of 2026-10-14, facts Y1-Y2). The smooth
basket cylinder converges (V_32 off its exact 3446.158 cm^3 by
+3.3e-3, +4.3e-4, and -1.9e-4 at N, 4N, and 16N). Against the exact
volumes, the ray-traced C2 core-ring totals differ by -7.2e-4 (N),
-1.77e-3 (4N), and +3.2e-4 (16N) (computed here). In the heads the ray
tracing misses one judged bin per mesh by 1.39e-2 at 16N (C2 bin 320,
the dome cap just above the layer edge at 182.5135 cm, and C1 bin 95,
which holds the same salt), while 4N and 16N agree there within
2.0e-3 (Y7): a comparison between ray counts does not show this error.
The ray-traced volumes and their fueled bins, which counted the can
bins through 4.1-8.6e-12 cm^3 of ray roundoff, are history. The record
stays pinned by its sha256 for the comparisons (T), (h3), and the
reported head differences.

### Eigenvalue baselines (I5, I6)

Both runs used the OpenMC build of record, `openmc-p7b/bin/openmc`
called by its full path (sha256 `fedd2d93…`, `libopenmc.so`
`5bf20918…`, printing commit `407ddfefce34…`), pinned by the build
record `00runs/tfm_c/2026-10-08/p7b2-build/build_record.json`
(`8356a9ce…`), with ENDF/B-VII.1 (`2789cb61…`) and 12 threads
(`OMP_NUM_THREADS` = `OPENBLAS_NUM_THREADS` = 12), on tnas. Each run
directory holds:

- c2's geometry and materials as byte copies;
- c2's settings (eigenvalue, the box source over the core with the
  fissionable constraint, temperature interpolation, and resonance
  scattering) with the run's particles, batches, inactive batches, and
  seed, IFP over 10 generations, a 16 x 16 x 22 Shannon entropy mesh
  over [-73.66, 73.66]^2 x [-25, 195] cm, and the build's opt-in line
  `<secondary_birth_inheritance>true</secondary_birth_inheritance>`;
- only the global IFP and decay tallies of `tools/tfm_b.py`, which runs
  the directory unchanged.

Before each run the tool checked the pins and required no CI runner
job, a 1-minute load below 2, and no `openmc` process; before I6 the
load took 120 s to fall below 2.

| Run | Histories | Result | Lost | Wall time (s) | Particles/s, inactive and active |
| --- | --- | --- | --- | --- | --- |
| I5 | 200,000 x 250 (50 inactive), seed 1 | k = 0.991361 +- 0.000154 | 0 | 7932 | 11,167.6 and 5692.05 |
| I6 | 200,000 x 150 (50 inactive), seed 2, `create_delayed_neutrons` false | k_p = 0.984639 +- 0.000220 | 0 | 4155 | 10,904.0 and 6192.56 |

The four preregistered readings of I5:

1. (i) No particle was lost, and no particle restart file was written.
2. (ii) |k - 1| = 0.0086, within the band |k - 1| <= 0.02, read without
   the design-loading interpretation, since c2 carries c0's salt.
3. (iii) The mean entropy of batches 26-50, 11.71827, lies 0.36
   standard deviations from the mean of the active batches 51-250,
   11.71710 (standard deviation 0.00326): within 3, so P3 runs 50
   inactive batches.
4. (iv) Against P0's DT2 on c2 (k = 0.9907012 +- 0.0002877),
   z = 2.02, below 3. The two runs share the deck, the settings, and
   seed 1 but not the particle count or the batches, so they are not
   independent.

I5 also gives the IFP beta_eff 0.006883 +- 0.000060, with the family
fractions 0.0326, 0.1797, 0.1738, 0.3932, 0.1546, and 0.0662, the IFP
Lambda_eff 3.218e-4 +- 2.0e-7 s, and a leakage fraction of 0.03964
(definitions and uncertainties as in DT2, "Transport checks (DT1,
DT2)", above), from 200 realizations. The peak resident memory of the
run's child processes was 1.06e9 B, and the log holds one warning
type, the negative probability-table values of Ar-36 at 294 and 600 K,
as in DT2. Against DT2 on c2, beta_eff is 0.42% lower and Lambda_eff
0.12% lower (computed here), inside DT2's first-order standard deviation
of beta_eff (1.5%).

From I6 the prompt method gives 1 - k_p/k = 0.006781 +- 0.000270 (k
from I5, the two runs independent), 0.985 of the IFP beta_eff and 0.37
combined standard deviations below it. This is reported, not judged.

### Cost (I7)

| Item | tnas wall time (s) |
| --- | --- |
| ray-traced volumes (p1-r1) | 1702.9 |
| I5 | 7931.5 |
| I6 | 4155.5 |
| test runs | 97 |
| **total** | **13,886.9 (3.86 h)** |

The total is below both the original cap of 4 h (14,400 s) and the
owner's 5 h (18,000 s). Before I6 started, the tnas time so far
(9731.4 s) plus I6's projection from I5's rates (4409.1 s) came to
14,140.6 s, also below both. I5's rates are 0.979 (inactive) and 1.000
(active) of DT2's on c2 (11,411.6 and 5690.4 particles/s); I6's are
0.956 and 1.088. At I5's rates the P2 pilot (two seeds, 100,000 x 30
batches, 10 inactive) needs at least 882 s and P3 (five seeds, 100,000
particles x 50 inactive and 100 active batches) at least 11,023 s
(3.06 h). Both are lower bounds: the TFM tallies of P2 and P3 slow the
active rate, which P2's pilot measures.

### Decisions made after the results

The card fixes its thresholds before any run and records a change made
after results with the original rule and outcome. The owner made six
such decisions that bear on P1, all through recorded questions:

1. **The deck of record and three P1 items** (2026-10-13, after c1's
   eigenvalue; "The deck of record: a decision after the c1 results",
   above).
   - Original: the card's D0 named c1 for every run from P1 on; I1
     recorded c1; I3 required the salt to equal CR1 within 1e-9
     relative; the card's Read-only and Licensing items admitted only
     the generated deck c1.
   - Decision: "c0 salt + c1 fixes" and "c0 salt exactly, 922 K
     (Recommended)" (the declined options are listed in that section).
     The card's addendum of 2026-10-13 made c2 the deck of record, with
     c0 as I1's parent and c1 as the design-value variant, required
     I3's salt to equal c0's material 11 as XML strings except the
     temperature 922.039 K, and admitted c2 in Read-only (no deck write
     from P1 on) and Licensing. It was written before any P1 run.
   - Result: I1 and I3 pass (above); the parsed salt values differ by
     exactly 0, which also meets the former 1e-9. c0's sha256 are
     unchanged, and README "License" lists c1 and c2 with c0's status.
2. **I4's method** (2026-10-14, after the ray-traced stop).
   - Original: ray tracing at N and 4N rays with the checks (a)-(c) at
     4N, (b) and (c) within 5e-3, one rerun at 16N, then a stop.
     Result: (b) failed at 4N and after the rerun (History, above).
   - Decision: "Addendum: exact 2-D areas (Recommended)", exact salt
     areas per bin for the extruded core layers, with ray tracing kept
     for the heads and the downcomer and (a)-(e) kept or tightened.
     Declined: "Addendum: randomized rays" and "Accept with stated
     error". Before any new I4 run, the card's addendum of 2026-10-14
     fixed method E, added the checks (P), (a'), (b-E1)-(b-E3), (B),
     and (T), and tightened (c) to 1e-9.
   - Result: every check passes (table above).
   - Disclosure: the (T) band rests on the ray-traced totals, and the
     head checks were written knowing the exact head totals and their
     comparison with the ray-traced heads, which were computed while
     the addendum was written. No exact core-layer area was known when
     the checks were fixed.
3. **The heads, card question Q22** (2026-10-14).
   - Original: item 2's option text kept ray tracing in the heads, and
     the addendum's default (H-RT) followed it, with the heads at two
     finer ray spacings within 5e-3.
   - Reason for the question: as solids of revolution the heads match
     the deck within 2.9e-14 cm, and against them the ray tracing
     missed one judged head bin per mesh by 1.2-1.4% at 4N and 16N
     (probes made for the card's addendum, not of record; facts Y6 and
     Y7 there).
   - Decision: "Exact solids (H-X) (Recommended)". Declined:
     "Ray-traced heads (H-RT)", the default.
   - Result: (h1)-(h3) pass; no volume of record comes from ray
     tracing, and the ray-traced heads differ from H-X by up to 1.39e-2
     (C2 bin 320, C1 bin 95).
4. **The fueled-bin threshold** (2026-10-14).
   - Original (definition D2): "A fueled bin has a ray-traced salt
     volume > 0 at the P1 ray count 4N (I4)." On the ray-traced
     volumes this counted the 20 C2 and 10 C1 can bins of the core
     layers as fueled through 4.15-4.46e-12 and 8.31-8.61e-12 cm^3 of
     ray roundoff (1.7e-15 of their volumes), although no salt cell
     lies in the can.
   - Decision: "Threshold + Q20 look (Recommended)". Declined: "Literal
     V > 0, Q20 default". The addendum fixed tau = 1e-9 of V_bin,
     before the new I4 run, with a list of bins between 1e-9 and
     1e-6 V_bin. The choice puts tau 5.8 decades above the ray roundoff
     (1.7e-15 V_bin) and 4.5 decades above the tilt sliver (3.3e-11
     cm^3, 3.4e-14 of the smallest C2 bin), and 5.4 decades below the
     smallest physical salt in a bin (2.44e-4 V_bin, C2 bin 6). The
     rule applies wherever the card reads "fueled bin" or "a bin
     without salt" (P2, P6, and P7, and P5's network refusal when a
     network is built from the record).
   - Result: 298 of 336 C2 and 84 of 98 C1 bins fueled, none near the
     threshold; the original rule gives the same set on the volumes of
     record.
5. **The P1 time cap on tnas** (2026-10-14, after the I4 stop).
   - Original: tnas time above 4 h is a stop, and I6 does not start
     when the time so far plus I6's projection exceeds 4 h.
   - Decision: "Run now, cap 5 h (Recommended)", with the 0.50 h
     already used counting. Declined: "Run now, keep 4 h" and "Wait for
     the addendum".
   - Result: 3.86 h in all and 3.93 h at the check before I6, under
     both caps. The change altered no outcome.
6. **The basket salt, card question Q20** (2026-10-14, after the
   ray-traced record showed it).
   - Original: salt is material 11 only (D2, I4, P7's source in
     material 11, and the network volumes of D6); the card suggested a
     second look if the basket salt exceeded about 1% of a C2 core
     bin's salt, which the ray-traced record showed at 1.07-3.41%.
   - Decision: "Count it from P6 on (Recommended)". Declined: "Material
     11 only (default)" and "Decide at P6".
   - Result: P1 to P5 are unchanged and count V_11. From P6 on the flow
     network and P7's source use V_salt-eq; the record holds both
     (above).

### The same checks in the test suite

`tests/test_tfm_msre_p1.py` (`333ca49`, sha256 `ba742cd9…`; 80 test
functions, 169 tests) checks the tool against references of its own,
not against the numbers of the records:

1. **Intake.** The deck pins and git blob ids against the card's values
   and `git hash-object`; a changed byte and an extra or a missing file
   refused; the after-check covering c0, c1, and c2; the bracketing
   temperatures on a synthetic library (an S(a,b) table, a missing
   file, a temperature above the table); the salt compared as XML
   strings on synthetic materials ('2.3275' against '2.32750', the
   temperature, the child order); the salt-cell classes of synthetic
   decks; and, on the committed c2, the counts, the classes, the fuel
   extent against closed forms of the two head spheres and the
   downcomer cylinder, the attainment probes, and the checks of the DK5
   record.
2. **Volumes.** Method E on synthetic lattice elements against closed
   forms: a disc inside the element and one cut by its box, a lens of
   two circles, an inclined line, a half-slot cut by a ring circle
   (against an adaptive quadrature), a tangency near an interval end,
   an element straddling r = 70.168 cm, a ring circle crossing the
   box's horizontal edges, overlapping cells (the first in file order
   wins), and a void cell. Then the deck's own elements against closed
   forms and against a stratified 2-D point integration with the
   module's own CSG locator; one full C2 cross-section; the heads
   against closed-form solids of revolution (sphere and torus
   antiderivatives, the pipes by lens areas); the precondition (P) on
   synthetic decks (a sphere, an inclined plane, a second z-plane, a
   rotation, a translation, an ellipse, a second root cell in the slab,
   and a tilted head plane) and on the deck; the fueled-bin threshold
   at its boundary (V = tau V_bin is not fueled, 1.000001 tau V_bin is),
   the list of bins near it, and the salt equivalent; and the
   ray-traced history path on synthetic ray tables.
3. **Baselines.** The budgets; the generated settings (the seeds, the
   entropy mesh, the opt-in line once, `create_delayed_neutrons` only in
   I6); the refusals of `generate` and `run`; the check before I6 (the
   I5 stops, the projection, and the earlier tnas time); lost particles
   with restart files; the entropy and |k - 1| readings, z against
   DT2, the prompt-method standard deviation, the family fractions, and
   the cap of `baseline record`, on synthetic run values.
4. **Records.** With the records under `00runs/` (found in the checkout,
   in the main worktree of a linked one, or through
   `MSRNOISE_MSRE_P1_RUNS`), the module re-derives the intake, the
   volume record (from its closed forms and the npz), and the baseline
   record (from the statepoints), and reproduces the intake of record.
   Without them these tests skip before any path is built.

With `MSRNOISE_MSRE_P1_FULL=1` four more tests run: the committed tool
regenerates the volume record (the npz bitwise, the record but its
timing, host, and tool fields) and the baseline record (I1 after the
phase, I5, I6, I7, the verdicts, and the stops), and a stratified point
integration covers the whole core cross-section at z = 3 and 85 cm
against the record's areas. Reruns at `8622158` for this note (owl, 6
threads; `00runs/tmp/TASK-20261012-04/P1/doc-writer/1/runs/`):

| Run | Passed | Skipped |
| --- | --- | --- |
| worktree with the records, native OpenBLAS kernel | 165 | 4 (the opt-in tests) |
| the same, Haswell kernel | 165 | 4 |
| the same with `MSRNOISE_MSRE_P1_FULL=1`, native | 169 | 0 |
| clone without `00runs/`, with `openmc` and `h5py` hidden as in CI | 145 | 24 |

In the clone 12 tests skip for want of `openmc`, 6 for want of the
records, 4 for want of `h5py`, and 2 as opt-in tests. Of 127 mutants
of the tool of `9c32b3d`, edits of its intake, volume, and baseline
code, 124 make at least one test fail, and 3 are equivalent:
C1's edges recomputed as 170.027*j/10, which equal C2's doubles
170.027*2j/20 bit for bit (MV1b; decimal literals would differ, e.g.
17.002699999999997 against 17.0027), and the |k - 1| band edges taken as `<` instead of `<=` (MB4,
MB4b), since no double k near 1 gives |k - 1| equal to the double
0.02 or 0.05 (mutation runs during the module's development,
`00runs/tmp/TASK-20261012-04/P1/test-author/1/mut/matrix_report.txt`;
not rerun for this note).

```bash
.venv/bin/python -m pytest tests/test_tfm_msre_p1.py -q
MSRNOISE_MSRE_P1_FULL=1 .venv/bin/python -m pytest tests/test_tfm_msre_p1.py -q
```

### Running the tool

The usage lines of `--help` for each subcommand are quoted in the
[reference/msre_tfm_tools.md](reference/msre_tfm_tools.md), "MSRE intake and baselines
(`tools/tfm_msre.py`)"; the help text prints its default paths as
absolute paths of the checkout. Every subcommand exits 2 on invalid
input or any other error. `intake`, `volumes`, and `baseline record`
exit 0 when every criterion passes and 1 when one fails, with the record
written. `baseline generate` exits 0 on success. `baseline run` exits 0
when the run is done, 2 also when it fails or a pin or pre-run check
fails (the executable, libopenmc, printed commit, cross sections, or
threads), and 3 when the run is not started (a preflight not clear, an
I5 stop, or the projection above the cap before I6). Outputs are
append-only: `--out-dir` and `--run-dir` targets must be fresh. The
commands of record, from the repository root (the run directories under
`00runs/tfm_msre/<date>/p1-r<k>/`):

```bash
.venv/bin/python tools/tfm_msre.py intake --out-dir <fresh>/intake
.venv/bin/python tools/tfm_msre.py volumes --out-dir <fresh>/volumes
.venv/bin/python tools/tfm_msre.py baseline generate --kind i5 \
    --out-dir <fresh>/i5
.venv/bin/python tools/tfm_msre.py baseline generate --kind i6 \
    --out-dir <fresh>/i6
# on tnas, after the owner's rsync, with the variables of the runs above
.venv/bin/python tools/tfm_msre.py baseline run --run-dir <fresh>/i5 \
    --openmc-binary ~/git/noisedt-sim/openmc-p7b/bin/openmc
.venv/bin/python tools/tfm_msre.py baseline run --run-dir <fresh>/i6 \
    --openmc-binary ~/git/noisedt-sim/openmc-p7b/bin/openmc \
    --gate-i5 <fresh>/i5 --prior-run-records <volume_record.json> \
    <fresh>/i5/run_info.json --prior-wall-extra-s <s> --cap-s 18000
# back on owl
.venv/bin/python tools/tfm_msre.py baseline record --intake <fresh>/intake \
    --i5 <fresh>/i5 --i6 <fresh>/i6 --volumes <ray-traced volumes> \
    --extra-wall-s <s> --cap-s 18000 --out-dir <fresh>/baseline
```

`volumes` defaults to `--method exact` and reads the intake of record
and the ray-traced record of p1-r1, both pinned by sha256 (`--intake`,
`--p1r1-volumes`); `--order` sets the stated order n (values at 2n).
`--method rays` reruns the ray tracing of the history on tnas and is
not of record. Since `8622158` the default of `--cap-s` of
`baseline run` and `baseline record` is the owner's 5 h (18,000 s;
item 5 above). At `9c32b3d` it was the card's 4 h (14,400 s), so the
runs of record passed 18,000 s explicitly. The driver of
the I5 and I6 runs of record is
`00runs/tfm_msre/2026-10-14/p1-r1/evidence/run_p1_baseline_r2.sh`.

### Records

All under `00runs/tfm_msre/2026-10-14/` (gitignored), with sha256:

| Record | Contents | sha256 |
| --- | --- | --- |
| `p1-r1/intake/intake.json` | I1-I3 | `d5e3854b…` |
| `p1-r2/volumes/volume_record.json` | I4 of record: method E and H-X, the checks, the fueled bins | `42bc9860…` |
| `p1-r2/volumes/volumes.npz` | V_11, V_32, V_salt-eq, V_bin, and the areas per mesh | `ace9bbc0…` |
| `p1-r1/baseline/baseline_record.json` | I1 after the phase, I5, I6, and I7 | `5b9002c6…` |
| `p1-r1/i5/statepoint.250.h5` | the I5 statepoint | `f33da8e3…` |
| `p1-r1/i6/statepoint.150.h5` | the I6 statepoint | `f8b83f1d…` |
| `p1-r1/volumes/volume_record.json` | the ray-traced volumes (history) | `15d49c36…` |
| `p1-r1/volumes/volumes.npz` | their arrays (history) | `cddb07b7…` |

Not every record was written by the tool of `9c32b3d`
(`7bcf55fe…`), which wrote the volume record and the baseline record:

1. An earlier snapshot (`590be23f…`, the copy in `p1-r1/code/`) wrote
   the intake record, the ray-traced volumes, and the I5 and I6 run
   directories.
2. A later one (`0b865034…`, the copy in `p1-r1/code-baseline/`)
   started the I5 and I6 runs.

The three files differ only in `baseline generate`'s input checks, in
`baseline record` and its entropy reading, in the option parser, and in
the exact volume method, which only the tool of `9c32b3d` has;
`intake`, the ray tracing, the settings of the run directories, and
`baseline run` are the same code in all three (a function-by-function
comparison for this note). The fix `8622158` changes, besides the help
text, only `baseline record`'s note on the cap, check (d), and the
option parser (the same comparison). With the tool of `9c32b3d` the
intake reproduces the record of record except its timing, load, and
tool-hash fields (a scratch rerun on 2026-10-15, not of record).

The records name the base versions of `tools/tfm_c.py` and
`tools/tfm_provenance.py`, which master has since changed. These
hashes are provenance only, and nothing enforces them. A rerun on the
tree merged with master reproduces the volumes bitwise and the intake
record except its timing, load, and tool fields (a trial merge with
master `08dc6ba`, 2026-10-15).

## The eigenvalue tool (P2)

P2 adds `tools/tfm_msre.py eigen` (committed in `1c768df`; sha256 of the
current file `97b74018…`, see below), the readers and validator checks
for cylindrical meshes in `src/msrnoise/tfm/` (`layout`, `readers`,
`validate`), and a pilot of two seeds on the build of record. The tool
runs the multigroup campaign's tally set on the meshes C1 and C2 of "The
meshes C1 and C2" (above) for the continuous-energy (CE) eigenvalue
problem, exports it, and computes the P3-convention parameters. P3 makes
the production runs. The tool imports `tools/tfm_b.py`,
`tools/tfm_b_p3.py`, `tools/tfm_c.py`, and `tools/tfm_provenance.py`
unchanged, and the package never imports it.

The pilot's runs and exports were written by an earlier snapshot of the
tool (sha256 `384c6dce…`, the `code/` copy in `p2-r1/`), and its
analysis by the tool of `1c768df` (sha256 `ca7b67c1…`). Commits after
`1c768df` changed only the help text and the docstrings of the tool
(`d75f793`, `9ce2eb8`); the file at `9ce2eb8` has sha256
`97b74018d5cc09204089c75bb320bc8ca4d666f12850eab28202c86d99696e0b`.
`1c768df` applies the E3 (d) reading of "The E3 (d) decision
after the results" (below), which the pilot's checks of record
(`*_owner_d`) already use. The `identities` block of the two export
manifests of record is the snapshot's: it reads `pass = {a: true, b:
true, c: true, d: false, all: false}`, the original reading of (d). The
validator ignores that block and recomputes `msre_identities` from the
arrays, so under the reading of the decision (d) passes. A re-export of
both statepoints with the committed tool gives the same 77 arrays
bitwise (the manifests differ in `identities`, `tool`, the snapshot
record, and the date) and
`pass.all` true (checked by re-exporting both statepoints and
comparing every array and the manifest keys). The usage lines of `--help` are
quoted in the [reference/msre_tfm_tools.md](reference/msre_tfm_tools.md), "MSRE eigenvalue TFM exports
(`tools/tfm_msre.py eigen`)".

### Subcommands and exit codes

| Subcommand | Host | What it does | Exit codes |
| --- | --- | --- | --- |
| `eigen generate` | owl | writes a run directory: deck c2's geometry and materials as byte copies, the settings (deck's, plus particles, batches, inactive, seed, `ifp_n_generation` 10, the entropy mesh D3, and the opt-in line), the tallies, and `msre_eigen_spec.json` | 0, or 2 on any error |
| `eigen run` | tnas or a necluster worker (`--site`) | checks the pins, applies the optional cap gate, runs the preflight, calls `tools/tfm_b.py run`, and records the peak child RSS in `msre_eigen_run.json` | 0 run done; 2 any error, a failed run, or a pin refusal; 3 the preflight not clear or the cap gate |
| `eigen export` | owl or the worker | statepoint to `tfm_msre_matrices.npz`, `.h5`, and `manifest.json` (written last) | 0, or 2 on any error |
| `eigen analyze` | owl | per replica, mesh, and grouping, the P3-convention parameters; the checks R2-R7; the record `msre_gates_v1` | 0, or 2 on any error; check outcomes are in the record |

Budgets of `generate --budget` (the `--help` text; overrides by
`--particles`, `--batches`, and `--inactive` are not of record):

| Budget | Particles x batches | Inactive | Seeds |
| --- | --- | --- | --- |
| `pilot` | 1e5 x 30 | 10 | 901, 902 |
| `production` | 1e5 x 150 | 50 | 1-5 |
| `neutrality` | 2e4 x 20 | 10 | 1 |

`--tallies full` writes, per mesh M in {C2, C1}, the tallies
`M_nu_mom`, `M_del_mom`, `M_nu_tl`, `M_abs`, `M_inv`, `M_bt_nu`,
`M_bt_del`, and `M_bt_abs` with six delayed families, plus the global
`decay` and collision-estimator nu-fission tallies and the IFP scores
of `tools/tfm_b.py`. `--tallies ifp` writes the IFP scores only, the
reference run of the neutrality check R2. The production budget takes
a fixed inactive count of 50, which `generate` checks against the P1
baseline record (I5 (iii)); `--baseline-record` is pinned by sha256.

Opt-in injection tallies (TASK-20261207-02 E4a, on master, merge
`f6c1515a`): `eigen generate --deck reactors/MSRE-OpenMC_c3 --budget
production-h --tallies full-bt --inject-tallies i3` adds the B-10 rate and
spectrum tallies of salt 11 and baskets 32 on C2, and `--wd-deck-record
FILE=SHA256` the derivative set on a derived deck; `--cross-sections`
names the library read for the B-10 table. Other inputs stay
byte-identical. Usage, checks, and status: `docs/reference/tfm_c_tools.md`, "Energy-resolved
injection runs (TASK-20261207-02 E4)" and `docs/TRIGA_OPENMC_TFM.md`,
"E4a: injection tallies and the derivative set".

`eigen run` refuses a run before the start (exit 2) unless the
executable, the libopenmc library, and the printed commit are those of
the build of record, the cross-section file is the library of record,
and `OMP_NUM_THREADS` and `OPENBLAS_NUM_THREADS` are 12. Exit 3 is
reserved for a preflight that is not clear and for the cap gate: a cap
on tnas wall time (`--cap-s`, with `--prior-wall-s` and
`--project-from`) refuses a run whose projection from an earlier run's
rates would pass it. `--cap-s` requires `--project-from` (exit 2
without it; `--help` text unchanged).
Since P3a the build is the spec's named build and the site is a
required `--site` ("Named builds and sites (P3a)", below).

### The cylindrical mesh layout

`layout.CylindricalMesh` holds a mesh of an export: the r, phi, and z
edges (the exported doubles, strictly increasing), the origin, and the
key. Its properties are the dimensions `(nr, nphi, nz)`, the bin count,
the bin volumes `(r_{i+1}^2 - r_i^2)/2 (phi_{j+1} - phi_j) (z_{k+1} -
z_k)` on the flat index, a `sha256` of the canonical JSON of the type,
edges, origin, and flat-index text, and `nesting_map(coarse)`: the flat
index of the coarse bin that holds each bin of this mesh, or None
unless every coarse edge is one of this mesh's doubles. The flat bin
index is `CYL_FLAT_INDEX`:

```text
d = ir + nr*(iphi + nphi*iz), 0-based (OpenMC CylindricalMesh bin order,
r fastest; one azimuthal bin: d = ir + nr*iz)
```

This is OpenMC's order of a structured mesh (the first index fastest;
`src/mesh.cpp` at `407ddfefc`) and, for C1 and C2 with one azimuthal
bin, the index `d = ir + nr iz` of "The meshes C1 and C2". Matrices are
stored `(dest, born)` exactly as in the other exports and never
re-transposed
([TFM_NORMALIZATION_ORIENTATION.md](TFM_NORMALIZATION_ORIENTATION.md),
section 3). A cylindrical mesh has no `ix`, `iy`, `iz` view.

### The export

The producer is `('TFM-MSRE P2', 'ce eigenvalue export', 1)`, label
`tfm_msre_eigen_v1`, registered in `readers.PRODUCERS` and
`readers.CYL_PRODUCERS`. The export has the layout of the multigroup
exports on cylindrical meshes: any number of meshes keyed
`[A-Z][A-Z0-9]{0,7}`, the npz keys of mesh M with the prefix `M_`, six
delayed families, and born types 0 (prompt-born) to 6. Each mesh
descriptor in `manifest.json` has the keys `type: cylindrical`,
`r_edges`, `phi_edges`, `z_edges`, `origin`, `nr`, `nphi`, `nz`,
`n_bins`, and `flat_index`, among others. Per mesh the npz also holds the bin volumes,
the salt volumes (material 11), and the fueled-bin mask of the P1
volume record, which the manifest cites by path and sha256 together
with the fueled-bin threshold 1e-9. The manifest records the build
record and its sha256, the cross-section sha256, `secondary_birth_inheritance`,
and the opt-in attribute read from the statepoint. The pilot's npz
holds 77 arrays (a count of the files).

### Validator checks

`python -m msrnoise.tfm` reads the producer with every check of the
multigroup eigenvalue exports (docs/reference/tfm.md, "TFM export checks") and these:

1. **`provenance_chain`** (the build and data of record): refused unless
   the build record's sha256 is `8356a9ce…` and, when the file is on
   disk, it names the build; the run binary is the build of record
   (below); the cross sections are `2789cb61…`;
   `secondary_birth_inheritance` is true and the statepoint attribute
   is on; the run spec, the run record, and `run_info.json`, when
   verified, name the same build and a passing pre-run check and
   preflight.
2. **`cylindrical_mesh`**: the npz bin volumes equal those of the edges
   within 1e-14 relative (a wrong flat order or edge list fails); the
   fueled mask equals `salt volume > 1e-9 x bin volume`; the salt volume
   does not exceed the bin volume by more than 1e-12 relative; and every
   pair of meshes is nested exactly.
3. **`msre_identities`**, card E3, on each export:
   - (a) the born-type nu-fission summed over born types, destinations,
     and births equals the global collision nu-fission within 1e-12
     relative, on each mesh;
   - (b) each tallied array of C2 aggregated over C1's bins equals C1's
     within 1e-12 of its maximum;
   - (c) the sum over born types of `bt_nu_fission` and of
     `bt_prompt_nu_fission` equals the zeroth moment within 1e-12 of its
     maximum;
   - (d) in bins without salt: exactly 0 for the birth fractions, the
     born columns of every array, and the destination rows of every
     collision-estimator production array; the destination rows of the
     track-length array `nu_fission_tl` at most 1e-12 of its maximum
     (reading of "The E3 (d) decision after the results").

   A zero global mean never passes (a). With a global collision
   nu-fission mean of 0, (a) is infinity for every numerator (0/0
   included), so the validator refuses the export. The export tool
   (`tools/tfm_msre.py`, `identities`) follows the same rule since
   REV-63043ee-01 (`5d94a81`, 2026-10-17): `a` is `inf`, `pass.a` and
   `pass.all` are False, and the manifest holds `null` for each
   non-finite entry. Before, the tool divided by the zero mean and the
   command exited 2 (a division by zero) where the library refuses.
   Checks (b) and (c) keep their own rule (0 at 0/0, infinity at x/0).

The `fixed_strings` check also compares the export's orientation, units,
IFP, and energy-mode texts and the fueled threshold with the reader's
copies.

### The build-of-record chain and the record `msre_gates_v1`

The chain of the pilot, all read from the manifests (and equal in both
runs): the P7b2 build record `8356a9ce…`
(`00runs/tfm_c/2026-10-08/p7b2-build/build_record.json`); the
executable `fedd2d93…`, the library `5bf20918…`, and the printed commit
`407ddfefce…`; the library of cross sections `2789cb61…` (ENDF/B-VII.1);
12 threads; the opt-in in `settings.xml`; the statepoint attribute 1;
and tnas as the host. `readers.TFM_MSRE_BUILD` holds the three build
values and `TFM_MSRE_BUILD_RECORD_SHA256` and `TFM_MSRE_XS_SHA256` the
pins.

With one export, `eigen analyze` exits 0 and writes the analysis: the
two-sigma comparisons R3 to R5 are recorded `evaluated: false` with the
reason "one replica: no standard error" (z, difference and sigma `None`,
the gate's `pass` `None`), as `_xb_z` does; with five exports `analysis/`
is bitwise the earlier one (card TASK-20261124-03 P5, M3, `4df5c10b`).

`eigen analyze` writes `analysis/{analysis.json, analysis.md,
gates.json}` and a record `manifest.json` with kind `msre_gates_v1`
and phase `TFM-MSRE P3` (written last, the `results` carrying the
sha256 of each file). `validate.load_gate_record` sends this kind to
`validate.load_msre_gate_record`, which refuses a record unless its
sha256 equals the pin; kind and phase match; the result files are
unchanged and include `analysis.json` and `gates.json`; no summary entry
is false, at least one is true, every value is `true`, `false`, or
`null` (any other value fails `gate_record_pass`, with a detail naming
the key), and `R2_neutrality`, `R3_beta`, `R4_lambda`, and
`R4_refinement` are all true; the neutrality check
passed and lists the replica builds, each the build of record; the
build record is the P7b2 record; and the pinned exports
(`inputs.exports`, path to manifest sha256) are exactly the replicas of
`analysis.json`. The checks R2-R4 are those of the TFM-B P3 phase
(TRIGA_OPENMC_TFM.md); R5, R6, and R7 are reported only.

The loader also checks `gate_record_of_record`, which passes only when the
manifest's `of_record` is exactly `true`. Any other value (absent, null,
`false`, `"false"`, 1) is accepted with a warning: the check has status
`warn` and its name is listed in the record's `warnings`. The trial record
`checks/analyze_owner_d2` is not of record and loads with that warning.

`eigen analyze` run from a worktree needs `--build-record` explicitly:
its default resolves inside the running tree, where `00runs/tfm_c/` is
absent.

### Pilot results

Two replicas on tnas, seeds 901 and 902, 1e5 particles x 30 batches
(10 inactive; 20 active), 2e6 active histories each, both meshes, the
host and build of "The build-of-record chain". All values are from the
records under `00runs/tfm_msre/2026-10-15/p2-r1/`.

| Criterion | Result | Record |
| --- | --- | --- |
| E1 pins | refused in stub runs with another executable at the same commit, another printed commit, another build (the P3 build), and another cross-section file; the pilot runs record the pins | `evidence/e1_stub_runs/`, `eig_seed90*/msre_eigen_run.json` |
| E2 checks | exit 0, no refusal, npz and h5 checks, the replica set | `checks/e2_owner_d/`, `checks/e2_h5_owner_d/` |
| E3 (a)-(c) | at most 1.7e-14 (a: 1.68e-14; b: 1.27e-14; c: 6.95e-16) against 1e-12 | `checks/e3_owner_d/summary.json` |
| E3 (d) | births, born columns, and collision rows exactly 0; track-length rows at most 1.29e-15 against 1e-12 | `checks/e3_owner_d/summary.json` |
| E4 round trip | npz equals h5 on both exports | `checks/e2_h5_owner_d/` |
| E5 refusals | transposed, permuted r grid, wrong flat-index text, wrong flat order, opt-in missing or 0, another build, and track-length rows at 1e-9: each exit 2 | `evidence/e5_mutants_owner_d.json` |
| E7 projection | 3506 active histories/s; P3 at 5.94 h (limit 10 h) | `evidence/e7_e8.json` |
| E8 memory | peak child RSS 1.159e9 B (limit 8e9 B) | `evidence/e7_e8.json` |

The eigenvalues are k = 0.99112 +- 0.00081 (seed 901) and
0.99155 +- 0.00064 (seed 902) (`eig_seed90*`, `analysis.md`); the two
runs took 650 and 674 s, and the phase 1588 s on tnas of the cap of
5400 s. E7's rate is the active histories over the active-batch times
of the statepoints, and P3's projection is `5 x 1e5 x (I + 100)/r_p`
with I = 50 inactive batches (I5 (iii)).

Each refusal of E5 comes from these checks: the transposed export from
`transposition` and `msre_identities`, the permuted r grid from
`layout`, the flat-index text from `fixed_strings`, the flat order in
the data from `cylindrical_mesh` and `msre_identities`, the missing or
zero opt-in and another build from `provenance_chain`, and the
track-length rows at 1e-9 from `msre_identities`.

A trial of `eigen analyze` on the two pilot exports (not of record: its
neutrality pair is a smoke pair of 1e4 particles x 13 batches,
`p2-smoke/`, and the record says `of_record: false`) gives

| Check | Value |
| --- | --- |
| R2 neutrality | k, beta_eff, Lambda_eff differ by 2.2e-16, 0, and 1.1e-16 relative; source banks bitwise equal |
| R3 beta (C2, pooled) | z = 1.22 against 2 |
| R4 Lambda (C2, pooled) | z = 0.84 against 2 |
| R4 refinement | Lambda(C2)/Lambda(C1) - 1 = 1.4e-3 against 1e-2 |
| R5 k (reported) | z = 0.13 |
| R6 prompt k (reported) | -2.5e-4, consistent |

(`checks/analyze_owner_d2/analysis/`). Two replicas give weak
statistics for R3 and R4, so these are a smoke test of the code path,
and the values of record are P3's.

### The E3 (d) decision after the results

The card's E3 (d) reads "no birth in a bin without salt (exactly 0)".
The implementer preregistered a stricter reading, exact 0 for every
production array, the track-length `nu_fission_tl` included. On the
pilot exports it failed: the track-length destination rows of the
bins without salt (the can bins, C2 `ir` 10 and C1 `ir` 5) are nonzero,
at most 1.3e-15 of the maximum of the array (seed 901: 5047 entries in
C2 and 795 in C1). The record gives the gap surface r = 70.485 cm,
which is also a mesh edge, as the cause; the mechanism was not
analyzed further. Births, born columns, and the collision-estimator
production rows are exactly 0. Under the card's literal text, E2 and E3
pass.

On 2026-10-15 the owner chose reading (B), "TL rows <= 1e-12 max",
and declined (A), the card's literal reading, and (C), keeping exact
zero:

- original rule: exact 0 for every production array;
- new rule: births, born columns, and collision-estimator production
  rows exactly 0, and the track-length destination rows of bins
  without salt at most 1e-12 of the maximum of the array (the limit
  `MSRE_TL_OUTSIDE_RTOL`);
- result: at most 1.29e-15 (seed 901, C2; the largest of both
  seeds and meshes, `checks/e3_owner_d/summary.json`), a factor of
  about 780 below the limit;
- the pilot exports stay of record and are not rerun.

The refusal test with those rows set to 1e-9 of the maximum (E5, case
D6) exits 2, so the new limit still refuses entries far above roundoff.

### Named builds and sites (P3a)

P3a (master `191c925`, merged from `msre-p3a`: `3ec3132`, `7be43c3`, and
`7f893c4`) lets the
tool and the readers work with a second build and a second site. P3
runs the production campaign on a cluster worker, not on tnas (owner,
2026-10-18), and the tool of P2 knew only the one build of record on
tnas. The P2 records do not change: the P2 pilot exports check
identically, and a re-export of the pilot statepoints gives the same 77
arrays bitwise (the implementer's check on the branch; the manifests
differ in `build_name`, `code_snapshot_at_export`, `generation_date`,
`identities`, and `tool`; `identities` differs because the P2 record
predates the reading of E3 (d) that P3a applies).

**Named builds.** `--build` on `eigen generate` selects one of two
builds. The spec records its `build_name`, the three build values
(`expected_build`), and the `build_record`.

| `--build` | Build | Build record | `readers.TFM_MSRE_BUILDS` entry |
| --- | --- | --- | --- |
| `p7b2` (default) | the P7b2 build of record (`openmc-p7b/`) | `8356a9ce…`, from `--build-record` | executable `fedd2d93…`, library `5bf20918…`, printed commit `407ddfefc…` |
| `necluster` | the cluster worker build of the same source commit (TASK-20261013-04 P2) | none: the spec's `build_record` is null, and `--build-record` beside it is refused | executable `290fa04a…`, library `1fa00279…`, printed commit `407ddfefc…` |

Both builds print the same commit, so the executable and library
hashes tell them apart. The cluster values in
`readers.TFM_MSRE_BUILDS` are a copy of `NECLUSTER_BUILD` in
`tools/tfm_c.py`, which the package cannot import; a test asserts that
the two agree. `readers.TFM_MSRE_BUILD` and
`TFM_MSRE_BUILD_RECORD_SHA256` keep their values (the `p7b2` entry).
The budgets of record depend on the build (owner, 2026-10-18): `pilot`
only with `p7b2`, and `production` and `neutrality` only with
`necluster`. An override of particles, batches, or inactive is never
of record.

**Validator.** `validate` selects the entry by the manifest's
`build_name` (absent: `p7b2`, which covers the P2 exports) and refuses
an unknown name. It requires the run binary, the spec's expected
build, and the `run_info.json` binary to equal that entry, and the
eigen run record's `prerun_check.build_of_record` to carry the same
name and expected values. For `p7b2` every earlier check stands. For
`necluster` the manifest's `build_record` must be present and null. A
replica set of MSRE exports must be of one build. A gate record
selects by its `build.name` (absent: `p7b2`). A `necluster` record has
no build-record check, and its summary entry `XB1_k_vs_I5` must be
true in addition to the entries every record needs.

**Binding a cluster kernel.** The `necluster` rows above have a null
`build_record`. The check command line `python -m msrnoise.tfm` binds a
fixed-source CE kernel with that null to the exports only with the
cluster path of the `provenance_chain` check and the pinned redacted
cluster build record (`--cluster-build-record`, TASK-20261121-03 P4t;
`docs/TRIGA_OPENMC_TFM.md`, "Cluster kernels in the binding check
(P4t)"). The MSRE `necluster` validator and
`readers.TFM_MSRE_BUILDS['necluster']` are unchanged.

**Sites.** `eigen run --site tnas|necluster` is required (no default).
Both sites check the three build values of the spec's named build, 12
threads, and the cross sections `2789cb61…` before the start. The
record keeps `prerun_check.build_of_record` as {`name`, `expected`,
`equal`}. The cap (`--cap-s`, `--prior-wall-s`,
`--project-from`) has the arithmetic of P2; its rule text names the
site's worker time.

- `--site tnas` runs the P2 preflight unchanged and records `site:
  tnas`.
- `--site necluster` needs `--worker-index K` (the label is
  `necluster worker K`) and `--env-record PATH`, the environment probe
  of the worker measured in this attempt
  (`scripts/necluster_env_probe.py`), which the run records by path
  and sha256. The probe's `host` must be the host that runs the
  command, so another worker's record is refused.
  `--site-config-sha256` records the site digest of the worker list the
  label indexes (`scripts/necluster_site.py --show`, `site_digest`);
  records before the TASK-20261119-01 P2 merge carry the sha256 of
  `necluster.json`.
- The cluster preflight passes when one poll finds a 1-minute load of
  at most 32.0, no process whose name contains `openmc`, and the CPU
  model `AMD EPYC 7543P 32-Core Processor`, the model recorded for
  the cluster build's environment. The boundary is inclusive: 32.0
  passes and 32.01 is refused. It polls every 15 s for up to
  `--preflight-wait-s` (default 300 s); another CPU model is refused
  at once, since waiting cannot change it. A refusal is written as
  `refused-<UTC>.json` and the command exits 3. The rule is the
  owner's of 2026-10-18: a worker takes a job only when its
  environment probe matches and its load is at most 32.

**Runtime libraries.** On both sites the run record lists every shared
library that `ldd` resolves for the executable (`runtime_libraries`):
name, path, resolved path, and sha256, in the order of `ldd`. The
dynamic loader's absolute-path line counts as a library; an entry
without a path (`linux-vdso`) is listed separately, and a library that
`ldd` reports as not found refuses the run (exit 2).

**Same-host R2.** The neutrality check R2 compares a run with full
tallies against a run with the IFP tallies only. On the cluster build,
two runs on different workers could differ in libraries or kernel as
well as in tallies, so R2 now also requires that both runs were on one
host and list equal `runtime_libraries`, and records
`R2_neutrality.same_host`. For `necluster` runs, which record no host
name (below), one host means equal worker labels, the same environment
record (equal sha256), and, in each run, the run-time check that the
record was measured on that run's host. For `tnas` runs and pre-P3a
run records it means equal non-empty `host.hostname`. A pre-P3a run
record has no `runtime_libraries`, so R2 on the P2 smoke pair now
fails by `same_host`; its values are unchanged (k differs by 2.22e-16
relative, beta by 0, Lambda by 1.1e-16, and the banks are equal; the
implementer's re-analysis, not of record). `eigen analyze` refuses
replicas and neutrality runs that do not share one `build_name` and one
set of three values (exit 2), and the gate record's `build` gains
`name`.

**XB1 and XB2.** With `--baseline-record`, `eigen analyze` compares the
replica means of the P3 runs with the P1 baseline I5 (P7b2 build, tnas;
`p1-r1/baseline/baseline_record.json`: `k_combined` 0.9913614715359389,
sd 1.5363387544864015e-4). Both quantities were defined in the P3
addendum of 2026-10-18, before any P3 run.

- XB1 (required true in a necluster record):
  z = |kbar - k_I5| / sqrt(se^2 + sd_I5^2), where se is the replica
  standard deviation (ddof 1) over sqrt(R) and sd_I5 the I5
  `k_combined` standard deviation. XB1 is true when z <= 3. A reading
  of z <= 2 is consistent; 2 < z <= 3 is recorded with a cause
  hypothesis (statistics, with R - 1 degrees of freedom in se, or the
  build); z > 3 is false and a stop for the owner, not a rerun with
  other seeds. With fewer than two replicas XB1 is not evaluated, and
  `of_record` requires it evaluated. It enters `gate_summary` as
  `XB1_k_vs_I5`.
- XB2 (reported only): the same z for the IFP beta_eff against I5
  `beta_eff` (first-order sd 6.04176394388175e-05), for the IFP
  Lambda_eff against I5 `lambda_eff_s` (first-order sd
  2.001956689895062e-07), for k against the P0 DT2 value on c2 (X6,
  0.9907012 +- 0.0002877), and for k against each P2 pilot replica
  (seed 901: 0.9911181457947581 +- 0.0008117434119322022; seed 902:
  0.9915533118340613 +- 0.0006423650122906328).

R6 (reported) records both sides' builds and sites.

**No host name, account name, or home path in necluster records.** The
owner ruled on 2026-10-18 that a `--site necluster` record names the
worker only by its label. Two commits after the first implement it,
each after a leak scan of a copied smoke run found more:

1. (`7be43c3`) While the `run` command executes, `platform.node()`
   returns the site label, so every host field (the run record's
   `host.hostname`, the pre-run check's host, the `run_info.json` host,
   the cluster preflight polls) holds the label. The tools of record
   (`tools/tfm_b.py`, `tools/tfm_c.py`) read `platform.node()` for
   those fields and stay unchanged. The OpenMC log can still carry the
   host's own name in messages of the MPI runtime (PMIx). The tool
   waits until the log has been quiet for 2 s (at most 30 s), replaces
   the name by the label wherever no letter or digit touches it, and
   rewrites the log by an atomic rename. The host is identified by the
   label, the site-configuration hash, and the environment record's
   sha256.
2. (`7f893c4`) The process account's home path and account name are
   written as `~` in the run record, the OpenMC log, `run_info.json`,
   the export manifest, and the analyze outputs. The name is matched
   case-insensitively, only when it has at least 3 characters and no
   letter or digit touches it, so a repository URL that contains it
   loses it too. The check CLI scrubs its stderr lines for a necluster
   subject by the same rule, and the loader expands `~` when it resolves
   a recorded path on the machine that wrote it. A path the scrub
   changed resolves again on its own machine only when the change was
   the home prefix, written as `~`; an account name replaced anywhere
   else leaves it unresolvable, which is why cluster run directories
   stay under `~/gw/`. A run directory outside
   `$HOME` whose path holds the account name (e.g. `/tmp/<account>/`)
   is recorded unresolvable, and its export check warns
   `provenance_chain` (it fails closed: a warning, no leak). The export
   records the resolved run directory, so under a symlinked `$HOME` the
   real home path is recorded: unresolvable as above if it holds the
   account name, and otherwise unscrubbed. Cluster runs therefore need
   `realpath "$HOME"` equal to `$HOME` on the worker. The MPI runtime is not
   reconfigured: the scrub is the only measure.

The scrub also covers what the commands print, and the CLI decides by
its arguments (REV-dce6412-02):

1. The `tfm_msre refused:` and `tfm_msre failed:` lines of a necluster
   command (`--site` or `--build` necluster, or an export directory or
   neutrality run directory that names it) are scrubbed by the same
   rule; for `eigen run --site necluster` the host's own name also
   becomes the label (`necluster worker <index>`). Other commands print
   unchanged.
2. The check CLI decides from its arguments, read apart from opening
   them, so a refused subject counts too: an artifact or the
   `--fixed-source` kernel whose manifest has `run_site` or
   `build_name` necluster, or a `--gate-record` whose manifest names
   `build.name` necluster.
3. A necluster subject is one whose `run_site` or `build_name` is
   necluster (6e742ad); a manifest with `run_site` removed but
   `build_name` necluster counts.
4. Limit: an argument whose manifest is not a readable JSON object
   names no site, so its lines print unscrubbed.

`tnas` records and pre-P3a records are unchanged. The first scan found
the host name in three text files of the first smoke attempt; the
scan of the third found account names, home paths, and repository
URLs; the fourth found none of these. A document that describes a
necluster run names the worker index only.

**Smoke run on a worker (development runs, not of record).** P3a ran
the neutrality budget (2e4 x 20, 10 inactive; seed 999) with
`--build necluster` on one worker: the full-tally run and the IFP run
in sequence, the export of the full run on the worker, and `python -m
msrnoise.tfm` on that export there and, after the copy back, on owl.
Four attempts were made; the values below are those of the fourth,
after both fixes (the implementer's `PROGRESS.md` under
`00runs/tmp/TASK-20261012-04/P3a/implementer/1/`; the copies are
`00runs/msre-p3a-smoke-r2-{runs,meta,exports}`).

| Quantity | Value |
| --- | --- |
| R2, source banks | bytes equal (20000 sites) |
| R2, k and Lambda_eff | 3.77e-14 and 3.73e-14 relative, against 1e-12 |
| R2, beta_eff | 0 |
| R2, `same_host` | true (20 libraries listed per run) |
| rate, inactive batches | 21114 /s |
| rate, active batches | 3081 /s |
| P_rep, one production replica | 0.967 h |
| T_proj, the two smoke runs plus 5 P_rep | 4.87 h |
| wall time | 88.4 s (full) and 33.9 s (IFP) |
| peak child RSS | 1.17e9 B |
| data files equal to I5's (DX1) | 80 of 80 |
| `python -m msrnoise.tfm` on the export | exit 0 on the worker and on owl; the only warning is `provenance_chain` (the chain files are missing on owl, so the chain is not verified there) |

P_rep is `1e5 x 50 / r_inactive + 1e5 x 100 / r_active`, the cost of
one production replica of 1e5 particles with 50 inactive and 100
active batches. Several points qualify these values:

1. The R2 differences vary from run to run: the attempt before this
   one gave 1.22e-14 for k and 1.21e-14 for Lambda_eff, and the range
   over the attempts is 1.2e-14 to 3.8e-14. The P2 smoke pair on tnas
   gave 2.2e-16. The cause of the larger and varying cluster values
   was not analyzed. The largest is a factor of about 27 below the
   limit.
2. The rates come from a run of 2e4 particles per batch; P3's own runs
   measure the production rates.
3. The state points stay on the cluster, so the copy back leaves out
   three files over its size cap, and a checksum list verifies 46 of
   49 files on owl.

The first attempts' cluster copies and the first copy on owl were
deleted after attempt 4 passed the leak scan (owner, 2026-10-18), so
the records of the fourth attempt are the only smoke records.

### Limits

1. The two-seed pilot checks the tool and the readers, not the physics:
   its parameters have two replicas, and R2 used a smoke pair. P3 runs
   the production campaign.
2. The validator accepts the two named builds and the one library
   (since P3a, "Named builds and sites (P3a)"; before, the one build
   of record); another build is refused, not compared.
3. The track-length rows of bins without salt are not exactly 0 on the
   pilot, only at most 1.3e-15 of the maximum (the decision above).
4. The checks read the export's own volume vectors: the bin volumes
   against the edges, and the salt volumes only against the bin
   volumes and the fueled mask. They do not recompute the salt volumes
   from the deck.
5. The pilot records name the base versions of `tools/tfm_c.py` and
   `tools/tfm_provenance.py`, as the P1 records do ("Records", above).

### Records

All under `00runs/tfm_msre/2026-10-15/p2-r1/` (gitignored), with sha256
prefixes:

| Record | sha256 |
| --- | --- |
| `eig_seed901/msre_eigen_run.json` | `34637170…` |
| `eig_seed902/msre_eigen_run.json` | `656b8fe8…` |
| `exports/seed901/manifest.json` | `062a0b61…` |
| `exports/seed902/manifest.json` | `c52682fe…` |
| `exports/seed901/tfm_msre_matrices.npz` | `342f95ff…` |
| `exports/seed902/tfm_msre_matrices.npz` | `a30497c5…` |
| `checks/e2_owner_d/check_record.json` | `152e14f7…` |
| `checks/e2_h5_owner_d/check_record.json` | `201e960f…` |
| `checks/e3_owner_d/summary.json` | `45ea287c…` |
| `checks/analyze_owner_d2/manifest.json` (trial, not of record) | `033f2932…` |
| `evidence/e5_mutants_owner_d.json` | `4e5c66b4…` |
| `evidence/e7_e8.json` | `b7a182e4…` |

## Runs of record (P3)

*Deck c2; superseded by c3 for results of record (P12). The values
below stay as they were; the c3 records are in "Deck c3 and the
records of record (P12)" at the end of this note.*

Phase P3 of card TASK-20261012-04 ran the P2 tool (`tools/tfm_msre.py`,
the P3a landing, master `f76e7c5`) on the necluster build of record
(`--build necluster`, `--site necluster`; section "Named builds and sites
(P3a)"). No tool or product code changed. The records are under
`00runs/tfm_msre/2026-10-20/p3-r1/` (`generated/`, `gate_record/`,
`logs/`); the run tree and its `SHA256SUMS` stay on the cluster, and the
exports and the pair came back to `00runs/msre-p3-r1-*`. Workers are named
by index only. The printed commit of every run is `407ddfefce…`, the
source commit of the P7b2 build (the runs used the cluster build of record,
compiled on a worker from that commit; the tnas builds of I5 and I6 print
the same commit, and their executable and library hashes differ, which is
why XB1 and R6 are cross-build comparisons).

Owner decision, 2026-10-18 (site). Asked where the two long OpenMC phases
(MSRE P3 and WP2 P3) run, the owner chose "Both on necluster". Declined:
"tnas, MSRE P3 then WP2 P3 (Recommended)", "MSRE P3 on necluster" (WP2 P3
on tnas), and "Hold both for now". The earlier plan put MSRE P3 on tnas.

One procedural deviation from the card's section 4.1: the cluster checkout
was at `93a4f17`, without the P3a tool, because no sync-in of `f76e7c5` had
been made. The runs therefore used a `git archive f76e7c5` snapshot
(`tree/`, run with `PYTHONPATH=tree/src`) and not the clone made for the runs,
which kept only the job marker. The snapshot's 369 files equal `git archive
f76e7c5` in `SHA256SUMS`, and the tool's `tool_sha256_at_import` is that of
the `f76e7c5` blob (`5d36ae21…`).

The P3a limit that `realpath "$HOME"` equals `$HOME` on the worker (section
"Named builds and sites (P3a)") held: the run log's step `realpath_home`
records `equal` for workers 0, 1, 3, 4 and 5 and for the login host
(2026-10-20T19:46:27Z, after all five replicas had launched), and for
worker 2 at 20:41:04Z. All 424 `/gw/` paths in the synced records
start with `~/gw/` and hold no other tilde (own scan of the synced
records), and the cluster E2 verified the chain, so the scrubbed paths
resolved there.

### What ran

1. **Neutrality pair** (seed 1, 20000 particles, 20 batches of which 10
   inactive): (a) with the full P2 tally set and (b) with the IFP tallies
   only, sequentially on worker 0 (17:48:36Z to 17:50:49Z on 2026-10-20),
   with the same 20 runtime libraries. Wall times W(a) 86.24 s and
   W(b) 34.63 s.
2. **Five replicas** (seeds 1 to 5, 100000 particles, 50 inactive and 100
   active batches, both meshes C1 and C2), each exported and checked (E2
   to E4) on its worker right after the run: seeds 1 and 4 on worker 1, seed
   2 on worker 3, seed 3 on worker 4, seed 5 on worker 5. Seeds 1 and 4
   ran one after the other, and seeds 2 and 5 did not overlap (worker 3
   was released at 19:05:20Z, worker 5 taken at 19:05:23Z); at most three
   MSRE workers ran at once. The replica-set E2 (with
   `--compare-h5`) ran on worker 2.
3. **Analysis on owl** (`eigen analyze`, 12 threads, 21.7 s): the record
   `msre_gates_v1` (`gate_record/manifest.json`, `d677a5d5…`, `build_name`
   necluster, `of_record` true).

Replica wall times, peak resident memory 1.33e9 to 1.34e9 B each:

| seed | worker | W [s] | W / P_rep | note |
|---|---|---|---|---|
| 1 | 1 | 3173.4 | 0.945 | |
| 2 | 3 | 3342.9 | 0.996 | |
| 3 | 4 | 5107.8 | 1.52 | load about 42 from other users' jobs |
| 4 | 1 | 3285.3 | 0.978 | |
| 5 | 5 | 5474.2 | 1.63 | load about 42 from other users' jobs |

Source: `wall_time_s` of `00runs/msre-p3-r1-runs/seed*/run_info.json`
and of `00runs/msre-p3-r1-pair/{a,b}/run_info.json`, bound by `SHA256SUMS`.

### Criteria

Values from `gate_record/analysis/gates.json`; statistics are replica
means over 5 seeds, `se = sd (ddof 1)/sqrt(5)`.

| criterion | value | limit | reading |
|---|---|---|---|
| R1 exports | 5 exports; worker E2: 0 refusals, 0 warnings, chain verified; E3 at most 9.1e-15 (seed 4, check b); E4 round trip 0 | E2 to E4 pass | pass |
| R1 sha256 list | 613 files of `tree/`, `meta/`, `runs/`, `pair/`, and `exports/` (not `hostenv/`, `tmp/`, the unused clone, or the list itself), `sha256sum -c` exit 0 on the cluster; on owl 579 verified, 0 mismatches, 23 `__pycache__` files not compared, 11 not synced back (the 10 SB4 files and the snapshot tar, which `git archive f76e7c5` regenerates bitwise) | verifies | pass |
| R2 neutrality | banks bitwise equal (20000 sites); k_combined 3.40e-14, beta_eff 0.0, Lambda_eff 3.44e-14 relative | 1e-12 | pass |
| R3 beta (C2 pooled) | z = 0.405 (C1 reported: 0.409) | z <= 2 | pass |
| R4 Lambda (C2 pooled) | z = 0.682 | z <= 2 | pass |
| R4 refinement | 0.143 % | 1 % | pass |
| R5 k | z = 0.573 (signed -0.573); `k/sum M - 1` at most 2.2e-16 | reported | reported |
| R6 prompt k | difference -8.05e-4 against bound 9.96e-4 | `max(3 sd_comb, 3e-4)` | consistent |
| R7 | family beta, importance ratio (C2 1.0566 +- 0.0050 se), column statistics, births per fueled bin | reported | in `gates.json` |
| R8 record `msre_gates_v1` | `validate.load_gate_record` on the manifest: 0 refusals, 0 warnings | accepted | pass |

The list leaves out `hostenv/` (13 files: the E1 record copy, six raw
env records, six empty `probe.err`), `tmp/launchtest/out` (3 bytes), the
unused clone (5704 files, at `93a4f17`), and itself. The raw env
records are bound indirectly: the listed `meta/env/*.sha256` and every
listed run record carry their sha256 (6 of 6 verified on the cluster, in
`.collab/reviews/2026-10-20-msre-p3-cluster-claude__claude-opus-5-5-r1.md`).
The cluster-side checks of the card's addendum 4.1 ran on worker 2 on
2026-10-21 UTC (00:03:54Z to 00:13:38Z): 613 of 613 verify, DX1 80 of 80, and a cluster E2 equals the
record except paths, wall time, and RSS.

Several features are noteworthy:

1. R2 holds at 3.4e-14, four orders of magnitude inside the limit, with the
   banks bitwise equal: the extra tallies do not change the transport.
2. The R1 rerun of E2 on owl reads the chain files (`run_info`, the spec, and
   the run record) as "missing (chain not verified)" and nothing else differs, as
   the card anticipated; the chain was verified on the cluster.
3. R6 compares the TFM's k_p (mean 0.98383, se 2.49e-4) on the cluster build
   with I6 (0.98464, sd 2.20e-4) on the tnas build.

### Cross-build checks (XB1, XB2)

**XB1.** k_combined of the five replicas against I5:
`z = |kbar - k_I5| / sqrt(se_P3^2 + sd_I5^2)` with kbar 0.990830,
se_P3 1.93e-4, k_I5 0.991361, sd_I5 1.54e-4, so z = 2.152. The rule set
before the run reads z <= 2 consistent, 2 < z <= 3 recorded with a cause
hypothesis, z > 3 a stop. The record reads "recorded (2 < z <= 3)",
`pass` true, with the hypotheses preregistered: statistics (four degrees of
freedom in se_P3, correlation between cycles in sd_I5) and the build. No
other cause was tested; no seed was rerun.

**XB2 (values only).** Beta_eff against I5: z = 0.306. Lambda_eff against
I5: z = 0.209. k against P0 DT2 on deck c2 (X6): z = 0.373; against the P2
pilot replicas 901 and 902: z = 0.345 and 1.078 (`gates.json`,
`XB2_reported`).

### The cap (CG1 to CG4)

W denotes the OpenMC wall time of `run_info.json`.

1. **CG1** (after the pair). Rates of run (a), read from its log:
   r_in 20729.3 /s and r_act 3208.45 /s, so P_rep = 3357.97 s (0.933 h) and
   T_proj = 16910.7 s (4.70 h), within the 57600 s (16 h) limit: proceed.
   The planning projection for an idle worker was 4.7 h (card, section 4.5).
2. **CG2** (before each replica). C = 21138.4 s (5.87 h) (1.25 T_proj);
   every replica passed the cap check (`cap_gate`, CG2) (for example seed 1: prior 120.9 s plus
   projected 3358.0 s within C).
3. **CG3** (reported). W_tot = 20504.4 s (5.70 h), within C. Seeds 3 and 5
   ran 1.52 and 1.63 times their projections at a worker load of about 42
   from other users' jobs; the load was not a stop (SH6).
4. **CG4** (calendar). Run (a) started 2026-10-20T17:48:36Z, within the first
   window; the fifth replica ended at 20:40:41Z, 2 h 52 min later.

Source: `00runs/msre-p3-r1-meta/checks/cg1.json`, the `cap_gate` of the
run records and the `run_info.json` files above; the record `msre_gates_v1`
names the builds.

### Decisions of the owner, 2026-10-20

Neither changes a criterion; both are operating decisions recorded here
because the original plan stated otherwise.

1. **Sync-back size (SB2).** The card's SB2 was `exports/` with
   `--max-size 64m`, planned from the P2 pilot's 56.8 MB (npz) and 58.1 MB
   (h5). The production exports are larger: 75.28 MB (npz) and 76.64 MB
   (h5), since the arrays compress less. The first sync-back at 64m brought
   only the five manifests. The 96m copy (1.25 times the largest
   file, rounded) into the fresh directory `00runs/msre-p3-r1-exports-full/`
   was made, and the analysis run on it, before the owner accepted it; it
   was reported as a deviation from SB2, and the owner then accepted it
   ("Accept 96 MB, exports-full (Recommended)"; declined: keep 64 MB with
   the exports read on the cluster). The partial copy stays. The analysis
   reads the full copy (the `exports` entries of `analysis.json`). The
   other sync-backs kept their caps. A scan of the files before copying
   found no host, account, home path, or tilde in a path.
2. **Runtime libraries (E1).** E1 is the environment record of the
   TASK-20261013-04 P1 review. The reading set earlier on 2026-10-20 was
   that only the first lines of `gcc` and `cc` may differ, by
   `Red Hat 11.5.0-15` to `11.5.0-16`. An update of the workers' system at
   06:36 on that day also moved glibc (2.34-285 to 2.34-288: libc, libm, and
   ld-linux) and libstdc++, libgomp, and libgcc_s (11.5.0-15 to -16)
   relative to the P3a record PA9 (worker 1, 2026-10-18). The owner
   accepted the whole update (glibc 2.34-288 and gcc and libstdc++
   11.5.0-16) as matching E1 ("Accept the whole update (Recommended)";
   declined: accept for these runs only, and refuse and rerun later).
   Every worker used (0, 1, 3, 4, 5, and 2 for
   the replica-set check) has the same 20 runtime libraries (digest
   `d06542c5…`), and the tool's own checks (PA3) refused nothing: they pin
   the executable, the library, and the printed commit, which did not change.
   Extra kernel CPU flags (`user_shstk`, `xtopology` on workers 0 to 3) are
   allowed by the 2026-10-18 reading.

### Not of record

The scheduler started twice (its first start misread the workers' records
through a stale network-file lookup and released their leases before any
job; a launch command blocked the session until its job ended and was
fixed). No job was affected. The record's `repo_dirty` is true
because the code snapshot lay under the main checkout's `00runs/`; the
code is identified by the `tfm_msre.py` sha256 `5d36ae21…`. The same
snapshot's tool is the one the P3a landing tested.

## Flow on the eigenvalue exports (P6)

*Deck c2; superseded by c3 for results of record (P12). The values
below stay as they were; the c3 records are in "Deck c3 and the
records of record (P12)" at the end of this note.*

Phase P6 (commit `6be94b0`, branch `msre-p6`; merged at `d8bbb28`) lets a
`run_tfm` exports case on the C2 or C1 exports carry the flow of the
fuel salt: the case key `operator.flow` of `docs/reference/tfm.md`, "Flowing fuel
(`operator.flow`, card TASK-20261012-04 P6)". This section records
what that means for the MSRE data; the keys, the loader rules, and the
values are in the README and in `docs/VERIFICATION.md`, "V9 in the case
workflow (TASK-20261012-04 P6)".

1. The network is built on the mesh of the export from the P1 volume
   record, pinned by the sha256 of `volume_record.json`. The salt volume
   of a bin is `V_salt_eq = V_11 + phi_32 V_32` (owner, 2026-10-14,
   "Count it from P6 on", declined "Material 11 only"), so the basket's
   salt joins the fueled flow volume; the volume record holds both
   volumes. A bin is fueled when `V_salt_eq` exceeds 1e-9 of its
   geometric volume, the threshold of `readers.TFM_MSRE_FUELED_TAU`, and
   only fueled bins carry salt. A region bin below it is refused at run
   time. The record's `volumes.npz`, its mesh edges, and its bin count
   are checked against the pin and against every replica's manifest.
2. The default network of `kind: msre` is N0 (well-mixed
   heads) or, with `heads: plug_compartment`, N1. Its core transit time
   is given directly, or as a volumetric flow rate with
   `tau_core = V_core / Q`.
3. The V6 identity checks run on the static operator of the same
   columns, so they equal those of the flow-free case; the flowing
   operator adds its own residue and additivity checks.
4. Delayed-born columns remain the eigenvalue run's. W3 of the P6 plan
   (a delayed-column kernel set from uniform-in-fuel fixed-source runs
   replacing them) was moved to P7 by the owner on 2026-10-18; the
   build match of that binding is to compare the named builds of the
   bound sets (`readers.TFM_MSRE_BUILDS`, on master since `191c925`), not the single build of
   record.

Not run: P4's static MSRE cases ("Static-fuel kernels (P4)") ran
after P6 was written, on the P3 production exports ("Runs of record
(P3)"). P6's demonstration is on the P2 pilot
(seeds 901 and 902, two replicas): a circulation reactivity loss of
241.36 and 239.05 pcm on C2 with N0 at `tau_core` 8.4 s and
`tau_circuit` 25.2 s (development record, not of record;
`docs/VERIFICATION.md`). Those two times were set for the demonstration; no
measurement of the deck is claimed. No flowing MSRE case ships, and no
flowing kernel of record exists before P8.

## Static-fuel kernels (P4)

*Deck c2; superseded by c3 for results of record (P12). The values
below stay as they were; the c3 records are in "Deck c3 and the
records of record (P12)" at the end of this note.*

Phase P4 (commits `2408112` and `65d238b`, branch `msre-p4`; merged into
master at `5a91d82`)
runs the TFM kernel `K[omega, detector, mode]` of the MSRE static
operator on the P3 exports of record (five replicas, seeds 1-5,
`00runs/msre-p3-r1-exports-full/seed*/`), through the unchanged
`run_tfm` exports workflow. The fuel is static: no flow, no
delayed-column replacement. The cases are a workflow verification of
the operator on the MSRE data and make no claim about flowing fuel.

### The cases

`configs/tfm/msre_c2_C2.yaml` (primary mesh C2) and
`configs/tfm/msre_c2_C1.yaml` (mesh C1) share the register
`configs/tfm/registers/msre_c2.yaml`, pinned by sha256 in both. The names
follow the 2026-10-13 addendum of the card (they replace the planned
`msre_c0_*`). Both cases are local only (the exports are under the
gitignored `00runs/`) and are not in CI. Content of the C2 case:

1. Primary: pooled grouping, critical normalization, kernel policy
   `two_moment`, `delayed_kernel: element`, pooled shapes. Variants:
   `exponential` and `gamma` (own shapes), `two_moment_own` (the primary
   with own shapes; owner decision B3 below), `family` and `blind`
   groupings. No absorption modes (TRIGA OD-2).
2. Regions on the C2 bins: core (radial bins 0-10, layers 4-23, so
   the salt-free can column, bin 10, belongs to it), downcomer, lower head, upper
   head, and the core's lower and upper halves (layers 4-13 and 14-23).
   The four regions partition the 336 bins. C1 uses the same regions on
   its 98 bins (the halves nest exactly in C2's).
3. Modes: uniform nu, nu per region, and src; detectors births,
   production and production per region. 61 log-spaced frequencies from
   1e-2 to 1e4 rad/s.
4. Reporting as the TRIGA R1 case: PK with own and IFP parameters,
   systematics (kernel form, grouping, shape source), the cross mesh C1
   with the claim rule (2e-2 gain, 2e-2 rad phase), spatial products and
   a pinned register that must register every candidate. The C1 case
   carries the same content on its own mesh, without the cross mesh.

The identity checks use the TRIGA R1 thresholds
(`configs/tfm/triga_p3_R1.yaml`): parameters 1e-10 against the P3 gate
record (`00runs/tfm_msre/2026-10-20/p3-r1/gate_record/manifest.json`), k
and `k/sum M - 1` 1e-12, residue delay 1e-12 and flight 1e-10 (h = 1e-8
rad/s), Lambda conventions 1e-4, TFM against own PK 2e-3 for omega <= 10
rad/s, additivity 1e-13, backward error 1e-12, and no unregistered
candidate.

### Regional additivity totals (owner decision B2)

The card's additivity check reads "nu = the four region modes, and core =
lower half + upper half". The loader refused the second partition (a
total with a region, `core = lower + upper`), and the run-time check
required every partition to cover the whole mesh. The owner decided on
2026-10-20, before any run: "Allow regional totals (Recommended)";
declined: a second whole-mesh partition (core_lower + core_upper +
downcomer + both heads against the uniform nu), which would divide by
|K_nu| instead of |K_core|. Original: the loader refuses a total with a
region. New rule: a total may be a regional mode if the regions of its
parts partition its region exactly (`config.py`, `tfm_exports.py`
`_check_partition`); the uniform total keeps the whole-mesh check. The
gate's definition text names the regional form only when a regional
total is present, so the TRIGA manifests keep their text.

### Applicability label (D9)

`workflows/tfm_exports.applicability(datasets)` sets the label of the
static records by the replicas' producer: every replica a TFM-MSRE
export (`readers.CYL_PRODUCERS`) gives
`msr_static_fuel_workflow_verification`; none gives
`solid_fuel_workflow_verification`; a mixed set is refused. The label
reaches the npz, the manifest, `reporting` and every operator record
(`run_tfm.py` sets the first two). A flowing evaluation keeps
`msr_flowing_fuel_model`. The TRIGA outputs keep `solid_fuel...`.

### Runs of record

Host owl, 12 threads, native kernel, a clean tree at the commit named.

1. **p4-r1** (`00runs/tfm_msre/2026-10-21/p4-r1/{C2,C1}`, at `2408112`):
   C2 passes S1-S3. C1 failed S4 only at the register: every V6 gate
   passed, but 8 `C1:pk_ifp` candidates (births and production, nu and
   src, in the bands 1e2..1e3 and 1e3..1e4) were not registered. The
   largest relative differences are 0.396-0.407 % in the first band and
   2.94-3.09 % in the second. The preregistered
   `C2-lambda-vs-ifp` matched C2 only. The phase stopped for the owner.
2. **Owner decision, 2026-10-21 (after the results): "Add a C1 entry,
   rerun C1 (Recommended)"**; declined: widen the pattern to `*:pk_ifp`,
   and record S4 as failed. Original: the register of `2408112` (sha256
   `4e6b1ac5...`, four-entry list of the card plus the scalar sibling).
   New: `C1-lambda-vs-ifp` and its scalar half `C1-lambda-vs-ifp-scalar`,
   mirroring the C2 entries on mesh C1, with the same cause hypothesis.
   The entry was added after seeing the candidates; it is a post-results
   refinement, not a preregistered one (register sha256 `72f1e547...`).
3. **p4-r2** (`00runs/tfm_msre/2026-10-21/p4-r2/{C2,C1}`, at `65d238b`)
   is the run of record. C2 reproduces p4-r1/C2 bitwise in 65 of 66
   arrays (only `case_sha256` differs, because the case pins the
   register), with every gate value and the register reading unchanged.
   C1 passes S4. p4-r1 is history. Hashes: `logs/sha256.txt`.

The values below are from the p4-r2 manifests.

| item | C2 value | C1 value | limit |
|---|---|---|---|
| backward error | 6.54e-13 | 1.17e-13 | 1e-12 |
| parameters (beta, Lambda_TFM) | 5.55e-15 | 4.44e-15 | 1e-10 |
| k | 5.33e-15 | 4.33e-15 | 1e-12 |
| `k/sum M - 1` | 5.55e-15 | 4.44e-15 | 1e-12 |
| residue delay | 1.83e-13 | 1.83e-13 | 1e-12 |
| residue flight | 4.44e-16 | 3.33e-16 | 1e-10 |
| Lambda conventions | 4.18e-9 | 4.32e-9 | 1e-4 |
| TFM against own PK, omega <= 10 | 5.07e-4 | 5.02e-4 | 2e-3 |
| additivity (worst) | 3.89e-14 | 8.40e-15 | 1e-13 |
| unregistered candidates | 0 of 20 | 0 of 20 | 0 |

Roundoff margins of the two thin checks, native and with
`OPENBLAS_CORETYPE=Haswell` (verifier reruns, review
`2026-10-21-msre-p4-claude__claude-opus-5-5-r1`; 12 threads, which
`run_tfm` pins):

| check | limit | C2 native | C2 Haswell | C1 native | C1 Haswell |
|---|---|---|---|---|---|
| additivity | 1e-13 | 3.89e-14 (2.6x) | 7.19e-14 (1.39x) | 8.40e-15 (11.9x) | 9.23e-15 (10.8x) |
| backward error | 1e-12 | 6.54e-13 (1.53x) | 6.43e-13 (1.56x) | 1.17e-13 (8.5x) | 1.36e-13 (7.4x) |

The TRIGA values these thresholds were set against leave about 74x and 10x (R1: `p8-r1/R1`).
The C2 values are roundoff of near-critical solves (worst points
0.01-0.03 rad/s, condition number of `I - K` about 4e3 at 0.01
rad/s), not cancellation (largest part over total at most 0.96). A
scale-aware threshold is a backlog item, not changed here.

The worst additivity is the exponential operator, seed 3, on the
regional total `nu_core` in C2, and the family operator, seed 3, on the
uniform `nu` in C1 (per-operator values in
`verification.gates.additivity`).

S1 to S5 read:

1. **S1** passes on C2: every value in the table is inside its limit.
2. **S2** passes on both cases in p4-r2: 20 candidates each, none
   unregistered. In C2, 12 `C2:pk_tfm_own` candidates are registered by
   `kernel-form` and 8 `C2:pk_ifp` (1e2..1e4 rad/s) by
   `C2-lambda-vs-ifp`; C1 has the same split with `C1-lambda-vs-ifp`. The
   entries `born-type-independence`, the two scalar siblings,
   `cross-mesh-C1`, and in each case the other mesh's pair are unused. `prompt-k` is not entered: P3 R6 read
   "consistent".
3. **S3** (reported): C1 against C2 is claimed at 61 of 61 frequencies
   (`[1e-2, 1e4]` rad/s), for the replica means and for every replica.
   The largest gain spread is 1.40e-3 (1e2..1e3 rad/s) and the largest
   phase spread 2.10e-3 rad (1e3..1e4 rad/s), against 2e-2 and 2e-2 rad.
4. **S4** passes: C1 meets every S1 check, with its own gate-record
   entries, after the register change above.
5. **S5** passes: the label of D9 is on the npz, the manifest,
   `reporting` and every operator record of both cases.

### Owner decision B3 and the TRIGA reruns

B3 (2026-10-20, before any run): the shape-source systematic needs an
own-shape `two_moment` variant, and the card's variant list had none
(exponential own, gamma own, family, blind). The owner chose "Add
two_moment_own (Recommended)"; declined: drop the shape-source
comparison. Original: four variants. New: five, with `two_moment_own`.

The TRIGA cases are unchanged. After the `tfm_exports.py` and `config.py`
changes, `triga_p3_A.yaml` (80 arrays) and `triga_p3_R1.yaml`
(94) were rerun, 12 threads, and compare bitwise with the P8b
runs of record `00runs/tfm_c/2026-10-11/p8-r1/{A,R1}`, every array
but `source_sha256` (79 and 93 arrays); the TRIGA labels are `solid_fuel...`. The shipped
case, noise, V5, V9 and review workflows, run on the base clone and the
tip, agree bitwise (259 npz arrays) except `source_sha256`. The
implementer's native suite had 20 failures, of which 6 are S021
live-record pins that fail identically on the base `2ee6378`, 12 are
harness tests failing identically on the base in the nested
environment, and 2 follow D9 by design. These are the implementer's
records, `00runs/tmp/TASK-20261012-04/P4/implementer/1/PROGRESS.md`;
the verifier reruns them.

### Limits

1. Static fuel only: the circulation, the delayed-column replacement and
   the flowing kernels are P6 to P8.
2. The register entries `C2-lambda-vs-ifp` and `C1-lambda-vs-ifp` are
   cause hypotheses (the Lambda_c difference between the TFM adjoint and
   the IFP weighting), not attributions, and the records do not support
   them. The verifier's decomposition of the replica means (review
   `2026-10-21-msre-p4-claude__claude-opus-5-5-r1`, REV-b5b218a-01;
   abs-max over the band, divided by max |PK_IFP|) splits the 16
   `pk_ifp` differences K - PK_IFP exactly into a kernel-form part
   K - PK_own and a parameter (Lambda, beta) part PK_own - PK_IFP:

   | mesh, band (rad/s) | K - PK_IFP | K - PK_own | PK_own - PK_IFP |
   |---|---|---|---|
   | C2, 1e2..1e3 | 0.377-0.390 % | 0.338-0.341 % | 0.058-0.059 % |
   | C2, 1e3..1e4 | 2.995-3.156 % | 2.996-3.156 % | 0.021-0.023 % |
   | C1, 1e2..1e3 | 0.396-0.407 % | 0.326-0.328 % | 0.127-0.131 % |
   | C1, 1e3..1e4 | 2.94-3.10 % | 2.90-3.06 % | 0.112-0.123 % |

   The discrepancy floor is 0.2 %. The parameter part lies below it in
   every candidate, and the kernel-form part alone exceeds it. It is
   the term that the `kernel-form` entry names for `pk_tfm_own`. The
   C1 Lambda_c difference is 0.12 % of the reference, under the floor,
   so the Lambda part alone cannot produce a candidate. Its z = -2.42
   lies beyond the 2-sigma criterion (the scalar's record has
   `pass: false`), which contradicts the entry's statement that C1
   does not differ within the replica statistics. The register stays as committed and pinned (rewording
   it is a post-results change for the owner, with both cases rerun).
   R = 10 replicas cannot separate a deterministic kernel-form term;
   the P10 binned kernels could.
3. Five replicas: the Hotelling bands are wide at the lowest frequencies.

## Delayed-born columns (P7)

*Deck c2; superseded by c3 for results of record (P12). The values
below stay as they were; the c3 records are in "Deck c3 and the
records of record (P12)" at the end of this note.*

Phase P7a of card TASK-20261012-04 (commit `c36161c`, master since `40eae69`;
the P7 addendum of 2026-10-22) adds the subcommand family
`tools/tfm_msre.py delayed-columns`. It produces the delayed-column
kernel that case key W3 of the P6 plan needs: the production per
delayed-born neutron in each fueled C2 bin, measured by fixed-source
runs whose t = 0 source is uniform in that bin's salt, instead of the
column the eigenvalue run supplies by dividing its tallies by its few
delayed-born births. P7a makes and checks the kernels. The key
`operator.delayed_columns` in the case workflow, and the operator values
with these columns (DC6b), are P7b (`aa9f779`); DC6b has its own
subsection below.
Records are under `00runs/tfm_msre/2026-10-22/p7a-r1/` and the
`00runs/msre-p7a-r1-*` and `00runs/msre-p7a-smoke-r1-*` directories.

### Subcommands

`delayed-columns banks|generate|run|export|merge|compare`
(`--help` on each; the usage text is in `docs/reference/msre_tfm_tools.md`, "Delayed-born
columns").

1. `banks` (a cluster worker): reads the five P3 final state points in
   place, read only, each after its sha256 equals the pin from the P3
   run record (a mismatch or a missing file exits 2; the files are
   never moved, rewritten, or deleted). It requires `source_present` 1,
   the birth-inheritance attribute 1, and 1e5 sites in each bank, and
   writes `bank_energies.npz` and `bank_energies.json` (last): energy,
   weight, and delayed group of the sites with `delayed_group >= 1`,
   per seed and pooled in seed order. Exit 1 when BK3 fails.
2. `generate` (owl): writes the run directory, with the deck c2
   geometry and materials as byte copies, and refuses a bank directory
   whose `bank_energies.json` has another sha256 than the one given.
3. `run` (a worker): as `eigen run`: the named build, cross sections,
   12 threads, runtime libraries, preflight, with the cap gate
   `--cap-s`, `--prior-wall-s`, `--project-from SMOKE`. Exit 3 when the
   preflight or the cap gate refuses.
4. `export`: npz and `manifest.json` (producer
   `('TFM-MSRE P7', 'ce delayed-column kernel', 1)`, label
   `tfm_msre_delayed_columns_v1`, registered in
   `readers.TFM_MSRE_DELAYED_COLUMNS`) and the checks DC1 to DC4.
5. `merge`: the DC3 rerun rule of the addendum (3.4). The failing
   bins of DC3 are rerun alone at equal strength with seed s + 10,
   100 batches of ceil(4 x 1e5 x |F| / 298) particles, where F is the
   failing set; the per-birth values of each run are kept, the C1 born
   bins are aggregated again, and the standard deviations are combined
   by root-sum-squares. With a nonempty F the standard deviation of
   the merged global nu-fission is not recomputed (owner ruling,
   2026-11-07): the npz holds NaN and the manifest holds
   `merge.nu_fission_global_std: null` beside a note. The global mean
   (the original with the F contribution replaced) and the checks DC1
   to DC4 are unchanged. With an empty F the original value is kept bit
   for bit. Why: before 2026-11-07 the merge added the rerun
   column variances to the original global variance, which does not
   match the replaced mean.
   Patching the variance (subtracting the original F columns and adding
   the merged ones) is not possible, because the columns are negatively
   correlated through the shared global tally; a root-sum-square is
   wrong for the same reason. The reader accepts that NaN, as a
   `values` warning, only for this key of the delayed-column export
   and only when the manifest records null
   (`readers.NAN_ALLOWED`, the `k_combined_std` allowance of the TFM-C
   exports). Not used in the runs of record (the failing set was
   empty).
6. `compare` (owl): DC6a.

Records name a cluster worker by its index only. The code ran from a
`git archive` of `c36161c` (sha256 `5da8daf6…`, recorded in every run
record).

### The source

1. One independent source per fueled C2 bin in material 11, and a
   second in material 32 in each of the 40 sample-basket bins: 298 + 40
   = 338 terms (the basket's salt counts, owner decision Q20 of
   2026-10-14, "Count it from P6 on"). A bin is fueled when
   `V_salt_eq > 1e-9 V_bin`, with `V_salt_eq = V_11 + phi_32 V_32`
   from the P1 volume record (`phi_32` = 0.1292957219416082).
2. Space: `CylindricalIndependent` on the bin's edges (the doubles of
   `c2_edges()`), r `PowerLaw(n = 1)`, phi uniform, z uniform, with the
   domain constraint material 11 or 32 and resampling. Energy: a
   `Discrete` over the pooled delayed-born bank sites, with
   probabilities w_i / sum w. Isotropic, time 0.
3. Strength 1/298 per bin, split in a basket bin as V_11 :
   phi_32 V_32. `create_fission_neutrons` is false and
   `secondary_birth_inheritance` is true, so a source particle's
   birth bin is its own bin. Tallies on C2 and C1, all with the
   collision estimator: `[MeshBorn, Mesh] x [nu-fission,
   prompt-nu-fission, absorption]`, `[MeshBorn, Mesh, DelayedGroup] x
   delayed-nu-fission`, both also with a `LifetimeMoment(2)` filter,
   `[MeshBorn] x nu-fission` (the column totals), and the global
   nu-fission. Per-birth columns are the tally divided by the bin's
   source share; P7b forms them.
4. Why `source_rejection_fraction` is 1e-5. OpenMC resamples the
   position of an independent source until it lies in the domain
   material, and it ends the run when accepted/rejected falls to the
   setting (default 0.05) after 10000 rejections. With equal strength
   per bin the addendum's planning model (U5) gave 26.38 trials per
   sample and
   accepted/rejected 0.0394, so the default would end every run
   (addendum, U4 and U5, planning facts). The record SC2 gives the same
   two numbers from the volumes (below). The setting is part of the
   spec and of the kernel manifest. The per-sample limit of 1e6
   rejections stays as the guard against a term without salt.
5. Bin 6 of C2 (ring 6, lowest layer) holds 3.054 cm^3 of salt in a
   bin of 12,507 cm^3 (f = 2.442e-4); a material-11 sample takes 4094.8
   trials there on average (`SC2`, the largest). It receives 1/298 of
   the histories, 33,557 of 1e7 per seed, as the other bins do.

### Criteria and values

The criteria are those of the P7 text as amended by the addendum.
The values are from the manifests of `00runs/msre-p7a-r1-exports/seed801`
and `seed802`, the bank record
`00runs/msre-p7a-r1-banks/bank_energies.json`, and the records in
`00runs/tfm_msre/2026-10-22/p7a-r1/`.

| item | criterion | value of record |
|---|---|---|
| BK1 | pins equal, opt-in 1, 1e5 sites per bank | pass |
| BK3 | at least 2000 pooled delayed-born sites | 3392 (per seed 680, 662, 699, 660, 691) |
| SC1 | 338 terms, strengths sum to 1 within 1e-13, basket split within 1e-14, energies and probabilities bitwise | pass: sum - 1 = -2.2e-16, split 2.2e-16 |
| SC2 | recorded | 26.379 trials per sample, accepted/rejected 0.03940 |
| DC1 | born support equals the source bins: 298 (C2), 84 (C1) | pass both seeds |
| DC2 | identities within 1e-12 | pass, at most 4.64e-15 (seed 801, sum against the global tally) |
| DC3 | C2 column relative se <= 3 % | pass: 2.369 % (seed 801), 2.364 % (seed 802), both at C2 bin 34; failing set empty |
| DC4 | moments nonnegative, M1 = M2 = 0 where M0 = 0, M1^2 <= M0 M2 (1 + 1e-10) | 0 violations on both seeds |
| DC5 | `python -m msrnoise.tfm` | exit 0, no refusal |
| DC6a | reported | below |

1. The banks: the pooled delayed-born sites by family 1 to 6 are 115,
   615, 582, 1296, 515, and 269. The addendum's planning model
   expected about 3260 (U7, not a criterion).
2. DC2 holds the sum over destinations against the column total
   (at most 2.44e-15 on C1 and 2.28e-15 on C2), moment 0 against the
   plain tally (at most 3.35e-16), C1 against the aggregation of C2
   (at most 1.95e-15), and the sum over the born bins against the global
   tally (at most 4.64e-15 on C2 and 4.51e-15 on C1, both seed 801).
   Every tally uses the collision estimator, so these are identities.
3. DC3 is judged on C2 and reported on C1, where the largest relative
   se is 2.12 % and 2.29 % at C1 bin 4 (no bin above); the C2 medians
   are 0.953 % and 0.946 %. No DC3 rerun was needed
   (`failing_set_F` empty), so the kernels of record are the two
   original exports and no `seed<s>m` merge exists.
4. DC4: the largest M1^2/(M0 M2) is 1 + 1.1e-15 on each seed; the
   Cauchy-Schwarz bound is exact on
   nonnegative scores, so the ratio sits at 1 up to roundoff.
5. DC5 ran twice: on the cluster in the run tree (no refusal, no
   warning; the chain verified) and on owl after sync-back (no
   refusal; one warning, `provenance_chain`, because the chain files
   named in the manifest lie on the cluster: "missing (chain not
   verified)", the reading of P3 R1).

### DC6a: the eigen column against the fixed-source column

The 252 fueled C2 bins with H_b >= 200 expected eigen delayed-born
histories (H_b is 1e7 times the sum over the five P3 replicas of the
delayed-born birth fractions of the bin) are compared. P_eig[b] is the
ratio of sums over the five replicas, N_r/B_r, of production per
source neutron by delayed-born births to those births per source
neutron; P_P7[b] is the mean over the two seeds of the column total
over the source share; r_b = P_P7/P_eig - 1.

Normalization, a decision after the results (owner, 2026-10-22,
"Amend to per birth", on REV-c36161c-01). The preregistered B_r was
sum_M,r times the sum over the six born types of the birth fractions,
with sum_M,r (0.99024 to 0.99162 over the five replicas) as
`operator.py` forms it. In an eigenvalue run the births per source
neutron are the birth fractions themselves (the P3 basis is
G = M diag(1/s)), so that P_eig was the per-birth eigen column divided
by sum_M once too often, which put about -0.94 % into r_b. The primary
B_r is now the birth fractions summed over the born types, with no
sum_M, so P_eig is per birth. The preregistered form is kept in the
record under `original`; the inverse-variance mean was added with the
amendment and is not preregistered. Records: `dc6a/dc6a.json` of
`00runs/tfm_msre/2026-10-22/p7a-r1/` (preregistered) and
`00runs/tfm_msre/2026-10-22/p7a-r1-dc6a-perbirth/dc6a.json`
(amended, primary):

| quantity | preregistered (history) | per birth (primary) |
|---|---|---|
| bins | 252 of 298 | 252 of 298 |
| median r_b (signed) | -0.01293 | -0.00362 |
| mean r_b | -0.01015 | -0.00081 |
| inverse-variance mean | -0.0088 +- 0.0021 | +0.00063 +- 0.00213 |
| 95th percentile of abs(r_b) (linear) | 0.1363 | 0.1388 |

The reading is fixed in the addendum: the size of approximation 1
(the in-bin birth shape) plus statistics, with no threshold and no
stop. Under the per-birth form the median is -0.0036 and the
inverse-variance mean is within 0.3 of its standard error of
zero. The per-bin standard errors are in the record, and the eigen
column carries the larger one (bin 14: P_eig = 0.492 with se 0.068,
P_P7 = 0.492 with se 0.0037). Statistics and approximation 1 are not
separated by this comparison. Arithmetic on the record, not of
record: with |P_P7 - P_eig| / sqrt(se_P7^2 + se_eig^2), 22 of the
252 bins lie beyond 2 combined standard errors under the per-birth
form and 25 under the preregistered form. The eigen standard error
comes from five replicas (4 degrees of freedom), so statistics alone
predict about 28 such bins, not the 12.6 of a 5 % rate (a Monte Carlo
of the review, not of record: mean 27.7, 5 to 95 % range 20 to 36);
22 is no sign of a systematic offset.

Zero-birth replicas (M6, card TASK-20261124-03 P5, `4df5c10b`). The
rule above divided each replica's N_r by its B_r in every bin, so a bin
where one replica had no delayed-born births (B_r = 0) gave a NaN or
infinite standard error and no inverse-variance mean. Now, per bin, a
replica with B_r = 0 is left out of N_r/B_r and of its sd (the standard
error is the sd over the n_b replicas with B_r > 0 over sqrt(n_b), NaN
when n_b is below 2), and the inverse-variance mean uses the selected
bins whose standard error is finite and positive; the record gives how
many bins it left out as `inverse_variance_bins_dropped` (absent when
none). Bins where every B_r is positive keep their values bit for bit.
No selected bin of the record above has a zero-birth replica, and the
record recomputed from its inputs is byte-equal (the implementer's
precheck, card execution record 2026-11-24).

`_dc_volumes` and the source table refuse (exit 2) a fueled C2 bin with
V11 = 0, naming the bin: its material-11 source term would have f = 0
and no finite expected number of trials (M7).

### DC6b: the operator with the replaced columns (P7b)

Phase P7b of card TASK-20261012-04 (commit `aa9f779`, branch
`msre-p7b`, merged into master at `fd9083a`; `docs/reference/tfm.md`, "Replaced
delayed-born columns") adds the case
key `operator.delayed_columns`. DC6b is the C2 case with the P7a set
(seeds 801 and 802, each pinned by its npz sha256: `9a33fea5...` and
`385a0f22...`) on the five P3 replicas: a scratch copy of
`configs/tfm/msre_c2_C2.yaml`, not committed (the set of record is
bound at P8), with absolute paths, the key on the primary and on the
cross mesh C1, and `delayed_columns: null` on the `family` and `blind`
variants (the key is pooled only, owner Q35). It is compared with
`00runs/tfm_msre/2026-10-21/p4-r2/C2/` (manifest sha256 `121e6538...`),
the same case with the eigen columns. Reported only, no threshold. The
record is `00runs/tfm_msre/2026-10-23/p7b-r1/C2_dc/` (manifest sha256
`bbb8e875...`, exit 0, 2416 s, peak memory 1.29 GB) with the evaluation
`eval/dc6b.json` and the config copy `msre_c2_C2_dc.yaml`.

| replica | k, eigen columns (P4) | k, replaced | k - k_P4 | beta^op / beta^op_P4 - 1 |
|---|---|---|---|---|
| seed 1 | 0.9905484 | 0.9905522 | +3.83e-06 | +5.57e-04 |
| seed 2 | 0.9902400 | 0.9903356 | +9.56e-05 | +1.416e-02 |
| seed 3 | 0.9902772 | 0.9902025 | -7.47e-05 | -1.079e-02 |
| seed 4 | 0.9905637 | 0.9904811 | -8.26e-05 | -1.192e-02 |
| seed 5 | 0.9916161 | 0.9915995 | -1.66e-05 | -2.42e-03 |
| mean over 5 | | | -1.49e-05 +- 3.22e-05 | -2.08e-03 +- 4.71e-03 |

The mean and its error are the replica mean and the paired standard
deviation over the five replicas divided by sqrt(5). Per kernel
(each of the two kernels alone, pooled kernel not used): seed 801
gives -1.43e-05 +- 3.22e-05 in k and -1.99e-03 +- 4.71e-03 in
beta^op; seed 802 gives -1.55e-05 +- 3.22e-05 and
-2.17e-03 +- 4.71e-03.

Several features are noteworthy:

1. The mean change of k is 0.46 of its paired error, and the mean change
   of beta^op is 0.44 of its paired error, so a systematic offset is not
   shown at five replicas; per replica the changes reach 9.6e-05 in k and
   1.4 % in beta^op.
2. The replaced columns do not depend on the replica, so the spread of
   beta^op over the replicas falls from 1.05 % (relative standard
   deviation of the five P4 values) to 0.056 % with the set (arithmetic
   on `eval/dc6b.json`, not of record). This is consistent with the
   per-replica changes above being mostly the eigen columns' own
   statistics, as DC6a's per-bin standard errors suggest (the eigen
   column carries the larger); this comparison does not separate the
   two.
3. The shares of the steady births and production (npz
   `delayed_columns_*`): the replaced states hold 0.0065141 of the
   births in every replica; no birth lies in a state the eigen operator
   lacks (298 replaced states, none new); no replaced production lands outside a state; the eigen
   production the columns replace is 0.00678 to 0.00692 of the total.
4. The checks of the case: backward error 6.55e-13 (<= 1e-12); the V6
   identity checks of the eigen-column twin equal those of the case
   without the key (identity of parameters 5.33e-15, of k 5.33e-15,
   residue delay 1.835e-13, residue flight 4.4e-16, lambda conventions
   4.18e-9, PK with the TFM's own parameters 5.07e-4, additivity
   4.55e-14); `delayed_columns_residue_delay` 1.811e-13 (<= 1e-12),
   `delayed_columns_residue_flight` 2.2e-16 (<= 1e-10),
   `delayed_columns_additivity` 4.92e-14 (<= 1e-13); no unregistered
   discrepancy candidate.

Limits and provenance of this run:

1. It was made with the code of `aa9f779` as an uncommitted tree on
   `18e6be9` (the manifest's `repo` block reads head `18e6be9`, dirty,
   six tracked files modified). Two links tie it to the commit: its
   `source_sha256` (`7018d49e...`) equals the package hash of the
   `aa9f779` tree, and a rerun at the commit under the same setting
   (`00runs/tfm_msre/2026-10-23/p7b-verifier/C2_dc_taskset4/`)
   reproduces all 102 npz arrays bitwise, `case_sha256` and
   `source_sha256` included.
2. The threads were requested as 12 under `taskset -c 0-3`, and
   OpenBLAS ran 4 (it caps at the CPUs of the affinity mask). The
   arithmetic therefore differs from `p4-r2`'s 12 threads by 3.35e-13
   relative in K (`eval/dc6b_vs_base4.json`, base `18e6be9` run at the
   same setting), which does not matter for the differences above (up to
   1e-4 in k). A rerun at 12 threads without an affinity mask
   (`.../p7b-verifier/C2_dc_native12/`) has its eigen-column twin
   bitwise equal to `p4-r2` and moves k by at most 3.3e-16 and beta^op
   by at most 1.4e-15 (`docs/VERIFICATION.md`, W3).
3. The set is the P7a C2 set of the necluster build; DC6b says nothing
   about flowing fuel (W3.7 is the flowing check, and P8 runs the
   flowing case).
4. The C1 cross-mesh operator binds the salt-weighted aggregation of
   the C2 columns (owner Q33); its columns are not independent of C2's.

### Caps, cost, and records

1. CP1 (smoke seed 899, 1e4 x 10, not of record, worker 0): 10232.2
   particles/s and 13.067 s of initialization give P_seed = 990.4 s
   (0.275 h) against 2 h. The seed runs then ran at 11552.3 and
   12057.0 active particles/s with OpenMC wall 880.2 s and 844.1 s
   (workers 0 and 1, concurrent). CP2 set C = 1237.97 s per run.
2. CP3: worker time 2007 s (0.5575 worker-hours) against 8: banks
   71 s, smoke 62 s, seed 801 937 s, seed 802 937 s; calendar 1249 s.
   `cp/cp3.json`.
3. The smoke exports DC1, DC2, and DC4 pass; its DC3 fails (largest C2
   relative se 28.8 %), as expected at 1e4 x 10 histories, where it
   is not judged.
4. Sync-back followed the caps of the addendum. The three large
   `settings.xml` files (the two seeds and the smoke) exceeded the
   3 MB per-file cap of PB2 (47.6 MB each) and were not synced; they
   are verified on
   owl by checksum from the generated copies, as the owner
   decided on 2026-10-22. `sha256_check/sha256_check.json`: 489 files
   verified against the run tree's `SHA256SUMS` (`msre-p7a-r1-meta/
   checks/SHA256SUMS`, sha256 `9eb1c7c3…`), none missing and none
   mismatched; six files stay on the cluster (the state points and
   `summary.h5` of the three runs), as the addendum states.

### Decisions of the owner, 2026-10-22 (all before any result)

The addendum's questions Q30 to Q37 were answered "Accept all defaults"
before any P7 run; the original definitions are in the card's P7 text
and are history. The decisions that change what the tool does:

1. Q30: P7 is split into P7a (tool, readers, cluster runs; this
   section) and P7b (W3 in the case workflow, DC6b). Original: one P7
   on tnas.
2. Q31: `source_rejection_fraction` 1e-5, with the sampled law and DC3
   unchanged. Alternatives declined by default: strength in proportion
   to salt volume (about 24 histories per seed in bin 6),
   `uniform_source_sampling`, and a tighter sampling box.
3. Q32: DC4 as nonnegative moments plus the Cauchy-Schwarz bound.
   Original: moments inside the element time bounds of the P7c1 E2
   rule, which needs time bins that these tallies do not have.
4. Q33: the C1 columns will be the salt-weighted aggregation of the C2
   columns (P7b), not the raw C1 tally. Caveat stated with the
   decision: P8 F3 then does not test the delayed columns
   independently on C1.
5. Q36: caps CP1 2 h, CP2 min(1.25 P_seed, 2.5 h), CP3 8 worker-hours
   and 24 h; the two seeds on two workers. Originals: tnas, 2 h.
6. PB2 (on 2026-10-22): sync-back of `runs/` and `meta/` with the
   3 MB cap, and a file the cap skips verified by checksum (the owner
   declined raising the cap to 48 MB). Original PB2: a skipped file
   stops the phase.
7. DC3's column totals (`[MeshBorn] x nu-fission` joins the tallies)
   and DC6's split into DC6a and DC6b were premise changes the
   addendum states before the runs, with their reasons (U10, U11).

Nothing in this list was changed after a result. The one decision
after the results, the normalization of DC6a, is stated in its
section above.

The leak check (the P3a `vscan`, required to be 0 in every required
class over every synced directory) is recorded in
`00runs/tfm_msre/2026-10-22/p7a-r1/vscan/` (`vscan_record.json`:
return code 0, every required class 0; `vscan.py` sha256 `f9ba3c81...`;
output sha256 `7f2ff8fb...`). It scanned `p7a-r1/` before the `vscan/`
directory existed, and the amended DC6a record.

### Limits

1. One energy spectrum, the pooled delayed-born bank, serves every
   bin; the 3392 sites come from the final banks of five eigenvalue
   runs, and the energy of a bin's delayed-born neutrons is not
   resolved by bin or by family.
2. The source is uniform in the bin's salt (approximation 1: the
   in-bin birth shape of the eigen column is not that). DC6a measures
   the two columns' difference, with the statistics of the eigen
   column, which is the larger.
3. The kernel is a static-fuel fixed-source result: it carries no flow
   and no claim about flowing fuel. In C2 bin 6 only 2.442e-4 of the
   volume is salt (3.054 cm^3), so its sampled positions come from
   4094.8 trials each on average (SC2).
4. The C1 columns are not formed in P7a (Q33). Since P7b (`aa9f779`)
   `operator.delayed_columns` forms them and uses the kernels (DC6b).
5. The runs are of record for the build `necluster` only. A `p7b2`
   kernel set is refused by W3 beside the `necluster` P3 exports
   (addendum, W3.4 (b)).

## Near-DC solve and the refined Perron vector (P8a; local, not CI)

*Deck c2; superseded by c3 for results of record (P12). The values
below stay as they were; the c3 records are in "Deck c3 and the
records of record (P12)" at the end of this note.*

This section records phase P8a of card TASK-20261012-04, the repair
that the stop of P8 (2026-11-03) called for. The phase name is the
card's; it is not the TFM-C P8a of TASK-20261002-02 (the WP5 report).
The change is one commit, `49ce91c` on branch `msre-p8a` (base
`b14d0c2`): `src/msrnoise/tfm/operator.py` only. `tfm/frequency.py` is
unchanged. The records are in
`00runs/tfm_msre/2026-11-05/p8a-r2/` (`fwd/`, `eval/`, `p8_t12/`,
`p8_t6/`, `p8_t1/`, `p8_haswell12/`, `C2/`, `C1/`, `logs/`),
`00runs/tfm_c/2026-11-05/p8a-r2/{A,R1,eval}/` and
`00runs/tfm_c_mg/2026-11-05/p8a-r2/{v7,v8,eval}/`. Every value below
is from a file there, unless it names another source.

### Why

P8 reran the C2 case of record with flow (12 threads,
`00runs/tfm_msre/2026-11-03/p8-r1/`) and stopped on three values
(card, execution record of 2026-11-03): the identity between the
flow-off variant and the static case, 2.08e-13 against 1e-13, and the
flow additivity, 1.096e-13 against 1e-13, both on replica seed 3 at
low omega, and a componentwise backward error of 1.516e-12 against
1e-12. The diagnosis (card, FA1-FA12; not of record) traced all three to
the near-DC path of `frequency.solve`.

Under critical normalization `I - K0` is singular along the Perron
vector x0, and below a few rad/s the solver imposes exact criticality
(the deflated solve, `docs/TRIGA_OPENMC_TFM.md`, "Near-DC deflation").
The deflated solve assumes `(I - K0/k) x0 = 0`. The vector that LAPACK
returns satisfies it to eps only in the componentwise sense of its
largest components. Define the componentwise null residual

    rho0 = max_i |(I - K0/k) x0|_i / (|I - K0/k| |x0|)_i .

Before P8a, rho0 of the 35 pooled C2 and C2_dc operators was 1.87e-14 to
2.45e-12 (`fwd/`, `RF.refine.null_residual_componentwise_before`; the
largest on `tau_loop_plus10`, seed 3). It is large where x0 has small
components: the worst row of seed 3's primary operator is a state at
1.6e-5 of the maximum of x0 (card, FB3). The deflated solve inherits
rho0 as its backward error, so the rule of `frequency.solve` (deflate
where `defect/|sigma|` exceeds 1e-14, fall back to the plain LU where the
deflated backward error exceeds both 1e-13 and the plain-LU estimate)
sent low omegas to the plain LU. That LU errs by `defect/|sigma|`. Against
the extended-precision reference below, the plain LU errs by up to
9.6e-13 on the pooled operators, while the forced deflated solve
on the old x0 errs by at most 1.3e-14. At `b14d0c2`, 13 of the 35
pooled operators fell back below 1 rad/s, the lowest at 0.01 rad/s, and up
to 43 of the 61 omegas fell back on one operator (`tau_loop_plus10`
and `flow_off`, seed 3, tied). The pooled automatic solve then errs by up to 4.9e-13.

Record field (`frequency.solve`, `extra`): `plain_lu_defect_error` is
the plain-LU defect error estimate `defect/|sigma|` at each omega where
the plain LU ran, and 0 where the deflated form ran (the estimate is not
recorded there); it is 0 at every omega off critical normalization.

### What was tried first, and why it was dropped

Decision record (post-results; card, 2026-11-05).

1. Original definition (DA1): refine the deflated solve once against the
   assembled matrix `I - K(s)`. Preliminary probes had judged only its
   backward error.
2. First attempt (`00runs/tfm_msre/2026-11-05/p8a-r1/`, not a
   commit): the matrix `I - K(s)` is itself near-singular
   (`kappa_1` 5.7e3 to 1.6e4 at 0.01-0.0126 rad/s; 4.0e3 to 1.6e4 over
   0.01-0.02 rad/s), so the refinement moved K onto the
   stored matrix's solution, which carries the plain LU's error. On the
   closed forms of `tests/test_tfm_c_p2a.py` K erred by 1.6e-12 to
   4.0e-12 at 1e-3 rad/s, against 1.4e-15 for the unrefined deflated
   solve; 36 tests of that module failed. The earlier accuracy
   readings were withdrawn.
3. Owner decision, 2026-11-05: refine x0 itself, by one
   inverse-iteration step on the eigensolver's null vector, on the
   operator side (declined: an improved x0 inside `solve` only; judging
   the backward error against another matrix). The decision reverses
   the default of card question Q38. It moves k, the residues and
   `drho_circ` at the 1e-15 level, so the reruns become the references
   of later phases (Q40).
4. New result: the criteria below.

### The step

`operator.perron(k0, v0=None, *, refine=0)` gains the keyword `refine`.
With `refine=1`, after the eigensolver pair, the sign fix, the
normalization `sum x0 = 1` and the two-sided Rayleigh quotient k, one
bordered Newton step is taken,

    [[K0 - k I, -x0], [1^T, 0]] [d; delta] = [-(K0 x0 - k x0); 0],
    x1 = x0 + d .

In exact arithmetic it is one inverse-iteration step with shift k
(`(K0 - k I) x1 = delta x0`), normalized to `sum x1 = 1`. The
correction d is computed from the residual, so the small components of
x0 keep their relative accuracy. The plain form `(K0 - k I)^-1 x0` does
not: on the tiny-delayed family system of `tests/test_tfm_c_p2a.py` the
shifted plain form lost 7.1e-10 of the small components (card, FB4, and
the scratch check `scripts/sf2_check.py`: 7.06e-10, 5.2e-12,
4.3e-13 for seeds 0 to 2, against 8.3e-16 for the bordered step). The
bordered matrix is also nonsingular where `K0 - k I` is exactly singular
(dense LAPACK for a dense K0, `splu` for a sparse one). After the step
x0 is made nonnegative and renormalized, psi is rescaled to
`psi^T x0 = 1` (not refined), k is recomputed as the two-sided Rayleigh
quotient, and the existing residual checks judge the refined pair. A
non-finite step raises `TFMDataError`; `refine` must be an integer
`>= 0`.

`info['refine']` is present only when `refine > 0`: `steps`, `form`,
`dx0_max_rel` (`max|x1 - x0|/max x0`), `dk_rel`, and the componentwise
null residuals of x0 and of psi against `I - K0/k`, before and after.
It reaches every manifest through the operator record
(`perron` and, with flow, `perron_static`).

`TFMOperator` passes `refine=1` at its two calls (x0 and k; with flow
x0_static and k_static). The callers in `tfm/wp5.py` and
`tfm/manufactured.py` keep `refine=0` and are bitwise unchanged
(Q45). `realization.evaluate` deflates by the same pattern and is not
changed (backlog, Q43).

### Criteria and results

K-relative is `max_omega |Ka - Kb| / max_omega |Kb|`, per replica,
detector and mode, then the maximum. The grid is 61 points from
0.01 to 1e4 rad/s. "Shared-x0 labels" are the pooled-grouping
operators that carry their own Perron vector in the primary's state
layout: `primary`, `heads_plug`, `flow_off`, `n0_dulla`,
`tau_loop_plus10`, `tau_loop_minus10` and the C2_dc primary (35
operators, five replicas each); `family` has another state space and is
reported where a criterion names the shared-x0 labels.

| Criterion | Limit | Result | Source |
| --- | --- | --- | --- |
| RF1: rho0 after the step, all 40 operators (75 pairs with the static ones) | 1e-14 | 6.4e-16 to 1.1e-15 on the shared-x0 labels; family up to 2.6e-15; static pairs up to 1.6e-15 | `fwd/` |
| RF2: dx0 and dk (also k_static) | 1e-13; 1e-14 | dx0 up to 5.8e-15; dk up to 2.2e-16 | `fwd/` |
| SF1: automatic K against the extended-precision reference | 2e-14 | up to 2.9e-15 (`n0_dulla`, seed 5); family 6.0e-15; the `b14d0c2` operators up to 4.9e-13 | `fwd/` |
| SB: every `backward_error` check | 1e-12 | C2 1.42e-13, C2_dc 9.90e-14, C1 1.45e-13 at 12 threads; C2_eigen 1.06e-13 (reported) | `eval/eval_p8a.json` |
| PC1: every omega <= 1 rad/s on the deflated path | none falls back | holds on the shared-x0 labels; lowest fallback 3.16 rad/s, 6 to 13 fallbacks per operator; family falls back from 0.79 rad/s (reported) | `fwd/` |
| PC2: forced deflated against forced plain, within a factor 3 of an edge of the path rule | 1e-14 | up to 6.1e-15 (`tau_loop_minus10`, seed 5); family 6.6e-15 | `fwd/` |
| F-F0: flow-off variant against C2_dc, K and k | 1e-13 | K 1.68e-15, k 2.24e-16 at 12 threads | `eval/eval_p8a.json` |
| F-ADD: `flow_additivity`, `additivity` at 12 threads | 1e-13 | 1.46e-14 (margin 6.8), 1.13e-14 (margin 8.9) | same |

The extended-precision reference of SF1 is our own code
(`scripts/fwd_probe.py`, sha256 `eba8cda8...`, in the run
scratch): the Perron pair of the stored K0 by bordered Newton with
long-double residuals, then `I - K0n/mu + dA(s)/mu` solved by iterative
refinement with long-double residuals, to a last correction of at most
5.8e-17. Its `mu - 1` is within 4.3e-16 of 0 for all 40 operators.

The F legs and the other criteria, by setting. All four legs ran the
C2 and C2_dc cases (12, 6 and 1 threads on the native SkylakeX kernel,
and 12 threads with `OPENBLAS_CORETYPE=Haswell`); C1 and C2_eigen ran at
12 threads.

| Quantity | 12 threads | 6 threads | 1 thread | Haswell, 12 |
| --- | --- | --- | --- | --- |
| `backward_error`, C2 | 1.42e-13 | 1.43e-13 | 1.21e-13 | 1.58e-13 |
| `backward_error`, C2_dc | 9.90e-14 | 9.57e-14 | 9.78e-14 | 9.97e-14 |
| F-F0, K | 1.68e-15 | 1.10e-15 | 1.14e-15 | 1.24e-15 |
| F-F0, k | 2.24e-16 | 2.24e-16 | 1.12e-16 | 1.12e-16 |
| `flow_additivity` (margin) | 1.46e-14 (6.8) | 1.08e-14 (9.3) | 1.09e-14 (9.2) | 1.26e-14 (8.0) |
| `additivity` (margin) | 1.13e-14 (8.9) | 7.78e-15 (12.9) | 8.14e-15 (12.3) | 9.53e-15 (10.5) |
| F-X, K against 12 threads (reported) | 0 | 6.86e-15 | 5.39e-15 | 7.42e-15 |

(`eval/eval_p8a.json`, `legs`.) At 12 threads C1 gives a backward error
of 1.45e-13, `additivity` 6.19e-15 and `flow_additivity` 9.47e-15. The
mean circulation reactivity loss of the primary is 216.089508 pcm at
every setting (C1: 210.2107 pcm at 12 threads), the value of P8; the
change in `flow_drho_circ_pcm*` against the P8 record is at most
4.4e-11 pcm at 12 and 1 threads and 6.7e-11 pcm at 6 threads and on the
Haswell leg. The static twin of the 12-thread C2 and C1 runs equals
the P8a reruns of the P4 cases (`C2/`, `C1/`) bitwise, as the
preregistered form of the identity requires after Q40; at the other
settings it differs and is reported. PC3 (reported): the sets of
deflated omegas differ from the 12-thread set at 19 (6 threads), 16
(1 thread) and 25 (Haswell) operator-omegas, all inside the 12-thread
PC2 band (`eval/pc3.json`); the lowest fallback of any operator is
0.79 rad/s, on `family`.

F-PH (the refined x0 against the same-thread P8 records: `p8-r1`,
`p8-diag-t6`, `p8-diag-t1`): `flow_k_flow`, `flow_k_static`,
`flow_beta_op_*`, k and the residue arrays within 1e-12 relative and
every `flow_drho_circ_pcm*` array within 1e-9 pcm pass at 12, 6 and 1
threads (largest relative change 1.1e-15; 235 arrays in C2 and 27 in
C2_dc each, `eval/eval_p8a.json`, `F_PH`). The conservation and network
arrays are bitwise. The Haswell leg is compared with the 12-thread
record and reported (2.8e-15).

U, the cases unchanged elsewhere (each against its pre-P8a record;
`eval/u2_*.json`, `u3_*.json`):

| Case | Largest K change (K-relative) | `backward_error` max, new (record) | Verdicts |
| --- | --- | --- | --- |
| MSRE C2 (P4) | 1.0e-12 | 1.30e-13 (6.54e-13) | equal |
| MSRE C1 (P4) | 1.1e-13 | 9.90e-14 (1.17e-13) | equal |
| TRIGA A | 3.7e-14 | 9.98e-14 (9.88e-14) | equal; register unchanged |
| TRIGA R1 | 6.8e-14 | 9.71e-14 (9.82e-14) | equal; register unchanged |
| V7 (`mg-gates`) | 2.2e-15 (abs. max) | | 34 verdicts equal |
| V8 (`mg-gates`) | 4.1e-14 (abs. max) | | 72 verdicts equal |

The arrays that depend on neither x0, k nor the solve are bitwise in
the four cases of record. The parameters and residues (`PH`) move by at
most 5.1e-15 relative (TRIGA R1), and the P4 C2 case keeps its 20
register candidates, none unregistered. V5 and V9 (run at 6
threads in scratch, base against tip, not in a record root): K
changes by 1.1e-14 and 2.6e-14 K-relative, and the verdicts are equal.
V9's `rel_err_fv` changes by 3.1e-4 relative, a quantity of order 1e-10.
Derived statistics that are differences of nearly equal numbers move
more in relative terms (TRIGA A `stats_K_jackknife_bias`, 6.3e-11
relative).
The command lines `run_case`, `run_noise`, `run_benchmark`
(the CI definitions) and `verify_review` give the arrays of the base
bitwise except `source_sha256` (scratch `u1/u1_compare.json`,
not of record).

### Judgment calls

1. F-PH scope, corrected after a result (2026-11-06, reported to
   the owner, not an owner decision). F-PH as preregistered
   is k, `flow_k_*`, `flow_beta_op_*`, the residues and
   `flow_drho_circ_pcm*`. The first version of the evaluator also held
   every numeric leaf of each replica's `parameters` record to 1e-12.
   After the first leg it showed changes of up to 2.5 relative in the
   leaves that are differences of nearly equal numbers
   (`parameters.difference.*_minus_1`, and the flow-off
   `beta_flow_over_static_minus_1` and `drho_circ_pcm`). Those leaves
   are now reported, not judged (largest change 2.5 at 12 threads, 1.0
   at 6 and 1 threads, 2.0 on Haswell); every residue leaf stays judged
   (at most 8.2e-16). The judged scope is the preregistered one; the
   evaluator, not the criterion, was widened by mistake.
2. Labels sharing x0 (owner, 2026-11-05, after the attempt-1 result).
   Original: the root-cause check RC2 on every C2 operator. Attempt 1
   found `family`, with its own state space and Perron vector, at rho0
   of about 1e-14 on every replica. The criteria that name shared-x0
   labels report `family`. Its K error stays at most 6.0e-15 (SF1). A
   preliminary probe (card, FB5; not of record) read its low-omega deflated
   backward error as the cancellation of `H_f` with delayed families
   (`frequency.py`), not as the null residual.
3. The backward-error limit. The preregistered S1 value of 1e-13 was
   withdrawn before attempt 2: the path rule accepts a deflated solve
   up to `max(DEFLATE_BE_MAX, e_plain)`. SB keeps the limit of 1e-12 of
   P8. The values above are below it by a factor of 6 or more.
4. The path rule. The b14d0c2 rule is kept (Q46; the alternative DA2
   was dropped). With the refined x0 both rules give the same K on the
   pooled operators (card, FB6, a preliminary probe).
5. Reruns as references. The P8a runs of the P4 and TRIGA cases become
   the bitwise references of later phases (Q40); the P8 and P4 records
   stay as history. Native suite (6 threads;
   not of record): 11 failures, 4 live-record pins of the S021 sets
   (their source hash changes; the records duty) and 7 pins that
   compare a workflow bitwise against an older base commit, which now
   differ at roundoff by design. All 11 pass in a `b14d0c2` clone.

### Limits

1. The fix removes the null-vector residual of the right vector only.
   The left residual of psi is unchanged (up to 2.7e-11 on C2_dc,
   `fwd/`, Q47). psi enters sigma and the defect estimate, not the
   deflation's reconstruction.
2. `family` still falls back to the plain LU from 0.79 rad/s. Its K
   error there is at most 6.0e-15 on the forced and automatic paths.
3. The plain LU is not made accurate. Where a fallback remains (from
   3.16 rad/s on the shared-x0 labels) the error is `defect/|sigma|`,
   which is small there; a user who forces `deflate=False` gets the
   old error at low omega (up to 1.4e-12 on the primary, reported as
   "tip plain" in `fwd/`).
4. The accuracy statements hold for the C2 and C2_dc operators of the
   five replicas; other operators are judged by their backward error and
   the unchanged cases above.
5. The reference of SF1 is our own code, in extended
   (long double) precision. It is not a third-party solver.
6. The Haswell leg of F is on one host at 12 threads. No cluster
   run was made.

## Flowing fuel (P8; local, not CI)

*Deck c2; superseded by c3 for results of record (P12). The values
below stay as they were; the c3 records are in "Deck c3 and the
records of record (P12)" at the end of this note.*

Phase P8 of card TASK-20261012-04 runs the TFM kernel
`K[omega, detector, mode]` of the MSRE with the fuel flowing, on the P3
eigenvalue exports of record (seeds 1-5) with the P7a delayed-born
columns, and reads the circulation reactivity loss off it. The cases are
configs under `configs/tfm/`, run through the unchanged `run_tfm`
workflow (`python -m msrnoise.workflows.run_tfm CASE.yaml --output-dir
DIR`, 12 threads; exit 0 pass, 1 verification failure, 2 invalid input).
The case of record is `msre_c2_flow_C2.yaml`; the records are in
`00runs/tfm_msre/2026-11-06/p8-r2/` (`C2`, `C1`, `C2_dc`, `C2_eigen`,
`C2_fine`, `eval/`, `logs/`), made at branch `msre-p8`, HEAD `d8c1e65`,
tracked files clean (every manifest, `repo`). Every value below is from
`eval/p8_eval.json` (sha256 prefix `9e2488ee`) or from those manifests,
unless it names another source. Flowing fuel is a model here
(applicability label `msr_flowing_fuel_model`, card D9): OpenMC
static-fuel neutronics of deck c2 plus a prescribed precursor flow. No
at-power, feedback, void, or measured-noise claim is made.

### The cases

1. **C2 (case of record).** P4's C2 case plus `operator.flow` and
   `operator.delayed_columns`. The flow network is N0 of card def. D6 on
   the P1 volume record (sha256 `42bc9860...`): plug channels per core
   ring, a plug downcomer, a well-mixed compartment for each head, a
   pure-delay external loop, return fraction 1. The core transit time is
   9.4 s (ORNL-TM-728, Table 5.4, owner Q6 "ORNL data later"), the total
   circuit 25.2 s, so the volumetric flow rate is `Q = V_core / 9.4 s` =
   61 884.5 cm^3/s. The columns are the P7a set of record (seeds 801 and
   802), with the kernel term of P7b3, `|Kbar_1 - Kbar_2| / 2`. The
   modes are `nu` and `src` with the regional `nu` modes of P4; the
   detectors are `births`, `production`, and its regional parts; 61
   points from 1e-2 to 1e4 rad/s. Run time 2725.8 s.
2. **Variants of C2.** `heads_plug` (N1, the heads as plug
   compartments), `flow_off` (the stagnant network with the P7 columns),
   `family` (family grouping, on eigen columns, owner Q35),
   `n0_dulla` (core transit 8.4 s, K2), and `tau_loop_plus10` and
   `tau_loop_minus10` (the circuit 25.629 s and 24.771 s, that is
   `tau_L` of 4.290 s changed by 10 %).
3. **C1.** The same case on the coarser mesh C1 (cross mesh of the
   F3 check, and a run of its own, 379.9 s).
4. **C2_dc.** The static C2 case with the P7 columns, no flow
   (`msre_c2_dc_C2.yaml`, 387.8 s), the reference of F0.
5. **C2_eigen.** The `eigen_columns` variant as its own case
   (`msre_c2_flow_C2_eigen.yaml`, 159.5 s). It runs apart because the
   owner ruled on 2026-11-03, before any P8 result, that its backward
   error is reported and not judged (original: every variant held to
   1e-12; declined: keep 1e-12 for all, drop the variant).
6. **C2_fine.** The reported companion over 1e-2 to 1e1 rad/s on 121
   log points (40 intervals per decade), the primary and `flow_off`
   (1515.8 s).

The discrepancy register `registers/msre_c2_flow.yaml` (sha256
`5690aa27...`) was written before the run. The C2 case lists 49
candidates and no unregistered one (`verification.gates`,
`discrepancy_register`).

### Results

All four stop conditions are clear (`eval/p8_eval.json`, `stops`, all
false), and every case reports `verification_passed` true.

| Check | What it verifies | Limit | Value |
| --- | --- | --- | --- |
| F0 | `flow_off` against C2_dc, K (all replicas, detectors, modes); k | 1e-13 | K at most 1.68e-15; k at most 2.24e-16 |
| F0 | static twin of the flow case against P8a's static C2 and C1 | bitwise | equal (K, k, backward error, identity rows) |
| F1 | flow conservation defect, C2 and C1, all labels | 1e-13 | at most 4.44e-16 |
| F1 | share of delayed emission into bins without a delayed-born state | 1e-3 | 0 in every replica |
| F2 | `drho_circ` against 212 pcm (K1) | consistent if the ratio minus 1 is at most 0.15 | 216.09 pcm; ratio minus 1 = +0.0193 (consistent) |
| F3 | `drho(C2)/drho(C1) - 1` | 0.05 | +0.0280 (C1: 210.21 pcm) |
| F4 | `flow_additivity`, C2 and C1 | 1e-13 | 1.46e-14 and 9.47e-15 |
| F4 | backward error, every solve of the judged cases | 1e-12 | C2 1.42e-13, C1 1.45e-13, C2_dc 9.90e-14, C2_fine 1.47e-13 |
| F4 | flow residues, delay and flight, C2 | 1e-12; 1e-10 | 1.82e-13; 4.44e-16 |

The F0 identity of the static twin is checked against the static C2 and
C1 cases rerun in P8a (`00runs/tfm_msre/2026-11-05/p8a-r2/{C2,C1}`),
which replaced `p4-r2` as the bitwise references by an owner decision of
2026-11-05. The backward-error row is `eval/p8_eval.json`,
`F4.backward_error_judged`; the C2_eigen variant is reported below.

Several features are noteworthy:

1. **The loss.** The replica mean of `drho_circ = 1/k_flow - 1/k_static`
   (card D7, positive is a loss) is 216.0895 pcm: per replica 216.441,
   216.310, 216.037, 216.152, and 215.507 pcm, with `se_rep` 0.1609 pcm.
   The two delayed-column kernels give 216.0918 and 216.0872 pcm, so
   `se_ker` is 0.0023 pcm. The band half-width, `2 sqrt(se_rep^2 +
   se_ker^2)`, is 0.3219 pcm, so the band is 215.77 to 216.41 pcm.
2. **Against the literature.** The measured MSRE loss is 212 pcm (K1:
   Nagy 2012, p. 160, citing Kophazi et al. 2003), so the ratio minus 1
   is +0.0193 (band +0.0178 to +0.0208). The DALTON r-z value 203 pcm
   (same source) gives +0.0645. The F2 reading is "consistent" and needs
   no register entry. The statistical band is narrow against the
   model error, which is not bounded here (the flow model is an input,
   not a verified quantity).
3. **Mesh.** C1 gives 210.21 pcm (`se` 0.147 pcm). The paired ratios
   per replica are +0.0277 to +0.0282, so the mean +0.0280 is below the
   0.05 limit.
4. **Effective delayed fraction.** The operator `beta^op` (card D8) falls
   from a mean of 0.006865 (static, mean of the five per-replica values)
   to a mean of 0.004733 with flow (individual ratios 0.6890 to 0.6898;
   mean 0.6895, se 0.00014; `F4.beta_op` in `p8_eval.json`). The
   ORNL-TM-728 value (Table 5.4, as quoted on the card), 0.0036
   circulating over 0.0067 static, a ratio of 0.537, is the same class
   of number as 0.6895 and not the same quantity. `beta^op` is
   importance-weighted and divided by the operator's own k, and it
   leaves out the external loop (0.1107 of the precursors); Table 5.4 is
   a design number with no stated formula. The factor of 1.28 between
   0.6895 and 0.537 is therefore not a comparison with the zero-power
   measurement and is not the model's error on the delayed fraction.
   The measured zero-power values are in ORNL-TM-2318, Sec. 2.3 (kb
   card `robinson-fry-1969-ornltm2318`): `beta_eff` 0.00666 static and
   0.00454 circulating, a ratio of 0.682; our 0.6895 is 1.1 % above it.
   No comparison rule was preregistered (card F4); both ratios are
   reported only.
5. **Share of precursors lost to the loop.** 0.1107 of the precursors
   created decay in the external loop, outside the modeled regions
   (C2, 0.11068 to 0.11082 over the replicas; C1, 0.11088 to 0.11102).

### Sensitivity (F4, reported)

The change of `drho_circ` relative to the primary (the mean of paired
replica differences, with the paired standard error), with the label's
mean:

| Label | `drho_circ` (pcm) | Change (pcm) | Paired se (pcm) | Relative |
| --- | --- | --- | --- | --- |
| `heads_plug` (N1) | 214.93 | -1.156 | 0.008 | -0.0054 |
| `n0_dulla` (core 8.4 s) | 240.35 | +24.263 | 0.013 | +0.1123 |
| `tau_loop_plus10` | 218.21 | +2.119 | 0.001 | +0.0098 |
| `tau_loop_minus10` | 213.83 | -2.255 | 0.001 | -0.0104 |
| `eigen_columns` (C2_eigen) | 216.03 | -0.058 | 1.481 | -0.0003 |
| `family` (against `eigen_columns`) | 215.94 | -0.092 | 0.590 | -0.0004 |

Three points follow. The N0 core time matters most: the Dulla-based
variant raises the loss by 11.2 % (240.35 pcm; against 212 pcm that is
+0.134, derived here, not an `eval` field, and not of record as a
reading). The replaced columns and the family grouping move it by less
than their own standard errors. The eigen columns, which lack the P7
columns, differ by 0.058 pcm, against a paired standard error of
1.48 pcm. The
backward error of `eigen_columns` over every frequency and replica is at
most 1.06e-13 (at 5.01 rad/s, seed 5), with 0 frequencies above 1e-12.
Before P8a the same variant gave 1.33e-12 at 0.01 rad/s on seed 1 (card,
verifier note of P7b, which predates P8a).

### Region times

The in-model residence times of N0 (`F4.region_times`), against the
numbers of ORNL-TM-728 as quoted on the card (def. D6) and K2:

| Region | N0 (s) | TM-728 (s) | K2 (s) |
| --- | --- | --- | --- |
| core | 9.4 (input) | 9.4 | 8.4 |
| downcomer (with inlet) | 3.174 | 3.6 | |
| lower head | 4.185 | 3.8 | 3.4 |
| upper head | 4.151 | 3.9 | 3.4 |
| external loop (pure delay) | 4.290 | 4.5 | 10.0 |
| circuit | 25.2 | 25.2 | 25.2 |

The head times follow from the P1 volumes divided by `Q`. They exceed
K2's plenum time of 3.4 s by 0.785 s (lower) and 0.751 s (upper). The
loop time is the 25.2 s total less the other four, the same 4.290 s on C2
and C1. `n0_dulla` has core 8.4 s, downcomer 2.836 s, heads 3.740 s and
3.709 s, and loop 6.515 s.

### The gain and phase of K_flow / K_static (fine grid)

`C2_fine` gives the ratio of the primary's kernel to the `flow_off`
kernel, replica mean, on 121 points from 0.01 to 10 rad/s, with the
circulation frequencies `2 pi n / 25.2 s` (n = 1 is 0.2493 rad/s) marked
(`F4.K_flow_over_K_static`). For `births/nu`:

- the gain falls monotonically from 2.240 at 0.01 rad/s to 1.309 at 10
  rad/s (no extremum; `births/src`, `production/nu`, `production/src` the
  same, 2.243, 2.242, 2.245 at 0.01 rad/s and 1.308, 1.309, 1.311 at 10);
- the phase is -0.0104 rad at 0.01 rad/s and -0.166 rad at 10 rad/s, with
  a minimum of -0.2976 rad at 0.316 rad/s and a local maximum of -0.1183
  rad at 2.985 rad/s. The minimum lies 0.27 periods from the first
  circulation frequency (n = 1), so it is not at it. The local maximum is
  at 2.985 rad/s, which is 0.027 periods from the twelfth circulation
  frequency `2 pi 12 / 25.2 s` = 2.992 rad/s. The grid step (0.025
  decades) is 0.69 of a circulation period there, so every grid point
  lies within 0.35 periods of some harmonic and the attribution to
  n = 12 carries no information; the feature is reported as a
  frequency only.

The grid step is 0.025 decades, so a feature narrower than about 6 % in
frequency is not resolved. The other three observables have the same
extrema at the same frequencies (phase minimum -0.2982, -0.2979,
-0.2979; local maximum -0.1183 in all). The gain has no extremum on
this grid.

### The first run and the stop (p8-r1; history, not of record)

The first run of this phase (`00runs/tfm_msre/2026-11-03/p8-r1/`, 12
threads, configs commit `d8e0d71`) stopped for the owner on three values,
all on seed 3 at low omega: F0 at 2.08e-13 against 1e-13, `flow_additivity`
at 1.096e-13 against 1e-13 (variant `heads_plug`), and a backward error
of 1.516e-12 against 1e-12 (at 0.0126 rad/s, with 1.479e-12 on
`tau_loop_minus10`). The F2 to F4 values of that run were the same as
now to the quoted digits (`drho_circ` 216.09 pcm, band 215.77-216.41,
F3 +0.0280, beta^op ratio 0.6895). The card's record (2026-11-03 to
2026-11-05) holds the diagnosis, which is not of record: thread-order
roundoff of the plain-LU path of the near-DC solve and a deflation
vector whose null residual rho0 set the backward error. The owner chose
"Fix the solver first" on 2026-11-05; the repair is P8a (above, "Near-DC
solve and the refined Perron vector (P8a)"), and the P8 limits (F0
1e-13, `flow_additivity` 1e-13, backward error 1e-12) were kept as
preregistered: none was amended. The records `p8-r1` and `p8-diag-*`
stay as history. The rerun `p8-r2` reproduces the P8a records
`00runs/tfm_msre/2026-11-05/p8a-r2/p8_t12/` bitwise in all four cases
except `case_sha256` and `source_sha256`
(`eval/bitwise_vs_p8a_t12.json`: 177, 173, 22, and 24 common arrays in
C2, C1, C2_dc, and C2_eigen).

### Limits

1. The loss is the model's: the network (region kinds, transit times,
   split fractions, loop delay, return fraction) is an input and is not
   verified against a measurement of this deck. The agreement with 212
   pcm (+1.9 %) is one comparison with one measured value, and the
   Dulla-based core time would give 240.35 pcm. The statistical band of
   0.32 pcm does not include the flow-model uncertainty.
2. The columns assume what the operator assumes: a bin's delayed births
   have the static in-bin shape (flow moves them within a bin), and
   precursors are created uniformly in residence time within a plug bin.
   The manifest (`flow.approximations`) lists the bounds: mesh refinement
   (C1 against C2) and eigen against uniform-in-fuel columns for the first,
   the second order of the bin length for the second, the family
   grouping for the family mix. The cross-mesh kernel difference (C1
   against C2, replica means, over 244 points) is at most 8.06e-3
   relative to the absolute maximum, and 7.05e-3 rad in phase
   (`reporting.cross_mesh`), under the cross-mesh floor of 2e-2.
3. The frame effect of the salt speed on neutron rates is neglected
   (salt speed over thermal neutron speed about 1e-4; manifest
   `flow.approximations`). No temperature or density feedback, no
   at-power state.
4. The comparison with TM-728's circulating delayed fraction is
   unchecked as to definition (point 4 of the results), and its ratio is
   only reported.
5. The pooled grouping is the only one with the P7 columns (owner Q35).
   The family variant runs on eigen columns, so its change is read
   against `eigen_columns`, not against the primary.
6. The fine-grid companion is reported only. Its phase extrema are
   counted from the replica-mean ratio of one grid; no statistical
   statement is made on their frequency.
7. Everything ran on owl at 12 threads on the native kernel; no Haswell
   leg of the P8 cases was made (P8a's Haswell leg is in its own record).

## WP5 comparability (P9; local, not CI)

*Deck c2; superseded by c3 for results of record (P12). The values
below stay as they were; the c3 records are in "Deck c3 and the
records of record (P12)" at the end of this note.*

Phase P9 of card TASK-20261012-04 (addendum A2, branch `msre-p9`, code
commit `ace95e4`, base `34bb839`) evaluates the RAPID-comparable scalars
and the RAPID-slow variant of TFM-C P8a on the two static MSRE cases of
P4, `msre_c2_C2.yaml` and `msre_c2_C1.yaml`, so that a later comparison
by the RAPID team reads defined quantities with stated conventions. It is
reported only: no verification threshold, register entry, candidate, or
claim band of either case changes. The definitions and their locators
are in `docs/TFM_NORMALIZATION_ORIENTATION.md`, 12.9 (the manifest holds
them as `reporting.wp5.definitions`); the library and its identities
are in `docs/reference/tfm.md`, "WP5 comparability". Every value below is from
`00runs/tfm_msre/2026-11-12/p9-r1/eval/p9_eval.json` (sha256 prefix
`4347ab81`, script `eval/p9_eval.py` with sha256 prefix `89454dff`,
exit 0, `all_judged_hold` true) or from the manifests named there.
Applicability label: `msr_static_fuel_workflow_verification`. Flowing
fuel has no WP5 quantity (the RAPID-slow model has no flow;
`reporting.wp5` is refused with `operator.flow` and
`operator.delayed_columns`), so none is reported here.

### What changed

1. **Two configs.** `msre_c2_C2.yaml` and `msre_c2_C1.yaml` each gain
   one block after `static_products`:

   ```yaml
     wp5:
       modes: [nu, src]
       detectors: [births, production]
       informative_rule: {gain_max: 2.0e-2, phase_max_rad: 2.0e-2}
   ```

   There is no `overflow_bin_s`: the MSRE cases bind no fixed-source
   kernel, so the overflow-bin sensitivity is not computed; the record's
   status is `not requested (no reporting.wp5.overflow_bin_s)`
   (`wp5.py`, the `ovf` status). The
   rule 2e-2 and 2e-2 rad is the OD-3 claim rule of the TRIGA cases,
   set before any result.
2. **Two keyword-only arguments of `wp5.summarize`.** Before P9 the
   record carried the TRIGA label `solid_fuel_workflow_verification`
   and a headline naming "the R1 case of record" (OQ-P8-4) whatever the
   case. `summarize` now takes `applicability=` and `headline_case=`,
   with those strings as defaults, so TRIGA output is unchanged. The
   workflow passes the run's label and, for an MSRE producer, the
   headline case "the MSRE C2 case of record". The headline therefore
   reads "the MSRE C2 case of record's rapid_slow informative run from
   0.01 rad/s; every other run is "also within the rule", never part of
   the headline", with the OQ-P8-4 citation only beside the TRIGA
   default.

Two judgment calls of the phase, stated openly. First, the headline case
is chosen by the applicability label, not by the config's name, so the
C1 manifest carries the same headline string as C2 (C1 is the cross mesh,
and its band is not a headline). Second, the runs were made on the
worktree with the P9 diff not yet committed (manifest `repo`: head
`34bb839`, 4 tracked files modified); the diff is the commit `ace95e4`.
Clean-clone reruns of C2 and C1 at `ace95e4` are bitwise equal to
`p9-r1` (C1 76 of 76 arrays, C2 80 of 80, `source_sha256` included), so
the uncommitted diff did not change the result.

### Runs of record

Host owl, 12 threads (`run_tfm` pins them), `p9-r1`, all exit 0
(`logs/commands.txt`): C2 and C1 on the native kernel, `C2_haswell` and
`C1_haswell` with `OPENBLAS_CORETYPE=Haswell`, and the TRIGA cases
`triga/{A,R1}`. Wall time (manifests): C2 913.5 s, C1 105.3 s; the owl
load was 14 to 27 during the runs (`logs/commands.txt`), so the times
are not a benchmark.

### Checks

| Check | What it verifies | Limit | Value |
| --- | --- | --- | --- |
| R9.1 | every pre-existing npz array of C2 (64 of 66) and C1 (60 of 62) against `2026-11-05/p8a-r2/{C2,C1}`; `physics_sha256`, V6 values, 20 candidates each, claim arrays | bitwise except `case_sha256`, `source_sha256` | all equal; every new array starts with `wp5_`; config = base plus the block |
| R9.2 | W1-W5, per replica and pooled, both meshes, both kernels | W1 1e-12, W3a 1e-12, W3b 1e-10, W3c 1e-12, W4 1e-12, W5 1e-12 | all hold; none above half its limit; largest W3a 1.81e-13, W5 9.95e-14 (C2 native) |
| R9.3 | `abs(beta_prompt_method / beta^op - 1)`, per replica and pooled | 1e-3 | C2 at most 9.01e-6, C1 at most 7.10e-6 (the two kernels agree to about 1e-13) |
| R9.4 | C2 against C1, per replica: `k`; `k_p`; `l_eff` ratio over the `Lambda_c^op` ratio | 1e-6; 1e-3; 1e-2 | at most 6.7e-16; 1.45e-6; 1.85e-5 (native; Haswell the same to the digits shown) |
| R9.5 | label and headline strings in all four MSRE runs | equal; no `solid_fuel...` string | equal; 0 occurrences |
| R9.6 | TRIGA A and R1 rerun against `tfm_c/2026-11-05/p8a-r2/{A,R1}`; `reporting.wp5` as JSON | bitwise except `source_sha256` | A 79 of 80 arrays, R1 93 of 94, `wp5` JSON equal; the 18 npz files of V5, V9, the four case workflows, `run_noise`, the CI benchmark definitions, and `verify_review` equal to the base except `source_sha256` |

The R9.2 limits are `wp5.IDENTITY_LIMITS` (W5 is the case's
`max_backward_error`, 1e-12). A thin margin would be named to the owner;
none occurs. The Haswell and native npz files are not bitwise equal
(`R9.1`, `*_haswell_vs_native.differing` lists `K` and the backward
errors among others), as with P4's Haswell reruns; only the informative
masks are compared (below).

### Scalars (reported)

Replica means over the five seeds with the standard error in
parentheses; the pooled-operator value follows where it exists. IFP
quantities have no pooled value. C2 is the case of record.

| Quantity | C2 mean (se) | C2 pooled | C1 mean (se) | C1 pooled |
| --- | --- | --- | --- | --- |
| `k` | 0.990649 (2.51e-4) | 0.990649 | 0.990649 (2.51e-4) | 0.990649 |
| `k_combined_ifp` | 0.990830 (1.93e-4) | none | 0.990830 (1.93e-4) | none |
| `k_p` | 0.983833 (2.49e-4) | 0.983833 | 0.983833 (2.49e-4) | 0.983833 |
| `k_d` | 1.03982 (4.94e-3) | 1.03978 | 1.03988 (4.93e-3) | 1.03976 |
| `beta_prompt_method = 1 - k_p/k` | 6.87999e-3 (3.23e-5) | 6.87994e-3 | 6.88018e-3 (3.23e-5) | 6.88020e-3 |
| `beta^op` | 6.87995e-3 (3.23e-5) | 6.87990e-3 | 6.88014e-3 (3.23e-5) | 6.88016e-3 |
| `beta_p3` | 6.87995e-3 (3.23e-5) | 6.87990e-3 | 6.88014e-3 (3.23e-5) | 6.88016e-3 |
| `beta_ifp` | 6.8623e-3 (2.93e-5) | none | 6.8623e-3 (2.93e-5) | none |
| `l_eff`, R-a (s) | 3.18936e-4 (2.95e-8) | 3.18937e-4 | 3.18477e-4 (2.98e-8) | 3.18477e-4 |
| `l_eff`, R-b (s) | 3.13779e-4 (6.14e-8) | 3.13781e-4 | 3.13328e-4 (5.90e-8) | 3.13329e-4 |
| `l_eff`, R-c (s) | 0.10430 (1.42e-4) | 0.11134 | 0.02878 (2.53e-5) | 0.02925 |
| `Lambda_c^op` (s) | 3.18884e-4 (3.09e-8) | 3.18885e-4 | 3.18429e-4 (3.13e-8) | 3.18430e-4 |
| `l_eff/k_p` (s) | 3.24177e-4 (1.06e-7) | 3.24178e-4 | 3.23710e-4 (1.07e-7) | 3.23711e-4 |
| `alpha_rapid` (1/s) | -21.223 (0.0986) | -21.223 | -21.254 (0.0989) | -21.254 |
| `alpha_op` (1/s) | -21.373 (0.0999) | -21.373 | -21.404 (0.100) | -21.404 |
| `alpha_pk` (1/s) | -21.575 (0.100) | -21.575 | -21.606 (0.101) | -21.607 |
| `alpha_ifp` (1/s) | -21.327 (0.0842) | none | -21.327 (0.0842) | none |
| `k/k_p` | 1.006928 (3.28e-5) | 1.006928 | 1.006928 (3.28e-5) | 1.006928 |
| `(k/k_p)(1 - beta^op) - 1` | 4.09e-8 (7.97e-9) | 4.21e-8 | 3.91e-8 (4.58e-9) | 4.46e-8 |

Notes.

1. **`k_d`.** The block `A_pd` has equal prompt-born and delayed-born
   active bin sets in all five replicas on both meshes, and the
   participation-ratio flag reads "resolved in every replica" (5 of 5).
   The `k_d` of record under the TFM-C rule is the pooled-operator
   value, resolved on the pooled operator (owner OQ-P8-5, 2026-10-11):
   1.03978 on C2 and 1.03976 on C1. The replica mean is shown for
   comparison. This is not a stop condition of the card.
2. **`l_eff` readings.** R-a (Laureau Eq. (1), the reading of record,
   `P*^T (A_pp o T_0) P / P*^T A_pp P`) and R-b (`= k_p l_eff`) differ by
   1.6 %. R-c, Eq. (37) of tRAPID as printed, is not a mean and depends on
   the mesh: 0.104 s on C2 and 0.0288 s on C1, a factor of 3.6. It is
   recorded for completeness and not compared across meshes.
3. **`beta_ifp`** and `alpha_ifp` are the same in the two cases because
   the IFP tallies belong to the exports, not to the operator mesh.
4. **Conventions.** `alpha_op` divides by `Lambda_c^op` and multiplies by
   `k` (the k-divided, comparable form); `alpha_pk` is the pole of our
   critical-normalized model. They differ by 0.9 % (`k`'s distance from
   1), and `alpha_rapid` uses the prompt-method beta over `l_eff/k_p`.

### The RAPID-slow variant (reported)

The variant lags the prompt-born columns by `1/(1 + s l_eff)` for every
production type and leaves the delayed-born columns instantaneous
(docs/reference/tfm.md, "WP5 comparability"). The informative rule is the OD-3 claim
rule, applied to the variant against the primary on replica means: every
wp5 observable (births and production, `nu` and `src`) within 2e-2 in
gain and 2e-2 rad in phase.

| | C2 | C1 |
| --- | --- | --- |
| informative run containing 0.01 rad/s | 0.01 to 501.19 rad/s | 0.01 to 630.96 rad/s |
| informative points | 48 of 61 | 49 of 61 |
| `prompt_only` flavor run | 0.01 to 501.19 rad/s | 0.01 to 630.96 rad/s |
| `delayed_only` flavor run | 0.01 to 1e4 rad/s (61 of 61) | 0.01 to 1e4 rad/s (61 of 61) |
| other informative runs | none | none |
| `rapid_slow` against PK (own), largest of six decades | gain 5.1e-4, phase 1.5e-4 rad | gain 5.1e-4, phase 1.6e-4 rad |

The headline of C2 is the first row (the run does contain 0.01 rad/s, so
"no informative band at the low end" does not apply). On C1 the number is
reported and carries no headline weight. Further readings:

1. Every replica has the same run as the mean band in both cases (no
   frequency where a replica differs from the mean band).
2. The partial flavors separate the two simplifications of RAPID: the
   upper end of the band follows the `prompt_only` flavor (the
   exponential lag on the prompt-born columns), and the `delayed_only`
   flavor (instantaneous delayed-born columns, the primary's element
   kernels elsewhere) is informative at all 61 points. The upper end is
   reported as a frequency and is not attributed to a cause beyond that.
3. The largest spreads per decade (C2, replica means; gain, phase in
   rad): 1e-2..1e-1 5.0e-5, 2.2e-5; 1e-1..1e0 9.6e-5, 2.3e-5; 1e0..1e1
   1.8e-4, 2.6e-4; 1e1..1e2 2.7e-4, 3.3e-3; 1e2..1e3 1.6e-2, 3.0e-2;
   1e3..1e4 0.108, 0.068. The phase spread exceeds 2e-2 rad in the
   decade 1e2..1e3, and both exceed it above. The largest single
   spreads are 0.0526 in gain for births and `nu` at 3981 rad/s, and
   0.108 in gain (at 1e4 rad/s) and 0.068 rad in phase (at 5012 rad/s)
   for production and `src`.
4. Intersection with C2's claim band: all 61 points are claimed (the
   cross-mesh rule of P4), 48 are informative, and the run of the
   intersection from 0.01 rad/s is 0.01 to 501.19 rad/s. C1 has no
   claim band.
5. `Lambda_c` as declared by each flavor (C2, replica mean, s):
   primary 3.18884e-4, `rapid_slow` 3.16741e-4, `delayed_only`
   3.16741e-4, `prompt_only` 3.18884e-4.
6. On Haswell the informative masks (`wp5_informative`,
   `wp5_flavor_informative`, `wp5_informative_n_replicas`) equal the
   native ones on both meshes, so the run ends are the same.

Interpretation fixed before the runs: nothing is decided from any of
these values.

### What a later comparison reads

With sha256 (`eval/p9_eval.json`, `criteria.R9.8`):

| Item | Path | sha256 |
| --- | --- | --- |
| C2 manifest | `00runs/tfm_msre/2026-11-12/p9-r1/C2/manifest.json` | `216d6a81...` |
| C2 npz | `.../C2/tfm_kernel.npz` | `de27cc28...` |
| C1 manifest | `.../C1/manifest.json` | `f1428c58...` |
| C1 npz | `.../C1/tfm_kernel.npz` | `350a686d...` |
| definitions (canonical JSON of `reporting.wp5.definitions`, equal on C2 and C1) | the C2 manifest | `42537085...` |
| conventions P4 | `docs/TFM_NORMALIZATION_ORIENTATION.md`, 12.1-12.8 | `8e26ac5d...` (the file as of `34bb839`) |

The `wp5_*` arrays are in the npz files. The values of these files are
the references of the `wp5_*` arrays only: the other arrays stay
referenced by `2026-11-05/p8a-r2/{C2,C1}`. No RAPID or Mines material
beyond the locators in `wp5.WP5_DEFINITIONS` was read.

The following P8 and P7a quantities are listed beside, with no
RAPID-slow counterpart, because the model has no flow: `drho_circ`
(replica mean 216.09 pcm) and `beta^op` flow over static (0.6895, se
1.38e-4), both from `00runs/tfm_msre/2026-11-06/p8-r2/eval/p8_eval.json`
(sha256 `9e2488ee...`; "Flowing fuel (P8)" above), and the P7a
delayed-born columns, `00runs/msre-p7a-r1-exports/seed{801,802}/
manifest.json` (sha256 `84543ce3...` and `af868e08...`).

### Limits

1. The RAPID-slow variant is a model of the RAPID slow-transient
   equations as read in 12.9; the comparison with RAPID's own output is
   the RAPID team's. No flowing or at-power claim is made.
2. `k_d` is above 1 (1.040) and has no check against a measurement;
   it is the spectral radius of a block of the operator, reported.
3. The overflow-bin sensitivity of `l_eff` is not computable on these
   cases (no fixed-source binding exists for the MSRE exports).
4. Runs on the native and Haswell kernels only; owl ran under load, so
   wall times are indicative.
5. The test results of the phase are not part of this record.

## Time-binned kernels (P10a; local, not CI)

*Deck c2; superseded by c3 for results of record (P12). The values
below stay as they were; the c3 records are in "Deck c3 and the
records of record (P12)" at the end of this note.*

Phase P10a of card TASK-20261012-04 (addendum of 2026-11-11, A4; branch
`msre-p10a`, code commit `0e1b927`, base `a26c1ea`) produces the
continuous-energy (CE) fixed-source kernels of deck c2 on the meshes C2
and C1, with the P2 time edges, on the cluster build of record
(`necluster`). Their t = 0 source is the union of the final banks of
the five P3 replicas, regenerated on the cluster because P3's state
points were released on 2026-11-02. P10a makes the kernels and checks
them (RB1 to RB4, TK1 to TK6, CT1 to CT4); binding them in static cases
is P10b. The kernels are verification and surrogate artifacts of the
static fuel: no flowing, at-power, feedback, or measured-noise claim is
made, and a fixed-source binding is still refused with `operator.flow`
and with `operator.delayed_columns`.

Records are `00runs/tfm_msre/2026-11-13/p10a-r1/` (`eval/p10a_eval.json`,
sha256 prefix `df7a8628`) and the sync-backs
`00runs/msre-p10a-r1-{banks,exports,runs,meta}/` and
`00runs/msre-p10a-pilot-r1-{exports,runs}/`. Every value below is from
these files unless it names another source. The pilot is not of record.

### Subcommands

`time-kernels banks|generate|run|export|coverage` (`--help` on each; the
usage text is in `docs/reference/msre_tfm_tools.md`, "Time-binned kernels").

1. `banks` (a worker): RB1 to RB4 on the five bank reruns. The four XML
   inputs and the eigen spec of each rerun equal P3's byte for byte;
   the delayed-born sites (E, wgt, delayed_group, in bank order) equal
   the P7a bank arrays bitwise with the counts 680, 662, 699, 660, 691;
   `source_present` 1, the opt-in attribute 1, 1e5 sites; `source.h5`
   holds the five banks in seed order at t = 0 with every other site
   field preserved (read back). `tk_banks.json` is written last. Exit 1
   when a check fails (a stop for the owner).
2. `generate` (owl): the fixed-source run directory. The deck c2
   geometry and materials are byte copies. Settings: run mode fixed
   source, `create_fission_neutrons` false, the file source
   `source.h5`, the opt-in line. Tallies with the collision estimator,
   on each of C2 and C1: `[MeshBorn, Mesh, Time]` with the 72 edges
   of `time_edges(-8, -1, 10)` (the first edge is 0) and `[MeshBorn, Mesh,
   LifetimeMoment(2)]`, both of nu-fission. Globally: `Time` with
   `time_edges(-9, -1, 40)`, `LifetimeMoment(2)`, both filters
   together, and (n,2n), (n,3n), (n,4n). Budgets: `pilot` 1e5 x 20
   (seed 900), `production` N/100 x 100 (seeds 901 and 902).
3. `run` (a worker): as `eigen run`, with the projection check of CT2
   (`--cap-s`, `--prior-wall-s`, `--project-from`). Exit 3 when the
   preflight or the check refuses.
4. `export` (one mesh): `tfm_msre_time_kernel.npz` and `manifest.json`
   with TK1, TK2, TK4, TK5 and the no-kernel share preview.
5. `coverage` (owl): the histories per seed from the pilot. The model
   is that of `tools/tfm_c.py` (the TRIGA coverage preflight): the
   eigenvalue-run proxy slope over replica subsets, a floor for
   columns that hold no union-bank site, and the measured pilot share.
   N is the smallest multiple of 1e6 that projects the worst replica
   to at most 0.8 x 1e-3 and is not below 1e7.

The kernel layout is the TRIGA CE kernel's on a cylindrical mesh:
`A` (dest, born, time bin), `M` (moment, dest, born), `hist_B`,
`global_moments`, `time_bin_moments_B`, the two time-edge arrays,
`mesh_dims` (nr, nphi, nz) and `mesh_origin`. The normalization is per
source particle with the union-bank birth distribution `s`, as the
eigenvalue exports (`M[d, b] = s_b G[d, b]`).

### The reader and the binding

`src/msrnoise/tfm/readers.py` registers the producer
`('TFM-MSRE P10', 'ce fixed-source kernel', 1)` (label
`tfm_msre_time_kernel_v1`, spec `msre_tk_spec.json`), with its layout
reader and the P2 edge check (each edge within 1e-14 relative of
`time_edges`, 0 exactly). `bind_fixed_source` and
`bind_fixed_source_set` accept it beside the MSRE eigenvalue exports
on its `mesh_key`. The provenance chain requires the named build
`necluster` (a kernel naming `p7b2` is refused), a fixed-source run
with `create_fission_neutrons` false, and a t = 0 file source with its
sha256. The binding adds `msre_named_build`: the kernel's build name
equals that of every replica; there is no build link.

### Runs of record

1. Owner ruling on the worker libraries (2026-11-12 on the card; the
   per-job file records 2026-11-13). Original rule, P3's SH1 (i), applied
   at every run by A4.2: the runtime libraries equal those of the first
   worker P3 used (digest `d06542c5`). On all 12 workers the system
   libraries (glibc 2.34-290.el9, libaec 1.1.7-2.el9) were updated on
   2026-11-04 and the digest read `beff42bf`, so no worker qualified.
   Owner decision: accept the update as matching, for P10a; a mismatch
   in RB2 would stop for the owner. The rule is recorded in
   `meta/jobs/<job>/sh1_ruling.json` of every job; the executable,
   libopenmc sha256, and printed commit pins were still checked.
   The owner declined the other two options on the card: (b) keep the
   rule, which stops every job, and (c) generate new banks.
2. Bank reruns: five jobs on workers 1 to 5, walls 3294 to 3415 s
   (`run_info.json`), against the projections of 3159 to 5444 s
   under the 9000 s limit of CT1. RB1 to RB4 pass for all five seeds.
   RB2 is bitwise for E, wgt, and delayed_group of the 3392
   delayed-born sites (of 500000), so the library update did not
   change those fields there; positions, the other fields, and the
   prompt-born sites were not compared. `k_combined` (RB3, reported)
   differs from P3's by between 5e-15 and 4.1e-14 absolute (at most
   9.0e-11 of the combined sigma). The cause was not examined; the
   order of the tally reduction is a candidate.
   `source.h5` holds 500000 sites, 3392 of them delayed-born, in 296 of
   the 298 fueled C2 bins and in 84 C1 bins, none outside; its sha256
   is `1904e8ef...`. The record `tk_banks.json` has sha256
   `900943d2...`. The banks job ran on worker 1.
3. Pilot (seed 900, 2e6 histories, worker 0): wall 142.8 s, peak
   resident memory 1.147e9 B (limit 16 GB); the pilot kernels pass TK1,
   TK2, and TK4. The A4.6 rule is recorded as "recorded; above, the
   operator stops (the tool does not refuse)": the tool writes the peak
   against the limit (`within_limit`) and does not stop a run above it.
4. Coverage (`coverage/coverage.json`, sha256 prefix `b27e6f7c`): the
   proxy exponent is 1.334; the pilot's no-kernel share of the five
   replicas on C2 is 7.10e-4 to 7.28e-4. The required histories are
   1.83e6 to 1.86e6 per replica (worst 1.863e6), below the floor, so
   N = 1e7 for each seed. CT2: the projected 653.0 s per seed is under
   3 h; the cap is 816.25 s.
5. Production: seeds 901 (worker 0) and 902 (worker 1), 1e7 histories
   each, 100 batches, walls 647.4 s and 645.3 s, exports of C2 and C1.
   The phase used 5.115 worker-hours of the 20 allowed (CT3: the sum
   over the nine jobs of finished minus started, from
   `00runs/msre-p10a-r1-meta/jobs/*/logs/{started,finished}_utc.txt`)
   in 1.279 h of calendar time against 48 h (CT4: 00:53:16Z, the first
   bank launch, to 02:10:01Z, seed 902 finished, same files).

### Criteria and values

| item | criterion | value of record |
|---|---|---|
| RB1-RB4 | as above | pass, seeds 1-5 |
| TK1 | sum over time bins = M0 within 1e-12 | pass x4: per element at most 1.65e-15, global at most 5.72e-15 |
| TK2 | moments inside the bin bounds within 1e-10 | pass x4: no violation, the closest signed excess is -1.58e-6 |
| TK3 | no-kernel share of every replica at most 1e-3 | pass x4: C2 1.10e-4 (901) and 1.04e-4 (902); C1 5.7e-6 and 6.3e-6 |
| TK4 | born support = bins holding source sites; and the reader's orientation statistic (item 2) | pass x4 on the support rule: 296 of 296 (C2), 84 of 84 (C1); orientation: see below |
| TK5 | reported | below |
| TK6 | `python -m msrnoise.tfm` and the set binding | exit 0 for all four kernels, on the cluster and on owl; `bind_fixed_source_set` passes on both meshes |

1. TK2 uses the signed excess outside the bounds relative to the bin
   value; every entry is negative, that is, inside (per element,
   globally, per time bin).
2. TK3 for the pooled set (`set_binding`): at most 4.55e-5 on C2 and
   2.02e-6 on C1; pooled containment at most 9.8e-16 on C2 and 8.8e-16
   on C1.
   Site binning (M4, card TASK-20261124-03 P5; owner decision
   2026-11-24, question OQ-12 (a); no code change). The tool assigns a
   site to the bin with `e[i] <= v < e[i + 1]` on every axis
   (`searchsorted`, side right): an interior edge goes to the upper bin,
   and a coordinate on the last edge is outside. OpenMC's cylindrical
   mesh (`lower_bound_index`, at `tfm-tallies` `93628b560`) puts an
   interior edge in the lower bin on every axis, the first edge in bin 1
   and the last edge in the last bin. The two rules differ only for a
   coordinate on a grid line. `site_bins` and the TK4 record's
   `definition` state both.
   TK4 has two parts. The support part compares support sets only: on
   C1 the born-support set equals the destination-support set (84 and
   84), so it alone does not detect an exchange of the destination and
   birth axes there (on C2 the exchange fails it: born 296,
   destination 298). The orientation part (P10a-h) applies the
   reader's statistic, `msrnoise.tfm.validate._transposition_mesh`, to
   M0 (destination, born): births are `rowsum(M0)` normalized to unit
   sum, the production per birth of a column is its sum over
   destination divided by its births, and the part fails when more
   than 1% of the active columns (births > 0) have a production per
   birth above 3 (the reader's `PROD_PER_BIRTH_FRAC_MAX` and
   `PROD_PER_BIRTH_LIMIT`). The export manifest carries it as
   `tk_checks.TK4.orientation` (the statistic, the largest production
   per birth, the active columns, the limits, and the reported
   reading on the exchanged matrix); `tk_checks.TK4.pass` is the
   conjunction of both parts. The export and the reader now apply one
   rule. The export check also fails a matrix with no active column
   (`n_active_columns >= 1` is required), which the reader does not
   refuse.
   Post-results decision (GROK-20261113-01, REV-0e1b927-03; owner
   2026-11-13, "harden TK4 now", then "(a) Use the reader's
   statistic"). The original rule, fixed before any evaluation,
   compared the production per source-site share with the same
   constants. Its first result (record
   `00runs/tfm_msre/2026-11-13/p10a-h-r1/`, `rejudge.json` sha256
   `9c501b30...`): the six stored exports passed, but the exchanged
   C1 kernels also passed (fraction 0; exchanged production at most
   1.20-1.25), because a converged fission source makes the
   production per source share flat at about k. The owner ruled
   2026-11-13 for the reader's statistic (births from `rowsum(M0)`).
   Declined: (b) a flatness test against the source weights with a new
   owner-set tolerance, and (c) documentation only.
   Result (record `00runs/tfm_msre/2026-11-13/p10a-h-r2/`,
   `rejudge.json` sha256 `6bd9a223...`): the stored kernels were
   re-judged from their arrays, not re-exported, and the records of
   P10a are unchanged. All six stored exports pass (fraction above 3
   equal to 0; the largest production per birth 1.40 to 1.55 on
   seeds 901 and 902, 1.377 on pilot900_C1, and 2.956 on pilot900_C2,
   close to the limit 3 and therefore the thinnest margin). The
   dest/born exchange of each fails the orientation part, with
   fractions 0.135 to 0.190 against the limit 0.01 (C1 exchanges 0.167
   to 0.190, on the orientation part alone, where the support sets
   coincide; C2 exchanges 0.135 to 0.145).
3. TK5 (reported). Against the five P3 exports the consistency z of the
   global first moment is +0.46 (901) and -0.87 (902) on C2, +0.35 and
   -0.66 on C1; of the second moment +0.08 and -1.94 (C2), +0.06 and
   -1.49 (C1); of the dominant element -0.14 and -0.51 (C2), -0.57
   and -0.29 (C1). At and above 1 ms (edge 1e-3 s) the share of the
   mass is 0.0445 (901) and 0.0444 (902), and of the first moment 0.192
   in both; on TRIGA the card gives 0.4 to 0.5 % of the mass and 14 to
   16 % of the first moment (A3), so the share is larger here, as
   expected. Per source neutron: (n,2n) 4.87e-3, (n,3n) 5.3e-8 (both
   seeds), (n,4n) 2.1e-11 and 1.8e-11.
4. TK6 on owl reads the chain files as missing, so the deck and
   cross-section compatibility checks are `warn` there. On the
   cluster the kernels' chain verified (`chain_verified` true) and the
   deck and cross-section compatibility checks pass, but
   `provenance_chain` is `warn` on all five P3 exports there too: their
   run root was deleted on 2026-11-02. Their chains cannot be verified
   on either host; their digests were checked when P3 ran.
5. The refusal of a kernel that names the build `p7b2` is a synthetic
   test, not a run of record.

### Judgment calls

1. J12 (dropped). The plan was to run the bank reruns from an archive
   of master `a26c1ea` and the rest from the P10a commit. After the
   owner's ruling every run, the bank reruns included, used the
   archive of `0e1b927` (sha256 `7e14e41e...`, recorded in each record).
2. J13 (fixed before any run). The sync-back caps of A4.7 (runs and
   meta 3 MB) skip the state points, `summary.h5`, and the copies of
   `source.h5` by design. These are verified on owl by sha256 against
   owl's identical copies (the generated run directories and the bank
   record), the precedent of P7a's PB2. `sha256_check/sha256_check.json`:
   1623 files verified, 0 missing, 0 mismatch; 11 files stay on the
   cluster (28 `__pycache__` files not compared). The `SHA256SUMS` of
   the run tree has sha256 prefix `52c842bb`.
3. The pilot is not of record (spec `of_record` false) but is judged on
   TK1, TK2, and TK4 and its memory is recorded.

### What stays on the cluster

By Q55 the production state points, the pilot state point, and the
`summary.h5` files, and the five bank-rerun runs' `summary.h5`, stay on
the cluster until P10b has landed; the five bank state points are on
owl (`00runs/msre-p10a-r1-banks/`, checked by sha256, 7 of 7 files).

### Limits

1. The kernels describe the static MSRE fuel with the neutron
   history of one regenerated bank set. They carry the MSRE
   verification labels and no result about flowing fuel.
2. The time edges end at 0.1 s (Q52). TK1 would have shown production
   later than that; none was found (missing share at most 5.72e-15).
3. TK6 does not verify the provenance chain of the P3 exports, on owl
   or on the cluster (item 4 of the values).
4. The test results of the phase are not part of this record.

## Binned static kernels (P10b; local, not CI)

*Deck c2; superseded by c3 for results of record (P12). The values
below stay as they were; the c3 records are in "Deck c3 and the
records of record (P12)" at the end of this note.*

Phase P10b of card TASK-20261012-04 (addendum of 2026-11-11, A5; branch
`msre-p10b`, implementation commit `4d79f12`, base `dc64274`) binds the
P10a time-binned kernels in a second pair of static MSRE cases and
reports what they change against the two-moment form. The P4/P9 cases
`msre_c2_C2.yaml` and `msre_c2_C1.yaml` stay the cases of record and the
static twin of P8 (owner Q54, answered yes: replacing the primary would
move the F0 reference of P8). The new pair is never substituted into P8.
No line of `src/` changed. Every value below is from
`00runs/tfm_msre/2026-11-13/p10b-r1/eval/p10b_eval.json` (sha256 prefix
`8a7b0ca5`; script `eval/p10b_eval.py`, sha256 prefix `98983fd8`, exit
0, `all_judged_hold` true), the four run manifests beside it, or
`logs/SHA256SUMS` (sha256 prefix `69ac6bd2`). Applicability label:
`msr_static_fuel_workflow_verification`.

### The cases

1. **Files.** `configs/tfm/msre_c2_C2_binned.yaml` and
   `msre_c2_C1_binned.yaml` (file sha256 prefixes `514287ab` and `fed04708`,
   from the eval's `configs`) and the register
   `configs/tfm/registers/msre_c2_binned.yaml` (sha256 prefix `13962c7c`),
   written and pinned in both cases before the first run. Re-pin after the
   record (owner, 2026-11-14, "Fix and re-pin both", GROK-20261114-04;
   declined: "Docs only, keep pins" and "Fix only the compare.py path bug",
   recorded on the task cards TASK-20261012-04 and TASK-20261114-01; the
   question did not state that a re-judgment of the void RC record from the
   current tree then fails V-C1, see VOID_NOISE.md, level c). The record ran
   under these digests. The `kernel-form` entry's `cause_hypothesis` is
   qualified (the P4 text is kept; in the binned cases the primary's element
   kernels are `binned_moment>two_moment`, no exponential or gamma variant
   runs, and the case's kernel-form systematic is binned against `two_moment`).
   No `id` or `match` changed. The register is now `208e50db`, the C2 and C1
   files `25819fa2` and `ba0e9c1f`, and the loader `sha256` `f91be2d9` and
   `e071c95c` (old `12af3c91`, `1096c023`); `physics_sha256` (`9e696839`,
   `ed035cb5`) is unchanged. Evidence that the re-pin changed no value, old
   tree against new tree (a rerun of C1 on the old and the new tree in one
   environment, and the stored candidate lists reconciled against the new
   register): the C1 `tfm_kernel.npz` is bitwise equal except `case_sha256`,
   and the candidates and unused entries are identical (`00runs/tmp/grok1114c/
   implementer/1/repin/compare_all.json`, `ea2_reconcile.json`). It is not a
   comparison with the stored arrays. The rerun used 6 threads, the record
   12. Against the record, every numeric array except the backward-error
   arrays agrees within 2.84e-10 relative to its abs-max (largest
   `stats_K_pooled_minus_mean_over_se`); the backward-error arrays,
   roundoff residuals of the solves, differ by up to 1.09
   (`backward_error_variant_family`). Old against new on the same host and
   threads is bitwise except `case_sha256`. The arrays of record are not rewritten and keep the old digests; the tests
   separate the two sets.
2. **Binding.** `source.fixed_source` is the P10a set of the case's mesh
   (seeds 901 and 902, `p10a_ce_C2` or `p10a_ce_C1`, one sha256 per
   kernel). The C2 case also binds the C1 set under
   `reporting.cross_mesh.fixed_source`; that set feeds the cross-mesh
   operator only, not the primary, the variants or the kernel check.
3. **Kernel policy.** The primary is `binned_moment>two_moment`: the
   P10a histogram with one linear in-bin tilt per element, and
   `two_moment` on elements without a fixed-source tally. The variants
   are `two_moment` (P4's primary), `binned` (`binned>two_moment`),
   `family` and `blind`; the last two inherit the primary's policy.
4. **Thresholds.** Every V6 threshold is P4's. New: the kernel check
   with bands 1e-4 for omega up to 10 rad/s and 2e-3 up to 100 rad/s
   (TRIGA's limits, owner Q56: judged here although unprobed on the
   MSRE, a failure to stop for the owner), `no_kernel_share_max` 1e-3,
   and `reporting.wp5.overflow_bin_s: [1.0e-3, 1.0e+0]`.

Run (owl, 12 threads, native and with `OPENBLAS_CORETYPE=Haswell`):

```bash
OMP_NUM_THREADS=12 OPENBLAS_NUM_THREADS=12 .venv/bin/python -m msrnoise.workflows.run_tfm configs/tfm/msre_c2_C2_binned.yaml --output-dir 00runs/<fresh-dir>
```

The kernels are read from `00runs/msre-p10a-r1-exports/` (paths
relative to the config). All four runs exit 0 (`logs/commands.txt`);
manifest wall times: C2 native 3273 s, C1 native 182 s.

### Judgment calls

Set before any run and listed openly; none was changed after a result.

1. J1. The cross-mesh operator of the C2 case is
   `binned_moment>two_moment` on the C1 set, as in the TRIGA R1 case.
2. J2. P9's variants `exponential`, `gamma` and `two_moment_own` are
   dropped for the card's list, and with them the `shape_source`
   systematic; the `kernel_form` systematic now compares the primary
   with `binned` and `two_moment`.
3. J3. `lambda_conventions.eigen_variant` is `two_moment`, P4's primary
   operator, as in the TRIGA R1 case.
4. J4. The register is P4's, entry for entry, plus the hypothesis
   `binned-vs-two-moment` with the match `{comparison: none}`. No
   comparison of the case sets the primary against the variant (the
   variant enters only the `kernel_form` systematic), so the entry
   registers no candidate and is unused in all four runs.

The runs were made from the worktree at `dc64274` with the three new
files not yet committed (`logs/commands.txt`). The committed files are
byte-identical to the ones run: their sha256 values equal those in the
eval's `configs`.

No criterion or limit was amended after the results.

### Checks

| Check | What it verifies | Limit | Value |
| --- | --- | --- | --- |
| B1 | every V6 gate, both cases, both kernels, kernel check by band | P4's limits; 1e-4 (up to 10 rad/s), 2e-3 (up to 100 rad/s) | all pass, exit 0. Kernel check C2 1.29e-5 and 3.07e-4, C1 1.28e-5 and 3.10e-4 (native) |
| B2 | the `two_moment` variant against the P9 primary (`p9-r1/{C2,C1}` and `_haswell`), K per replica and k | 1e-13 K-relative; k bitwise | 0.0 for all five replicas, k bitwise, four runs |
| B3 | register | 0 unregistered | 20 candidates per run, 0 unregistered (12 `kernel-form`, 8 `C2-lambda-vs-ifp` or `C1-lambda-vs-ifp`) |
| B4 | W1-W5 and bound C1 | W1 1e-12, W3a 1e-12, W3b 1e-10, W3c 1e-12, W4 1e-12, W5 1e-12; C1 1e-3 | all hold; largest W3a 1.81e-13, W5 9.84e-14 (C1 native; 9.96e-14 on C1 Haswell, from `wp5_backward_error`); bound C1 at most 9.01e-6 (C2) and 7.10e-6 (C1) |
| B4 | C2 against C1 per replica (R9.4): k, k_p, l_eff ratio over Lambda_c ratio | 1e-6; 1e-3; 1e-2 | at most 6.7e-16; 1.45e-6; 1.89e-5 (native) |
| B6 | `p9-r1`, `p4-r1`, `p4-r2`, `p8a-r1`, `p8a-r2` record files; P9 configs and register | unchanged | 274 files unchanged; three files byte-equal to the base |

The no-kernel share is 4.55e-5 (C2) and 2.02e-6 (C1) against 1e-3. The
kernel-check value in the eval's gate list (0.153 C2, 0.155 C1) is the
largest over the two bands of max_rel divided by rtol (3.07e-4/2e-3 and
3.10e-4/2e-3), with limit null; the judged values are the two band
maxima. The check is not judged above 100 rad/s. The manifests report
it on the full grid per decade (pointwise relative differences; key
`reported_full_grid_per_band` under `verification.gates.kernel_check`,
`per_replica`); the largest over replicas and observables is 3.07e-4,
1.17e-2 and 1.23 in 1e1..1e2, 1e2..1e3 and 1e3..1e4 for C2, and
3.10e-4, 1.02e-2 and 0.710 for C1. Haswell against native: the largest
relative difference of K is 1.40e-15 (C2) and 2.49e-15 (C1).
On an unclipped histogram element the two-moment operator of this check
is built from the same fixed-source moments, and its declared mean is
the element's M1/M0, so the kernel and the check agree through the first
moment by construction; what the bands see is the second-moment
mismatch and the clipped elements. A clipped element is one whose mean
could not be reached within the tilt, and the clipped counts in the
manifests are those elements.

### Reported results (B5)

KF(band) is the largest, over the closed decade, of
|K_two_moment - K_binned_moment| over the largest |K_binned_moment|
(replica means), per observable. The reading was fixed before the runs:
the two-moment form is adequate in a decade where KF < 2e-3 (P4's
floor), otherwise it "differs by KF". Headline observables are
births and production with modes `nu` and `src`.

| Decade (rad/s) | KF, C2 | KF, C1 | Reading |
| --- | --- | --- | --- |
| 1e-2..1e-1 | 1.25e-6 | 2.19e-7 | adequate |
| 1e-1..1e0 | 6.89e-6 | 1.33e-6 | adequate |
| 1e0..1e1 | 9.23e-5 | 2.04e-5 | adequate |
| 1e1..1e2 | 1.54e-4 | 5.85e-5 | adequate |
| 1e2..1e3 | 3.55e-4 | 3.86e-4 | adequate |
| 1e3..1e4 | 1.42e-2 | 1.43e-2 | differs by KF |

1. The two-moment form agrees with the binned kernels below 2e-3 from
   1e-2 to 1e3 rad/s, at most 3.86e-4. Over all 64 observables the
   maximum in 1e2..1e3 is 8.06e-4 (C2) and 8.30e-4 (C1), also below
   2e-3. The adequate mark, the 3.86e-4, and these two figures are KF:
   the maximum over the decade of the difference over the largest
   |K_binned_moment|. The kernel check's pointwise full-grid maximum in
   1e2..1e3, over replicas and observables, is 1.17e-2 (C2) and 1.02e-2
   (C1) (above), a different comparison with a different denominator.
2. In 1e3..1e4 rad/s the two forms differ by 1.42e-2 (C2) and 1.43e-2
   (C1) on the headline observables, and by 4.30e-2 and 4.44e-2 over
   all 64.
3. K against its own point kinetics on the binned primary (X10's
   metric), beside P4's two-moment values:

   | Decade (rad/s) | C2, P10b | C2, P4 | C1, P10b | C1, P4 |
   | --- | --- | --- | --- | --- |
   | 1e2..1e3 | 0.356-0.359 % | 0.338-0.341 % | 0.351-0.353 % | 0.326-0.328 % |
   | 1e3..1e4 | 3.165-3.339 % | 2.996-3.156 % | 3.123-3.293 % | 2.90-3.06 % |

   (P4 values from the eval's `X10_P4_values`.)
4. Claim band C1 against C2 on replica means: all 61 frequencies
   (0.01 to 1e4 rad/s) are claimed under the 2e-2 rule; the largest
   gain spread is 1.18e-3 and the largest phase spread 9.5e-4 rad
   (largest per decade, in the 1e2..1e3 and 1e3..1e4 decades). The
   kernel term `se_ker`, on the four headline observables, is below
   1.1e-4 of the largest |K| mean on C2 and below 8.8e-5 on C1 in
   every decade; against the replica standard error it is 0.80 (C2)
   and 0.65 (C1) in 1e2..1e3, and 3.38 (C2) and 4.01 (C1) in
   1e3..1e4. Over all 64 observables (manifest arrays
   `stats_band_se_ker`, `stats_band_se_ker_over_se_rep`) the share is
   at most 1.2e-4 (C2) and 1.1e-4 (C1), and the ratio 1.33 and 1.01 in
   1e2..1e3 and 4.89 and 4.95 in 1e3..1e4.
5. Overflow bin [1e-3, 1] s (O0 to O3, orientation 12.9). The share of
   the weighted histogram mass at and above 1 ms is 0.0470 (C2) and
   0.0469 (C1), and of the O0 first moment 0.198 for both. The ratio of
   `l_eff` under each reading to the replica's own `l_eff` (reading R-a;
   replica 1): O0 1.0088, O1 0.956, O2 74.5, O3 0.853 (C2); 1.0089,
   0.956, 74.5, 0.853 (C1). The five replicas agree to the digits
   shown; the per-replica values are under
   `overflow.readings_per_replica` in the eval. The O2 time, 0.5005 s,
   is the midpoint of `[1e-3, 1]` and lies past the last histogram edge
   at 0.1 s; the upper bound `hi` is not required to fall on an edge,
   and only `lo` is located on one.
6. RAPID-slow band (first informative run containing 0.01 rad/s): C2
   0.01 to 501 rad/s, the same as P9's; C1 0.01 to 501 rad/s against
   P9's 0.01 to 631 rad/s (48 against 49 points).

### Compatibility warning

The compatibility check reports `warn` on the primary and on the
cross-mesh binding, in all four runs: the P10a kernel manifests carry
the cross-section and deck hashes of the replica set (cross sections
`2789cb61`, deck `766071a3`), but the P10a reader does not put them into
the kernel's provenance, so the check cannot compare them and cannot
refuse a kernel made from another deck. The hashes were compared by
hand and match the P3 exports' (verifier's check, review r1 of P10b).

### Limits

1. The binned kernels are one regenerated bank set at two seeds
   (N = 1e7 each, the coverage floor, P10a); the kernel term is their
   spread of two.
2. The kernel check was unprobed on the MSRE before this run; it
   passes at TRIGA's limits.
3. Static fuel only: the cases refuse `operator.flow` and
   `operator.delayed_columns`, and no flowing or at-power claim is made.
4. The P10a production state points stay on the cluster until this
   phase has landed (Q55).
5. The test results of the phase are not part of this record.

## Salt variants of c2 (P11a; local, not CI)

Phase P11a of card TASK-20261012-04 (addendum of 2026-11-20, finding B3
of TASK-20261120-02; branch `msre-p11a`, code commit `470baef`, base
master `2ec05de`) writes four salt variants of deck c2 and teaches
`tools/tfm_msre.py` to take them. It runs no transport and changes
nothing under `src/`. P11b (transport on the cluster, stage 1 and stage
2) and P11c (the flowing cases and the impact record) follow; until
they are made, no k, beta, or kernel value of a variant exists, and
this section reports none. The deck of record stays c2.

### The finding

The salt of c0, and so of c2, was read in P0 as a fluorine-deficient
composition (section "The decks c0, c1, and c2": LiF-BeF2-ZrF4-UF4 =
74.654-22.453-2.329-0.564 mol%, fluorine 0.61% below stoichiometric).
The origin is now reconstructed. Material 11 of c0 equals
CoreForge's default salt, built with the mixing it used before commit
`22125fc` (2026-09-24, "Fix bug with MSRE salt mixing"), in which the
compound mole fractions were passed to `Material.mix_materials` as
atom-fraction weights, with two changes:

1. every uranium nuclide fraction multiplied by exactly 1.55, and
2. every other nuclide multiplied by s = 0.9991296248071954 (the
   renormalization).

The record `salt_record.json` (`SF1`) gives the uranium atom fraction
0.0024490 in c0 against 0.0015800 in the pre-fix default (ratio
1.5499999999999996), and the route's maximum relative deviation from
c0's 13 atom fractions, 2.61e-16 (the card's probe reads 0.0; the
record is quoted). The extra uranium carries no fluorine. Mixing the
four stoichiometric compounds gives a stoichiometric fluorine count
whatever the weights, so the whole shortfall, F/F_stoich = 0.9938848
(`SF1`), comes from the unfluorinated extra uranium (card SF2). This
supersedes the reading of finding B3 that the deficit is an artefact of
the mixing convention: the pre-fix mixing alone is stoichiometric
(variant Sp below, F/F_stoich = 1 within 1.1e-16).

The ORNL compositions are all sets of compound mole fractions with full
fluorination and no extra uranium (card SF6: OSTI 1617123, nominal
65.0/29.2/5.0/0.8 mol%, and at criticality 64.88/29.27/5.06/0.79 mol%;
ORNL-TM-728 Table 2.1 for the design salt, which is c1's material 11).
The owner's choice of 2026-10-13 ("c0 salt exactly, 922 K"; declined "c0
salt, F balanced") was made before this was known. P11 does not reverse
it; it measures what it costs.

### The variants

All variants keep c2's geometry, settings, tallies, and plots byte for
byte, and every material but 11 and 32. Material 11 stays at 922.039 K,
with c2's attributes and nuclide order; material 32 (the sample basket)
is rebuilt by the CR5 volume fraction 0.1292957219416082 from the
variant's own salt. Uranium isotopics are CoreForge's (31.355 wt%
U-235, w234 = 0.0089 w235, w236 = 0.0046 w235) and lithium is Li-7 at
99.995 wt% in every variant, so the isotopics do not change along the
path. The variants form a path, not additive effects: each step is its
own difference, and S0 to Sa is the total.

| id | generator `--variant` | material 11 | step isolated |
|---|---|---|---|
| S0 | `c2` | c2's (control; existing records) | none |
| Sc | `c2-sc` | S0 with F-19 raised to Li + 2 Be + 4 Zr + 4 U; every non-F number density equal to S0's | the missing fluorine, S0 to Sc |
| Sp | `c2-sp` | CoreForge's pre-fix default, 2.3275 g/cm^3, no extra uranium | the extra uranium, Sc to Sp (with the mass density back at 2.3275) |
| Sa | `c2-sa` | CoreForge's post-fix default (`22125fc`), 2.3275 g/cm^3: the benchmark salt at criticality | the mixing convention, Sp to Sa |
| Sb | `c2-sb` | the post-fix mixing at the ORNL nominal 65.0/29.2/5.0/0.8 mol%, 2.3275 g/cm^3 | rounding to the nominal, Sa to Sb |

Number densities, from `salt_record.json` (`SF7`; `p11a-r2/`). The
mass density of S0, Sp, Sa, and Sb is 2.3275 g/cm^3 to 16 digits; Sc's
is 2.337493 g/cm^3 (variant record `corrections.json`, 2.337492983926193).

| variant | atoms/(b cm) | U-235 (atoms/(b cm)) | F/F_stoich | metals Li/Be/Zr/U (%) | U-235 (wt% of salt) |
|---|---|---|---|---|---|
| S0 = c2 | 0.090983 | 7.0472e-5 | 0.993885 | 74.654/22.453/2.329/0.5641 | 1.1817 |
| Sc | 0.091300 | 7.0472e-5 | 1 | 74.654/22.453/2.329/0.5641 | 1.1767 |
| Sp | 0.092138 | 4.6043e-5 | 1 | 74.804/22.498/2.334/0.3643 | 0.7721 |
| Sa | 0.083218 | 8.4242e-5 | 1 | 64.880/29.270/5.060/0.7900 | 1.4127 |
| Sb | 0.083286 | 8.5454e-5 | 1 | 65.000/29.200/5.000/0.8000 | 1.4330 |

Sa's 1.4127 wt% sits beside the benchmark's 1.408 +- 0.007 wt% (card
SF6; OSTI 1617123, Sec. 3.2); the U-234 and U-236 vectors differ,
CoreForge's formula against the benchmark's Table 3.3. The card's
planning table (SF7) gives Sc as 0.090910 atoms/(b cm), 1.177 wt%: it
held the mass density 2.3275 and so diluted every non-F nuclide by
0.43%. The implemented Sc holds the number densities instead (ruling
Q60 below), and the record's values are the ones above.

A planning expectation, not measured and not of record: with the
benchmark's coefficient of 0.2228 per relative U-235 change (card B2,
from the abstract of OSTI 1617123), Sp would sit near k 0.92 and Sa and
Sb near 1.03 to 1.04. P11b measures them.

### The generator and the tool

Options and the commands are in `docs/reference/msre_tfm_tools.md`, "MSRE salt variants
(`scripts/msre_deck_c1.py`, `tools/tfm_msre.py salt`)".

1. `scripts/msre_deck_c1.py generate --variant c2-sc|c2-sp|c2-sa|c2-sb`
   writes to a fresh `--out` and `--record-dir` under `00runs/`, never
   `reactors/`. The record is `corrections.json`
   (kind `msre deck salt variant record`), then `manifest.json`. The
   CoreForge recipe is reimplemented in the generator
   (`coreforge_salt`), pinned by commit and sha256 locators
   (`coreforge_cross_check` in the salt record: the post-fix and pre-fix
   `salt.py` and the unit test all equal their pins).
2. `scripts/msre_deck_c1.py check --record <corrections.json> --deck
   <variant deck>` regenerates the variant byte for byte and judges
   SV2 to SV6 against c2.
3. `tools/tfm_msre.py` takes a variant deck only through
   `--deck-record`, in `eigen generate|run|export|analyze` and
   `delayed-columns banks|generate|run|export|merge`. The record's
   sha256 is pinned in `VARIANT_RECORD_PINS`, and the deck must carry the
   record's five sha256 and differ from c2 in materials 11 and 32 only.
   Specs, run records, exports, bank records, and gate records of a
   variant carry `deck_variant` and `of_record` false. The readers of
   `src/msrnoise/tfm` need no change (card SF10): each variant brings its
   own XB1 reference.
4. A new budget, `salt-baseline` (2e5 particles x 250 batches, 50
   inactive, seed 1; the budget of I5), with the tallies set `baseline`
   (IFP and decay tallies only), `--build necluster`, and variant decks
   only, is each variant's own k, beta, and Lambda reference.
   `eigen analyze --xb1-baseline` takes that run for XB1 and XB2, and
   then refuses `--baseline-record` (P1's I5 belongs to c2).
5. `tools/tfm_msre.py salt record` writes the P11a record (SV1 to SV6
   and SV8 judged; SF1 and SF7 reported), and `salt baseline` the stage-1
   readings of P11b (k, IFP beta and Lambda, leakage, entropy, lost
   particles; 0 lost, entropy within 3 sd, k in [0.85, 1.15]). The
   subcommand `salt evaluate`, which the card names for P11c, is not part
   of P11a.

### Pooling replicas in `eigen analyze`

`eigen analyze` (`analyze_variant`) treats salt-variant replicas as one
deck when they share the variant, the record sha256, and the deck
sha256. The `budget_conforms` flag and the record path do not enter the
identity, so replicas of one deck whose `budget_conforms` differs pool;
in practice these are seeds outside the seeds of record 1 to 5. Other
run-budget differences (for example unequal budgets or builds) are still
refused before the pool. The pooled entry conforms only if every replica
conforms. The flag does not touch `of_record`, which is false for every
variant analysis. Refusals, each exit 2:

1. the replicas differ in variant, record sha256, or deck sha256 (c2
   replicas and variant replicas included);
2. a neutrality run is of another record than the replicas;
3. `--deck-record` or `--xb1-baseline` with c2 replicas;
4. `--baseline-record` with variant replicas (they take
   `--xb1-baseline`);
5. variant replicas without `--deck-record`, or with another variant's
   record (`spec_variant`);
6. the replica checks (`check_replicas`) on the run budget and build.

The Sc pool of 15 follows the owner's ruling of 2026-11-21 on the P11b
stop: 10 new replicas (seeds 6 to 15) beside the five of record, with
R3 judged once on the 15, and the cap raised to 45 worker-hours.
Originals: five replicas per stage-2 variant (Q62) and a cap of 32
worker-hours (Q64; the table of rulings above shows only these).
The owner declined two smaller options: 5 new replicas with a cap of
38 worker-hours, and 7 new replicas with a cap of 40.

Before this rule (`f506c9e`, 2026-11-21 local time, 2026-11-22 UTC)
analyze refused replicas whose `budget_conforms` differed, which
stopped the Sc pool of 15.

### The criteria and their values

Record `00runs/tfm_msre/2026-11-20/p11a-r2/salt_record.json` (sha256
`50c4b56a...`, host owl, openmc Python `0.16.1.dev53+g1f95c65b9`,
verdict `pass` for every judged item), over the four variant decks in
`p11a-r1-variants/` (decks, variant records, check records). The earlier
record `p11a-r1/` is superseded and not quoted.

| criterion | what is judged | tolerance | value |
|---|---|---|---|
| SV1 | c1 and c2 regenerate byte for byte, equal to their pins and to `reactors/` | equality | the five sha256 of each equal; `materials.xml` `ef45aba3...` (c1), `fcd663ab...` (c2) |
| SV2 | the pre-fix route with U x 1.55 against c0's material 11, 13 `ao` values (Sp) | 1e-15 relative | 2.61e-16 |
| SV3 | Sa's number densities against the 13 values of CoreForge's `test_materials.py:29-33` at `22125fc` | 1e-12 relative | 7.93e-16 |
| SV4 | Sc: every non-F number density against S0's; F/F_stoich | 1e-12 relative; 1e-12 | 0.0; 1 (deviation 0.0) |
| SV5 | metal shares of Sp, Sa, Sb and F/F_stoich | 1e-12 absolute | shares at most 1.11e-16 off; F/F_stoich at most 3.33e-16 off (Sb) |
| SV6 | per variant: geometry, settings, tallies, plots byte-identical to c2; materials other than 11 and 32 equal to c2's; material 32's non-salt nuclides against c2 (1e-15); its salt part against 0.1292957219416082 x material 11 (1e-14); temperatures as c2 | as stated | 0.0 and 0.0 for all four; every other item pass |
| SV7 | the tool: c2's default path as at master; refusals; variant records carry `deck_variant` | tests | see below |
| SV8 | `reactors/` unchanged and nothing written under it | sha256 before and after | pass; c0, c1, and c2 equal at both times |

SV7 is not in the salt record. It was judged by the tests of the phase
and by review round 1 of P11a
(`.collab/reviews/2026-11-21-msre-p11a-claude__claude-opus-5-5-r1.md`),
which reproduced it:

1. The four `eigen generate` budgets and the `delayed-columns generate`
   production run of deck c2 write inputs byte-identical to master's,
   and specs equal to master's after `generated`, `host`, and `tool`
   (and path normalization) are set aside.
2. The salt-baseline `settings.xml` equals I5's byte for byte.
3. The salt-baseline `tallies.xml` differs from I5's only in the decay
   tally id (8 to 9); the scores, estimator, and filter are the same.
4. Refusals exit 2: a variant deck without its record, with another
   record, with a changed geometry, or an unpinned record, among them.

`SF1` and `SF7` are reported, not judged.

### Judgment calls

1. Sc holds every non-F number density equal to S0's, so the mass
   density it writes rises to 2.337493 g/cm^3 (a factor 1.00429), the
   density that carries the added fluorine. The step is then the
   fluorine alone (ruling Q60).
2. A variant's `ao` fractions are its number densities divided by their
   sum, with the mass density given in g/cm^3; this is the form c2's
   material 11 uses, so the serialized material differs from c2's only
   in values.
3. The decay-tally id of the baseline set is 9, that of
   `tools/tfm_c.py`'s eigen set, where I5's global set used 8 (card
   execution record). The scores are the same. A tally id enters no
   transport, and XB1 reads only `k_combined` and the unfiltered IFP
   tally, so the difference does not affect XB1 (review round 1,
   judgment call 3).
4. The salt-baseline budget is I5's (card B3), not P3's production
   budget; XB1 of a variant compares the replica mean with this run.

### The owner's rulings (2026-11-20)

Asked on the card's addendum (`AskUserQuestion`):

| item | ruling | declined |
|---|---|---|
| Q58, regeneration rule | regenerate the records of record on the target salt only if a preregistered trigger T1 to T4 fires beyond 3 sigma; k is reported only; this is decided at P12, not P11 | always regenerate; never |
| Q59, target salt | Sa (the benchmark at criticality, the post-fix convention) | Sb; c1 |
| Q60 | Sc holds the non-F number densities | Sc holding the mass density 2.3275 (adds a 0.43% dilution) |
| Q61 | Sb through stage 2 only if the stage-1 criterion of the card opens; c1 not rerun | Sb and c1 through stage 2 regardless (+5.3 worker-hours each) |
| Q62 | five replicas for every stage-2 variant | three for Sc and Sp (saves about 3.7 worker-hours) |
| Q63 | CoreForge's U vector in every variant | the benchmark's Table 3.3 vector for Sa and Sb |
| Q64 | cap of 32 worker-hours for P11b and P11c together | no other cap was offered |
| start | start P11a now | hold until a reply that had not yet arrived |

Q60 to Q64 were the card's recommended defaults and the owner took them.
The triggers T1 to T4 (the circulation reactivity, the flow-to-static
ratio of the operator beta, its static value, and Lambda_IFP) and the
stage-1 criterion are preregistered in the card (B4, B5) and are applied
in P11b and P11c; no number in them has been changed.

### Limits

1. No transport has run on a variant. SV1 to SV8 are statements about
   the decks and the tool, not about k or any kernel.
2. The variants share c2's isotopics for uranium and lithium (Q63), so
   the effect of the benchmark's Table 3.3 vector is not isolated.
3. The variant decks are written under `00runs/` and never committed; the
   committed decks c0 to c3 are offered under MPL-2.0 (`README.md`, "License").
4. The salt record names the generator and the tool by sha256 and the
   tool's repository as dirty at `2ec05de`, since the code was
   uncommitted when the record was written; the code is `470baef`.
5. The pins in `VARIANT_RECORD_PINS` depend on the openmc Python version
   string, which the record names in `atomic_masses`. After an openmc
   refresh the regenerated records no longer match them: `salt record`
   and `check` report it and the pin test fails, so the check fails
   closed. The pins are then renewed on purpose, with the owner's word.
6. The c2 bank guard reads the eigen spec in the statepoint's own run
   directory. A variant statepoint copied out of that directory is
   accepted and read as a c2 bank, with `of_record` False (it lacks the
   five statepoint sha256 pins of P3); the record lists the copy's own
   sha256 beside `pin_of_record`. A symlink is followed and refused
   (review round 2, REV-134ccdc-01).

## Production-h and `full-bt` (TASK-20261121-03 P1b; local, not CI)

Card TASK-20261121-03 P1b (`977cdc5`) extends `tools/tfm_msre.py eigen`
for paper H: the budget `production-h`, the tally set `full-bt`, and
`eigen bank-check`. The definitions, the export keys, the memory, and
the exit codes are in `docs/reference/msre_tfm_tools.md`, "Production-h and the born-type
moment tallies (`full-bt`)". No transport of record has run. Three
checks were set before the edit, and their values are:

1. M-1, defaults unchanged. Regenerating P3 seed 1 (`--budget
   production --seed 1 --tallies full --build necluster`) gives four XML
   inputs byte-identical to `00runs/msre-p3-r1-runs/seed1`, and a spec
   equal to that record after the run-dependent keys are dropped and
   equal to master's spec except `generated` and the tool's sha256
   (`tests/test_tfm_msre_h_p1b.py::test_m1_regenerates_the_p3_run_directories`).
   Passed.
2. M-2, analysis unchanged. `eigen analyze` on the five P3 exports
   gives a `gates.json` bitwise equal to master's at 6 OpenBLAS threads
   and at 12 (with `--neutrality`), and equal to the P3 record's at 12
   threads with `--neutrality` (no difference) and with no thread
   variable. At 6 threads master and the edited tree both differ from
   the record in the last bits of R6 (`k_p` mean 0.9838334105450677
   against ...676); that offset is master's own, not P1b's. The test
   author found the bitwise equality to hold on owl's native kernel
   only: on Haswell the file differs at byte 7361 while the comparison
   of the record passes. Passed.
3. M-3, born-type sums. Identity (e), the sum over born type against
   the unresolved moment per moment order, is within 1e-12 on a smoke
   statepoint (below).

The smoke run (not of record; `00runs/tfm_msre-h-p1b-smoke1-2026-11-21`,
`outputs/smoke_summary.json`, `bank_check.json`, `neutrality_gate.json`):
`neutrality` budget with overrides of 5000 particles, 12 batches, 10
inactive, seed 1, on the cluster build of record (commit `407ddfefce`),
one worker (index 5), with `full-bt` (a) and `full` (b); job wall 100.5 s
(gateway job record).

1. Identity (e): maximum 3.70e-16 (limit 1e-12); the other identities
   (a)-(d) pass, with (a) 1.93e-15, (b) 1.37e-14, (c) 2.40e-16, and (d)
   0 in the maximum. The reported check `e_m0_vs_bt` is 0.0.
2. Bank check of (a) against (b): final banks byte-equal (5000 sites;
   sha256 `df3e7fb1`), `k_combined` and `Lambda_eff` relative differences
   4.44e-16, `beta_eff` 0.0, the inputs equal, and 47 shared mean
   arrays (of 77 shared arrays; the 30 standard-deviation arrays are
   reported, and 12 arrays occur only in the `full-bt` export) with a
   largest mean difference 4.45e-14 of the abs max (limit
   1e-12). The tally layout is therefore the only difference, as the
   neutrality rule requires; the neutrality check on the pair (`full-bt`, `full`) also
   passes, with `of_record` false.
3. Memory: peak RSS 1.64e9 B (`full-bt`) against 1.15e9 B (`full`).

Limits: the smoke statepoint has 5000 particles per batch and two
active batches, so the check tests the arithmetic of the sums, not any
statistic. Validating a `full-bt` export with `python -m msrnoise.tfm`,
and `eigen analyze` of such exports, need the P1c changes and have not
been run.

Extension to 60 replicas (TASK-20261127-01 P4; owner 2026-11-27;
commit `2096762f`, branch `h60m-p4`). The budget `production-h-60`
copies `production-h` (1e5 x 150, 50 inactive) with seeds of record
21-60, deck c3 only. Its rules follow `production-h`: `--tallies
full-bt`, `--build necluster`, `eigen run --site necluster`. The
original 20 seeds stay under `production-h`. `eigen analyze` counts a
set of both budgets as of record when `production-h` holds exactly seeds
1-20, `production-h-60` exactly seeds 21-60, all 60 are of record, the
N-M1 pair is of record, and XB1 is evaluated. Deck c3 adds the
conditions of `c3_of_record`: R2, R3, R4 (lambda and refinement) and XB1
pass and R6 is evaluated. The `production-h`-only rule is unchanged. No
transport of record has run under the new budget.
Definitions: `docs/reference/msre_tfm_tools.md`, "Production-h and the born-type moment
tallies (`full-bt`)", item 6.
The 60-replica static cases and the owner's R4 waiver are in
`docs/reference/tfm.md`, "MSRE 60-replica cases and the R4 waiver".

## Paper-H production-h replicas on deck c3 (TASK-20261121-03 P3-M; local, not CI)

Phase P3-M of card TASK-20261121-03 is the MSRE half of the paper-H
production replicas on deck c3, the deck of record. It produced records
and no code. Every value below is from
`00runs/TASK-20261121-03/P3-M/judge.json` (sha256 `569f23d2`, append-only;
`records_index.json` lists the run trees and hashes). The independent review of the records is
`.collab/reviews/2026-11-24-paperh-p3m-claude__claude-opus-5-5-r1.md`
(approve with suggestions).

### What ran

1. A neutrality pair, N-Mc (seed 1, `full-bt` against `full`, one c01
   worker, index 11). The final banks are byte-equal, `k_combined`,
   `beta_eff` and `Lambda_eff` agree within 1.1e-14 relative, and
   identity (e) holds to at most 5.8e-16. Passed.
2. Twenty replicas, seeds 1-20, `eigen generate --budget production-h
   --tallies full-bt`, 100000 particles, 150 batches (50 inactive),
   deck `reactors/MSRE-OpenMC_c3`, build of record `necluster`
   (printed `407ddfefc`, libopenmc sha256 `1fa00279`), one run per
   worker. The runs used c01 workers 0, 1, 2, 4, 5, 6, 7, 9, and 11.
   Walls were 3027 to 3818 s against the 9000 s limit (sum 18.31 h),
   peak RSS at most 1.83e9 B against 4.0e9 B (`CG`: passed), and no
   run was lost or timed out.
3. Analysis of the 20 exports with `eigen analyze` against c3's I5 and
   I6 baselines, and the export-check record of record.

### Results

| criterion | reading | value (baseline) |
|---|---|---|
| R-1 | pass | 20 of 20 exports pass `python -m msrnoise.tfm`; so does the replica set; identity (e) at most 2.5e-15 (1e-12) |
| R-2 | pass | seeds 1-5 against P12b's c3 replicas: banks byte-equal, `k_combined` within 8.8e-14, `Lambda_eff` within 8.8e-14, `beta_eff` 0; shared means within 8.8e-14 of the abs max (1e-12); std arrays reported, at most 3.5e-10 |
| R-4 | pass | R3 (C2 beta against IFP) z 0.847 (limit 2); R4 (C2 Lambda) z 1.578 (limit 2); R4 refinement 0.146 % (limit 1 %); C1 beta z 0.816, reported |
| XB1 | pass | `k_combined` 1.02311 (se 7.27e-5) against c3's I5 1.02338: z 1.497 (limit 2) |
| R6 | consistent, reported | prompt `k_p` 1.01614 (se 1.14e-4) against c3's I6 1.01596: difference 1.76e-4, bound 7.54e-4 |
| R-7 | reported, both targets met | IFP beta_eff se 0.241 % (target 0.25 %); IFP Lambda_eff se 0.032 % (target 0.15 %) |

Further readings: the neutrality pair of record is within 1.1e-14, and
the k difference to the I5 reference (R5_k, reported) is z 0.700.

**R-1 and the column rule.** The export transposition check judges a
column only when its collision-estimate relative error is below 0.2
(P3-Mf, owner 2026-11-24; `TRANSPOSITION_REL_ERR_MAX = 0.2`, `docs/TRIGA_OPENMC_TFM.md`, "P1: readers, canonical dataset and
refusal checks").
Before that rule seed 15's export was refused: its C2 absorption per
birth read 1.954 against the collision estimate 2.325 (limit 1.5),
from a sparse C2 column; the other 19 seeds read 0.99 to 1.05. The
refinement is a post-results decision: the original rule judged every
active column, the owner changed it on 2026-11-24 after this refusal,
and R-1 was re-evaluated under the new rule (20 of 20 pass). It was not
preregistered. The excluded columns all lie on mesh C2 and are subsets of
columns 6, 34, 310, and 330
(`00runs/TASK-20261121-03-P3m3-analyze-out-2026-11-24/outputs/excluded_columns.json`).
The per-run export judge in `judge.json` carries the pre-rule result, so
R-1 uses its components and the recheck.

**R-5, per family (C2 beta against IFP).** All six families have
replica relative se at most 5 % for both estimates and are judged:

| family | z | reading |
|---|---|---|
| 1 | 0.51 | consistent |
| 2 | 0.22 | consistent |
| 3 | -0.37 | consistent |
| 4 | 0.09 | consistent |
| 5 | 2.01 | recorded (2 < \|z\| <= 3) |
| 6 | -0.11 | consistent |

Family 5 is recorded: TFM mean 1.0965e-3, IFP mean 1.0817e-3 (IFP
relative se 0.66 %). Summed over the 20 replicas, the C2 columns sampled
and empty per born type (prompt, families 1-6) are 5951/9, 5303/657,
5786/174, 5784/176, 5847/113, 5758/202, and 5567/393.

**Items that are not MSRE criteria.** R-7 is applied and reported, as
above (the field `word_per_coordinator` in `judge.json` reads "not
applied (OQ-46)"; the card's reading of 2026-11-24 is that OQ-46
concerns Q_M only, so R-7 is applied). R-6 is not an MSRE criterion: the
R1 operator's `Lambda_c^op` and the Q-build are TRIGA's. Q_M is recorded
and not applied (OQ-46): the run went to c01 by the owner's ruling.
Seven stop conditions of eleven are summarized in `judge.json` `stops`;
none fired.

### Records

- Verdicts: `00runs/TASK-20261121-03/P3-M/judge.json`; run index:
  `records_index.json` (sha256 `eddbc85f`); stop record of the first
  attempt: `stop_record.json`.
- Run trees: `00runs/TASK-20261121-03-P3m3-sNN-{out,export}-2026-11-24`
  and `00runs/TASK-20261121-03-P3m3-nmc-out-2026-11-24`.
- Manifest of the export-check record: `00runs/TASK-20261121-03/P3-M/gate_record/
  manifest.json`, sha256 `92b7ba7d` (of record; summary: R2 neutrality,
  R3, R4, R4 refinement, and XB1 pass; R5 k and R6 not evaluated in the
  summary, R6 reported above from the analysis). These paths differ from
  the card's planned `P3/msre/` and `h-p3-c3/gate_record/` locations; the
  runner fixed them before any run.
- The P12b c3 statepoints of seeds 1-5, which R-2 compared against, are
  untouched. Their release is pending the owner's decision.

## Paper-H cases of record (TASK-20261121-03 P5c; local, not CI)

Phase P5c of card TASK-20261121-03 wrote five MSRE configs and two
registers before any P5r run. No result is recorded here: the runs and
their readings come with P5r. The configs read pinned `00runs/` records,
so they are local, not CI.

Each config equals its base after `config.load_tfm_case` resolution except
the keys below. Every threshold, grid, region, mode, detector, flow
network, delayed-column set, reporting, and wp5 block is the base's.

| Config | Base | Register |
| --- | --- | --- |
| `msre_c3_h_C2.yaml`, `msre_c3_h_C1.yaml` | `msre_c3_C2.yaml`, `msre_c3_C1.yaml` | `registers/msre_c3_h.yaml`, sha256 `c4a711f9...` |
| `msre_c3_flow_h_C2.yaml`, `msre_c3_flow_h_C1.yaml` | `msre_c3_flow_C2.yaml`, `msre_c3_flow_C1.yaml` | `registers/msre_c3_flow_h.yaml`, sha256 `a44aede7...` |
| `msre_c3_flow_transit_C2.yaml` | `msre_c3_flow_C2.yaml` | `registers/msre_c3_flow.yaml` (unchanged) |

Full register values: `msre_c3_h.yaml`
`c4a711f92f6c6b66189be7446944212ff43632851c409edc815f7e10b5a0cd22`;
`msre_c3_flow_h.yaml`
`a44aede7776e9d9c36ad07085fb2fe6354adff499cb40d064e40e517995ad202`.

For the four h configs (static and flowing, C2 and C1):

1. `name`, `outputs.dir` (`00runs/tfm_msre/<name>`), and `description`.
2. `source.replicas`: the 20 P3-M exports (deck c3, production-h,
   `00runs/TASK-20261121-03-P3m3-s<NN>-export-2026-11-24/export`, seeds 1
   to 20), each pinned by the sha256 of its `tfm_msre_matrices.npz`.
3. `source.gate_records`: the P3-M gate record
   `00runs/TASK-20261121-03/P3-M/gate_record/manifest.json`, sha256
   `92b7ba7d957f657f648e5587982255c71937d2905963331eb13fb81365e9e442`.
4. `born_kernels: resolved` (the operator, and on C2 the cross mesh), and
   the variant `born_independent` added. The flowing cases keep P12d's
   variants, which the F4 reading uses.
5. `reporting.register`: the h register above.

`msre_c3_flow_transit_C2.yaml` keeps the base's records and register and
changes `name`, `outputs.dir`, and `description`, and appends five
variants: `tau_core_s` 7.684, 8.0, 8.8, 9.1, and 10.0 at `tau_circuit_s`
25.2 (ids `tau_core_7p684` to `tau_core_10p0`). The base variants use
`tau_core_s` 9.4 and 8.4 (and two `tau_circuit_s` shifts).

### Register rules

`msre_c3_h.yaml` (7 entries) and `msre_c3_flow_h.yaml` (11 entries) keep
the ids, match patterns, and order of `msre_c3.yaml` and
`msre_c3_flow.yaml`. Their texts cite the P3-M gate record (R4 z 1.578,
refinement 0.146 %) and restate the born-type-independence entry: the
primary resolves the born type, the variant `born_independent` keeps the
earlier assumption, and the difference is reported. A candidate that no
entry registers stops P5r for the owner.

## Salt variants: flowing cases and the impact record (P11c; local, not CI)

Phase P11c of card TASK-20261012-04 (addendum of 2026-11-20, B5;
branch `msre-p11c`) adds `tools/tfm_msre.py salt evaluate derive` and
`impact` (`57f3a81`, fixed in `e08ba46`) and an opt-in waiver of one
failed gate in `msrnoise.tfm` (`f91dc90`). Usage and `--help` are in
`docs/reference/msre_tfm_tools.md`, "Flowing cases and the impact record (`salt evaluate`)".
This section states no value from a run: none of record exists when it
is written. The readings and trigger outcomes go to
`salt_impact.json` of the run directory and to the review.

### What derive changes and checks

For each of S0 (deck c2, the control), Sc, Sp, Sa (and Sb, if its
stage-1 criterion opened it), `derive` writes a reduced copy of
`configs/tfm/msre_c2_flow_C2.yaml`. It keeps the primary and the
`flow_off` variant and changes only `name`, `outputs.dir`,
`source.replicas`, `source.gate_records` (the id kept), and
`operator.delayed_columns`. The keys `reporting.systematics`,
`reporting.cross_mesh`, and `reporting.claim_rule` are removed: they need
the variants that were dropped or pin c2's own columns. The check is
key by key against the resolved base config, with pinned paths compared
by their sha256; any other difference, a base without a single
`flow_off`, fewer than two replicas, or a changed `outputs` key other
than `dir` fails it, and the tool exits 2. The YAML, `salt_case.json`,
and the manifest are written under `00runs/` and not committed; the
paths in the YAML are relative to it. `run_tfm` runs the case
unchanged (12 threads).

Each input is checked against the variant's record before it is pinned:
every export and delayed-column export must carry the variant and
the record sha256 of its `--deck-record`, and its deck sha256 when it
records one; seeds must not
repeat; the variant's gate record and salt baseline must be those of
the same variant; the volume record and the register must hash to the
base's pins. For S0 the inputs must also pin the base case's own
sha256, whether given by option or defaulted. `57f3a81` accepted
explicit S0 `--exports` that differed from the base's pins and `impact`
refused them later, at C1; `e08ba46` moved the refusal into `derive`
(the test author's finding, owner-visible in the card).

### The impact record

`impact` reads each variant's derive record with its `run_tfm` output,
checks the controls, and writes `salt_impact.json`. Readings, each per
variant and per path step (S0 to Sc, Sc to Sp, Sp to Sa, Sa to Sb where
present, and S0 to the target): replica means, with paired standard
errors where the seeds pair and sigma_D = sqrt(se_1^2 + se_2^2) where
they do not. They are k (baseline and replica mean), k_p (TFM, C2),
beta_IFP, Lambda_IFP, beta^op static and flowing and their ratio,
drho_circ (the P7 columns, C2), the loop share, the importance ratio,
the family fractions, the leakage, and the ratio and phase difference
to S0 of the kernel K of detector `production`, mode `nu`, static and
flowing, at 0.1, 1, 10, and 100 rad/s (grid points 10, 20, 30, and 40 of
the 61).

The triggers are applied to the target variant against S0 (Sa by
default, owner Q59, 2026-11-20). A trigger fires when its relative
limit and |D| > 3 sigma_D both hold; if only the relative limit holds
it is "unresolved", counts as not firing, and is listed for the owner.
The z of a reading is |D|/sigma_D, and it is `None` when sigma_D is 0 or
absent; "beyond 3 sigma" is then decided by D != 0 when sigma_D is 0, and
is false when sigma_D is absent (M9, `4df5c10b`; no value changed).

| trigger | reading | fires when |
|---|---|---|
| T1 | drho_circ (P7 columns, C2) | \|D\|/216.09 > 0.02 |
| T2 | beta^op flow/static ratio | \|D\| > 0.007 (absolute) |
| T3 | beta^op static | \|D\|/0.006865 > 0.02 |
| T4 | Lambda_IFP (replica means of the gate record) | \|D\|/3.218e-4 > 0.05 |

k, k_p, the leakage, the importance ratio, the family fractions, the
loop share, and the kernel ratios are reported only and never trigger.
A trigger never sets the exit code, and a fired trigger leads to
regeneration only if the owner so rules (Q58); regeneration is the
later phase P12, never P11. The trigger table and the limits are the
card's (B5), unchanged.

### The controls C1 to C3

The controls were fixed before any run (card B5). Any failure stops
for the owner, and no reading counts until the owner rules.

| control | statement | tolerance |
|---|---|---|
| C1 | the S0 case against the P8 run `p8-r2/C2`, per replica (`--reference-c2` must be a run of the S0 derive record's base case: its `inputs.case_sha256` equals the record's `base_config.case_sha256`, else exit 2) | drho_circ 1e-6 pcm; k_flow and k_static 1e-11 relative; K (primary and `flow_off`) 1e-8 of max\|K\|; backward error 1e-12 |
| C2 | the S0 case repeated with `OPENBLAS_CORETYPE=Haswell` against S0 (`--overlap`; the overlap of AGENTS.md, Cluster runs of record; an overlap whose `inputs.run_manifest_sha256` equals the S0 run's is refused, exit 2, and the record gives the overlap manifest's `platform`) | K 1e-9 of max\|K\|; drho_circ 1e-8 pcm; k 1e-12 |
| C3 | in every case: F0, F1, backward error | 1e-13, 1e-13, 1e-12 |

Comparison denominators are max\|K\| (`np.abs`), as in the numerics
rules. With no `--overlap`, C2 is "not evaluated" and `impact` exits 1.

### Frequency grids of the compared runs (post-results decision)

Decision record (post-results; card TASK-20261012-04, 2026-11-22).

1. Original definition: `impact` required the compared frequency grids
   to be bitwise equal.
2. The first `impact` run exited 2 before judging any control, because
   the grid of a cluster worker differed from the P8 record's in the
   last bits at four points (card, 2026-11-22; no control value was
   read).
3. Owner decision, 2026-11-22, "Grid check to a few ulp": grids agree
   within `SALT_GRID_ULP` = 4 ulp per point. Declined: rerunning S0 on
   owl.
4. New rule (`tools/tfm_msre.py`, `salt_grid_match`, applied to C1, the
   C2 overlap, and each variant against S0): the grids have the same
   length and finite values, and differ by at most 4 ulp at every
   point, counted exactly from the doubles' bit patterns (a sign-ordered
   integer view; +0 and -0 agree). Kernels are compared by grid index.
   A larger difference exits 2. `salt_impact.json` records the largest
   grid difference under `frequency_grids` (limit, per-comparison
   entries, the largest difference in ulp and in rad/s, and the rule
   text). The tolerances of C1 to C3 and the triggers are unchanged.

F0 as ruled. The card's original wording: F0 compares `flow_off`'s K
against the static twin within 1e-13. That statement is not judgeable
in a reduced case: its static twin is built from the eigen columns,
and the delayed columns differ from the flowing case's by 1.5e-2 on P8
C2 (orchestrator, 2026-11-22, on the implementation). The owner
(2026-11-22, `AskUserQuestion`) ruled that F0 is judged on the
eigenvalue identity of `flow_off`, max over replicas of
|k_flow/k_static - 1| within 1e-13; declined: K with matching columns,
which needs one more tool change. F0 is therefore weaker than its
original wording, since it checks the eigenvalue of the stagnant
network and not K. F1 (the conservation defect over every label and
replica) and the backward error over every solve are as in the card.

### The Sc waiver and the caveat

Sc's pooled gate record of 15 replicas fails R4 (the Lambda
comparison), and its five-replica record fails R3; both are in the
P11b final record, with the diagnostic. The original rule was that a
failure of R2 to R4 stops the variant for the owner. The owner ruled
on 2026-11-22 (`AskUserQuestion`): first "Diagnose first", then, after
the diagnostic, "Finding, proceed with Sc": R4 is recorded as failed
with the diagnostic, not resolved, and Sc enters P11c with every Sc
reading caveated (declined: more Sc replicas above the cap of 45
worker-hours; exclude Sc). The `msrnoise.tfm` reader still required R4,
so the derived Sc case was refused. The owner then ruled, the same day,
"Opt-in waiver in src": the reader accepts a failed R4 only with an
explicit waiver, a pinned owner-ruling record named by sha256 in the
case config; the run manifest is marked caveated; the default is
unchanged (refuse). Declined: exclude Sc from P11c.

The mechanism, as committed:

1. `derive --owner-ruling` (c2-sc only) reads the P11b final record,
   pinned by its sha256 in the tool, requires the ruling "Sc R4 (2)",
   and requires that the `--gate-record` is the pooled record that ruling
   names. It writes `gate_waiver.json` (kind `msre gate waiver`: the gate
   record's sha256, `waives: ["R4_lambda"]`, the ruling with its
   original and declined options, the caveat, the diagnostic path) and
   pins it in `source.gate_records[0].waiver` of the case.
2. `config.load_tfm_case` verifies the waiver file (present, sha256,
   kind, names this gate record, waives exactly `R4_lambda`).
3. `validate.load_msre_gate_record` waives a failed `R4_lambda` only. A
   waiver on a record whose R4 passed or on another gate record is
   refused there, a waiver on a record that is not `msre_gates_v1` by
   `validate.load_gate_record`, and every other failed or absent
   required gate still refuses. It records a
   `gate_record_waiver` check and `caveated` in the record's subject.
4. `run_tfm` writes `gate_record_waivers` and `caveated: true` in the
   run manifest. `impact` refuses a run of a waiver case whose manifest
   is not caveated, and it prints the caveat in `salt_impact.json`
   (`caveats`, each Sc reading, the path steps and the triggers when
   Sc is a target).

The caveat is a statement of what is not resolved: R4, the comparison
of the TFM Lambda with Lambda_IFP, failed for Sc's pooled set, and
the cause is not identified. A reading from the Sc case is a reading
with that open finding, and a trigger evaluated on Sc as the target is
reported with it. The waiver does not change R4's definition or limit
for any other case; S021 reruns are a landing duty of the `src/` change
(card, owner ruling of 2026-11-22).

### Limits

1. The section describes the tool and the rules; the controls and
   readings of the runs are not stated here.
2. F0 is judged on the eigenvalue identity, not on K (above).
3. The waiver applies to `msre_gates_v1` records and to R4_lambda only;
   a different failed gate needs its own ruling and a new change.
4. A waiver pins a file chosen by whoever writes the case. The pin
   makes the choice visible (the manifest carries it); it does not make
   it a gate.

## Deck c3 of record (P12a; local, not CI)

Phase P12a of card TASK-20261012-04 (addendum of 2026-11-22, branch
`msre-p12`) puts the deck of record of the MSRE records on the salt Sa.
It adds `reactors/MSRE-OpenMC_c3/` (`3bfd3d0d8a`), the generator variant
`scripts/msre_deck_c1.py generate --variant c3` and the c3 paths of
`tools/tfm_msre.py` (`129c9fb`, deck commit entered in `DECK_COMMITS` by
`f49ed4a`). No transport is run here and no `src/` file changes. Usage
and `--help` are in `docs/reference/msre_tfm_tools.md`, "MSRE deck c3 (`--variant c3`)".

### Why c3

The impact record of P11c (`00runs/tfm_msre/2026-11-22/p11c-r1/impact/
salt_impact.json`) found that two of the four triggers T1 to T4 fire
for Sa against the c2 salt: T1 (circulation reactivity loss) and T4
(IFP generation time). The values are in that record and in the card's
addendum of 2026-11-22 (G1). The owner's ruling of 2026-11-20 (Q58) was
to regenerate the records of record on the target salt, Sa (Q59), if
the triggers fire beyond 3 sigma. On 2026-11-23 the owner approved the
P12 plan with its budget (20 worker-hours on the cluster for P12b and
P12d, 2 h on tnas; Q67), and the defaults Q65 to Q74:

1. The pair, replicas, banks, and delayed-column runs are rerun on c3
   and required to reproduce Sa's records bit for bit (Q65); the Sa
   records are not adopted.
2. Sa's salt-baseline is c3's I5 (Q66).
3. The c2 records, configs, registers, and tests stay as they are, as
   deck c2's records of P1 to P11, superseded for results of record
   (Q69); papers cite c3 and state Sa only (Q73).
4. The deck label is c3 (Q70); the label "C3" of the never-run
   sensitivity mesh of R4 is a different thing.
5. Paper H's MSRE half moves to c3 (Q71); the WP2 `msre-c2` surrogate
   and the gamma cases stay on c2 (Q72).
6. The tool's default deck stays c2, and c3 is selected by
   `--deck reactors/MSRE-OpenMC_c3` (Q74).
7. All transport runs on the necluster build of record, c01 workers,
   with I6 on tnas; no TACC (Q68, owner 2026-11-23 "Cluster, no TACC").

### The deck

`reactors/MSRE-OpenMC_c3/` holds five files that are byte for byte the
P11a c2-sa variant deck (`scripts/msre_deck_c1.py` recipe CR2-CR7 with
the CoreForge post-fix salt in materials 11 and 32). Only these two
materials differ from c2. The deck is identified by the sha256 of its
files in `DECK_PINS['c3']`, never by path or label alone; the files are
in the intake record. The generator refuses an existing output
directory, and writes the record directory outside `reactors/`. c0, c1,
c2, and their regeneration are unchanged.

A c3 artifact (spec, run record, export, manifest) carries
`deck_label` `c3`; a c2 artifact gets no new key. An artifact is
refused when its label and its deck sha256 disagree, so an artifact
with c3's files and no label, or with a variant id and a label, does
not load. `--deck-record` with c3 is refused: the variants enter only
through their records, c3 through its own pins.

### What the tool takes

With `--deck reactors/MSRE-OpenMC_c3`, the subcommands read:

- `intake` (I1 to I3 on c3, with c0, c1, c2, the recipe, and the deck
  commit);
- `baseline generate|run|record` for kind `i6` only (tnas, P7b2 build,
  cap 2 h); c3's I5 is the Sa salt-baseline run;
- `eigen generate|run|export|analyze` with the budgets `production`,
  `neutrality`, and `production-h`, on the necluster build only;
  `analyze` takes `--xb1-baseline` (Sa's salt-baseline run, accepted
  only when its spec's deck sha256 is c3's) and a c3 baseline record
  that holds I6 and names that run;
- `delayed-columns` and `time-kernels` (`time-kernels banks --run SEED
  RUN_DIR` reads the five c3 production runs in place and checks RB2
  against the c3 bank record).

XB1 and XB2 of a c3 `analyze` take the I5 values from the pinned
readings of Sa's salt-baseline, `--i5-readings` (spec `9bf488b3`, run
record `19421da8`, readings `03816190`); no statepoint is read. The c3
XB1 z is 0.8746330376730074, bit for bit the value in Sa's gate record
(review r2, `.collab/reviews/2026-11-23-msre-p12a-claude__claude-opus-5-5-r2.md`).

The gate record is `of_record` when c2's rule for the budget and every
R1 to R8 condition hold. Refused with exit 2: exports of c2 and c3 in
one `analyze`; a c3 gate record over c2 exports; a modified c3 file; c3
time-kernel banks against the P7a pins of c2; a c3 production run on
tnas; an XB1 baseline of another deck; a paper-H c3 run on a site
outside the sites of paper H.

### Criteria D1 to D6 and the intake of record

The criteria are the card's (addendum of 2026-11-22, C3). Their
outcome, re-derived from the committed state in the review
`.collab/reviews/2026-11-23-msre-p12a-claude__claude-opus-5-5-r1.md`
(section 1):

| id | criterion | outcome |
|----|-----------|---------|
| D1 | the five c3 sha256 equal Sa's; c1 and c2 regenerate byte identical; c0, c1, c2 unchanged | pass |
| D2 | `DECK_PINS`, `DECK_BLOBS`, `DECK_COMMITS` for c3 agree with the files and the deck commit | pass; intake `I1`: commit `3bfd3d0d8a` holds exactly the five c3 blobs |
| D3 | c2's default paths write the same specs and run inputs as master `4906686` | pass |
| D4 | c3 generation writes `geometry.xml`, `materials.xml`, `settings.xml`, `tallies.xml` byte identical to the Sa runs of P11b, seeds 1 to 5 and the pair | pass; for the DC inputs, `settings.xml` regenerated from the Sa bank record matches on owl, and the full DC inputs are compared in P12b on the cluster |
| D5 | the refusals above | pass |
| D6 | `intake` on c3: I1 to I3 | pass, record below |

The intake of record is
`00runs/tfm_msre/2026-11-23/p12a-r1/intake/` (`intake.json` sha256
`57db8f26`, `manifest.json` `f09ca234`, run from the clean head, exit
0): I1, I2, and I3 pass, with no stop. The library covers every
nuclide of the deck; the 78 distinct nuclides and 2 S(a,b) tables are
the counts of the whole deck's `materials.xml`, as for c2. Only
materials 11 and 32 differ from c2.

### Limits

1. c3 has no value from a run in this section; the Sa references
   (K-R1 to K-R4 of P12b) are the card's and are judged there.
2. c3's records on c01 are Haswell-kernel records, as P11b's.
3. The WP2 surrogate and the gamma cases keep deck c2, as ruled (Q72).

### Cases and registers (P12c) and the P12b results

Phase P12c (`2521f3c1`) adds the nine cases `configs/tfm/msre_c3_{C2,
C1,dc_C2,flow_C2,flow_C1,flow_C2_eigen,flow_C2_fine,C2_binned,
C1_binned}.yaml` and the registers `registers/msre_c3.yaml`,
`msre_c3_flow.yaml`, and `msre_c3_binned.yaml`. Each case equals its c2
counterpart key by key after `config.load_tfm_case` resolution, except
for the name, the output directory, the description, the pins by
sha256, the set ids (`p12b_*`), and the register pin. The pins are the
P12b replica exports, the gate record (manifest `8abde33f`), the delayed
column exports of seeds 801 and 802, and the time-binned kernels of
seeds 901 and 902. The frequency grid, variants, regions, modes,
detectors, flow network N0, volume record, and every tolerance are
c2's. The c2 configs and registers are unchanged.

Each register keeps its c2 register's entry ids and match patterns. Its
text quotes deck c3's numbers from the P12b gate record: R4 z 1.334 for
Lambda_TFM(C2) against Lambda_IFP, refinement 0.146 %, and beta/Lambda
of about 25 rad/s (0.0068994 / 2.7525e-4 s). That lies in the same
band, 1e1 to 1e2 rad/s, as c2's 21 rad/s, so no band pattern changes.
There is no `prompt-k` entry, because R6 read consistent. The registers
were written before any P12d run. The cases are of record only after
P12d has run them; until then they are inputs, not results.

The P12b results as recorded (final record
`00runs/tfm_msre/2026-11-23/p12b-final/p12b_record-r2.json`, sha256
`1d73d396`; gate record of record, manifest `8abde33f`):

1. K-R1 passes: the delayed-born sites of seeds 1 to 5 equal Sa's bit
   for bit.
2. K-R2 and K-R3 were judged under a post-results ruling. The original
   definition was agreement within 1e-12 relative on every compared
   value. The first comparison stopped: the means agreed within 1e-12,
   but the standard-deviation arrays of the global tallies differed by
   up to 3.4e-10 relative, and the R4, R5, and XB1 z values by up to
   2.8e-10. The owner ruled on 2026-11-23 that sites and every mean
   array stay at 1e-12, and that standard deviations and z values are
   judged within 1e-9 relative (stated reason: the thread-reduction
   order perturbs the sums at 1e-14, and a standard deviation from sums
   of squares amplifies that; no reported digit moves). Under the ruling
   both pass; they did not pass under the original rule.
   Declined: test the cause first (one seed twice on c3); keep 1e-12
   and stop (`owner_ruling_K_R2_K_R3.declined` of the record).
3. K-R4 passes (the verifier's recomputation holds it even at 1e-12,
   maximum 8.6e-14; review r1 of P12b).
4. I6 on tnas, P7b2 build: k_p 1.015960 +- 0.000224, no lost particle.
5. Every judged criterion of P12b passes (cards entry of 2026-11-23);
   TK5 is reported, not judged.

## Deck c3 and the records of record (P12)

Phases P12a to P12d of card TASK-20261012-04 (addendum of 2026-11-22,
owner approval of 2026-11-23) put every MSRE record of record on deck c3.
The deck, the tool paths, and the criteria D1 to D6 are in "Deck c3 of
record (P12a; local, not CI)"; the cases, registers, and the K-R rulings
are in "Cases and registers (P12c) and the P12b results". This section
gathers where each record of record now lives and what the c3 records
read. Every value is from the files named with it. The deck c2 records of
P1 to P11 stay on disk, unchanged, as deck c2's; they are superseded for
results of record and are not rewritten. The salt of c3 is the CoreForge
post-fix default (64.88/29.27/5.06/0.79 mol% LiF-BeF2-ZrF4-UF4, fully
fluorinated, 31.355 wt% of the uranium as U-235, 99.995 wt% Li-7,
2.3275 g/cm3), the salt called Sa in P11; the c2 salt it replaces is
described in "The salt of c0" at the top of this note.

### The records of record, deck c2 and deck c3

| # | record (deck c2 path) | deck c3 record | reading on c3 |
| --- | --- | --- | --- |
| 1 | P1 I5, `00runs/tfm_msre/2026-10-14/p1-r1/baseline/` | the salt baseline, reused (Q66): `00runs/msre-p11b-r1-c2-sa-baseline/` (run record `19421da8`) | k 1.023384 +- 0.000171, beta_eff 0.006930, Lambda_eff 2.7512e-4 s, 0 lost (`p12b-baseline/baseline_record.json`, I5) |
| 2 | P1 I6 (tnas), same record | `00runs/tfm_msre/2026-11-23/p12b-i6-r1/i6`; record `p12b-baseline/baseline_record.json` (`4496770e`) | k_p 1.015960 +- 0.000224, 0 lost, 4038.8 s on tnas |
| 3 | P1 volumes `p1-r2/volumes` | unchanged (geometry only) | |
| 4 | P3 `00runs/msre-p3-r1-{runs,exports-full,pair,meta}`, `gate_record` `tfm_msre/2026-10-20/p3-r1/gate_record/` | `00runs/msre-p12b-r1-{pair,runs,exports,meta}`; `tfm_msre/2026-11-23/p12b-r1/gate_record/` (manifest `8abde33f`), of record | R2 bit for bit, R3 z 0.152, R4 z 1.334, refinement 0.146 %, XB1 z 0.875 (below) |
| 5 | P7a `msre-p7a-r1-{banks,exports,runs}` | `00runs/msre-p12b-r1-{banks,dc-runs,dc-exports}` | 3239 pooled delayed-born sites; DC1 to DC5 pass for seeds 801, 802 |
| 6 | P10a `msre-p10a-r1-{banks,exports}` | `00runs/msre-p12b-r1-{tkbanks,tk-pilot-exports,tk-exports,tk-runs}` | RB1 to RB4, TK1, TK2, TK4, TK6 pass (time-kernel N = 1e7) |
| 7 | P4/P9 `tfm_msre/2026-11-12/p9-r1/{C2,C1,...}` | `tfm_msre/2026-11-23/p12d-r1/msre_c3_{C2,C1}` (and `_c02native`) | k 1.023600, k_p 1.016545 (below) |
| 8 | P7b `tfm_msre/2026-10-23/p7b-r1/C2_dc` | `p12d-r1/msre_c3_dc_C2`; `eval/dc6b.json` | k - k_P4 -2.1e-5 +- 2.3e-5 (reported) |
| 9 | P8 `tfm_msre/2026-11-06/p8-r2/{C2,C1,C2_eigen,C2_fine,C2_dc}` | `p12d-r1/msre_c3_flow_{C2,C1,C2_eigen,C2_fine}` | drho_circ 210.840 +- 0.131 pcm (below) |
| 10 | P10b `tfm_msre/2026-11-13/p10b-r1/{C2,C1}` | `p12d-r1/msre_c3_{C2,C1}_binned` | B1 to B4, B6 hold (below) |
| 11 | WP2 `msre-c2` surrogate, gamma P3c, P3d | not in P12 (Q72) | stay on deck c2 |
| 12 | paper H's MSRE half (TASK-20261121-03) | that card, on c3 (Q71) | not run here |

Rows 1 and 2 give the I5 and I6 of c3. Rows 4 to 6 are P12b (final record
`00runs/tfm_msre/2026-11-23/p12b-final/p12b_record-r2.json`, sha256
`1d73d396`); rows 7 to 10 are P12d (`p12d-r1/eval/p12d_eval-r2.json`, sha256
`2741a0b5`, beside the unchanged first record `p12d_eval.json`).

### P12b: transport on c3

The runs used the necluster build of record (executable `290fa04a`,
libopenmc `1fa00279`, runtime digest `2d1afaf1`) on c01 workers 0, 1, 3,
4, 7, and 11, and the P7b2 build on tnas for I6
(`p12b_record-r2.json`, `build`, `hosts`, `workers`). The D4 inputs of
the pair, the five replicas, and the delayed-column runs are byte
identical to the earlier salt's. Criteria and readings:

1. R2 (neutrality pair) passes with the banks bit for bit; R3 z 0.152
   and R4 z 1.334 (Lambda_TFM(C2) against Lambda_IFP) pass; the mesh
   refinement is 0.146 %; XB1 z 0.875 against the I5 reading passes. R5
   (z 3.085) is reported, not judged. R6 reads consistent, so no
   `prompt-k` entry is needed (`gates`).
2. Replica means, seeds 1 to 5 (`replica_means`): k_combined 1.023226
   +- 0.000060, beta_IFP 0.0068994 +- 4.29e-5, Lambda_IFP 2.7525e-4 s
   +- 1.98e-7 s, and k_p (C2) 1.016545 +- 8.9e-5 (each as mean and
   standard error over the replicas).
3. I6 beta from the prompt method: 0.0072547 +- 0.0002743, 1.17
   standard deviations from beta_eff of I5, a ratio of 1.0469
   (`I6`).
4. DC1 to DC4 pass for both delayed-column seeds; the largest relative
   standard error in DC3 (C2) is 2.64 % (seed 801) and 2.18 % (seed 802).
5. RB1 to RB4 pass for all five seeds; TK1, TK2, and TK4 pass for the
   six time-kernel exports; the no-kernel-share maximum (TK3) is
   1.24e-4 (C2) and 9.6e-6 (C1). TK5 is reported, not judged: the
   global mean time of seed 901 on C2 is -3.23 standard errors from the
   replica mean (`TK5_reported`).
6. K-R1 to K-R4 pass under the owner's ruling of 2026-11-23, stated with
   its original in "Cases and registers (P12c) and the P12b results".
   The delayed-born banks of the five replicas equal the earlier salt's
   statepoints bit for bit.

The cost was 6.088 cluster worker-hours and 1.12 h on tnas
(`budget`), against a cap of 20 worker-hours and 2 h for P12b and P12d
together.

### P12d: the c3 cases of record

Fifteen jobs ran from a clone at `c17a5a98`: nine cases on c01, five
c02 legs (the flow case with the Haswell kernel forced, and the four
static and binned cases on the native SkylakeX kernel), and the
environment check (`p12d_eval-r2.json`, `jobs`). All exit 0. The
criteria are the card's (C6); the values:

| Check | c3 reading | Limit or reference |
| --- | --- | --- |
| S1 to S5, R9.1 to R9.5 | hold on C2, C1, and both native legs; no unregistered candidate | the c3 register, written before the runs |
| B3 (binned register) | no unregistered candidate of 20, on C2, C1, and both native legs | the c3 binned register |
| W identities | largest W3a 1.81e-13, W5 9.97e-14 (C2) | 1e-12 |
| F0 | K 1.98e-15, k 2.17e-16 | 1e-13 |
| F1 | pass; share of precursors decaying in the external loop 0.1103 to 0.1107 | |
| F2 | drho_circ 210.840 +- 0.131 pcm (band 210.58 to 211.10); ratio minus 1 = -0.0055 against 212 pcm: consistent | expected 210.84 +- 0.13 from the P11c reference |
| F3 | C1 205.13 pcm; ratio minus 1 = +0.0278 | 0.05 |
| B1 to B4, B6 | hold on C2, C1, and both native legs | bound, identities, mesh |
| K-P1 | K 5.1e-15, drho 4.4e-11 pcm, k 2.2e-16, frequency grid 0 ulp | 1e-8, 1e-6 pcm, 1e-11 |
| K-P2 | every item at most 5.7e-15 relative | 1e-10 |
| Overlap | c02 Haswell leg: K 4.8e-15, drho 3.3e-11 pcm, k 4.4e-16 | 1e-9, 1e-8 pcm, 1e-12 |

Several features are noteworthy:

1. **Reproduction of the earlier salt's results.** K-P1 and K-P2 compare
   the c3 flowing and static readings with the P11c reference of the same
   salt (`00runs/msre-p11c-r1-bundle/p11c/c2-sa/run/manifest.json`,
   `f2e55699`); F2 returns the expected 210.84 pcm. These are agreement
   checks on one salt, not a result about the model.
2. **Operator values.** beta^op is 0.0068716 static and 0.0047223 with
   flow, a ratio of 0.68723 +- 0.00020 (`F4.beta_op`); the share of
   precursors lost to the external loop is 0.1104 (K-P2, `loop_share`).
   Against c2 (0.6895 in "Flowing fuel (P8)") the ratio is lower by a
   factor of 0.99675.
3. **Reading against c2 (reported only).** The ratios of the c3 mean to
   the c2 mean of the P8, P9, and P10b records
   (`c3_over_c2_reported`): drho_circ 0.9757 (C2) and 0.9758 (C1),
   Lambda_IFP 0.8554, beta_IFP 1.0054, k_p 1.0332, and alpha_IFP 1.175.
4. **Native SkylakeX legs.** The c02 native legs judge the same criteria
   by outcome and all hold. In the binned cases the arrays that differ
   from c01's differ by a relative 1.8e-15 in K and 8.9e-15 at most
   (the `family` variant, C2); this is reported, not judged bitwise
   (`binned_eval.json`, `c02native_vs_c01_reported_not_judged`).

The cost was 3.659 worker-hours (c01 1.613, c02 2.046); with P12b,
9.747 of the 20 (`budget_worker_h`).

### The WP5 scalars on c3 (reported)

The static cases give, as replica means with standard errors
(`p12d_eval-r2.json`, `readings.wp5_scalars_C2_mean`; `static_eval.json`,
R9.7): k 1.023600 (1.1e-4), k_p 1.016545 (8.9e-5), k_d of record 1.07590
(pooled, resolved in every replica), beta^op 0.0068921 (2.2e-5),
l_eff (R-a) 2.8152e-4 s, Lambda_c^op 2.8147e-4 s, and alpha_rapid,
alpha_pk, and alpha_ifp of -24.89, -24.49, and -25.07 per second. The
informative run of `rapid_slow` is 0.01 to 631 rad/s, 49 of 61 points,
on both meshes. The orientation note, 12.9, tabulates them beside the
deck c2 values.

### Decisions and judgment calls

1. K-R2 and K-R3: the owner's ruling of 2026-11-23 is in "Cases and
   registers (P12c) and the P12b results" (original 1e-12 on every
   compared value; ruled 1e-12 on sites and means, 1e-9 on standard
   deviations and z values; both pass under the ruling and failed under
   the original).
2. K-R3 judges R2 on each pair run's recorded value; the run-to-run
   differences of R2 are reported (`p12b_record-r2.json`,
   `owner_ruling_K_R2_K_R3`).
3. P12d ran as lease jobs, not gateway jobs, because the exports hold
   string `.npz` members; a P4 S1 to S5 block was added to the static
   evaluator before any value was read; DC6b used P7b's script against
   the c3 static C2 case, leaving out its W3.5 and W3.6 (not applicable
   without an eigen-column key); the leak scan ignores only the physics
   text `beta~_d,f`.
4. The kernel of each P12d job was asked but not recorded, because the
   environment lacks `threadpoolctl` and the wrapper's fallback wrote an
   empty list. A post-hoc probe (after every run had finished) read the
   OpenBLAS core name: Haswell on c01 workers 1, 3, and 9, and SkylakeX
   on c02 workers 14 and 15, as each leg asked. The probes of c02 workers
   12 (the Haswell-forced overlap) and 13 are pending; those workers were
   held by another job and were not taken. No judged item relies on
   c01 and c02 agreeing bitwise.
5. The c02 Haswell-forced leg still uses NumPy AVX-512 ufuncs, so 76 of
   its 177 arrays are bitwise equal to c01's and the overlap is judged
   within its tolerances only.

### Packed runs (`--packed`, TASK-20261124-01 P1)

Owner 2026-11-24, "Pack 2 runs per worker" (original, owner 2026-10-28: one
of our jobs per worker). The run commands of `tools/tfm_msre.py` with
`--site necluster` (`eigen run`, `delayed-columns banks|run`,
`time-kernels banks|run`) take an opt-in `--packed`: the run is a packed
gateway job in one of the two slot leases of a c01 worker, at 12 threads as
before. It needs `NOISEDT_GW_SLOT` 0 or 1, and the job's `meta.json` must
name `--worker-index`; otherwise exit 2 and nothing runs. The preflight
accepts a 1-minute load of 44.0 or less and at most one `openmc` process
under its own rule text, and the cap gate multiplies its projection by 1.25.
The site record adds `slot`, `packed` and `openmc_processes_at_start`.
Without `--packed` the rule, its text and the records are unchanged.
Details: `helpers/noisedt_gw/README.md`, "Two runs per c01 worker
(TASK-20261124-01 P1)".

### Limits

1. Every c3 value holds for deck c3's salt, the necluster build of
   record, and the Haswell kernel of c01 (c3's records on c01 are
   Haswell records); a bitwise rule on them is checked on c01, not on
   owl.
2. The c3 statepoints and `summary.h5` stay on the cluster until they
   are released (`p12b_record-r2.json`, `stays_on_cluster`); the exports,
   run records, and banks named above are the records.
3. The WP2 surrogate and the gamma cases keep deck c2 (Q72); the
   `tools/tfm_msre.py` default deck stays c2 (Q74).
4. The pending c02 probes (decision 4) leave the kernels of two jobs
   recorded as asked only.

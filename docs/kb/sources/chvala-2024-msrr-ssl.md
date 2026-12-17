---
key: chvala-2024-msrr-ssl
citation: O. Chvala, MSRR neutron detection instrumentation and neutron noise scientific surveillance layer, unpublished memo dated June 4, 2024, 9 pp.
kind: report
file: lit:dl/MSRR_neutron_noise_SSL.pdf
pages: 9
relevance: medium
topics: [msr-noise, zero-power-noise, power-reactor-noise, msr-kinetics, delayed-neutrons, detectors, feynman-rossi]
msrnoise: [noise_sim, spectra, detector, flowing, perturbations, mpact, gamma_noise, tfm.detectors, NOISE_OUTPUT OD-4, NOISE_OUTPUT OD-5, GAMMA_NOISE, CAPABILITIES, BLUEPRINT]
---
## Scope

This is the owner's own memo (O. Chvala, dated June 4, 2024, p. 1),
unpublished. It argues for neutron noise as a "scientific surveillance
layer" (SSL) of the Molten Salt Research Reactor (MSRR), separate from
the safety-related neutron I&C, which it assumes exists apart and does
not analyze (p. 3, §2.3). It lists what the SSL should measure at zero
power and at power (pp. 3-4, §2.3). It then sets requirements on
detector regions, spectral sensitivity, spatial and timing resolution,
fluence, and detector types (pp. 4-6, §3), proposes minimum detector
counts by type and location (p. 7, Table 1), and gives a formula for
the count rates expected at fresh-core startup (p. 9, Appendix A). It
has no noise model, no closed form, and no measured data.

- **Owner decision (2026-10-12).** Rule 6 of the kb (README, Rules)
  excludes unpublished owner material. The owner decided on 2026-10-12
  to card this memo all the same, in our own words with page locators,
  and to leave out its cost estimate: Table 2 (p. 7) and the cost
  figures of §4 (p. 6). This card gives no cost, unit cost, or price.
- The PDF is in `lit:dl/` (README, Folder aliases). It was read in
  place, as page images, and not copied.
- Locators are the printed page numbers, which equal the PDF pages
  (p. 1 holds the title, abstract, and contents), with section,
  footnote, figure, table, and equation numbers.
- BENCHMARKS does not record this source.

## Model and assumptions

The memo states requirements and the reasons for them. It assumes no
model; the points below are its arguments, restated.

- **Why neutrons** (p. 2, §1). The primary-loop structures of an MSR
  cannot be inspected visually. Remote survey during maintenance (the
  memo names ultrasound) is likely ruled out by the radiation of
  activated parts and residual salt. Cooling the thermal enclosure
  stresses it thermally, and opening the primary barrier risks the
  escape of volatile fission products and the ingress of oxygen and
  humidity. Sensors of temperature, flow, vibration, or salt level
  would sit inside the thermal enclosure, too hot and too irradiated
  for ordinary sensors, and gammas are a continuous background with
  little discerning power. That leaves neutrons, which can be detected
  outside the thermal enclosure (p. 2, §2). The gamma-noise study of
  TASK-20261022-01 reads the gamma clause in a 1-D toy model: with the
  illustrative D0 yields the delayed and activation photons leave the
  shot-noise-limited signal-to-noise ratio between 0.74 and 1.17 times
  that of a prompt-only detector, and no gamma detector adds
  information beyond five axially spaced neutron rows
  ([GAMMA_NOISE.md](../../GAMMA_NOISE.md), section 8; a model result,
  not a statement about the MSRR). With the ENDF/B-VII.1 U-235 chain
  families in place of D0's, the clause reads the same at the level of
  the verdicts: the delayed and activation photons leave the ratio between
  0.75 and 1.03, and no gamma detector adds information
  ([GAMMA_NOISE.md](../../GAMMA_NOISE.md), section 18).
- **Code qualification** (p. 2, §2.1-2.1.1). The data should be good
  enough to compare with transport codes for later licensing. The key
  effect is the axial shift of the flux with circulation speed: the
  delayed-neutron precursors (DNPs) drift with the salt, so their
  emissions, and the flux, shift downstream as the flow rises. The memo
  states that SCALE, MCNP, and Serpent cannot account for this shift,
  as they assume static fuel. Footnote 1 names GenFOAM and
  "MPACT+Syth" (as printed) as deterministic codes that should resolve
  it, and leaves OpenMC open. The shift should be measured at zero
  power and with thermal feedback, by at least four axially spaced
  detectors. The real DNPs follow the 3-D core flow, so the shift is a
  3-D pattern that depends on pump speed, and resolving it needs axial
  and radial segmentation.
- **Zero-power noise** (p. 3, §2.2.1, ref. [3]). Neutrons come in
  correlated fission chains. A counting window much longer than the
  generation time therefore sees a relative fluctuation above the
  `1/sqrt(N)` of independent events. Feynman-alpha, Rossi-alpha, and
  coincidence counting give the absolute power, cross sections,
  multiplication factor, and delayed fraction (refs. [4], [5]), and
  serve safeguards (refs. [6], [7]); MSRE kinetic parameters were measured
  this way (ref. [8], Kerlin and Ball, ORNL CF-66-2-67).
- **Zero power and power** (p. 3, footnote 2). Zero power: low enough
  that thermal feedback does not act on reactivity. Power operation:
  thermal feedback contributes; or, alternatively, power noise
  dominates the inherent noise, or the core needs external cooling.
- **Power noise** (p. 3, §2.2.2). Fluctuating thermal and mechanical
  properties (temperature, pressure or flow, boiling, and vibrations of
  rods, assemblies, and loops) perturb the cross sections. The memo
  lists the LWR applications (ref. [9]) and the MSRE estimate of
  circulating void fraction (ref. [10], Fry, Kryter, and Robinson,
  ORNL-TM-2315). From Pázsit et al. (refs. [11]-[15]) it takes four
  points: circulation raises the noise, mainly its point-kinetic part;
  tighter spatial coupling raises the point-kinetic part; absorption
  and fission fluctuations give noise of different form, unlike in
  solid fuel; and flow-velocity fluctuations (pumping) should leave a
  signature of their own.
- **Penetration** (p. 3, §2.2.2). The neutron interaction length in a
  graphite-moderated MSR is almost 10 times an LWR's, so noise may
  probe more deeply and reduce the need for in-core detectors.
- **Timing** (p. 3, §2.2.2). The most sensitive methods correlate
  neutron arrival times in or across detectors, and need a time
  resolution below the generation time.
- **Detector placement** (p. 4, §3.1). Both detector regions lie outside
  the core: the hot region outside the vessel but inside the thermal
  enclosure, and the cold region between the thermal insulation and the
  radiation shield. The memo calls the detection needs of a commercial
  reactor not well defined and takes as a reasonable guess that the
  closer to the core a reliable detector sits, the better. It therefore
  suggests a few high-temperature fission chambers inside the thermal
  enclosure, mainly to validate the detectors and to build relations
  with vendors, and puts most SSL detectors in the cold region, where
  established, commercially available detectors can be used (footnote 4
  gives a vendor's ex-core fission chambers as an example). Table 1
  reflects this rule: the 2 HT chambers alone sit in the row "Inside
  thermal shield", and the regular and startup-range detectors fill the
  axial rows and the row below the drain tank (p. 7).

## Key equations

Only Appendix A (p. 9) has equations. Here `phi(r, E)` is the flux per
unit energy, `Phi(r) = int phi(r, E) dE` the energy-integrated flux,
and `sigma_f(E)` the U-235 fission cross section (the memo's
`sigma_f^235`). Subscript `x` is the MSRR's local spectrum, `T` a
thermal (Maxwellian) one.

- **Sensitivity unit** (Eq. (1)). A detector sensitivity `d_sens` is
  quoted in cps/nv, and the memo defines nv as "neutron flux in a unit
  of volume", with
  `[nv] = n cm s^-1 = (n cm^-2 s^-1) cm^3`
  (see Cautions for this reading).
- **Spectrum correction** (Eq. (2)). The vendor's sensitivity assumes a
  thermal spectrum, peaked at 0.025 eV. Taking U-235 fission as the
  detecting reaction, the ratio `c(r) = RR_x(r)/RR_T(r)` of the
  reaction rates in the local and in the thermal flux is
  `c(r) = int phi_x(r, E) sigma_f(E) dE / int phi_T(r, E) sigma_f(E) dE`.
  The atom density of the sensitive layer cancels. Both fluxes must be
  normalized to the same value, hence the `r` on `phi_T`.
- **Local normalization** (Eq. (3)). Normalizing each flux in its own
  integral,
  `c(r) = [int phi_x(r, E) sigma_f(E) dE / Phi_x(r)] / sigma_f,T`,
  `sigma_f,T = int phi_T sigma_f dE / int phi_T dE = 584.3 b`,
  the thermal-flux-weighted U-235 fission cross section as printed.
- **Response** (Eq. (4)). The count-rate density, in cps/cm^3, is
  `y(r) = d_sens c(r) Phi_x(r) = d_sens int phi_x sigma_f dE / sigma_f,T`,
  with the cross sections in cm^2 (584.3e-24 cm^2).
- **In groups** (writer's restatement and derivation, not in the memo;
  not of record). With group fluxes `phi_g(r)` and group-collapsed
  `sigma_f,g` of the deposit,
  `y(r) = (d_sens/sigma_f,T) sum_g sigma_f,g phi_g(r)`. That is a
  detector with group weights `w_g = sigma_f,g/sigma_f,T`, the form of
  msrnoise's `w_dg` (`docs/NOISE_OUTPUT.md` section 3.4). Its
  first-order noise with the `own` normalization is
  `delta y/y0 = sum_g w_g delta phi_g / sum_g w_g phi0_g`, in which
  `d_sens` and `sigma_f,T` cancel: a relative noise needs only the
  ratios of the `sigma_f,g`.

## Parameters and data

All values as printed. "Flux" is in n cm^-2 s^-1 (printed n/cm2/s).

| Quantity | Value | Locator |
| --- | --- | --- |
| MSRR full power | 1 MW | p. 2, §2 |
| Flux at the core's elevation, between thermal enclosure and radiation shield | about 10 at fresh-core startup; "between 2 to 7e11" at full power | p. 2, §2 |
| Temperature outside the thermal enclosure | below 200 °C | p. 2, §2 |
| Hot region (outside the vessel, inside the thermal enclosure) | detector service above 700 °C; one supplier identified; a few HT chambers, mainly for detector validation and vendor relations | p. 4, §3.1, footnote 3 |
| Cold region (between thermal insulation and radiation shield) | under study, but it will "confidently be below 250°C"; most SSL detectors, of established types | p. 4, §3.1, footnote 4 |
| High-temperature fission chamber | rated 800 °C; pulse-mode sensitivity 0.033 cps/nv | p. 9; ref. [16] |
| Small in-core fission chamber (Photonis) | 0.01 cps/nv, pulse mode, thermal neutrons | p. 6, §3.7 |
| Small 3He detector | well above 1 cps/nv | p. 6, §3.7, footnote 6 |
| Fission-chamber exposure limit (Photonis) | 2e19 n/cm^2 thermal, after which 1% of sensitivity is lost | p. 6, §3.6 |
| Cold-region fluence over five years | about 1e20 n/cm^2, at a flux up to 7e11 | p. 6, §3.6 |
| Generation time, MSRR | `Lambda` ≈ 3e-4 s; 0.3 ms | p. 3, §2.2.2; p. 6, §3.5 |
| Generation time, bare fast subcritical assemblies (safeguards) | ≈ 1e-7 s | p. 3, §2.2.2 |
| Interaction length, graphite-moderated MSR | almost 10 times an LWR's | p. 3, §2.2.2 |
| Thermal peak at 873 K | 0.075 eV | p. 5, §3.2 |
| Thermal peak assumed by manufacturers | 0.025 eV | p. 6, §3.6; p. 9 |
| Radiation shield | resembling ≈ 5 wt% borated polyethylene | p. 5, footnote 5 |
| Fuel-salt neutron source | mostly (alpha, n), mean energy about 3 MeV | p. 9 |
| U-235 fission cross section, thermal-flux weighted | 584.3 b | p. 9 |
| Axial resolution | at least 4 axially separated detectors; 6 recommended | p. 2, §2.1.1; p. 5, §3.4 (ref. [17]) |
| Radial resolution | 8 positions to identify a channel blockage, "a reasonable guess" for a small reactor; the true minimum needs a separate high-fidelity multi-physics study | p. 5, §3.4 |
| Integral properties (e.g., overall void fraction) | few detectors, perhaps one | p. 5, §3.4 |
| Timing, zero power | microseconds in pulse mode | p. 6, §3.5 |
| Sampling, power range | 2 kHz; a start at 500 Hz still useful | p. 6, §3.5 |
| Startup-range layout | 4 radial positions above and below the core, plus 6 axial positions opposite the downcomer | p. 6, §3.7 |
| Fill-height detectors | 2-3 above and below the axial set, at two radial locations | p. 6, §3.8 |
| Drain-tank transfer | 3He or boron-lined detectors in the cold region under the drain tank | p. 6, §3.8 |
| Readout example | 4 channels, 100 MS/s, 14 bit (CAEN DT5781) | ref. [18], p. 8 |

**Detector counts** (Table 1, p. 7). HT is the high-temperature
fission chamber, FC a regular fission chamber (CFUE24 named as an
example), and PBD the sensitive startup-range detector, 3He or
boron-lined (the caption calls it "3He or BD"). East is the direction
of the downcomer.

| Location | HT | FC | PBD |
| --- | --- | --- | --- |
| Inside thermal shield | 2 | 0 | 0 |
| Axially, North | 0 | 6 | 2 |
| Axially, South | 0 | 6 | 2 |
| Axially, West | 0 | 12 | 12 |
| Axially, East | 0 | 12 | 2 |
| Axially, NW | 0 | 6 | 0 |
| Axially, NE | 0 | 6 | 0 |
| Axially, SW | 0 | 6 | 0 |
| Axially, SE | 0 | 6 | 0 |
| Below drain tank | 0 | 2 | 2 |
| Total | 2 | 62 | 20 |

The columns sum to the printed totals (writer's check).

**Measurements at zero power** (pp. 3-4, §2.3): the presence of salt
in the drain tank and its multiplication factor; the axial salt height
during the fill; the multiplication factor and beta of the core salt
after the fill, all rods in; the void fraction; the salt circulation
speed; the axial flux shift at several circulation speeds; and the
system power (in fission/s) throughout zero-power operation.

**Measurements at power** (p. 4, §2.3): the axial salt height, with
early detection of a leak; the void fraction; the circulation speed;
the axial flux shift at several speeds; the nominal vibration spectrum
of the primary components, whose departures warn of degradation; pump
impeller wear, seen as a change in the periodic structure or strength
of the blades' "swishing"; vibration of graphite blocks, which can
indicate chipping or flow blockage; local salt boiling behind a
blocked channel; and a map of the salt flow inside the core, from the
DNP imprint on the 3-D flux combined with noise tomography of the
moving voids.

**Regions of special interest** (p. 6, §3.8): the salt transfer from
storage to the drain tank, the core fill, the stability of the fill
height, and an unexpected drain or salt loss by a leak. Neutron
detectors play a secondary role there and need only a few additions.

## Results

- **Figure 1** (p. 5). The ratio of the cold-region to the hot-region
  flux spectrum against neutron energy, from a SCALE/DENOVO model with
  252 groups (the model is named "Kappa Dev" and not described). Two
  curves, mid-core and top-core, are each normalized to a mean of 1 over
  the 252 groups. Writer's reading of the plot, not of record: below
  about 1 eV the top-core ratio lies near 1.2-1.37, highest near 0.1 eV;
  the mid-core ratio rises from about 0.7 at the lowest energies to
  about 1.15 near 0.3 eV; from 1 eV to 10 keV both drift down, from
  about 1.1-1.2 to about 0.85-1.05; above about 10 keV both scatter
  widely, with one off-scale spike just above 10 keV (about 2e4 eV by
  the gridlines). The memo's reading (p. 5, §3.2): outside the vessel
  the core neutrons are mostly fast, since the vessel steel filters
  thermal neutrons; the thermal neutrons of the cold region are mostly
  thermalized in the radiation shield and scattered back, and the steel
  liner of the insulation filters these too. A cadmium sheet over some
  cold-region detectors would cut that background.
- **Neutron spectrum** (p. 5, §3.3). A spectrum measurement does not
  look feasible in the space available; spectral indices unfolded from
  foil activation are suggested instead.
- **Detector types** (p. 6, §3.7). Fission chambers are unlikely to
  cover the whole MSRR range, so a mix of 3He, BF3, or boron-lined
  detectors and fission chambers is preferred.
- **Table 1** (p. 7) is the memo's conclusion: the minimum recommended
  counts, 2 HT, 62 FC, and 20 startup-range detectors (p. 6, §4).
- **How Table 1 follows from the text** (writer's inference, not stated
  in the memo). HT: 2, the "few" chambers of §3.1. FC: 8 radial times 6
  axial positions (§3.4) give 48; 6 more at each of two radial
  positions, West and East (the fill-height set of §3.8, read as 3 above
  and 3 below), give 12; and 2 sit under the drain tank: 62. Startup
  range: 4 radial positions above and below the core (§3.7) give 8, 6
  axial positions opposite the downcomer (West) give 6, and 2 sit under
  the drain tank: 16. The other 4 at West could be fill-height detectors
  (§3.8 asks for both types), but §3.8 names two radial locations; this
  is not resolved.
- **Reproducible by msrnoise**: nothing. Figure 1 needs 3-D transport
  through the vessel, insulation, and shield; Table 1 is a design; and
  Appendix A needs the local spectrum `phi_x(r, E)`, which msrnoise does
  not compute.

## Conventions

- **Time and Fourier sign.** None stated; the memo has no transform,
  spectral density, or transfer function. Frequencies appear only as
  sampling rates in Hz (p. 6, §3.5).
- **Reactivity.** None; multiplication factors are named, not given.
- **Delayed neutrons.** DN and DNP abbreviate delayed neutrons and
  their precursors (p. 2); beta and a generation time `Lambda` are
  named without a definition or an equation (pp. 3-4).
- **Units.** Flux n/cm2/s, fluence n/cm2, sensitivity cps/nv with nv
  per Eq. (1), count-rate density cps/cm^3 (Eq. (4)), cross sections
  in b, energies in eV, and temperatures in °C and K. Figure 1's ratios are
  in arbitrary units, normalized to a mean of 1 over the groups.
- **Directions.** Compass directions around the core; East is the
  downcomer's (Table 1 caption, p. 7).

## Relevance to msrnoise

Medium. The memo is a requirements source for NoiseDT's planning, not
a verification source: it states what a noise surveillance layer
should measure and with what detectors, and msrnoise can check none of
it. Requirement by requirement, what msrnoise has and lacks:

- **Ex-core detectors** (pp. 4-5, §3.1-3.2). Every SSL detector is
  outside the core. msrnoise detectors are ideal in-core functionals
  of a 1-D slab (uniform, window, or point; `absolute` or `own`), with
  no transport to an ex-core location, no shielding, no efficiency, and
  no counting statistics (OD-5; `docs/NOISE_OUTPUT.md` sections 1 and
  20; `docs/CAPABILITIES.md` sections 5 and 12). The TFM-C detectors
  are births, production, and absorption functionals on the TFM mesh
  (`docs/CONVENTIONS.md`, Detector conventions); ex-core detector
  tallies are outside the TFM-C scope (CAPABILITIES section 12).
- **Spectral sensitivity and Appendix A** (p. 5, §3.2; p. 9). An
  energy response is not built (CAPABILITIES section 12). In two
  groups the nearest form is a detector with group weights `w_dg` on
  the flowing path (NOISE_OUTPUT section 3.4), which Eq. (4) maps onto
  as shown under Key equations. There is no cadmium cover, liner, or
  shield.
- **Axial flux shift with circulation** (p. 2, §2.1.1; p. 4). The
  flowing solvers give the steady state of a 1-D slab with moving fuel
  (`flowing.static_reference_cell_averages`), so the 1-D precursor
  drift and its shift of the flux along the flow are computed. They
  hold one plug-flow salt speed (a region with another speed raises
  `ValueError`; AGENTS.md, "One salt speed"), so the 3-D flow structure
  the memo wants mapped has no counterpart.
- **Circulation speed and velocity fluctuations** (p. 3; p. 4). A
  velocity forcing exists, `perturbations.velocity_forcing` with the
  exact reference `flowing.propagating_reference_cell_averages`, in
  ANE 90's form: a non-conservative velocity source and an unmodulated
  loop time (CAPABILITIES section 4). It is not a `noise_sim` term kind
  (absorption, fission, and source only; NOISE_OUTPUT section 8.5), so
  `run_noise` cannot run it.
- **Void fraction and axial flow rate from voids** (p. 4; p. 5,
  §3.4). Voids exist only as absorption or advected shapes passed to
  the generic builders; there is no void or bubble transport generator
  (CAPABILITIES section 12). The transit time between axially separated
  window or point detectors appears in the model phase,
  `arg S_12 = +omega (t2 - t1)` (AGENTS.md, "Noise-output spectra"),
  and advected modes are verified only up to `omega_res`
  (NOISE_OUTPUT section 8.3). The slab coordinate is the flow
  direction, so an axial detector set has a 1-D counterpart; the 8
  radial positions do not (inference).
- **Zero-power measurements** (pp. 3-4, §2.3). msrnoise has no
  counting statistics and no branching (zero-power) noise source
  (NOISE_OUTPUT section 1; `TOPICS.md` sections 4 and 8), so Feynman-
  and Rossi-alpha are not modeled. It linearizes about a critical
  state (NOISE_OUTPUT section 1), so the subcritical drain tank and the
  fill have no model (`TOPICS.md` section 9). `absolute` outputs are
  per unit production normalization, not watts (NOISE_OUTPUT section
  20), so the system power is not an output. TFM-C reports
  `-beta/Lambda` among its RAPID-comparable scalars, for the TRIGA
  only: solid fuel and zero flow, with no MSR claim (CAPABILITIES
  section 7, P8a).
- **Vibrations, pump, graphite, boiling, and blockage** (p. 4). No
  generator exists. BLUEPRINT T3 lists blockage, void and bubble
  transport, and hot spots and incipient boiling, none built (CAPABILITIES
  section 12); vibration and pump forcing are not among the T3
  generators (`docs/BLUEPRINT.md`, T3). The `noise_sim` base cases hold
  one uniform medium, so there is no interface to vibrate (NOISE_OUTPUT
  section 8.5).
- **Timing resolution** (p. 6, §3.5). msrnoise works in the frequency
  domain only, with no time-domain synthesis and no FFT or Welch
  estimator (OD-4; NOISE_OUTPUT section 1). Sampling at 2 kHz reaches
  1 kHz (6283 rad/s) and at 500 Hz 250 Hz (1571 rad/s) (our
  arithmetic, not of record), while the flowing transfers are verified
  on 0.1-1e3 rad/s, up to about 159 Hz (AGENTS.md, numerics rules;
  CAPABILITIES section 1). Microsecond pulse timing belongs to
  counting statistics, which are absent. A digitizer's anti-alias
  filter could be approximated at best by
  `detector.electronics_response` (a gain, one pole, and a delay;
  inference).
- **Fluence and degradation** (p. 6, §3.6). Not built: calibration
  drift and degradation are in CAPABILITIES section 12.
- **Flow mapping and noise tomography** (p. 4, last item of §2.3;
  p. 2, §2.1.1). The flowing solvers and `noise_sim` are 1-D slabs with
  one salt speed; the `mpact` basis state lives on the same 1-D FV mesh
  (`(G, n)` arrays; `mpact` module docstring), with no MPACT driver;
  and there is no inverse module (BLUEPRINT T5; CAPABILITIES section
  12). **Owner statement (2026-10-12):** space-time resolved noise is
  needed for the noise tomography the memo names. The planning card is
  TASK-20261012-03; this card does not plan it.
- **OpenMC** (p. 2, footnote 1). The memo leaves open whether OpenMC
  can resolve the axial shift. msrnoise's OpenMC TFM work is
  solid-fuel and zero-flow (the TRIGA), and a flowing-fuel Monte Carlo
  TFM is not built (CAPABILITIES sections 7 and 12).

Cards for the memo's references: ref. [1] is
[saito-1979-pne3](saito-1979-pne3.md); ref. [9] is
[pazsit-demaziere-2010-handbook](pazsit-demaziere-2010-handbook.md);
and refs. [12]-[14] are [pazsit-2014-ane64](pazsit-2014-ane64.md),
[dykin-pazsit-2016-nt193](dykin-pazsit-2016-nt193.md), and
[dykin-2016-ane90](dykin-2016-ane90.md). Ref. [15], Pázsit and Dykin's
chapter in *Molten Salt Reactors and Thorium Energy* (Elsevier, 2017,
pp. 111-166), is presumably the chapter (Chapter 5 of that book) that
the lecture of
[pazsit-dykin-2018-tmsr-lecture8](pazsit-dykin-2018-tmsr-lecture8.md)
follows (its p. 4; our inference, as the memo gives no chapter
number). No other reference has a card: refs. [2]-[8], [10], [11],
and [16]-[18]. Ref. [11] is Pázsit and Jonsson, Nucl. Sci. Eng. 167
(2011) 61-76, not the carded
[jonsson-pazsit-2011-ane38](jonsson-pazsit-2011-ane38.md). Ref. [17]
(Pázsit et al., Prog. Nucl. Energy 138 (2021) 103805, the axial void
velocity in BWRs from in-core noise) backs the four-detector minimum
of §3.4.

## Cautions

- **The unit nv** (p. 9, Eq. (1)). In common vendor usage nv is a flux
  (n cm^-2 s^-1), and a sensitivity in cps/nv times the flux gives the
  whole detector's count rate. Eq. (1) instead gives nv the units of a
  flux times a volume, so that Eq. (4) yields a count rate per cm^3.
  The memo's form is kept here; which reading a datasheet intends is
  not checked (our reading).
- **The 584.3 b** (p. 9). It is printed as the U-235 fission cross
  section weighted by the thermal flux. Writer's check, not of record:
  ENDF/B-VII.1 at 294 K gives 584.90 b at 0.0253 eV, and 506.1 b
  averaged over a Maxwellian flux with kT = 0.0253 eV (0.865 of the
  point value). So 584.3 b is close to the point value, not to the
  flux average. Our reading: if the vendor's nv is the conventional
  2200 m/s flux, the point value is the consistent normalization; if
  it is the true Maxwellian flux, `c(r)` would be about 15% larger
  (584.3/506.1, our arithmetic). The memo does not say which.
- **Two temperature bounds.** Outside the thermal enclosure the memo
  gives below 200 °C (p. 2, §2), and for the cold region "confidently
  be below 250°C" (p. 4, §3.1).
- **Flux range** (p. 2, §2). "between 2 to 7e11 n/cm2/s" is read as
  2e11 to 7e11, which fits "up to 7e11" on p. 6 (our reading).
- **Fluence** (p. 6, §3.6). Five years at 7e11 is 1.10e20 n/cm^2 at
  continuous full power, 5.5 times the 2e19 limit (our arithmetic, not
  of record); the memo rounds it to about 1e20 and notes that the
  ex-core flux is not thermal, so the effective exposure is lower.
  Whether the 1% loss is per 2e19 or a single threshold is not stated.
- **Thermal peaks.** 0.075 eV at 873 K (p. 5) equals kT at 873 K
  (0.0752 eV, our arithmetic), the peak of the flux per unit energy;
  the 0.025 eV of pp. 6 and 9 is the room-temperature value (kT at
  about 293 K; our arithmetic).
- **Names for one location.** Table 1's row "Inside thermal shield"
  (p. 7) holds the 2 HT chambers, which the placement rule of §3.1
  puts inside the thermal enclosure, in the hot region (p. 4). Only
  the equation of "thermal shield" with "thermal enclosure" is our
  reading.
- **Three abbreviations for one detector.** BD (p. 6, §3.7), BPD
  (p. 6, §3.8), and PBD (Table 1 header, p. 7), whose caption calls
  the column "3He or BD".
- **"In the core region"** (p. 6, §3.7). The preferred detector mix is
  placed "in the core region", while §3.1 puts every detector outside
  the core (p. 4); presumably the core's elevation is meant (our
  reading).
- **Table 1 and the text.** The text does not derive the FC and
  startup-range counts of Table 1 (the 2 HT chambers follow the "few"
  of §3.1), and 4 of the 20 startup-range detectors at West are not
  accounted for by it (Results; writer's inference).
- **Undefined names.** "Kappa Dev" (Figure 1, p. 5), "MPACT+Syth"
  (footnote 1, p. 2), and CFUE24 (Table 1 caption) are not explained.
  The (alpha, n) mean energy of about 3 MeV (p. 9) is not checked.
- **Typos.** "assenting" for assumption (p. 2, §2.1.1); "this is
  technique" (p. 3, §2.2.2); "though out" for throughout (p. 4); "shown
  in 1" for Figure 1 and "ratio of cold over hot ratio" (p. 5, §3.2);
  "enegy" on Figure 1's axis (p. 5); "recommenced" for recommended
  (p. 6, §4); and "thought the MSRR core" for through (p. 9).

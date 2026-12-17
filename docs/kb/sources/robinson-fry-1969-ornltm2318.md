---
key: robinson-fry-1969-ornltm2318
citation: J. C. Robinson, D. N. Fry, Determination of the Void Fraction in the MSRE Using Small Induced Pressure Perturbations, ORNL-TM-2318, Oak Ridge National Laboratory, Instrumentation and Controls Division (February 6, 1969)
kind: report
file: "https://media.githubusercontent.com/media/openmsr/msr-archive/master/docs/ORNL-TM-2318.pdf (public copy in the openmsr msr-archive; downloaded 2026-10-25; sha256 8106b54c2dff5642e1397b06859b8c73d43486153af7d93dcdbfdd23b36bb779; not distributed)"
pages: 58
relevance: medium
topics: [msr-noise, msr-kinetics, transfer-function, spectra, experiments]
msrnoise: [card TASK-20261025-07 (void and bubble generators, regimes V1-V5), noise_sim, spectra, BLUEPRINT, TOPICS section 11]
---
## Scope

The follow-up to [fry-1968-ornltm2315](fry-1968-ornltm2315.md). With the
MSRE at 5 MW, a sawtooth pressure perturbation of about 0.3 psi and a
40 s period was put on the fuel pump bowl's helium cover gas. The
neutron-flux response was measured against the pressure with five data
reduction methods, and the modulus of the flux-to-pressure frequency
response `|G|` was set equal to that of an analytical model in which the
void fraction is the unknown. The report infers a circulating void
fraction between 0.023 and 0.045 vol % at the time of the test
(Abstract, p. 1; Sec. 6, p. 42). The model was developed earlier
(Abstract, p. 1) and is checked here against zero-power and 5 MW
responses (Sec. 2.3, pp. 17-22).
**Read in full** (all 58 PDF pages; the PDF page equals the printed page;
the contents page, p. 3, matches the body). "cps" is cycles per second,
i.e., Hz. A public report from a public archive copy: README rule 5
and the folder aliases do not apply (rule 6 is met: both are public
ORNL reports).

## Model and assumptions

- Mechanism (Sec. 2.2, p. 6): the compressibility of the entrained
  helium is "postulated" to be the mechanism with the greatest effect
  on the reactivity that pressure perturbations induce. The governing
  equations are the gas equation of state, mass conservation for the
  gas and the salt, momentum of the mixture, energy of the salt-gas
  mixture and of the graphite, one-group diffusion with six precursor
  families, and the precursor balance with transport
  (Eqs. (1)-(12), pp. 6-8). One-dimensional flow is assumed (p. 6).
- Slip (Eqs. (5)-(6), p. 7): `V_g = S V_f` with `S = (1 - alpha)/(K - alpha)`
  and `alpha` the void fraction. The constant `K` is not given a value.
  (For `K = 1`, `S = 1`, no slip: our arithmetic.)
- Linearization (p. 8): velocity fluctuations do not significantly
  affect the precursor balance, and the gas density fluctuates in
  proportion to the pressure, `Delta rho_g = rho_g0 [DeltaP/P0 -
  DeltaT/T0]` (Eq. (13)). The temperature term is dropped because "the
  ratio of the mean temperature to the mean pressure" is "in the range
  of 40" (p. 8; no units are given, so the card does not interpret it).
  The hydraulic part (Eqs. (1)-(6)) and the neutronic part
  (Eqs. (7)-(12)) are then solved independently (p. 8).
- Hydraulic model (Eqs. (14)-(16), p. 9): the state `X = (DeltaV,
  Delta alpha, DeltaP)`, a 3 x 3 system `A dX/dz + B X = 0`, solved by
  matrix exponentials (ORNL-TM-1933, p. 9, footnote 6) region by
  region, with continuity between six regions (the drawing is that of
  ORNL-TM-2315, but here the heat exchanger is left out, p. 10, while
  2315 p. 12 puts it in region 1; Fig. 1, p. 11) and the pressure fluctuation
  inserted at
  the pump bowl so that the output of region 6 is the input of region 1
  (p. 10). The heat exchanger and "details of the pump bowl" are left
  out; the pump bowl enters only through the boundary conditions
  between regions 1 and 6 (p. 10).
- Boundary conditions (p. 21): for both models, the pressure
  fluctuation at the exit of region 6 equals the inlet pressure
  fluctuation of region 1. Model A adds that the void-fraction
  fluctuation at the exit of region 6 equals that at the inlet of
  region 1. Model B adds that the fluctuation of the total mass
  velocity into region 1 is zero.
- Neutronic model (Eqs. (17)-(37), pp. 12-16): precursors transported
  with a loop transit return (Eq. (17), p. 12); the flux is separable,
  `phi(z, t) = H(z) N(t)` (Eq. (18)); a restricted variational principle
  with the adjoint as weight gives point-kinetics-like equations with an
  effective fraction `f_bar` (Eqs. (20)-(36)); the reactivity is a Taylor
  expansion in the local fuel and moderator temperature and the local
  void fraction (Eq. (37), p. 16). The void and temperature
  coefficients are not tabulated.

## Key equations

Notation as in `docs/CONVENTIONS.md`; `delta N / N0` is the fractional
flux fluctuation, `P` the pump bowl pressure (psi).

- Response (Eqs. (46)-(47), pp. 30-31): `S_NN(f) = |G(f)|^2 S_PP(f)`, so
  `|G| = [S_NN/S_PP]^(1/2)`, where `S_NN` is the `NPSD/IDC^2` and `S_PP`
  the pressure spectrum. Valid only for a background-corrected `S_NN`
  and absolute `S_PP`. `|G|` is in psi^-1.
- Transfer function and coherence (Eqs. (51)-(52), p. 35):
  `G = CPSD/PPSD`, `gamma^2 = |CPSD|^2/(NPSD PPSD)`, the same
  magnitude-squared coherence as `spectra.coherence`. Eq. (53), p. 36:
  `G = F{delta N/N0}/F{delta P}` (FOURCO). Eqs. (55)-(56), p. 36:
  `G = F{psi_12}/F{psi_11}`, `gamma^2 = |F{psi_12}|^2/(F{psi_11}
  F{psi_22})`, with 1 the pressure and 2 the flux.
- Sawtooth harmonic power (Eq. (50), p. 33): `P_n/P_0 = 1/n^2`.
- Detector and pressure channels (Eqs. (38)-(45), pp. 23-26):
  `I_AC,1 = I_DC,1 delta N/N0` (Eq. (40)), `V_1 = (R_1 G_1 I_DC,1)
  delta N/N0` (Eq. (41)), `V_P = a P` and `V_2 = a (R_3/(R_3 + R_2))
  G_2 delta P` (Eq. (45)); `R` are resistors, `G` the amplifier gains.
- Void inference (Eq. (57), p. 37):
  `VF_act = (|G|_exp/|G|_calc) VF_ref`. The calculated modulus is
  proportional to the void fraction of the model run (Fig. 4, p. 21;
  p. 37), so a single run at `VF_ref` scales the answer.
- Periodic line in noise (Appendix 8.1, pp. 43-55): with narrow-band
  filters of area `A_F = int F_1^* F_2 df` over all frequencies
  (Eq. (93)), a periodic component adds to the filter output
  `O(T, f_0) = P_bar A_F + (a_n^2 + b_n^2)/2` (Eq. (95), p. 54); the
  physically realizable area `A_R` gives
  `O = 2 P_bar A_R + (a_n^2 + b_n^2)/2` (Eq. (99)); and the one-sided
  `Y_11 = 2 P_11` for `f > 0` gives `O = Y_11 A_R + (a_n^2 + b_n^2)/2`
  (Eqs. (100)-(102), p. 55). The filter center must coincide with a
  harmonic of the test signal (p. 27).

## Parameters and data

| Quantity | Value | Locator |
| --- | --- | --- |
| Test signal | pressure sawtooth, 40 s period (0.025 cps), about 0.3 psi rise over about 40 s, then a bleed of about 0.3 psi; period reproducible to +-2 %; mean perturbation about 0 | Sec. 3, p. 22 |
| Record length | about 1 h per condition (with and without the test) | Sec. 4.1, p. 23; Sec. 5.1, p. 30 |
| Pressure sensor | in a helium supply line about 15 ft from the pump bowl | Sec. 4.1, p. 23 |
| Total fuel-salt loop time | about 25 s, "a frequency of 0.05 cps" as printed (1/25 s is 0.04 Hz: our arithmetic) | Sec. 5.5, p. 39 |
| Signal-to-noise ratio of the flux at the fundamental | about 10, falling with harmonic number | Sec. 6, p. 42 |
| `PPSD(f_0)` (line power), calculated and measured | 0.0045 and 0.0050 (10 % apart) | Eq. (48), p. 31 |
| `NPSD(0.025)` by Eq. (49) | 1.652e-8 | p. 33 |
| `|G(0.025)|`, analog method | 0.00128 psi^-1 from `[8.26e-9/5.0e-3]^(1/2)` | p. 33 |
| Analog analyzer | 10 channels, 0.017-6.3 cps, bandwidth 0.0125 cps, tape speedup 8; one channel used | Sec. 4.2.1, p. 27 |
| BR-340 FFT | effective 3.75 samples/s, 0.00366 to 0.937 cps, bin 0.00366 cps; uncalibrated | Sec. 4.2.2, p. 28; Sec. 5.3, p. 34 |
| D-analog CPSD | tape speedup 4, 5 samples/s | Sec. 4.2.3, p. 29 |
| Usable harmonics | analog: fundamental only; BR-340: fundamental + 3, relative only; CPSD: to the 4th; CABS: fundamental + first two | pp. 33-37 |
| `|G(f)|` and coherence at 0.025 cps | CPSD 0.00121, coherence 0.944; FOURCO 0.00126; CABS 0.00117, coherence 0.61 | Tables 1-3, p. 38 |
| `|G|_calc` at `VF_ref` = 0.064 %, 0.025 cps | Model A 0.00176; Model B 0.00343 | Table 4, p. 40 |
| Inferred void at 0.025 cps, all schemes | A: 0.042-0.046 vol %; B: 0.022-0.024 vol % | Table 5, p. 40 |
| Inferred void at the fundamental (0.025 cps), reported mean | 0.045 vol % (A), 0.023 vol % (B); the 1/n^2-weighted average over all harmonics of Table 5 "gave the same results" | p. 39 |
| Conclusion | between 0.023 and 0.045 vol % | Abstract, p. 1; p. 42 |
| Zero-power circulating `beta_eff` | measured 0.212 +- 0.004 % dk/k reactivity loss against static fuel; from static `beta_eff` 0.00666 to circulating 0.00454; model 0.00443; Prince 0.00444 | Sec. 2.3, pp. 17-18 |
| Void at an earlier pressure-release test (9 to 5 psi) | "2 to 3 %" by volume (their Ref. 12); Model A 2.5 %, Model B 1.6 % | Sec. 2.3, p. 21 |

Writer's check (our arithmetic, not of record): Eq. (57) with the
analog values gives `0.00128/0.00176 x 0.064 = 0.0465` (A) and
`0.00128/0.00343 x 0.064 = 0.0239` (B), which match the 0.045 and
0.024 of Table 5 (p. 40) to 4 %.

## Results

1. Zero-power response (Fig. 2, p. 19): the calculated flux-to-reactivity
   modulus and phase agree with Kerlin and Ball's data and the
   noise data of Fry et al. (their Ref. 11; 0.14-15 cps; p. 17) to the extent
   the authors call
   the model "satisfactory"; the calculated hump near 0.04 cps is
   ascribed to plug flow, which has no precursor mixing (p. 17). The
   noise data have no phase, since the spectra are APSD (p. 17).
2. 5 MW response (Fig. 3, p. 20): modulus and phase differ from the
   calculation below 0.008 cps (heat exchanger omitted), and the phase
   differs at higher frequency by a difference the authors "do not
   understand" (p. 18).
3. Reactivity-to-pressure modulus (Fig. 4, p. 21): calculated for Models
   A and B and compared with data from a sudden pressure release,
   analyzed by the control-rod motion needed for constant power. The
   authors conclude the predictions are "nominally
   correct" with no way to choose between A and B, though Model A
   looks nearer (pp. 21-22).
4. Test signal (Sec. 5.2, pp. 30-33): the flux NPSD with the pressure
   test has a clear line at 0.025 cps above the no-test record (Fig. 9,
   p. 32). The calculated sawtooth power (0.0045) agrees with the
   analyzer's (0.0050) within 10 % (p. 31). Our check: a sawtooth
   with an amplitude of 0.15 psi has a fundamental `(2 A/pi)^2/2` of
   0.0046 psi^2, consistent with the printed value if "about 0.3 psi"
   is peak to peak (inference).
5. Methods compared (Secs. 5.3-5.4, pp. 33-37; Tables 1-3, p. 38;
   Fig. 11, p. 41): at the fundamental the four methods give `|G|`
   from 0.00117 to 0.00128 psi^-1; at higher harmonics they scatter
   (CPSD 0.00013-0.00128, FOURCO 0.00080-0.00220). The coherence falls
   with harmonic number (CPSD 0.944 to 0.002 from 0.025 to 0.150 cps).
   The authors rank direct APSD as worst at low SNR and direct
   Fourier transform below CPSD and cross-correlation (p. 42).
6. Void fraction (Sec. 5.5, pp. 37-40): the scatter in the inferred void
   grows with frequency and is blamed on the 1/n^2 harmonic powers and
   on mixing that a one-dimensional plug-flow model omits (p. 39, with
   the measured `G` smooth where the calculated one has humps). The
   result is bracketed by the two boundary-condition models,
   0.023-0.045 vol %, "attributed to assumptions made in the modeling
   of the fuel pump bowl" (p. 42).
7. Recommendations (Sec. 7, p. 42): repeat at zero power, where the
   reactivity balance can fix the void and so select Model A or B;
   repeat at different void conditions with 233U fuel; pursue CPSD
   analysis of background pressure fluctuations.

The calculated `|G(f)|` of Table 4 and the curves of Figs. 2-4 are
what msrnoise would need to reproduce: a flowing-fuel point-kinetics or
space-resolved response in which the void reactivity comes from the
pressure through the gas compressibility. msrnoise has no such
hydraulic block, and the reports do not give the matrices or the void
coefficient needed to write one. An msrnoise estimate with stated
stand-ins for them (not a reproduction) is in
[VOID_NOISE.md](../../VOID_NOISE.md), "Level c (phase RC)".

## Conventions

- Transform: the correlation-to-spectrum transform is
  `P_12(f) = int psi_12(tau) exp(-2 pi i f tau) d tau` with
  `psi_12(tau) = <S_1(t) S_2(t + tau)>` (Eqs. (54), (72)-(73), pp. 36,
  46-47), so `P_12 = E[conj(Y_1) Y_2]` in the sense of Eq. (74)
  (p. 47). With 1 the pressure and 2 the flux, the report's `P_12` is
  msrnoise's `S_NP = E[Y_N conj(Y_P)]` with the subscripts in the other
  order, and `G = S_NP/S_PP` is the same either way. The report prints
  no sign convention for the transform of a signal, and no phase of the
  pressure-to-flux response is given. Its flux-to-reactivity phase
  (Figs. 2b, 3b) is a different function.
- Sidedness: the correlation transform is two-sided (Eq. (73a)). The
  one-sided density for `f > 0` is `Y_11 = 2 P_11` (Eq. (100), p. 55),
  which the report calls the form generally used for the APSD (p. 54).
  Which of the two Fig. 9 and Eq. (46) use is not stated (the analog
  ordinate is `O/A_F`, which by Eq. (95) is the two-sided `P_bar`, our
  reading). The flux enters as `delta N/N0` through `I_DC` (Eq. (40)), as
  in ORNL-TM-2315.
- Pressure in psi, so `G` is in psi^-1; the response to pressure at a
  given frequency in `|delta k/k / delta P|` is in arbitrary units
  (Fig. 4).
- Reactivity: "% dk/k" for the loss against static fuel is printed as a
  positive magnitude (0.212 +- 0.004, p. 17). The report prints no sign
  convention for subcriticality (see the `KNET` note in
  [fry-1968-ornltm2315](fry-1968-ornltm2315.md)).

## Relevance to msrnoise

- For regime V4 (injection and stripping): the report does not model
  gas injection or stripping. The pump bowl is replaced by boundary
  conditions on pressure and void (pp. 10, 21). The only input is the
  pressure at the bowl, so the experiment tests the compressibility
  mechanism that ORNL-TM-2315 proposes, not a bubble source.
- For V4's recirculation peaks at `n/T_c`: the calculated response has
  humps from plug flow (near 0.04 cps at zero power, p. 17; at 0.05 cps
  and above in the pressure response, p. 39), and the measured response
  is smooth there (p. 39), with the authors' suspicion of mixing. This
  is evidence for loop dispersion (card regime V5), not for sharp peaks.
- For V1-V3 (bubble population, slip, sizes): no bubble size or count;
  the slip ratio enters through an unvalued `K` (p. 7); the void is a
  fraction `alpha(z, t)`.
- For void-fraction values (for P1's documents, OQ-2): 0.023-0.045 vol %
  at one 5 MW condition (p. 42), the zero-power circulating `beta_eff`
  numbers (pp. 17-18), and the note that noise analysis alone gives only
  relative changes (Sec. 1, p. 4). The reports do not agree on the scale
  of void at their other conditions (see Cautions).
- The detector (ionization chamber, `delta N/N0` through `I_DC`) and
  the analysis chain are the same as in ORNL-TM-2315; for a synthetic
  record the normalization is `S_NN/IDC^2`, per cps.

## Cautions

- Equation numbering and cross-references in the main text and the
  appendix are not reliable: Eq. (15) is printed twice (p. 9; the second
  is the solution, whose exponent is written with `Z` while `Q = A^-1 B`
  is defined next); the Appendix refers to "Eq. (49)" for Eq. (61)
  (p. 44) and substitutes "Eq. (55)", the transfer function of Sec. 5.4, into
  Eq. (66) (p. 46); Eq. (90)
  prints `f_n = 2 pi n/T_0` in a section that uses `f` in cps, where
  `n/T_0` is meant. From `A dX/dz + B X = 0`, the exponent would be
  `-int Q dz'` (writer's derivation, not of record; the report prints
  no minus sign).
- The factor 1/2: Eq. (49) gives `NPSD(0.025) = 1.652e-8` (p. 33), and
  `|G|` is computed from half of it, 8.26e-9, with no reason given.
  Without it `|G|` would be 1.82e-3 psi^-1 (our arithmetic) and the
  inferred voids larger by a factor of 1.41. The CPSD, FOURCO, and
  CABS values at 0.025 cps (0.00117-0.00126, Tables 1-3, p. 38) agree
  with the 0.00128 that uses the half.
- The "2 to 3 %" void of the pressure-release test (p. 21) is a factor
  of about 7 to 10 above the 0.3 vol % that ORNL-TM-2315 gives as the
  largest displaced fuel volume (Sec. 4.3.4, p. 24 of that report) and
  about 40 to 70 times the 0.045 vol % inferred here (our arithmetic).
  The reports do not reconcile them.
  The 2-3 % cites ORNL-3872 (Aug. 1965) pp. 22-24 (footnote 12, p. 18),
  and the introduction cites ORNL-4037 (Aug. 1966) pp. 29-35 for
  pressure-release tests (footnote 3, p. 4). Two progress reports are
  cited; whether they describe the same tests is not stated.
- The plug-flow model gives humps that the data lack (near 0.04 cps,
  p. 17; at 0.05 cps and above, p. 39), and the total loop time of 25 s is
  quoted as 0.05 cps in the
  text (p. 39; 1/25 s is 0.04 Hz).
- Source slips: Fig. 2's legend cites "Ref. 9" and "Ref. 10" where the
  text cites refs. 10 (Kerlin and Ball) and 11 (Fry et al.) (pp. 17,
  19); Fig. 11's last tick reads "0.1025" for 0.125 (p. 41); Eq. (62)
  (p. 44) carries `exp(-2 pi j f tau)` where Eqs. (73b)-(74) imply
  `exp(+2 pi j f tau)` for the same correlation, so the transform sign
  is not self-consistent (magnitudes are unaffected; our reading).
- The 0.023-0.045 vol % spread is the two boundary-condition models'
  difference, not a statistical error (p. 42). The statistical
  confidence of single values is not given.
- Kataoka's card ([kataoka-1982-pne9](kataoka-1982-pne9.md), p. 268)
  records this report as "Robinson and Fry 1967"; the report is dated
  February 6, 1969 (cover). The 1967 is Kataoka's citation as the
  card transcribes it, which this report does not support. ORNL-TM-2315
  (p. 29, footnote 17) lists it as "to be published".

## Addition (card TASK-20261027-03 P7a2): the circulating beta_eff, pp. 17-18

**Read** as the text layer of PDF p. 17 and the pages around it (the
table row above); not re-read as page images. Sec. 2.3 compares the
model's calculated effective delayed neutron fraction, which is used with
the in-hour equation for rod calibration, with the measured one.
Experimentally the decrease in reactivity due to circulating fuel
relative to static fuel was 0.212 +- 0.004 % dk/k (p. 17). An assumed
static beta_eff of 0.00666 "would lead to a circulating beta_eff of
0.00454" (that is 0.00666 minus 0.00212, p. 18); the circulating value
calculated from the model was 0.00443, and Prince's was 0.00444. The
same section attributes the "hump" of the calculated response near 0.04
cps to the plug-flow assumption (no mixing of the precursors). The
importance weighting of these values is not stated in the pages read:
whether they are weighted or unweighted circulating fractions is the
comparison's reading (`docs/FEEDBACK.md` section 15.5, R0; section 17).

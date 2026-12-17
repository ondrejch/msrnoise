---
key: fry-1968-ornltm2315
citation: D. N. Fry, R. C. Kryter, J. C. Robinson, Measurement of Helium Void Fraction in the MSRE Fuel Salt Using Neutron-Noise Analysis, ORNL-TM-2315, Oak Ridge National Laboratory, Instrumentation and Controls Division (dated 8/27/68)
kind: report
file: "https://media.githubusercontent.com/media/openmsr/msr-archive/master/docs/ORNL-TM-2315.pdf (public copy in the openmsr msr-archive; downloaded 2026-10-25; sha256 44fb93dfc6d55fc486809da6ffd1b31863c64624fe0bc50d46f81060dd66d5f9; not distributed)"
pages: 32
relevance: medium
topics: [msr-noise, msr-kinetics, spectra, detectors, experiments]
msrnoise: [card TASK-20261025-07 (void and bubble generators, regimes V1-V5), noise_sim, spectra, BLUEPRINT, TOPICS section 11]
---
## Scope

A 1968 report of neutron-noise measurements at the Molten-Salt Reactor
Experiment (MSRE, 235U fuel) and of a model that explains them. The
authors ask whether helium bubbles circulating in the fuel salt make
neutron noise, whether that noise is large enough to see, and whether
its power spectral density (NPSD) can be tied to the circulating void
fraction (p. 5). The spectra were measured at 5 and 7 MW while the
fuel pump tank level, cover-gas pressure, and fuel outlet temperature
were varied (Secs. 4.2-4.3). A distributed-parameter hydraulic and
neutronic model with a pressure driving function is compared with them
(Sec. 3). The report concludes that circulating helium bubbles are the
principal source of the small neutron fluctuations, that the NPSD at
0.5-2 cps scales as the square of the void fraction, and that the
minimum void fraction is nearer zero than the earlier 0.1 vol %
(Abstract, p. 1; Sec. 5, p. 28). **Read in full** (all 32 PDF pages).
The PDF page equals the printed page. The contents page (p. 3) lists
page numbers that do not match the body from Sec. 2.2 on (see
Cautions); the locators below are the printed page of the body. "cps"
in the report is cycles per second, i.e., Hz. This is a public report
read from a public archive copy, so README rule 5 and the folder aliases
do not apply (rule 6, published sources only, is met; the card cites the
report and the URL).

## Model and assumptions

- Detector and acquisition: a boron-coated RSN-76A ionization chamber,
  filled with 1500 mm 4He and 50 mm CH4, in spare guide tube 7 of the
  MSRE instrument penetration (p. 6; the chamber's position in the core
  region is not given). The signal is amplified, sampled at 60 samples/s
  for 30 min (108,000 values), and reduced off line by an FFT program
  (Secs. 2.1-2.2, pp. 6-8; Fig. 1, p. 7).
- Spectra: the amplifier band was cut to 0.013-35 cps to prevent
  aliasing. The analysis resolution is 0.117 cps, the 0-15 cps range is
  128 intervals, and the standard deviation of each interval is +-4 %
  for 30 min (p. 8). The NPSD is divided by the square of the dc chamber
  current, `NPSD/IDC^2`, "absolute units of fractional mean-square
  reactor power fluctuation per unit frequency interval" (pp. 8-9). The
  sidedness of the density is not stated (Conventions).
- Model assumptions (Sec. 3.2, pp. 10-14): continuity of mass,
  momentum, and energy for a fluid-gas system; "slug flow" hydraulics;
  linearized small fluctuations; ideal gas; gas density fluctuating
  only through pressure; constant salt density; gas velocity
  proportional to the fluid velocity "through a known 'slip ratio'
  relationship"; a
  one-dimensional, one-velocity diffusion equation with delayed
  neutrons; fluctuations in fluid velocity not affecting the precursor
  balance (pp. 10, 12). In the neutronic part the flux is separable in
  space and time, reactivity from temperature and void fluctuations
  enters through reactivity coefficients, and the spatial weight is set
  by a variational principle (p. 14).
- Loop: six regions, from the pump to the downcomer inlet (including
  the heat exchanger), the downcomer, the lower plenum, "a large number
  of identical parallel fuel channels", the upper plenum, and the
  region from the vessel to the pump (pp. 12-14; Fig. 3, p. 13). The
  total fuel-salt loop time is "about 25 sec", so the loop outside the
  core is not modeled in detail for the range of interest, about 0.1 to
  20 cps (p. 12). The channels are not distinguished hydraulically
  (footnote 11, p. 12).
- Interpretation (Sec. 3.3, p. 15): five candidate driving functions
  are listed, and the first three are eliminated by spectral shape (see
  Results).

## Key equations

Notation as in `docs/CONVENTIONS.md`; `omega = 2 pi f`.

- Linear system (Eq. (1), p. 9): `S_out(omega) = |G(i omega)|^2
  S_in(omega)`, with `G` the frequency response function. The text
  writes `G(j omega)`.
- Hydraulic model (Eq. (2), p. 12): `dX/dz = A(z, s) X(z, s)`, where
  `X` collects the velocity, void-fraction, and pressure fluctuations
  and `s` is the Laplace variable. Region transport kernels are
  `Lambda_j(s) = exp(int_0^{L_j} A_j(z, s) dz)` (Eq. (4), p. 14), applied
  region by region and coupled into the loop transport kernel
  `X_{o,1-6}(s) = Lambda_{1-6}(s) X_{i,1}(s)` (Eq. (5), p. 14). The
  boundary conditions close the loop and insert the driving function
  between regions 6 and 1 (p. 14). The matrix `A` is not written out.
  The report points to its Ref. 9 for the neutronic method (p. 14).
- Void-fraction calibration (Eqs. (6)-(7), p. 26): with
  `NPSDbar` the `NPSD/IDC^2` averaged over 0.5-2 cps, `gamma` the
  unavoidable detection background, `V` the circulating void in vol %,
  and `alpha` a proportionality constant,
  `NPSDbar - gamma = alpha V^2` and
  `delta V = [(NPSDbar - gamma)/alpha]^(1/2) - V0`, where `delta V =
  V - V0` is the change from a minimum condition `V0`. `gamma` is
  neglected, and `alpha` is fixed by assuming `V0` (not fitted).

## Parameters and data

| Quantity | Value | Locator |
| --- | --- | --- |
| Earlier circulating void estimate (Engel and Prince, ORNL-TM-1796, from transient 135Xe poisoning) | 0.1 to 0.15 vol % | Sec. 1, p. 4 |
| Earlier "bubble stripping efficiency" estimate (same source) | 50 to 100 % | Sec. 1, p. 4 |
| Reactivity effect of gas (same source) | -0.18 % dk/k per vol % | Sec. 1, p. 4 |
| Largest fuel volume displaced by gas, from inventory and zero-power balances | about 0.3 vol % | Sec. 4.3.4, p. 24 |
| Void fraction that KNET changes would need if due to voids alone | about 1.5 vol % | Sec. 4.3.4, p. 24 |
| Conclusion on the minimum void | "more nearly zero" than 0.1 vol % | Abstract, p. 1; Sec. 5, p. 28 |
| Void fractions of the calculated PSDs | 0.095 and 0.30 vol % | Fig. 4, p. 17 |
| Fit with `V0 = 0` | `NPSDbar = 4.34e-6 V^2` (`V` in vol %) | Fig. 10, p. 27 |
| Fit with `V0 = 0.1` vol % | `NPSDbar = 1.17e-6 V^2` | Fig. 10, p. 27 |
| Accuracy of `delta V` | about +-50 % (Engel, private communication) | p. 26, footnote 15 |
| Total fuel-salt loop time | about 25 s | Sec. 3.2, p. 12 |
| Frequency range of interest | about 0.1 to 20 cps | Sec. 3.2, p. 12 |
| Pump bowl level range of the 5 MW tests | 5.2 to 6.0 in. | Sec. 4.3.1, pp. 18-19 |
| Cover-gas pressure | 3, 5, 9 psig (normal 5 psig) | Secs. 4.3.1-4.3.2, pp. 19-21 |
| Average fuel outlet temperature | 1180, 1210, 1225 F (normal 1210 F) | Secs. 4.3.1-4.3.3, pp. 19-22 |
| Pressure fluctuation that could produce the observed noise | 0.01 to 0.05 psi | Sec. 3.3, p. 15 |
| Reproducibility of the measurement | +-5 % (day to day); +-1 % statistical for `NPSDbar` | Sec. 4.1, p. 16 |
| Pressure sensor position | a helium supply line, about 15 ft from the pump bowl | Sec. 4.1, p. 16; Sec. 6, p. 28 |

No bubble diameter, number density, gas injection rate, bubble
velocity, slip-ratio value, or salt property appears in the report.

## Results

1. Typical spectrum (Fig. 2, p. 11; 7.3 MW, `KNET = -0.070 % dk/k`,
   fuel tank level 56 %, 1210 F, 5 psig): `NPSD/IDC^2` falls from about
   2e-8 at the lowest bin to a shoulder near 1 cps of about 5e-9
   (reading off the plot, not of record), then a smaller hump at 4-5 cps
   and a flat tail of about 5e-11 to 15 cps. The report calls this the
   "1-cps peak" (p. 16).
2. Driving functions (Sec. 3.3, p. 15): the salt temperature at the core
   entrance, the void fraction induced by salt velocity fluctuations at the
   pump,
   and
   the void fraction induced by fluctuations "in the mass flow rate of
   gas entering the salt at the pump bowl" were eliminated. For a white
   driving function the calculated PSD falls about three decades from
   0.2 to 1 cps against about one decade measured, so the driving
   spectrum would have to rise with frequency, which the authors call
   physically unreasonable. Control-rod vibration and pressure
   fluctuation of the voids could not be eliminated analytically
   (p. 15); regulating-rod position changed the NPSD by only about 2 %
   (Sec. 4.2, p. 18), which excludes rod vibration as a significant
   source in 0.1-15 cps.
3. Calculated PSD with a white pressure driving function (Fig. 4,
   p. 17): the shape differs from the measured one, with a first peak
   below 0.2 cps and a sharp fall above about 5 cps. Below 4 cps its
   magnitude is proportional to the square of the steady void
   fraction (p. 15). The authors keep pressure as the probable driver
   because the required 0.01-0.05 psi is not unreasonable and the model
   is "not expected to have sufficient detail" for the exact frequency
   dependence (p. 15).
4. Dependence on operating conditions at 5 MW (Secs. 4.3.1-4.3.4,
   pp. 18-19; Figs. 5-9, pp. 20-25): the `NPSDbar` rises as the pump
   bowl level falls (more helium apparently introduced below some level),
   most at 1180 F; it did not change with pressure at 1225 F but rose
   with pressure at 1210 F and markedly at 1180 F (3-9 psig); and it
   rose by a factor of almost 50 on going from 1225 to 1180 F at 9 psig,
   and by 15 at 5 psig (p. 19). `NPSDbar` rose monotonically as
   the residual reactivity `KNET` became more negative, from 0 to about
   -0.25 % dk/k, in 0.5-2 cps (Fig. 9, p. 25), but the
   authors attribute the `KNET` change mostly to more 135Xe poisoning with
   more gas, not to the void reactivity (p. 24). That contradicts the
   earlier belief that more bubbles strip more xenon (p. 24). The
   report does not explain why the void depends on level, pressure, and
   temperature (p. 26).
5. Void-fraction inference (Eqs. (6)-(7); Fig. 10, p. 27): with six
   estimates of `delta V` accurate to about +-50 %, the data are
   consistent with `NPSDbar` varying as `V^2`, and with `V0` near 0
   rather than 0.1 vol % (p. 26). The authors cannot quantify the
   absolute void fraction without a pressure signal near the core
   (Sec. 6, pp. 28-29).
6. Next steps (pp. 28-29): cross-correlate the neutron noise with a
   pressure transducer in the primary loop (not feasible late in the
   MSRE's life); a deterministic sawtooth pressure test, "performed
   already" in a preliminary version, is the subject of ORNL-TM-2318
   (see [robinson-fry-1969-ornltm2318](robinson-fry-1969-ornltm2318.md)).

None of these curves can be reproduced by msrnoise yet. A reproduction
would need the six-region hydraulic matrix `A(z, s)`, which the report
does not print, the slip ratio, and the MSRE geometry. An msrnoise
estimate with stated stand-ins for these (not a reproduction) is in
[VOID_NOISE.md](../../VOID_NOISE.md), "Level c (phase RC)".

## Conventions

- Fourier and Laplace: the model uses the Laplace parameter `s`
  (Eqs. (2)-(5)) and the frequency response `G(j omega)` (Eq. (1)), the
  engineering convention of `exp(+i omega t)`. The report prints no
  transform of a measured signal.
- Spectral density: "mean-squared noise per unit frequency" in
  cycles/s, plotted as histograms from 0 to 15 cps (pp. 6, 9). It is per
  cps (Hz), but whether it is one- or two-sided is not stated, so a
  factor of 2 stays open. A comparison in `msrnoise.spectra` terms must
  declare `per='Hz'` and choose `sides`.
- Normalization: `NPSD/IDC^2`, with `IDC` the dc chamber current
  (pp. 8-9); the current fluctuation is proportional to the fractional
  flux fluctuation. A fractional relative amplitude, not an absolute
  count rate.
- Reactivity: `KNET` in "% dk/k" (Fig. 2 and Fig. 9 axes) is the
  residual of the reactivity balance at power with the reactor critical,
  found by balancing the calculated reactivity against a calibrated
  control rod (p. 19). A more negative `KNET` means the core holds more
  negative reactivity than calculated, which the authors ascribe to more
  135Xe poison (p. 24). The report states no sign convention for
  subcriticality.
  The void coefficient is negative, -0.18 % dk/k per vol % (p. 4).

## Relevance to msrnoise

Card TASK-20261025-07 (void and bubble generators) lists these reports
among the sources for V1 and V4, and OQ-2 let P1's documents quote their
void fractions with locators. The card's assumptions, checked against
this report:

| The planner's card assumes | This report |
| --- | --- |
| A discrete Poisson stream of bubbles, with a rate and size classes (V1, V3) | Not modeled. The void is a continuum fraction in a slug-flow model (p. 10). No bubble size, count, or rate is given anywhere. |
| Gas injection fluctuating as a source of noise (V4) | Considered as a driving function ("mass flow rate of gas entering the salt at the pump bowl") and eliminated by spectral shape within the authors' model (p. 15). Not measured. |
| A stripping efficiency `eta` per pass, with a recirculating bubble (V4) | Only "bubble stripping efficiency ... between 50 and 100 %", quoted from Engel and Prince (p. 4); its definition (per pass, of gas or of xenon) is not given here. The report finds the earlier view that gas strips xenon is not supported (p. 24). |
| Peaks at `n/T_c` from recirculation (V4) | Not tested here. The loop time is about 25 s (p. 12), a line spacing of 0.04 Hz (our arithmetic), finer than the 0.117 cps analysis bins (p. 8), so such lines could not be resolved in Fig. 2 (p. 11). The sister report finds that its one-dimensional plug-flow model has humps (near 0.04 cps at zero power, 0.05 cps and above in the pressure response) that the data do not (ORNL-TM-2318, pp. 17, 39). |
| Noise PSD from a Poisson shot process grows with the void fraction `alpha` | NPSD in 0.5-2 cps varies as `V^2` (p. 26), as for a pressure-driven volume change. A Poisson stream of bubbles of volume `v_b` at rate `nu` has a PSD proportional to `nu v_b^2`, i.e., to `alpha v_b`: proportional to `alpha` at a fixed bubble size, but to `alpha^2` if the void grows through the bubble volume at a fixed rate (inference, our arithmetic, labeled). The `V^2` law therefore does not by itself rule out a bubble stream. The report does not say how the void changed between conditions (p. 26) and does not discuss a shot-noise reading; what it does rule out, within its model, is a white fluctuation of the gas injection rate, by spectral shape (p. 15). |
| A slip law between salt and gas (V2) | The gas velocity is proportional to the fluid velocity "through a known 'slip ratio' relationship" (p. 10); no value. |

What the report does support for regime V1-V4 work: the magnitude of
the circulating void (0.02 to 0.3 vol %, with "2 to 3 %" at an earlier
test quoted in ORNL-TM-2318, p. 21),
the sign and size of the void reactivity coefficient, the 25 s loop, the
fact that the void depends on pump bowl level, cover-gas pressure, and
temperature (Figs. 5-7, pp. 20-22), and a band of interest of 0.1-20
cps. The spectrum is an observation of a coupled hydraulic-neutronic
response, which a Poisson-bubble generator alone does not reproduce; a
generator would need a pressure or flow response and loop mixing before
it could be compared (inference).

## Cautions

- The contents page (p. 3) is out of step with the body from Sec. 2.2:
  it gives Sec. 2.2 on p. 7 (body: p. 8), Sec. 3 on p. 8 (p. 9), Sec. 3.2
  on p. 9 (p. 10), Sec. 3.3 on p. 12 (p. 15), Sec. 4 on p. 13 (p. 16),
  Sec. 4.2 on p. 14 (p. 18), Sec. 4.4 on p. 16 (p. 24), and
  Secs. 5-6 on p. 18 (p. 28). Cite body page numbers. Page 30 is blank.
- The text of Sec. 3.2 (p. 14) refers to "Eq. 1" for the solution of the
  matrix equation, which is Eq. (2) (p. 12).
- The reproducibility is stated as +-5 % (p. 16), +-4 % per spectral bin
  (p. 8), and +-1 % for the 0.5-2 cps average (p. 16); a change in the
  reading is "enhanced" by averaging (p. 16).
- The 50x and 15x factors (p. 19) are `NPSDbar` ratios at fixed
  pressure; level, pressure, and temperature were not varied one at a
  time (p. 18).
- Fig. 10's abscissa is `NPSDbar/3.7e-6` (p. 27) and its fit constants
  are in `NPSDbar` units; the two coefficients differ by a factor of
  3.7 (4.34e-6 against 1.17e-6) because of the assumed `V0`, which the
  authors fix and do not fit (p. 26). Check: the highest `V0 = 0` datum of
  Fig. 10 is at about 0.176 vol %
  and an abscissa of 0.045, i.e., `NPSDbar` of about 0.045 x 3.7e-6 =
  1.7e-7, and `4.34e-6 x (0.176)^2` is 1.3e-7 (reading off the plot;
  writer's check, not of record).
- The report says its measurements are "of a preliminary nature" and
  "subject to revision" (cover notice).
- The earlier 0.1-0.15 vol % and 50-100 % estimates are the sources'
  (ORNL-TM-1796), not results of this report; its own result is a
  relative scale. ORNL-TM-2318 (Feb. 1969) later gives 0.023-0.045 vol %
  at one condition (Sec. 6, p. 42 of that report).

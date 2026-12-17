---
key: williams-1974-book
citation: M. M. R. Williams, Random Processes in Nuclear Reactors, Pergamon Press, Oxford (1974), first edition, xiii + 243 pp., ISBN 0-08-017920-7
kind: book
file: lit:noise/Random Processes in Nuclear Reactors.pdf
pages: 248
relevance: medium
topics: [zero-power-noise, power-reactor-noise, green-function, point-kinetics, transfer-function, spectra, detectors, subcriticality, feynman-rossi, delayed-neutrons, experiments, numerics]
msrnoise: [spectra, noise_sim, analytical, literature, perturbations, CONVENTIONS, NOISE_OUTPUT]
---
## Scope

A monograph in nine chapters and one appendix. It grew out of a 1973
lecture course in Sao Paulo (preface, p. xiii). Chapters 1-4 treat
zero-power noise by probability balance: master equations, generating
functions, the Feynman (variance-to-mean) and Rossi-alpha methods, and
weak-source start-up. Chapter 5 introduces the Langevin and Fokker-Planck
methods. Chapters 6-8 treat power-reactor noise: point-model feedback
loops, spatial noise with Green's functions and modal expansions, and
heterogeneous source-sink (Feinberg-Galanin) models with boiling and
vibration. Chapter 9 covers the mechanical and thermal noise sources
themselves: rod vibration, fatigue, random heat conduction and bubbles.
The appendix explains noise-equivalent sources and the Schottky formula.

- Locators are printed page numbers. PDF page = printed page + 6 for
  pp. 1-239; the preface (pp. xi-xiii) is PDF pp. 4-6; the index
  (pp. 241-243) is PDF pp. 246-248.
- BENCHMARKS does not record this source (sections 2 and 5).
  `docs/BLUEPRINT.md` section 7 lists it as an added reference.

## Model and assumptions

- **Zero power** (Chapters 2-4, 7). One-speed point model, sometimes
  space- and energy-dependent (Chapter 7). Neutrons are a branching
  population with an immigration (source) term. Fission, capture and
  detection are independent Markov events with constant rates per
  neutron (pp. 19, 22-23). Detection is a capture by the counter.
- **Power reactor** (Chapters 5-8). The Langevin method: the
  deterministic kinetics and feedback equations, linearized about a
  steady state and driven by prescribed random sources or random
  parameters. Branching noise is either neglected or added as a white
  noise-equivalent source (Appendix). Closures of the type
  `<Delta n> ~ 0` are used for parametric noise (pp. 69-70).
- **Ergodicity** is assumed throughout (p. 31).
- **Geometry.** Point model; infinite homogeneous media; bare
  homogeneous reactors expanded in Helmholtz modes vanishing on the
  extrapolated boundary (p. 124); infinite plane lattices of plates or
  rods (Chapter 8).
- **Precursors.** Six or one delayed family. The book often keeps only
  one family, or drops delayed neutrons for frequencies well above the
  decay constants (pp. 66, 124-125).

## Notation used below

Restated in msrnoise notation where one exists (`docs/CONVENTIONS.md`):

```
lam_f = v sigma_f, lam_c = v sigma_c, lam_a = lam_f + lam_c
        per-neutron fission, capture, absorption rates (book: lambda_f = 1/tau_f, p. 19)
eps     detection efficiency, detections per fission; lam_d = eps lam_f (p. 23)
nu1 = <nu>,  nu2 = <nu (nu - 1)>,  D_nu = nu2 / nu1^2  (Diven factor, pp. 21, 27-28)
Lambda  generation time; Lambda = 1/(nu1 lam_f) (p. 21), Lambda = l/k_eff (3.9)
rho     reactivity (k_eff - 1)/k_eff, negative when subcritical, unless flagged
alpha   = (beta - rho)/Lambda, the prompt decay constant (3.19), (3.53)
lam     precursor decay constant (book: lambda, lambda_i)
N, C, Z neutron number (or density), precursors, counts in a gate of length t
S       source rate (n/s)
s = i omega  (the book's Laplace variable is p or s)
f(x)    = 1 - (1 - exp(-x))/x   (the Feynman gate function)
Phi_W   the book's spectral density as defined by (3.42)
S(f)    the msrnoise one-sided per-Hz density
```

## Chapters

### Chapter 1. Historical survey (pp. 1-14)

Scope: history of stochastic methods (Boltzmann, Einstein, Langevin,
Campbell), the neutron Boltzmann equation derived from a two-gas
mixture, and a classification of reactor noise.

- The neutron transport equation follows from the coupled Boltzmann
  equations once neutron-neutron collisions are dropped (neutrons are
  rare against nuclei) and molecular chaos is assumed for scattering
  ((1.7)-(1.12), pp. 7-8). Fission with precursors is (1.16)-(1.18),
  p. 8.
- Molecular-chaos correlations are of nuclear size and collision-time
  scale. Neutron noise arises instead from the source, fission and
  absorption, on millisecond scales and over a migration length (p. 9).
- Two classes: zero-energy systems, where the branching process and
  the randomness of the number emitted per fission, of the times between
  events and of the event type dominate (pp. 10-11); and power reactors,
  driven by mechanical, thermal and hydraulic perturbations (pp. 11-12).

Conventions: none specific.

### Chapter 2. Introductory mathematical treatment (pp. 15-25)

Scope: probability-balance (master) equations for the Poisson process,
a birth-death process and the point neutron population, with generating
functions and moment equations.

```
Poisson counter: P(n, t) = (lam t)^n exp(-lam t)/n!,  mean = variance = lam t   (2.5)-(2.7), pp. 15-16
dead time a: mean = lam t exp(-a lam), variance = mean                          (2.10)-(2.14), p. 17
birth-death (rates lb, mu): mean n0 exp((lb - mu) t); lb = mu: variance 2 n0 lb t  (2.18)-(2.20), p. 18
extinction: P(0, inf) = 1 (lb <= mu), (mu/lb)^n0 (lb > mu)                      (2.21)-(2.23), p. 19
dF/dt = (x - 1) S F + [lam_c (1 - x) + lam_f (f(x) - x)] dF/dx                   (2.27), p. 20
  F(x, t) = sum_N x^N P(N, t),  f(x) = sum_n x^n p(n)                            (2.25)-(2.26)
dN/dt = (nu1 lam_f - lam_a) N + S                                               (2.31), p. 21
mu_NN = <N^2> - <N>^2 - <N>  (modified variance)                                (2.33)
N(inf) = S Lambda/(-rho)                                                        (2.38)
var(N)/N = 1 + nu2/(2 nu1 (-rho))                                               (2.40), restated
```

- (2.40) as printed is `1 + nu2 lam_f Lambda/(2 rho_W)` with
  `rho_W/Lambda = -nu1 lam_f + lam_a` (p. 21), so the book's `rho_W` is
  positive when subcritical: `rho_W = -rho`. The restatement uses
  `lam_f Lambda = 1/nu1`.
- Without fission the population is Poisson (2.41); Bell's (1963)
  gamma-type distribution covers the fissile case (2.42), p. 22.
- Delayed neutrons and a counter enter through
  `P(N, C_1..C_J, Z, t)` and its generating function (2.43)-(2.47),
  pp. 22-23. The first moments give point kinetics, with
  `k (1 - beta) = nu_0 lam_f/(lam_f + lam_c + eps lam_f)` (2.50)-(2.52),
  `dC_i/dt = (beta_i k/l) N - lam_i C_i` (2.56) and `dZ/dt = eps lam_f N`
  (2.57), p. 24. The second moments, with six families, are 44 coupled
  first-order equations (p. 25).

Conventions: `rho` positive-subcritical in (2.36)-(2.40); the book
writes averages such as `nu2` as overbars.

### Chapter 3. Applications of the general theory (pp. 26-49)

Scope: the zero-power measurement methods: Feynman variance-to-mean,
auto-correlation, power spectral density, Rossi-alpha, polarity
correlation and zero crossings, with space, energy and detector
corrections and the divergence at criticality.

Feynman (pp. 26-29):

```
Var(t) = (<Z^2> - <Z>^2)/<Z> = 1 + mu_ZZ/<Z> = 1 + sum_{i=1}^{J+1} Y_i f(alpha_i t)   (3.5)-(3.6), pp. 26-27
1/G(p) = p (Lambda + sum_i beta_i/(lam_i + p)) - rho,  G(p) = sum_i A_i/(p + alpha_i)  (3.12), p. 27
Y_i alpha_i = 2 eps D_nu A_i G(alpha_i)                                         (3.10)
1/alpha_1 << t << 1/alpha_2:  Var = 1 + Y_1,  Y_1 = eps D_nu/(beta - rho)^2      (3.15)-(3.17), p. 28
|alpha_2| t << 1:  Var(t) = 1 + Y_1 f(alpha_1 t),  alpha_1 = (beta - rho)/Lambda   (3.18)-(3.19), pp. 28-29
```

The `-alpha_i` are the roots of the inhour equation (3.8); `alpha_1` is
the prompt decay constant and `alpha_{J+1} -> 0` at criticality, where
`Y_{J+1}` diverges (pp. 27-28). Bennett's adjacent-gate variant (3.20),
p. 29, avoids the divergence.

Correlation and PSD (pp. 30-37):

```
phi_NN(tau) = lim (1/2T) int_{-T}^{T} N(t) N(t + tau) dt                (3.21), p. 30
phi_NX(tau) = lim (1/2T) int_{-T}^{T} N(t) X(t + tau) dt                (3.22)
phi(tau) = (1/2) d^2 sigma^2(tau)/d tau^2,  sigma^2(t) = <Z^2> - <Z>^2  (3.25), p. 31 (Pluta 1962)
phi(tau) = eps lam_f N [delta(tau) + eps D_nu sum_i A_i G(alpha_i) exp(-alpha_i |tau|)]   (3.29)
  prompt only: eps lam_f N [delta(tau) + eps D_nu exp(-alpha tau)/(2 Lambda (beta - rho))]  (3.31), p. 32
Phi_W(omega) = int_{-inf}^{inf} exp(-i omega tau) phi(tau) d tau          (3.42), p. 34
Phi_W(omega) = eps lam_f N [1 + sum_i Y_i alpha_i^2/(alpha_i^2 + omega^2)]   (3.46), p. 35
near alpha_1:  Phi_W ~ A + B/(alpha_1^2 + omega^2)                         (3.49), p. 36
measured:  Phi_CC = |R(omega)|^2 Phi_NN  (R the detector impulse response)  (3.50)
```

- (3.25)-(3.31) are covariances of the detection-rate process, though
  written `phi_NN`. The `delta` term is the uncorrelated (Poisson)
  detection noise (p. 31).
- Dragt's argument (3.36)-(3.40), pp. 32-33: with a finite record `T`
  and the mean removed, the critical pole contributes `A^2 T/6` instead
  of diverging, small against the prompt term in practice.
- The real part of a cross-PSD is called the PSD or gain, and
  `theta = atan(Im/Re)` the phase lag (3.47)-(3.48), p. 35.
- `alpha_1` follows from the half-power point of `Phi - A` (p. 36).

Rossi-alpha (pp. 37-41):

```
p_c(tau) dt1 dt2 = [A + B exp(-alpha tau)] dt1 dt2,  tau = t2 - t1           (3.51), p. 37
A = mean count rate,  B = eps nu2 lam_f^2/(2 alpha),  alpha = (beta - rho)/Lambda   (3.52)-(3.53)
integrated over the gate:  Var(t) = 1 + (eps nu2 lam_f^2/alpha^2) f(alpha t)  (3.58a), p. 39
```

`B` restates the printed `eps nu2/(2 alpha tau_f^2)` with
`tau_f = 1/lam_f`. (3.58a) equals (3.18), since
`Y_1 = eps nu2 lam_f^2/alpha^2` when `Lambda = 1/(nu1 lam_f)` (writer's
check). The method needs `k_eff,p < 1` (p. 37). The multichannel analyser
and the plot `log(p_c - A) = const - alpha tau` are (3.59), p. 40.

Other methods and corrections (pp. 41-49):

- Polarity correlation: for a Gaussian process the normalized
  correlation is `sin((pi/2) Pol(tau))` (3.64), p. 42. On Dragt's data
  it was only about 1.5 times less accurate than a full correlation
  (pp. 42-43, Fig. 3.11).
- Zero crossings and peaks per unit time (3.65)-(3.71), pp. 44-45; the
  crossing rate is `(1/pi) (-phi''(0)/phi(0))^(1/2)` (3.69) with the
  one-sided ratio `int_0^inf omega^2 Phi d omega / int_0^inf Phi d omega`
  (3.71).
- The point model is the case of an infinite detector in an infinite
  medium. For a point detector the PSD keeps its form with
  `alpha_1 ~ (beta - rho)/Lambda_eff`, `Lambda_eff = Lambda/P(B^2)`,
  `P(B^2)` the fast non-leakage probability (3.73), p. 46.
- Spatial correlation falls off over a neutron-wave length, about a
  migration length at low frequency and shorter at high frequency, so
  separation acts as a low-pass filter. In a finite core the point model
  holds while the fundamental mode dominates (low frequency); otherwise
  the cross-PSD is complex, with a phase growing with frequency
  (p. 46).
- Detector shape changes the functional form (pp. 46-47):

  ```
  infinite detector   A + B/(alpha^2 + omega^2)                                       (3.74)
  point detector      A' + B'/(alpha + (alpha^2 + omega^2)^(1/2))^(1/2)               (3.75)
  plate detector      A'' + B''/[(omega^2 + alpha^2)^(1/2) (alpha + (alpha^2 + omega^2)^(1/2))^(1/2)]   (3.76)
  long thin cylinder  A''' + B''' (1/omega) atan(omega/alpha)                         (3.77)
  ```

  Flux depression by the detector (Galanin constant) modifies the plate
  form (3.78)-(3.79), p. 47; a strongly absorbing detector biases
  Rossi-alpha (Szatmary 1965, p. 48).
- Homogenized plate lattices are valid only for plate spacing
  `a << L(omega)`, `L(omega) = L [2/(1 + (omega^2 l^2 + 1)^(1/2))]^(1/2)`
  (3.80), p. 48.
- The divergence at criticality is discussed in section 3.13,
  pp. 48-49.

Conventions: `rho` standard (3.9); `Phi_W` two-sided, with the transform
pair of (3.42)/(7.88) (see Conventions below); `eps` per fission.

### Chapter 4. Practical applications of the probability distribution (pp. 50-62)

Scope: weak-source start-up (the probability that the power stays low
while reactivity rises) and extinction (runaway) probability.

- GODIVA bursts a few cents above prompt critical, without an
  artificial source, peak at different times (about 3 s on average)
  (Fig. 4.1, p. 51). Table 4.1 (p. 52) gives 22 identical step
  insertions; numbers under Parameters.
- One delayed family, zero prompt generation time, solution by
  characteristics (Smith 1967) and steepest descents (Hurwitz 1963),
  (4.1)-(4.23), pp. 53-56. The probability that a prompt chain leaves no
  precursor is about `1 - (2 beta nu_0/nu2)^(1/2)` (4.13)-(4.14), p. 55.
- McMillan's start-up chart (Fig. 4.2, p. 58) plots `m/m1` against
  `-log10 Q` for a ramp `R/lam` = 0.01 $ and several `S/lam`. `Q`
  (4.20) is the probability that the precursor population stays below
  the just-safe level `m1`, and `m` its mean (4.24), pp. 56-57
  (example values under Parameters).
- Extinction in one-speed transport with Bell's generating-function
  equation (4.25)-(4.33), pp. 59-60. Slightly supercritical,
  `nu_sigma_f = (nu_sigma_f)_0 (1 + delta)`:

  ```
  runaway probability 1 - tau(r) = (2 nu1 delta/nu2) phi(r) int phi^2 / int phi^3   (4.41), p. 61
  ```

  The runaway probability is proportional to the flux (importance).

Conventions: Cautions note the definition of `beta` in (4.1).

### Chapter 5. The Langevin technique (pp. 63-85)

Scope: Langevin equations (Brownian motion, random source, random
reactivity), the Fokker-Planck equation, extinction by Fokker-Planck,
and artificial random-noise generators.

Random source, one delayed family (pp. 66-69). The book writes the
source with `rho_W = -rho` (positive subcritical):

```
dn/dt = -((beta - rho)/Lambda) n + lam c + q(t),  dc/dt = (beta/Lambda) n - lam c   (5.31)-(5.32), p. 66
n(t) = int_0^inf G(t0) q(t - t0) dt0,  G(t) = sum_{k != j} (w_k + lam)/(w_k - w_j) exp(w_k t)  (5.33)-(5.34), p. 67
w_1, w_2 roots of  p^2 + ((beta - rho)/Lambda + lam) p - lam rho/Lambda = 0         (5.35)
Phi_nn(omega) = Phi_qq(omega) |G(i omega)|^2
             = Phi_qq (lam^2 + omega^2)/((omega^2 + w_1^2)(omega^2 + w_2^2))        (5.40)-(5.41)
small |rho|:  w_1 ~ -(beta - rho)/Lambda = -alpha,  w_2 ~ lam rho/(beta - rho)      (5.43)-(5.44), p. 68
phi_nq(tau) = <n(t + tau) q(t)> = int_0^inf G(t0) phi_qq(tau - t0) dt0              (5.46)-(5.48)
white source phi_qq = sigma^2 delta(tau):  phi_nq(tau) = sigma^2 G(tau)            (5.49)-(5.50)
```

`G(i omega)` is the Laplace transform at `p = i omega` (p. 67), so the
transfer function is msrnoise's at `s = i omega`. The cross-correlation
with a white source measures the Green's function directly (p. 69).

Random reactivity (pp. 69-70): `rho(t) = <rho> + Delta(t)`. After the
closure `<Delta n> ~ 0`, the reactivity noise acts as the source
`Delta(t) <N>/Lambda`, so `phi_qq -> (<N>^2/Lambda^2) phi_DeltaDelta`
(5.57)-(5.60). Experiments usually use a randomly driven absorber
(p. 70).

Fokker-Planck (pp. 70-81):

- Kramers-Moyal expansion of the Chapman-Kolmogorov equation to
  second order (5.61)-(5.71); the drift is ambiguous between continuous
  and jump white noise, the diffusion coefficient is not (5.84)-(5.96),
  pp. 73-74.
- Point kinetics with white parametric and source noise (5.97)-(5.111),
  pp. 74-75 (standard `rho`). Exact correlation (5.112)-(5.116) (Williams
  1969); the closure of section 5.5 is valid when
  `dt <(d rho)^2>/(2 beta Lambda) << 1` (5.121), p. 76.
- Source noise only: Gaussian, `<N> = Lambda S0/(-rho0)`, variance
  `sigma_22^2 Lambda/(-2 rho0)` (5.122)-(5.123), p. 77. Parametric noise
  only: log-normal, and a zero-mean white reactivity noise raises the
  mean like the positive reactivity `sigma_11^2/Lambda`,
  `<N> = N0 exp((rho0 + sigma_11^2/Lambda) t/Lambda)` (5.124)-(5.125),
  p. 77. Colored noise is embedded as a Markov system through a filter
  (5.135)-(5.142), pp. 79-80.
- Extinction by Fokker-Planck (5.143)-(5.149); for neutrons without
  delayed families (Dalfes 1963):

  ```
  drift m = (nu1 lam_f - lam_a) n + S,  diffusion sigma = (lam_f nu2 - nu1 lam_f + lam_a) n + S   (5.151)-(5.153), p. 81
  P_0(inf) = exp(-2 n0 rho/(nu2/nu1 - rho)),  rho = (k_inf - 1)/k_inf,  k_inf = nu1 lam_f/lam_a   (5.154)
  ```

  The diffusion coefficient is `lam_f <(nu - 1)^2> n + lam_c n + S`
  (writer's check).

Artificial noise (pp. 82-85): pseudo-random pulse trains with a
triangular correlation (5.155)-(5.157). The Smith-Williams (1972)
Gaussian generator synthesizes `X(t) = sum_k [a_k cos(k w0 t) +
b_k sin(k w0 t)]` with independent Gaussian `a_k`, `b_k` of variance
`sigma_k^2 = G(k f_min)/theta`, period `theta = 2 pi/w0`, where `G(f)`
is the target PSD normalized by `int_{f_min}^{f_max} G(f) df = 1`
(5.158)-(5.163), p. 83. Tested against analytical PSDs in Figs. 5.2-5.3
(p. 84) and used in section 7.14.

Conventions: `rho` positive-subcritical in 5.4-5.5, standard from 5.7;
the generator's `G(f)` is one-sided per Hz.

### Chapter 6. Point model power reactor noise (pp. 86-112)

Scope: power-reactor noise sources and their frequency ranges,
probability-balance attempts with temperature, and Langevin point models
with feedback: a gas-cooled reactor, multiple random inputs, control-rod
vibration with inlet-temperature noise, coolant-velocity noise, BWR
wave packets, and other applications.

- Section 6.1 lists the sources and frequency ranges (pp. 86-87); see
  Parameters. It names fuel non-uniformity in molten-fuel reactors
  (item 7), and the MSRE correlation between gas pressure fluctuations
  and flux noise, attributed to entrained gas bubbles vibrating in the
  fuel (Robinson 1970; Saxe 1967).
- Harris (1958) adds temperature to the probability balance; the
  closure term is about `1e-3` and negligible for the mean (6.1)-(6.12),
  pp. 88-89.
- Greef (1971), Berkeley gas-cooled graphite reactor: linearized fuel,
  moderator and coolant heat balances with neutron kinetics, written as
  `(I d/dt + B) dA = dF` (6.34)-(6.37), p. 93. The output CSD is a
  transfer matrix times the input CSD times its Hermitian transpose,
  (6.49), p. 94; the matrix form (6.50) is its conjugate (Cautions). The
  inputs are white, uncorrelated, Schottky-type turbulence sources
  (p. 94). One-group zero-power transfer function:

  ```
  G0(s) = [s - rho/Lambda + (beta/Lambda) s/(s + lam)]^(-1)     (6.53), p. 95
  ```

  (this `G0` is `Lambda` times the `G` of (3.12)). Table 6.1 compares
  fitted and expected time constants and feedback coefficients (p. 96).
- Seifritz (1970), multiple random inputs (pp. 97-99):

  ```
  rho_tot(t) = sum_l rho_l(t) + sum_m int_0^inf g_m(tau) [N(t - tau) - <N>] d tau   (6.62), p. 97
  n(s) = G0 [Lambda S(s) + <N> sum_l rho_l(s)]/(1 - <N> G0 sum_m g_m(s))           (6.63), p. 98
  1/G0(s) = s (Lambda + sum_i beta_i/(s + lam_i))   (critical)                     (6.64)
  Phi_nn = |H|^2 {<N>^2 [sum_l |rho_l|^2 + sum_{i != k} rho_i conj(rho_k)] + Lambda^2 |S|^2},
    H = G0/(1 - <N> G0 sum_m g_m)                                                  (6.69)-(6.70)
  white fission noise:  Phi_S = |S|^2 ~ (nu2/nu1) <N>/Lambda                       (6.73), p. 99
  Phi_n,rho = n(i omega) conj(rho(i omega)) = H <N> (Phi_rho + cross terms)          (6.74)-(6.75)
  ```

  The signal synthesis is `a(t) = (1/2 pi) int exp(i omega t) a(i omega)
  d omega` (6.66)-(6.67), the msrnoise sign.
- Kosaly and Williams (1971), Oak Ridge Research Reactor (pp. 99-103):
  inlet-temperature noise plus a clamped-rod vibration spectrum

  ```
  Phi_v(omega) = A(f)/((f^2 - f0^2)^2 + eta0^2 f0^4),  omega = 2 pi f   (6.85), p. 101
  ```

  approximated by two Lorentzians of center `F0` and width `W`
  (6.86)-(6.88). The fitted vibration frequency and amplitude rise with
  flow (Table 6.2, p. 102); the resonance vanished when the faulty
  bearing was replaced (p. 103).
- Kosaly and Mesko (1972): the inlet-temperature PSD has sinks at
  `omega_n = 2 pi n/tau`, `tau` the core transit time; these are sinks,
  not the resonances Boardman (1964) predicted (p. 103).
- Seifritz, coolant-velocity noise (6.89)-(6.104), pp. 103-106. Fuel and
  coolant heat balances, transit time `tau0 = H/V0`, the Dittus-Boelter
  correlation `Nu = 0.023 Re^0.8 Pr^0.4` (6.95) so that
  `k/K0 ~ 0.8 v/V0` (6.96). The neutron PSD (6.103), p. 105, has three
  terms: detector shot noise, branching noise (`D_nu`), and the
  transit-time feedback term driven by `|v(i omega)/V0|^2`. Above
  `1/tau` the reactor behaves as at zero power; at low frequency the
  driving reactivity is white (p. 106).
- BWR: oscillatory wave packets (BORAX, Figs. 6.8-6.9, p. 107); Akcasu's
  parametric model gives mean and mean-square stability thresholds
  (6.106)-(6.109), pp. 108-109.
- Other uses: Saxton BWR (16 Hz), burn-up monitoring through
  `beta/Lambda`, and Kiguchi's isotope-separation cascade (6.110)-(6.111),
  pp. 110-111.

Conventions: standard `rho` (6.53), (6.60); figures mix Hz (Figs. 6.3,
6.6, 6.7) and rad/s (Figs. 6.4, 6.5). Fig. 6.5 gives the phase lag in
seconds.

### Chapter 7. The spatial variation of reactor noise (pp. 113-143)

Scope: space- and energy-dependent zero-power noise from the
Pal-Bell generating function, detector shape and finite-medium effects,
space-dependent Feynman and Rossi-alpha, energy correlations, a
Langevin plane-source problem, and the homogeneous power reactor in
modes.

- Pal-Bell stochastic Green's function and its adjoint equation
  (7.3)-(7.12), pp. 114-116; diffusion form with a slowing-down kernel
  (7.13)-(7.23), pp. 116-118.
- Count-rate covariance with a detector capture probability
  `eps(r)` per unit time (7.34)-(7.39), p. 120, and its PSD:

  ```
  Phi_12(omega) = int exp(-i omega tau) Gamma_c(r1, r2; tau) d tau         (7.43), p. 121
  Phi_12 = eps(r1) delta(r1 - r2) f(r1)
         + eps(r1) eps(r2) int dr0 nu2 v sigma_f(r0) f(r0) F(r0 -> r1; -i omega) F(r0 -> r2; i omega)   (7.44)
  F(r0 -> r; s) = int dr' K(r0 -> r'; s) G(r' -> r; s)                      (7.45)
  Gamma_c(tau) = (1/2 pi) int exp(i omega tau) Phi_12(omega) d omega        (7.88), p. 128
  ```

  `f` is the mean density, `K` the slowing-down kernel and `G` the
  thermal Green's function. Delayed neutrons replace `K` by
  `(1 - beta) K + sum_i beta_i lam_i/(s + lam_i) K_i` (7.46).
- Infinite medium, one speed, infinite detector (pp. 122-124):

  ```
  G(k; s) = 1/(D0 k^2 + s + v sigma_a - nu1 v sigma_f Theta(s)),
    Theta(s) = 1 - sum_i s beta_i/(s + lam_i)                               (7.62)-(7.63), as corrected
  Phi_inf = eps + eps^2 nu2 v sigma_f |Theta(i omega)|^2/|i omega + v sigma_a - nu1 v sigma_f Theta(i omega)|^2   (7.64), p. 124
  omega >> lam_i:  Phi_inf = eps + eps^2 nu2 v sigma_f/(omega^2 + omega0^2),
    omega0 = (1 - k_inf (1 - beta))/l,  l = 1/(v sigma_a)                  (7.65)
  ```

  Here `eps` stands for the book's Chapter 7 efficiency, a detector
  capture probability per unit time (p. 120), equal to `eps lam_f` in
  Chapter 3 terms ((7.94), p. 129). An infinite detector in an infinite
  medium reproduces the point model exactly (p. 124).
- Finite bare reactor in Helmholtz modes `Psi_mu`,
  `lap Psi_mu + B_mu^2 Psi_mu = 0` (7.66)-(7.68), p. 124:

  ```
  H_mu(s) ~ P(B_mu^2; 0)/(s + omega_mu)                                     (7.77), p. 125
  omega_mu = 1/l_mu - (k_inf/l_a)(1 - beta) P(B_mu^2; 0),
    l_mu = l_a/(1 + L^2 B_mu^2),  l_a = 1/(v sigma_a),  L^2 = D0 l_a        (7.71), (7.78), pp. 125-126
  Phi_V1V2 = ... + nu2 v sigma_f sum F_mumu' g_mumu' P P/(omega^2 + omega_mu omega_mu' + i omega (omega_mu - omega_mu'))   (7.79)
  dominant mode:  omega0 = (beta - rho)/Lambda_eff,  Lambda_eff = l0/k_eff,
    k_eff = k_inf P P_T,  P_T = 1/(1 + L^2 B0^2)                             (7.83), p. 126
  ```

  The frequency window is `1/l_s >> omega >> lam_max`, with
  `1/l_s ~ 1e5 /s` (slowing down) and `lam_max ~ 3 /s` (p. 125).
  Large systems need several modes (Natelson et al. 1966; Fig. 7.1).
- Space-dependent Feynman (7.88)-(7.94), pp. 128-129: the correlation is
  not symmetric in `tau` (7.89), and for a point detector in the
  dominant mode the point-model form survives with modified amplitude
  and `omega0 = (beta - rho)/Lambda_eff` (7.94).
- Space-dependent Rossi-alpha (7.95)-(7.107), pp. 129-131. Far below
  critical the point model fails (Ukai et al. 1965; Figs. 7.2-7.3).
- Energy correlations and slowing-down time (7.108)-(7.115),
  pp. 133-134.
- Langevin plane source in an infinite non-multiplying medium
  (pp. 135-137); `N` is a density and `D0` its diffusion coefficient
  (cm^2/s):

  ```
  dN/dt = D0 N'' - N/l + S(t) delta(x)                                     (7.116), p. 135
  G(x, t) = (4 pi D0 t)^(-1/2) exp(-x^2/(4 D0 t) - t/l)                    (7.122)
  |Phi_x1x2(omega)| = Phi_s exp(-alpha_w (x1 + x2))/(4 D0^2 (kappa^4 + (omega/D0)^2)^(1/2))   (7.128), p. 136
  alpha_w + i beta_w = (kappa^2 + i omega/D0)^(1/2),  kappa^2 = 1/(D0 l)     (7.129)-(7.130)
  white source R_s = (sigma_s^2/gamma) delta(tau):
    R_x1x2(0) = sigma_s^2/(2 pi D0 gamma) K0((2 (x1^2 + x2^2))^(1/2)/L),  L = (D0 l)^(1/2)   (7.131)-(7.132)
  ```

  `1/alpha_w` is the attenuation length and `2 pi/beta_w` the
  wavelength of the neutron wave (p. 136). The phase is in Conventions.
  The Smith-Williams generator reproduces (7.132) (Fig. 7.4, p. 137).
- Homogeneous power reactor (7.133)-(7.159), pp. 137-142: a modified
  one-group equation with precursors, fuel/coolant heat transfer with
  axial coolant advection (7.137), and feedback (7.139), linearized and
  expanded in Helmholtz modes, giving modal Langevin equations
  (7.151)-(7.157) and cross-correlations (7.158)-(7.159). Azimuthal and
  radial modes are illustrated in Figs. 7.6-7.7 (Hitchcock 1960),
  pp. 141-142.

Conventions: two-sided `Phi`, with `1/(2 pi)` on the inverse (7.88);
Laplace transforms at `s = i omega` (7.56). Cross-PSDs (7.44), (7.79)
and (7.126) conjugate the first detector's transfer function (see
Conventions).

### Chapter 8. Random phenomena in heterogeneous reactor systems (pp. 144-197)

Scope: random media (criticality and self-shielding), localized noise
sources by the Feinberg-Galanin source-sink method, heat transfer and
flow in a cell, rod vibration, boiling and void fraction, the source-sink
method at zero power, and vibrating or variable-strength absorbers.

- Random fuel density with a Markov correlation
  `R(r) = <eps^2> exp(-|r|/l)` makes the buckling complex:
  `B = B_r + i B_i`, `B_i = <eps^2> B0^2 l/4`, and the mean flux goes as
  `cos(B_r x) cosh(B_i x)` (8.11)-(8.14), p. 146. Random parametric
  disturbances change the mean (p. 146).
- Self-shielding in random two-phase media (boral, lumps) after Randall
  (1960) and Barrett-Thompson (1969), (8.15)-(8.58), pp. 147-157.
- Source-sink formalism: fuel elements as line sinks of Galanin
  constant `gamma_k` and fast sources `eta_k gamma_k K`, with delayed
  neutrons (8.59)-(8.61), p. 158. Randomness enters through positions,
  strengths and the moderator (p. 159).
- Cell heat transfer (8.62)-(8.80), pp. 160-164: Newton cooling with a
  heat-transfer coefficient `h` (8.63)-(8.64), the bulk mean
  temperature (8.65), the St, Re, Pr, Nu and Pe groups (8.67), p. 163,
  and coolant advection `A_c C_c rho_c (dT_c/dt + U dT_c/dz) = q_s`
  (8.69).
- Rod vibration: typical flow-induced frequencies 5-10 Hz (p. 165);
  Paidoussis's beam equation (8.81), p. 166.
- Boiling and void fraction (8.86)-(8.107), pp. 168-173; Akcasu's
  boiling channel (8.108)-(8.157), pp. 174-182. A void disturbance
  `d alpha` is carried at speed `U0` from the boiling boundary `L0`:

  ```
  d alpha(z, t) = (1/(U0 rho_v H_vl)) int_{L0}^{z} dz' dQ(z', t - (z - z')/U0)   (8.122)-(8.123), p. 178
  white dQ, F = 1:  Phi_alpha(z; omega) ~ (1/omega^2) [1 - cos(omega (z - L0)/U0)]  (8.130), p. 179
  sinks at f_n = n U0/(z - L0),  n = 1, 2, ...                                 (8.131)
  ```

  The space-time correlation is asymmetric in `tau` (8.129). The
  boiling-boundary motion gives sinks at `f_n = n/T0`, `T0 = L0/U0`
  (8.148)-(8.150), p. 181.
- MSRE (p. 183): Robinson's (1970) hydraulic model of entrained voids
  and pressure; Robinson and Fry (1970) drove pump-bowl pressure
  fluctuations and found substantial agreement with theory over
  0.025-0.125 Hz.
- Source-sink method at zero power (8.158)-(8.205), pp. 183-189: the
  plane-lattice cross-PSD between plates `m a` apart (8.185), its
  one-speed closed form (8.188)-(8.191), and the homogeneous limit
  `alpha = xi + i mu` (8.192)-(8.193), with
  `omega0 = (1/l*)(1 - k_inf (1 - beta))` (8.202). The homogeneous
  approximation needs
  `(a/(2^(1/2) L)) [(1 + omega^2 l^2)^(1/2) + 1]^(1/2) << 1` (8.205),
  p. 188: plate spacing much smaller than the neutron-wave attenuation
  length.
- Vibrating absorber plate in an infinite subcritical medium (Williams
  1970), (8.206)-(8.224), pp. 189-192:

  ```
  dN/dt = D0 N'' - a N - gamma N delta(x - e(t)) + S0,  <e(t) e(t')> = sigma^2 r(t - t')   (8.206)-(8.207)
  no vibration:  N(x) = (S0/a) [1 - gamma L/(gamma L + 2 D0) exp(-x/L)]                    (8.221), p. 191
  ```

  Vibration deepens the flux depression (p. 191).
- Schwalm's (1972) variable-strength absorber
  `gamma_k(t) delta(r - r_k) N` (8.225)-(8.238), pp. 192-193. Linearized,
  a variable strength gives the source `<gamma_k> Delta_k(t)
  delta(r - r_k) N0` (8.228), while a moving absorber gives the gradient
  source `-gamma_k e_k . grad delta(r - r_k) N0` (8.229)-(8.230). The book
  suggests the variable-strength form suits concentration fluctuations
  of circulating molten-salt fuel (p. 192).
- Random fuel-rod arrays need a larger critical mass (Lloyd 1959;
  (8.239)-(8.243), p. 194).

Conventions: Laplace in time, Fourier in space; Phi_12 as in
Chapter 7.

### Chapter 9. Associated fluctuation problems (pp. 198-236)

Scope: the mechanical, thermal and two-phase noise sources themselves.

- Rod vibration: Bernoulli-Euler, Timoshenko and Rayleigh beams
  (9.1)-(9.6), pp. 198-199; modal response to turbulent wall pressure
  (9.7)-(9.36), pp. 200-204:

  ```
  h(t) = (1/2 pi) int exp(i omega t) H(omega) d omega                       (9.18), p. 201
  Phi_ee(z1, z2; omega) = sum_nm psi_n(z1) psi_m(z2) H_n(omega) conj(H_m(omega)) int int psi_n psi_m Phi_FF   (9.20)
  Phi_pp(z1, z2; theta, theta'; omega) = Phi(omega) cos(omega (z1 - z2)/U_c)
      exp(-0.11 omega |z1 - z2|/U_c) exp(-(3/(2 pi)) (omega d/U) |theta - theta'|),  U_c = 0.8 U   (9.24), pp. 202-203
  simply supported:  h_n(s) = (1/(rho A)) (s^2 + 2 mu0 s + p_n^2)^(-1)        (9.30), p. 203
  ```

  Reavis's example under Parameters (p. 204).
- Fatigue: Miner's rule (9.50)-(9.51), Rayleigh peak statistics and
  mean time to failure (9.52)-(9.63), pp. 207-209; the Crandall
  zero-crossing variance of damage (9.64)-(9.101), pp. 210-214.
- Random heat generation in slabs (Samuels 1966): for white
  `dQ`, `<dT^2> = sigma_Q^2 l/(rho C k) (x/l)(1 - x/l)` (9.121), p. 216;
  a sphere with a white random surface temperature confines the
  fluctuation to `r > ~0.9 a` (Fig. 9.3, p. 219).
- Fuel inclusions (9.147)-(9.165), random heat-transfer coefficient
  (9.166)-(9.177), surface-temperature variance by linear propagation
  (9.178)-(9.185), burn-out (9.186), thermal stress (9.187)-(9.191),
  pp. 220-226.
- Bubbles: Rayleigh-Plesset growth (9.195)-(9.202), pp. 228-229;
  Houghton's (1961) Langevin and Fokker-Planck model of bubble
  diffusion in heated channels (9.204)-(9.217), pp. 230-234; the
  phase-space bubble cloud (9.218), p. 234.

Conventions: (9.18)-(9.20) are two-sided with the msrnoise orientation;
the fatigue integrals (9.60)-(9.61) run over positive `omega` only.

### Appendix. Noise equivalent sources (pp. 237-239)

Scope: why branching noise needs a noise-equivalent source in a
Langevin model, and how to size it.

- Artificial (reactivity) noise gives a PSD proportional to `<N>^2`,
  branching noise one proportional to `<N>`. With one delayed family the
  correlated parts have the same shape (A.1)-(A.2), p. 237:

  ```
  Phi_NN = eps lam_f <N> [1 + (eps D_nu/Lambda^2)(omega^2 + lam^2)/((omega^2 + alpha_1^2)(omega^2 + alpha_2^2))]   (A.1)
  ```

- The Langevin source that reproduces (A.1) is white (A.3)-(A.6),
  p. 238. The Schottky formula `A = sum_i q_i^2 m_i` (A.7), with `q_i`
  the net neutrons gained in a reaction of type `i` and `m_i` its mean
  rate per unit volume, gives

  ```
  capture: q = -1, m = v sigma_c N;  fission: q = nu - 1, m = v sigma_f N p(nu)   (A.8)
  A = (N/Lambda) (-rho + nu2/nu1) ~ (N/Lambda) nu2/nu1                           (A.9)-(A.10), restated
  Phi_SS = (eps lam_f)^2 A   (for a detected signal)                             (A.11)
  ```

  (A.9) prints `+rho`; the Schottky sum gives
  `(lam_a - nu1 lam_f)/(nu1 lam_f)` there, the positive-subcritical
  `rho_W` of Chapter 2 (writer's check). Delayed
  neutrons change `A` only at order `beta` (Sheff and Albrecht 1966,
  p. 238). Saito (1974) treats noise-equivalent sources in general
  (p. 239).

## Key equations

The most-used results, in msrnoise notation, with their locators:

```
Phi_W(omega) = int exp(-i omega tau) phi(tau) d tau,  phi(tau) = (1/2 pi) int exp(i omega tau) Phi_W d omega   (3.42), (7.88)
Var(t)/mean - 1 = sum_i Y_i f(alpha_i t);  Y_1 = eps D_nu/(beta - rho)^2,  alpha_1 = (beta - rho)/Lambda   (3.6), (3.17)-(3.19)
Rossi:  A + B exp(-alpha tau),  B = eps nu2 lam_f^2/(2 alpha)                    (3.51)-(3.53)
zero-power PSD:  eps lam_f N [1 + sum_i Y_i alpha_i^2/(alpha_i^2 + omega^2)]      (3.46)
1/G(s) = s (Lambda + sum_i beta_i/(s + lam_i)) - rho                             (3.12); (6.64) at rho = 0
Langevin:  Phi_out = |G(i omega)|^2 Phi_in;  reactivity source Delta <N>/Lambda    (5.40), (5.60)
branching source (Schottky):  A ~ (N/Lambda) nu2/nu1                             (6.73), (A.10)
infinite medium = point model:  (7.64)-(7.65);  modal break frequencies (7.78)
plane source in a diffusing medium:  (7.128)-(7.132)
transport-delay sinks:  Phi ~ (1 - cos omega T)/omega^2,  f_n = n/T              (8.130)-(8.131), (8.149)-(8.150)
```

## Parameters and data

Values as printed (units as printed):

| Locator | Item | Values |
| --- | --- | --- |
| p. 28 | McCulloch (1958), ZEPHYR (Pu fuel, natural U) | 50 ms gate, 1000 gates; `eps` = 5.6e-6; `D_nu` = 0.80; `beta` = (2.83 +- 0.36)e-3; random-pulse test `1 + Y_1` ~ 0.95 |
| p. 29, Fig. 3.1 | Gotoh (1964), D2O reactor | gates 0-400 ms; rod positions 45-80; lifetime accuracy about 15%, e.g. `l` = 0.621 +- 0.093 ms |
| p. 33 | Dragt, ARGONAUT, critical | record 40 s; `A_7` = 12 /s; `A_7^2 T/6` = 960 /s; `A_1 G(alpha_1)` ~ `1/(2 Lambda beta)` = 5.23e5 /s; ratio 0.0018; `dt` = 2 ms; 20,000 samples; 100 lags; `beta/Lambda`, `beta`, `Lambda` to < 2% |
| p. 37 | QMC ARGONAUT (Mansfield 1968) | `1/alpha_1` ~ 0.02 s, effective lifetime about 165 us; power reactors about 2 s |
| p. 40 | GODIVA I Rossi-alpha (Orndorff 1957) | `l` ~ 1e-7 s; `alpha` 1e5-1e6 /s expected; `dt` ~ 0.25e-6 s; ten channels; up to 86.6 cents above delayed critical; `beta/l` = 1.03e6 /s ("few" per cent) |
| p. 52, Table 4.1 | GODIVA, 22 identical step insertions | `k - 1` = 0.0047 (0.7 `beta`); time to 2.7e11 fissions/s: 25.4-43.9 s, mean 31.8 s, r.m.s. 4.6 s; one-speed point theory with S = 90 n/s: 32.5 s and 3.3 s |
| p. 57, Fig. 4.2 | McMillan start-up example | `lam` = 0.1 /s, ramp 0.1 cent/s, 20 n/s just safe: 100 n/s (`S/lam` = 1000, `m/m1` = 5) gives `Q` = 1e-3, 200 n/s gives `Q` = 1e-6; `R/lam` <= $0.2 with 1e4 n/s: about 1 in 1e10 for `m/m1` > 2; valid well below prompt critical, insertion < 2 cents/s |
| pp. 61-62 | U-235 sphere extinction (4.42) | `phi ~ R^2 - r^2`; `D_nu` = 0.8; `nu1` = 2.5; `tau(r) = 1 - 1.5 delta (1 - r^2/R^2)`; `delta` = 0.10 gives `tau(0)` = 0.85 |
| pp. 86-87 | Noise sources (section 6.1) | ageing < 1e-4 Hz; xenon 1e-4-1e-2 Hz; control rods 0.001-0.1 Hz; delayed neutrons 0.01-1.0 Hz; coolant circulation 0.01-1.0 Hz; vibration from 0.1 Hz; molten-fuel non-uniformity and local enrichment ~1 Hz; inlet temperature and flow ~0.1-1.0 Hz; flow instability and turbulence from 0.01 Hz; BWR bubbles from 10 Hz; acoustic 1e2-1e4 Hz |
| p. 96, Table 6.1 | Greef (1971), expected / noise | `tau_u` 11.3 / 5.22 s; `tau_m` 370 / 66.6 s; `rho_u` -0.38 / -0.30; `rho_m` +2.86 / +0.15; `H` 0.13 / 0.12 |
| p. 102, Table 6.2 | ORR (Kosaly and Williams 1971), per flow 4500 / 9000 / 18,500 "U.S. gal/min" | `F0` 7.0 / 11.8 / - Hz; r.m.s. inlet temperature 0.012 / 0.021 / 0.043 F; `A_v` 3.6e-14 / 2.84e-13 / - /s; `W` 0.6 / 3.5 / - Hz |
| p. 103 | Seifritz power per fission | `mu` = 3.2e-11 W s/fission |
| p. 128, Fig. 7.1 | Natelson et al. (1966) | `beta/Lambda` = 117 /s; `M` = 7.06 cm; `L` = 2.88 cm; detector 2 x 2 x 30 cm; `P(B^2; 0) = 1/(1 + M^2 B^2)` |
| pp. 132-133 | Ukai et al. (1965) assembly | natural-U water lattice, cylinder 81.7 cm effective diameter, 100 cm high, 294 UO2 rods, 45 mm hexagonal pitch, H2O:UO2 = 1.196:1, `k_eff` ~ 0.83; detectors at (r, z) = (9.0, 57.75) and (38.97, 44.0) cm |
| p. 137, Fig. 7.4 | Smith and Williams (1972) | 21,000 samples; `D0` = 2.07e5 cm^2/s; `gamma` = 314,200 /s; `L` = 20.3 cm |
| p. 165 | Flow-induced rod vibration | typical 5-10 Hz |
| p. 171 | Void fraction example | slip `S` = 1, 1000 psia, quality 2% gives `alpha` = 30% |
| p. 179 | Akcasu sink example | `U0` = 260 cm/s, `L` = 62 cm, `L0` = 36 cm gives `f0` ~ 10 Hz |
| p. 183 | MSRE (Robinson and Fry 1970) | agreement 0.025-0.125 Hz |
| p. 204 | Reavis (1969) rod | 0.422 in diameter, 20 in long, `p1/2 pi` = 41 Hz, 1% of critical damping, hydraulic diameter 0.534 in, water 193 in/s at 575 F: r.m.s. deflection 0.00026 in (about 0.006 mm) |

## Results

Figures and tables, with what msrnoise would need to reproduce them:

- **Fig. 3.4** (p. 35): the schematic zero-power PSD, with a plateau
  between `alpha_2` and `alpha_1`, a roll-off above `alpha_1` and a
  delayed-neutron region below `alpha_2`. The shape of (3.46). Its
  correlated part is a point-kinetics kernel squared times a white
  branching source. `noise_sim` works about a critical state
  (`noise_sim.py` lines 12-13), so only the critical limit
  (`alpha_{J+1} = 0`, the `1/omega` pole) is available there.
- **Fig. 3.5** (p. 36): measured PSD of the Bulk Shielding Reactor
  (Ricker et al. 1965), two BF3 pressures, 2-1000 Hz. Experimental; not
  reproducible without the reactor data.
- **Figs. 3.1, 3.3, 3.9, 3.11-3.12, 7.2-7.3** (pp. 29-43, 132-133):
  measured Feynman, correlation, Rossi-alpha and polarity curves.
  msrnoise has no counting statistics (`docs/NOISE_OUTPUT.md`
  section 8.5), so none is reproducible.
- **Table 4.1, Fig. 4.2** (pp. 52, 58): start-up statistics; outside
  msrnoise's scope (no probability distributions).
- **Figs. 6.3-6.5, Table 6.1** (pp. 96-97): Greef's noise and
  oscillator transfer functions of a gas-cooled reactor. Needs a thermal
  feedback model; msrnoise has none (`noise_sim.py` lines 12-13;
  `docs/NOISE_OUTPUT.md` section 8.5).
- **Figs. 6.6-6.7, Table 6.2** (pp. 100-102): ORR spectra at three flows
  and the vibration fit. Same limitation.
- **Fig. 7.1** (p. 128): measured and modal PSDs of a small water
  reactor. Needs slowing-down (age) kernels; not reproducible.
- **Fig. 7.4** (p. 137): zero-lag correlation of the plane-source
  problem against the Smith-Williams simulation. The frequency-domain
  form (7.128) is a closed form that msrnoise could gate against: a
  stagnant non-multiplying medium, a one-cell box source (the FV point
  source, AGENTS "Numerics rules"), point responses, and a slab long
  enough to stand for the infinite medium. `noise_sim` linearizes about
  a critical steady state (`noise_sim.py` lines 12-13, 249-261), so such
  a gate would go through the FV Green's-function path
  (`flowing.fv_green_function`, `docs/BENCHMARKS.md` section 10).
  Whether that path accepts a non-multiplying stagnant medium was not
  checked. The zero-lag value (7.132) needs an inverse transform that
  msrnoise does not provide.
- **Figs. 8.2-8.3, Table 8.1** (pp. 155-157): self-shielding in random
  media; outside scope.
- **Fig. 9.3** (p. 219), **Fig. 9.6** (p. 233): thermal and void
  fluctuation results; outside scope.

## Conventions

**Time and Fourier sign.** Forward time transforms carry
`exp(-i omega tau)` ((3.42), (6.47)-(6.48), (7.43)); signals are
synthesized with `exp(+i omega t)` ((6.66)-(6.67), (9.18)); transfer
functions are Laplace transforms evaluated at `p = i omega` ((5.40),
(7.56)). This is msrnoise's `exp(+i omega t)` convention: transfer
functions compare directly.

**Spectral normalization and sidedness.** By (3.42) and its inverse
(7.88), `Phi_W` is defined over all `omega` with no `1/(2 pi)` on the
forward transform, so the variance is

```
phi(0) = (1/2 pi) int_{-inf}^{inf} Phi_W(omega) d omega = 2 int_0^inf Phi_W(2 pi f) df
```

`Phi_W(2 pi f)` is a two-sided density per Hz written as a function of
`omega`. The msrnoise one-sided per-Hz density is therefore

```
S(f) = 2 Phi_W(2 pi f)  =  spectra.to_one_sided_per_hz(Phi_W(2 pi f), per='Hz', sides='two')
```

Sanity check: the white detection term `eps lam_f N` of (3.46), the
count rate `R`, becomes `2 R` per Hz, the one-sided Schottky level. The
prose on p. 35 reads `Phi d omega` as the strength in
`(omega, omega + d omega)`, a per-rad/s reading that would differ by
`2 pi`; the equations, (3.43)-(3.44) included, do not support it.
Exceptions: the Smith-Williams `G(f)` (5.161)-(5.163) is already
one-sided per Hz; the Chapter 9 fatigue integrals (9.60)-(9.61) use
`Phi_ss` over positive `omega` only. Figure axes mix Hz (Figs. 3.5,
6.3, 6.6, 6.7) and rad/s (Figs. 3.4, 6.4, 6.5, 7.1).

**Cross-spectrum orientation.** msrnoise uses
`S_ij = E[Y_i conj(Y_j)]` (detector 2 delayed by `t2 - t1`:
`arg S_12 = +omega (t2 - t1)`). The book uses both orientations:

| Locator | As printed | Orientation | msrnoise `S_ij` (one-sided per Hz) |
| --- | --- | --- | --- |
| (3.22), (3.42), pp. 30, 34 | `int exp(-i omega tau) <x(t) y(t + tau)> d tau` | `conj(X) Y` (as SciPy `csd`) | `2 conj(Phi_W)` |
| (5.46)-(5.48), p. 68 | `phi_nq(tau) = <n(t + tau) q(t)>` | `N conj(Q)` | `2 Phi_W` |
| (6.45)-(6.50), p. 94 | `psi_il(tau) = <A_i(t1) A_l(t2)>`, `tau = t1 - t2`; (6.49) and (6.50) | (6.49): `A_i conj(A_l)`, `H Phi H^H` of (6.37); (6.50): its conjugate (B-sign slip, Cautions) | `2 Psi` from (6.49) |
| (6.65)-(6.68), p. 98 | `phi_ab = <a(t) b(t + tau)>` but `Phi_ab = a(i omega) b(-i omega)` | (6.68): `A conj(B)` | `2 Phi_W` from (6.68) |
| (6.74)-(6.75), p. 99 | `n(i omega) rho(-i omega) = H <N> Phi_rho` | `N conj(rho)` | `2 Phi_W` |
| (7.44), (7.72), (7.79), pp. 121-126 | `F(r0 -> r1; -i omega) F(r0 -> r2; i omega)` | `conj(K_1) K_2` | `2 conj(Phi_W)` |
| (7.126)-(7.128), p. 136 | `theta(x1) conj(theta(x2))`, `theta ~ conj(G(i omega))` | `conj(G_1) G_2` | `2 conj(Phi_W)` |
| (9.19)-(9.20), p. 201 | `H_n(omega) conj(H_m(omega))` | `H_1 conj(H_2)` | `2 Phi_W` |

Auto-spectra and moduli are unaffected. Re-derive every phase in the
msrnoise convention rather than copying a printed sign. For the plane
source (7.128), with `x2 > x1 >= 0` the printed phase is
`-beta_w (x2 - x1)`; in msrnoise `arg S_12 = +beta_w (x2 - x1)`. This
is the writer's derivation from the Laplace transform of (7.122), not
of record:

```
G(x, i omega) = exp(-|x| (kappa^2 + i omega/D0)^(1/2)) / (2 D0 (kappa^2 + i omega/D0)^(1/2))
S_12 = 2 Phi_s G(x1, i omega) conj(G(x2, i omega))   (Phi_s the book's two-sided source density)
```

**Reactivity.** Absolute `(k_eff - 1)/k_eff` in (3.9), (3.17), (6.53),
(7.83); reactivities in cents for GODIVA (p. 40) and a ramp in dollars
per `lam` (Fig. 4.2). The sign changes between sections:

| Locator | Book's `rho` | Relation |
| --- | --- | --- |
| (2.36)-(2.40), p. 21 | `rho_W/Lambda = lam_a - nu1 lam_f` | `rho_W = -rho` |
| (3.9)-(3.19), (3.53), (3.73) | `(k_eff - 1)/k_eff` | standard |
| (5.24)-(5.44), pp. 66-68 | "sub-critical reactivity" | `rho_W = -rho` |
| (5.97)-(5.125), pp. 74-77 | in `(rho - beta)/Lambda` | standard |
| (5.154), p. 81 | `(k_inf - 1)/k_inf` | standard |
| (6.53), (6.60), (7.83), (7.94) | standard | standard |
| (A.9), p. 238 | positive subcritical (writer's check) | `rho_W = -rho` |

**Green's functions.** The book's Green's functions are impulse
responses of the time-dependent density equation with a positive
operator, `(d/dt + v sigma_a - D0 lap - fission) G = delta(r - r0)
delta(t)` ((7.53) as corrected, (7.116)), with `N` a density and
`D0 = v D`. msrnoise's neutron row is `(s/v + sigma_a - div D grad -
...) phi = q`. With `N = phi/v` the book's operator is `v` times
msrnoise's, so the flux response to a unit source density is
`x_msr = v G_W(i omega)`, and `G_D = -v G_W` in the forms of
`docs/BENCHMARKS.md` section 3 (writer's mapping; no phase offset
against the msrnoise response, `pi` against `G_D`). Neither the `grad2`
nor the `D` form is used.

**Point-kinetics transfer function.** (6.64) at criticality and
msrnoise's `analytical.g_uniform_1g` (the critical uniform stagnant
absorption derivative) agree: `g_uniform_1g = -phi0 G0(i omega)/
nu_sigma_f` with `Lambda = 1/(v nu_sigma_f)` (writer's derivation
against the code at `cb88993`). The `-1/nu_sigma_f` is
`d rho/d sigma_a`. Note that (6.53) has a different normalization
(`Lambda G`).

**Counting quantities.** `eps` is detections per fission (p. 23); in
Chapter 7 the efficiency is a capture probability per unit time
(p. 120), `eps lam_f` in Chapter 3 terms (7.94). The modified variance
`mu_ZZ = <Z^2> - <Z>^2 - <Z>` (2.61b) is what Feynman's
`Var/mean - 1` measures. `D_nu = nu2/nu1^2` in (3.10), (3.17); (3.52)
and (6.73) use `nu2` and `nu2/nu1`.

## Relevance to msrnoise

High for Chapters 3, 5, and 7 and the Appendix; medium for Chapters 2
and 6; low for Chapters 1, 4, 8 (apart from the items below) and 9.

- **Spectral conventions.** The conversion `S(f) = 2 Phi_W(2 pi f)` and
  the orientation table above are what any comparison of msrnoise
  spectra (`spectra`, `noise_sim`, `run_noise`; `docs/CONVENTIONS.md`,
  "Harmonic and spectral conventions") with this book needs.
- **Propagation form.** (5.40), (6.49), (6.69), (7.44) and (9.20) are
  `S_y = K S_q K^H` in two-sided form, the form of `noise_sim`
  (`docs/NOISE_OUTPUT.md` section 3.5). The book's uncorrelated
  detection term `eps lam_f N` is a white detector noise, the role of
  `S_e`; msrnoise has no counting statistics that would generate it
  (`docs/NOISE_OUTPUT.md` section 8.5).
- **Branching noise as a source.** The Schottky formula (A.7)-(A.11)
  and (6.73) give a white `S_q` for an external-source mode that
  represents zero-power fission noise: in the point model
  `2 (N/Lambda) nu2/nu1` one-sided per Hz (writer's conversion, not of
  record).
- **The critical pole.** The divergence at criticality (`Y_7`, p. 28;
  Dragt (3.36)-(3.40); section 3.13) is the critical `1/omega` pole of
  `docs/NOISE_OUTPUT.md` section 8.1. The book's remedies (subcritical
  systems, finite records with the mean removed) are among those listed
  there.
- **Transit-time sinks.** Kosaly and Mesko (p. 103) and Akcasu's void
  sinks (8.130)-(8.131), (8.149)-(8.150) show the structure that a
  disturbance advected at speed `U` and integrated over a length `l`
  produces: `(1 - cos omega T)/omega^2`, zeros at `f_n = n/T`,
  `T = l/U`. This is the structure of msrnoise's advected modes
  (`exp(-i omega x/u)`) seen through a window detector (writer's
  observation; no msrnoise test uses it).
- **MSR mentions.** Molten-fuel non-uniformity as a noise source
  (p. 86), the MSRE gas-bubble and pump-bowl-pressure experiments
  (pp. 87, 183), and the variable-strength absorber for circulating-fuel
  concentration noise (p. 192). The book has no MSR noise model.
- **Perturbation types.** Variable-strength versus moving absorber
  (8.228) versus (8.229)-(8.230) separates the `absorption` modes of
  `noise_sim` (a variable strength with a fixed shape) from a vibrating
  absorber, whose linearized source is a gradient (dipole) term that
  `noise_sim` has no term kind for (`docs/NOISE_OUTPUT.md` section 8.5;
  an `explicit` shape might carry it, not checked).
- **Second-order effects.** Parametric noise shifts the mean
  ((5.52)-(5.56), (5.125), (8.14), (8.216)); msrnoise is first order (the
  `derivative` case type of `docs/CONVENTIONS.md`) and neglects this.
- **Time-domain synthesis.** msrnoise synthesizes no time series
  (`docs/NOISE_OUTPUT.md` section 8.1). The Smith-Williams generator
  (5.158)-(5.163) is a one-sided per-Hz spectral synthesis method,
  should one ever be wanted.
- **Possible closed-form gate.** The plane-source cross-PSD
  (7.126)-(7.130) (see Results).

## Cautions

- **OCR.** The scan's text layer garbles nearly every equation, Greek
  letter, subscript and exponent, and some numbers in prose (e.g.
  (1.9)-(1.10), p. 7; (2.1), p. 15). The page images are legible on all
  248 PDF pages; every equation and number in this card was read from
  the images. The scan has no contents pages and no p. 240 (PDF p. 245
  is p. 239, PDF p. 246 is the index, p. 241). The superscript of the
  Fig. 7.4 ordinate scale is unreadable (p. 137). The fraction in
  `B_r = B0 (1 - <eps^2>/8)` (p. 146) is small in the scan.
- **Reactivity sign** changes between sections (Conventions table).
  (5.29) also prints `rho - beta` where (5.24) has `rho + beta`, and
  `+<S>` against the `-S(t)` of (5.24), p. 66; (5.52) enters `Delta`
  with the standard sign beside a positive-subcritical `<rho>`, p. 69.
  The spectra depend on `|Delta|^2` only.
- **(3.56)-(3.57), p. 39.** The `t0` integral is printed with upper
  limit `t0` (read `t1`) and result `exp(-alpha (t1 + t2))` (read
  `exp(-alpha (t2 - t1))`, as (3.58) uses).
- **(3.51) versus (3.58), pp. 37-39.** (3.51) is a conditional
  probability (`A` the count rate); (3.58) carries an extra factor
  `F0 eps` and is the joint rate, though the text calls it conditional.
  (3.59), p. 40, has a prefactor that does not follow from (3.58); only
  the slope `-alpha` is used.
- **p. 35** reads `Phi d omega` per rad/s, against (3.42)-(3.44) and
  (7.88) (Conventions). **p. 46** refers to "eqn. (3.64)" for the PSD
  form; (3.64) is the polarity formula, and (3.46) or (3.49) is meant.
- **(5.142), p. 80.** The transform of (5.141) under (3.42) is
  `sigma^2 b/(omega^2 + b^2)`; the printed `sigma^2/(omega^2 + b^2)`
  lacks the factor `b` (writer's check).
- **(6.49) versus (6.50), p. 94: a sign slip of `B`.** (6.37),
  p. 93, is `(I d/dt + B) dA = dF`, so its transfer function is
  `H = (B + i omega I)^(-1)` and, under (6.45)-(6.48), its output CSD is
  `H Phi H^H`. With `B = S Lambda T` (6.38)-(6.39) that is exactly the
  printed (6.49), denominators `(lam_k + i omega)(lam_m - i omega)`
  (`lam_k` here the eigenvalues of `B`, not decay constants).
  But (6.40)-(6.42) solve `dA/dt = +B A + F`: kernel
  `exp(lam_k (t - s))`, stable for `lam_k < 0` (p. 93). Carried through
  (6.46)-(6.48), that chain gives `(lam_k - i omega)(lam_m + i omega)`,
  which is the printed (6.50),
  `(B - i omega I)^(-1) Phi ((B + i omega I)^(-1))^+` with `+` read as
  the transpose, and the text's transfer function `(B - s I)^(-1)`. For
  real `Phi` (6.50) is the complex conjugate of (6.49). Use (6.49), the
  form consistent with (6.37). (Writer's derivation, matching fidelity
  review A, REV-0d769e3-A-08; not of record. The first version of this
  card wrongly said that (6.44)-(6.48) give `H Phi H^H`.)
  **(6.65) with (6.68), p. 98**, also disagree in orientation.
- **(7.53), p. 122** prints `-v sigma_a` on the left; **(7.62),
  p. 123** prints `-s`. (7.64) fixes both signs (`+v sigma_a`, `+s`).
  **(7.65), p. 124**, writes `omega0 = (rho - beta)/Lambda == alpha_1`,
  against `alpha_1 = (beta - rho)/Lambda` in (3.19), (3.53) and (7.83).
  **(7.94), p. 129**, cites "alpha_1 of Chapter 4" for Chapter 3. (7.89)
  calls the correlation "antisymmetric"; it is asymmetric.
- **(7.126)-(7.128), p. 136.** From (7.123) and (3.42) one gets
  `G_1 conj(G_2) Phi_s`; the printed result is its conjugate. The
  magnitude (7.128) checks. **(7.130)** prints `(D0/omega)^2` for
  `(omega/D0)^2`.
- **Table 6.2, p. 102.** Flows are labeled U.S. gal/min (4500, 9000,
  18,500), Figs. 6.6-6.7 l/min (20,000, 40,000, 82,500). In U.S.
  gallons the table gives about 17,000, 34,000 and 70,000 l/min; in
  imperial gallons about 20,500, 40,900 and 84,100 l/min, close to the
  figures (writer's arithmetic, not of record). The unit label is
  doubtful.
- **(9.73), p. 211.** The zero-crossing rate is printed as
  `2 [int omega^2 Phi d omega/int Phi d omega]^(1/2)`, integrals over
  all `omega`, and as `(1/pi) [-phi''(0)/phi(0)]` without the square
  root. Rice's rate, as in (3.69) and (9.74), is
  `(1/pi) [-phi''(0)/phi(0)]^(1/2)`; the first form holds only with the
  integrals taken over `f` in Hz.
- **(4.1), p. 53** defines its `beta` as the ratio of delayed to prompt
  neutrons, not the delayed fraction used elsewhere.
- **Not checked:** the normalizations of (8.130) and (8.185)-(8.203)
  (only their structure is used here), and the exact forms of
  (7.95)-(7.107) and (7.133)-(7.159) beyond their scope.

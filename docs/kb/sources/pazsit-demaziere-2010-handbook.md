---
key: pazsit-demaziere-2010-handbook
citation: Imre Pázsit and Christophe Demazière, Noise Techniques in Nuclear Systems, Chapter 14 in Dan Gabriel Cacuci (ed.), Handbook of Nuclear Engineering, Springer Science+Business Media LLC (2010), pp. 1629-1737
doi: 10.1007/978-0-387-98149-9_14
kind: chapter
file: lit:pazsit/10.1007_978-0-387-98149-9_14.pdf
pages: 110
relevance: high
topics: [zero-power-noise, power-reactor-noise, green-function, two-group, transfer-function, point-kinetics, spectra, detectors, subcriticality, feynman-rossi, delayed-neutrons, experiments]
msrnoise: [literature, analytical, spectra, noise_sim, tfm.compare, tfm.frequency, perturbations, mpact, B1, B5, CONVENTIONS]
---
## Scope

A review chapter in two parts. Section 2 (pp. 1632-1664) covers
zero-power noise: master equations, the Feynman-, Rossi-, Bennett,
Mogilner and Cf-252 methods, accelerator-driven systems (ADS) and
safeguards multiplicity counting. Sections 3-5 (pp. 1664-1731) cover
power-reactor noise in linear one- and two-group diffusion theory. They
give the kinetic approximations, the point-kinetic/space-dependent split,
the bare-slab Green's functions and the dynamic adjoint. The diagnostic
applications are source localization, vibrating rods, flow velocity,
core-barrel and detector-tube vibrations, the BWR decay ratio and the
PWR moderator temperature coefficient (MTC). Section 6 (pp. 1731-1733)
lists open issues.

- Locators are printed page numbers; PDF page = printed page - 1628. The
  PDF's 110th page has no text layer.
- The acknowledgments say the first part follows the Pázsit-Pál
  monograph (p. 1733).
- BENCHMARKS does not record this source (sections 2 and 5).
  `docs/BLUEPRINT.md` section 7 lists it as an added reference.

## Model and assumptions

- **Zero power** (pp. 1632-1634). Point model: an infinite homogeneous
  medium with an embedded source and detector, and one averaged delayed
  family (six for some final results). Per-neutron intensities of
  capture, fission and detection are `l_c`, `l_f`, `l_d`, with
  `l_c = v Sigma_c`. Detection is a capture that competes with the chain.
  The detector efficiency is `eps = l_d/l_f`, and the source is
  stationary Poisson unless stated (ADS: compound Poisson, pulsed;
  pp. 1653-1658).
- **Power reactor** (pp. 1666-1668). This is the Langevin approach: the
  branching (zero-power) noise is neglected. Its variance grows like
  the power, that of power-reactor noise like the power squared
  (p. 1668). The perturbations are small, stationary and ergodic, and
  the equations are linearized (pp. 1668, 1678). Fluctuations of `D`
  are neglected (p. 1674).
- **Geometry and data.** One or two diffusion groups and one delayed
  family. The static reference state is critical, and the example
  system is a bare homogeneous slab, zero flux at the extrapolated faces
  `x = +-a` (pp. 1671-1672). Noise analysis takes `P0 = 1`, so
  `psi(t = 0) = phi0` (p. 1675).
- **Two groups** (pp. 1673, 1686). All fission neutrons, prompt and
  delayed, are born fast. There is no upscatter; `Sigma_R` is the
  removal cross section. One `beta` and `lam` serve both groups.
- **Sources of the diagnostics figures.** Unless stated otherwise they
  come from the 2-D two-group "neutron noise simulator" (Demazière 2004;
  Demazière and Pázsit 2008). It reads SIMULATE input (pp. 1690-1691).

## Key equations

Restated in msrnoise notation (`D`, `sigma_a`, `nu_sigma_f`, `beta`,
`lam`, `v`; two groups `D1`, `D2`, `sigma_a1`, `sigma_a2`, `sigma_r`,
`nu_sigma_f1`, `nu_sigma_f2`, `v1`, `v2` as in
`literature.b5_green_matrix`; `s = i omega`). The source's group 1 is
fast and group 2 thermal, which are msrnoise groups 0 and 1.
Conventions has the mapping of signs and normalizations.

### Zero-power noise (section 2)

```
P(N, C, Z, t): N neutrons, C precursors at t, Z counts in [0, t]       (1), p. 1634
first moments of the forward master equation (2), (10):
  dN/dt = ((rho - beta)/Lambda) N + lam C + S                          (15)
  dC/dt = (beta/Lambda) N - lam C                                      (16)
  dZ/dt = l_d N = eps l_f N                                            (17), p. 1636
rho = (<nu> l_f - (l_f + l_c + l_d))/(<nu> l_f),  Lambda = 1/(<nu> l_f)    (18)-(19), p. 1637
N = Lambda S/(-rho),  Z(t) = eps l_f Lambda S t/(-rho)                 (20), (22)
alpha = (beta - rho)/Lambda,  alpha_d = lam rho/(rho - beta)           (36)-(37), p. 1642
A_p/A_d = -rho/beta  (Sjöstrand area ratio)                            (40), p. 1643
Y(t) = var(Z)/<Z> - 1 = eps [A1 f(alpha t) + A2 f(alpha_d t)],
  f(x) = 1 - (1 - exp(-x))/x                                           (42)-(43), (45), pp. 1644-1645
A1 = D_nup/(beta - rho)^2,  A2 = A1 [((rho - beta)/rho)^2 - 1],
  D_nup = <nu_p (nu_p - 1)>/<nu_p>^2  (prompt Diven factor)            (46)-(48), pp. 1645-1646
s (Lambda + sum_i beta_i/(s + lam_i)) - rho = 1/G(s)  (inhour; six families)   (51), p. 1646
P_r(tau) = eps [alpha A1 exp(-alpha tau) + alpha_d A2 exp(-alpha_d tau)]   (59), p. 1648
```

- The Rossi form (59) is the covariance-to-mean part of (54)-(56).
  Integrating it over the gate gives the Feynman form (p. 1648).
- The Bennett variance (61)-(65), pp. 1649-1650, yields an amplitude
  `A0` built from `D_nup`, the fission rate `F`, `beta/(1 - beta)` and
  the reactivity in dollars. With `$` from a Feynman or Rossi fit, `A0`
  gives the effective `beta` and so `rho` in absolute units (p. 1650).
- The Cf-252 method (p. 1652) uses the ratio of spectral densities of
  the Cf detector (1) and two neutron detectors (2, 3):

  ```
  conj(G12) G13/(G11 G23) = (nu_c/nu) (I_c/I) (1/(R D_nu)) (1 - k_eff)/k_eff   (73), p. 1652
  ```

  `I_c` and `I` are importances, and `R` corrects for deviations from
  point kinetics. The result is the absolute `k_eff`, not dollars
  (p. 1653).
- For a multiple-emission (spallation) source, the Feynman and Rossi
  amplitudes gain a factor `1 + delta` (83), with
  `delta = r1 D_q (-rho)/(<nu> D_nup)` (84), p. 1656. Here `r1` is the
  mean source multiplicity and `D_q` the source Diven factor (76).
  Pulsed-source forms are (86)-(90), pp. 1657-1658.
- Safeguards (pp. 1659-1664): the leakage multiplication
  `M = (1 - p)/(1 - p nu_i1)` (99); the singles, doubles and triples
  rates (119)-(121); and their inversion through the cubic in `M`
  (122)-(125).

### Power-reactor noise and kinetics (sections 3.1-3.2)

```
dphi = phi - phi0,  dSigma = Sigma - <Sigma>                           (126)-(127), p. 1667
L~ dphi = S,  S = dSigma phi0                                          (128)-(129), p. 1668
div(D grad phi0) + (nu_sigma_f - sigma_a) phi0 = 0,  phi0(x_B) = 0     (140)-(141), p. 1671
bare slab |x| <= a:  phi0 = A cos(B0 x),  B0 = pi/(2a),
  (nu_sigma_f - sigma_a)/D = B0^2                                      (145)-(146), p. 1672
thin rod sigma_a = gamma delta(x - x_p)  (gamma: Galanin factor):
  phi0'(x_p+) - phi0'(x_p-) = (gamma/D) phi0(x_p),
  cot B0(x_p - a) - cot B0(x_p + a) = gamma/(B0 D)                     (147)-(150), p. 1672
(1/v) dphi/dt = D lap phi + [(1 - beta) nu_sigma_f - sigma_a] phi + lam C
dC/dt = beta nu_sigma_f phi - lam C                                    (156)-(157), p. 1674
phi = P(t) psi(r, t),  d/dt int phi0_adj psi = 0                       (159)-(160), p. 1675
rho(t) = int (dnu_sigma_f - dsigma_a) phi0 psi dr / F(t),
  F(t) = int nu_sigma_f phi0 psi dr                                    (165), (168), p. 1676
```

The point-reactor (172)-(173), adiabatic (174) and quasistatic
approximations are compared on pp. 1676-1677.

### Space-dependent Green's function, one group (sections 3.3.1-3.3.2)

```
dX(r, omega) = int exp(-i omega t) dX(r, t) dt                         (180), p. 1678
div(D grad dphi) + {[1 - i omega beta/(i omega + lam)] nu_sigma_f - sigma_a
                    - i omega/v} dphi = S                              (179)
S = {dsigma_a - [1 - i omega beta/(i omega + lam)] dnu_sigma_f} phi0   (185)
lap dphi + B^2(omega) dphi = S/D,  B^2 = B0^2 [1 - 1/(rho_inf G0(omega))]   (181)-(182), p. 1679
G0(omega) = 1/(i omega (Lambda + beta/(i omega + lam)))                (183)
rho_inf = 1 - 1/k_inf = 1 - sigma_a/nu_sigma_f                         (184)
dphi = phi0 dP/P0 + P0 dpsi  (point-reactor + space-dependent term),
  int phi0 dpsi dr = 0                                                 (191)-(192), p. 1680
dP(omega) = P0 G0(omega) drho(omega),  Lambda = 1/(v nu_sigma_f)       (195)-(196)
|G0| ~ 1/beta, phase ~ 0, for lam << omega << beta/Lambda (plateau)    (197)-(198)
drho = int (dnu_sigma_f - dsigma_a) phi0^2 dr / int nu_sigma_f phi0^2 dr   (199), p. 1681 (Cautions)
dphi = phi0 G0 drho + P0 dpsi                                          (203), p. 1682
div(D grad G) + {...} G = delta(r - r'),  dphi = int G S dr'           (204)-(205), p. 1683
slab: G'' + B^2(omega) G = delta(x - x')/D                             (206)
G(x, x', omega) = -sin B(a + x<) sin B(a - x>) / (D B sin 2Ba)         (209)
```

Here `x< = min(x, x')` and `x> = max(x, x')`. (202) gives the
equation of the shape function (p. 1682). The two-group reactivity
with static adjoints is (200), p. 1682 (Cautions).

Vibrating absorber (pp. 1684-1685, 1696):

```
dsigma_a(r, t) = gamma [delta(r - r_p - eps(t)) - delta(r - r_p)]      (211), (247)
dphi(r, omega) = gamma eps(omega) . grad_{r_p} [G(r, r_p, omega) phi0(r_p)]   (212), (248)-(249)
```

### Two-group noise equations (section 3.3.3)

```
[[D1 lap - Sigma1(omega), nu_sigma_f2(omega)],
 [sigma_r,                D2 lap - Sigma2(omega)]] (dphi1, dphi2) = (S1, S2)   (214), p. 1686
r(omega) = 1 - i omega beta/(i omega + lam)
Sigma1(omega) = sigma_a1 + i omega/v1 + sigma_r - nu_sigma_f1 r(omega)  (215)
nu_sigma_f2(omega) = nu_sigma_f2 r(omega)                              (216)
Sigma2(omega) = sigma_a2 + i omega/v2                                  (217)
G = [[G_{1->1}, G_{2->1}], [G_{1->2}, G_{2->2}]],  L G = delta(r - r') I   (220)-(221), p. 1687
(dphi1, dphi2) = int G (S1, S2) dr'                                    (222)
```

`G_{i->j}` is the noise in group `j` from a source in group `i`.
Rows are the response group and columns the source group, as in
`literature.b5_green_matrix` (`G[..., i, j]`). The sources implied by
(214) for perturbed `sigma_r`, `sigma_a` and `nu_sigma_f` are:

```
S1 = [dsigma_r + dsigma_a1 - r(omega) dnu_sigma_f1] phi1 - r(omega) dnu_sigma_f2 phi2
S2 = -dsigma_r phi1 + dsigma_a2 phi2
```

This is the writer's derivation; the printed (218)-(219) differ (see
Cautions). For a thermal-group source only (223), the column
`(G_{2->1}, G_{2->2})` of the slab is built from the two roots of the
characteristic equation (p. 1688):

```
mu^2(omega) ~ B0^2 [1 - k_inf/(M^2 B0^2 G0(omega))],  M^2 = L1^2 + L2^2   (224), as corrected
nu ~ 1/L2,  L_g^2 = D_g/sigma_ag                                       (225), as corrected
(G_{2->1}, G_{2->2}) = (1, c_mu) G_mu + (1, c_nu) G_nu                 (226)
G_mu ∝ sin mu(a + x<) sin mu(a - x>),  G_nu ∝ sinh nu(a + x<) sinh nu(a - x>)   (227)-(228)
c_mu = sigma_r/(D2 mu^2 + Sigma2(omega)),  c_nu = sigma_r/(Sigma2(omega) - D2 nu^2)   (229)
```

`G_mu` is the global component, close to the one-group solution. `G_nu`
is the local component, which decays over about a thermal diffusion
length (pp. 1671, 1689). The printed amplitudes of (227)-(228) are
discussed under Cautions.

### Dynamic adjoint (section 3.3.3, pp. 1689-1690)

```
(Phi_adj, L Phi) = (L_adj Phi_adj, Phi)   (volume integral, no conjugate)   (230)
L_adj = L^T   (two-group diffusion)                                    (231), p. 1690
L_adj Psi(r, r_det, omega) = (0, delta(r - r_det))   (thermal detector)    (233)
dphi2(r_det, omega) = int Psi(r', r_det, omega) . S(r', omega) dr'     (234)
```

The adjoint follows van Dam (1975, 1976). One solve per detector
replaces one solve per source column (p. 1689). For a pure removal
fluctuation the source is `dsigma_r phi1 (1, -1)`, so the response
weight is `Psi1 - Psi2`, the "removal adjoint". The local component
weighs more in it than in the thermal direct Green's function (p. 1690).

### Diagnostics applications (sections 4-5)

```
dsigma_a = gamma(omega) delta(r - r0)  =>  dphi(r) = gamma G(r, r0) phi0(r0)   (239)-(241), p. 1693
dphi(rA)/dphi(rB) = G(rA, r0)/G(rB, r0)                                (242), p. 1694
Delta(r) = sum over detector sets of
  [CPSD(rA, rB)/CPSD(rC, rD) - G(rA, r) conj G(rB, r)/(G(rC, r) conj G(rD, r))]^2   (245)-(246)
F1 dphi1 + F2 dphi2 + F3 dphi3 = 0,  F1 = G2x G3y - G2y G3x  (rod position root)   (252)-(253), p. 1697
dphi_L(z2, omega) = exp(-i omega tau) dphi_L(z1, omega),  tau = (z2 - z1)/u_flow   (264)-(266), p. 1700
phase of CPSD(z1, z2) = -omega tau                                     (268)
local + global in phase: CPSD and coherence maxima at omega tau = 2 n pi,
  minima at (2n + 1) pi                                                (273)-(274), p. 1701
IMP21(t) = F^-1{CPSD21(omega)/APSD1(omega)}                            (275), p. 1704
DR = exp(-2 pi xi/sqrt(1 - xi^2)),  DR = A_{i+1}/A_i  (2nd-order oscillator)   (276)-(279), pp. 1713-1714
dP/P0 = int dphi phi0 dr / int phi0^2 dr  (in-phase part)              (289), p. 1722
MTC = d rho/d T_m^ave;  MTC = CPSD_{rho,T}/APSD_T                      (292), (304), pp. 1723-1725
drho ~ (1/G0) dphi/phi0,  G0 ~ 1/beta on 0.1-1 Hz                      (310), (312), p. 1727
H1~ = (1/G0) CPSD_{dphi/phi0, T_ave}/APSD_{T_ave},  T_ave weighted by w2 = phi0^2   (315)-(316), p. 1729
```

The transit time `tau` uses the flow velocity, which the source writes
`v`. (287)-(288) give the space dependence of the decay ratio for two
coexisting oscillation modes (Pázsit 1995, p. 1719).

### Spectra conventions (section 3.1, pp. 1668-1669)

```
CCF(r, r', tau) = <dX(r, t) dX(r', t + tau)>                           (131), (133)
CPSD(r, r', omega) = int_{-inf}^{inf} CCF(r, r', tau) exp(-i omega tau) dtau   (132), (134)
CPSD(r, r', omega) ∝ dX(r, omega) conj(dX(r', omega))  (Wiener-Khinchin)   (135)-(136)
CPSD_phi(r, r') = int int G(r, r1) conj(G(r', r1')) CPSD_S(r1, r1') dr1 dr1'   (139)
Coh = |CPSD(z1, z2)|/[APSD(z1) APSD(z2)]^(1/2)                         (269), p. 1700
```

## Parameters and data

No figure states its material data: Figs. 6-11 are said to use "light
water" or "power reactor" data (pp. 1672, 1683), with no values
printed. The printed values are:

| Item | Value | Locator |
| --- | --- | --- |
| Fig. 3 curves | `rho` = -4, -10, -20, -40, -100 (units of 1e-4); gate 1e-3 to ~1e3 s | p. 1645 |
| ADS enhancement | `delta` below 10% for Cf-252 at "k_eff = 0.95"; `r1` ~ 40 n per spallation (GeV protons, thick Pb), `delta` ~ 3 | p. 1656 |
| HFIR rod vibration | peak at 5-6 Hz | p. 1666 |
| local component reach | 10-20 cm around the disturbance | p. 1666 |
| Fig. 6 | rod at `x_p` = -30 cm, `gamma` = 0.01 (unit not printed), slab -150 to 150 cm | p. 1673 |
| Fig. 7 | `G0` gain and phase, 1e-4 to 1e4 Hz; data not printed | p. 1681 |
| Fig. 8 | `abs(G(x, x'))`, `x'` = -30 cm, 1 Hz, normalized | p. 1684 |
| Fig. 9 | vibrating rod at `x_p` = -30 (unit not printed), 1 mHz, `gamma` = 0.01 | p. 1686 |
| Fig. 10 | adiabatic difference, `x_p` = -30 and -20 cm, `gamma` = 0.01 | p. 1687 |
| Fig. 11 | two-group `G_{2->1}`, `G_{2->2}`, `x'` = -30 cm, 5 Hz, normalized | p. 1689 |
| Figs. 12-13 | central absorber of variable strength / vibrating absorber, thermal group, 1 Hz, 2-D | p. 1693 |
| localization usable | above 0.1 Hz in large systems | p. 1694 |
| Forsmark-1 | 1996/1997, cycle 16, 27 of 36 LPRM strings recorded | p. 1695 |
| Paks-2 | rod #4 vibrating, 1985 | p. 1699 |
| BWR boiling noise band | 0.1 to 10-15 Hz | p. 1700 |
| BWR in-string phase | linear up to 10 Hz (impact-free) | p. 1710 |
| Ringhals-2 gamma thermometers | 108 in 12 strings of 9; temperature signal 0.1-1 Hz | p. 1703 |
| core barrel | beam mode ~8 Hz, shell mode ~20 Hz | pp. 1704-1705 |
| BWR detector tubes | about 4 m, fixed at the ends | p. 1708 |
| BWR oscillations | local (DWO) ~0.5 Hz; global and regional ~0.5 Hz | pp. 1715, 1717 |
| decay-ratio mixing (287) | valid for DR > 0.4 | p. 1719 |
| MTC band | feedback below ~0.1 Hz; temperature coherence below 1 Hz; band 0.1-1.0 Hz | p. 1727 |
| traditional MTC estimators | underestimate by a factor 2 to 5 | p. 1727 |
| Fig. 36 (Ringhals-2, cycle 24) | maximum GT coherence 22% and 3% at 0.125 Hz, 7% at 0.3438 Hz | p. 1728 |
| Ringhals-2, cycle 26 | MTC -51 pcm/°C (SIMULATE-3) | p. 1729 |

## Results

| Figure | Content | Status in msrnoise |
| --- | --- | --- |
| 1, 4, 5, 19-21, 25-26 | schematics and photos | - |
| 2, p. 1643 | pulsed-neutron decay, MASURCA (MUSE, Mellier 2005) | measured; no |
| 3, p. 1645 | Feynman-Y against gate time | no counting statistics in msrnoise |
| 6, p. 1673 | static flux with a thin rod | no definition (data missing) |
| 7, p. 1681 | `G0(omega)` gain and phase | the formula is computed (below); data missing |
| 8, p. 1684 | one-group `abs(G)` at 1 Hz | `literature.b1_green(form='D')` is (209); data missing |
| 9-10, pp. 1686-1687 | vibrating-rod noise and its adiabatic part | derivative of (209) in `x_p`; data missing |
| 11, p. 1689 | two-group global and total `G` at 5 Hz | `literature.b5_green_matrix` solves (214); data missing |
| 12-18, 22-24, 27, 29-39 | plant measurements and noise-simulator maps | no |
| 28, p. 1714 | ACF and IRF of a second-order system | parameters not printed |

- The writer ran scratch checks (writer's scratch check, not of
  record; not distributed):
  - Eq. (209) equals `literature.b1_green(form='D')` to 7e-16, and
    (182) equals `literature.b1_buckling2` at the critical `nu_sigma_f`
    to 1e-14 (`check_1g.py`).
  - `G0` of (183), and of (51) with six families at `rho = 0`, equals
    `tfm.compare.pk_transfer('source', 'production')` to 2e-16.
    `analytical.g_uniform_1g` equals `-phi0 G0/nu_sigma_f` to 2e-16,
    which is (196) with (199) for a uniform `dsigma_a` (`check_g0.py`).
  - The thermal-source column of (214), built from (226) and (229) with
    amplitudes from the continuity and jump conditions, equals
    `literature.b5_green_matrix(form='D')` to 2e-15 (`check_2g.py`,
    made-up LWR-like data).
- Text findings:
  - At low frequency or in small systems the response to a local
    perturbation is point-kinetic. At plateau frequencies in power
    reactors the space-dependent term matters, and a 1-D model
    understates it (p. 1684).
  - The phase separates the two source types (p. 1692). It is nearly
    uniform for an absorber of variable strength (174-180 deg in
    Fig. 12) and spans 0 to -180 deg for a vibrating absorber
    (Fig. 13).
  - The detector nearest the vibrating rod saw a smaller APSD peak than
    the farther ones (Paks-2, p. 1699).
  - The new MTC estimator (315) recovers the SIMULATE-3 value within
    its confidence intervals (pp. 1729-1731).

## Conventions

- **Fourier/time sign.** The transform is `dX(omega) = int exp(-i omega
  t) dX dt` (180). That is msrnoise's harmonic `exp(+i omega t)`
  (`s = i omega`; `docs/CONVENTIONS.md`, "Harmonic and spectral
  conventions"). A delay `tau` is the factor `exp(-i omega tau)` (266).
  Fig. 7's `G0` phase runs from -90 to 0 to -90 deg (a lag is
  negative), which fits this sign. The `omega_n` of (282)-(283) is a
  real growth rate (`a_n ∝ exp(omega_n t)`), not the Fourier variable.
- **Spectra sidedness and units.** (132) integrates `tau` over the whole
  line with `exp(-i omega tau)`. The variance is then
  `(1/2 pi) int CPSD d omega = int_{-inf}^{inf} CPSD(2 pi f) df`, so
  CPSD is a two-sided density per Hz, written as a function of omega.
  msrnoise's stored one-sided per-Hz density is `2 CPSD(2 pi f)` for
  `f > 0`, i.e. `spectra.to_one_sided_per_hz(..., per='Hz',
  sides='two')`. (135)-(136) hold only up to a proportionality
  constant. The measured spectra (Figs. 16, 22-23, 36-39) are plotted
  against Hz with no stated density normalization.
- **Cross-spectrum order.** The chapter uses two orders:
  - (131)-(132) give `CPSD(r, r') = E[conj(X(r)) X(r')]` per unit time,
    the conjugate of msrnoise's `S_ij = E[Y_i conj(Y_j)]`; (267)-(268)
    follow this order. The source's BWR phase `-omega tau` for a
    downstream `z2` is therefore msrnoise's `arg S_12 = +omega tau`.
  - (135)-(136), (139) and (245) write `X(r) conj(X(r'))`, msrnoise's
    order. (139) is msrnoise's `S_y = K S_q K^H`
    (`spectra.propagate_csd`, `noise_sim`) with `K` the Green's
    function. The source's sign (`q = -S`, below) cancels in the
    quadratic form.
  - (73) conjugates `G12` explicitly. p. 1652 defines `G12` in words
    as the cross-spectrum between detector 1 (with the Cf source) and
    detector 2, and so on, but does not say which factor is conjugated.
- **Coherence.** (269) is `|CPSD|/sqrt(APSD1 APSD2)`, unsquared. It is
  the square root of msrnoise's `spectra.coherence`,
  `|S_ij|^2/(S_ii S_jj)`. The plotted coherences (Figs. 16, 36, 38-39)
  do not say which form they use.
- **Green's normalization.** The chapter uses the D form throughout:
  (204), (206)/(209), (221) and (237) put `delta` (or `delta/D`, after
  dividing by `D`) on the right. (181) and (235) write the noise
  equation with a bare Laplacian and `S/D`, but `G` keeps the
  `delta/D` source, so `G_source = G_D`. In one group
  `G_grad2 = D G_source`; in two groups `G_grad2[i, j] = G_D[i, j] D_j`
  (AGENTS.md, "Literature Green's functions";
  [BENCHMARKS section 3](../../BENCHMARKS.md#3-conventions-and-the-mapping-to-msrnoise)).
  The msrnoise response to a unit point source is `-G_source`. The
  physical noise has the same sign in both codes: msrnoise's absorption
  source is `q = -dsigma_a phi0 = -S`, and the two signs cancel
  (`perturbations.absorption_source`).
- **Fission spectrum (two groups).** All fission, prompt and delayed, is
  born fast: msrnoise `chi_prompt = chi = (1, 0)`, as for B5. `beta` is
  the same in both groups and multiplies both `nu_sigma_f` through
  `r(omega)`.
- **Reactivity units.** The chapter uses several:
  - absolute `rho` (`Delta k/k`, dimensionless) in (18), (165) and
    (199), with Fig. 3 in units of 1e-4;
  - dollars `rho/beta` in (39)-(40), and `$` in the Bennett amplitude
    (64)-(65);
  - absolute `k_eff` in the Cf-252 method (p. 1653);
  - the MTC in pcm/°C (p. 1729, Figs. 38-39).

  `G0` (183) is per unit absolute reactivity; per dollar it is
  `beta G0`. msrnoise stores no reactivity. `tfm.compare.pk_transfer`
  works per unit absolute worth, with the same `G0`.
- **Adjoint.** (230) prints no complex conjugate, and (231) is the plain
  transpose at the same omega. msrnoise's TFM-C solver
  (`tfm/frequency.py`) solves the Hermitian adjoint
  `(I - K)^H y = R^H` and forms `K = y^H Q`. Its `y` is the complex
  conjugate of a bilinear adjoint of that system, and `y^H Q` has the
  form of (234).
- **Coordinates.** The slab is centered, `x in [-a, a]`, `H = 2a`;
  msrnoise uses `x_msr = x + a`.

## Relevance to msrnoise

- The chapter states the Pázsit-group conventions that BENCHMARKS maps
  for the lecture, ANE 90 and SSM 2013:04 sources: the `exp(+i omega
  t)` sign, the D-form Green's function and fast-born fission in two
  groups.
- (209) is benchmark B1 in the D form (`literature.b1_green`), and
  (214)-(221) is the B5 operator (`literature.b5_green_matrix`). The
  card [pazsit-dykin-2018-tmsr-lecture8](pazsit-dykin-2018-tmsr-lecture8.md)
  records the lecture's copy of (179)-(209) as (8.52)-(8.63).
- (183) and (196) are the point-kinetic references of
  `tfm.compare.pk_transfer` and `analytical.g_uniform_1g`. (139) is the
  spectral propagation of `spectra`/`noise_sim`.
- (240)-(241) per unit `gamma` match the sign of
  `mpact.noise_kernel` (the response to a unit absorption increase in
  one cell), with `G` integrated over the cell.
- msrnoise has no counterpart for the following, which are candidates
  for later NoiseDT work (AGENTS.md: no inverse module, no time-domain
  synthesis):
  - the inverse methods: localization (242)-(246), the vibrating-rod
    root (252)-(258), the transit-time and impulse-response estimators
    (264)-(275), and the decay-ratio and MTC estimators (276)-(316);
  - the zero-power counting methods of section 2.
- Section 6 (p. 1733) says cores with circulating liquid fuel need new
  theory even to define the kinetic approximations and the use of
  adjoints. That is the MSR gap msrnoise addresses.

## Cautions

- **Text layer.** The PDF stores its digits as private-use glyphs.
  `pdftotext` drops them, which removes every equation number, page
  number and value. This card was read with a glyph map, checked
  against the printed DOI, years and page headers, and with page images
  for the equations.
- **Mismatched cross-spectrum orders** (pp. 1668-1669 vs p. 1700). See
  Conventions: (131)-(132) and (267) use one order, (135)-(139) and
  (245) the other. Auto-spectra are unaffected; cross phases flip sign.
- **(179), p. 1678.** The right side prints `dSigma_alpha`, the generic
  cross section of (175); (185) and (208) have `dSigma_a`. The text
  layer has a Latin `v` for `nu` in `nu Sigma_f` in (184)-(185), (195),
  (204) and (206)-(208); in the images the two glyphs are hard to tell
  apart.
- **(199), p. 1681.** The denominator prints `dSigma_f,0 phi0^2`. A
  first-order reactivity needs the static `nu_sigma_f phi0^2`, as in the
  lecture's (8.60).
- **(200), p. 1682.** The two-group reactivity is garbled. One term
  `- dSigma_a,1` has no flux or adjoint factors, and no removal term
  weighted by the thermal adjoint appears.
- **(213), p. 1685.** It prints `G_x` inside its own definition, and
  "similarly for G_x"; (249), p. 1696, gives the correct form. (212)
  prints `w` for omega twice.
- **(218)-(219), pp. 1686-1687.** As printed, the second fission term of
  `S1` carries `dSigma_f1` times `phi2`, and `S2 = (-dSigma_R +
  dSigma_a1) phi2`. The derivation from (214) gives `dnu_sigma_f2`
  there and `S2 = -dsigma_r phi1 + dsigma_a2 phi2` (Key equations). The
  "removal adjoint" `Psi1 - Psi2` on p. 1690 also implies
  `-dsigma_r phi1` in `S2`. `nu` is missing from `dSigma_f` in (218).
- **(224)-(225), p. 1688.** The left side of (224) prints `mu(omega)`
  where `mu^2` is meant (the text compares `|nu^2|` with
  `|mu^2(omega)|`). "L_g = D_g/Sigma_ag" should read `L_g^2`.
- **(227)-(228), p. 1688.** (228) has `sinh` factors over `sin(2 nu a)`;
  the derivative jump of the `sinh` product needs `sinh(2 nu a)`. In a
  scratch check (not of record; `check_2g.py`, made-up data,
  omega = 0.1-100 rad/s), the printed prefactors with `sinh` give the
  right shape but not the right amplitude. Both terms are off by one
  common complex factor, `D1 nu^2/(sigma_r (c_mu - c_nu))`, about 5.4
  for those data. No constant normalization accounts for it, `D2`
  included. Fig. 11 is normalized, so this does not show there.
- **(244), (246), p. 1694.** They square a complex `Delta`;
  `|Delta|^2` is presumably meant.
- **(254)-(255), (257), p. 1698.** (254) ends with `2 G_ix G_iy G_xy`,
  where `S_xy` is meant. The first term of (255) prints
  `G_ix G_jy S_xx`; the expansion of (250) gives `G_ix G_jx S_xx`. The
  upper right entry of the spectral matrix (257) is labeled `APSD_ji`.
- **(277)-(278), p. 1713.** (277) prints `exp(-xi omega0)` without `t`,
  and (278) mixes `xi` and `zeta`.
- **p. 1656.** It prints "k_eff = 0.95$" twice, with a stray dollar
  sign; `k_eff` has no unit.
- **Cross-references.** p. 1680 refers to "5.2.2" for the point-kinetic
  equations, which are in 3.2.3 ((163)-(164)). (194) has a lower-case
  `c` on the left.
- **Citations.** "Kitamura et al. 1999" (pp. 1695, 1713) has no entry
  in the reference list; the Forsmark-1 localization entry there is
  Karlsson and Pázsit (1999), printed "Ann Nucl Energi". "Pázsit and
  Glöckler (1998)" (p. 1705) and "(1994)" (p. 1711) match the list's
  Pázsit, Karlsson, Garis (1998) and Pázsit, Garis, Glöckler (1994).
  The noise-simulator reference prints "Ann Nucl Energy 19:647-680"
  for Demazière (2004) (p. 1734); it is transcribed as printed.
- **Figures 38-39** (pp. 1730-1731) plot the MTC on positive axes
  (0-80 and 0-120 pcm/°C), while the reference value is -51 pcm/°C
  (p. 1729). Presumably magnitudes are plotted; the captions do not
  say.

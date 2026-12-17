---
key: dykin-2016-ane90
citation: V. Dykin, I. Pázsit, R. Sanchez, Remark on the neutron noise induced by propagating perturbations in an MSR, Annals of Nuclear Energy 90 (2016) 93-105
doi: 10.1016/j.anucene.2015.11.033
kind: journal
file: lit:utknoise/Pazsit-MSR-Noise-propagatingPert-2016.pdf
pages: 13
relevance: high
topics: [msr-noise, msr-kinetics, green-function, transfer-function, delayed-neutrons, two-group]
msrnoise: [flowing, perturbations, literature, noise_sim, B4, ane90_1g, BENCHMARKS]
---
## Scope

The paper computes the neutron noise in a 1-D bare MSR slab from
perturbations carried by the fuel: fluctuations of the absorption and
fission cross sections and of the fuel velocity, alone and combined
(abstract, p. 93; Table 3, p. 98). The flux and precursor equations are
kept coupled and solved with a 2 x 2 matrix Green's function in one
group (sections 2-3, pp. 94-97), and with a 3 x 3 matrix in two groups
(p. 100). The new finding is that the precursor-source component `G22`
does not decay with frequency, which the paper traces to the transport
of the precursors (pp. 98-100). An appendix solves the same coupled
equations for a static-fuel reactor (Appendix A, pp. 103-105). Received
9 November 2015, accepted 30 November 2015 (p. 93). Locators are journal
pages (PDF page = journal page - 92).

The paper backs benchmark B4 (`configs/benchmarks/ane90_1g.yaml`): the
equations, Tables 1-2 and every inference are in
[BENCHMARKS section 2](../../BENCHMARKS.md#2-sources),
[section 3](../../BENCHMARKS.md#3-conventions-and-the-mapping-to-msrnoise),
[section 4](../../BENCHMARKS.md#4-benchmark-definitions-b1-b6) (B4) and
[section 5](../../BENCHMARKS.md#5-literature-ambiguities-and-recorded-inferences)
(the `A90-*` entries), with the results of Figs. 1, 2, 5, 6 in
[section 13](../../BENCHMARKS.md#13-p3-gates-and-results). This card
adds the rest.

## Model and assumptions

- One-group diffusion, one delayed family, slab `x in [-a, a]`, flow
  from `-a` to `a`, zero flux at `+-a`, loop transit `tau_L`
  ((2)-(9), p. 94). BENCHMARKS section 4, B4, restates the model.
- Each perturbation is white noise at the inlet and travels unchanged
  with the fuel at `u0` ((50)-(51), (55), pp. 96-97).
- Velocity model (section 3.2, p. 97). Pump-induced velocity changes act
  everywhere in the core at once ("global") and are not treated. Local
  changes come from small eddies or from density changes under mass
  conservation. The paper postulates local velocity fluctuations that
  travel with the flow without changing the velocity elsewhere. They
  enter only the precursor source, through `-du dC0/dx` (21); the loop
  transit time is not modulated (BENCHMARKS, `A90-velocity`).
- The two-group results add fast and thermal flux and a removal
  perturbation; "without giving the details" (p. 100), so no two-group
  data are printed.

## Key equations

Restated in msrnoise notation (`D0`, `sigma_a0`, `nu_sigma_f0`, `beta`,
`lam`, `v`, `u0`; harmonic `exp(+i omega t)`). BENCHMARKS section 4, B4,
already restates (6)-(9), (15)-(18), (20)-(21), (27), (32), (38)-(45)
and (50)-(59); BENCHMARKS section 5 restates (53)-(54) against
the derived form (`A90-eq53-normalization`). Those are not repeated.

Traditional source after precursor elimination (p. 93):

```
S = (1/D0) {dsigma_a - [1 - i omega beta/(i omega + lam)] dnu_sigma_f}
    phi0                                                           (1)
```

In one group, absorption and fission fluctuations of the same shape
give the same spatial noise up to a sign (a 180-degree phase) and a
slightly different frequency dependence (p. 93).

Decoupled buckling, for comparison with the coupled `B0^2(omega)` of
(18) (p. 95):

```
B^2(omega) = B0^2 (1 - 1/(rho_inf G0(omega)))                     (19)
```

Precursor elimination at finite speed (p. 95), `s = lam + i omega`:

```
dC(x) = (exp(-s x/u0)/u0) [T(x) + T(a)/(exp(s tau) - 1)]          (22)
T = F + Q                                                          (23)
F(x) = int_{-a}^{x} beta nu_sigma_f0 dphi(x') exp(s x'/u0) dx'    (24)
Q(x) = int_{-a}^{x} S_C(x') exp(s x'/u0) dx'                      (25)
tau = tau_L + 2a/u0                                               p. 95
(d2 + B0^2(omega)) dphi
  + (lam exp(-s x/u0)/(u0 D0)) [F(x) + F(a)/(exp(s tau) - 1)]
  = S_phi - (lam exp(-s x/u0)/(u0 D0)) [Q(x) + Q(a)/(exp(s tau) - 1)]
                                                                   (26)
```

`F` holds only the unknown noise and makes (26) integro-differential;
`Q` carries the fission and velocity sources into the right side as an
integral over the core and all earlier passes (p. 95).

Green's matrix ansatz (p. 96): `G11 = A exp(k x)`, `G21 = F A exp(k x)`,
`G12 = C exp(k x)`, `G22 = E C exp(k x)` ((28)-(31)), with

```
F_n(omega) = E_n(omega) = -D0 (k_n^2 + B0^2(omega))/lam            (37)
```

for each root `k_n` of (32). The conditions (38)-(45) give two 6 x 6
systems, solved in Mathematica (p. 96).

Plateau of the zero-power transfer function (p. 98):

```
abs(G0(omega)) ~ 1/beta,   lam << omega << beta/Lambda            (60)
```

Localised fission perturbation (p. 99), strength `g(omega)` at `x0`
(the paper writes `gamma(omega)`):

```
static fuel:  dC = beta nu_sigma_f dphi/(lam + i omega)
                   + beta g delta(x - x0) phi0/(lam + i omega)    (62)-(64)
MSR:          dC = (exp(-s x/u0)/u0) [F(x) + F(a)/(exp(s tau) - 1)]
                   + beta g (exp(-s (x - x0)/u0)/u0)
                     [H(x - x0) + 1/(exp(s tau) - 1)] phi0(x)     (66)
lim_{u0 -> 0} exp(-s (x - x0)/u0) H(x - x0)/u0
    = delta(x - x0)/(lam + i omega)                                (67)
```

With moving fuel the response to a point fission perturbation is a step
at `x0` that does not decay with frequency; at `u0 -> 0` it becomes the
static-fuel delta function (pp. 99-100).

Appendix A, the coupled equations for static fuel (pp. 103-105):

```
A_T = [[d2 + B0^2(omega), lam/D0],
       [-beta nu_sigma_f0, lam + i omega]]
A_T G = I delta(x - x')                                     (74)-(77)
G21 = beta nu_sigma_f0 G11/(lam + i omega)                        (83), (87)
G11'' + B^2(omega) G11 = delta(x - x'),
B^2(omega) = B0^2(omega) + lam beta nu_sigma_f0/(D0 (lam + i omega))
                                                            (84)-(85)
G11 = -sin B(a + x<) sin B(a - x>)/(B sin 2Ba)                    (86)
G12 = -lam G11/(D0 (lam + i omega))                               (93)-(94)
G22 = beta nu_sigma_f0 G12/(lam + i omega)
      + delta(x - x')/(lam + i omega)                              (90)
```

Writer's check: the `B^2` of (84) equals `(nu_sigma_f0 - sigma_a0 -
i omega/v - i omega beta nu_sigma_f0/(lam + i omega))/D0`, the material
form of the decoupled (19) and of B1 (BENCHMARKS section
4). (97)-(100) show that the four components reproduce the classical
decoupled noise and precursor equations (pp. 104-105).

## Parameters and data

Tables 1-2 (p. 98) are in BENCHMARKS section 4, B4. Table 3 (p. 98)
names the cases: absorption "A", fission "F", both "A+F", velocity "U",
all three "AFU". The figure settings:

| Figure | Setting | Locator |
| --- | --- | --- |
| 1 | `x = x'` = 0, one group | p. 98 |
| 2 | `x'` = 0, omega = 5 rad/s; `G12`, `G21`, `G22` x 50,000, 70, 4000 | p. 101 |
| 3 | `x = x'` = 0, two groups, 3 x 3 components | p. 101 |
| 4 | `x'` = 0, omega = 5 rad/s, two groups; `G13`, `G23` x 10 | p. 102 |
| 5 | `x` = 0, `u0` = 50 cm/s, five cases, one group | p. 102 |
| 6 | omega = 5 rad/s, `u0` = 50 cm/s; last three cases x 100 | p. 102 |
| 7 | `x` = 0, `u0` = 50 cm/s, two groups; legend A, F, R, AFR, U, AFRU | p. 103 |
| 8 | omega = 5 rad/s, `u0` = 50 cm/s, two groups; last three cases x 16 (fast) and x 20 (thermal) | p. 103 |

The two-group figures (3, 4, 7, 8) have no printed material data
(p. 100).

## Results

| Figure | Content | Status in msrnoise |
| --- | --- | --- |
| 1, p. 98 | `G11`-`G22` amplitude and phase against omega | reproduced under the final verdict rule by a late candidate (BENCHMARKS section 13) |
| 2, p. 101 | the same against `x` | as Fig. 1 |
| 3, p. 101 | two-group 3 x 3 components against omega | not reproducible: no data |
| 4, p. 102 | two-group components against `x` | not reproducible: no data |
| 5, p. 102 | propagation noise against omega, five cases | reproduced up to an overall factor -1, late candidate (section 13) |
| 6, p. 102 | propagation noise against `x` | as Fig. 5 |
| 7, p. 103 | two-group propagation noise against omega, six cases | not reproducible: no data |
| 8, p. 103 | two-group propagation noise against `x` | not reproducible: no data |

BENCHMARKS sections 13 and 15 record the verdict rules, the late
candidates and the sign question; this card does not restate them.

Text findings not used by the benchmarks:

- Above the plateau `G11`, `G12` and `G21` decay; `G22` stays constant
  (p. 98). `G11` and `G12` have comparable amplitudes at low frequency,
  as do `G21` and `G22` at lower values (p. 100).
- The phases of `G11`, `G12`, `G21` show the interference of the
  point-kinetic and space-dependent parts; the phase of `G22` is linear
  in frequency, a propagating local effect (p. 100).
- At 5 rad/s `G12` and `G21` oscillate in space; the paper attributes
  this to interference between the cross-section and precursor noise
  (p. 100). `G11` peaks at the source; `G22` decreases along the flow
  with a jump at the source (p. 100).
- The five cases give similar frequency shapes; the amplitudes differ,
  one being larger than the other four (p. 100).
- Absorption and fission perturbations give quantitatively equivalent
  noise, so absorption and velocity suffice as noise sources. The one-
  and two-group results show no significant energy effects (p. 103).

## Conventions

- **Harmonic sign** `exp(+i omega t)`: `lam + i omega` and
  `-i omega/v` in (15)-(18), and the downstream shape
  `exp(-i omega (x + a)/u0)` in (50)-(51), (55) (BENCHMARKS section 3).
  No transform integral is printed.
- **Green's normalization.** (27) divides the flux row by `D0`: a
  grad2-type first column and an un-divided precursor row. BENCHMARKS
  sections 3 and 5 (`A90-B4-convention`, `A90-eq53-normalization`) map
  it to msrnoise. Eq. (1) and (20) also carry the `1/D0`. Appendix A
  uses the same convention ((75), (77)).
- **Jumps** at the source: `[dG11/dx] = +1` (42), `[G22] = +1/u0`
  downstream (44) (BENCHMARKS, `A90-B4-convention`).
- **Spectra.** None. Amplitudes are in arbitrary units and the inlet
  amplitudes are white noise without a fixed value (pp. 97, 98-103).
- **Units** (Table 1): cm, cm/s, s, cm^-1, s^-1.

## Relevance to msrnoise

- B4: the critical `nu_sigma_f0` check (gate G1) and Figs. 1, 2, 5, 6
  (BENCHMARKS sections 4, 9, 11, 13).
- The source of msrnoise's propagating and velocity forcing: (20)-(21),
  (50)-(51), (55)-(59) are the forms that P3 implemented exactly
  (`flowing.propagating_reference_cell_averages`,
  `perturbations.velocity_forcing`; AGENTS.md, "Propagating
  (fuel-carried) forcing"; BENCHMARKS section 12).
- The `G22` analysis (pp. 98-100) is the physics behind msrnoise's
  precursor point-source jump `[C] = +1/u` and the non-decaying
  precursor-source response.
- Appendix A gives closed forms of all four static-fuel components,
  (83)-(94), including the delta term of `G22`. BENCHMARKS does not use
  them; they would check a precursor-source column against an exact
  limit.

## Cautions

- Recorded in BENCHMARKS section 5 and not repeated: `A90-cases`,
  `A90-v`, `A90-velocity`, `A90-eq53-normalization`, `A90-du-sign`,
  `A90-phase-sign` (with the corrected reason about Eq. (70)),
  `A90-F1-g22-side`, `A90-F2-factors`, `A90-nested-interpretations`.
- (46), p. 96, prints the fission term of `S_phi` as `(1 - beta)
  dsigma_f`, without `nu`; (20) and (47) have `dnu_sigma_f`.
- (6), p. 94, prints the static flux equation without "= 0".
- `gamma` is the ratio `dsigma_a/dnu_sigma_f` in (52) and a source
  strength `gamma(omega)` in (63)-(66). `C` is the precursor density
  and the inlet velocity amplitude in (55).
- (73), p. 104, gives the static-fuel case a precursor condition
  `dC(-a) = dC(a)`, which a reactor without fuel motion does not need;
  the solution (83)-(94) does not use it (writer's reading).
- Fig. 7's caption says five perturbations; its legend lists six (A, F,
  R, AFR, U, AFRU), and p. 101 speaks of six cases. Fig. 8's caption
  names "fast/thermal neutron and precursor densities" for two panel
  rows.
- The phase axes are labeled "Phase[a.u.]" (Figs. 1-8).
- The reference list (p. 105) prints Jonsson and Pázsit (2011) as "Ann.
  nucl. Energy 38 (6), 1219-1446", the same range as SSM 2013:04 (card
  [pazsit-2013-ssm2013-04](pazsit-2013-ssm2013-04.md)). BENCHMARKS
  section 2 gives "38 (2011) 1238" from another source. The paper is now
  on disk, with printed pages 1238-1251; see
  [jonsson-pazsit-2011-ane38](jonsson-pazsit-2011-ane38.md).
- p. 105 also lists Dykin, Jonsson and Pázsit, Prog. Nucl. Energy 70
  (2014) 98-111, on the propagation noise in various reactor systems.
  Its title matches chapter 2 of SSM 2013:04 (writer's observation; not
  on disk).

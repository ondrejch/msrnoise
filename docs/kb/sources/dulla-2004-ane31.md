---
key: dulla-2004-ane31
citation: S. Dulla, P. Ravetto, M. M. Rostagno, Neutron kinetics of fluid-fuel systems by the quasi-static method, Annals of Nuclear Energy 31 (2004) 1709-1733
doi: 10.1016/j.anucene.2004.05.004
kind: journal
file: lit:pazsit/1-s2.0-S0306454904000982-main.pdf
pages: 25
relevance: medium
topics: [msr-kinetics, point-kinetics, delayed-neutrons, subcriticality, numerics]
msrnoise: [flowing, transport, perturbations, BENCHMARKS]
---
## Scope

Extends the quasi-static (amplitude-shape) method to circulating-fuel
reactors, with precursors factorized as well as the flux and an
importance function that includes the precursors. The general form is
transport with an arbitrary velocity field and a general recirculation
condition (sections 2-3). The application is two-group diffusion in an
MSRE-like r-z cylinder with axial slug flow, core plus plena (sections
4-5), for critical and subcritical transients driven by a control rod,
a local multiplication change and a step in fuel speed. Locators are
journal pages; PDF page = journal page - 1708.

## Model and assumptions

- Velocity field known (imposed by a circulating device), no feedback
  (pp. 1710-1711).
- Delayed neutrons as emissivities `E_i = lambda_i C_i chi_i/(4 pi)`
  (eq. (2), p. 1711).
- Section 4: diffusion, `G` groups, `R` families, axial slug flow
  `u(r, t) = u(z, t) e_z` (p. 1719); the speed differs between the core
  and the plena (p. 1723).
- For a subcritical reference the adjoint source is the fission cross
  section (p. 1712, p. 1729).

## Key equations

msrnoise notation, `s = i omega` where a frequency-domain form is
stated (the paper works in the time domain).

Precursor balance, general form (eq. (1), p. 1710), rewritten for the
concentration:

```
dC_i/dt + div(u C_i) = (delayed production of family i) - lambda_i C_i
```

General recirculation condition (eq. (3), p. 1711): on the inflow area
(`u.n < 0`) the inflowing delayed emission equals an integral over the
outflow area of the outflow at the earlier time `t - tau(r' -> r)`,
times `exp(-lambda_i tau(r' -> r))` and a flow (redistribution)
function `F(r' -> r)`. The recirculation time depends on the exit and
entry points. The adjoint condition (eq. (10), p. 1713) is its
transpose.

Precursor importance (eqs. (8)-(9), p. 1712): an energy-integrated
adjoint `C+_i` obeys
`lambda_i (int chi_i int N+) + u0 . grad C+_i - lambda_i C+_i = 0`.

Quasi-static amplitude equations (eq. (15), p. 1714):

```
dA/dt = alpha A + sum_i mu~_i G_i + S~
dG_i/dt = theta_i A - Lambda_i G_i
```

with the parameters of eq. (16) (diffusion form: eq. (28), p. 1721).
Here `Lambda_i` is a rate: the importance-weighted
`lambda_i e_i + div(u e_i)`, so the flow acts as an extra removal of
each family. With the shape frozen at the reference state, eq. (15)
reduces to the point model of Lapenta et al. 2001
([lapenta-2001-ane28](lapenta-2001-ane28.md)), p. 1714.

Two-group r-z model (eq. (22), p. 1719):

```
(1/v_g) dPhi_g/dt = div(D_g grad Phi_g) - Sigma_g Phi_g
    + sum_h [(1 - beta) chi_p,g nu_sigma_f,h + Sigma_{h->g}] Phi_h
    + S_g + sum_i lambda_i chi_i,g C_i
dC_i/dt = -lambda_i C_i + beta_i sum_h nu_sigma_f,h Phi_h - d(u C_i)/dz
```

Loop condition, a simplified eq. (3) (eq. (23), p. 1719):

```
u(0, t) C_i(0, r, t) = u(H, t - tau) exp(-lambda_i tau)
                       <C_i(H, ., t - tau)>_A
```

`<.>_A` is the average over the core cross section: the outflow is
fully mixed and re-enters uniformly, and the condition balances the
advective flux `u C`. The adjoint condition (eq. (26), p. 1720) sets
`C+_i(H, r)` to `exp(-lambda_i tau)` times the area average of
`C+_i(0, .)`. In the frequency domain and in 1-D with `u(0) = u(H)`,
eq. (23) is `C_i(0) = exp(-(lambda_i + s) tau) C_i(L)`.

Numerics (section 3, pp. 1714-1717): shapes recomputed `K` times per
transient by implicit Euler (eq. (17)), renormalized (eq. (18)),
amplitudes `G_i` updated to restore the loop condition (eq. (19)), and
two options for the amplitude derivatives (eqs. (20)-(21)). Space: a
discrete-volume scheme (p. 1723, citing Dulla et al. 2003b).

## Parameters and data

- Cylinder radius 71.2 cm, height 200.7 cm, "similar to MSRE"
  (p. 1722), including upper and lower plena (p. 1723).
- Two groups, six families; data of the MOST benchmark (Delpech et al.
  2003, p. 1723). The values are not printed. Families are numbered by
  increasing `lambda_i`.
- Hydraulics (p. 1723): core transit 8.4 s, each plenum 3.4 s, external
  loop 10.0 s; speed 19.7 cm/s in the core, 5.1 cm/s in the plena.
- Writer's arithmetic, not of record: 8.4 s x 19.7 cm/s = 165.5 cm and
  3.4 s x 5.1 cm/s = 17.3 cm, total 200.1 cm, close to the 200.7 cm
  height, so the height includes the plena. At four times the speed
  the whole circuit takes (8.4 + 2 x 3.4 + 10.0)/4 = 6.3 s, the period
  printed on p. 1727.
- Perturbations (pp. 1723-1731): control-rod step worth 5,038 pcm,
  compensated by a uniform multiplication change; speed step to four
  times nominal, -121 pcm (critical case, compensated); subcritical
  reference `k` = 0.97000; local multiplication increase 2,501 pcm
  (asymptotic power 5.2 `P0`); speed step in the subcritical case,
  -134 pcm (power factor 0.95).

## Results

- Fig. 1 (p. 1715): power after the rod step for `K` = 1 to 1000 shape
  updates; point kinetics (`K` = 1) underestimates the power
  (p. 1724). Figs. 2-3: flux and precursor shapes at 0.5 s.
- Figs. 4-9 (pp. 1717-1721): speed step in the critical core. Power
  oscillates with the circuit period (6.3 s) as the undecayed
  precursors return (p. 1727). Too few shape updates miss the phase of
  the oscillation. Fig. 9 shows precursor peaks in the slow plena
  (p. 1729).
- Figs. 10-16 (pp. 1722-1726): local multiplication step, subcritical.
- Figs. 17-22 (pp. 1727-1731): speed step, subcritical.

Reproducibility: time-domain, 2-D, region-dependent speed and data not
printed: not reproducible by msrnoise.

## Conventions

- Time domain; reactivities in pcm; `Lambda_i` and `mu~_i` are rates
  (1/s), not times.
- The area-averaged loop condition is written for the flux `u C`, not
  for `C`.

## Relevance to msrnoise

- Precursor transport in conservative form `div(u C)` with an axial
  slug flow: msrnoise's precursor row `(lambda_i + s) C_i + u dC_i/dx`
  for one constant `u`.
- msrnoise accepts one salt speed only. A region whose `u` differs from
  the root medium's raises `ValueError` (`flowing._region_tables`;
  AGENTS.md, "One salt speed"). The core-plena model of eq. (22)-(23)
  needs the `u C` interface condition that `docs/CONVENTIONS.md` lists
  as missing ("Per-region `u` waits for a `u*C` interface condition").
- msrnoise's loop is a single delay `tau` with return fraction `r`
  (`transport.loop_transfer`). The general eq. (3), a distribution of
  recirculation times with a flow function, would be a distributed
  delay. msrnoise has none; eq. (23) in 1-D is the msrnoise condition
  with `r = 1`.
- The speed step is a large-amplitude version of the perturbation of
  `perturbations.velocity_forcing`, whose loop time is not modulated;
  here the loop transit shortens with the speed.

## Cautions

- The weighting vector on p. 1719 prints its last precursor component
  in a different (calligraphic) font from the others; read it as the
  precursor adjoint `C+_R`.
- The circuit time 6.3 s (p. 1727) is described as the transit time in
  the circuit; from the hydraulic data it is the whole circulation at
  four times the speed (writer's arithmetic above), not the external
  loop alone.

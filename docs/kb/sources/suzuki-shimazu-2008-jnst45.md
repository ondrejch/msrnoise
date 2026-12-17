---
key: suzuki-shimazu-2008-jnst45
citation: N. Suzuki and Y. Shimazu, Reactivity-Initiated-Accident Analysis without Scram of a Molten Salt Reactor, Journal of Nuclear Science and Technology 45(6) (2008) 575-581
doi: 10.1080/18811248.2008.9711881
kind: journal
file: lit:pazsit/Reactivity Initiated Accident Analysis without Scram of a Molten Salt Reactor.pdf
pages: 8
relevance: low
topics: [msr-kinetics, point-kinetics, delayed-neutrons]
msrnoise: [transport, flowing]
---
## Scope

Safety study of unprotected step reactivity insertions (graphite
control rods) in FUJI-12, a 350 MWth graphite-moderated MSR with the
MSBR fuel salt, at hot zero power and at full power. It uses an r-z
two-group diffusion simulator with thermal-hydraulics and an external
loop (section III). Its value here is a six-group U-233 delayed-neutron
set, the core and loop transit times, and a lumped circulating-fuel
point model for the reactivity bias. The DOI is printed on the
publisher's cover page (PDF page 1). Locators are journal pages;
journal page = PDF page + 573.

## Model and assumptions

- r-z model: core radius 200 cm, height 400 cm, radial and axial
  reflectors 50 and 60 cm, plena 2.5 cm each (Fig. 2, p. 577).
- Two-group diffusion solved by the stiffness confinement method with a
  time step of 0.01 s; six delayed groups; precursors computed "in each
  mesh" from the local flux (p. 577). Whether the precursors move with
  the salt inside this r-z model is not described.
- Outer loop divided into 140 equal-volume nodes for the salt
  temperature; heat removal held constant during transients (p. 577).
- Nuclear data from SRAC95 (PIJ cell calculations, JENDL-3.2,
  107 groups); kinetic parameters from a 3-D CITATION calculation
  (p. 577).

## Key equations

The reactivity bias of circulation comes from a lumped point model
(eqs. (1)-(3), p. 578), restated with `s = i omega`:

```
dn/dt = ((rho_0 - beta)/l) n + sum_i lambda_i C_i
dC_i/dt = (beta_i/l) n - lambda_i C_i - C_i/tau_C
          + exp(-lambda_i tau_L) C_i(t - tau_L)/tau_C
rho_0 = sum_i beta_i [1 - lambda_i/(lambda_i + (1 - exp(-tau_L lambda_i))/tau_C)]
```

In the frequency domain the precursor line is
`(lambda_i + s + (1 - exp(-(lambda_i + s) tau_L))/tau_C) C_i =
(beta_i/l) n`. Eq. (3) is algebraically the `rho_fluid` of SSM 2009:38
eq. (3) ([pazsit-2009-ssm2009-38](pazsit-2009-ssm2009-38.md)), the same
well-mixed core model.

Salt density (the second eq. labeled (3), p. 579):
`rho(g/cm^3) = 3.752 - 0.00068 (T - 273)`, `T` in K.

## Parameters and data

Table 2 (p. 577), delayed neutron constants:

| i | beta_i | lambda_i (1/s) |
| --- | --- | --- |
| 1 | 2.34171e-4 | 1.25964e-2 |
| 2 | 8.18020e-4 | 3.34000e-2 |
| 3 | 6.92913e-4 | 1.30706e-1 |
| 4 | 7.97878e-4 | 3.03222e-1 |
| 5 | 1.57349e-4 | 1.23167e+0 |
| 6 | 9.61766e-5 | 3.13831e+0 |

Their sum is 2.7965e-3 (writer's sum, not of record). The paper calls
them core-averaged kinetic parameters from CITATION (p. 577); whether
they are adjoint-weighted is not stated.

- Table 3 (p. 577): fuel temperature -0.00295%dk/k/K, graphite
  temperature +0.00130%dk/k/K, void 0.091%dk/k/%void.
- Table 4 (p. 578): rod worths 0.186, 0.344, 0.486%dk/k (0.644, 1.235,
  1.737 $) for one, two, three rods.
- Table 5 (p. 579): temperature 0.07, xenon 0.10, entrained gas 0.02,
  fuel circulation 0.04%dk/k (sum 0.23, p. 579).
- Transit times: core 28.5 s, external loop 8.1 s (p. 579); bias
  `rho_0` = 0.04%dk/k. Writer's recomputation from Table 2 with eq.
  (3): 0.0398%dk/k (scratch, not of record).
- Table 1 (p. 576): 350 MWth, 150 MWe; core radius/height 2.0/4.0 m;
  graphite 70 vol%; heat exchanger and loop data; primary loop length
  7.2 m at 1.2 m/s; salt LiF-BeF2-ThF4-UF4 with 16.0, 12.0 and
  0.22 mol% for the last three; inlet/outlet 840/980 K (Cautions on the
  layout of the last rows).

## Results

- Fig. 3 (p. 579): zero power, steps of one and two rods; the two-rod
  pulse reaches about four times rated power (p. 579). Fig. 4 (p. 580):
  fuel temperatures, below 1200 K even with three rods (p. 579).
- Figs. 5-6 (p. 580): full power; the two-rod pulse is about 27 times
  rated power, and the maximum temperature exceeds 1200 K for about
  250 s (p. 579).
- Section V (p. 581): limits from Hastelloy-N creep (1060 K inlet,
  1200 K outlet).

Not reproducible by msrnoise: nonlinear time-domain transients with
feedback.

## Conventions

- Reactivity in %dk/k and in dollars; time domain only.
- `l` is the neutron lifetime of the point model (p. 578).

## Relevance to msrnoise

- Table 2 is a printed six-group U-233 delayed set with a matching core
  and loop transit, usable for illustrative flowing cases (it is not a
  shipped material).
- Lumped versus distributed precursor transport: msrnoise's
  `transport.precursor_operator` with a single cell of length `L`
  gives `(lambda + s + (u/L)(1 - H)) C`, `H = r exp(-(lambda + s)
  tau)`, which is the frequency-domain precursor line above with
  `r = 1`, `tau = tau_L`, `L/u = tau_C` (writer's observation from the
  code at base `cb88993`). More cells give the distributed balance
  `(lambda + s) C + u dC/dx` that msrnoise solves.

## Cautions

- Table 1's value column is offset by one row at the end: "Volume in
  Reactor" has no value, "Total Volume" shows 15.7 m^3, "Flow Rate"
  20.2 m^3 and "Temperature Inlet/Outlet" 0.55 m^3/s and 840 K/980 K.
  Read as: volume in reactor 15.7 m^3, total volume 20.2 m^3, flow rate
  0.55 m^3/s, 840/980 K. Writer's check, not of record: 28.5 s x 0.55
  m^3/s = 15.7 m^3 and 8.1 s x 0.55 m^3/s = 4.5 m^3 (15.7 + 4.5 =
  20.2), consistent with the transit times quoted as volume over flow
  rate (p. 579).
- Table 4: the dollar values imply a delayed fraction of 0.289% for
  one rod and 0.279-0.280% for two and three (writer's ratios); the
  Table 2 sum is 0.280%. The one-rod row is inconsistent.
- Two equations are numbered (3) (pp. 578 and 579).
- The text gives the void coefficient as 0.091 dk/k/%void (p. 579)
  and Table 3 as 0.091%dk/k/%void.
- The conclusions (p. 581) speak of rod "withdrawals" where the
  analysis is of insertions (graphite rods add reactivity, p. 577).
- The inlet limit is 1060 K in section V and 1050 K in the conclusions
  (both p. 581).

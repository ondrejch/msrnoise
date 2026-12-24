---
key: laureau-2017-ned316
citation: A. Laureau, D. Heuer, E. Merle-Lucotte, P.R. Rubiolo, M. Allibert, M. Aufiero, Transient coupled calculations of the Molten Salt Fast Reactor using the Transient Fission Matrix approach, Nuclear Engineering and Design 316 (2017) 112-124
doi: 10.1016/j.nucengdes.2017.02.022
kind: journal
file: lit:wp5/Laureau et al. - 2017 - Transient coupled calculations of the Molten Salt Fast Reactor using the Transient Fission Matrix approach.pdf
pages: 13
relevance: high
topics: [tfm, msr-kinetics, delayed-neutrons]
msrnoise: [tfm (operator; kernels; modes), TFM-C, P8, flowing, docs/TFM_NORMALIZATION_ORIENTATION.md 12.8, docs/TRIGA_OPENMC_TFM.md (Methodology alignment)]
---
## Scope

The paper applies the transient fission matrix (TFM) to the Molten Salt
Fast Reactor (MSFR). The matrices are precomputed with a modified Serpent
and coupled to an OpenFOAM RANS model of the fuel circuit (Sections 2-4,
pp. 113-117). An interpolation model carries the temperature feedback
on the matrices (Section 2.5, pp. 114-115). The authors check it against
direct Serpent-OpenFOAM calculations on a 2-D case (Section 4.4,
p. 117). They then run load following, overcooling and
reactivity-insertion transients (Section 6, pp. 118-123). There are no
measured data. Locators are journal pages; PDF page = journal page - 111.

## Model and assumptions

- The matrices come from one criticality calculation in a modified
  Serpent. Each fission source neutron carries its birth cell `j` and a
  delayed flag. Prompt and delayed fission-neutron production is scored
  in every cell `i`, together with the neutron lifetime weighted by that
  production (Section 2.2, p. 113).
- There are four production matrices: born with the prompt or the
  delayed emission spectrum (`chi_p`, `chi_d`), times prompt or delayed
  production (`nu_p`, `nu_d`). There is one time matrix, `T_pp`, the
  mean prompt-to-prompt time response from `j` to `i` (p. 113). The
  delayed emission spectrum is a single spectrum; precursor families
  enter only through fractions in the kinetics (Eq. (3), p. 114).
- The kinetics uses one global effective prompt lifetime `l_eff`
  (Eq. (1), p. 113). The prompt-neutron vector loses neutrons at the rate
  `N/l_eff` (Eqs. (2)-(3), p. 114).
- OpenFOAM transports the precursors, using the source term from the
  neutronics (Section 4.2, p. 116). Eq. (3) as printed has no
  advection term.
- The power density is taken proportional to the fission-neutron
  production, released at the fission site (Section 4.2, p. 116).
- The interpolation assumes the system changes negligibly within one
  generation. The MSFR effective neutron lifetime is about 1 us (p. 114).
  Three matrix sets are used: the reference, a modified density
  (linear contribution) and modified cross sections (Doppler,
  logarithmic), each for a homogeneous change (p. 114).
- The TFM mesh has 3600 tetrahedral cells imported from OpenFOAM; the
  CFD mesh has 87,000 cells. The model is 1/16 of the reactor (one
  recirculation loop) with symmetry boundaries (Section 4.2, p. 116;
  Fig. 4, p. 117). Each Serpent calculation runs 2.5e9 neutrons, for a
  reactivity standard error below 1 pcm (Section 4.1, p. 116).
- Neutronics steps (about 1 us) run inside thermal-hydraulics steps
  (about 1 ms), within the OpenFOAM outer iterations (Section 4.3,
  pp. 116-117; Fig. 5, p. 117).
- A reactivity insertion multiplies every fission matrix by one constant
  (Section 6.3, p. 122).

## Key equations

Notation: `G_yx` stands for the paper's `G_{chi_y nu_x}`. The born type
`y` comes first (`p` prompt-born, `d` delayed-born) and the production
type `x` second. In msrnoise notation (`docs/TFM_NORMALIZATION_ORIENTATION.md`,
12.2) `G_yx[i, j]` is `G_x^(y)[d = i, b = j]`. Production type `x = p`
is our type 0, `x = d` the sum of our families.

- Matrix element (Section 2.1, p. 113; Fig. 2, p. 114):
  `G_yx[i, j]` = expected type-`x` production in cell `i` per type-`y`
  source neutron created in cell `j`. The rows are destinations and the
  columns are sources; Fig. 2 labels the element `g_{i<-j}`. The element
  is conditional per source neutron, so it compares with our
  `G = M diag(1/s)`, never with the joint `M`.
- Prompt eigenpair (Section 2.3, p. 113): `G_pp N_p = k_p N_p`. The
  importance `N*_p` is the eigenvector of `G_pp^T`.
- Effective prompt lifetime (Eq. (1), p. 113):
  `l_eff = N*_p^T (G_pp o T_pp) N_p / (N*_p^T G_pp N_p)`, where `o` is
  the elementwise product. The denominator equals `k_p N*_p^T N_p`.
  In our notation this has the form of `Lambda_c^op` (12.4),
  `psi^T (sum_i G_i o T_i) x0 / (psi^T G x0)`, restricted to the
  prompt-born-to-prompt block and its Perron pair. Our `Lambda_TFM` is
  `Lambda_c^op / k`. So `l_eff` corresponds to `Lambda_c`, with no
  division by k, not to `Lambda_TFM`.
- Kinetics (Eqs. (2)-(3), p. 114), time domain, with the matrices
  interpolated at each time:
  `dN/dt = G_pp N/l_eff + G_dp sum_f lambda_f P_f - N/l_eff`,
  `dP_f/dt = (beta_f/beta_0) [G_pd N/l_eff + G_dd sum_f' lambda_f' P_f'] - lambda_f P_f`.
  Here `N(t)` is the prompt-neutron vector and `P_f(t)` the family-`f`
  precursor vector.
- Frequency-domain restatement (ours, not in the paper; `exp(+i omega t)`,
  `s = i omega`, small perturbation of a critical state). Let `B_p` be
  the prompt-born births and `e_f = lambda_f dP_f` the family-`f`
  delayed births. Then
  `B_p = G_pp F(s) B_p + G_dp sum_f e_f` and
  `e_f = H_f(s) (beta_f/beta_0) [G_pd F(s) B_p + G_dd sum_f' e_f']`,
  with `F(s) = 1/(1 + s l_eff)` and `H_f = lambda_f/(lambda_f + s)`.
  This is the msrnoise born-type operator (12.2) with the `pooled`
  grouping and these choices:
  - `F = 1/(1 + s l_eff)` on the prompt-born columns, for every
    production type;
  - `F = 1` on the delayed-born columns, so a delayed neutron's own
    flight takes no time;
  - `G_f^(h) = (beta_f/beta_0) G_hd`;
  - no `1/k`.
- Interpolation (Eqs. (4)-(7), pp. 114-115):
  - "begin" `g_ij = g_ij(T_j)` (Eq. (4)) and "end" `g_ij = g_ij(T_i)`
    (Eq. (5));
  - the absorption deficit `lack_j = sum_i a_ij^begin - sum_i a_ij^end`,
    from the absorption matrix `A` (p. 115);
  - the rebalanced absorption
    `a_ij = a_ij^end + lack_j |T_j - T_i| a_ij^end / sum_i |T_j - T_i| a_ij^end`
    (Eq. (6));
  - the rebalanced fission matrix
    `g_ij = g_ij^end + lack_j |T_j - T_i| g_ij^end / sum_i |T_j - T_i| a_ij^end`
    (Eq. (7)). The denominator is absorption-based, so the total
    absorption per emitted neutron is conserved.
- Thermal hydraulics (Eqs. (8)-(10), p. 116): incompressible RANS with
  the realizable k-epsilon model and Boussinesq buoyancy, and an energy
  equation whose source is the fission power.

## Parameters and data

- Reference MSFR (Table 2, p. 118):
  - thermal power 3000 MWth;
  - mean fuel-salt temperature 975 K, mean heating in the core 100 K;
  - salt LiF-ThF4-233U (77.5-20-2.5 mol%), total salt volume 18 m^3;
  - total fuel-salt cycle 4 s;
  - total feedback coefficient -8 pcm/K.
- Salt properties at 975 K (Table 3, p. 118):
  - kinematic viscosity 2.46e-6 m^2/s;
  - dilatation 2.14e-4 1/K;
  - Pr 16, turbulent Pr 0.85;
  - density 4125 kg/m^3, specific heat 1594 J/(kg K).
- `beta_eff` at nominal power is 124 pcm against a physical fraction of
  310 pcm. The long-lived families circulate through the whole circuit
  (Section 5.2, p. 118).
- Interpolation test (Table 1, p. 116; Fig. 3, p. 115):
  - setup: a 1-D 200 cm slab of MSFR salt, with 900 K, 1200 K and
    1000 K zones of 50, 100, and 50 cm, and a pulse released at 55 cm.
    The matrices were computed at 900 K, with a variation to 1200 K
    (p. 114);
  - change in k: reference 1174 +- 2 pcm; begin 1358 +- 2 (+15.6%);
    end 1354 +- 2 (+15.4%); rebalanced 1222 +- 2 (+4.1%).
- 2-D validation case (Section 4.4, p. 117):
  - setup: a 2 m x 2 m square at 1 GW/m, surface heat-extraction
    coefficient 1e6 W/(K m^2), buoyancy from a fuel expansion of
    2e-4 1/K, temperatures 900-1350 K;
  - result: the reactivity change is in error by about 2% at 1 GW/m
    (Fig. 7, p. 118).

## Results

All transient results are figures (Figs. 9-15, pp. 119-123), with values
quoted in the text.

- Load following: a 33% change of the nominal power in 60 s, 2 to
  3 GW and 3 to 2 GW, driven by the intermediate-fluid temperature. The
  neutronic power follows the extracted power within about 1 s
  (Section 6.1, Fig. 9, p. 119).
- Instantaneous overcooling (Section 6.2.1, Fig. 10, p. 120; Fig. 11,
  p. 121):
  - initial powers 2 GW, 100 MW, 10 MW, and 1 kW;
  - from 100 MW the margin to prompt criticality falls to 15 pcm, with
    a power rise by a factor of about 30;
  - below 10 MW the reactor goes prompt critical. Peak powers are
    3.3 GW from 10 MW and 20 GW from 1 kW, with fuel heating of only
    0.1 and 2 K over 0.02 s.
- Overcooling ramps of 1-128 s from 1 kW (Section 6.2.2, Fig. 12,
  p. 121): at 16 s the reactor is still slightly prompt critical
  (1.5 GW, 0.3 K in 0.1 s); above 32 s it is not.
- 1000 pcm inserted in 1 s (Section 6.3.1, Figs. 13-14, p. 122):
  7.5 GW at 0.1 s and 13.5 GW at 1 s, a 350 K rise at about 1.5 s,
  and an oscillation near 3 s from the fuel circulation.
- 1000-6000 pcm inserted in 1 s (Section 6.3.2, Fig. 15, p. 123): only
  6000 pcm is prompt critical, and oscillations appear from 4000 pcm.

msrnoise cannot reproduce any of these. They are nonlinear 3-D
transients coupled to CFD. `msrnoise.time_domain` steps 1-D finite-volume
diffusion in time, with temperature feedback and its product terms;
`msrnoise.synthesis` makes records of a given spectrum, not transients;
the TFM takes a prescribed fuel flow (`operator.flow`) and stays a
small-signal, frequency-domain operator; and `fv2d` has a recirculating
r-z flow, also without time stepping. There is no CFD, no interpolation of
TFM matrices in temperature, and no time stepping of a TFM or of a 2-D or
3-D system.

## Conventions

- Time domain throughout; no Fourier transform and no spectra. Under
  msrnoise's `exp(+i omega t)`, the exponential loss `N/l_eff` becomes
  the kernel `1/(1 + s l_eff)` (restatement above).
- Matrix orientation: the row is the destination `i` and the column the
  source `j` (p. 113; Fig. 2, p. 114). This is our `(dest, born)`.
- Type subscripts: born type (emission spectrum) first, production type
  second (p. 113). tRAPID orders them the other way
  ([mascolino-haghighat-2024-nse198](mascolino-haghighat-2024-nse198.md)).
- Normalization: the elements are per source neutron. Eqs. (2)-(3) carry
  no `1/k`. The steady state is the coupled solution at fixed power and
  mean temperature, with the delayed source normalized by
  `sum_f lambda_f P_f` (Section 5.2, p. 117).
- Reactivity is in pcm and feedback in pcm/K. `l_eff` is a lifetime,
  not divided by k.

## Relevance to msrnoise

- This is the TFM that msrnoise's born-type operator generalizes. Our
  `pooled` grouping has their four blocks
  (`docs/TFM_NORMALIZATION_ORIENTATION.md`, 11.5).
- Mismatches with msrnoise's TFM conventions:
  - Delayed-born flight time is zero in Eqs. (2)-(3). We give
    delayed-born neutrons the element kernel (born-type independence,
    12.6). A Laureau-type variant therefore needs a born-type-dependent
    `F`, which our operator does not have.
  - Prompt-born kernel: one exponential with a global mean `l_eff`,
    where we use element kernels per `(d, b)` (12.5).
  - Family split: one global `beta_f/beta_0` on one delayed production
    matrix, where we have per-family production tallies `G_f^(h)[d, b]`.
  - Normalization: no `1/k`, where we divide by the computed Perron root
    (12.2).
  - Time parameter: `l_eff` is the prompt block with no `1/k`, where our
    `Lambda_TFM` covers all blocks and is divided by k (12.4).
  - Flow: precursors are advected by the CFD. Our static-fuel TFM emits
    in the birth bin (`H_f`; 12.2); with `operator.flow` it takes a
    prescribed flow network on its bins (`msrnoise.tfm.flow`), not a
    computed flow field. The diffusion solvers advect precursors in 1-D
    (`flowing`) and in a recirculating r-z flow (`fv2d`).
  - Code: Serpent, where we use OpenMC. The coefficient source is of the
    same kind, an eigenvalue run with birth tags, consistent with our
    `MeshBornFilter` route.
- Their reactivity insertion (all matrices x constant) corresponds to
  our `production_scaling` mode with `types='all'` and a uniform shape,
  applied as a ramp rather than a small signal.
- Power proportional to production (p. 116) matches the production
  normalization in `docs/CONVENTIONS.md`.
- The temperature interpolation (Eqs. (4)-(7)) has no counterpart in our
  TFM. msrnoise's feedback (`msrnoise.feedback`, `msrnoise.density_void`)
  acts on the diffusion solvers through linear coefficients.
- Check of `docs/TFM_NORMALIZATION_ORIENTATION.md` 12.8: every Laureau
  entry is confirmed. One nit: the paper prints Greek `beta_f/beta_0`
  (p. 114), not `b_f/b_0`.

## Cautions

- `beta_f` and `beta_0` in Eq. (3) (p. 114) are not defined in this
  article. Reading them as the family share of the delayed fraction is
  our inference.
- The `beta_eff` method is only cited (Laureau et al. 2015, Ann. Nucl.
  Energy 85), not restated (Section 2.3, p. 113).
- The text layer drops minus signs and exponents, as in Table 2's
  feedback coefficient, the exponents of Table 3, and "us". The values
  above were read from the page images.
- The 2-D validation case is defined in Laureau (2015), the PhD thesis
  (p. 117), not here.

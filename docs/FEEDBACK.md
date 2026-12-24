# Reactivity feedback and the closed-loop noise kernel (`msrnoise.feedback`)

> The MSRE cases with a 9.4 s core transit correspond to 981 gpm on the
> model's core salt, not to the reactor's 1200 gpm.

Card TASK-20261027-03 P1 (branch `feedback-p1`, implementation commit
`e71c9c7`, from master `f2fb0d9`; tip `b2d1c74`; merged into master at
landing-20261028, `513b2f9`). The module adds temperature
feedback on reactivity to the frequency-domain noise simulators of
`msrnoise.noise_sim`: a thermal model of the core (salt and graphite
temperatures, the salt carrying its temperature through the core and the
external loop), reactivity channels through the cross sections, and the
closed-loop kernel `K[omega, detector, mode]` of the coupled
neutronics-thermal system. It is a library only: no command line, no
schema, no YAML case, and `run_noise` is unchanged (a `feedback:` block
for it is phase P2 of the card, not built). Pointer, 2026-10-29: P2 (branch
`feedback-p2`, `f64435c`; on master since `1167567`) built the block;
section 11. Since P2b (`8221209`, 2026-10-29) its inlet-temperature mode
has a noise source (sections 5.5 and 11.6). Pointer, 2026-11-05: P3
(section 12) steps the model in time and P4 (section 13) holds the runs of
record at power. The statements of this file about P1 stay as written.

The zero-feedback limit is preregistered: with every reactivity
coefficient exactly 0.0 the neutron kernel is `noise_sim.kernel`'s,
returned unchanged, bit for bit (section 5.3). `run_case`, `run_tfm`,
`run_noise` and `verify_review` outputs are bitwise those of master
`f2fb0d9` (check R-2, section 7).

Status of the numbers below. The preregistered tolerances are the card's.
The "development value" columns of section 7 come from the development
runs (`00runs/tmp/TASK-20261027-03/P1/implementer/1/smoke/*.log`, scripts
beside them). They are scratch values, not of record. The values of record
are those of the committed tests (`tests/test_feedback.py`,
`tests/test_feedback_routes.py`), listed in section 7.1 with their run
files.

## 1. Why a feedback model

The shipped solvers are zero-power models: the steady state is critical,
the response is linear about it, and nothing feeds the power change back
on the reactivity (`noise_sim` module docstring; every `describe()` says
"first-order linear response; no feedback"; those statements stay true of
those modules). Two consequences motivate this module.

1. **Unbounded toward DC.** A critical system with delayed neutrons has a
   pole at omega = 0: the transfer from a reactivity input to the power
   grows like 1/omega as omega falls (`analytical.g_uniform_1g` is
   `-phi0/(s (1/v + nu_sigma_f sum_i beta_i/(lambda_i + s)))`). A measured
   at-power spectrum does not do this: a power rise heats the fuel, the
   negative temperature coefficient lowers the reactivity, and the loop
   restores the power. In the lumped form of one input and one feedback
   path with transfer `H`, the closed-loop transfer is `G = G0/(1 + G0 H)`,
   which stays bounded as `G0 -> infinity` (it tends to `1/H`).
2. **Divergence at large amplitude.** In the time-domain amplitude ladder
   of TASK-20261025-03 a zero-mean multiplicative perturbation of a
   critical base adds a positive power-weighted mean reactivity at second
   order. Its worst case (C2, advected absorption, 10 rad/s, ladder step
   k = 1) is +0.400 $ (beta_eff 0.002547), growth 0.0570/s, against the
   discrete inhour root 0.0573/s (card TASK-20261027-03, Verified facts
   F12, citing `docs/TIME_DOMAIN.md` section 12.1 on branch
   `oc/time-domain`, not landed; the owner ruled 2026-10-27 to record it
   as model response). With feedback, a large perturbation settles at a
   shifted power instead. The time-domain extension is phase P3 of the
   card (section 12); this module supplies the linear kernel that it
   reproduces.

**The MSR-specific part.** In a solid-fuel reactor the fuel temperature
is local. In a circulating-fuel reactor the salt carries its temperature
through the core and around the loop, so the temperature change that
feeds back at position x at time t was produced upstream at an earlier
time. The feedback therefore has a delay set by the transit time, and a
return path through the loop: the salt leaving the core re-enters it after
the loop time `tau_L`, attenuated by the fraction `r_T`. The loop time
sets the time scale of the MSRE dynamics, whose loop is about 25 s
(Kerlin, Ball, Steffy, Nucl. Technol. 10 (1971): core transit 8.46 s plus
external primary transit 16.73 s, Table I, p. 122). The two
sum to 25.19 s, whose angular frequency is 0.2494 rad/s, close to the
0.24 rad/s at which the theory of their Fig. 13 shows a dip (Kerlin, Ball,
Steffy, Buckner, Nucl. Technol. 10 (1971) p. 113; the sum and the
frequency are the card's arithmetic, not the papers'). The model here does
not claim to reproduce those measurements (section 9).

## 2. Thermal model (D1-D3)

A thermal node `j = 0 .. n_T - 1` is a contiguous block of cells `N_j` of
length `l_j` and weight `w_j = l_j/L`. Per node, two unknowns in K: the
salt temperature deviation `T_j` and the graphite temperature deviation
`Gamma_j`. Node choices (`ThermalModel.nodes`):

| `nodes` | partition |
| --- | --- |
| `1` | one node, the lumped core (well-mixed: outlet = node) |
| `'cells'` | one node per cell: 1-D advected salt temperature |
| a tuple of edges in cm | general; edges `0 = x_0 < ... < x_n = L`, each on a cell face within 1e-12 L |

Inputs (totals for the whole core): the steady fission power `P0` (W), the
salt heat capacity in the core `M_f` and the graphite heat capacity `M_g`
(J/K), the salt-graphite conductance `hA` (W/K), the fraction `gamma` of
the power deposited in the salt, and the loop return fraction `r_T` in
[0, 1]. A flowing system has `Wc = M_f u/L` (W/K), so the steady core
rise is `P0/Wc`. A stagnant system has no flow; it needs a sink
conductance `K_s > 0` (W/K) to a coolant held at its steady temperature.
The rows (harmonic convention `exp(+i omega t)`, `s = i omega`):

```text
w_j M_f s T_j     = gamma dP_j - Wc (T_j - T_{j-1}) - w_j hA (T_j - Gamma_j)
                    [stagnant: - w_j K_s T_j, and no Wc term]
w_j M_g s Gamma_j = (1 - gamma) dP_j + w_j hA (T_j - Gamma_j)
T_{-1} = r_T exp(-s tau_L) T_{n_T - 1} + dT_in      (loop, tau_L = loop_time_s)
T_{-1} = dT_in                                       (open inlet; r_T unused)
```

With `nodes='cells'` on a uniform mesh, `Wc/(w_j M_f) = u/dx`: these are the
first-order upwind rows, the same semi-discrete scheme as the precursor
rows of `transport.precursor_operator` (so the scheme is one in both
domains; the exact cell transfer of `gamma_noise`'s `'plug_linear'` has no
time-domain form and is not used, owner default OQ-4). The loop factor is
written `r_T exp(-i omega tau_L)` in `feedback`; `transport.loop_transfer`
refuses a non-decaying exponent and cannot be reused.

Rows are stored in rate form: each salt row of node `j` is divided by the
node heat capacity `w_j M_f`, each graphite row by `w_j M_g`, so the
unknowns are in K and the entries in 1/s (`feedback.SCALING` states this in
every record). The power `dP_j` is defined in section 3.

## 3. Power and reactivity channels (D2, D4)

**Power (D2).** Instantaneous fission power, proportional to production,
with no decay heat unless `FeedbackModel.decay_heat` is set (optional, off
by default; [AT_POWER.md](AT_POWER.md), section 4) and no gamma transport.
With the unit-production
`phi0` of every `noise_sim` system, the node power deviation is

```text
dP_j / P0 = (1/Pi0) sum_{i in N_j} sum_g [ nu_sigma_f,g dphi_g,i
                                          + dnu_sigma_f,g,i phi0_g,i ] dx_i,
Pi0 = sum_i sum_g nu_sigma_f,g phi0_g,i dx_i.
```

The linear model drops the product `dnu_sigma_f dphi`. The second term is
the feedback's (and a fission mode's) direct power term.

**Production form (default).** In every cell of node `j`, every group,

```text
dnu_sigma_f,g = nu_sigma_f,g (alpha_s T_j + alpha_g Gamma_j),   dsigma_a = 0.
```

A uniform production scaling multiplies k exactly, so a uniform
temperature change `dT` gives `k = k0 (1 + alpha dT)` and `alpha = d rho/dT`
at `dT = 0` on any system, flowing or stagnant, with no calibration, where
`rho = 1 - k(0)/k(dT)` is taken relative to the system's own base
(section 5.7). With `rho = 1 - 1/k` the derivative is `alpha/k0`, and the
FV `k0 - 1` of the 512-cell systems C2, C3, and `tZ` is 7.8e-7 to 8.9e-7
(test record `margins_native.xml`, property `cal1`: 8.851e-7, 8.841e-7, and
7.806e-7). The coefficients `alpha_s` (salt) and `alpha_g` (graphite) are
in 1/K (`ProductionChannels`). The cross-section changes enter the block as
a `fission` mode does: prompt-only fission, `(1 - beta_h)` with the
medium's `chi_prompt` on the neutron rows, and the births `beta_ih` on the
precursor rows (`perturbations.fission_forcing`; AGENTS.md numerics rule 1).

**Derivative form (option).** Per group
`dsigma_a,g = a_s,g T + a_g,g Gamma` and
`dnu_sigma_f,g = f_s,g T + f_g,g Gamma`, in 1/(cm K) (`DerivativeChannels`;
each a scalar or one value per group). The constructor
`density_channels(beta_V_per_K, shares, system)` builds the salt entries
from a volumetric expansion coefficient `beta_V` (1/K):
`dX_g = -beta_V s_X,g X_g dT_s` for `X` in `sigma_a` and `nu_sigma_f`, `X_g`
the system's critical value, `s_X,g` the salt share in [0, 1] (`'sigma_a'`
required, `'nu_sigma_f'` default 1.0), no graphite terms.

No leakage (diffusion-coefficient) channel exists in
`density_channels`; `density_void.SaltExpansion` adds one (section 20).

**The medium as given is the at-power medium (D5, owner default OQ-12).**
The system's cross sections are taken as those at the at-power
temperatures, made critical by the existing scan; the derivatives are
constants; the axial variation of the steady temperatures does not enter
the cross sections. The steady state is therefore the existing one, and
`P0` alone sets the power-to-temperature gain. A self-consistent at-power
steady state is out of scope (section 9).
A self-consistent at-power state, for a flowing system, is the library
`msrnoise.at_power` ([AT_POWER.md](AT_POWER.md), section 1); `kernel` here
does not use it, and D5 stays the default. The comparison was rerun
with that state and decay heat (AT_POWER.md, section 5); the rerun is
reported and draws no verdict on the MSRE or on E1.

## 4. The AP-toy parameters (D10)

The fixtures and the runs of record of later phases use an "AP-toy" set
taken from the MSRE values of Kerlin, Ball, Steffy, Nucl. Technol. 10
(1971), converted to SI (1/degF = 1.8/K; conversions are the
card's arithmetic, not the paper's):

| quantity | value | source (locator) |
| --- | --- | --- |
| P0 | 8.0e+6 W | p. 119 (8 MW) |
| core rise `dT_core` | 22.222 K (40 degF) | p. 119 (1170 to 1210 degF) |
| `Wc` | 3.6e+5 W/K | `P0/dT_core` |
| `M_f` | `Wc L/u` (1.8e+6 J/K on the 100 cm, 20 cm/s slabs) | derived |
| `M_g` | 6.444e+6 J/K | Table I p. 122: 3.58 MW s/degF |
| `hA` | 3.6e+4 W/K | Table I: 0.02 MW/degF |
| `gamma` | 0.934 | Table I: fraction of power in the fuel |
| `alpha_s` | -8.712e-5 /K | Table I, 235U: -4.84e-5 /degF |
| `alpha_g` | -6.66e-5 /K | Table I, 235U: -3.70e-5 /degF |
| `r_T` | 0 (runs of record); 0, 0.5, 1 (fixtures) | owner default OQ-5 |
| stagnant | `M_f` 1.8e+6 J/K, `K_s` 3.6e+5 W/K | toy |

A point of caution recorded with the card: Table I's fuel heat capacity
in the core, 4.19 MW s/degF, over the 8.46 s transit gives `W c_p` of
0.495 MW/degF and a core rise of 16.2 degF at 8 MW, against the 40 degF of
p. 119. The toy honors the 40 degF rise and the transit; the discrepancy is
unresolved here (phase P5a of the card, owner default OQ-19). These are toy
values on a toy slab, not an MSRE model.

## 5. The closed-loop kernel (D6)

### 5.1 The augmented system

With `z = (dx, theta)`, `theta = (T, Gamma)` (K), at one omega:

```text
[ A(omega)   B_T      ] [dx   ]   [ b_m   ]
[ -P         T(omega) ] [theta] = [ b_T,m ]
```

`A` is the open-loop block (`flowing.coupled_block`, or
`operators.noise_block` for a stagnant system); `B_T theta` is the forcing
of the cross-section change of the temperatures on `phi0`; `P` is the
linear map from `dx` to the node power rates (the fraction map times
`gamma P0/(w_j M_f)` or `(1 - gamma) P0/(w_j M_g)`); `T(omega)` the thermal
rows of section 2 including the feedback's direct power term; `b_m` the
`noise_sim` forcing of the mode; `b_T,m` the mode's direct power term (a
fission mode) or the inlet row (inlet mode). `K` is read from `dx` by the
`noise_sim` detector rows, so the orientation and units are the
`noise_sim` kernel's.

### 5.2 Two routes

| `route` | method |
| --- | --- |
| `'augmented'` (of record) | one `splu` of the sparse augmented block per omega, every mode solved with it, and each solution refined by one step of fixed-precision iterative refinement on the same factors |
| `'loop'` | the loop algebra on one `splu` of the open-loop block: `X_m = A^-1 b_m`, `X_T = A^-1 B_T`, dense `S = T + P X_T`, `theta = S^-1 (b_T,m + P X_m)`, `dx = X_m - X_T theta` |

For the lumped node and one channel, route `'loop'` is the familiar
`G = G0/(1 + G0 H)`. Route `'loop'` forms a dense `S` and `X_T` with one
column per temperature unknown, so with `nodes='cells'` it is slow (the
development timing below); it is the independent second assembly, not the
production route.

Refinement is part of route A (a post-results decision; the definition
fixed, the value changed): see section 8.1. B-1 below is judged on the
refined solution.

Development timing (smoke run, 2 threads while a suite ran; not of
record; `smoke/timing.log`): on the shipped 512-cell flowing cases, 61
omegas, 6 modes, route A takes 0.62 s (1-G, `nodes=1`), 0.77 s (1-G,
`'cells'`), 0.94 s and 1.11 s (2-G); route `'loop'` takes 0.58 s and 0.90 s
at `nodes=1` and 17.58 s and 20.77 s at `'cells'`.

### 5.3 The zero short-circuit

When every reactivity coefficient is exactly 0.0 (`FeedbackModel.is_zero`),
the neutron kernel is `noise_sim.kernel`'s, returned unchanged (bitwise),
the inlet-temperature mode gives `K` exactly 0, and the temperatures
solve `T(omega) theta = b_T,m + P X_m` alone. The record says
`zero_short_circuit`. A test hook `_force_augmented=True` runs the chosen
route anyway, to compare it with the short-circuit (check Z-2).

### 5.4 Outputs

`kernel(...)` returns the `noise_sim.kernel` keys (`K` the closed-loop
kernel; `y0`, the band flags and the advected flags as `noise_sim`;
`backward_error` (F, M), componentwise against the augmented block, or in
the short-circuit `noise_sim`'s against the open-loop block, 0.0 for an
inlet mode), plus

| key | content |
| --- | --- |
| `K_open` | `noise_sim.kernel`'s `K` (0 for an inlet mode) |
| `dT_salt`, `dT_graphite` | (F, M, n_T), K per unit mode amplitude |
| `dT_outlet` | (F, M), the last node's salt temperature, K |
| `power` | (F, M), `dP/P0` of the whole core per unit amplitude |
| `thermal_backward_error` | (F, M), the same measure over the thermal rows |
| `thermal_above_omega_res`, `thermal_omega_res` | the flag and its basis (5.6) |
| `feedback`, `response`, `record` | the description and the record |

`return_states=True` adds `states` (F, M, N + 2 n_T), each mode's
`z = (dx, theta)` as the route solved it. Every result carries a record:
inputs, the D3 scaling, the route and what was used, the flags and the
environment (Python, numpy, scipy, msrnoise, machine, thread variables).

### 5.5 The inlet-temperature mode

`inlet_temperature_mode(name)` is an inlet salt temperature deviation
`dT_in`, 1 K per unit amplitude, entering the first salt node's row with
`Wc/(w_0 M_f)` per K. It exists for flowing systems only (a stagnant
system raises). Its `K` is in the detector's unit per K.

Through `run_noise` the mode carries a noise source (card P2b): the one-sided
density of `dT_in` in K^2/Hz is its diagonal entry of `S_q`, and `dT_in` is
added after the loop return, `T_in = r_T T_out(t - tau_L) + dT_in`
(`docs/NOISE_OUTPUT.md`, section 14.10). The library function is unchanged.

### 5.6 The thermal flag (D7)

`thermal_omega_res(system, feedback)` gives

```text
omega_T = sqrt(2 eps u^2 / (dx_max L)),   eps = 2e-2,
```

where `dx_max` is the largest node length: the angular frequency at which
the exponent `omega^2 dx L/(2 u^2)` of the single-pass upwind damping
`exp(-omega^2 dx L/(2 u^2))` of the salt temperature (its fractional
amplitude loss, about `1 - exp(-eps)`) reaches eps. `thermal_above_omega_res` is `omega > omega_T` for
a flowing system with two or more nodes, and None otherwise (the lumped
node, a stagnant system). On the shipped 512-cell slab (100 cm, 20 cm/s) it
is 0.905 rad/s (card, D7). It is a single-pass estimate: recirculation
(`r_T > 0`) can exceed it near loop resonances. A planning probe found
2.08e-2 at 0.5 rad/s on 512 cells with `r_T = 1`, below the flag's
omega (probe `p2_thermal`, scratch, not of record). The `noise_sim` band
and advected flags pass through unchanged.

### 5.7 Reactivity coefficients

`reactivity_coefficients(system, feedback)` returns the uniform-temperature
reactivity per channel, as a check on a channel set. On a flowing system
it takes central differences at +-1 K of the finite-volume `k` from
`surrogate.lambda_mode` (the system's mesh, critical medium, faces and
loop), with `rho(dT) = 1 - k(0)/k(dT)` and
`alpha = (rho(+1 K) - rho(-1 K))/2`; on a stagnant system it is analytic,
`d ln k/dT = f/nu_sigma_f - a/sigma_a`. `surrogate` is imported inside the
function, since the module's import list does not otherwise include it
(section 8.2).

The returned `method` text names the model's own terms. The salt
expansion clause (section 20.1) appears only when some part of the
channels is a `SaltExpansion` with `beta_V_per_K` not 0.0. The void
clause (section 20.3) appears only when some part is a `VoidChannels`
with `c_T` not 0.0; a zero part moves nothing and adds no clause (card
TASK-20261201-01, PL3-D1, commit `a0b3c7b6`; before it, the part's type
alone added the clause; the numbers are unchanged). The void clause names the
four cross sections it moves: `sigma_a`, `nu_sigma_f`, `D`, and
`scatter`. Only the flowing uniform-medium branch writes these two
clauses; the stagnant branch (analytic text) and the `CellSystem`
branch (per-cell text) never do. A
production-channel-only model gets the base text of its branch, plus
the thermal-window clause (R4a2f, graphite channel in the window's
cells only) when a window is set, on the flowing and `CellSystem`
branches. The coefficients are unchanged by this wording.

### 5.8 Separate heat transport (card TASK-20261027-03 P7, D13)

By default one salt speed `system.u` and one loop time `loop_time_s` set
both the precursor residence and the heat transport: `Wc = M_f u/L`, and the
loop entry of the thermal block uses `tau_L = loop_time_s`. The opt-in
keyword fields `ThermalModel(..., heat_speed_cm_s=u_h,
heat_loop_time_s=tau_h)` give the salt temperature its own speed and
external loop time. Precursors keep `system.u` and `loop_time_s`, so a
sensitivity can lengthen the precursor residence with `M_f` and `Wc` held.
With the option set (library code, `feedback._setup`):

1. `Wc = M_f u_h/L`, the flow rates are `Wc/(w_j M_f)`, and the thermal
   loop entry takes `tau_L = tau_h`.
2. `thermal_omega_res` (section 5.6) takes `u_h` in place of `u`.
3. A plant's residence sum (section 16.2) is checked against `tau_h`, with
   the same relative tolerance 1e-9, not against `loop_time_s`.
4. `describe()` gains `heat_speed_cm_s`, `heat_loop_time_s` and
   `heat_transport`; the derived record gains `heat_speed_cm_s`,
   `heat_loop_time_s`, `precursor_speed_cm_s` and `precursor_loop_time_s`.
   Without the option none of these keys exists.

The advected mode shapes of `noise_sim.advected()` still ride `system.u`,
the precursor speed, not `u_h`.

The neutron block, `noise_sim`, `flowing` and `config` are not changed;
there is no YAML key, and `run_noise` has no way to set the option.

Refusals (`ValueError`, naming card P7, D13):

- only one of the two fields set, or either field not finite and > 0
  (each must be finite and > 0);
- a stagnant system, or an open inlet (`loop_time_s` None);
- `FeedbackModel.decay_heat` not None (a salt-carried family would need a
  choice of carrier speed and loop);
- `msrnoise.time_domain` (`_build_augmented`; the thermal loop entry shares
  the precursor loop and its ring index);
- `msrnoise.at_power.solve`, `at_power.kernel` and
  `at_power.augmented_block` (the at-power state takes
  the salt temperature at the system speed and loop);
- `run_noise.loop_return`.

These refusals keep the option out of YAML, `run_noise`, `time_domain`,
and `at_power`, as card TASK-20261027-03 proposed in its question OQ-58
(not planned; a later phase would need a schema key and a time-domain ring
buffer for the heat loop). The owner accepted that default with the card's
other defaults before any result (2026-11-30, "Accept all defaults";
declined: "Accept, but no src/ change", "Hold P7"); the
`run_noise.loop_return` refusal applies it.

Defaults are unchanged: with both fields None every path, array and record
is as before, and the zero short-circuit of section 5.3 still holds. This
section records the option only; the runs that use it are phase P7b and are
not described here.

### 5.9 The thermal window and per-cell systems (card TASK-20261201-01 R4a1, R4a2)

Two opt-ins extend sections 5.1 to 5.8. Both leave every default path,
array and record unchanged, and neither is available from YAML.

**Per-cell systems (R4a1, D1).** A `noise_sim.CellSystem` (`docs/NOISE_OUTPUT.md`
section 21) is accepted by `kernel` (routes A and B), `thermal_block`,
`augmented_block`, `thermal_omega_res` and `reactivity_coefficients`.
The open block is `flowing.coupled_block_arrays` of the per-cell arrays.
The power map, `Pi0`, the production channels, the feedback forcing and a
mode's direct power term read each cell's critical `nu_sigma_f` and
`chi_prompt`:

    dnu_sigma_f,g,i = nu_sigma_f,g,i (alpha_s T_j + alpha_g Gamma_j),

`j` the node of cell `i`. Only `ProductionChannels` apply.
`DerivativeChannels`, `density_channels` and `FeedbackModel.decay_heat`
raise a `ValueError` naming the card, as do the consumers listed in
`docs/NOISE_OUTPUT.md` 21.3.

**The thermal window (R4a2, D2).** `ThermalModel(..., window_cm=(a, b))`,
keyword only, `None` by default, needs the separate heat transport of
section 5.8 (both `heat_speed_cm_s` and `heat_loop_time_s`; its refusals
apply). The thermal nodes then span `[a, b]` only:

1. `a` and `b` lie on cell faces within `NODE_EDGE_RTOL` L (1e-12 L),
   `0 <= a < b <= L`; the window holds at least one cell.
2. `nodes` is `1`, `'cells'` (the cells inside the window) or edges that
   start at `a` and end at `b`, strictly increasing on cell faces.
3. The weights are `w_j = l_j / sum_k l_k` over the window, and
   `Wc = M_f u_h / (b - a)`; the flow rates are `Wc/(w_j M_f)`,
   `tau_L = heat_loop_time_s`. `thermal_omega_res` takes `b - a` and the
   largest node length.
4. Out-of-window cells (R4a2f): the cells below `a` are attached to node
   0 and the cells above `b` to the last node, for their salt only. Their
   whole fission power (the neutron part, the feedback's direct part and a
   mode's direct part) goes into that end node's salt at
   `P0/(w_j M_f)` per unit power fraction. They have no graphite share
   and no graphite channel, so no graphite feedback; their salt channel
   reads that end node's `T`. A uniform salt `dT` gives `alpha_salt`
   exactly, a uniform graphite `dT` gives the window part of
   `alpha_graphite` (`reactivity_coefficients` applies the same masked
   channels), and every fission watt is deposited. Inside the window
   every rule above holds.
5. The derived record gains `window_cm`, `window_length_cm`,
   `cells_attached_below`, `cells_attached_above`,
   `power_fraction_attached_below`, `power_fraction_attached_above`,
   `attachment`, and since R4a2f `attached_deposit` (`'salt: the whole
   fission power, no graphite share'`), `graphite_channel` (`'window
   cells only'`) and `cells_with_graphite` (the count of window cells).
   `channel_derivatives_per_cm_K` of a window `NoiseSystem` carries
   `graphite_channel`; a `CellSystem` writes no such key, its per-cell
   graphite arrays are masked instead.
   `thermal_block` gains `power_input_attached` (2 n_T, n_T): `P0/(w_j
   M_f)` on the salt rows of the end nodes, zero elsewhere, with
   `power_input` for the window cells only. `describe()` gains
   `window_cm` and `window_attachment`. Without a window none of these
   keys exists.

`window_cm=(0, L)` equals the heat option alone. Further refusals
(`ValueError`, naming `WINDOW_CARD`, `card TASK-20261201-01 R4a2, D2`):
`window_cm` without the heat transport, a pair not of finite reals or not
`0 <= a < b`, an edge off a cell face or outside `[0, L]`, a window with
no cell, and node edges that do not start at `a` and end at `b`. The
stagnant, open-inlet, decay-heat, `time_domain` and `at_power` refusals
are those of section 5.8.

Energy balance (decided 2026-12-01, after the first result; a change of
the preregistered check CA2-3): the original check
compared the outlet salt temperature change at omega = 1e-8 rad/s with
the closed-form DC value `P0/Wc` times the power fraction, with no
storage term, to 1e-10 relative. It missed by 3.2e-7 in a
development check, since the graphite and salt stores
(`M_g/hA` = 180 s, salt transit 8.46 s) are not empty at that omega
(development figures, not of record). The check
now includes the stored-heat term `omega (M_f sum_j w_j T_j + M_g sum_j
w_j Gamma_j)`, with the bound unchanged at 1e-10; a development
check met it at 2.3e-14, not of record. The owner's words were
"Add storage term, keep 1e-10"; declined: "Change the fixture instead"
and "Both".

Amendment R4a2f (a defect of R4a2, fixed 2026-12-01). R4a2 put the
attached cells' graphite share into the end node's graphite. That node
exchanges heat with its salt at `w_0 hA`, which shrinks with the node
length, so a fixed power through it drove `Gamma_0 - T_0` up as the mesh
refined, and the graphite feedback the attached cells read grew with it:
the at-power gain did not converge. Energy was still conserved, so the
balance check did not see it. Owner decision (2026-12-01, original: the
attached share split by `gamma` into both end-node rows): out-of-window
cells deposit in the end node's salt only. The owner's words were
"(a) Salt only outside"; declined: "(c) Salt-only plena cells" and "(a)
now, (c) as a check". The rule is exact on the inlet side; on the outlet
side the attached power enters the last node instead of leaving after
it, an O(w_last) difference (w_last the last node's weight) that
vanishes as the mesh is refined. The lesson: a node conductance that
shrinks with `dx` must not carry a fixed source. Mesh refinement at
power with nonzero feedback is the test for it.

Energy balance with feedback near DC (owner decision 2026-12-01, after
the first result, "Route A near DC"). With R4a2f the energy check
of CA2-3 is repeated with nonzero feedback coefficients on routes A and
B at omega = 1e-8, 1e-2, and 1 rad/s, each balance within 1e-10 of its
largest term. At 1e-8 rad/s it is judged on route A (`route='augmented'`,
the refined direct solve and the default); route B (`route='loop'`) is
reported there with its backward error and stays judged at 1e-2 and
1 rad/s. Original: both routes judged at every frequency. Declined:
"Bound by B's own error" and "Fix route B first". On the fixture TS-1-F
at 1e-8 rad/s route B missed 1e-10 (1.3e-8 and 5.3e-8), while its own
backward error there was already 3.2e-8 before the fix and 6.9e-8 with
no window (development figures, not of record).

With the masked channel, a uniform graphite `dT` on the S10 case reads
0.9698 of E1's `alpha_graphite` (development probe, not of record). The
graphite coefficient is rescaled per built system by phase R4a3 (owner
decision 2026-12-01); this section does not rescale it.

This section records the options only; the runs that use them are phase
R4a4 and are not described here.

## 6. API

```python
from msrnoise import feedback, noise_sim
```

| name | purpose |
| --- | --- |
| `ThermalModel(power_W, salt_heat_capacity_J_per_K, graphite_heat_capacity_J_per_K, conductance_W_per_K, salt_power_fraction, loop_return_fraction_T=0.0, sink_conductance_W_per_K=None, nodes=1, plant=None, *, heat_speed_cm_s=None, heat_loop_time_s=None, window_cm=None)` | D1-D3; `plant` since P6b (section 16.2); the two heat fields since P7a1, both or neither (section 5.8); `window_cm` since R4a2, needs them (section 5.9) |
| `noise_sim.cell_system(state, *, verified_band_rad_s, name=None)` | R4a1: the `CellSystem` that the functions below take with `ProductionChannels` (section 5.9; `docs/NOISE_OUTPUT.md` 21) |
| `PlantReturn(mixing_s, hot_leg_delay_s, ..., air_capacity_rate_W_per_K)` | P6b, D12: the frequency-dependent loop return; `response(omega, Wc)`, `transfer(omega, Wc)`, `describe()`, `residence_sum_s`, `q` (section 16.2 lists the 16 fields) |
| `ProductionChannels(alpha_salt_per_K, alpha_graphite_per_K)` | default channels |
| `DerivativeChannels(sigma_a_salt_per_cm_K, sigma_a_graphite_per_cm_K, nu_sigma_f_salt_per_cm_K, nu_sigma_f_graphite_per_cm_K)` | option, scalars or per group, default 0.0 |
| `density_channels(beta_V_per_K, shares, system)` | salt expansion to `DerivativeChannels` |
| `FeedbackModel(thermal, channels)` | `is_zero`, `describe()` |
| `inlet_temperature_mode(name)` | the inlet mode |
| `augmented_block(system, feedback, omega, modes=None)` | the block `matrix`, its parts `A`, `B_T`, `coupling`, `T`, `power_map`, and with `modes` the `rhs` |
| `thermal_block(system, feedback, omega)` | `T(omega)`, `power_input`, `inlet_input`, `power_input_attached` (window only) |
| `thermal_omega_res(system, feedback, eps=2e-2)` | D7 |
| `kernel(system, feedback, modes, detectors, omega_rad_s, *, route='augmented', return_states=False)` | the closed-loop kernel |
| `reactivity_coefficients(system, feedback)` | section 5.7 |

Example (a development call, not a record):

```python
from msrnoise import config
case = config.load_case("configs/cases/t1_flowing_slab_1g.yaml")
sys_ = noise_sim.system_from_case(case)
th = feedback.ThermalModel(8.0e+6, 1.8e+6, 6.444e+6, 3.6e+4, 0.934, nodes="cells")
fb = feedback.FeedbackModel(th, feedback.ProductionChannels(-8.712e-5, -6.66e-5))
out = feedback.kernel(sys_, fb, modes, detectors, omega_rad_s)
```

The modes are `noise_sim` modes plus the inlet mode; the detectors are the
`noise_sim` detectors. Refusals (`ValueError`, cause named; check R-1):
non-finite or negative inputs, heat capacities <= 0, `gamma` or `r_T`
outside [0, 1], a stagnant system without `K_s > 0` (and `K_s` on a flowing
system), an inlet mode on a stagnant system, node edges not on cell faces
or not increasing, a derivative array of the wrong group count, `nodes`
other than 1, `'cells'` or edges, an unknown route, and omega <= 0. A plant adds its own refusals
(construction values, `loop_return_fraction_T` not exactly 0.0, a stagnant
system or open inlet, a residence sum off `loop_time_s` by more than
1e-9 of it, a singular or non-finite solve; section 16.2), and
`msrnoise.time_domain` refuses a plant.

## 7. Checks (preregistered by the card)

Every tolerance below is fixed by the card; `C = 10`, `eps = 2^-52`, and
`kappa_1` is that of the matrix the route factors, from its dense
double-precision inverse (owner rule 2026-10-13, AGENTS.md, near the
critical 1/omega pole). "Bound" below is the tolerance. The development
values are from the smoke runs on the refined route A (r2 logs where two
exist), and are not of record; section 7.1 gives the values of record. The fixtures are the card's: `tS`
(stagnant 1-G, 100 cm; 16, 64 and graded 32 cells), `tN1`/`tN2` (flowing
1-G/2-G, 100 cm, loop 8 s, r = 1), `tZ` (zero-flux/reflecting, loop 2 s,
r = 0.9), `tO` (open inlet), and the shipped cases C1-C4
(`configs/cases/t1_*.yaml`).

| id | what is checked | reference | tolerance | development value |
| --- | --- | --- | --- | --- |
| Z-1 | zero limit, production and derivative forms, both node choices, C1-C4 and the three `configs/noise/` systems | `noise_sim.kernel` | bitwise (`K`, `y0`, `backward_error`, band and advected flags); inlet `K` exactly 0 | bitwise on all (`z1.log`) |
| Z-2 | route A forced through the augmented block at zero | `noise_sim` state `dx_open` | `10 kappa_1(A_aug) eps ||dx_open||` | worst 3.03e-2 of the bound (`z1.log`) |
| PK-1 | stagnant uniform 1-G, point kinetics with lumped feedback (D11 below): `K`, node temperatures and power; 16, 64 and graded 32 cells, both node choices, all channel settings, omega 1e-5 to 1e+3 rad/s | D11 in 50-digit mpmath | `10 kappa_1(A_aug) eps |w|^T |dx_PK|` for `K`; `10 kappa_1 eps max|dT_PK|` for temperatures and power | worst 2.29e-2 of the bound (`pk1_r2.log`; 1.13e-2 before refinement, `pk1.log`) |
| PK-2 | D11 itself | `analytical.g_uniform_1g` at `Q = 0`; D11 closed forms | 1e-13 relative | 4.04e-16 and 5.74e-17 (`pk1_r2.log`) |
| RT-1 | route A, B and a 50-digit solve of the same augmented matrix (route C); `tS`, `tN1`, `tN2`, `tZ` at 16 cells, `nodes` 1 and `'cells'`, `r_T` 0 and 0.5, omega 1e-4 to 1e+2 rad/s, production and derivative forms | route C (mpmath); route B assembled in the test from `noise_sim.mode_responses` and a test-written thermal matrix | A: `10 kappa_1(A_aug) eps ||dx_C||`; B: the card's first-order bound | A state 2.06e-3 and kernel 2.05e-3 of the bound; the module's own `'loop'` route 2.02e-4 of the card's B bound (`rt1.log`; the card's B is test-assembled, so this is the module route, not the test's) |
| FX-1 | closed loop on 512-cell C2, C3, C4, `tZ` with `nodes=1`, `r_T` 0 and 1, absorption 1/cm group 0, relative fission, inlet mode, omega 1e-4 to 1e+3 rad/s | route-B loop algebra over open-loop columns from `flowing.propagating_reference_cell_averages` (exact) | `max_g |K_FV - K_ex|/|K_ex| <= 2e-2` where `R_c est <= 2e-3`; other pairs reported "reference not resolved" | 431 of 431 judged pairs pass, worst 5.82e-3; 1 pair unresolved (C4, 1e-4 rad/s, derivative form, absorption mode, `R_c` 1.9e+6) (`fx1_r2.log`, `.json`) |
| T-1 | thermal block alone, prescribed exact power (uniform, `1 + x/L`, `cos(pi x/L)`), `r_T` 0, 0.5, 1, open inlet and `tau_L` 0 and 8 s, 128 to 1024 cells and graded 512, omega 1e-4 to 1 rad/s | exact thermal solution (graphite eliminated), written in the test | ratio `e_512/e_1024` in [1.8, 2.2] (first order) where `e_1024 >= 1e-9`; `e_1024 <= 3e-2`; `nodes=1` closed form 1e-12 relative | 130 judged; ratio [1.975, 2.005]; `e_1024` max 2.23e-2; `nodes=1` 3.28e-14 (`t1.log`) |
| CAL-1 | `reactivity_coefficients` against the channel coefficient | `alpha` of the production channels | `|alpha_FV/alpha - 1| <= 1e-6` | C2 7.58e-9, C3 7.56e-9, `tZ` 7.57e-9 (`cal1.log`) |
| B-1 | componentwise backward error of every route-A solve of PK-1 and FX-1 | the augmented block | 1e-10 flowing, 1e-12 stagnant | flowing worst 1.18e-15 (`fx1_r2.log`; 1.16e-9 before refinement, `fx1.log`), stagnant worst 7.7e-16 (`pk1_r2.log`) |
| FL-1 | `thermal_above_omega_res` equals D7 on every FX-1 and T-1 system and omega; the `noise_sim` flags pass through | D7 | exact | agrees on the T-1 systems (uniform and graded `'cells'`) (card execution record) |
| R-1 | refusals listed in section 6 | none | `ValueError` naming the cause | 45 refusals, all `ValueError` (`r1.log`, 45 lines and 45 entries in `r1.json`; the card's execution record says 44) |
| R-2 | nothing else changed | base tree `f2fb0d9` | `git diff --stat` lists only P1 paths; the four `run_case` cases, V5 and V9 `run_tfm` cases, the three `configs/noise/` configs bitwise equal | 259 of the 268 `.npz` members in 10 files bitwise equal; the other 9 are the `source_sha256` members, which differ by construction (the source tree differs); 19 JSON files equal after removing the listed fields: 9 `manifest.json`, 9 `resolved_config.json`, and `verify_review/verification.json` (`r2/compare.json`) |

### 7.1 Values of record

The values of the committed tests at the head `b2d1c74`, from the test
records under `00runs/tmp/TASK-20261027-03/P1/test-author/`: `r1fix/new_leg.xml`
(native SkylakeX) and `r1fix/haswell_leg.xml` (forced Haswell), the default
leg, which holds the check values below unless a row names another file;
`1/margins_native.xml` and `1/margins_Haswell.xml` (the full leg at
`fea7d53`, the same values at the head for the rows that cite them; the
head's full leg was not rerun on Haswell); `1/probe/p2_rt1.log` and
`1/probe/p4_t1.log`. For the checks the tests do not tabulate, the
development runs of the first phase run are cited
(`implementer/1/smoke/*_r2.log`, `cal1.log`, `r1.log`;
`implementer/1/r2/compare.json`). "Of bound" is the error divided by the
check's tolerance.

| id | value of record | file |
| --- | --- | --- |
| Z-1 | bitwise on every combination; inlet `K` exactly 0 | `smoke/z1.log` |
| Z-2 | worst 3.13e-2 of bound native, 3.26e-2 Haswell (full leg; the default leg gives 2.44e-2 and 2.31e-2) | `1/margins_*.xml`; `r1fix/new_leg.xml`, `haswell_leg.xml` (`z2_worst_err_over_bound`) |
| PK-1 | worst 2.289e-2 of bound native, 2.288e-2 Haswell; the derivative-fission, density, and absolute-fission cases (`pk1x`) 2.68e-3 native, 3.07e-3 Haswell | `r1fix/new_leg.xml`, `haswell_leg.xml` (`pk1_worst_err_over_bound`, `pk1x_worst_err_over_bound`) |
| PK-2 | 4.0e-16 and 5.7e-17 | `smoke/pk1_r2.log` |
| RT-1 | route A 2.06e-3 of bound native, 1.82e-3 Haswell; route B (test-assembled) 1.33e-2, 1.31e-2; the module's `'loop'` route 5.16e-3 of the card's B bound native and 4.96e-3 Haswell (the development value of `rt1.log`, 2.02e-4, is the same route's smoke figure); the test covers the absolute and the advected fission modes at the head | `r1fix/new_leg.xml`, `haswell_leg.xml` (`rt1_*_worst_over_bound`) |
| FX-1 | worst 5.82e-3 on both kernels; the one unresolved pair (C4, 1e-4 rad/s, derivative form, absorption mode) is reported, not judged; 431 of 432 pairs judged (4 systems, 2 channels, 2 `r_T`, 3 modes, 9 omega), which the test counts per group as 108, 216, 107, and 108 judgments for C2, C3, C4, and `tZ` (`fx1_judged_groups`; C3 has 2 groups) | `1/margins_*.xml` (`fx1_worst`, `fx1_judged_groups`); `r1fix/new_leg.xml`; `smoke/fx1_r2.log` |
| T-1 | `e_1024` max 2.23e-2; ratio `e_512/e_1024` in [1.975, 2.005] (uniform), [1.935, 2.006] (graded); 128/256 in [1.906, 2.022], 256/512 in [1.951, 2.011]; the graded inlet profile `e_1024` 6.66e-2 (reported, not judged), ratios 1.936 to 2.000; `nodes=1` 3.3e-14 | `1/margins_*.xml`; `r1fix/new_tests.xml` (`t1_inlet_graded_*`); `probe/p4_t1.log`; `smoke/t1.log` |
| CAL-1 | C2 7.58e-9, C3 7.56e-9, `tZ` 7.57e-9 | `smoke/cal1.log`; `1/margins_native.xml` (`cal1`) |
| B-1 | flowing worst 1.18e-15 native, 1.14e-15 Haswell; stagnant worst 7.7e-16; the reported backward error agrees with the exact measure within 4.0e-3 of its rounding bound | `1/margins_*.xml` (`b1_*_max`); `r1fix/new_tests.xml` (`be_exact_worst_diff_over_bound`) |
| FL-1 | exact on the T-1 systems | `smoke/t1.log` |
| R-1 | 45 refusals, all `ValueError` naming the cause | `smoke/r1.log`, `r1.json` |
| R-2 | 259 of 268 members bitwise equal, the 9 others the `source_sha256` members; 19 JSON files (9 manifests, 9 resolved configs, 1 verification record) equal after scrubbing | `r2/compare.json` |

The pair count 431 is that of `smoke/fx1_r2.log`; the margin records give
the worst value and the per-group judgment counts.
Mutants: the card preregisters MF1-MF12. The tests add 22 of their own
(MF13-MF24 with MF20a and MF20b, and MT1-MT9, 34 in all); all 34 are killed
and the control passes (`test-author/1/PROGRESS.md`). Nineteen further
mutants are all killed at the head
with the control passing (`test-author/r1fix/mut/kill_matrix.tsv`).

The reference D11 (point kinetics with lumped feedback), written in our
notation, for the stagnant uniform 1-G system, where every cell follows
the same 0-D system at `s = i omega`: with `p = dphi/phi0`,
`c_i = dC_i/(nu_sigma_f phi0)`, `f = dnu_sigma_f/nu_sigma_f`,
`a = dsigma_a/nu_sigma_f`, `Lambda = 1/(v nu_sigma_f)`,

```text
(s Lambda + beta) p - sum_i lambda_i c_i = -a + (1 - beta) f + q_src/(nu_sigma_f phi0)
(lambda_i + s) c_i - beta_i p            = beta_i f
(M_f s + K_s + hA) T - hA Gamma          = gamma P0 (p + f)
(M_g s + hA) Gamma - hA T                = (1 - gamma) P0 (p + f)
f = f_mode + alpha_s T + alpha_g Gamma + (f_s T + f_g Gamma)/nu_sigma_f
a = a_mode + (a_s T + a_g Gamma)/nu_sigma_f
```

For production channels this reduces to
`p/a_mode = -(1 - Q)/((1 - Q) D - N Q)` (absorption mode) and
`p/f_mode = N/((1 - Q) D - N Q)` (fission mode), with
`D = s Lambda + sum_i beta_i s/(lambda_i + s)`,
`N = 1 - sum_i beta_i s/(lambda_i + s)` and
`Q = [alpha_s, alpha_g] M_th^-1 P0 [gamma, 1 - gamma]^T`,
`M_th = [[M_f s + K_s + hA, -hA], [-hA, M_g s + hA]]`. `Q = 0` gives
`analytical.g_uniform_1g`.

The full tests are `tests/test_feedback.py` and
`tests/test_feedback_routes.py` (helpers `tests/feedback_exact.py`), written
from the card, with the preregistered mutants MF1-MF12
(each must make a criterion fail). Interpretation rules fixed with the
card: an FX-1 failure at omega >= 0.1 rad/s on a pair whose open-loop FV
error also exceeds 2e-2 stops for the owner (the FV's error, not the
feedback's); below 0.1 rad/s the open-loop error is no comparator and a
failure is the closed loop's; route B failing while route A passes stops
for the owner; a PK-1 failure only on the graded mesh is a cell-weight
defect; Z-1 is bitwise and any difference is a defect.

## 8. Decisions made at implementation

These are recorded as the card's execution record gives them (rulings of
2026-10-27 on judgment calls made during implementation; no tolerance
changed).

1. **One refinement step in route A.** The definition fixed by the card:
   route A is one `splu` of the augmented block solved per mode; the check
   B-1 bounds the componentwise backward error by 1e-10 (flowing) and
   1e-12 (stagnant). The first implementation (plain LU solution) gave a
   worst flowing backward error of 1.16e-9, in the last precursor rows of
   the inlet mode at 1000 rad/s, with temperatures in K beside neutron and
   precursor deviations many orders smaller (development value,
   `fx1.log`). Ruling, 2026-10-27: the route does one step of
   fixed-precision iterative refinement with the same `splu` factors; the
   bound is unchanged. New result: worst 1.18e-15 over the same pairs
   (`fx1_r2.log`; also 3.5e-15 to 7.7e-16 on the stagnant PK-1 solves,
   `pk1.log` and `pk1_r2.log`). The code states the refinement; B-1 is
   judged on the refined solution, and the plain-LU value stays in this
   record.
2. **Lazy import of `surrogate`.** The card's `reactivity_coefficients` needs
   `surrogate.lambda_mode`, though `surrogate` is outside the module's
   import list; it is imported inside that function only (ruling,
   2026-10-27).
3. **CAL-1's reading of rho.** Fixed before any run: `rho = 1 - k(0)/k(dT)`,
   relative to the system's own FV-critical base. The variant
   `rho = 1 - 1/k` would give 8.8e-7 against the same 1e-6 bound on the
   card's systems C2, C3 and `tZ` at 512 cells (development value,
   `smoke/cal1.log` and the development notes; a what-if, not of record).
   Those three do not distinguish the readings; the committed test adds the
   16-cell fixtures `tZ` and `tN1`, whose FV `k0 - 1` is 4.640e-5 and
   2.802e-5 (`test-author/1/margins_native.xml`, property `cal1`), and does
   (mutant MF22 is killed there; `test-author/1/PROGRESS.md`).
4. **Mutants MF7, MF9, MF23 at one node.** They equal the real code at
   `nodes=1`, since the first node is the last; their killer is RT-1 route B
   or T-1 on `'cells'`, not FX-1 (ruling, 2026-10-27).

## 9. Limits and what is not claimed

Limits of the model, as built:

1. **Upwind thermal rows (OQ-4).** The salt temperature is carried by
   first-order upwind rows (the ratio of errors on halved meshes is 1.975
   to 2.005 in the development record, `t1.log`), with numerical damping
   `exp(-omega^2 dx L/(2 u^2))` per pass. Above
   `omega_T` (5.6) the thermal response is flagged, not verified.
   Recirculation can exceed the flag near loop resonances; the largest
   thermal-block error in the development record is 2.23e-2 (1024 cells,
   cosine power, `r_T = 1`, `tau_L = 8` s, 1 rad/s).
2. **Decay heat only as an option; the MSRE fraction is not modeled.** The
   power is the fission power at the instant unless the optional
   `decay_heat` of `FeedbackModel` (phase P4 of TASK-20261111-01, off by
   default; [AT_POWER.md](AT_POWER.md), section 4) is set. The delayed
   power fraction of the MSRE (0.0564, Kerlin et al. Table I) is not
   modeled (card phase P6, OQ-11).
3. **No plant dynamics.** The heat exchanger, secondary loop and radiator
   are not modeled: the loop is a pure delay with a return fraction
   `r_T` (OQ-5; runs of record use `r_T = 0`, an ideal heat exchanger).
   Since P6b (branch `feedback-p6b`, `ef907f4`) an opt-in
   `PlantReturn` replaces the pure delay in the frequency domain
   (section 16.2); without it this limit stands as written, and the
   time domain never has a plant.
4. **One speed, uniform media.** The `noise_sim` systems: 1-D slabs
   (flowing 1-G and 2-G with `reflecting` or `zero_flux` faces, open inlet
   or loop; stagnant 1-G reflecting), one salt speed, uniform media.
5. **Linear.** Frequency domain, first order. The bilinear terms and a
   settled power shift are phase P3 (time domain, section 12), not part of
   this module.
6. **Constant coefficients.** No axial variation of the steady
   temperatures in the cross sections (D5), no leakage (D) channel, no
   void, pressure, or flow-rate feedback.
   (Salt expansion with a leakage channel: section 20, DV1.)
   (`msrnoise.at_power` solves the axial variation as a state,
   [AT_POWER.md](AT_POWER.md), section 1; the kernel does not use it.)
7. **Near the pole.** The open-loop systems are ill conditioned near the
   critical 1/omega pole. The checks against exact references keep the
   `C kappa_1 eps` rule and, for FX-1, report "reference not resolved"
   where the cancellation ratio is large (one pair in the development
   record).

What is not claimed:

1. No comparison with measured MSRE frequency responses is made or
   claimed (card phase P5, reported only, not built). Pointer, 2026-11-09:
   P5c made and recorded that comparison, for a one-dimensional MSRE
   model and not for the AP-toy slabs (section 15); the statement here
   stays as written for the module of phases P1 to P4. The comparison was
   rerun with the at-power state and decay heat (AT_POWER.md, section 5);
   the rerun is reported and draws no verdict on the MSRE or on E1. The AP-toy
   parameters are an MSRE-flavored toy on a 100 cm slab, not a model of
   the reactor; the loop dip and the oscillation periods of the 1971
   papers are not reproduced here.
2. No claim that the closed-loop kernel describes any measured at-power
   spectrum; it is verified against exact references of the same
   mathematical model (point kinetics, an exact flowing response, an
   exact thermal solution, a 50-digit solve), not against data.
3. No large-amplitude or settled-power result in this module: its kernel
   is the linear one. The time-domain stepper of P3 is in section 12; the
   ladder rerun at power is phase P4 (section 13, branch `feedback-p4`).
4. `run_case`, `run_tfm`, `noise_field`, `modal`, `gamma_noise`, and
   `synthesis` take no feedback option; `noise_sim`'s "no feedback"
   statements remain true of it. Pointer, 2026-10-29: `run_noise` takes
   one since P2 (section 11); at P1 it took none.
5. The two coefficients are inputs; no value here is a derived or fitted
   property of a reactor.

## 10. Literature

Parameters and locators only; the reports are public (copies in the openmsr
msr-archive; not distributed).

1. T. W. Kerlin, S. J. Ball, R. C. Steffy, "Theoretical Dynamics Analysis of
   the Molten-Salt Reactor Experiment", Nucl. Technol. 10 (Feb. 1971), from
   p. 118: p. 119 (8 MW, fuel inlet 1170 degF and outlet 1210 degF), p. 120
   (core of two salt lumps and one graphite lump; about 7 % of the heat
   generated in the graphite), p. 122 Table I (235U / 233U coefficients,
   generation times, delayed fractions, heat data, and transit times), p. 126
   Fig. 8 (power-to-reactivity response at 0, 1, 5 and 8 MW).
2. T. W. Kerlin, S. J. Ball, R. C. Steffy, M. R. Buckner, "Experiences with
   Dynamic Testing Methods at the Molten-Salt Reactor Experiment", Nucl.
   Technol. 10 (Feb. 1971) 103-117: p. 113 Fig. 12 (natural periods versus
   power) and Fig. 13 (8 MW gain and phase against theory).

The existing kb cards on the MSRE reports are
[robinson-fry-1969-ornltm2318](kb/sources/robinson-fry-1969-ornltm2318.md),
[fry-1968-ornltm2315](kb/sources/fry-1968-ornltm2315.md) and
[kataoka-1982-pne9](kb/sources/kataoka-1982-pne9.md); the cards for
items 1-2 and for ORNL-TM-2823 are
[kerlin-1971-nt10-analysis](kb/sources/kerlin-1971-nt10-analysis.md),
[kerlin-1971-nt10-testing](kb/sources/kerlin-1971-nt10-testing.md), and
[steffy-1970-ornltm2823](kb/sources/steffy-1970-ornltm2823.md) (phase
P5b; section 14).

## 11. `run_noise` with a `feedback:` block (card TASK-20261027-03 P2)

On master since `1167567` (branch merge `e0cfdaf` of `feedback-p2`),
implementation commits `f64435c` (from master `064ef4c`)
and `35dbc00` (the route key and the inlet-temperature mode, owner decision
2026-10-29). The case YAML, its keys, loader rules, and outputs are specified in
`docs/NOISE_OUTPUT.md`, sections 14.9, 15.2, 15.6, and 16.4; the example is
`configs/noise/flowing_slab_1g_feedback.yaml` (section 19.4 there). The values
below are the implementer's smoke records
(`00runs/tmp/TASK-20261027-03/P2/implementer/1/smoke/` for `f64435c`,
`.../implementer/2/smoke/` for `35dbc00`), reported, not of record; the values
of record are those of the committed tests of the phase.

### 11.1 Integration

1. The block's `thermal` and `channels` objects map one to one onto
   `ThermalModel` and the channel classes of section 6; the loader runs
   their own checks and the node partition of the base case mesh, so each
   refusal is a `ConfigError` (exit 2). A density form is built at run time
   by `density_channels` on the critical system.
2. `run_noise.compute_kernel` calls `feedback.kernel` with the route of
   `feedback.route` (section 5.2): `augmented` by default, or `loop`
   (since `35dbc00`; an absent key is not hashed, so a block without it
   keeps its hashes), when the block is present, also in its
   omega-by-omega fallback after a failed whole-grid solve. `K` is then the
   closed-loop kernel; `K_open` stores `noise_sim.kernel`'s.
3. The spectra layer is unchanged: `S_y = K S_q K^H + S_e` uses the
   closed-loop `K`. The temperatures, the outlet temperature, and `dP/P0`
   are stored per unit mode amplitude and are not propagated to spectra.
4. A mode `{name, description, kind: inlet_temperature}` (no terms; owner
   "Mode-level kind") is the inlet-temperature mode of section 5.5: 1 K of
   inlet salt temperature per unit amplitude, giving its kernel column,
   temperatures and power. At P2 its `source_csd` level had to be exactly 0
   (owner, "On the axis, level 0"; nonzero was a `ConfigError`), so `S_y`
   was unchanged by it; P2b lifted that rule (section 11.6). It needs a
   flowing base case and the block.
5. With every reactivity coefficient exactly 0.0, `K` is `K_open` bit for
   bit (section 5.3). Without the block every output is that of the base
   tree, the hashes included.

### 11.2 Checks over the thermal arrays

The `finite` check covers `K_open`, `dT_salt`, `dT_graphite`, `dT_outlet`,
`power`, and `thermal_backward_error` as well. The `backward_error` check
judges `thermal_backward_error` per omega and mode against the same
threshold as `backward_error` (the case's `verification.max_backward_error`,
else the base case's), which gives the thermal rows of the closed-loop solve
the componentwise bound of check B-1. In the zero short-circuit it judges
the thermal solve that gives the temperatures. Smoke values:

| Run | `backward_error` max | `thermal_backward_error` max | Source |
|---|---|---|---|
| new example (W-1) | `3.143e-16` | `3.053e-16` | `w1_b/manifest.json` |
| zero block, windows case, `nodes: cells` (Z-3) | n/a | `2.070e-12` | `z3_b.log` |

The limit of the new example is `1e-10` (the base case's, as in example 2).
The zero-block value is the larger of the two; it is within the limit. Its
cause was not examined.

**Limit, with an inlet-temperature mode (owner decision 2026-10-29, "Keep the
gate, exit 1").** The threshold stays at 1e-10. A zero-coefficient block (the
short-circuit) with an inlet mode on `nodes: cells` exits 1 from about 400
rad/s on the shipped 512-cell slabs. The inlet column's thermal backward error
(values from the verifier's measurement, native and Haswell alike, on the
shipped grids, for `r_T` 0, 0.5, and 1 and both routes;
`.collab/reviews/2026-10-29-feedback-p2-claude__claude-opus-5-5-r1.md`,
REV-6a2f2e8-01 and round 2, REV-afc50d0-01):

1. 1-G: 5 of 51 points fail, from 398.1 rad/s. The value is 1.096e-10 at
   398.1 rad/s (10 % over the bound, so that point is marginal), then 1.0 at
   501.2, 1.117 at 631.0, 1.412 at 794.3, and 1.0 at 1000 rad/s. The last
   passing point, 316.2 rad/s, has 1.9e-16.
2. 2-G: 4 of the 41 shipped points fail, from 474.6 rad/s (1.412, 1, 1, 1).

The cause is that the downstream salt temperature decays through 512 upwind
cells to subnormal values (the stored `|dT_outlet|` is 1.5e-262 at 316 rad/s
and 8.9e-310 at 398 rad/s), and the componentwise measure loses its meaning.
With nonzero channels the largest values are 9.05e-16 (`augmented`) and, on
the native kernel, 4.06e-13 (`loop`; Haswell 5.33e-13), and `nodes: 1` gives
at most 3.66e-15 (probes `probe_inlet.py`, `probe_inlet2.py`,
`00runs/tmp/TASK-20261027-03/P2/implementer/2/`; not of record). The outputs
are written with `verification_passed: false`.

### 11.3 Checks run (implementer's smoke, not of record)

1. **W-1.** The example exits 0 and its four checks pass. `K`, `K_open`,
   `dT_salt`, `dT_graphite`, `dT_outlet`, `power`,
   `thermal_backward_error`, and `y0` are bitwise equal to a direct
   `feedback.kernel` call with the same inputs (`smoke/w1_check.py`). The
   thermal flag fires above `omega_T = 0.905` rad/s on 31 of 51 grid
   points (`w1_b/manifest.json`, `flags.thermal_above_count`).
2. **Z-3.** For each of the three shipped noise configs, three zero-block
   variants (production with `nodes: 1`, production with `nodes: cells`,
   derivative with `nodes: cells`) gave 41 common npz members with no
   bitwise difference; only the identity hashes `case_sha256` and
   `physics_sha256` differ (`z3_b.log`). The base-tree comparison of the
   case, TFM, and noise workflows without a block gave 259 bitwise-equal
   npz members (`wf_p2b` against `wf_base`, base `064ef4c`;
   `PROGRESS.md`).
3. **R-3.** 37 refusals, each a `ConfigError` with exit 2 and no manifest
   (`r3_b.log`; list in `docs/NOISE_OUTPUT.md`, section 15.6).
4. **At `35dbc00`** (`implementer/2/smoke/`, `PROGRESS.md`): W-1 again
   (exit 0, direct-call bitwise, `backward_error` 3.14e-16, thermal
   3.05e-16, `w1_c.log`); Z-3 again (9 runs, 41 members, 0 differences,
   `z3_c.log`); R-3 now 49 refusals, the 37 plus 12 new (an unknown route,
   the refused inlet modes and nonzero inlet levels), all `ConfigError`,
   exit 2, no manifest (`r3_c.log`); an inlet mode `T_in` added to the
   example, routes default, `augmented` and `loop`: exit 0, bitwise equal
   to a direct `feedback.kernel` call, `S_y` equal in value to the run
   without it on `augmented`, and its forcing record `thermal_inlet`
   102.4 /s (`inlet_c.log`). The workflows without a block: 311 npz members
   bitwise equal to `f64435c` and 259 to `064ef4c`, `source_sha256`
   excluded.

### 11.4 Reading of R-3 for two R-1 cases (decision of 2026-10-29)

Card R-1 lists "an inlet-temperature mode on a stagnant system" and "an
unknown route". At `f64435c` the implementer read the card's P2 schema
bullet as naming neither and gave the YAML no inlet mode and no `route`
key, recorded as "the implementer's reading ... pending the owner": the
first could not be written, the second fell under the unknown-key refusal.
The owner declined that reading ("Add the YAML forms", 2026-10-29), and
`35dbc00` adds `feedback.route` and the mode kind `inlet_temperature`, so
both cases are refused at load. The owner's three answers on the extension:
"On the axis, level 0" (the mode stays on the mode axis, its source level
exactly 0 until P2b lifted it), "Keep the gate, exit 1" (section 11.2), and
"Mode-level kind" (the YAML form of section 11.1, item 4).

### 11.5 Limits

1. The base case's medium is taken as the at-power medium
   (`docs/NOISE_OUTPUT.md`, section 14.9). `power_W` enters only through the
   thermal rates; nothing makes the steady state consistent with it.
2. The route is `augmented` unless `feedback.route: loop` is set; routes
   A and B agree to the roundoff of the checks of section 7, not bitwise.
3. The thermal flag is the single-pass estimate of section 5.6; values
   above it are flagged, not removed.

### 11.6 The inlet-temperature noise source (card TASK-20261027-03 P2b)

Branch `feedback-p2b`, implementation `8221209` (owner decision
2026-10-29: the frequency-domain source in `run_noise`; the time-domain part
is P3). The loader's level-0 rule for the inlet mode is lifted, so its
`source_csd` entries take any value the rules of every mode allow. The
definitions (orientation, units, the independence default and the
double-counting rule) are in `docs/NOISE_OUTPUT.md`, section 14.10, and the
example is `configs/noise/flowing_slab_1g_feedback_inlet.yaml` (section 19.5
there). In short:

1. `dT_in` (K) is added at the core inlet after the loop return; its
   one-sided density is `S_q[in, in]` in K^2/Hz. The coupling is the inlet
   column of `K` (section 5.5), so `S_y = K S_q K^H + S_e`; with every
   reactivity coefficient exactly 0.0 that column is exactly 0, and the
   source adds nothing to `S_y`.
2. `spectra.npz` adds `S_T_outlet` and `S_T_inlet` (K^2/Hz, one-sided),
   `S_T_x[f] = Re(t_x S_q t_x^H)` with `t_out = dT_outlet` and
   `t_in = H_T dT_outlet + [inlet mode]`, `H_T = r_T exp(-i omega tau_L)`
   on a loop and 0 on an open inlet. With `r_T = 0` and one inlet mode,
   `S_T_inlet` is `S_q[in, in]`; with `r_T > 0` it is not.
3. The limit of section 11.2 stands: with every coefficient 0.0 and
   `nodes: cells`, an inlet mode exits 1 from about 400 rad/s on 512 cells,
   so such a case keeps its grid below that. With the D10 coefficients of
   the example the backward errors stay at 3.161e-16 to 1e+3 rad/s (a run
   of the doc writer at `6f97cc4`, not of record).

## 12. Feedback in the time domain (card TASK-20261027-03 P3)

`msrnoise.time_domain` steps the same model in time: the augmented
semi-discrete system of the deviation and the node temperatures, the
bilinear power term and the bilinear cross-section terms, Crank-Nicolson
(backward Euler the control), a chord iteration per step, the inlet
temperature as a general law in K, and a record from
`synthesis.synthesize_csd` as that law through `time_domain.sampled_law`.
It takes the `FeedbackModel` of this module through a keyword-only
`feedback=` and builds on its private setup and thermal rows
(`_thermal_matrix` gained two keywords for it, `loop_omega`
and `include_loop`, and `_thermal_loop_value`; the frequency-domain
results are unchanged). The kernel of this module is the reference of the
checks I-FB (the discrete identity at the warped frequency) and L-FB (the
linear limit at the true frequency). The mechanism, the API, the checks
with their values, the owner's rulings made after the first results, and
the limits are in [TIME_DOMAIN.md](TIME_DOMAIN.md), section 14. The
VERIFICATION rung is 33.

The zero short-circuit (5.3) becomes a time-domain statement: with every
coefficient exactly 0.0 the neutron and precursor run is the landed one
bit for bit and the temperatures follow it. The runs of record at power
(P4) are in section 13.

## 13. Runs of record at power (card TASK-20261027-03 P4)

Phase P4 runs the closed-loop kernels, the at-power linear set, and the
at-power amplitude ladder with `scripts/feedback_runs.py` (docs/reference/feedback_runs.md,
"Temperature-feedback runs of record"). The thermal data are the AP-toy
parameters of section 4 with the production channels, `alpha_s` =
-8.712e-5 /K and `alpha_g` = -6.66e-5 /K, and `r_T` = 0 for the linear
set and the ladder. Status: master since merge `a313c45` (2026-11-06);
the values are those of the records named below. The checks and the
readings were fixed in the card before the first run, except the one
rule of section 13.4 and the procedure choices of section 13.2, which
the card left open.

### 13.1 What was run

| Set | Runs | Where | Record |
| --- | --- | --- | --- |
| `kernels` | 16 (C1-C4, `nodes` 1 and `'cells'`, `r_T` 0 and 1; 61 log points in [1e-4, 1e3] rad/s) | owl, SkylakeX, 4 processes, 44.6 s | `00runs/feedback/2026-11-03/p4-kernels/` |
| `linear` | 80 (omega 0.01, 0.1, 1, 10 rad/s; N = 256 and 512; `nodes='cells'`) | cluster, one chunk, worker 9 | `00runs/fb-p4-linear-2026-11-03-gathered-overlap/` |
| `ladder` | 325 (273 main, 52 sensitivity) | cluster, three chunks, workers 10, 11, and 9 | `00runs/fb-p4-ladder-2026-11-03-gathered-overlap/` |

The 421 runs are the 421 records of the summary
(`00runs/feedback/2026-11-03/p4-summary-3/summary.json`: `n_expected`
= `n_present` = 421, no missing, unexpected, or errored run). The linear
set is the TASK-20261025-03 linear set (its modes and detectors, without
the inlet mode); 100 and 1000 rad/s are dropped, because feedback is
inactive there and the at-power settle costs 1e+7 to 1e+8 steps. The
ladder is the TASK-20261025-03 cosine ladder (TIME_DOMAIN.md, section 12;
C1-C4 uniform absorption, C2 advected absorption, uniform relative
fission and uniform source; omega 0.1, 1, and 10 rad/s; k = 0 to 9, `-A_k`
at k = 2 and 5, one linearized run), N = 256, with the same `A_k` as the
zero-power ladder. The check against the 2026-10-26 manifests passes on the
252 amplitudes it compares, worst relative difference 2.86e-13 (bound
1e-12; `a_k_check` of the summary). N is the number of steps per period.
The sensitivity runs are C2 uniform and advected absorption at 1 and
10 rad/s with `nodes=1`. The sine start and the N = 512 repeats of the
zero-power ladder are not rerun.

Provenance. Every farmed record names commit `b14d0c2` and the sha256 of
the script, `2c503246f735fb4e...` (a bundle of `b14d0c2` with the script
shipped beside it by `--script`). The kernel record
names `b14d0c2` and the same sha256 and marks its tree dirty with the
script as the only dirty path, because the script was not committed when
it ran. The bytes were committed afterwards as `13ffb47`; `git show
13ffb47:scripts/feedback_runs.py` has that sha256. The farmed runs used
the cluster environment `49819ede` and the Haswell kernel
(`gather.json`, `map`); the records name the workers by index only. The
owner accepted this provenance on 2026-11-03 ("Accept"; the alternative
of a rerun from the commit was declined). The summary was produced by the
script of the commits after it: `a45aeac` (sha256 `40a59d93...`), which
changed how `summary` computes the drift `delta` (section 13.4), and
`ada5f0b` (sha256 `ff3398e4...`), which fixed the divergence status
(section 13.5). The summary of record is the one made with `ada5f0b`.

Import rule (`532761e`, branch `feedback-p4fix`, after the landing). The
commit and tree in the records name the library only when `msrnoise` is
imported from the tree's `src/`. The driver record now also carries
`msrnoise_from_tree_src` (new with `532761e`; `msrnoise_file`, scrubbed,
was already there). A run of record
(`kernels`, `linear`, or `ladder` without `--cells`) with `msrnoise` from
elsewhere exits 2 before any run or driver record is written. A `--cells`
smoke run (never of record) records the location and runs with any
`msrnoise`, and so does `summary`. Before, every subcommand refused a
foreign `msrnoise`, which stopped the script's tests in the installed-wheel
rerun of CI, where `msrnoise` comes from the wheel. The records of
section 13.1 predate the key. Since `c66b185` (hygiene card
TASK-20261114-01, 2026-11-14) a run of record refused for this reason
also leaves no output directory behind: the import check runs before
`mkdir` in `kernels`, `linear`, `ladder`, and the chunk mode.

### 13.2 Procedure choices made before the first run

These readings of the card were written down before any run on the
shipped meshes (in the progress notes of the script's author), and are
not post-results changes:

1. The kernel grid is `np.logspace(-4, 3, 61)`, so the 61 points are 60
   steps over 7 decades.
2. FX-1 is judged on the kernels at `nodes=1` of C2-C4 against the
   one-node closed form: modes A_case and the inlet mode on all three,
   uniform relative fission on C2, the uniform absolute detector of each
   group, at both `r_T`. A pair is judged where the reference is resolved
   (`R_c` times its estimate at most 2e-3), with bound 2e-2 relative.
3. L-FB is judged on the detectors at N = 256; the outlet temperature at
   N = 512 for 1 and 10 rad/s and N = 256 for 0.01 and 0.1 rad/s (owner
   2026-10-30, TIME_DOMAIN.md, section 14.7). The order rule of STOP-2 is
   judged where the N = 512 error is at least 10 times the identity error
   of N = 256.
4. N-FB is judged on every C1 nonlinear run (all k and omega) against the
   0-D ODE with DOP853 at rtol 1e-12, atol 1e-14: the fitted gain at 2e-4,
   the window mean at 2e-4 of `max(|m_ODE|, 1e-3 a_k)`.
5. NW-1 fails a run whose chord iteration needs more than 30 iterations
   in a step, or whose D8 solve does not converge. A k = 0 run that
   becomes non-finite is recorded `nonfinite_k0` and not judged (the
   TASK-20261025-03 rule); a non-finite run at k >= 1 is a judged failure.
6. The card says each manifest holds the D8/D11 record, the environment,
   and the host label. The manifest holds only the run's deterministic
   identity (plan fields, case sha256, commit, script sha256); the D8/D11
   record, environment, wall time, and host label are in the batch's
   driver record, which `summary` joins. The reason is the owl overlap:
   it compares files bitwise, and a time or host in a manifest would
   differ. Completeness is judged on the joined record.

### 13.3 Judged results

Every judged check passes. Bounds are the card's; the values are the
worst over the set, from `p4-summary-3` (and, for the checks the summary
file does not tabulate, from the records it joins, as the card's
execution record lists them).

| Check | Bound | Worst | Set |
| --- | --- | --- | --- |
| B-1 | 1e-10 flowing, 1e-12 stagnant | 1.47e-15 (C2, `nodes=1`, `r_T` 0) | 16 kernel runs |
| FX-1 | 2e-2 | 2.935e-3 | 1098 pairs, 6 runs, 0 unresolved |
| I-FB | 1e-6 | 1.058e-7 (outlet temperature 2.44e-10) | 80 linear runs |
| L-FB | 2e-4 | 8.03e-5 (outlet temperature 6.69e-5) | 80 linear runs |
| L-FB order (STOP-2) | ratio in [3.5, 4.5] | 3.9915 to 4.0152 | 40 sets, 164 detector rows |
| N-FB | 2e-4 | 2.90e-5 (gain); window mean 0.168 of bound | 36 C1 ladder runs |
| NW-1 | 30 chords | 7 | 300 nonlinear runs |
| `A_k` against the zero-power manifests | 1e-12 | 2.86e-13 | 252 amplitudes |

The L-FB order ratios are the range over the judged rows of the `orders`
list of the summary (computed from it for this section). The I-FB, L-FB,
N-FB, and NW-1 values are those of the card's execution record
(2026-11-03) and the progress notes of the script's author.

Overlap. One linear chunk (the whole set, 80 runs) and one ladder chunk
(chunk 2 of 3, 108 runs: 98 nonlinear and 10 linearized, including the
`nodes=1` runs) were rerun on owl with the Haswell kernel forced, under
the tolerance file fixed before the
first chunk (sha256 `9d96cf22...`). Both pass: 152 of 160 files bitwise
equal and 8 compared on the linear set, 171 of 216 equal and 45 compared
on the ladder. The only compared key with a nonzero difference is `floor_T`
on the linear set (relative 1.59e-16, bound 1e-9) and `a_k_cl` on the
ladder (3.45e-16, bound 1e-9). The gathers of record are
`fb-p4-linear-2026-11-03-gathered-overlap/gather.json` (sha256
`4df049be...`) and the ladder one (`d68d0204...`).

The tolerance file of the runs is not kept. Each gather records only its
sha256, `9d96cf22...` (in `map` and in `overlap`), and the rules it
applied are the `OVERLAP_RULES` table of `scripts/feedback_runs.py` as
committed in `13ffb47`, the script the runs name. The
`tolerance-spec --out <fresh file>` subcommand, added after the runs,
writes a fresh file with the same keys and the default `equal`, beside
`record` and `note`; `load_tolerance_spec` of the gateway accepts it. Its
sha256 is `733e41fd...`, so the prefix does not equal the record's
`9d96cf22...`: the keys agree, and the two hashes are of different files.

Cost. The card estimated about 70 owl core-hours for the ladder and 10 for
the linear set. The projection from the three timing runs per case (not
of record) was 30.9 cluster core-hours for the ladder (20.6 owl-equivalent)
and 1.5 for the linear set; the card's stop at twice the estimate was not
reached. The chunk wall times were 4848 s, 6955 s, and 5785 s for the
ladder (workers 10, 11, and 9; 8 processes each).

### 13.4 The drift rule: a stop and a post-results ruling

Original rule (card, "Readings" and "Stop for the owner"). Per ladder
run, `delta = |m_2 - m_1|/max(|m_1|, |m_2|, 1e-3 a_k)` with `m_1` and
`m_2` the means of `dy/y0` of the reference detector over the two halves
of the fit window (samples [0, Tw//2) and [Tw//2, Tw)); a run that has not
diverged is `drifting` when `delta > 1e-3`, else `settled`. The phase
stops for the owner when more than 10 % of the k >= 1 runs drift.

Result under that rule (`p4-summary/summary.json`, sha256 `f4e6f5ce...`,
history). No k >= 1 run diverged and no chord iteration failed, but 50 of
the 231 k >= 1 runs of the main set (21.6 %) and 67 of 275 with the
sensitivity runs (24.4 %) were `drifting`: the stop fired on 2026-11-03.
All of them are 10 rad/s runs on C2 and C3 (8 s loop). There the window
has 2561 samples with `dt` = 8/3260 s and spans 10.00235 periods (the
card's execution record). With 256.04 samples per period (T/dt =
256.0398) the halves of 1280
and 1281 samples hold 4.9992 and 5.0031 periods, not whole periods: the
first-order sinusoid leaks into `m_1` and `m_2`. A
side calculation (not of record) that removed each run's own
first-order fit left `delta` at most 6.26e-4 on all 275 runs.

Owner ruling, 2026-11-03, after the results, "Halves on whole periods":
`delta` is recomputed from the stored records, with each half spanning a
whole number of periods; no new run; the 10 % rule is unchanged. The
alternatives "Delta after first-order fit" and "Accept as written" were
declined. The exact rule was written before it was computed: for each half
of `n_h` samples with step `dt` and period `T = 2 pi/omega`,
`n_per = floor((n_h + 1/2) dt/T)` periods, the first
`s_h = min(n_h, round(n_per T/dt))` samples are kept and the rest of the
half dropped, `m_h` is the mean of `dy/y0` over the kept samples, and
`delta` is as above. A half with `n_per` = 0 is not available. `summary`
now computes it (commit `a45aeac`, no new subcommand); each row keeps the
card's halves value as `delta_card_halves` and the summary states the rule
(`delta_rule`).

New result (`p4-summary-2/summary.json`, sha256 `3e664404...`, made
before the fix of section 13.5; `p4-summary-3` has the same drift
values): 300 nonlinear runs, none `drifting`; drifting 0 of 231 and 0
of 275; kept
samples (1280, 1280) on 240 runs and (1296, 1296) on 60; the largest
`delta` is 8.20e-4 (C4 uniform absorption, 1 rad/s, k = 7 to 9), which is
also its value under the card's halves; the largest `delta` under the
card's halves anywhere is 0.229 (`delta_card_halves_max`, C2 uniform source,
10 rad/s, k = 0). The stop does not fire. The rule is a refinement made
after seeing the result, not a preregistered one; the largest `delta` is
1.2 times below the 1e-3 threshold and all other judged values are
unchanged.

### 13.5 A divergence status error in the first summary, and its fix

The tests of `summary` (commit `ff5c0e8`, 2026-11-05) showed that it never
read a finite ladder run with `max |dy/y0| > 1` as `diverged`: the D8
flag is stored by `run_ladder` unjudged. In `p4-summary-2` two k = 0 runs
(C2 advected absorption, 10 rad/s, `nodes='cells'` and `nodes=1`) have
`max |dy/y0|` = 2.353 and 1.762 and read `settled`, where TIME_DOMAIN.md,
section 12.1 calls them diverged. The same tests showed a second error: an
errored ladder run made `summary` raise instead of recording the run (no
run of this set errored).

Both were fixed in `ada5f0b`: `summary` reads the stored peak
`max_abs_dy_y0 > 1`, or a non-finite state, as `diverged`, and records an
errored run. The summary of record is now `p4-summary-3/summary.json`
(sha256 `683921db...`): the two k = 0 runs read `diverged`, 298 runs
read `settled`, none `drifting`, and the largest peak at k >= 1 is 0.598
(1.7 times below 1). The stop outcome and every judged result are
unchanged from `p4-summary-2`; a diverged k = 0 run is recorded and not
judged in any case.

### 13.6 Readings (reported, not judged)

The readings use the reference detector of each series, `nodes='cells'`.

1. **Status and temperatures.** Of the 300 nonlinear runs, 298 read
   `settled` and the two k = 0 runs of C2 advected absorption at
   10 rad/s read `diverged` (section 13.5). The largest `|T_salt|` over a window
   is 35.4 K and the largest `|T_graphite|` 58.3 K over all runs; the k = 0
   response at 1 rad/s on C1 has window means of 1.59 K (salt) and 2.64 K
   (graphite). These maxima include the sensitivity runs.
2. **Mean shift against D9.** `m` is the window mean of `dy/y0`; `m2` is the
   second-order mean shift of the card's D9 from route A. The table gives
   the ratio `m/m2` at k = 3, 6, and 9 (positive sign, main set).

| Series | omega (rad/s) | k = 3 | k = 6 | k = 9 |
| --- | --- | --- | --- | --- |
| C1 uniform absorption | 0.1 | 0.9997 | 1 | 1 |
| C1 uniform absorption | 1 | 0.9996 | 1 | 1 |
| C1 uniform absorption | 10 | 0.9995 | 1 | 1 |
| C2 advected absorption | 0.1 | 1.006 | 1.052 | 1.418 |
| C2 advected absorption | 1 | 0.9929 | 0.948 | 0.5845 |
| C2 advected absorption | 10 | 1 | 0.9994 | 0.9948 |
| C2 uniform absorption | 0.1 | 1.008 | 1.061 | 1.491 |
| C2 uniform absorption | 1 | 1.005 | 1.04 | 1.323 |
| C2 uniform absorption | 10 | 1.003 | 1.028 | 1.227 |
| C2 uniform fission | 0.1 | 0.9921 | 0.9385 | 0.5076 |
| C2 uniform fission | 1 | 0.9946 | 0.9596 | 0.6767 |
| C2 uniform fission | 10 | 0.9963 | 0.9715 | 0.7729 |
| C2 uniform source | 0.1 | 1.014 | 1.109 | 1.871 |
| C2 uniform source | 1 | 1.191 | 2.526 | 13.21 |
| C2 uniform source | 10 | 13.55 | 101.4 | 804.1 |
| C3 uniform absorption | 0.1 | 1.008 | 1.062 | 1.496 |
| C3 uniform absorption | 1 | 1.006 | 1.048 | 1.387 |
| C3 uniform absorption | 10 | 0.9958 | 0.9717 | 0.7748 |
| C4 uniform absorption | 0.1 | 0.07076 | -6.431 | -58.45 |
| C4 uniform absorption | 1 | 1.006 | 1.05 | 1.401 |
| C4 uniform absorption | 10 | 0.9982 | 0.9847 | 0.8782 |

   The C1 ratios are 0.9995 to 1 at every k >= 3. On the other series
   the departure of the ratio from 1 grows by a factor of 2 with each k
   (for example C2 uniform absorption at 0.1 rad/s: 1.008 at k = 3, 1.015,
   1.031, 1.061, 1.123, 1.246, and 1.491 at k = 9; C2 uniform source at 10
   rad/s: 13.55 at k = 3 to 804.1 at k = 9). A term of first order in A
   in the window mean, against the second-order `m2`, has that law. It
   is the first-order sinusoid leaking into the plain window mean: every
   flowing series has a step that does not fit the period evenly (samples
   per period 259.18 on C2 and C3 at 0.1 rad/s, 256.04 on C2 and C3 at 1
   and 10 rad/s and on C4 at 0.1 and 1 rad/s, 256.01 on C4 at 10 rad/s),
   and only C1 has exactly 256, the one series with ratios near 1.
   The fit's own constant term (the stored `c[0]` of the reference
   detector) divided by `m2` at k = 9 is 1.00008 (C2 uniform absorption,
   0.1 rad/s), 0.99983 (C2 uniform absorption, 10 rad/s), 1.00297 (C2
   uniform source, 10 rad/s), and 0.99956 (C4 uniform absorption,
   0.1 rad/s), where the window means give 1.491, 1.227, 804.1, and -58.45.
   The whole-period halves of section 13.4 do not remove the leak at
   0.1 rad/s either (10 periods are 2591.8 samples). This is a
   reading of the stored records, not a check; the ratios are reported,
   not judged. C4 uniform absorption at 0.1 rad/s, where `m2` is small,
   has ratios of 0.07 at k = 3 and -58.4 at k = 9.
3. **Linear range.** The amplitudes `a_1e-3` and `a_1e-2` (the TASK-20261025-03
   definitions) at power, beside the zero-power ladder of
   `00runs/time_domain/2026-10-26/p2/`:

| Series | omega (rad/s) | at power | zero power |
| --- | --- | --- | --- |
| C1 uniform absorption | 0.1 | 0.04, 0.16 | 0.005, 0.02 |
| C1 uniform absorption | 1 | 0.04, 0.08 | 0.005, 0.02 |
| C1 uniform absorption | 10 | 0.04, 0.08 | 0.005, 0.02 |
| C2 advected absorption | 0.1 | 0.08, 0.32 | 0.01, 0.02 |
| C2 advected absorption | 1 | 0.04, 0.16 | 0.005, 0.02 |
| C2 advected absorption | 10 | 0.005, 0.02 | 0.00125, 0.005 |
| C2 uniform absorption | 0.1 | 0.08, 0.32 | 0.005, 0.02 |
| C2 uniform absorption | 1 | 0.04, 0.16 | 0.005, 0.02 |
| C2 uniform absorption | 10 | 0.04, 0.16 | 0.005, 0.02 |
| C2 uniform fission | 0.1 | 0.08, 0.32 | 0.005, 0.02 |
| C2 uniform fission | 1 | 0.04, 0.16 | 0.005, 0.02 |
| C2 uniform fission | 10 | 0.04, 0.16 | 0.005, 0.02 |
| C2 uniform source | 0.1 | 0.08, 0.16 | 0.32, 0.32 |
| C2 uniform source | 1 | 0.16, 0.32 | 0.32, 0.32 |
| C2 uniform source | 10 | 0.32, 0.32 | 0.32, 0.32 |
| C3 uniform absorption | 0.1 | 0.08, 0.32 | 0.005, 0.02 |
| C3 uniform absorption | 1 | 0.04, 0.16 | 0.005, 0.02 |
| C3 uniform absorption | 10 | 0.04, 0.16 | 0.005, 0.02 |
| C4 uniform absorption | 0.1 | 0.32, 0.32 | 0.005, 0.02 |
| C4 uniform absorption | 1 | 0.08, 0.32 | 0.0025, 0.01 |
| C4 uniform absorption | 10 | 0.08, 0.32 | 0.0025, 0.01 |

   At power `a_1e-3` is larger than at zero power on every absorption and
   fission series: by a factor of 8 on C1 uniform absorption, on C2
   advected absorption at 0.1 and 1 rad/s, and on C2 and C3 uniform
   absorption and C2 uniform fission at 1 and 10 rad/s; by 16 on C2
   uniform absorption, C2 uniform fission, and C3 uniform absorption at
   0.1 rad/s; 4 on C2 advected absorption at 10 rad/s; and by more on C4
   (64 at 0.1 rad/s).
   The zero-power `d_k` of C2 advected absorption at 10 rad/s (k = 1:
   6.09e+6) is 0.356 at power. The source series are linear to the top
   amplitude (0.32) at zero power, and at power their range is 0.08 at
   0.1 rad/s and 0.16 at 1 rad/s for `a_1e-3`. These ranges are reported;
   the cause of the change was not isolated.
4. **Response amplitude.** `a_k,cl = A_k |K_cl,ref|` is in the records
   (`a_k_cl`); for k = 0 on C1 at 0.1 rad/s it is 0.279 against the
   zero-power response amplitude 0.32.
5. **Kernels** (first detector of each case, `r_T` = 0 unless stated).
   The smallest `|K_cl|/|K_open|` on the grid is at 1e-4 rad/s for the
   absorption modes, 3.9e-4 to 1.9e-3 over the cases and node choices. The
   closed-loop gain peaks at 0.0165 rad/s (C1; C2 and C3 with
   `nodes='cells'`), 0.0215 rad/s (C2, `nodes=1`), 0.5412 rad/s (C3,
   `nodes=1`), and 0.4137 and 0.1413 rad/s (C4, `nodes=1` and `'cells'`).
   With `r_T` = 1 the peak of C2 (`'cells'`) is at 0.0825 rad/s. The
   low-frequency log-log slope over [1e-4, 1e-3] rad/s is 0.0045 to 0.0053
   against -1.0 to -0.51 open loop; with `r_T` = 1 it is 0.83 (absorption
   modes) and 1.0 (uniform fission) on C2.

The statements 3 to 5 are a reading of the summary rows
(`ladder_readings`, `kernels`), not checks.

### 13.7 Limits

1. The ladder runs at N = 256 steps per period only and has no N = 512
   pair, so the order part of N-FB is not available at power; the order is
   judged only on the linear set.
2. The thermal flag (`thermal_above_omega_res`) is set on every flowing
   `nodes='cells'` linear and ladder record at 1 and 10 rad/s and off at
   0.01 and 0.1 rad/s (`omega_T` = 0.905 rad/s on the 512-cell grid); the
   stagnant C1 records and the `nodes=1` sensitivity runs carry no flag.
The runs at 1 and
   10 rad/s are inside the flagged region (section 5.6), so their error
   against the continuous thermal model is not verified there; they are
   judged against the discrete kernel (I-FB) and the linear limit (L-FB).
3. The drift rule of section 13.4 is the one place where the status of a
   run is not the card's letter.
4. The farmed records name the workers by index only (`gather.json`
   checks every fetched attempt for leaks: 0).

### 13.8 Summary exit code and record checks, found after the runs

An independent code review of `scripts/feedback_runs.py` after the runs
(commit `d9a4f94`, 2026-11-07) found three gaps in `summary`. The runs
themselves were not affected. As defined for `p4-summary-3`, a summary
of a partial set, or of a ladder with a stop, exited 0, because only the
judged criteria set the exit code. The changes are:

1. `summary` exits 1, with the records written, when a planned run is
   absent (a `missing_runs` failure row, with `n_missing`) and when the
   ladder stop is set (a `ladder_stop_for_owner` row, with the four
   counts of section 13.4). The printed counts and the payload fields
   `missing_run_ids` and `stop_for_owner` are kept.
2. Each driver header's `commit` and `script_sha256` must equal those of
   the manifest it covers; a run whose driver record differs is
   incomplete.
3. For chunked drivers (a header with `chunk` = `i/N`), the indices
   0..N-1 must appear once each, for one N, and `unit_count` must equal
   the length of the plan; a violation is a `driver_chunk_set` failure
   row. A header without `chunk` (a direct run on one host) is not judged
   by this rule.
4. An FX-1 run in which no pair is resolved (an empty judged mask) stores
   no `fx1_pass` verdict, and its summary has `pass_` None; before, it
   stored a pass. `n_unresolved` records why. No run of record has an
   empty mask (0 unresolved in section 13.3).
5. Since `c66b185` (hygiene card TASK-20261114-01, 2026-11-14; no
   recorded value changes): `summary.json` carries four provenance
   keys, `producing_commit`, `producing_tree`, `script_sha256`, and
   `inputs` (the scrubbed run directories, and each chunk record's
   path with its sha256), and the list `fx1_unjudged_run_ids` of the
   FX-1 runs of item 4. The run batches and `summary` print the line
   `FX-1 unjudged (no resolved pair, no verdict): <run ids>` when that
   list is not empty; the exit code does not change. `summary` reads
   the producing commit with `git`, so it exits 2 when the script is
   not inside a git checkout; from an export nested in another
   checkout it records that checkout's commit.

The summary rerun on the records of record,
`00runs/feedback/2026-11-07/p4-summary-fix2/summary.json` (sha256
`a6017dd6...`), equals `p4-summary-3` except the timestamp, and exits 0.
Every judged result in section 13.3 is unchanged.

## 14. Digitized MSRE frequency responses (card TASK-20261027-03 P5b)

This section digitizes the published MSRE responses that the reported
comparison of phase P5 reads. It is data only: no MSRE model value was
computed or seen (every file carries `msrnoise_values_seen: false`). The
comparison itself (P5c) is not part of this section, and section 9's
statement that no comparison with measured MSRE responses is made or
claimed still holds. Files: `configs/feedback/msre_digitized/`
(`e1_fig08.yaml`, `e1_fig09.yaml`, `e1_fig14.yaml`, `e2_fig07.yaml`,
`e2_fig12.yaml`, `e2_fig13.yaml`, `e2_fig14.yaml`, `e3_tables_3_5.yaml`);
tool: `scripts/msre_digitize.py` (docs/reference/feedback_runs.md, "Digitized MSRE frequency
responses"). Code and data are at `f4b9bfd`, with fixes `9dbd875`,
`bd3de23`, `524c9f0` (the `survey` subcommand and the added points and
extrema), and `323aadd` (the gap rule and the stated prominence floor,
section 14.2); tests `f9803f4` and `2761c2c`. The third-party terms are
in README, "License", "Not offered under MPL-2.0".

### 14.1 Sources

| Id | Source | Copy (public archive; not distributed) |
| --- | --- | --- |
| E1 | Kerlin, Ball, Steffy, Nucl. Technol. 10 (1971) 118-132 | `NAT_MSREdynamicsAnalysis.pdf`, sha256 `9fddba9d...` |
| E2 | Kerlin, Ball, Steffy, Buckner, Nucl. Technol. 10 (1971) 103-117 | `NAT_MSREdynamicsTesting.pdf`, sha256 `bce9fb79...` |
| E3 | Steffy, ORNL-TM-2823 (1970) | `ORNL-TM-2823.pdf`, sha256 `058b16ab...` |

URLs (HTTP 200 on 2026-11-03, card PF11) and the full sha256 are in the
kb cards ([kerlin-1971-nt10-analysis](kb/sources/kerlin-1971-nt10-analysis.md),
[kerlin-1971-nt10-testing](kb/sources/kerlin-1971-nt10-testing.md),
[steffy-1970-ornltm2823](kb/sources/steffy-1970-ornltm2823.md)) and in each
YAML. The copies were fetched into
`00runs/feedback/msre_sources/2026-11-08/`; their sha256 equal the pins.
The cards give the figures' fuel, power, and caption wording; E1 and E2
journal pages are the PDF pages plus 117 and 102, E3's printed page is the
PDF page minus 11 (an earlier record had the offset +11; fixed in
`9dbd875`, found by the independent transcription).

### 14.2 Procedure

Fixed before the first read (steps 1-8):

1. `pdftoppm -r 300 -png` renders each page (poppler 24.02.0); the PDF
   sha256, PDF and printed page, and PNG sha256 and size are recorded; a
   second render is byte-identical.
2. Per panel, the labeled major gridlines are located as centers of
   dark-pixel profiles near every intersection (two passes, the second
   centered on the first fit), and one affine map from pixel to axis
   units is fit by least squares (log10 of the value on a log axis,
   degrees on the phase axis). A panel with an RMS residual above 0.05
   decade or 5 deg is unusable and stops the phase.
3. Theory curves are read at the nodes {1, 1.5, 2, 3, 5, 7} x 10^k inside
   the panel as the center of the curve's dark run in that pixel column;
   extrema are read explicitly down to a stated prominence floor (below).
   Hints (pixel paths along each curve,
   measured on the page) tell the trace which line is meant.
4. Every plotted measured symbol is read by template match, with its
   legend. Completeness is established by the `survey` subcommand and
   has stated limits (section 14.2a).
5. A node where two curves lie within three line widths, or a symbol that
   cannot be assigned (match score below 0.5), is `ambiguous: true` with a
   reason.
6. Every value is stored with its pixel coordinates. The reading
   uncertainty per axis is `u = max(floor, 2 r_cal + w/2)`, `r_cal` the
   RMS calibration residual of that axis and `w` the line width in axis
   units; floors: omega 0.01, gain 0.015, phase 2.0 deg, period 0.015,
   power 0.01 (decades for the log axes; each YAML's
   `uncertainty_rule`).
7. E3 Tables III-V are transcribed from the page images, not from the
   text layer, as printed strings with their row labels.
8. The identity of each curve (fuel, power, theory or measured, method) and
   the figure's own wording are stored.

Judgment calls, stated openly: the 20 px trace window, the 0.5 symbol
score, and the three-line-width rule are set by hand (the settings are in
each YAML's `digitizer` block); the gridline-removal settings (strip
150 to 80 px, fraction 0.8 to 0.6) were tuned once and the symbol
templates tightened, both before any value was read.

Extremum floor and gap rule, stated openly. An extremum is a local
maximum or minimum of the curve's extremum trace (running median of the
dark-run centers over plus or minus 2 line widths, merged runs left out)
whose `scipy.signal.find_peaks` prominence is at least 3 line widths
(`extremum_prominence_widths`). This floor was fixed by hand before the
first read. Real extrema of lower prominence are not recorded: an
independent reader found five in E1 Figs. 8 and 14 (phase: 8 MW at
0.40 and 1.1 rad/s, 5 MW at 0.28 and 0.40 rad/s, and the 0.28 rad/s hump
of E1 Fig. 14). Each curve stores its floor as
`extremum_prominence_floor` (pixels and y axis units) and each file the
rule as `extremum_rule`. The R2 read (the window maximum, with no
prominence test) and the R3 dip read (prominence 0.5 line width) are
not affected. The gap
rule was added after the results and accepted by the owner on
2026-11-09: an extremum with a gap of more than 15 columns
(`bridge_max_px`) in the extremum trace, inside its plateau or beside
it, is flagged ambiguous with the gap as its reason, because the
extremum may lie in the gap. Before it, the E2 Fig. 13 gain source peak
at 0.0554 rad/s (the edge of a 49-column gap) was unflagged; the
independent reader put the flat top near 0.063 rad/s (2.65u in omega). The rule
changes flags only, no stored value; the stored extremum counts did not
change, and 2 extrema were newly flagged ambiguous (33 to 35). The rule was
not preregistered; 10 extrema carry the gap reason, and E2 Fig. 13 gives
no unflagged source peak.

### 14.2a Completeness of the measured symbols

The symbol reads of step 4 start from hand-placed hints, so a symbol
without a hint is not read by them. In the first read (`f4b9bfd`) 26
plotted symbols were missing for that reason (E2 Fig. 14 phase 15, gain 9,
E2 Fig. 7 phase 1, E2 Fig. 7 gain 1). The `survey` subcommand of
`scripts/msre_digitize.py` now searches each of the 7 measured panels,
over its whole box and independent of the hints, for marks that no stored
point explains:

1. local maxima of every legend template's correlation (score at least 0.30,
   and at least half of the template's dark pixels dark);
2. dark components of at least 20 px left after erasing every stored
   symbol and every straight run longer than two symbol diameters;
3. enclosed white regions of the size of an open symbol's interior.

Legend boxes and printed labels are excluded per panel, each with its
reason. A hit within half a symbol diameter of a stored point is that
point. A hit within one diameter of a `survey.not_symbols` entry
(position and reason, e.g. a gridline crossing or two touching squares) is
a recorded non-symbol. Any other hit is unexplained and the command exits
1. As `read` does, `survey` refuses (exit 2) a render directory without a
manifest, or whose render record differs from a figure's `render` block,
and its `survey.json` gives the sha256 of each surveyed page's PNG
(`files.<yaml>.pages`); the original `survey` took the PNGs unbound
(change of card TASK-20261124-03 P2, `e02b3676`; the unexplained count
and every per-panel count of the record `survey-r5` are reproduced, per
the card's execution record, 2026-11-24). In the committed data there are 0 unexplained hits in all 7 panels
(`00runs/feedback/msre_digitize/2026-11-09/survey-r5/survey.json`). The
settings were revised once, before any panel was classified. Original
settings: the template peaks and the residual-component search, with no
removal of straight runs, no dark-coverage floor, no extent floor on
residual components, and no hole search; they gave 1921 template peaks in E2 Fig. 7 gain alone. The
revision removed straight runs longer than two diameters, set a
dark-coverage floor of 0.5 and a component extent floor of 0.5
diameter, and added the hole search. Three of the four changes only
remove candidates (the added hole search offsets that); it decides only
which marks are inspected, never a stored value. Every mark the survey
inspected was classified by hand. An independent search (its own
correlation at scores 0.5 and 0.4) found no unstored symbol.

Limits, stated plainly:

1. The survey finds marks that are absent from the data; it does not
   verify stored positions (DG-2 recomputes them from pixels, DG-4 and DG-5
   compare them with independent reads).
2. It does not report every deletion of a stored point. Deleting each of
   the 418 points alone and rerunning the survey left 89 deletions
   unreported (E2 Fig. 7 gain 27, Fig. 14 gain 23, Fig. 13 phase 15,
   Fig. 7 phase 9, Fig. 14 phase 7, Fig. 13 gain 5, Fig. 12 3; a
   an independent survey run, not a committed artifact). A geometric count gives 109
   as an upper bound: a neighbouring candidate lies within 5.5 px (half a
   diameter) of the deleted point, an explained non-symbol lies within
   11 px (one diameter), or the point has no candidate at all; the
   residual search catches 20 of them. All 418 stored points are pinned by
   position and count in `tests/test_msre_digitized.py`, and the survey is
   a search for omitted marks, not a proof of completeness.
3. Template typing (filled or open, circle or triangle) is informational:
   one size of each shape is not told apart reliably by correlation.

### 14.3 Calibration (all 12 panels usable)

Residuals of the committed YAMLs (`calibrate-r4`, the latest calibrate
record, `00runs/feedback/msre_digitize/2026-11-09/calibrate-r4`; the
values are the YAMLs' `calibration` blocks). Units: x is decades
(log10) in every panel; y is decades in gain and period panels and
degrees in phase panels. "pts" is the number of gridline intersections
used.

| File | Panel | pts | RMS x | RMS y | max x | max y |
| --- | --- | --- | --- | --- | --- | --- |
| e1_fig08 | gain | 50 | 0.0017 | 0.0043 | 0.0042 | 0.0103 |
| e1_fig08 | phase | 35 | 0.0020 | 0.19 | 0.0044 | 0.50 |
| e1_fig09 | period | 63 | 0.0031 | 0.0028 | 0.0078 | 0.0049 |
| e1_fig14 | gain | 130 | 0.0038 | 0.0058 | 0.0087 | 0.0190 |
| e1_fig14 | phase | 91 | 0.0041 | 0.30 | 0.0104 | 0.85 |
| e2_fig07 | gain | 53 | 0.0097 | 0.0107 | 0.0194 | 0.0274 |
| e2_fig07 | phase | 32 | 0.0044 | 0.13 | 0.0107 | 0.44 |
| e2_fig12 | period | 54 | 0.0055 | 0.0021 | 0.0094 | 0.0060 |
| e2_fig13 | gain | 63 | 0.0079 | 0.0034 | 0.0213 | 0.0070 |
| e2_fig13 | phase | 39 | 0.0072 | 0.27 | 0.0181 | 0.82 |
| e2_fig14 | gain | 22 | 0.0058 | 0.0069 | 0.0097 | 0.0291 |
| e2_fig14 | phase | 50 | 0.0062 | 0.11 | 0.0117 | 0.24 |

The worst RMS residuals are 0.0107 decade (e2_fig07 gain, y) and 0.30 deg
(e1_fig14 phase), against the limits 0.05 decade and 5 deg. The map,
the points, and the unlocated intersections are in each YAML.

### 14.4 Counts

Counted by us from the committed YAMLs (not read from a run file; the
record `check-r5/check.json` has only the check counts): 500 theory nodes
(220 ambiguous), 77 extremum reads (35 ambiguous), and 418 measured
points (192 ambiguous); 10 of the ambiguous extrema carry the gap reason
of section 14.2. At `524c9f0` the extrema were 77 (33 ambiguous). The
first commit (`f4b9bfd`) held 500 nodes (227 ambiguous), 63
extrema (18), and 392 points (172) (counted by us from the YAMLs at that
commit; the text before 2026-11-24 gave 62 and 169); the added points are those of
section 14.2a, and the extrema down to the prominence floor of
section 14.2 are now recorded, the added ones ambiguous. By file, nodes (ambiguous) / extrema (ambiguous) / measured
points (ambiguous):

| File | Nodes | Extrema | Points |
| --- | --- | --- | --- |
| e1_fig08 (gain, phase) | 90 (54), 92 (57) | 19 (14), 9 (5) | none |
| e1_fig09 | 12 (0) | 0 | none |
| e1_fig14 (gain, phase) | 88 (49), 90 (49) | 19 (8), 8 (5) | none |
| e2_fig07 (gain, phase) | 29 (1), 23 (1) | 2 (0), 1 (0) | 73 (33), 54 (17) |
| e2_fig12 | 14 (0) | 0 | 7 (1) |
| e2_fig13 (gain, phase) | 17 (1), 16 (0) | 7 (2), 3 (0) | 88 (22), 84 (32) |
| e2_fig14 (gain, phase) | 13 (5), 16 (3) | 6 (0), 3 (1) | 54 (49), 58 (38) |

The E3 transcription has Tables III, IV, and V (21 rows of 5 columns
each) as printed strings.

### 14.5 Ambiguity and limits

1. In E1 Figs. 8 and 14 the 1, 5, and 8 MW curves lie within three line
   widths of one another above about 0.4 rad/s, so 54, 57, 49, and 49 of
   their 90, 92, 88, and 90 nodes are flagged.
2. The symbol score threshold 0.5 flags most symbols of the poor scans:
   E2 Fig. 14 gain 49 of 54 and phase 38 of 58.
3. **Owner ruling, 2026-11-09 ("Keep as fixed").** After the first reads
   the owner was asked to relax the 0.5 threshold and the three-line-width
   rule. Original definition and values: 0.5 and 3 line widths, fixed
   before any read. Ruling: unchanged; flagged entries stay flagged, and
   P5c reports with and without them. The counts of section 14.4 are
   under the original rules.
4. **Three hidden-line nodes, owner ruling 2026-11-09 ("Keep flagged").**
   At E2 Fig. 7 gain 0.002 rad/s (18 px off), E2 Fig. 7 phase 0.03 rad/s
   (21 px), and E2 Fig. 14 phase 0.03 rad/s (12 px), the theory line is
   hidden in the gridline column. The fixed 20 px trace window then
   reads an open-triangle symbol or a gridline-removal residue instead.
   The nodes store those wrong values with the true geometry in
   `ambiguous_nodes`. The owner was asked whether to narrow the window per
   curve (a setting change) and kept the window at 20 px. P5c excludes
   the three nodes by its ambiguity rule.
5. E2 Fig. 12's printed abscissa runs 0.02 to 10 MW (nine labeled
   gridlines, 0.02 to 10); the P5a pin PF10 gave 100. The last theory
   node is 7 MW, the last experimental point 7.25 MW.
6. The reading error does not cover mislabeled curves. E1 Figs. 8 and 14
   phase curves and the gain curves of several panels were first read
   on the neighbouring line (first found in the independent re-reads of
   item 3 below).

### 14.6 Checks

The judged criteria are DG-1 to DG-5 (they decide whether the record is
sound, never whether msrnoise agrees with the MSRE).

1. **DG-1** (fields of steps 1-8, schema), **DG-2** (every stored value
   recomputed from its pixels and map within 1e-12, every uncertainty from
   the rule), **DG-3** (PDF sha256; PNG sha256 and size of a fresh
   re-render): the committed files pass, 233 / 0, 1045 / 0, and 51 / 0
   (passed / failed), exit 0
   (`00runs/feedback/msre_digitize/2026-11-09/check-r5/check.json`).
   The DG-2 count moved with the fixes below (1005 at `f4b9bfd`, 1006
   after `9dbd875`, 1004 after `bd3de23`, 1045 after `524c9f0`).
2. **DG-4**, the independent re-read made by a second reader who had not
   seen the stored values: the transcription of E3 Tables III-V equals
   the first one exactly. Of 53 re-reads of the first read, 52 were within 2u.
   After the fixes, 53 of those re-reads (against the third read) and 20 new ones
   (hints set after reading the change list, stated in the fixture) lie
   within 2u, except one node (e2_fig07 phase, 0.03 rad/s: stored
   -49.82 deg, curve -54.1 deg, 2.2u), one of the three nodes of 14.5 item
   4; a strict expected failure in `tests/test_msre_digitized.py` records
   it.
3. Findings on the data, found by the independent reads and fixed. First:
   E3's printed-page offset +11 should be -11 (every E3 render page
   record; fixed `9dbd875`). Second: E1 Fig. 8 phase 5 MW nodes at 0.1 and
   0.15 rad/s lay on the 8 MW line (stored -20.8 and -11.9 deg; 5 MW
   -30.1 and -18.7 deg), the hint paths having been drawn on the
   neighbouring line (fixed `9dbd875`). An all-panel scan of trace jumps
   then re-measured every panel's hints on its own line (fixed `bd3de23`,
   third read): 19 node values or flags, 16 extrema, 37 measured
   points, and 25 reading fields changed. One change matters for the
   comparison: in E1 Fig. 8 gain the 5 and 8 MW lines run tangent between
   about 0.09 and 0.3 rad/s and had been swapped near 0.18 rad/s (840 px), so the
   dip near 0.23 rad/s belongs to the 8 MW curve, not the 5 MW curve.
   The change list was kept in scratch and is not of record. The third-read records are byte-identical on a rerun.
4. **DG-5**, a blind re-read of at least three nodes per curve and three
   points per measured set, made from an independent render before the
   stored values were opened. On the first commit `f4b9bfd`: 76 node
   reads (3 or 4 on each of the 24 curves) were all within 2u (worst
   1.24u), and 1 symbol of the 42 point reads (3 on each of the 14 sets) was
   missing from the data (E2 Fig. 7 phase). That miss led to the
   `survey` subcommand and the 26 added points of section 14.2a; the
   missed symbol is now stored. Repeated on the revised data (second
   re-read, positions taken before any stored value was opened): the 22
   added points were re-read within 2u (worst 0.85u), and all 20
   symbols that the first re-read listed as missing are stored. Four
   extrema were re-read: 1.77u (flagged, inside its plateau), 1.55u
   (flagged), consistent (E1 Fig. 8 phase 5 MW maximum), and one at 2.65u
   in omega (E2 Fig. 13 gain, the source peak), which the gap rule of
   section 14.2 now flags. The survey of section 14.2a and the pinned
   points take over completeness, with the limits stated there.

### 14.7 E3 normalization statements, and E2 Fig. 12

E3 does not say whether the magnitude ratios of Tables III-V are
normalized. The statements it makes on normalization, with locators
(short quotes; full ones are in `e3_tables_3_5.yaml`):

1. p. 94 (PDF p. 105): for the zero-power 127 x 5 rod-demand test of
   Fig. 26a, "normalized by multiplying by 1.75", and normalization was
   "usually necessary" with a PRBS in rod-demand tests.
2. p. 97 (PDF p. 108), caption of Fig. 26(c): eight periods of a
   127 x 3 PRBS at 8 MW, magnitude ratio "multiplying by 1.30". Table VIII
   gives Fig. 26(c) for test 27341, the test of Tables III-V.
3. p. 98 (PDF p. 109), caption of Fig. 26(d): five periods of 127 x 5 at
   8 MW, factor 1.36.
4. p. 99 (PDF p. 110): the text assigns the signals of Figs. 26c and 26d
   the other way round (26c five periods of 127 x 5; 26d eight cycles of
   127 x 3), with the factors 1.30 and 1.36 "to agree with the
   theoretical curve at 0.4 rad/sec". The record keeps both and decides
   neither.
5. pp. 101-102 (PDF pp. 112-113): factors "often necessary", the shapes
   "in accord".

Whether Tables III-V are normalized, and by which factor, is for P5c's
rule (R1). E2 Fig. 12: the abscissa ends at 10 MW (section 14.5, item 5).

### 14.8 What this section does not claim

No msrnoise-versus-MSRE statement; no value of the reading uncertainty
beyond the rule above; no check against a second digitizer or against any
tabulated value except E3 (E1 and E2 have none); no 1-D-versus-3-D
statement (P5c). The data are third-party values read from figures and
stay under their sources' terms (README, "License").

### 14.9 Data package

The readings of this section, with their sources, calibrations,
uncertainties, and check counts, are also written as plain CSV by
`scripts/msre_data_package.py` (card TASK-20261202-01 G6; docs/reference/msre_void.md, "MSRE
digitized data package").

## 15. Comparison with the MSRE (card TASK-20261027-03 P5c)

This section compares a one-dimensional MSRE model, built on the
production feedback kernel of sections 5 to 8, with the digitized
published responses of section 14. It reports; it judges nothing about
agreement. Only the seven validity checks V1 to V7 are judged, and they
decide whether the record is sound. Files: `scripts/msre_feedback_compare.py`
(`run`, `summary`; docs/reference/feedback_runs.md, "MSRE frequency-response comparison"),
`configs/feedback/msre_235u.yaml`, `configs/feedback/msre_233u.yaml`. Code
`2167730`, tests `2adf3cc`. Every number below is in the summary of record
`00runs/feedback/2026-11-09/p5c-summary-M4096/summary.json` (schema
`msrnoise.feedback.msre_compare.p5c`, `passed` true) or in the run records
beside it; where this section rounds, the file has the full value.

### 15.1 Run of record

The run directory of each mesh of record holds 217 runs: both fuels at 0, 1, 5, and 8 MW
with `r_T` in {0, 0.5, 1}, at M/2 and M; the 235U period set (the 11 powers
plus every power read for an E2 Fig. 12 point, grid G2) at M/2 and M; the
sensitivities S1 to S5 at M; the zero-power static system (R6); and the system
and zero-power checks. The runs are on owl (SkylakeX), six processes of one
thread, from a clean clone at `2167730` (`tree_dirty` false; `script_sha256`
`cb1b1217...`). The parent process sets the six thread variables
(`OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`, `MKL_NUM_THREADS`,
`NUMEXPR_NUM_THREADS`, `VECLIB_MAXIMUM_THREADS`, `BLIS_NUM_THREADS`) to 1
at the top of `scripts/msre_feedback_compare.py`, before numpy is imported
(when it runs as a script); the spawned workers inherit them, and
`_init_worker` sets them again. The ENDF/B-VII.1 `U235.h5` and `U233.h5` sha256 match the
pinned values (V1).

| mesh M | records | wall (s) | V5 | worst V5 ratio |
| --- | --- | --- | --- | --- |
| 1024 | `p5c-run-M1024` | 496.6 | fails, 7 of 74 pairs | 3.09 |
| 2048 | `p5c-run-M2048` | 918.1 | fails, 5 of 74 pairs | 1.64 |
| 4096 | `p5c-run-M4096` | 1901.6 | passes, 74 pairs | 0.84 |

(`00runs/feedback/2026-11-09/`; wall from the driver records; the V5 ratio
is a reading's change between M/2 and M over a quarter of its consistency
band, so 1 is the allowance.) The mesh rule was fixed before the first run:
start at M = 1024, rerun the whole matrix at 2048 and then 4096 if V5
fails, and stop for the owner if 4096 fails. It was applied as written.
The worst ratio fell by 1.9 and then 1.9 per doubling, as expected of the
first-order upwind salt rows. **The readings of record are those at
M = 4096**; the 1024 and 2048 records are kept and are not used.

### 15.2 The model

One neutron group on a slab of length L = 170.027 cm (the deck lattice
height, `docs/MSRE_OPENMC_TFM.md`, line 313) with zero-flux faces and a
uniform mesh; D = 1.0 cm and `nu_sigma_f` = 1.0e-2 /cm set by hand, the
absorption cross section from the criticality scan; the speed from the
generation time, `v = 1/(Lambda nu_sigma_f)`; salt speed u = L/8.46 s =
20.0978 cm/s (the core transit of E1 Table I); precursor loop 16.73 s,
all salt returning. Six delayed families with the ENDF/B-VII.1 decay
constants and relative yields of the fuel (the sources print no six-group
set), scaled to the stationary beta of E1 Table I (6.66e-3 for 235U,
2.9e-3 for 233U). Thermal data: `Wc` = 3.6e5 W/K at every power (the 40 F
core rise at 8 MW, E1 p. 119, gives a 22.22 K rise and a fuel heat capacity
of 3.0456e6 J/K), graphite 6.444e6 J/K, conductance 3.6e4 W/K, fuel power
fraction 0.934, `nodes='cells'`. The reactivity coefficients are those of
E1 Table I per kelvin: 235U salt -8.712e-5 and graphite -6.66e-5; 233U
-1.1034e-4 and -5.814e-5. The generation time is 2.4e-4 s (235U) and
4.0e-4 s (233U). The loop-return fraction `r_T` of the temperature is
0, 0.5, and 1; each is reported and none is preferred or fitted. The input
is a uniform absorption perturbation, with its reactivity `rho_A` from
central differences of k (-100.1 cm for 233U and -100.3 cm for 235U at
4096 cells); the compared transfer is `K_rho = power
response / rho_A`, the relative power per unit reactivity of E1. The
temperature-resolution limit `omega_T` is 1.513 rad/s at 4096 cells.

What the model is not. These limits stand behind every reading, and a
difference between msrnoise and the MSRE is read against them, not as a
defect of the solver:

1. One axial dimension: no radial flux, importance, or flow distribution,
   no upper or lower head, and no downcomer, so the whole core transit is in
   the lattice and the weights are those of a bare 170 cm slab.
2. One neutron group with D chosen, not derived. Changing D to 0.5 or
   2.0 cm moves the gain bands by at most 0.96 % (section 15.5, R7).
3. A pure-delay loop with a temperature return fraction: no heat
   exchanger, secondary loop, radiator, or mixing pot.
4. ENDF/B-VII.1 group constants, not the unprinted set of E1.
5. No decay heat; linear response with constant coefficients.
6. E1's own model is also a point-kinetics model, with nine core sections
   (E1 pp. 121 and 123).

### 15.3 Validity checks (judged)

All seven pass at M = 4096 (`checks` in the summary).

| Check | What it verifies | Value at 4096 |
| --- | --- | --- |
| V1 | config, digitized YAML, and PDF sha256 in every manifest; ENDF h5 sha256 | all match, none absent (V1 accepts `match`, `absent` and `unreadable`; only `mismatch` fails; see the note below) |
| V2 | every system critical (the library's refusals stand) | no failures |
| V3 | `reactivity_coefficients` within 1e-6 per channel; `rho_A` at `delta` and `delta/2` within 1e-6 | worst coefficient 1.2e-8; worst `rho_A` difference 2.5e-7 |
| V4 | backward error of each kernel solve at most 1e-10 | worst 2.0e-14 over 207 runs |
| V5 | mesh M against M/2 within a quarter of the consistency band | 74 pairs, 2053 readings, worst ratio 0.84 |
| V6 | zero-power open-loop FV responses against `flowing.harmonic_reference_cell_averages`, 2e-2 | worst 5.2e-4 (235U, 320 points) and 6.2e-4 (233U, 318); no point excluded |
| V7 | record completeness: case sha256, pins, commit, tree, script sha256, record body, derived values, a driver record with `host_label`, `environment`, and `commit`; for kernel runs, that the arrays `omega_T` and `thermal_above_omega_res` are present (their values are not judged) | 217 of 217 planned runs, none unplanned |

Note on V1 (changes after the results of record, found by review on
2026-11-24). The record's V1 is unchanged: the status of the ENDF h5 pin
in its runs is `match`. The status list of the code at the run, `match` and
`absent`, was widened by `78b62cab` (2026-11-09, after `2167730`) to accept
`unreadable` (an `OSError` other than "not found"), which V1 treats as
absent; `41063307` (2026-11-14) changed `tree_identity` only (a path's first
character is kept), which no check reads. No judged value of the record
changed.

What the summary does not fail on: V7 lists run ids that are not in the plan
(`checks.V7.unplanned_run_ids`) and still passes, so read that field. It is
empty in the summary of record.

The V3 values are per system in `checks.V3.values`; the table gives the
largest over the six systems (coefficient 1.2e-8, salt channel of 233U;
`rho_A` pair 2.5e-7, 235U with D = 2 cm; 1.2e-7 for 233U at 4096 cells).

### 15.4 Decisions made while running

Before any 1024-cell run, three judgment calls were logged:

1. Digitized frequencies that agree within 1e-9 relative are merged (axis-map
   round-off), so a curve and a point set read at the same node share one
   model frequency.
2. R1 points above `omega_T` are kept and flagged, not dropped.
3. V7 checks the run ids against the planned list.

Rules fixed in the card (not changed after results) that decide what is
shown:

1. **No substitution.** A source value flagged ambiguous by the digitizer
   (two curves within three line widths, the gap rule, the three hidden-line
   nodes of the owner ruling of 2026-11-09) is never replaced by a
   neighboring value. In the primary view such a reading is "unavailable".
   A second view, "with ambiguous", includes them and is recorded beside it.
2. **E3 is read by phase only.** E3 states that the magnitude ratios of
   test 27341 were normalized (Fig. 26(c), factor 1.30; section 14.7), so
   the magnitudes of Tables III to V are not compared. This is an inference
   from the caption: E3 does not say it of the tables.
3. **R5 is unavailable on every curve.** The rule compares the slope near
   1e-3 rad/s with the slope of the source curve at 1e-3, 2e-3, and
   3e-3 rad/s. No digitized gain node lies at 1e-3 rad/s (the first is at
   1.5e-3 or later: 3e-3 for E1 Fig. 8 and 7e-3 for the zero-power curve of E1
   Fig. 14 and for E2 Fig. 14, an 8 MW curve), and the rule allows no extrapolation. The reason recorded for
   every curve is "source at 0.001: outside the digitized node span". The
   model's slope is still recorded (section 15.5). A summary-only rerun
   would be needed if the owner rules otherwise.
4. **The source interval of R3 is a one-sided walk.** From the dip, the
   interval counts every node beyond the extremum, in the extremum's own
   direction, as inside while it stays within 2 u_G of the minimum. A dip
   whose right shoulder is lower than 2 u_G therefore runs to the end of the
   curve. For E1 Fig. 8 at 1, 5, and 8 MW in the with-ambiguous view the
   recorded `I_dip` ends at 7.47 to 7.50 rad/s (right end open). A two-sided reading changes no verdict
   on the 20 M1 runs at M = 4096; it is not the recorded rule.

No threshold, rule, or digitized value was changed after the results;
the V1 status list was widened afterwards, as the note after the table
of section 15.3 records.

### 15.5 Readings (reported, not judged)

In the tables, `*` marks "consistent" (within twice the combined
uncertainty, with no allowance for model error) and a bracket gives the
points consistent over the points in the band. "n/a" means unavailable
under the rules above. The bands are B1 [1e-3, 2e-2), B2 [2e-2, 0.15),
B3 [0.15, 0.40], and B4 (0.40, 10] rad/s.

**R0, model facts.** The circulating delayed fraction and the reactivity
loss are the model's own and are never tuned.

| fuel | quantity | msrnoise | source | words |
| --- | --- | --- | --- | --- |
| 235U | `beta_circ` | 4.144e-3 | 3.62e-3 (E1 Table I) | differs by a factor of 1.1 |
| 235U | `beta_circ` | 4.144e-3 | 4.44e-3 (E3 Table II) | differs by a factor of 0.93 |
| 235U | `beta_circ` | 4.144e-3 | 4.54e-3 (zero-power measurement) | differs by a factor of 0.91 |
| 235U | circulation loss | -2.936e-3 | -2.22e-3 (E3 Table II) | differs by a factor of 1.3 |
| 235U | circulation loss | -2.936e-3 | -2.12e-3 (zero-power measurement) | differs by a factor of 1.4 |
| 233U | `beta_circ` | 1.631e-3 | 1.9e-3 (E1 Table I) | differs by a factor of 0.86 |
| 233U | `beta_circ` | 1.631e-3 | 1.71e-3 (E3 Table II) | differs by a factor of 0.95 |
| 233U | circulation loss | -1.459e-3 | -0.93e-3 (E3 Table II) | differs by a factor of 1.6 |

The loss is `1/k_static - 1/k_flow` with k from `surrogate.lambda_mode` on
the same mesh, and `beta_circ` is the unweighted `sum lambda_i int_core C_i
dx / int nu_sigma_f phi0 dx` of E1 p. 119. The 235U sources differ among
themselves by a factor of 1.25 (3.62e-3 against 4.54e-3); see section 15.7.

*Note of 2026-12-01 (owner ruling of 2026-11-30; the table above is kept as
recorded).* The `beta_circ` rows set the unweighted fraction beside sources
that are importance-weighted: the 4.44e-3 of E3 Table II, the 4.54e-3
(`beta_T` minus the measured 0.212 % loss, ORNL-TM-2318, Sec. 2.3, pp. 17-18),
and for 233U the 1.71e-3 of E3 Table II. Only the E1 Table I values (3.62e-3
and 1.9e-3) are unweighted like the model's. Like for like, the
importance-weighted quantity is `beta_T + delta_rho_circ`, with `delta_rho_circ
= 1/k_static - 1/k_flow` the loss of the table. The values of the unmodified
baseline, from the S9 summary's R0 reading (section 17.8):

| fuel | quantity | msrnoise | source | words |
| --- | --- | --- | --- | --- |
| 235U | `beta_T + delta_rho_circ` | 3.724e-3 | 4.54e-3 (zero-power measurement) | differs by a factor of 0.82 |
| 235U | `beta_T + delta_rho_circ` | 3.724e-3 | 4.43e-3 (report model, TM-2318) | differs by a factor of 0.84 |
| 235U | `beta_T + delta_rho_circ` | 3.724e-3 | 4.44e-3 (Prince, E3 Table II) | differs by a factor of 0.84 |
| 233U | `beta_T + delta_rho_circ` | 1.441e-3 | 1.71e-3 (E3 Table II) | differs by a factor of 0.84 |

The unweighted 4.144e-3 against 3.62e-3 (factor 1.1), the 233U 1.631e-3
against 1.9e-3 (factor 0.86), and the loss rows stand. The unweighted and the
importance-weighted fractions of the model are 4.144e-3 and 3.724e-3, so the
mismatch of the earlier table (factors 0.93 and 0.91 against the weighted
sources) was a property of the comparison, not of the model: like for like
the baseline lies a factor of 0.82 to 0.84 below the weighted sources.

**R1, gain ratio and phase difference** (E1 theory curves, medians of the
unambiguous points per band; gain as msrnoise over source, phase as
msrnoise minus source in degrees):

| fuel | P (MW) | r_T | gain B1 | gain B2 | gain B3 | phase B2 | phase B3 | phase B4 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 235U | 1 | 0 | 4.44 (0/7) | 1.15 (1/2) | n/a | -2* (3/5) | -7 (1/3) | n/a |
| 235U | 1 | 0.5 | 2.14 (0/7) | 1.19 (1/2) | n/a | +5 (2/5) | -11 (0/3) | n/a |
| 235U | 1 | 1 | 0.69 (0/7) | 1.89 (0/2) | n/a | +4* (3/5) | -16 (0/3) | n/a |
| 235U | 5 | 0 | 5.35 (0/7) | 1.59 (0/3) | n/a | -1* (1/1) | +3* (1/3) | -19 (0/1) |
| 235U | 5 | 0.5 | 2.55 (0/7) | 1.15 (0/3) | n/a | +1* (1/1) | -11 (0/3) | -12 (0/1) |
| 235U | 5 | 1 | 0.74 (0/7) | 1.00* (1/3) | n/a | -3* (1/1) | -18 (0/3) | +22 (0/1) |
| 235U | 8 | 0 | 4.76 (0/7) | 1.80 (0/3) | n/a | +5 (1/2) | -9 (0/2) | -18 (0/1) |
| 235U | 8 | 0.5 | 2.28 (0/7) | 1.22 (0/3) | n/a | -0* (0/2) | -12 (1/2) | -8 (0/1) |
| 235U | 8 | 1 | 0.68 (0/7) | 0.94* (1/3) | n/a | -6 (0/2) | -18 (0/2) | +21 (0/1) |
| 233U | 1 | 0 | 6.67 (0/7) | 1.70 (0/1) | n/a | -19 (0/4) | -1* (2/3) | n/a |
| 233U | 1 | 0.5 | 3.04 (0/7) | 1.23 (0/1) | n/a | -5 (0/4) | -12 (0/3) | n/a |
| 233U | 1 | 1 | 0.86 (0/7) | 1.01* (1/1) | n/a | +0* (0/4) | -23 (0/3) | n/a |
| 233U | 5 | 0 | 5.12 (0/7) | 1.16 (2/5) | 1.22 (0/1) | -14 (0/4) | -1* (0/2) | -9 (0/2) |
| 233U | 5 | 0.5 | 2.33 (0/7) | 1.08* (3/5) | 1.90 (0/1) | +8 (0/4) | -2* (0/2) | -8 (1/2) |
| 233U | 5 | 1 | 0.65 (0/7) | 1.13 (0/5) | 2.72 (0/1) | +33 (0/4) | -2* (0/2) | +0* (0/2) |
| 233U | 8 | 0 | 5.09 (0/7) | 1.26 (2/5) | 1.23 (1/2) | -25 (0/3) | +8 (0/3) | -2* (2/2) |
| 233U | 8 | 0.5 | 2.32 (0/7) | 1.10* (3/5) | 1.59 (0/2) | +12 (0/3) | -12 (0/3) | -7 (1/2) |
| 233U | 8 | 1 | 0.66 (0/7) | 1.06* (1/5) | 2.18 (0/2) | +41 (0/3) | -34 (0/3) | -4 (0/2) |

(235U: E1 Fig. 8; 233U: E1 Fig. 14. E1 Fig. 8 has no unambiguous gain node
above 0.15 rad/s, because its curves coincide there. The ambiguous-view
medians, the 10-90 percentile ranges, and E2 Figs. 13 and 14 are in the
summary.) Several features are noteworthy:

1. In B1 the gain differs by a factor of 4.4 to 6.7 at `r_T` = 0, 2.1 to 3.0
   at 0.5, and 0.65 to 0.86 at 1, with 0 of 7 points consistent in every
   case. The source value lies between the `r_T` = 0.5 and 1 values
   ("bracketed by r_T = 0.5 and 1" in the record).
2. In B2 the gain medians are 0.94 to 1.89; 6 of the 18 are consistent, all
   at `r_T` = 0.5 or 1.
3. At `r_T` = 0.5 the E1 phase medians of B2 to B4 lie within 12.5 deg of
   the source (-12.5 to +12.3 deg); B1 has unambiguous phase points only at
   1 MW, with medians -16.45 deg (235U, Fig. 8) and -30.9 deg (233U, Fig. 14);
   at `r_T` = 0 they reach -25 deg (B2, 233U
   8 MW) and at `r_T` = 1 +41 deg (B2, same case).
4. The E2 measured sets (Figs. 13 and 14) and the E2 theory curves are in
   the summary, in the same bands. The digitizer flags 192 of the 418
   measured points ambiguous (section 14.4); the primary view excludes them.

**R1, E3 Tables III to V** (233U, 8 MW, test 27341; phase only, model
minus source, degrees; the source phases are 69.5, -26.0, and -46.0 deg at
0.016491, 0.49474, and 0.98947 rad/s, the mean of the CABS and FOURCO
entries):

| r_T | Table III | Table IV | Table V |
| --- | --- | --- | --- |
| 0 | -51.1 | +22.2 | +21.3 |
| 0.5 | -31.3 | +18.4 | +21.1 |
| 1 | +16.9 | -15.1 | +14.8 |

None is consistent (the source uncertainty is 1.4 to 5.3 deg).

**R2, main peak.** Model gain-peak frequency in rad/s (`omega_pk`; zero
power has no peak, both fuels):

| fuel | r_T | 1 MW | 5 MW | 8 MW |
| --- | --- | --- | --- | --- |
| 235U | 0 | 0.0089 | 0.0212 | 0.0273 |
| 235U | 0.5 | 0.0164 | 0.0794 | 0.0991 |
| 235U | 1 | 0.0252 | 0.0728 | 0.0944 |
| 233U | 0 | 0.0110 | 0.0266 | 0.0351 |
| 233U | 0.5 | 0.0462 | 0.1157 | 0.1265 |
| 233U | 1 | 0.0427 | 0.1134 | 0.1274 |

In the primary view the source peak is available for two curves only:
235U 1 MW (E1 Fig. 8, source 0.0151 rad/s) and 233U 5 MW (E1 Fig. 14,
source 0.0856 rad/s). For 235U 1 MW msrnoise differs by a factor of 0.58 at
`r_T` = 0, is consistent at 0.5, and differs by a factor of 1.6 at 1; for
233U 5 MW it differs by a factor of 0.34 at 0 and is consistent at 0.5 and 1. All
other source peaks are flagged ambiguous (a neighboring curve within three
line widths, an ambiguous node in the interval walk, or, for E2 Fig. 13,
a trace gap of 49 columns beside the plateau). In the with-ambiguous view
the 8 MW 235U peak (E1 Fig. 8, 0.0671 rad/s; E2 Fig. 13 theory,
0.0554 rad/s) is consistent at `r_T` = 0.5 and 1 and differs by a factor of
0.39 and 0.42 at 0.

**R3, loop dip.** The model dip lies at 0.240 to 0.257 rad/s at
`r_T` = 0.5 (235U 5 and 8 MW; 233U 1, 5, and 8 MW; none at 235U 1 MW) and
0.2455 to 0.2512 rad/s at `r_T` = 1, against 2 pi/25.19 s = 0.2494 rad/s.
The dip ratio `R` falls from 0.275 to 0.736 at `r_T` = 0.5 to 0.024 to
0.312 at `r_T` = 1; at `r_T` = 0 a dip is present only at 235U 5 MW and
233U (R 0.84 to 0.91). The source dip is available only for E2 Fig. 13
(235U, 8 MW, theory, 0.2475 rad/s, `R_src` 0.655): the dip frequency is
consistent at `r_T` = 0.5 and 1, and the dip ratio differs by a factor of
0.64 at 0.5 (R 0.417) and 0.068 at 1 (R 0.0445); at `r_T` = 0 msrnoise
has no dip ("dip in the source only"). Of the 19 M1 dip readings at
M = 4096 (curve readings per view: 2 primary, 17 with-ambiguous; the two
primary E2 Fig. 13 readings are counted again in the second view) the dip frequency is consistent
in 15 (both views) and the dip ratio in none. In the S1 and S2 systems
8 readings have a consistent dip ratio (S1 5 and S2 2 with-ambiguous,
S2 1 primary).

**R4, natural period against power** (235U; `T_pk = 2 pi/omega_pk` of the
gain peak, ratio msrnoise over source):

| source | P (MW) | T_src (min) | r_T 0 | r_T 0.5 | r_T 1 |
| --- | --- | --- | --- | --- | --- |
| E1 Fig. 9 theory | 0.2 | 15.99 | 4.51 | 1.28 | 0.64 |
| E1 Fig. 9 theory | 0.5 | 10.37 | 1.79 | 1.04* | 0.60 |
| E1 Fig. 9 theory | 1 | 7.43 | 1.59 | 0.86 | 0.56 |
| E1 Fig. 9 theory | 2 | 5.01 | 1.60 | 0.55 | 0.53 |
| E1 Fig. 9 theory | 5 | 2.40 | 2.07 | 0.55 | 0.60 |
| E1 Fig. 9 theory | 8 | 1.56 | 2.45 | 0.68 | 0.71 |
| E1 Fig. 9 theory | 10 | 1.26 | 2.68 | 0.77 | 0.80 |
| E2 Fig. 12 points | 0.0752 | 29.87 | -- | 4.30 | 0.57 |
| E2 Fig. 12 points | 0.471 | 10.90 | 1.78 | 1.03* | 0.59 |
| E2 Fig. 12 points | 2.47 | 4.29 | 1.67 | 0.51 | 0.54 |
| E2 Fig. 12 points | 4.85 | 2.42 | 2.08 | 0.55 | 0.61 |
| E2 Fig. 12 points | 6.68 | 1.87 | 2.26 | 0.61 | 0.65 |
| E2 Fig. 12 theory | 0.2 | 15.73 | 4.59 | 1.30 | 0.65 |
| E2 Fig. 12 theory | 0.5 | 9.86 | 1.88 | 1.09* | 0.63 |
| E2 Fig. 12 theory | 1 | 7.07 | 1.67 | 0.90* | 0.59 |
| E2 Fig. 12 theory | 2 | 4.59 | 1.75 | 0.60 | 0.58 |
| E2 Fig. 12 theory | 5 | 2.41 | 2.06 | 0.55 | 0.60 |


(Subset of powers; the summary has all.) Of 88 `T_pk` readings in the
primary view, 7 are consistent, all at `r_T` = 0.5 and between 0.47 and
1.04 MW. At `r_T` = 0 the ratio is 1.6 to 4.6, at `r_T` = 1 it is 0.53 to
0.80 for P of at least 0.2 MW, and at `r_T` = 0.5 it falls from 1.3 at
0.2 MW to 0.51 at 2.5 MW and rises to 0.77 at 10 MW. Below 0.2 MW the
ratios at `r_T` = 0.5 are 4.3 to 5.1 (0.075 MW) and 2.0 (0.1 MW). The
damped estimate `T_d` exists for 31 comparisons and is consistent in none.
`T_pk` is the primary reading of the natural period. E1 (p. 125) says that
the natural period may be obtained either from the transient response or from
the location of the dominant amplitude peak of the frequency response, and
gives its dependence on power in Fig. 9; E2 (p. 110) refers to that figure
for its Fig. 12. `T_pk` is therefore one of E1's two definitions, and the
source does not say which one made Fig. 9.

*Note of 2026-12-23 on `T_d`.* `T_d` uses the formula for a low-pass gain,
which does not suit this gain; do not use it. The readings on `T_pk` are not
affected.

**R5, low-frequency slope.** Unavailable on every curve (section 15.4). The
model's log-log slope of `|K_rho|` over the five points nearest 1e-3 to
3e-3 rad/s, recorded without comparison, is 0.089 to 0.116 at `r_T` = 0,
0.101 to 0.125 at 0.5, and 0.991 to 1.012 at 1 (powers above zero); at zero
power it is -0.992 (235U) and -0.988 (233U).

**R6, zero-power static fuel** (E2 Fig. 7, 235U, `stagnant_system`, 64
cells). The theory line is consistent in gain in B2 to B4 (medians 1.14,
1.07, 1.03; 3 of 5, 3 of 3, 8 of 8 points) and differs by a factor of 1.22
in B1 (0 of 6). Its phase is consistent in all four bands (medians -0.9 to
-3.5 deg). The four measured pulse sets and the noise analysis are in the
summary; their gain medians range from 0.89 to 2.56. There is no 233U
counterpart in the sources.

**R7, sensitivities.** Change of each R1 band median from the primary run,
as factors, over every band of every curve at M = 4096 (the number of band
values in parentheses):

| sensitivity | gain factor | phase change (deg) | `omega_pk` factor |
| --- | --- | --- | --- |
| S1, `nodes=1` | 0.62 to 2.15 (81) | -50.5 to +57.7 | 0.95 to 1.26 |
| S2, Table I M_f literal | 0.92 to 3.13 (81) | -42.2 to +12.0 | 0.36 to 0.89 |
| S3, E3 Table II coefficients (235U) | 1.00 to 1.19 (42) | -6.6 to +3.9 | 0.91 to 1.05 |
| S4, fission mode | within 1.7e-5 of 1 (31) | at most 0.014 | within 6.6e-7 of 1 |
| S5, D = 0.5 cm | within 0.96 % (12) | at most 0.30 | within 0.27 % |
| S5, D = 2 cm | within 0.50 % (12) | at most 0.15 | within 0.14 % |

S1 and S2 change the gain bands by factors of 0.62 to 3.1, and S1 changes
the dip ratio by a factor of 1.2 to 25. S4 and S5 change no reading by more
than 1 % (the phases by 0.30 deg), so the choice of reactivity input and of
D does not drive the differences.

### 15.6 The one-dimensional statement

The model has one axial dimension. The published responses are of a
three-dimensional core with a heat exchanger and a radiator. Within that
limit the readings say the following, at `r_T` = 0.5 unless stated:

1. The loop dip lies at 0.240 to 0.257 rad/s, against 2 pi/25.19 s =
   0.2494 rad/s; for E2 Fig. 13 (235U, 8 MW; source dip 0.2475 rad/s) the
   dip frequency is consistent.
2. The gain peak is consistent for the two primary curves with an
   available source peak (235U 1 MW, 233U 5 MW) and, in the
   with-ambiguous view, for the 8 MW curves of E1 Fig. 8 and E2 Fig. 13.
3. At `r_T` = 0.5 the phase medians of the E1 curves in B2 to B4 lie within
   12.5 deg of the source (-12.5 to +12.3 deg); the two B1 medians are -16.45
   deg (235U, Fig. 8) and -30.9 deg (233U, Fig. 14).
4. The dip depth differs by a factor of 0.64 against E2 Fig. 13 (0.068 at
   `r_T` = 1), and the low-frequency gain (B1) by a factor of 2.1 to 3.0;
   the source B1 gain lies between the `r_T` = 0.5 and 1 results.
5. The natural period `T_pk` differs by a factor of 0.51 to 0.77 from E1
   Fig. 9 and E2 Fig. 12 at 2 MW and above, and is consistent only between
   0.47 and 1.04 MW.

E2 ascribes the too deep theoretical dip at about 0.24 rad/s to too little
mixing for both fuels: 235U at 7.5 MW (Fig. 11, p. 109, continued on p. 110)
and 233U (Fig. 14, p. 113). E1 (p. 129) also says that the 235U experiments
showed a much smaller dip than a model with pure time delays predicted. This
model has no such mixing. The data support no
statement beyond this list: a bare-slab model with a lumped return
fraction is not a test of the MSRE's behavior, and a difference is not
read as a solver defect (section 15.2).

### 15.7 The sources disagree, and a correction to an earlier note

1. The circulating delayed fraction of 235U is 3.62e-3 (E1 Table I),
   4.44e-3 (E3 Table II), and 4.54e-3 (zero-power measurement); the
   circulation loss is -0.222 and -0.212 % dk/k against the model's
   -0.294 %. E1 Table I is the primary source for the coefficients (the
   card's rule), E3 Table II's 235U coefficients are the sensitivity S3, and
   the three circulating values appear only in R0.
2. A note on E2, recorded in the card and not edited into the source (an
   earlier planning note read it otherwise): the sentence of E2 p. 113 on a
   too deep dip at 0.24 rad/s belongs to Fig. 14, which is the 233U fuel at 8
   MW, and Figs. 14 and 15 belong to the 233U section. The remark is not
   limited to 233U: E2 p. 109 says the same of Fig. 11 (235U, 7.5 MW).
   The E2 Fig. 12 power axis ends at 10 MW (section 14.5), not at 100 MW.

### 15.8 What this section does not claim

No agreement or disagreement of msrnoise with the MSRE beyond the readings
above; no fitted `r_T`; no statement from E3's magnitudes (not compared); no
low-frequency slope comparison (R5); no energy-dependent or three-
dimensional effect; the stated limits of section 15.2 apply to every
number. The readings of record are those at M = 4096.

## 16. The plant of the MSRE (card TASK-20261027-03 P6)

Phase P6 gives the closed-loop kernel a frequency-dependent loop return:
the heat exchanger, the secondary loop, the radiator, and the piping
between the core outlet and the core inlet (field list D12 of the card).
Section 16.1 (phase P6a) is the intake of the MSRE values only. It writes
no library code and runs no msrnoise model. Section 16.2 (phase P6b) is the
library `feedback.PlantReturn`, with the toy plant `tP` and no MSRE value.
Section 16.3 (phase P6c) reruns the comparison of section 15 with the plant
in the place of the return fraction. Sections 14 and 15 stay as written.

### 16.1 Plant parameters of the MSRE: source intake (phase P6a)

Files: `configs/feedback/msre_plant.yaml` (format `msrnoise-msre-plant/1`,
`msrnoise_values_seen: false`) and `scripts/msre_digitize.py render --set
p6a`, code `d5089c1` and `e7247de`, merge `f911818`; tests
`tests/test_msre_plant.py` (`781f52b`). The head sha256 of the YAML is
`38a619651744dbf01b61420c46f922f35fcdcc48e9a3c67020718a667c259a51`. Its 16 D12 values and
locators are those of `d5089c1`; `e7247de` corrected one locator note (Table 5)
and added `table6_design_column`, and the later commit changed only the
page-reading text. The YAML is the record of every
value below, with one exception: `n_2` of the heat exchanger, fuel side,
1.366, is not a YAML entry (owner decision 2026-11-24, to keep the
pinned file unchanged; its locator is in PI-5 below). This section quotes its numbers and none from an msrnoise
result. No value is fitted, scaled to match a response, or taken from a
run. The third-party terms are in README, "License", "Not offered under
MPL-2.0".

**Sources.** The search followed the card's order: E1, E2, then the
candidates ORNL-TM-1070, ORNL-TM-2571, ORNL-TM-1647 (all `search`
entries of the YAML). A value is taken from the first source that prints
it. The public archive copies are cited by URL and sha256 in the YAML and
are not distributed.

| Id | Source | Printed-page offset | sha256 (first 8) | Use |
| --- | --- | --- | --- | --- |
| E1 | Kerlin, Ball, Steffy, Nucl. Technol. 10 (1971) 118-132 | +117 | `9fddba9d` | Fig. 6 delays and mixing pot; Table I sums |
| E2 | Kerlin, Ball, Steffy, Buckner, Nucl. Technol. 10 (1971) 103-117 | +102 | `bce9fb79` | searched; no plant parameter printed |
| TM1070 | Ball, Kerlin, ORNL-TM-1070 (1965) | -6 | `b3a291e3` | Appendix B, Table 6, Eqs. (A.32)-(A.37): every exchanger, radiator, and piping value |
| TM2571 | Steffy, Wood, ORNL-TM-2571 (1969) | -4 | `abf9e1f6` | Fig. 1 repeats E1 Fig. 6; no coefficient |
| TM1647 | Kerlin, Ball, ORNL-TM-1647 (1966) | -4 | `c86a0fc0` | Table 1 coefficients, recorded and unused |

E1 prints the structure (Fig. 4, Eqs. (9)-(17), Table I) and the four
piping delays and the mixing pot (Fig. 6), but no heat-transfer
coefficient, heat capacity, or lump residence time. Those come from
TM1070. Its "heat exchanger fluid 1" is the coolant and "fluid 2" the
fuel (YAML rule F1), the reverse of D12's lump labels; the table below
uses D12's names. Two rules of TM1070 turn its numbers into D12 lumps
(YAML rules L1 and L2): each fluid path is two well-stirred lumps of
residence `t*/2`, and the heat-transfer coefficient of one lump is half
the path's total `hA`. TM1070 defines `tau = M C_p/hA` and
`n = hA/(W C_p)` below Eq. (A.37) (rule D1). The `1965
frequency-response, eigenvalue, and extrema determinations` row and
column are used; the extrema row is a different parameter set (rule ROW).

**Values.** Locators are source, PDF page, printed page. "Printed" is one
printed number after the stated conversion; "derived" is formed from
printed numbers by rule D1 (see the rulings below). Conversions are
exact: 1 MW/degF = 1.8e+6 W/K and 1 MW s/degF = 1.8e+6 J/K.

| D12 field (YAML name) | Value | Status | Printed input and locator |
| --- | --- | --- | --- |
| mixing pot (`mixing_s`) | 2.0 s | printed | 2 s, E1 Fig. 6, PDF 6, p. 123 |
| hot leg (`hot_leg_delay_s`) | 3.77 s | printed | 3.77 s, E1 Fig. 6, PDF 6, p. 123 |
| cold leg (`cold_leg_delay_s`) | 8.67 s | printed | 8.67 s, E1 Fig. 6, PDF 6, p. 123 |
| exchanger fuel residence (`hx_primary_residence_s`) | 1.145 s, 1.145 s | printed | `t*_2` 2.29 s, TM1070 App. B, PDF 75, p. 69 |
| exchanger fuel `hA` (`hx_primary_hA_W_per_K`) | 218160 W/K per lump | printed | 0.2424 MW/degF total, TM1070 Table 6, PDF 47, p. 41 |
| exchanger metal capacity (`hx_metal_capacity_J_per_K`) | 132840 J/K | printed | 0.0738 MW s/degF, TM1070 Table 6, PDF 47, p. 41 |
| exchanger coolant `hA` (`hx_secondary_hA_W_per_K`) | 116640 W/K per lump | printed | 0.1296 MW/degF total, TM1070 Table 6, PDF 47, p. 41 |
| exchanger coolant residence (`hx_secondary_residence_s`) | 1.005 s, 1.005 s | printed | `t*_1` 2.01 s, TM1070 App. B, PDF 75, p. 69 |
| coolant capacity rate `W2` (`secondary_capacity_rate_W_per_K`) | 212072.727 W/K | derived | `hA`(coolant) 0.1296 MW/degF (Table 6, PDF 47, p. 41) over `n_1` 1.10 (App. B, PDF 75, p. 69) |
| secondary hot leg (`secondary_hot_delay_s`) | 4.71 s | printed | 4.71 s, E1 Fig. 6, PDF 6, p. 123 |
| secondary cold leg (`secondary_cold_delay_s`) | 8.24 s | printed | 8.24 s, E1 Fig. 6, PDF 6, p. 123 |
| radiator coolant residence (`rad_coolant_residence_s`) | 3.26 s, 3.26 s | printed | `t*_1` 6.52 s (radiator), TM1070 App. B, PDF 75, p. 69 |
| radiator coolant `hA` (`rad_coolant_hA_W_per_K`) | 93343.811 W/K per lump | derived | `n_1` 0.8803 (radiator) times `W2`, over 2 (App. B, PDF 75, p. 69) |
| radiator metal capacity (`rad_metal_capacity_J_per_K`) | 438715.911 J/K | derived | `tau_T1` 2.35 s (radiator, App. B, PDF 75, p. 69) times the two lump `hA` |
| air `hA` (`rad_air_hA_W_per_K`) | 22269.843 W/K | derived | that capacity over `tau_T2` 19.7 s (App. B, PDF 75, p. 69) |
| air capacity rate (`air_capacity_rate_W_per_K`) | 85950.765 W/K | derived | air `hA` over `n_2` 0.2591 (App. B, PDF 75, p. 69) |

Every printed input of the table is also stored under `inputs` in the
YAML with its unit as printed and the table row and column. The five
derived fields chain: the air capacity rate rests on the air `hA`, which
rests on the radiator metal capacity, which rests on the radiator coolant
`hA`, which rests on `W2`.
For the later source in the search order, `also_printed` records the same
quantity where it appears: the 2-s mixing pot, the 3.77, 4.71, and 8.24 s
delays in TM2571 Fig. 1 (PDF 9, p. 5) agree; TM1070 (Piping Lag Data, PDF
76, p. 70) agrees for the cold leg (8.67 s), the secondary hot leg
(4.71 s), and the secondary cold leg (8.24 s), and prints 5.77 s for the
hot leg, which is E1's 2 + 3.77 s (TM1070 has no mixing pot). The
radiator coolant `hA` is not printed anywhere in the searched sources;
TM1070 Table 5 names a "Secondary-salt radiator heat transfer
coefficient" as a sensitivity parameter without a value. The
air-side flow is printed as a mass flow only (197 lb/s, TM1070 PDF 66,
p. 60), with no specific heat of air, so no capacity rate is formed from
it.

**PI-4 (judged, passes).** The primary transit through the plant is
`tau_m + d1 + t11 + t12 + d2 = 2.0 + 3.77 + 1.145 + 1.145 + 8.67 =
16.73 s`, the reference 16.73 s of E1 Table I (PDF 5, p. 122; also
TM1070 Table 1, PDF 15, p. 9), tolerance 0.05 s. The secondary residence
sum is `1.005 + 1.005 + 4.71 + 3.26 + 3.26 + 8.24 = 21.48 s` against
E1 Table I's 21.48 s, tolerance 0.05 s. The mixing pot therefore lies
inside the 16.73 s, and the hot-leg delay is taken as printed in E1
without alteration (`pi4.mixing_pot_inside_reference: true`). Both sums
are recomputed from the stored fields by
`tests/test_msre_plant.py::test_pi4_transit_sums`.

**PI-5 (reported, not judged).** The steady 8 MW balance of the
transcribed plant (`pi5` and its comments in the YAML; the test solves
the same DC system as an 8 x 8 linear system and agrees to 1e-11):

| Quantity | Value |
| --- | --- |
| primary capacity rate the source implies, `hA`(fuel)/`n_2` = 0.2424/1.366 MW/degF | 319414 W/K, beside the model's 3.6e+5 W/K (OQ-19) |
| primary temperature rise at 8 MW | 25.046 K (source) and 22.222 K (model 3.6e+5 W/K) |
| secondary temperature rise | 37.723 K |
| air temperature rise (air side at its 10 MW data) | 93.077 K |
| radiator duty | 8 MW (the steady-state balance) |
| `H_T(0)` by the D12 equations at DC | 0.951251 (source Wc) and 0.956628 (3.6e+5 W/K) |

Locator of `n_2` = 1.366: TM1070, Appendix B, "Heat Exchanger and
Radiator Data" table (PDF page 75, printed page 69), row "1965
frequency-response, eigenvalue, and extrema determinations", Heat
exchanger, column `n_2` (the `n_1` of that row is 1.10, a YAML entry).
It is the only value of this section taken from a source without a YAML
entry; `hA`(fuel) = 0.2424 MW/degF is in the YAML.

The E1 Table I quantity "total fuel heat capacity (in core)" over the
core transit time, 4.19/8.46 MW/degF, is 891489 W/K; it is a different
quantity (the core, not the exchanger) and is listed in the YAML for
comparison only. The heat balance `Wc (1 - H_T(0))` equals the heat into
the air per kelvin of core-outlet deviation, 15571.1 W/K for the source
Wc and 15614.0 W/K for the model Wc.

**Rulings of the owner, 2026-11-13 (post-results, recorded with their
originals).**

1. Original definition (card P6a, PI-2 and STOP-A1): each D12 field is
   present as a printed value or is `null` with the reason "not printed
   in the sources searched"; any `null` stops the card for the owner
   (STOP-A1; its default is "Stop; no comparison of record", with the
   alternatives (a) the owner supplies a source and (b) phase P6c runs as
   a sensitivity study over a stated range, labeled as such).
   After the search, five fields are not printed as such: the coolant
   capacity rate `W2`, the radiator coolant `hA`, the radiator metal
   capacity, the air `hA`, and the air capacity rate. Original alternative
   offered: `null` them. Decision: accept them, each marked `derived`
   with its printed inputs and the TM1070 definition of `tau` and `n`
   (rule D1). New result: all 16 D12 fields are filled, 11 printed and 5
   derived (the table above). The derived fields were not preregistered;
   they are the definitions `tau = M C_p/hA` and `n = hA/(W C_p)` applied
   to printed numbers, and their accuracy is that of the three or four
   printed digits.
2. Original: the radiator air side is printed for 10 MW conditions
   (TM1070, PDF 66, p. 60, "197-lb/sec air flow rate, corresponding to
   10-Mw power removal"); TM1070 varies the air `hA` as the 0.6 power of
   the flow rate and the air capacity rate as the first power with load.
   Decision: phase P6c uses the printed 10 MW values at every power, as a
   stated limit. Result: no flow scaling is applied; the 8 MW readings of
   PI-5 use the air side at its 10 MW data. The PI-5 figures above
   (`H_T(0)` 0.951251 and 0.956628, air temperature rise 93.077 K) are
   that unscaled case; the difference from `h_air` proportional to the 0.6
   power of the flow was not computed.

**Recorded and not used.** (a) ORNL-TM-1647 Table 1 (PDF 7, p. 3) prints
design coefficients that differ from TM1070 Table 6: the fuel-salt
exchanger 0.36 MW/degF (Table 6 design value 0.2424; the "High" column
0.3636), the exchanger heat capacity 0.4 MW s/degF (0.0738; "High"
0.4216), and the secondary salt 0.17 MW/degF (0.1296; "High" 0.1686).
TM1070 is first in the search order for these quantities, so its design
values are primary; the TM1647 numbers agree with the "High" column to
the digits printed (0.36 and 0.17 to two digits; 0.4 against 0.4216 to
one) and are in `also_printed` only. (b) `not_in_d12` holds printed
parts of the source models that D12 does not carry, for P6c and the
owner: the heat-exchanger shell (`n_s` 0.1363, `tau_s` 1.14 s), the tube
time constants (0.569 and 0.304 s, whose consistency with the printed
`hA` and capacity is within the rounding of three digits), the air holdup
(0.01 s), the pipe-wall heat transfer, the Table 6 "Design Value" column's
entries outside D12 (`table6_design_column`: external primary transit
17.03 s, secondary loop transit 24.2 s, fuel heat capacity 1.50 MW s/degF;
the first two are the "Ball 1962" values of TM1070 Table 1, not the 16.73 s
and 21.48 s of PI-4, so that column is a mixed set and the three exchanger
values are tied to the 1965 row by the tube time constants), and the
section count (the
Appendix B values describe the whole exchanger and radiator; E1's
reference model uses one section of each, as D12 does).

**What this section does not claim.** No digit was read by a second
reader here: PI-3 is the verifier's independent reading of the page
images, reported in its review. ORNL-TM-728, which TM1070 cites for the
design data, exists in the same archive and was neither downloaded nor
read, since TM1070 filled every field. The renders of the cited pages are
made by `scripts/msre_digitize.py render --set p6a` into a fresh
`00runs/feedback/msre_digitize/<date>/p6a-render/` and are not committed.
The `pages_read` entries of the YAML separate three kinds of reading: pages
of that render record (E1 PDF 4-6; TM-1070 PDF 15, 23, 47, 64, 66, 75-76;
TM-2571 PDF 8-9; TM-1647 PDF 7), pages seen only on scratch renders that the
record does not hold (TM-1070 PDF 45, 48, 65, 67; TM-2571 PDF 7), and pages
searched as text (E1 PDF 3 and 7-16, and the rest of each report).

### 16.2 `feedback.PlantReturn`: the frequency-dependent loop return (P6b)

Code `ef907f4` on branch `feedback-p6b` (`src/msrnoise/feedback.py`,
`src/msrnoise/time_domain.py` for the refusal only). Until P6b the thermal
loop was a pure delay with a return fraction, `r_T exp(-i omega tau_L)`
(section 2). `ThermalModel(plant=PlantReturn(...))` replaces that factor
by a transfer function `H_T(omega)` between the core outlet and the core
inlet: the reference plant of E1 (Kerlin, Ball, Steffy, Nucl. Technol. 10
(1971) 118-132; Eqs. (9)-(17) and Fig. 6, equation numbers as the card
cites them). The loop entry of the thermal rows (section 5.1) becomes

```text
-Wc/(w_0 M_f) H_T(omega)        in place of      -Wc/(w_0 M_f) r_T exp(-i omega tau_L)
```

at (first salt row, last salt column); nothing else in the kernel changes.
`thermal_omega_res` is unchanged. `H_T` is a library function of `omega`
and `Wc = M_f u/L`; the plant is a model of the core outlet to inlet
path only and adds no unknown to the augmented system.

**Equations.** With `s = i omega` and a unit core-outlet temperature
deviation, the unknowns are the primary heat-exchanger lumps `F1`, `F2`,
the tube metal `Th`, the secondary lumps `S1`, `S2`, the radiator coolant
lumps `R1`, `R2`, and the radiator metal `ThR`. Primary lump capacity is
`Wc t1k`; secondary and radiator coolant lump capacity is `W2 t`
(`feedback.PLANT_EQUATIONS` states the set in every record):

```text
f_in = exp(-s d1)/(1 + s tau_m)                          (Eq. 17, then the hot leg)
(s + 1/t11 + hA11/(Wc t11)) F1 - hA11/(Wc t11) Th = f_in/t11               (Eq. 9)
(s + 1/t12) F2 - (1/t12 - hA12/(Wc t12)) F1 - hA12/(Wc t12) Th = 0         (Eq. 10)
(MC_T s + hA11 + hA12 + hA21 + hA22) Th
        - (hA11 + hA12) F1 - (hA21 + hA22) S1 = 0                          (Eq. 11)
(s + 1/t21 + hA21/(W2 t21)) S1 - hA21/(W2 t21) Th - exp(-s d4) R2/t21 = 0  (Eq. 12)
(s + 1/t22) S2 - (1/t22 - hA22/(W2 t22)) S1 - hA22/(W2 t22) Th = 0         (Eq. 13)
(s + 1/tr1 + hAr1/(W2 tr1)) R1 - hAr1/(W2 tr1) ThR - exp(-s d3) S2/tr1 = 0
(s + 1/tr2) R2 - (1/tr2 - hAr2/(W2 tr2)) R1 - hAr2/(W2 tr2) ThR = 0
(MC_R s + hAr1 + hAr2 + hA_air (1 - q)) ThR - (hAr1 + hAr2) R1 = 0         (Eq. 16)
q = 1/(1 + 2 W_air/hA_air),        H_T(omega) = exp(-s d2) F2
```

Each fluid lump is a well-stirred tank, and the heat-transfer driving
force of a two-lump side is taken at the first lump (the `F1`, `S1`
differences in Eqs. (10) and (13)). The air has negligible heat capacity.
`q = 0` when `hA_air = 0` (the product `hA_air (1 - q)` is 0 either way).

**Fields** (SI; `describe()` lists them). Delays and times in s: `mixing_s`
(`tau_m`), `hot_leg_delay_s` (`d1`), `cold_leg_delay_s` (`d2`),
`secondary_hot_delay_s` (`d3`, secondary outlet to radiator),
`secondary_cold_delay_s` (`d4`, radiator back to the exchanger); pairs of
lump residences `hx_primary_residence_s` (`t11, t12`),
`hx_secondary_residence_s` (`t21, t22`), `rad_coolant_residence_s`
(`tr1, tr2`); conductances in W/K `hx_primary_hA_W_per_K` (`hA11, hA12`),
`hx_secondary_hA_W_per_K` (`hA21, hA22`), `rad_coolant_hA_W_per_K`
(`hAr1, hAr2`), `rad_air_hA_W_per_K`; heat capacities in J/K
`hx_metal_capacity_J_per_K` (`MC_T`), `rad_metal_capacity_J_per_K`
(`MC_R`); capacity rates in W/K `secondary_capacity_rate_W_per_K` (`W2`),
`air_capacity_rate_W_per_K` (`W_air`). Delays and conductances are
`>= 0`; residences, metal capacities and capacity rates are `> 0`.

**Rules.** Each is a `ValueError` naming its cause:

1. a value non-finite or negative, or a zero residence, metal capacity or
   capacity rate (at construction);
2. a plant with `loop_return_fraction_T` other than exactly 0.0 (the
   plant replaces the return; a nonzero `r_T` would count it twice);
3. a plant on a stagnant system or on an open inlet;
4. `|tau_m + d1 + t11 + t12 + d2 - loop_time_s| > 1e-9 loop_time_s`
   (`PLANT_RESIDENCE_RTOL`): the salt temperature and the precursors ride
   one primary transit;
5. a singular or non-finite solve of the plant at an `omega`.

`omega < 0` and `Wc <= 0` are refused by `PlantReturn.response`.

**Solve.** `PlantReturn.response(omega, Wc)` returns every lump and
`H_T`; `transfer` returns `H_T`. It solves, by dense LAPACK, the smallest
closed set of the eight rows that `F2` depends on (the rows reached from
`F2` through a nonzero off-diagonal coefficient, `feedback.PLANT_SOLVE`).
With `hA11 = hA12 = 0` that is `F1`, `F2` only; with `hA21 = hA22 = 0`,
`F1`, `F2`, `Th`; without the radiator coolant coupling, no `ThR`. A lump
outside that set does not enter `H_T`; it is returned as 0 (an uncoupled
lump with no heat removal would make the full system singular at DC). The
solve is not a different model for those cases: `H_T` is the same.

**Record.** With a plant, `ThermalModel.describe()` gains a `plant` entry
(fields, equations, solve rule, `residence_sum_s`, `q`, scope) and the
derived record of the kernel gains `loop.plant`: `H_T(0)` (real and
imaginary part), every lump at DC, `Wc`, the residence sum against
`loop_time_s`, the tolerance, `q` and the statement of the loop entry.
Without a plant neither key exists, so existing records are unchanged.

**The toy plant `tP`** (card D12; set by hand to test the equations, not
MSRE data). For a system of loop time `tau_L` and `Wc`: `tau_m = 0.12
tau_L`, `d1 = 0.225 tau_L`, `t11 = t12 = 0.07 tau_L`, `d2 = 0.515 tau_L`
(sum `tau_L`); `hA11 = hA12 = 0.5 Wc`; `MC_T = 0.5 Wc` times 1 s; `W2 =
0.6 Wc`; `hA21 = hA22 = 0.4 Wc`; `t21 = t22 = 0.06 tau_L`; `d3 = 0.3
tau_L`, `d4 = 0.5 tau_L`; `tr1 = tr2 = 0.2 tau_L`; `hAr1 = hAr2 = 0.3
Wc`; `MC_R = 0.3 Wc` times 1 s; `hA_air = 0.2 Wc`; `W_air = 0.3 Wc`.
The card fixes, for the tests of this phase, that `H_T(0)` of `tP` is
0.9097744360902256 and that `Wc (1 - H_T(0)) = hA_air (1 - q) ThR(0)`
(checks PL-1 to PL-9 of the card). The values the tests measure are in
the record of the review, not here.

**What it guarantees.** The code guarantees the loop entry above, the
five rules, the residence-sum tolerance, the DC record, and that
`plant=None` adds no key and gives the same bits (it takes new
`is not None` tests only); the equations are
transcribed from the card. Whether `H_T` is right is the tests' claim
against an independent high-precision solve (rung 58).

**Frequency domain only.** `msrnoise.time_domain` refuses a
`FeedbackModel` whose thermal model has a plant: the plant return is a
function of `omega` with no discrete-time form built here, and the
time-domain loop applies `r_T exp(-s tau_L)` at the warped frequency. The
refusal is in `time_domain._build_augmented`. `run_noise` gets no key: a
case YAML cannot set a plant in this phase.

**Judgment calls of the implementer, reported openly** (2026-11-13):

1. *Where the refusal sits.* The card named `_resolve_feedback`
   (`time_domain.py:691`). The implementer put it at the top of
   `_build_augmented`, the one function every time-domain entry reaches
   before the shared setup. The verifier accepted it: that function also
   covers `from_noise_system(feedback=)`, which calls it directly and never
   calls `_resolve_feedback`, so a refusal at the card's place would have
   missed construction.
2. *The plant solves only the lumps connected to `F2`.* The card writes
   all eight rows. A lump that `F2` does not depend on, with no heat
   removal, makes the full 8 x 8 system singular at DC, so the closed set
   of rows that `F2` depends on is solved; `H_T` is the same where the
   full system is regular.
3. *`plant=None` adds no key.* `describe()` and the derived record gain
   their plant entries only with a plant, so the existing records stay
   as they were.

**Limits.** Frequency domain only; one `Wc` for the whole primary side
(the core's `M_f u/L`); the plant is linear, with constant coefficients
(the driving force is taken at the first lump); the air side has
no heat capacity. The conductances are required only to be at least 0, but
the first-lump coefficient `1/t12 - hA12/(Wc t12)` of Eq. (10) changes sign
for `hA/W > 1`, and the incoming stream then enters with reversed
sign; the code
implements the equations with that sign, and the range of use is
`hA/W <= 1` (MSRE `hA12/Wc` = 218160/3.6e5 = 0.61). The precursors keep
the pure delay `r exp(-lambda tau)` while the temperature sees the mixing
lag and the stirred lumps; this is why rule 4 forces the residence sums
equal. `run_noise.loop_return` (and so `temperature_spectra`) refuses a
model that carries a plant with a `ValueError`: the pure delay
`r_T exp(-i omega tau_L)` it builds is not the plant's `H_T(omega)`, which
only `feedback.kernel` uses. The `run_noise` YAML has no plant key, so only
a library call reaches that refusal.
The MSRE values for the 16 fields are phase P6a, the comparison phase
P6c (section 16.3).

### 16.3 The comparison with the plant (card TASK-20261027-03 P6c)

This section reruns the comparison of section 15 with the P6a plant of
section 16.1, through `feedback.PlantReturn` (section 16.2), in the place of
the return fraction `r_T`. It reports. Only the nine validity checks V1 to
V9 are judged, and all pass. The readings R1 to R5, R7, and R8 are recorded
whatever they show; R0 and R6 are not rerun (card P6c). The code is
`scripts/msre_feedback_plant.py` (commit `afb3199`; no `src/` change); tests
are in the branch's test commits. Every number below is in the summary of
record `00runs/feedback/2026-11-14/p6c-summary2-M4096/summary.json` (sha256
`3e1093b4...`; schema `msrnoise.feedback.msre_compare.p6c`, `passed` true,
`tree_dirty` false, `script_sha256` `a40e2822...`) or in the run records
named below; where this section rounds, the file has the full value. The
first run (code `9048428` in `scripts/msre_feedback_compare.py`, summary
`p6c-summary-M4096` `a30b0b54...`) is kept as history; section 16.3.2 says
why it was repeated, and its readings and checks equal those of the summary
of record.

#### 16.3.1 What was run

The model is that of section 15.2 with the return replaced: the plant of
`configs/feedback/msre_plant.yaml` (head sha256 `38a61965...`, section 16.1)
with its values as printed or derived there, primary lump capacities `Wc
tau` with the model's `Wc` = 3.6e+5 W/K (the 40 F rule, section 15.2), and
the 10 MW air side at every power (owner ruling 2026-11-13, section 16.1).
`r_T` is not used and nothing is tuned. The mesh is M = 4096 from the start
(P5c's V5 passed only there). The matrix has 80 runs (`n_runs` 80;
`msre_feedback_compare.py run` is unchanged and still plans P5c's 217 units):

| id | content | runs |
| --- | --- | --- |
| `sys`, `v6` | system and zero-power checks (V2, V3, V6), per fuel at 4096 and 2048 cells | 8 |
| `p1` | both fuels, 1, 5, and 8 MW, at 4096 and 2048 cells | 12 |
| `p2` | 235U, P5c's period set (18 powers), at 4096 and 2048 cells | 36 |
| `s6` | mixing pot 0 s and 5 s, hot-leg delay changed by the same amount (E1 Fig. 15), both fuels, 1, 5, and 8 MW | 12 |
| `s7` | `nodes=1`, both fuels, 1, 5, and 8 MW | 6 |
| `s8` | primary lumps with the capacities implied by the source's printed values | 6 |

The counts add to 80. `V5` is judged over the `p1` and `p2` pairs (24
pairs). The card first said "owl, not farmed"; the runs went to the cluster
instead, following the owner's standing rule of 2026-10-27 that compute runs
of record are farmed to the cluster with one chunk repeated on owl.
Three chunks of the plan (`--chunk i/3`, ten processes of one thread each)
ran on `necluster worker 0`, `1`, and `2` (OpenBLAS kernel Haswell, probed;
environment `49819ede`; driver walls 276.5, 109.9, and 272.7 s, from the
overlap gather `fb-p6c-run2-2026-11-14-gathered-overlap/gather.json`
`5dc3a8d7...`, which also holds `leaks` 0 for every fetched attempt). The
commit is `afb3199...`, from a clean clone (map `a3bdba3d...`, plain gather
`395f6a5a...`). The record is `00runs/feedback/2026-11-14/p6c-run2-M4096/`.
Two further choices made before the run: the two MSRE configs are untouched
(`--plant` names the plant file), and sensitivity `s8` uses a script-side
subclass of `PlantReturn` with the primary capacity rate that the source's
printed values imply (319414 W/K, section 16.1, PI-5) in the plant
equations only; the core model keeps 3.6e+5 W/K.

**The code is a separate script.** The first run put the P6c code into
`scripts/msre_feedback_compare.py`. The configs of the void replication
(levels c and d, `configs/void/`) pin the sha256 of that script, so changing
it would break their pins. By the owner's ruling "Split: P6c code in a new
script" (2026-11-14, after the first run; the other options put to the
owner, recorded on the task card TASK-20261027-03, were "Re-pin the void
configs" and "Frozen copy for RC/RD"), `msre_feedback_compare.py` was
restored byte-identical to master and the P6c code moved to
`scripts/msre_feedback_plant.py` (commit `afb3199`), and the run was
repeated with it. Original: one script, `run --plant`. New result: 80
`result.npz` files byte-equal to those of the first run; every key of the
summary equals the first summary's except `commits`, `gateway`, and
`script_sha256`, which name the new code and run. The first records are kept
as history: `00runs/feedback/2026-11-14/p6c-run-M4096/` (`OF_RECORD.json`
`a19866d1...`, gather `3df32074...`) and `p6c-summary-M4096/` (`a30b0b54...`).

**The script was later re-pinned (owner, 2026-11-14, GROK-20261114-04,
"Fix and re-pin both"; declined: "Docs only, keep pins" and "Fix only the
compare.py path bug", recorded on the task cards TASK-20261012-04 and
TASK-20261114-01; the question did not state that a re-judgment of the
void RC record from the current tree then fails V-C1, see VOID_NOISE.md,
level c).**
Original: `msre_feedback_compare.py` byte-identical to master (sha256
`e7043470...`), whose `tree_identity` dropped the first character of the
first dirty path. Fixed at this commit: `tree_identity` keeps a path's
first character (`d128636a...`), as in `feedback_runs.py`. Records made
before it list paths with the first character dropped. The void configs
`msre_void_model.yaml` and `msre_void_closed_loop.yaml` are re-pinned
(`6e322551...` to `e05d2a3b...`; `6ec14148...` to `1a6ba412...`; level c
and d records in `VOID_NOISE.md`). New result: the 27 units of P6c chunk
1 rerun on the new script are bitwise equal to the old ones (27 of 27;
`00runs/tmp/grok1114c/implementer/1/repin/compare_all.json`, `p6c`);
the P6c records name the old digest.

**Changes after the results (card TASK-20261124-03 P2, implementation
`e02b3676`; both are post-results changes, not preregistered).**

1. V1 and V7. Original definition (`afb3199`): V1 compared the ENDF h5
   status of each driver record with the accepted statuses, for the
   blocks a driver record has, so a record with no `endf_h5` block passed
   V1; V7's driver keys were `host_label`, `environment`, and `commit`.
   Owner decision (2026-11-24, question OQ-4, default accepted): V1 fails
   a driver record whose `endf_h5` is absent, not a mapping, or empty
   (`mismatched: ['endf_h5 missing']`), and V7's driver keys add
   `endf_h5`. New result: the summary of the run of record, made again
   with the changed script on owl, equals `p6c-summary2-M4096` except in
   `script_sha256` and the new `compare_module` key (card execution
   record, 2026-11-24; the owner ruled that this owl run counts for the
   bitwise comparison). A summary of the same inputs on a cluster worker
   (gateway job `70ea7eec`, worker 1) differed from the owl summary in
   1322 floating-point values, with a largest relative difference of
   1.07e-9 (a control on worker 0 with the unchanged script, `a29af1e8`,
   was byte-equal to that cluster summary, so the difference is the
   worker's, not the change's); that run is a reading, not of record.
2. The compare module. The readings of a summary are computed with the
   summarizing tree's `scripts/msre_feedback_compare.py`, which can differ
   from the driver's. The summary now has a `compare_module` block: the
   summarizing tree's sha256 and, per driver, `compare_script_sha256` and
   `compare_differs` (true when the driver's sha256 is absent or differs),
   reported and not judged (owner decision 2026-11-24, question OQ-5,
   default accepted; judging equality would fail the run of record).
   The drivers of the P6c runs name `e7043470...`, and a summary made on
   master reads `d128636a...` (the change is `tree_identity` only, above),
   so `compare_differs` is true for all three drivers there.

#### 16.3.2 The overlap stop and the owner ruling

Every farmed run of record repeats one chunk on owl with the cluster
chunk's kernel forced, and the two are compared within a tolerance that
the card fixes before the first chunk is submitted. This one is a
post-results change of that tolerance, recorded here with its original.

1. **Original (before the run).** Tolerance `0d3f3b7a...` (map
   `1b0ec446...`): the frequency grid `omega` equal; the continuous keys
   (`K`, `K_rho`, `power`, `dT_outlet`, and the others of the record)
   within a relative 1e-9; manifests byte-equal. Overlap chunk 1 (27 units,
   Haswell forced on owl).
2. **First result.** The overlap failed (gather `01774a02...`, which stays
   on record). The manifests were byte-equal (27 of 27). `omega` differed by
   one unit in the last place in all 27 units (largest relative difference
   9.25e-17) against the rule "equal". `K` and `K_rho` differed by up to
   8.57e-9, `power` by 8.57e-9, and `dT_outlet` by 8.84e-9 (relative)
   against 1e-9. The failed gather record (`01774a02...`) holds the
   maxima per key only; the per-unit values, recomputed from the output
   directories `00runs/fb-p6c-run-2026-11-14-c01/outputs` and
   `00runs/fb-p6c-run-2026-11-14-overlap-c01/outputs`, are: unit
   `p2__235U__P0p02__N2048` 8.57e-9 in `K` and 8.84e-9 in `dT_outlet`
   (largest at 0.0026 rad/s); unit `p2__235U__P0p07515888734__N2048`
   1.81e-9; every other unit at most 8.6e-10. The probable cause, an
   inference not tested here: `numpy.logspace` is not bitwise equal across
   hosts, and the sharp low-power peak amplifies the one-unit grid
   difference. The stop went to the owner.
3. **Decision (owner, 2026-11-14, post-results).** "Re-judge: omega 1e-15,
   values 1e-7", chosen from three options. The two declined, "Accept the run
   as is" and "Re-judge at values 1e-8" (a margin of 1.13 over the
   largest value seen, 8.84e-9), are recorded on the task card
   (TASK-20261027-03, 2026-11-14). The value 1e-7
   clears the 8.84e-9 measured by a factor of 11.3; it is not derived from
   the slope of `K`. `omega` within a relative 1e-15 (one unit in the last
   place), and every continuous response key within a relative 1e-7; the
   existing outputs are judged again with the new tolerance, with no rerun.
4. **New result.** Tolerance `e6c36aa2...` (`tolerance-r2.json`, citing
   `0d3f3b7a...` and `01774a02...`). The gateway refuses `gather --overlap`
   with a specification whose sha256 differs from `map.json`'s, so the
   gateway's own comparison function
   (`helpers.noisedt_gw.pytest_job.overlap_compare`, the one `gather
   --overlap` calls) was run on the existing outputs. The overlap passes
   (`00runs/fb-p6c-run-2026-11-14-overlap-r2/overlap-r2.json`
   `2889f065...`): manifests 27 of 27 equal; `omega` 9.25e-17 against
   1e-15; `K`, `K_rho`, and `power` 8.57e-9, and `dT_outlet` 8.84e-9,
   against 1e-7; `H_T` 8.3e-16. The refined rule is not preregistered; it
   was set after the results and applies to this run only. The gateway's
   own gather record of the first run (`3df32074...`) carries `overlap` null
   for that reason. The first summary (`a30b0b54...`) was written afterward;
   it is byte-identical to the provisional summary made before the ruling
   (`cmp` of the two `summary.json` files, 2026-11-14).
5. **The repeated run.** The run repeated for the split of the code (section
   16.3.1) used the ruled tolerance, fixed in `map.json` before submission
   (tolerance sha256 `1812df0a...`, map `a3bdba3d...`), so the gateway's
   `gather --overlap` could be used as designed. The overlap passes (gather
   `5dc3a8d7...`, `of_record` true, `verdicts.overlap` true): the largest
   relative differences are 9.25e-17 in `omega` against 1e-15, 8.57e-9 in
   `K`, `K_rho`, and `power`, and 8.84e-9 in `dT_outlet` against 1e-7, equal
   to those of the first run.

#### 16.3.3 Validity checks (judged)

All nine pass at M = 4096 (`checks` in the summary). V1 to V7 use P5c's
code and thresholds (section 15.3).

| Check | What it verifies | Value |
| --- | --- | --- |
| V1 | config, plant, digitized-YAML, and PDF sha256; ENDF h5 sha256 | all match |
| V2 | every system critical | no failures |
| V3 | coefficients and `rho_A` at `delta` and `delta/2` within 1e-6 | worst coefficient difference 1.2e-8; worst `rho_A` difference 1.17e-7 (233U, 4096 cells) |
| V4 | kernel backward error at most 1e-10 | worst 5.6e-15 over 72 runs |
| V5 | M against M/2 within a quarter of the consistency band | 24 pairs, 657 readings, worst ratio 0.045 (233U, 8 MW) |
| V6 | zero-power FV responses against `flowing.harmonic_reference_cell_averages`, 2e-2 | worst 5.2e-4 (235U, 320 points) and 6.2e-4 (233U, 318) at 4096 cells; 1.0e-3 and 1.2e-3 at 2048 |
| V7 | record completeness; driver keys `host_label` (and its label rule), `environment`, `commit`, `endf_h5` | 80 of 80 planned runs, none unplanned |
| V8 | residence sums 16.73 s and 21.48 s within 1e-9 relative; `abs(Im H_T(0))` at most 1e-12; `0 <= H_T(0) < 1`; DC balance within 1e-12 | sums 2.2e-16 and 0 relative; `Im H_T(0)` 0; `H_T(0)` 0.956628 (model `Wc`) and 0.951251 (source `Wc`); balance 7.6e-15 (72 runs) |
| V9 | the P5c summary read for R8 has the sha256 of the summary of record | `0b418d85...` equals the expected |

The worst V5 ratio is 0.045 here against 0.84 in P5c. The V8 `H_T(0)` values
equal those of PI-5 (section 16.1). STOP-C1 (any of V1 to V9 fails), STOP-C2
(the mixing pot outside 16.73 s) and STOP-C3 (`H_T(0)` outside [0, 1)) did
not occur.

#### 16.3.4 Readings (reported, not judged)

Tables follow section 15.5: `*` marks "consistent" (within twice the
combined uncertainty, no allowance for model error), "n/a" no unambiguous
reading, bands B1 [1e-3, 2e-2), B2 [2e-2, 0.15), B3 [0.15, 0.40], and B4
(0.40, 10] rad/s. The rules of R1 to R5 and R7 are P5c's; the plant run
takes the place of an `r_T` run.

**R1, gain ratio and phase difference** (E1 curves; model over source for
gain, model minus source in degrees for phase; unambiguous medians; 235U
E1 Fig. 8, 233U E1 Fig. 14):

| fuel | P (MW) | gain B1 | gain B2 | gain B3 | phase B1 | phase B2 | phase B3 | phase B4 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 235U | 1 | 0.95* | 1.79 | n/a | +41 | +3* | -13 | n/a |
| 235U | 5 | 1.03* | 1.28 | n/a | n/a | -1* | -11 | -17 |
| 235U | 8 | 0.94* | 1.20 | n/a | n/a | -3* | -14 | -15 |
| 233U | 1 | 1.19 | 1.39 | n/a | +18 | -5 | -15 | n/a |
| 233U | 5 | 0.91* | 1.25 | 2.11 | n/a | +16 | -3* | -11 |
| 233U | 8 | 0.91* | 1.21 | 1.69 | n/a | +23 | -17 | -8 |

Several features are noteworthy:

1. In B1 the gain medians are 0.91 to 1.19 (5 of the 6 curves consistent);
   P5c gave 4.4 to 6.7 at `r_T` = 0, 2.1 to 3.0 at 0.5, and 0.65 to 0.86 at
   1 (section 15.5).
2. In B2 the gain medians are 1.20 to 1.79 and none is consistent; P5c
   gave 0.94 to 1.89 over the three return fractions, 6 of 18 consistent.
3. The E1 phase medians of B2 to B4 lie between -17 and +23 deg; at
   `r_T` = 0.5 P5c gave -12.5 to +12.3 deg. The two B1 phase medians (1 MW
   only) are +41 deg (235U) and +18 deg (233U), against -16.45 and
   -30.9 deg at `r_T` = 0.5.
4. The consistent band medians, over the points formed for R8 (the plant
   and all three return fractions available), are 5 of 27 for the gain
   (P5c: 0, 3, and 5 for `r_T` = 0, 0.5, and 1) and 7 of 34 for the phase
   (P5c: 8, 6, and 8).

**R1, E3 Tables III to V** (233U, 8 MW, phase only, model minus source,
degrees): +8.2 (consistent), +12.7, and +21.0. P5c gave -51.1, +22.2, and
+21.3 at `r_T` = 0, -31.3, +18.4, and +21.1 at 0.5, and +16.9, -15.1, and
+14.8 at 1, none consistent.

**R2, main peak** (model `omega_pk`, rad/s; zero power has none): 235U
0.0206, 0.0678, and 0.0913 at 1, 5, and 8 MW; 233U 0.0342, 0.1106, and
0.1243 (P5c at `r_T` = 0.5: 0.0164, 0.0794, 0.0991 and 0.0462, 0.1157,
0.1265). In the primary view two source peaks are available: 235U 1 MW
(E1 Fig. 8, 0.0151 rad/s), where msrnoise differs by a factor of 1.34, and
233U 5 MW (E1 Fig. 14, 0.0856 rad/s), where it differs by a factor of 1.41
and is consistent. For 235U 1 MW the factors of P5c are 0.58, consistent,
and 1.6 at `r_T` = 0, 0.5, and 1.

**R3, loop dip.** The plant model has a dip at 0.2512 rad/s for 233U (1, 5,
and 8 MW; `R` 0.595, 0.239, and 0.187), at 0.2455 rad/s for 235U at 5 MW
(`R` 0.374), and at 0.2505 rad/s at 8 MW (`R` 0.289); 235U at 1 MW has none.
Against the one available source dip (E2 Fig. 13, 235U, 8 MW, 0.2475 rad/s,
`R_src` 0.655), the dip frequency differs by a factor of 1.04 and is
consistent (P5c: consistent at `r_T` = 0.5 and 1), and the dip ratio differs
by a factor of 0.44 (P5c: 0.64 at `r_T` = 0.5, 0.068 at 1; none at 0).

**R4, natural period** (235U, `T_pk = 2 pi/omega_pk`, ratio model over
source, primary view). With the plant the ratio is 0.64 to 0.82 over the 31
comparisons, none consistent; for the E1 Fig. 9 theory curve it is:

| P (MW) | 0.2 | 0.5 | 1 | 2 | 5 | 8 | 10 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| plant | 0.75 | 0.72 | 0.68 | 0.65 | 0.64 | 0.73 | 0.82 |
| `r_T` 0.5 (P5c) | 1.28 | 1.04* | 0.86 | 0.55 | 0.55 | 0.68 | 0.77 |

(P5c at `r_T` = 0 and 1: 1.6 to 4.6 and 0.53 to 0.80.) The plant ratio is
below 1 at every power read, and falls from 0.75 at 0.2 MW to 0.64 at 5 MW.
`T_pk` is the primary reading; section 15.5 states how it relates to E1's
two definitions of the natural period.

**R5, low-frequency slope.** Unavailable on every curve (the rule of
section 15.4; unchanged). The model's log-log slope of `abs(K_rho)` over the
five points nearest 1e-3 to 3e-3 rad/s is 0.815 to 0.840 at the six
powers, between P5c's 0.089 to 0.125 (`r_T` = 0 and 0.5) and 0.991 to 1.012
(`r_T` = 1).

**R7, sensitivities** (changes of the band medians and model readings from
the primary run, as factors over all bands of all curves at M = 4096;
gain 27 band values, phase 34):

| sensitivity | gain factor | phase change (deg) | `omega_pk` factor | dip ratio factor |
| --- | --- | --- | --- | --- |
| s6, mixing pot 0 s | 0.94 to 1.10 | -2.1 to +6.3 | 1.000 to 1.006 | 0.76 to 0.86 |
| s6, mixing pot 5 s | 0.85 to 1.08 | -5.8 to +7.5 | 0.982 to 0.998 | 1.12 to 1.82 |
| s7, `nodes=1` | 0.65 to 1.37 | -14.9 to +46.6 | 0.976 to 1.359 | 1.47 to 4.33 |
| s8, source's primary capacities | 0.98 to 1.05 | -2.1 to +1.2 | 0.967 to 0.997 | 1.04 to 1.09 |

The mixing pot (2 s as printed) changes the dip ratio by a factor of 0.76 to
1.8 and the dip frequency by at most 7.2 %; it moves no band gain by more than
15 %. The `nodes=1` sensitivity changes the dip ratio by a factor of up to
4.3, as in P5c (1.2 to 25 for S1).

**R8, distance from the source: the plant beside the return fractions.** For
each R1 band median, `omega_pk`, dip frequency, dip ratio, and `T_pk`
reading that the plant and all three P5c values (at M = 4096, from the
pinned P5c summary) can form, R8 compares the distance from the source of
the plant value with those of the three return fractions: the absolute
`log10` of the ratio (gain, `T_pk`, `omega_pk`, dip) or the absolute
difference in degrees (phase). The plant is "closer than every return
fraction" if its distance is smaller than the smallest of the three by more
than the floor (0.015 decade for gain, dip ratio, and `T_pk`; 2 deg for
phase; 0.01 decade for `omega_pk` and the dip frequency), "farther than every
return fraction" if larger than the largest by more than the floor, and
otherwise "within the range of the return fractions". A reading "moves" if
the signed plant value differs from every `r_T` value by more than its
floor. This "moves" predicate is the implementation's, committed before the
run; the card fixes only the three phrases above and uses "move" as the verb
of an expectation. Of 96 candidate readings, 90 could be formed (the dip
frequency and the dip ratio of the E2 Fig. 13 curve, and four `T_pk`
readings at or below 0.1 MW, lack an `r_T` value); 71 of the 90 move.

| class | formed | move | closer | within | farther | plant consistent |
| --- | --- | --- | --- | --- | --- | --- |
| gain bands | 27 | 24 | 7 | 18 | 2 | 5 |
| phase bands | 34 | 20 | 6 | 28 | 0 | 7 |
| `omega_pk` | 2 | 2 | 1 | 1 | 0 | 1 |
| `T_pk` | 27 | 25 | 14 | 13 | 0 | 0 |
| dip frequency, dip ratio | 0 | 0 | 0 | 0 | 0 | (1 of 1; 0 of 1) |

(`consistent` is over the readings available to the plant: 5 of 27, 7 of
34, 1 of 2, 0 of 31, and the dip frequency 1 of 1 and the dip ratio 0 of 1.
P5c, over its own available readings: gain 0, 3, and 5 of 27 at `r_T` = 0,
0.5, and 1; phase 8, 6, and 8 of 34; `omega_pk` 0, 2, and 1 of 2; `T_pk` 0
of 27, 7 of 30, and 0 of 31.) The 7 gain bands in "closer" are B1
(7 of 10 B1 readings); the 2 in "farther" are in B2. By band, the gain
readings in B1 are 7 closer and 3 within; in B2 2 farther and 8 within; in B3
and B4 all within. For the phase, the "closer" readings are 4 in B1, 1 in B2,
and 1 in B3.

**The expectation recorded on the card before the run, against the result.**
The expectation was that the B1 gain, the B2 phase, `omega_pk`, `T_pk`, and
the dip ratio move, and that B4, R0, and R6 do not (R0 and R6 are not
rerun). Observed:

1. B1 gain: 10 of 10 readings move.
2. B2 phase: 7 of 10 move.
3. `omega_pk`: 2 of 2 move; `T_pk`: 25 of 27 move.
4. The dip ratio cannot be counted by the rule (no `r_T` = 0 dip at 235U,
   8 MW); its one reading is a factor of 0.44 against the source, where
   P5c at `r_T` = 0.5 gave 0.64.
5. B4 does not stay fixed: 1 of 2 gain readings and 3 of 8 phase readings
   move, each within the range of the return fractions.

The section states these counts. It draws no verdict on the MSRE and none
on E1's model.

#### 16.3.5 Limits

These stand behind every reading; a difference between msrnoise and the
MSRE is read against them, not as a defect of the solver.

1. Everything in section 15.2 stands except the return: one axial
   dimension, one group with `D` chosen, ENDF/B-VII.1 group constants, no
   decay heat, linear response with constant coefficients.
2. The air side is the printed 10 MW data at every power (owner ruling
   2026-11-13, section 16.1). TM1070 varies the air `hA` with the 0.6 power
   of the flow; no such scaling is applied, so the 1 and 5 MW readings
   carry an air side meant for 10 MW. The effect on the readings was not
   computed.
3. Five plant fields are derived from printed inputs (section 16.1); they
   are accurate to the three or four printed digits, and four of them rest
   on `W2`.
4. The plant has one lump section per exchanger and radiator, a driving
   force at the first lump, an air side without heat capacity, and one `Wc`
   (3.6e+5 W/K; the source implies 319414 W/K, sensitivity s8); `H_T(0)` is
   0.956628 with the model `Wc` and 0.951251 with the source's.
5. The plant is a frequency-domain object: `time_domain` refuses it
   (section 16.2).
6. The `omega` grid differs by one unit in the last place between hosts and
   the overlap tolerance was widened after the results (section 16.3.2).

#### 16.3.6 What this section does not claim

No agreement of msrnoise with the MSRE beyond the counts and factors above;
no fitted parameter; no statement from E3's magnitudes (not compared); no
statement that E1's model is right or wrong; no low-frequency slope
comparison (R5). The readings of record are those at M = 4096.

## 17. The circulating delayed fraction calibrated to the measured loss (card TASK-20261027-03 P7, sensitivity S9)

Phase P7a2 (script `scripts/msre_feedback_residence.py`, config
`configs/feedback/msre_residence.yaml`; the library option is P7a1,
section 5.8) and phase P7b (the runs of record). Sections 17.1 to 17.6
state the method, the calibration, and the criteria as fixed before any
run; section 17.7 gives the run of record and its judged results, and
section 17.8 the readings. The label S9 is the owner's "S6" of 2026-11-30;
the comparison with the plant
return already uses `s6` to `s8` (section 16), so the card records them as
one item (OQ-49). The baseline stays the reading of record.

### 17.1 Why

The MSRE model of section 15 carries the precursors at the salt speed, so
its circulating delayed fraction is the model's own. Two causes can make it
differ from the measured loss of reactivity to circulation (0.212 +- 0.004 %
dk/k, zero power, 235U; ORNL-TM-2318, Sec. 2.3, p. 17): the model's
in-vessel residence of the precursors (the part of the circuit outside the
lattice, which the 1-D model has not), and the measurement. S9 tests the
first cause only: it computes the model with a residence that reproduces the
measured loss. It makes no measurement and states no bias of the
measurement.

### 17.2 The model (D14)

The model is P5c's (section 15.2) with one change. The precursors of every
family ride an equivalent in-vessel residence: core transit `tau_p`
(calibrated), precursor speed `u_p = L/tau_p`, and precursor loop
`tau_Lp = tau_L - (tau_p - tau_c)`, so that `tau_p + tau_Lp = tau_c + tau_L
= 25.19 s` (exact at `tau_p = tau_c`); the return fraction is 1. The
residence is spread over the lattice at the lattice importance; explicit
non-multiplying plena are a later option (OQ-50 (c)).

The heat side is the baseline's: `thermal_model` (or `thermal_model_plant`)
of the unmodified `derived_model(cfg)`, then `dataclasses.replace` with
`heat_speed_cm_s = dm['u_cm_s']` and `heat_loop_time_s =
dm['loop_time_s']`, so the salt speed is `L/8.46 s`, the loop 16.73 s, and
`M_f` and `Wc` are P5c's. The system is `noise_sim.flowing_system` on the
medium of `medium_and_precursors(dict(dm, u_cm_s=u_p, loop_time_s=tau_Lp))`
with zero-flux faces and the criticality scan of P5c. The void continuum of
the level-c readings keeps the salt speed `dm['u_cm_s']`, never `u_p`. The
233U model takes the 235U `tau_p`: the residence belongs to the vessel and
the flow, not to the fuel. This is a transfer and is labeled as one.

### 17.3 Calibration (D15)

The target is `delta_rho_circ = -2.12e-3` dk/k, with `delta_rho_circ =
1/k_static - 1/k_flow`, both `k_fv` of the critical S9 system (R0's
quantity exactly; `k_static` at the static speed `STATIC_U` = 1.0e-9 cm/s
with an open inlet). For each trial `tau_p` the system is rebuilt critical.
The root is found by `scipy.optimize.brentq` on [8.46, 20.0] s, `xtol` 1e-9
s, `rtol` 1e-12, at M = 4096 for 235U, and the record keeps every trial
(`tau_p`, `sigma_a`, `k_flow`, `k_static`, loss). The result is written as
its exact float and is the only residence input of the run; the run
recomputes the loss at `tau_p*` on its own BLAS kernel. A root outside
[10, 16] s stops for the owner. The weighting matters: the loss is the
importance-weighted one that R0 compares with the measured 4.54e-3 (beta_T
minus the measured loss), not the unweighted circulating fraction that the
E1 Table I value (3.62e-3) is. The calibration therefore fixes the weighted
quantity.

### 17.4 The plan (D17)

212 units at M = 4096 and M/2 = 2048, run ids as the baseline series',
paired by id: `sys` and `v6` (both fuels), `m1` (both fuels; 0, 1, 5, 8 MW;
`r_T` 0, 0.5, 1; grid G1), `m2` (235U; P5c's 18 periods; grid G2), `p1`
(plant `primary`; both fuels; 1, 5, 8 MW), `p2` (235U; plant), and `ker`
(235U; 0 and 5 MW; RC's grid). The at-power sets and the other sensitivities
of P5c and P6c are not rerun.

### 17.5 The point-kinetics reduction (D16)

CR-3 tests that the run's zero-power transfer function changes with `tau_p`
as a point-kinetics (PK) model of plug flow does. For plug flow on [0, L] at
`u = L/tau`, loop `tau_L' = 25.19 s - tau`, return 1, and fission shape and
importance `psi(x) = sin(k x)`, `k = pi/L`, take per family `s = lambda + i
omega`, `a = s/u`, `E = exp(-s tau)`, `d = a^2 + k^2`:

- `I_L = (k/u)(1 + E)/d`;
- `C_in = I_L exp(-s tau_L')/(1 - E exp(-s tau_L'))`;
- `R(omega) = (2 lambda/L) [C_in k (1 + E)/d + (a L/2 + k^2 (1 + E)/d)/(u
  d)]`, and `f = R(0)`;
- `G_PK(omega; tau) = 1/(i omega Lambda + sum_i beta_i f_i - sum_i beta_i
  R_i(omega))`, `Lambda` = 2.4e-4 s for 235U (the 233U model takes its own,
  4.0e-4 s, `configs/feedback/msre_233u.yaml`; its CR-3 ratio is reported).

The ratio is `r_pk(omega) = |G0_S9/G0_base| / |G_PK(omega; tau_p*)/G_PK(omega;
tau_c)|`, with `G0` the zero-power `K_rho` of unit `m1__235U__P0__N4096`
(S9 run; baseline: the P5c record).

### 17.6 Criteria (preregistered by the card; edges inclusive)

1. CR-0 (defaults): the library option left unset reproduces the
   baseline arrays bit for bit (P7a1 tests, CR-0a); the records of P5c, P6c,
   and RC are reproduced by the unchanged scripts (CR-0b, P7b); `run
   --base` gives arrays bit for bit equal to those of the compare, plant, and
   replication scripts for the same units on the same host (CR-0c; tests at
   64 and 128 cells, P7b at 4096).
2. CR-1 (heat side and total, every kernel unit): `Wc`, the flow rate, the
   loop `tau_L`, `r_T`, and `omega_T` equal the baseline system's bit for
   bit; `system.u = u_p` and `system.loop_time_s = tau_Lp` exactly; `|tau_p +
   tau_Lp - 25.19| <= 1e-12 x 25.19 s`.
3. CR-2a (calibration): at M = 4096 for 235U, `|delta_rho_circ(tau_p*) +
   2.12e-3| <= 1e-7` dk/k, in the calibration record and again in the run's
   `sys__235U__N4096`.
4. CR-2b (mesh): at M/2 with `tau_p*`, `|delta_rho_circ + 2.12e-3| <= 4e-5`
   (the measurement's uncertainty), and `|delta_rho_circ(M) -
   delta_rho_circ(M/2)| <= 4e-6`.
5. CR-3 (PK reduction): `|r_pk - 1| <= 2e-2` at all 401 base points of the
   G1 grid, 1e-3 to 1e+1 rad/s. The phase and 233U are reported. The grid
   of the S9 run must match the base grid of the P5c record point by point
   (rule of 2026-12-01, section 17.6.1).
6. CR-4 (mesh): P5c's V5 rule over every S9 (M, M/2) pair of `m1`, `m2`,
   `p1`, `p2`, and V-C5 (2e-2 relative) over the `ker` pairs.
7. CR-5 (validity): V1 to V4, V6, V7 with P5c's thresholds (V3 1e-6, V4
   1e-10, V6 2e-2 from 1e-2 rad/s); V8 on plant units; V-C3 (1e-6), V-C4
   (1e-10), V-C6 (2e-2 from 1e-2 rad/s), and V-C8 (1e-14) on the `ker`
   units; every pinned file and the calibration record's sha256 unchanged.
8. CR-6 (reading glue): the summary's reading code applied read-only to the
   P5c run reproduces P5c's readings of every `m1` and `m2` id bit for bit,
   and applied to the RC run reproduces RC's R1, R2, R3, and R5 bit for bit.
9. CR-7 (farmed run): one chunk repeated on owl with the cluster chunk's
   kernel forced; manifests byte-equal, `omega` within 1e-15 relative,
   continuous values within 1e-7 relative, flags equal (P6c run 2's rules).
   `tolerance-spec` writes the spec before the first chunk.

If CR-2 or CR-3 fails, the option does not do what this section states and
no S9 reading is reported.

#### 17.6.1 The CR-3 grid rule: a post-results ruling

CR-3 divides the S9 transfer function by the base one at the same
frequency, so the two `omega` grids must agree. The card fixed no grid rule;
the first implementation of the summary refused unless the two grids were
bitwise equal. The S9 run (c01, AVX2 kernel) and the P5c record (owl,
AVX-512 kernel) build the 401-point grid with `numpy.logspace`, which differs
by one unit in the last place at some points between the two
kernels; the summary therefore stopped at CR-3 before judging its value. The
owner ruled on 2026-12-01 ("Grid within 1e-15"):

1. Original rule: bitwise equality of the S9 and base grids.
2. Ruling, applied before the summary of record was written: per point
   `|omega_S9 - omega_base| <= 1e-15 |omega_base|`, the `omega` rule of CR-7
   (`CR7_omega_rel`), edge inclusive. Declined: "Keep exact; S9 grid on
   owl" and "Keep exact; rerun all on owl".
3. Values recorded (summary `checks['CR-3']`, both fuels): 22 of the 401
   points differ at all, and the largest relative difference is 2.03e-16.
   An empty or differently shaped selection is refused with the grid
   recorded.

The ruling affects only whether the summary may judge CR-3; the formula and
the tolerance of 2e-2 are unchanged. This is a rule set after the results,
not the criterion fixed beforehand.

### 17.7 The run of record and its judged results

Records are under `00runs/feedback/2026-12-01/`. The calibration, the
runs, and the default checks ran at master `e5712228` (the P7a2 merge
`ea9180fd`); the summary ran at master `9e932aa8` (with the grid rule of
section 17.6.1), whose run code is unchanged (`p7-run-M4096/OF_RECORD.json`,
sha256 `f114e324`).

| record | content |
| --- | --- |
| `p7-calibration-M4096/` | `calibration.json` sha256 `88ba1946`, `manifest.json` `aca52fa7`; owl, native SkylakeX kernel; `tau_p*` = 13.145300598222457 s from 8 trials, 7 iterations, wall 10.4 s |
| `p7-run-M4096-tolerance/` | CR-7 spec, sha256 `58f8aacb`, written before the map |
| `p7-run-M4096/` | 212 units in three gateway chunks on cluster workers 0 and 1 (Haswell asked and probed, environment `49819ede`); chunk 0 repeated on owl with the Haswell kernel forced, overlap passed |
| `p7-default-check/` | CR-0b and CR-0c |
| `p7-summary-M4096/` | `summary.json` sha256 `1eb71b1a`, passed |

Judged results (`summary.json`, `checks`; CR-0 from `p7-default-check/`):

| Item | Bound | Measured |
| --- | --- | --- |
| CR-0b | bitwise | 6 of 6 owl units (P5c) and 17 of 17 c01 units (4 P6c, 13 RC) equal to their records; option at base equal to head |
| CR-0c, 4096 cells | bitwise, P7a2 rule | 4 of 4 units equal |
| CR-1, 204 units | bitwise; total 25.19 s within 1e-12 | passed |
| CR-2a, `delta_rho_circ` at `tau_p*` | within 1e-7 of -2.12e-3 | -2.1199999999939e-3 (calibration); -2.1199999999935e-3 (run) |
| CR-2b, M/2 | within 4e-5; M against M/2 within 4e-6 | -2.1200159722e-3 (deviation 1.6e-8); difference 1.6e-8 |
| CR-3, 235U, 401 points | `abs(r_pk - 1)` within 2e-2 | 4.9035e-3 (`r_pk` 0.99510 to 1.00052); phase difference at most 0.259 deg |
| CR-3, 233U (reported) | | 1.5537e-3; phase difference at most 0.189 deg |
| CR-4, V5 (98 pairs; 9 have no judged point) | worst ratio 1 | 0.735 over the other 89 |
| CR-4, V-C5 | 2e-2 | 2.48e-3 |
| CR-5, V3 | 1e-6 | 1.18e-7 |
| CR-5, V4 (204 runs) | 1e-10 | 1.33e-14 |
| CR-5, V6 | 2e-2 | 1.66e-3 |
| CR-5, V-C4 | 1e-10 | at most 3.79e-16 |
| CR-5, V-C6 | 2e-2 | 6.0e-4 |
| CR-5, V-C8 | 1e-14 | 2.56e-16 |
| CR-6 | bitwise | 148 `m1`, `m2` ids and RC R1, R2, R3, R5 equal; words identical |
| CR-7 | overlap | passed (gather sha256 `64879ff0`) |

The ratio `|G0_S9/G0_base|` itself lies between 0.597 and 0.871 (235U) and
between 0.594 and 0.969 (233U), so CR-3 tests the PK reduction of a change
of that size, not a null change. The two grids differ at 22 of 401 points,
by at most 2.03e-16, in both fuels (section 17.6.1). All judged
items pass: S9 is of record, and the baseline stays the reading of record.

### 17.8 Readings (reported, not judged)

Values are from `p7-summary-M4096/summary.json`, `readings`, at M = 4096;
S9 stands beside the baseline (the P5c, P6c, and RC records). Bands, floors,
and words are those of section 15.5. No reading is a validation. The
numbering follows the card's rules for the readings.

**1. R0 like for like (235U).** The unweighted fraction is 4.998e-3 (S9)
and 4.144e-3 (baseline); `beta_T + delta_rho_circ` is 4.540e-3 and 3.724e-3;
the loss is -2.120e-3 and -2.936e-3.

| quantity | source | S9 | baseline |
| --- | --- | --- | --- |
| unweighted | 3.62e-3 (E1 Table I) | differs by a factor of 1.4 | differs by a factor of 1.1 |
| weighted | 4.54e-3 (measurement) | differs by a factor of 1 | differs by a factor of 0.82 |
| weighted | 4.43e-3 (TM-2318 model) | differs by a factor of 1 | differs by a factor of 0.84 |
| weighted | 4.44e-3 (Prince, E3 Table II) | differs by a factor of 1 | differs by a factor of 0.84 |
| loss | -2.12e-3 (measurement) | equal by calibration | differs by a factor of 1.4 |
| loss | -2.22e-3 (E3 Table II) | differs by a factor of 0.95 | differs by a factor of 1.3 |

For 233U (S9; baseline): unweighted 2.045e-3; 1.631e-3 against 1.9e-3
(factors 1.1; 0.86); weighted 1.825e-3; 1.441e-3 against 1.71e-3 (factors
1.1; 0.84); loss -1.075e-3; -1.459e-3 against -0.93e-3 (factors 1.2; 1.6).
The 233U model takes the 235U `tau_p*` (section 17.2). The residence moves
the unweighted fraction away from E1 Table I, and the weighted fraction to
the weighted sources (235U by calibration; 233U within a factor of 1.1);
the note of section 15.5 states the comparison like for like.

**2. Residence facts (235U).** `tau_p*` = 13.1453 s against `tau_c` = 8.46
s; `tau_Lp` = 12.0447 s against `tau_L` = 16.73 s; `u_p` = 12.934 cm/s. The
PK circulating fraction is 3.740e-3 at `tau_c` and 4.556e-3 at `tau_p*`. The
per-family in-core fractions `f_i = 1 + loss_i/beta_i` (one family alone, at
the full system's critical `sigma_a`):

| family | `lambda_i` (1/s) | `beta_i` | `f_i` baseline | `f_i` S9 |
| --- | --- | --- | --- | --- |
| 1 | 0.013336 | 2.332e-4 | 0.2757 | 0.4256 |
| 2 | 0.032739 | 1.2035e-3 | 0.2823 | 0.4326 |
| 3 | 0.12078 | 1.1489e-3 | 0.3707 | 0.5222 |
| 4 | 0.30278 | 2.5760e-3 | 0.6012 | 0.7386 |
| 5 | 0.84949 | 1.0561e-3 | 0.8767 | 0.9385 |
| 6 | 2.853 | 4.424e-4 | 0.9847 | 0.9934 |

`sum_i beta_i f_i` is 3.740e-3 (baseline) and 4.553e-3 (S9), beside
`beta_T + delta_rho_circ` of 3.724e-3 and 4.540e-3. The per-family losses
are not additive in `k`, so the sums differ from the weighted values (by
0.4 % and 0.3 %).

**3. Change rows.** Largest change per class over the `m1` units (S9
against the baseline at the same id; the floors are 0.015 decade gain, 2
deg phase, 0.01 decade `omega`, 0.015 decade period):

| class | largest change | unit | above the floor |
| --- | --- | --- | --- |
| gain band median | 0.221 decade (E1 Fig. 8, 1 MW, B2, with ambiguous) | `m1__235U__P1__rT1` | 140 of 213 |
| phase band median | 25.7 deg (E2 Fig. 13, B2) | `m1__235U__P8__rT1` | 177 of 236 |
| `omega_pk` and `T_pk` | 0.327 decade | `m1__233U__P1__rT0p5` | 18 of 18 |
| dip frequency | 0.39 decade | `m1__233U__P5__rT0` | 4 of 14 |
| dip ratio | 0.227 decade | `m1__235U__P5__rT1` | 11 of 14 |

For `m2`: `T_pk` 0.257 decade (`m2__235U__P2__rT0p5`, 45 of 45 above the
floor) and `T_d` 0.160 decade (`m2__235U__P2p46790636__rT1`, 18 of 18). For
the plant units: `p1` gain band 0.214 decade (`p1__235U__P5`, 38 of 67),
phase band 24.5 deg (`p1__235U__P5`, 55 of 74), `T_pk` 0.166 decade, dip
ratio 0.108 decade; `p2` `T_pk` 0.167 decade (`p2__235U__P4p850936134`) and
`T_d` 0.326 decade (`p2__235U__P2`). Consistent readings (S9; baseline):

| set | quantity | S9 | baseline |
| --- | --- | --- | --- |
| `m1` | R1 bands | 43 of 193 | 34 of 193 |
| `m1` | R1 points | 568 of 1946 | 224 of 1946 |
| `m1` | R2 | 2 of 6 | 3 of 6 |
| `m1` | R3 | 0 of 3 | 0 of 2 |
| `m1` | E3 | 0 of 9 | 0 of 9 |
| `m2` | R4 `T_pk` | 7 of 83 | 7 of 88 |
| `p1` | R1 bands | 11 of 61 | 12 of 61 |
| `p1` | R1 points | 198 of 620 | 105 of 620 |
| `p1` | R2 | 2 of 2 | 1 of 2 |
| `p2` | R4 `T_pk` | 25 of 31 | 0 of 31 |

`T_d` above uses the low-pass formula (note of 2026-12-23, section 15.5).

**4. Headline readings** (`g` = model over measured, band medians of the
unambiguous view; S9, baseline):

| E2 Fig. 13, 8 MW | B1 | B2 | B3 | B4 |
| --- | --- | --- | --- | --- |
| `r_T` = 0 | 2.585; 2.571 | 0.851; 1.076 | 1.030; 1.489 | 1.123; 1.632 |
| `r_T` = 0.5 | 1.293; 1.273 | 1.145; 1.618 | 0.952; 1.393 | 1.158; 1.631 |
| `r_T` = 1 | 0.559; 0.551 | 1.467; 2.257 | 1.070; 1.528 | 1.191; 1.656 |
| plant | 0.770; 0.755 | 1.269; 1.801 | 0.954; 1.457 | 1.129; 1.626 |

E1 Fig. 8, zero power: B1 1.192 (baseline 1.865), B2 1.068 (1.675); B3 and
B4 are not formed. The `T_pk` factors (model over source, S9; baseline) over
the `m2` and `p2` units at 4.85, 5, and 6.68 MW (E1 Fig. 9 theory, E2 Fig.
12 theoretical and experimental, 8 factors per case): `r_T` = 0, 2.58 to
2.90 (2.04 to 2.29); `r_T` = 0.5, 0.75 to 0.80 (0.545 to 0.614); `r_T` = 1,
0.81 to 0.87 (0.595 to 0.655); plant, 0.94 to 0.96 (0.64 to 0.68).

**5. Void level c at S9** (RC's functions on the `ker` units; `V_M1` in
vol %, by `r_T` = 0, 0.5, 1):

1. R2: `V_M1` at 19.696 psia is 0.02240, 0.02055, 0.01894 (baseline 0.01544,
   0.01330, 0.01174); the reports' bracket is [0.023, 0.045]; the word is
   "outside by a factor 1.03" (baseline: 1.49).
2. `V_M1` at Q1c (24.177 psia) is 0.02750, 0.02522, 0.02325, "inside the
   reports' bracket"; the factor against 19.696 psia is 1.2275.
3. R3: Fig. 3a curve nodes consistent at 13, 9, and 7 of 19; symbols
   consistent at 4 of 22 (`r_T` = 0) and 1 of 22 (0.5 and 1). The loop dip
   ratio and dip frequency are those of the S9 dip readings of item 8.
4. R5: `Kbar2` = 39949 at the three `r_T` (at 5 MW); for alpha 1.17e-6
   per vol %^2 the one-sided rms words read "outside by a factor 1.45"
   (two-sided 2.05), for 4.34e-6 2.79 (3.95), at every `r_T`.
5. `m_S9(r_T) = V_A1/V_M1_S9(r_T)` with `V_A1` = 0.03114 vol % from the
   pressure-run record: 1.390, 1.516, 1.644 (baseline 2.016, 2.341, 2.653).
6. Q5: `V_M1_S9 g1` is 0.02300, 0.02457, 0.02577 vol %, the 8 MW ratio applied
   at 5 MW.

**6. Model-free source ratio `b`** (authors' calculated curve over their
measured points; unflagged points; band medians): E2 Fig. 13 (8 MW) B1 0.816
(3 points), B2 0.838 (10), B3 0.868 (21), B4 1.125 (19); TM-2318 Fig. 3a (5
MW) B1 5.68 (2), B2 1.202 (10), B3 1.312 (4), B4 1.213 (6), and 1.362 at
the fundamental (0.025 cps).

**7. Shares.** For a baseline factor `g0 > 1`, S9 factor `g9`, and `b`:
`s_beta = log(g0/g9)/log(g0)`, `s_b = log(b)/log(g0)`, and `rho = g9/b`.

| reading | `g0` | `g9` | `b` | `s_beta` | `s_b` | `rho` |
| --- | --- | --- | --- | --- | --- | --- |
| E2 Fig. 13 B3, `r_T` = 0 | 1.489 | 1.030 | 0.868 | 0.926 | -0.356 | 1.187 |
| E2 Fig. 13 B3, `r_T` = 0.5 | 1.393 | 0.952 | 0.868 | 1.149 | -0.428 | 1.097 |
| E2 Fig. 13 B3, `r_T` = 1 | 1.528 | 1.070 | 0.868 | 0.840 | -0.334 | 1.233 |
| E2 Fig. 13 B3, plant | 1.457 | 0.954 | 0.868 | 1.124 | -0.376 | 1.100 |
| E2 Fig. 13 B4, `r_T` = 0 | 1.632 | 1.123 | 1.125 | 0.764 | 0.240 | 0.998 |
| E2 Fig. 13 B4, `r_T` = 0.5 | 1.631 | 1.158 | 1.125 | 0.701 | 0.240 | 1.029 |
| E2 Fig. 13 B4, `r_T` = 1 | 1.656 | 1.191 | 1.125 | 0.654 | 0.233 | 1.058 |
| E2 Fig. 13 B4, plant | 1.626 | 1.129 | 1.125 | 0.750 | 0.242 | 1.004 |
| Fig. 3a B4, `r_T` = 0 | 1.700 | 1.261 | 1.213 | 0.563 | 0.363 | 1.040 |
| Fig. 3a B4, `r_T` = 0.5 | 1.649 | 1.255 | 1.213 | 0.546 | 0.385 | 1.035 |
| Fig. 3a B4, `r_T` = 1 | 1.662 | 1.266 | 1.213 | 0.537 | 0.379 | 1.044 |
| Fig. 3a fundamental `m`, `r_T` = 0 | 2.016 | 1.390 | 1.362 | 0.530 | 0.441 | 1.020 |
| Fig. 3a fundamental `m`, `r_T` = 0.5 | 2.341 | 1.516 | 1.362 | 0.511 | 0.364 | 1.113 |
| Fig. 3a fundamental `m`, `r_T` = 1 | 2.653 | 1.644 | 1.362 | 0.491 | 0.317 | 1.207 |

For B3, `b` is below 1, so `s_b` is negative and `s_beta` can exceed 1: the
measured curve lies below the calculated one there, and the shares are not
read as parts of a sum. The B4 shares add to 1 with `s_rho` (0.0085, -0.0040,
0.059, and 0.113 of `log g0` for the plant and `r_T` = 0, 0.5, 1).

**8. Residuals.** E2 Fig. 13 B2: `g9` = 0.851, 1.145, 1.467 (`r_T` = 0, 0.5,
1) and 1.269 (plant), with `g9/b` = 1.016, 1.366, 1.750, and 1.514. In the
loop window [0.20, 0.30] rad/s, `g` over the 11 Fig. 13 points ranges (S9;
baseline) from 0.946 to 1.221 (1.407 to 1.862) at `r_T` = 0, 0.693 to 1.081
(0.876 to 1.528) at 0.5, 0.204 to 1.670 (0.208 to 2.131) at 1, and 0.602 to
1.106 (0.720 to 1.512) for the plant; over the 2 Fig. 3a points, 1.355 to
1.533 (2.039 to 2.428) at 0, 1.174 to 1.541 (1.615 to 2.482) at 0.5, and
0.376 to 1.931 (0.390 to 3.665) at 1. The dip ratio of E2 Fig. 13 at S9
(baseline) is 0.912 for `r_T` = 0 (dip in the source only reported), 0.491 (0.417) at
0.5, 0.0684 (0.0445) at 1, and 0.360 (0.289) for the plant, against 0.655
for the source; the dip frequency is 0.1905 rad/s at `r_T` = 0 and
0.243 to 0.2505 rad/s elsewhere. The E1 Fig. 8 zero-power B3 median is not
formed. The `T_pk` factors are in item 4; the per-family split in item 2.

**9. Expectations recorded before any run** (never a criterion):
`tau_p*` 13.1453 s (found 13.1453 s); E2 Fig. 13 B4 1.13 to 1.20 at the
three `r_T` (found 1.123, 1.158, 1.191) and 1.14 with the plant (1.129);
Fig. 3a B4 about 1.26 (1.261, 1.255, 1.266); `m` about 1.40, 1.53, 1.66
(1.390, 1.516, 1.644); `T_pk` ratio 0.75 to 0.98 (found 0.75 to 0.96 at `r_T`
= 0.5, 1, and the plant; 2.58 to 2.90 at `r_T` = 0, outside).

S9 moves the E2 Fig. 13 B4 median by 0.14 to 0.16 decade at the three `r_T`
and the plant (`log10` of baseline over S9 from the table of item 4), above
the floor of 0.015 decade, and the S9 values lie within the recorded
expectations except two: the `T_pk` ratio at `r_T` = 0, and the E2 Fig.
13 B4 median at `r_T` = 0 (1.123, below the range 1.13 to 1.20). The residual `rho` is
open: it is 0.998 to 1.058 at B4 and up to 1.75 at B2.

### 17.9 What this section does not claim

No measurement bias is stated: `b` and the shares are readings of digitized
data, and the measured part is the model-free `b` with the reports' own
documentation. The shares are not parts of a sum where `b` is below 1. No
claim follows from the 233U transfer beyond its label. The development value
of `tau_p*` is scratch and not of record. The model's part is the
importance-weighted circulating fraction (3.724e-3 against 4.54e-3 at the
baseline); the S9 values agree with the measured loss by construction, and
no reading names the circulating fraction as a cause.

## 18. The delayed-neutron importance from the axial geometry (card TASK-20261201-01 R4a, sensitivity S10)

Phase R4a3 (script `scripts/msre_feedback_geometry.py`, config
`configs/feedback/msre_geometry.yaml`; commands and exit codes in
`docs/reference/feedback_runs.md`, "MSRE comparison with geometry-based delayed-neutron
importance"). The library pieces are the per-cell flowing systems of R4a1
(`noise_sim.CellSystem`, `docs/NOISE_OUTPUT.md` 21) and the thermal window of
R4a2 (`ThermalModel.window_cm`, section 5.9). This section states the model
and the checks as fixed before any run of record (18.1 to 18.6), the results
of the checks at the mesh of record (18.6), and the readings of the runs of
record (18.7).

### 18.1 Why

S9 (section 17) reproduces the measured loss of reactivity to circulation by
calibrating one in-vessel residence. S10 asks the same question from the
other side: how much of the circulating delayed fraction, and of the factor
that paper B attributes to it, does the axial geometry of the lattice give
without a calibrated parameter. It makes no measurement and fits nothing to
one.

### 18.2 The model (D3)

The model is P5c's (section 15.2) with the neutronics and the precursor path
replaced; the heat side is unchanged.

1. Geometry: the CASMO-2 plane set of the surrogate state of
   TASK-20261015-01 P6d (deck c2, 188 axial slices, two groups),
   `SurrogateSet.cell_arrays(m, u)` at m cells per slice, zero-flux faces.
2. Precursor path: speed u = 170.027/9.4 cm/s over the whole slab, loop time
   25.2 s - L/u, return fraction 1 (P6d's primary map, ORNL-TM-728 Table 5.4).
3. Delayed data: paper B's six families (`derived_model`: beta_i, lambda_i;
   sum beta_i = 6.66e-3), each with beta_ih = beta_i for both fissioning
   groups and the set's delayed chi. The speeds v of both groups are
   multiplied by one factor c so that the static generation time is 2.4e-4 s
   (18.4).
4. Criticality: `surrogate.lambda_mode` on these arrays with the loop, every
   state refined by one bordered Newton step (`refine=1`, R4a0; config key
   `lambda_refine`); the critical system is `nu_sigma_f/k_FV`, and the noise
   system is `noise_sim.cell_system` of that state (D1).
5. Heat side: `thermal_model(dm, P, r_T)` (or `thermal_model_plant`) of the
   unmodified `derived_model`, then `heat_speed_cm_s = W/8.46`,
   `heat_loop_time_s = 16.73` and `window_cm = (a, b)`, W = b - a =
   170.65625 cm (slices 45 to 130, inclusive, of the slab axis). The
   lattice transit of the heat is E1's 8.46 s, the heat loop E1's 16.73 s;
   M_f, M_g, hA, gamma, and `nodes='cells'` are P5c's, and Wc = M_f/8.46 s.
6. Channels: E1 Table I production channels with the graphite coefficient
   rescaled per built system (18.3).
7. Reactivity input: an `absorption_mode` in the thermal group (CASMO-2
   group 1), relative unit, shape `window(a, b)`. rho_A is the central
   difference of k_FV with sigma_a,1 -> sigma_a,1 (1 -+ 1e-4) in the window
   cells (`DELTA_REL`, the formula of `rho_absorption`); K_rho = power/rho_A,
   with power the `feedback.kernel` dP/P0 of section 2, for every unit, zero
   power included. A judgment call: in two groups the fission power replaces
   P5c's uniform own detector.
8. Void: the `ker` units on RC's grid with this rod input; the void
   continuum takes the salt speed of the heat side (W/8.46), never the
   precursor speed (`docs/VOID_NOISE.md`, "Level c at the geometry-based
   importance (S10)").

The variants are S10-F (item 2 with u = 170.027/8.46 cm/s and loop time
25.19 s - L/u, E1's map) and S10-N (item 3 with the set's own families and
speeds, no scaling of v).

The V6 and V-C6 reference is `flowing.propagating_reference_cell_averages`
with k = 0 and `steady='multiple_shooting'` at one critical sigma_a per unit
(owner ruling on R4a3, "Multiple-shooting reference"), since the
single-shooting harmonic reference refuses the 373 cm slab.

### 18.3 The graphite rescale (OQ-15 (a))

The window's graphite channel acts in the window cells only (section 5.9),
so a uniform graphite temperature step gives alpha_cd,g(1), 0.96977 of
E1's alpha_g on S10. The owner decided on 2026-12-01 (R4a2f amendments to
R4a3, OQ-15 (a); declined: no rescale, with every S10 number stated 3.0 %
below E1's graphite coefficient) that each built system, every variant at
every mesh, takes one secant step through the origin:

    c_g = alpha_g,E1 / alpha_cd,g(1),

where alpha_cd,g(c) is the uniform-graphite-dT coefficient of
`feedback.reactivity_coefficients` on the built system with
`ProductionChannels(alpha_s, c alpha_g)` and the S10 window model (thermal
model at 8 MW, r_T = 0). Every unit of that system then uses
`ProductionChannels(alpha_s, c_g alpha_g)`. The value on S10 is c_g about
1.0312 (planner probe: E1's value reached within 2.6e-10). The salt channel
is not scaled. The config key `graphite_window_scale: secant` is fixed by
the spec. `build.json` records c_g, alpha_cd,g(1), and alpha_cd,g(c_g) per
system. The scale is a model choice, not a fit to a measurement: it
restores E1's coefficient for a uniform graphite step, and the spatial
weighting by the window stays the model's.

### 18.4 R0 and the generation time (D4, D5)

R0 is computed like for like on the same arrays and mesh:

    delta_rho_circ = 1/k_static - 1/k_flow,
    beta_circ,eff  = beta_eff,static + delta_rho_circ,

with both k_FV from `lambda_mode`, k_static at u = `STAGNANT_U` = 1e-8 cm/s
and an open inlet (P6d's convention; paper B's `STATIC_U` is 1e-9 cm/s on its
own model; both are recorded), and beta_eff,static the adjoint-weighted
delayed fraction of the static state (the estimator of S4,
`beta_static_adjoint`). The comparison values are 4.54e-3 (measured), 4.43e-3
(ORNL-TM-2318's model), and 4.44e-3 (Prince; E3 Table II) for beta_circ,eff,
and -2.12e-3 (measured) and -2.22e-3 (E3) for the loss
(`r0_sources` of the config, with locators).

The generation time is

    Lambda = <psi0, phi0/v> /
             <psi0, sum_g chi_p,g sum_h (1 - beta_h) nu_h phi0_h
                    + sum_i chi_i,g sum_h beta_ih nu_h phi0_h>

on the static lambda mode (u = 1e-8 cm/s, open inlet) at the run's mesh,
psi0 the adjoint density of `lambda_mode`. The factor is c = Lambda(v)/2.4e-4
s and v' = c v. The static state is unchanged by the scaling (phi0 and k
bitwise).

### 18.5 Units and variants (D6)

At each mesh m of the ladder (16, 32, and 64 cells per slice), 235U only, ids
as P5c's and P6c's: `sys` and `v6` (R0, rho_A, D5, the uniform-dT alpha check,
V6); 10 `m1` units (P0 and P1, P5, P8 at r_T 0, 0.5, 1; grid G1); 54 `m2`
units (P5c's 18 period powers at three r_T; grid G2); 3 `p1` and 18 `p2` units
(P6c's plant, variant `primary`); and 4 `ker` units (P0 and P5 at three r_T,
RC's grid; P0 once, P5 at each r_T). That is 91 units per mesh and 273 on the
ladder, less the one `v6` unit at m = 64 (18.8), so 272 (`units_ladder`).
S10-F and S10-N run `sys`, `v6`, the 10 `m1`, the 3 `p1`, and the 4 `ker` units at the mesh of record only (19 each, 38). The plan is
310 units (the original definition: 311, with `v6` at every mesh).

### 18.6 Checks

The acceptance items of phase R4a3 (CA3) are judged by the tests and by the
verifier; the items of the runs (CR-G) by `summary`. Edges are inclusive.

1. CA3-0: the loader refuses an unknown, missing, or changed key (exit 2),
   and every pin is checked.
2. CA3-1, the S4 control: on the set's own families at m = 8 with P6d's map
   (25.2 s) and `refine=0`, `k_flow` and `k_static` within 1e-12 relative of
   S4-b's record `s4.json`, `drho_s_pcm` within 1e-9 pcm, and
   beta_eff,static and beta_circ,eff within 1e-12 relative. CA3-1b reports
   the refined R0 against the unrefined one (k within 1e-11 relative,
   `drho_s_pcm` within 1e-5 pcm, beta_circ,eff within 1e-10 relative).
3. CA3-2: Lambda after scaling within 1e-12 relative of 2.4e-4 s.
4. CA3-3: per unit, M_f, M_g, hA, gamma, r_T, and P0 bit for bit those of
   `derived_model` and the thermal model; Wc within 1e-15 relative of P5c's
   derived value; the heat loop time 16.73 s and W = 170.65625 cm exactly;
   the plant check passes. CA3-3b: beta_i and lambda_i equal
   `derived_model`'s bit for bit and the sum of beta_i is 6.66e-3 within
   1e-15 relative.
5. CA3-4, reading glue: the summary's reading code, applied read-only to
   `p5c-run-M4096`, reproduces the P5c summary's readings of every `m1` and
   `m2` id bit for bit; applied to `rc-model-M4096`, it reproduces RC's
   `readings.json` R1, R2, R3, and R5 bit for bit, with identical words; b
   read from a P7b summary equals P7's function's b on the same digitized
   data. This is CR-G8 on the run's commit.
6. CA3-5: at m = 2 the whole plan runs, and `summary` exits 0 or 1, never 2.
7. CR-G0: 310 units, each with its manifest, and `v6__235U__m64` when the
   mesh of record is 64 (18.8); chunk records and gather hashes.
8. CR-G1: the S4 control recomputed in the run on its kernel, within 1e-10
   relative of `s4.json`.
9. CR-G2: for every built system, `cell_system` accepts the state (the
   critical-residual ratio at most 1e-9 or the componentwise backward error
   at most 2e-15, R4a0 and OQ-12 (b); both are recorded), the flux and
   adjoint are positive, and the uniform-dT alphas are within 1e-8 relative
   of E1's. The graphite alpha is judged on alpha_cd,g(c_g) (18.3).
10. CR-G3: CA3-2 and CA3-3 on every unit.
11. CR-G4, the mesh of record: the first m in (32, 64) for which P5c's V5
    (a quarter of the consistency band, section 15.1) passes over every S10
    (m, m/2) pair of `m1`, `m2`, `p1`, and `p2`, and V-C5 (2e-2 relative at
    every RC frequency) over the `ker` pairs.
12. CR-G5, validity at the mesh of record: V1 to V4, V6, and V7 with P5c's
    thresholds (V3 1e-6, V4 1e-10, V6 2e-2 from 1e-2 rad/s); V6 fails when a planned
    `v6` unit at the mesh of record is absent; V8 on the plant
    units; V-C3 (1e-6), V-C4 (1e-10), V-C6 (2e-2 from 1e-2 rad/s), and V-C8
    (1e-14) on the `ker` units; every pin.
13. CR-G6, for a farmed run, the overlap under the spec written by
    `tolerance-spec` before the map: manifests byte-equal, omega within
    1e-15 relative, continuous values within 1e-7 relative, flags and
    booleans equal (P6c's rule set, owner ruling 2026-11-14).
14. CR-G7: the thermal (`thermal_above_omega_res`) and advected
    (`advected_above_omega_res`) flags recorded per unit and band; a band
    median counts flagged points as P5c's readings do.

The runs of record (310 units: 272 on the ladder at 16, 32, and 64 cells per
slice, and 38 variant units at the mesh of record) ran on cluster workers
13, 15, 16, and 17 (class c02, SkylakeX asked and probed, environment
`49819ede`) with commit `1e3356fa` and script sha256 `79e5aa38`
(`00runs/feedback/2026-12-02/r4a-run/OF_RECORD.json`). The summary
(`r4a-summary/summary.json`, sha256 `ce62b41f`, `of_record` true) passes
CR-G0 to CR-G8 and picks M = 32 as the mesh of record:

| Item | Bound | Measured (`summary.json`, `checks`) |
| --- | --- | --- |
| CR-G0 units | 310, each with its manifest | 310 of 310; no missing, unplanned, or failed chunk |
| CR-G1 S4 control (m = 16, 32, 64) | 1e-10 relative | 0.0 on every item (k_flow, k_static, drho_s_pcm, beta_eff,static, beta_circ,eff) |
| CR-G2 critical ratio (5 systems) | 1e-9, or backward error 2e-15 | ratio at most 2.97e-10 at m = 16 and 32 and the variants; 1.29e-9 at m = 64, accepted on its backward error 3.56e-16 |
| CR-G2 uniform-dT alphas | 1e-8 relative of E1 | salt at most 7.62e-9; graphite at most 2.68e-10 |
| CR-G3 heat side and Lambda | CA3-2, CA3-3 | 0 failures |
| CR-G4 V5 worst ratio, m = 32 | 1 | 0.886 over 85 pairs, 76 with a judged reading (m = 64: 0.455, same 76) |
| CR-G4 V-C5, m = 32 | 2e-2 | 3.43e-3 (m = 64: 1.72e-3) |
| CR-G5 V4 | 1e-10 | 2.36e-15 over 123 runs |
| CR-G5 V-C3 | 1e-6 | 7.37e-9 (m = 32) |
| CR-G5 V-C8 | 1e-14 | 2.33e-16 (S10-F) |
| CR-G5 V1, V2, V3, V6, V7, V8, V-C4, V-C6, pins | P5c thresholds | pass; V6 present at m = 32 for S10, S10-F, S10-N |
| CR-G6 overlap | 9fe6390a | 92 of 92 and 26 of 26 files byte-equal |
| CR-G7 flags | recorded per unit and band | recorded for every ladder and variant unit |
| CR-G8 reading glue | bitwise | 128 of 128 P5c ids; RC R1, R2, R3, and R5, and their words, equal; b equal |

At m = 64 the critical-residual ratio 1.29e-9 exceeds 1e-9, so the state
is accepted by the componentwise backward error (the "or" of item 9). The
variants S10-F and S10-N were submitted at M = 32 from the development
preview of CR-G4; the run's own CR-G4 then picked 32 (V5 at m = 32 passes
over every pair), so they are the variants at the mesh of record. That
submission was conditional, by a rule fixed before either map: had CR-G4
picked M = 64, the M = 32 variants would not have been of record and the
run would have stopped there. The unit `v6__235U__m64` was not run
(18.8). The overlap is chunk 1 of each map on owl with
`OPENBLAS_CORETYPE=SkylakeX` forced (tolerance spec
`r4a-run-tolerance/tolerance.json`, sha256 `9fe6390a`, written before
either map). The summary and CR-G8 ran on owl. The plan had placed the
summary on a c02 worker; it was moved to owl before any run, because CR-G8
compares bit for bit with records made on owl, and 19 of the P5c ids differ
in their last bits on c02.

### 18.7 Readings (reported, not judged; rules fixed before any run)

Values are from `00runs/feedback/2026-12-02/r4a-summary/summary.json`,
`readings`, at the mesh of record M = 32 cells per slice, with S10-F and
S10-N at the same mesh. The baseline and S9 are the records of P5c, P6c, and
RC at M = 4096 (section 15) and the S9 summary (section 17.8). Every S10
number below is for deck c2 (not c3; the c3 circulation loss is 5.2 pcm,
2.4 %, lower, P11c T1; `caveats` of the file) and for the approximation
(6m) of P6d (`docs/DIFFUSION_SURROGATE.md`, 16.1, item 1): one salt speed
over the whole slab. No reading is a validation.
Bands, floors, and words are those of section 15.5.

The summary reports R0 (S10, S10-F, S10-N, the baseline, and S9) with the
words "within the measurement's 3 sigma" (loss within 1.2e-4 dk/k of
-2.12e-3), "consistent" (within 15 % of 2.12e-3, P6d's M4 band), or "differs
by a factor of X"; the per-family importance-weighted in-core fractions; the
change of every P5c reading against the baseline, in decade or degrees,
against the floors (0.015 decade in gain, 2 degrees in phase, 0.01 decade in
`omega_pk`, 0.015 decade in period); the headline bands for paper B; the
void readings of level c (`docs/VOID_NOISE.md`); the shares
s_G = log(g0/gG)/log(g0) and the residual gG/b against the model-free source
ratio b ("not formed" when g0 <= 1); and S10 beside S9 in decade. The
expectations recorded before any run are reported against and were never a
criterion (probes at m = 8, so the run meshes differ): S10 loss about
213 pcm and beta_circ,eff about 4.53e-3; S10-F about 234 pcm and 4.32e-3;
S10-N about 209 pcm and 4.43e-3.

**1. R0 like for like (235U).** The loss is delta_rho_circ =
1/k_static - 1/k_flow; the weighted fraction is `beta_circ,eff` (section
18.4). S10 and S10-F share k_static = 0.987376 and
beta_eff,static = 6.66e-3; S10 has k_flow = 0.985300 and S10-F 0.985104. The
S10 loss is 213.4 pcm (expected about 213), S10-F 233.6 pcm (about 234), and
S10-N 208.6 pcm (about 209). The speed factor of S10 is c = 1.1041 (Lambda =
2.4e-4 s); S10-N keeps the set's own speeds, with Lambda = 2.650e-4 s.

| quantity | S10 | S10-F | S10-N | S9 | baseline |
| --- | --- | --- | --- | --- | --- |
| loss (dk/k) | -2.134e-3 | -2.336e-3 | -2.086e-3 | -2.120e-3 | -2.936e-3 |
| loss against -2.12e-3 (measurement) | 1.007 | 1.102 | 0.984 | 1.000 | 1.385 |
| loss against -2.22e-3 (E3 Table II) | 0.961 | 1.052 | 0.940 | 0.955 | 1.323 |
| weighted fraction | 4.526e-3 | 4.324e-3 | 4.428e-3 | 4.540e-3 | 3.724e-3 |
| weighted against 4.54e-3 (measurement) | 0.997 | 0.952 | 0.975 | 1.000 | 0.820 |
| weighted against 4.43e-3 (TM-2318 model) | 1.022 | 0.976 | 0.999 | 1.025 | 0.841 |
| weighted against 4.44e-3 (Prince, E3 Table II) | 1.019 | 0.974 | 0.997 | 1.023 | 0.839 |

Words for the loss against the measurement: S10 "within the measurement's 3
sigma" (absolute difference 1.41e-5 dk/k against 1.2e-4); S10-F
"consistent" (2.16e-4 dk/k, a factor of 1.10); S10-N "within the
measurement's 3 sigma" (3.43e-5 dk/k); the baseline "differs by a factor of
1.4"; S9 equals the measurement by calibration. The factors in the table are
model over source (`readings.R0.rows`).

**2. Per-family in-core fractions (235U).** `f_i = 1 + loss_i/beta_i`, one
family alone, at the full system's critical sigma_a
(`readings.residence`). The six families are paper B's (sum of beta_i =
6.66e-3):

| family | lambda_i (1/s) | beta_i | f_i baseline | f_i S9 | f_i S10 | f_i S10-N |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.013336 | 2.3315e-4 | 0.2757 | 0.4256 | 0.4217 | 0.4216 |
| 2 | 0.032739 | 1.2035e-3 | 0.2823 | 0.4326 | 0.4302 | 0.4302 |
| 3 | 0.12078 | 1.1489e-3 | 0.3707 | 0.5222 | 0.5246 | 0.5246 |
| 4 | 0.30278 | 2.5760e-3 | 0.6012 | 0.7386 | 0.7425 | 0.7426 |
| 5 | 0.84949 | 1.0561e-3 | 0.8767 | 0.9385 | 0.9400 | 0.9400 |
| 6 | 2.853 | 4.4240e-4 | 0.9847 | 0.9934 | 0.9941 | 0.9941 |

The sum of `beta_i f_i` is 4.564e-3 for S10 and 4.465e-3 for S10-N. The
beta_i column is S10's; S10-N takes the set's own families, whose sum of
beta_i is 6.514e-3.

**3. E2 Fig. 13 gains at 8 MW.** Gain ratios g = model/measured band medians
(unambiguous view) in the bands B1 to B4, with b the model-free source ratio
(`readings.headline.e2_fig13_cabs_8MW`, `readings.b`):

| r_T | band | b | baseline g | S10 g | S10-F g | S10-N g | S9 g |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | B1 | 0.816 | 2.571 | 2.736 | 2.734 | 2.736 | 2.585 |
| 0 | B2 | 0.838 | 1.076 | 0.861 | 0.916 | 0.872 | 0.851 |
| 0 | B3 | 0.868 | 1.489 | 1.066 | 1.169 | 1.085 | 1.030 |
| 0 | B4 | 1.125 | 1.632 | 1.167 | 1.253 | 1.191 | 1.123 |
| 0.5 | B1 | 0.816 | 1.273 | 1.318 | 1.313 | 1.317 | 1.293 |
| 0.5 | B2 | 0.838 | 1.618 | 1.166 | 1.248 | 1.188 | 1.145 |
| 0.5 | B3 | 0.868 | 1.393 | 0.969 | 1.070 | 0.990 | 0.952 |
| 0.5 | B4 | 1.125 | 1.631 | 1.160 | 1.237 | 1.184 | 1.158 |
| 1 | B1 | 0.816 | 0.551 | 0.565 | 0.563 | 0.565 | 0.559 |
| 1 | B2 | 0.838 | 2.257 | 1.496 | 1.616 | 1.534 | 1.467 |
| 1 | B3 | 0.868 | 1.528 | 1.117 | 1.224 | 1.135 | 1.070 |
| 1 | B4 | 1.125 | 1.656 | 1.186 | 1.288 | 1.211 | 1.191 |
| plant | B1 | 0.816 | 0.755 | 0.783 | 0.779 | 0.782 | 0.770 |
| plant | B2 | 0.838 | 1.801 | 1.290 | 1.384 | 1.294 | 1.269 |
| plant | B3 | 0.868 | 1.457 | 0.971 | 1.073 | 0.992 | 0.954 |
| plant | B4 | 1.125 | 1.626 | 1.153 | 1.238 | 1.177 | 1.129 |

**4. Shares and residuals of B4 and B3.** g0 is the baseline's g and gG the
S10 g; "change" is log10(gG/g0), computed here from the two values of the
file; s_G and gG/b are `readings.shares` (gG/b is `rhoG` there).

| case | g0 | gG | change (decade) | s_G | gG/b |
| --- | --- | --- | --- | --- | --- |
| E2 Fig. 13 B4, r_T 0 | 1.632 | 1.167 | -0.146 | 0.684 | 1.038 |
| E2 Fig. 13 B4, r_T 0.5 | 1.631 | 1.160 | -0.148 | 0.696 | 1.032 |
| E2 Fig. 13 B4, r_T 1 | 1.656 | 1.186 | -0.145 | 0.662 | 1.054 |
| E2 Fig. 13 B4, plant | 1.626 | 1.153 | -0.149 | 0.708 | 1.025 |
| Fig. 3a B4, r_T 0 | 1.700 | 1.276 | -0.125 | 0.541 | 1.052 |
| Fig. 3a B4, r_T 0.5 | 1.649 | 1.261 | -0.117 | 0.537 | 1.040 |
| Fig. 3a B4, r_T 1 | 1.662 | 1.263 | -0.119 | 0.540 | 1.042 |
| E2 Fig. 13 B3, r_T 0 | 1.489 | 1.066 | -0.145 | 0.840 | 1.228 |
| E2 Fig. 13 B3, r_T 0.5 | 1.393 | 0.969 | -0.158 | 1.096 | 1.116 |
| E2 Fig. 13 B3, r_T 1 | 1.528 | 1.117 | -0.136 | 0.739 | 1.287 |
| E2 Fig. 13 B3, plant | 1.457 | 0.971 | -0.176 | 1.079 | 1.118 |
| Fig. 3a fundamental m, r_T 0 | 2.016 | 1.414 | -0.154 | 0.506 | 1.038 |
| Fig. 3a fundamental m, r_T 0.5 | 2.341 | 1.541 | -0.182 | 0.492 | 1.131 |
| Fig. 3a fundamental m, r_T 1 | 2.653 | 1.670 | -0.201 | 0.475 | 1.226 |

The source ratios b are 1.1248 (E2 Fig. 13 B4), 0.8680 (B3), and 1.2126
(Fig. 3a B4). At B2 the residual gG/b is 1.028 (r_T 0), 1.391 (0.5), 1.785
(1), and 1.539 (plant; `readings.residuals.e2_fig13_B2`). For E1 Fig. 8 at
zero power, S10 gives g = 1.200 in B1 and 1.074 in B2 (S9 1.192 and 1.068;
baseline 1.865 and 1.675); B3 and B4 are not formed (no unambiguous point lies in B3 or B4; the
headline is the unambiguous view).

**5. S10 beside S9.** `readings.beside_S9` holds 26 headline readings: 21
differ by no more than 0.015 decade from S9 (largest 0.0149, E2 Fig. 13 B3
at r_T 0), 3 differ by more, and 2 (E1 Fig. 8 B3 and B4) are not formed. It
omits the period ratios at 3 to 7 MW (E1 Fig. 9, E2 Fig. 12;
`readings.headline.T_pk_ratio_3_to_7MW`), so the 32 comparisons of those
were computed here as log10 of S10's value in `r4a-summary/summary.json` over
S9's in `00runs/feedback/2026-12-01/p7-summary-M4096/summary.json` (same
key and same powers; not in `beside_S9`). Of the 32, 8 are above the floor,
all at r_T 0: +0.0274 (4.85 MW, three keys), +0.0275 (5 MW, two keys), and
+0.0278 (6.68 MW, three keys). The other 24 lie between -0.0030 and +0.0024
decade. Over both sets (58 readings), 45 are within the floor, 11 above it,
and 2 not formed. The 11, S10 minus S9 in decade:

| reading | S10 | S9 | difference (decade) |
| --- | --- | --- | --- |
| E2 Fig. 13 B1, r_T 0 | 2.736 | 2.585 | +0.0247 |
| E2 Fig. 13 B3, r_T 1 | 1.117 | 1.070 | +0.0187 |
| E2 Fig. 13 B4, r_T 0 | 1.167 | 1.123 | +0.0169 |
| E1 Fig. 9 and E2 Fig. 12 period ratios, r_T 0, 4.85 MW (3 keys; computed) | see above | see above | +0.0274 |
| the same, 5 MW (2 keys; computed) | see above | see above | +0.0275 |
| the same, 6.68 MW (3 keys; computed) | see above | see above | +0.0278 |

**6. Void readings.** The values are in `docs/VOID_NOISE.md`, "Level c at the
geometry-based importance (S10)".

**7. Outcome words from the rules fixed before any run** (S10 at M = 32):

1. The model part. S10's R0 word is "within the measurement's 3 sigma"
   (S10-F "consistent", S10-N "within the measurement's 3 sigma"), and s_G
   is 0.662 to 0.708 (at least 0.5) for E2 Fig. 13 B4 at every r_T and the
   plant: geometry-based importance explains the model part of B's factor.
2. Against S9. Not every headline reading is within the floor; the 11
   differences above are reported with their sign, and S10 and S9 differ by
   0.0247, 0.0187, and 0.0169 decade in the three gain and band readings and
   by +0.0274 to +0.0278 decade in the period ratios at r_T 0 (largest
   difference 0.0278). In the rule's wording, this is
   the spatial weighting that S9's equivalent residence cannot carry.
3. The whole factor. gG/b is 1.025 to 1.054 for E2 Fig. 13 B4 (all r_T and
   the plant) and 1.040 to 1.052 for Fig. 3a B4, so |log10(gG/b)| is at most
   0.023 against log10(1.10) = 0.041: explained within 10 % together with the
   documented measurement bias (the reports' own documentation of it).
   Outside this rule, gG/b is 1.116 to 1.287 for B3 and up to 1.226 for the
   Fig. 3a fundamental, and s_G is 0.475 to 0.506 there; those residuals are
   reported and are not explained within 10 %.
4. Not explained. Not triggered: the S10 loss differs from the measurement
   by a factor of 1.007, inside 15 %.
5. No reading is a validation. All S10 numbers are for deck c2 and the
   one-salt-speed approximation (6m).

### 18.8 Decision: the `v6` unit at m = 64

Original definition: the ladder holds `v6` at every mesh, 91 units per mesh,
311 units in all. Decision of the owner on 2026-12-02 ("v6 m64 only if
M=64"): `v6__235U__m64` leaves the plan, so `units_ladder` is 272 and
`n_units` 310 (config `sets.v6.deferred_m: [64]`). CR-G0 requires that unit
only when the mesh of record chosen by CR-G4 is 64, and the summary then
reports it as required. If 64 is chosen, V6 at 64 for S10, S10-F, and
S10-N is split by frequency in a script change before it runs. Only an exact
`--only v6__235U__m64` runs the unit; a glob or `--chunk` never selects it.
The decision changes no unit at the other meshes.

## 19. Attribution of the frequency-response mismatch (card TASK-20261202-01 G1)

Phase G1 (script `scripts/msre_feedback_attribution.py`, config
`configs/feedback/msre_attribution.yaml`, format
`msrnoise-msre-attribution/1`; commands and exit codes in `docs/reference/feedback_runs.md`,
"MSRE frequency-response attribution"). The script ranks the model terms of
sections 15 to 18 by how much of the mismatch with the sources each removes.
It reads the summaries of record of P5c, P6c, P5, P7, and R4a4 and the graphite
runs of phase G2; it runs no new transport. This section states the rule as
fixed before any attribution was computed (19.1 to 19.13) and the words the
outcome is read with (19.14). It carries no reading: the values are in the
records the script writes.

The rule was written knowing the published maxima of sections 15.5, 16.3.4,
17.8, and `docs/AT_POWER.md` 5.5; no per-item share, rank, tier, interaction,
or S10 value had been computed. The config checks every fixed value (pins,
floors, tolerances, thresholds, the G2 channel values) against the
script's constants, so a changed value exits 2.

### 19.1 Items (R-1)

Fuel 235U only. An item is one reading of one source at one power. The
class table is the config's `classes` block.

| class | measured items | code-to-code items |
| --- | --- | --- |
| Y1 B1 gain (band median) | `e2_fig13/gain/cabs` B1, 8 MW | `e1_fig08/gain/p{1,5,8}MW` B1; `e2_fig13/gain/theory` B1, 8 MW |
| Y2 `T_pk` at P >= 2 MW (R4 factor) | `e2_fig12/period/experimental` at the nine powers >= 2 MW | `e1_fig09/period/theory` and `e2_fig12/period/theoretical` at the same nine |
| Y3 dip ratio R/R_src at 8 MW (R3) | none | `e2_fig13/gain/theory` |

Secondary classes, never headline: B2 gain, phase in B1 to B4, `omega_pk`,
and the dip frequency (the same sources as Y1 for the band items). The
bands are those of `scripts/msre_feedback_compare.py` (B1 [1e-3, 2e-2),
B2 [2e-2, 0.15), B3 [0.15, 0.40], B4 (0.40, 10] rad/s). The unambiguous
view is ranked. The view with the ambiguous entries is computed beside it
and never ranked; an entry flagged ambiguous is never substituted
(section 15.4).

### 19.2 Distance (R-2)

For a factor reading g_i(X) (model over source) of configuration X,
d_i(X) = log10 g_i(X) (signed, in decades) and D_i(X) = |d_i(X)|. For a
phase, d_i is model minus source in degrees, wrapped into (-180, 180].

### 19.3 References (R-3)

R5 is P5c at r_T = 0.5 (M = 4096); RP is the plant of P6c (`p1`, `p2`,
M = 4096). Every term is read against each reference it has records for.

### 19.4 Terms and alternatives (R-4)

Each alternative is a one-at-a-time switch from the reference. The ranking
is of these alternatives, not of the physical effects in general.

| group | term | alternative | records | references |
| --- | --- | --- | --- | --- |
| A | lumped return | r_T = 0; r_T = 1 | P5c | R5 |
| A | plant return | the plant in place of r_T = 0.5 | P6c | R5 |
| A | circulating importance, calibrated | S9 | P7 | R5, RP |
| A | circulating importance, geometry | S10 | R4a4 | R5, RP |
| A | graphite coefficient | E3 graphite coefficient alone (N1) | G2 | R5, RP |
| A | at-power state | `a1` | P5 | R5, RP |
| A | decay heat | `d2`; `d1`, `d3a` to `d3c` reported, unranked | P5 | R5, RP |
| B | reactivity coefficients | S3 (E3 pair) | P5c | R5 |
| B | temperature nodes | S1; s7 | P5c; P6c | R5; RP |
| B | salt heat capacity | S2 | P5c | R5 |
| B | mixing pot | s6 at 0 s and 5 s | P6c | RP |
| B | plant capacities | s8 | P6c | RP |
| bound | graphite leverage | graphite channel off (N2) | G2 | R5, RP |

The leverage of r_T = 1 is that of an unconstrained parameter. Every S10
number is stated with its model: S10 bundles two groups, the 188-slice
geometry, the TM-728 path, and the fission-power detector, for deck c2 and
the one-salt-speed approximation (section 18). N2 is a bound and is never
ranked.

The graphite runs (G2) are the variants N1 (E1's salt coefficient, graphite
coefficient -4.0e-5 per F, E3 Table II) and N2 (E1's salt coefficient,
graphite 0.0), at the meshes 4096 and 2048, 25 units each (`sys` 1, `m1`
at 1, 5, and 8 MW at r_T = 0.5, `p1` at 1, 5, and 8 MW, `m2` and `p2` at
the nine powers >= 2 MW), ids `g1__...` (N1) and `g0__...` (N2). The summary
(`summary`) judges their validity: completeness against the plan, the pins,
the checks V2 to V5, V7, and V8 of P6c's unit checks, the overlap of a
farmed set, and the base comparison of `run --base`. The base units
reproduce P5c's `m1__235U__P8__rT0p5__N4096` and P6c's
`p1__235U__P8__N4096` with E1's channels through the same code.

### 19.5 Forming an item (R-5)

An alternative X forms item i when X has a unit at the item's power. Gain
and dip items are read from X's own entry. A `T_pk` item of an alternative
without a G2 unit at that power (the P5 sets, S1 to S3, s6 to s8, which
run at 1, 5, and 8 MW only) is formed at 5 and 8 MW only
(`r5_powers`), as d_i(X) = d_i(R) + delta_i with
delta_i = log10(T_X/T_R) from `model.period_min` of the pair of units of X
and R at that power on the same grid. At the other powers the cell reads
"not formed (no unit at P = ... MW)". Every unformed cell carries its reason.

### 19.6 Per-item quantities (R-6)

The signed change is delta_i = d_i(X) - d_i(R) (the phase difference
wrapped). The distance change is Delta_i = D_i(X) - D_i(R). The share
removed is s_i = (D_i(R) - D_i(X))/D_i(R), on |d| and never on the signed
d, formed only when D_i(R) exceeds the class floor; otherwise the cell reads
"reference within the floor".

### 19.7 Floors and tolerances (R-7)

Fixed before any attribution; edges inclusive throughout.

1. Reading floors F: 0.015 decade for gain, `T_pk`, and the dip ratio;
   0.01 decade for `omega_pk` and the dip frequency; 2 deg for phase
   (`docs/AT_POWER.md` 5.5).
2. Agreement: |d_i| <= log10(1.10) = 0.041393 decade ("agrees within
   10 %"), 5 deg for phase. P5c's 2u "consistent" flag is reported beside
   and never used alone.
3. Second-order bound: log10(1.12) = 0.049218 decade, the smallest
   documented factor between the authors' calculated curves and their
   measured points (b = 1.125, E2 Fig. 13 B4), below which a term cannot be
   resolved against these data.

### 19.8 Term summary (R-8)

Per class, reference, item set, and term, over the formed items: the median
share S_t, the median |delta| (lambda_t), the maximum |delta|, and the counts
closer (Delta_i < -F), farther (Delta_i > F), and within. Medians are taken
by sorting; an even count gives the mean of the two middle values. The
script uses Python lists and per-element `math`, never numpy array math,
for these readings.

### 19.9 Tier (R-9)

Per class and reference: "below the reading floor" if max |delta| <= F;
"second order" if lambda_t <= log10(1.12) and max |delta| <= 2 log10(1.12);
otherwise "first order". For the phase class, which has no second-order
bound in degrees, the script reads "below the reading floor" or "above the
reading floor" (an implementation reading of R-7, which gives no second-order
bound for phase).

### 19.10 Rank and words (R-10)

Only first-order terms of groups A and B that are marked `ranked` in the
term table are ranked, for the headline classes, measured and code-to-code items separately (both are
printed). The order is by S_t descending; terms within 0.05 of the largest
remaining share are ordered by lambda_t descending. The script applies this
as a greedy pass: the largest S_t leads, and among the terms within 0.05 of
it the largest lambda_t, then the config order. A first-order term with no
share (every reference item within the floor) is listed unranked with its
reason. The words, with edges inclusive:

| S_t | words |
| --- | --- |
| >= 0.5 | removes most of the mismatch |
| 0.2 <= S_t < 0.5 | removes part of the mismatch |
| -0.2 < S_t < 0.2 | leaves the mismatch |
| <= -0.2 | increases the mismatch |

The words are written for every ranked-eligible term with a share, in any
tier. A term is the leading term of a class when it ranks first on both
references where both are formed (the card's R-10); otherwise the word is
"leads on R5 only" or "leads on RP only".

### 19.11 Interactions (R-11)

For the pairs with a record of the joint configuration only:
I_i = d_i(X_ab) - d_i(X_a) - d_i(X_b) + d_i(R). The pairs are (plant, S9),
(plant, S10), (plant, state), (plant, decay heat), and (plant, graphite
coefficient) from R5, with the RP rows as the joint term, and (state, decay
heat) from `b1` on both references. The word is "additive within the floor"
if every |I_i| <= F, else "interacts", with the largest |I_i| and its item.
S9 or S10 with the state or decay heat is not computed: the library refuses
decay heat with a separate heat transport or on a per-cell system, and the
at-power state with a separate heat transport (`FeedbackModel.decay_heat`,
`at_power`; sections 5.8 and 5.9, `docs/AT_POWER.md` 1 and 4).

### 19.12 Combined models (R-12)

The residual d_i of S9 + plant (P7's `p1`, `p2`) and S10 + plant (R4a4's
`p1`, `p2`) per class and item: "agrees within 10 %" per 19.7 (5 deg for
phase), else "differs by a factor of X", X = 10^d_i to three digits.

### 19.13 Cross-kernel tolerance (R-13)

The records come from the workstation (SkylakeX), the c01 workers (Haswell),
and the c02 workers. The overlap rules of their runs bound continuous values
within 1e-7 relative, five orders below every floor, so the attribution makes
no kernel correction. `tolerance-spec` writes the G2 overlap rules: omega
relative 1e-15, continuous values relative 1e-7, flags and booleans equal,
manifests byte-equal.

### 19.14 Reading the outcome

Fixed with the rule, for the summary and the paper text.

1. Per headline class (Y1 to Y3), the leading term and its words (19.10) on
   measured and code-to-code items separately, and the tiers of every
   term (19.9).
2. The state and decay heat are written "second order" for a class only if
   the tier of `a1` and of `d2` is "second order" or "below the reading
   floor" on every formed item set and reference of that class. Any class
   where either is not is named. The card's sentence reads: "any class
   where either is first order is named, and G4 stops for the owner". The
   record's `stop_for_owner` is true when `a1` or `d2` is first order in
   any class. A phase `d2` above its reading floor is named and is not a
   stop, since the phase class has no first-order tier (19.9). Owner
   ruling, 2026-12-05 ("The card as written"): G4 stops on a first-order
   `a1` or `d2` in any class. The first implementation had this rule; the
   second restricted the stop to Y1 to Y3 after the development output.
   The owner's question of 2026-12-04 offered "Restore the card's" and
   "Keep the stricter rule" (the stricter rule being the first
   implementation's stop in any class, made after seeing the development
   output) and described the card's rule as "Y1-Y3 only". That
   description misstated the card, whose sentence (above) has no class
   limit. The owner answered "Restore the card's", which the question had
   framed as Y1 to Y3 only. On 2026-12-05 the question was put again with
   the card's actual text, offering "The card as written" and "Keep Y1-Y3
   only". The owner chose "The card as written" and declined "Keep Y1-Y3
   only". The script follows that ruling.
3. Calibrated against computed importance, per class, set, and reference:
   "the calibrated and the geometry-based importance give the same
   attribution" if the ranks of S9 and S10 are equal and
   |S_S9 - S_S10| <= 0.1; otherwise the two shares are given with their
   difference ("the shares differ"). When either S9 or S10 is unranked
   (on either side; in Y1 neither is first order), the item reads
   "not determined", whatever the difference. S9's rank is taken in the
   ranking without S10, and S10's in the ranking without S9 (`rank_without`: the same first-order
   entries, the excluded term left out, re-ranked by the R-10 rule);
   both are stored with the shares. Without an S10 summary the word is
   "S10 pending". Owner ruling, 2026-12-04 ("Rank each without the
   other"), before any reading of record: the first implementation ranked
   S9 and S10 in one ranking, which cannot read "same attribution"
   (the two terms occupy different places in it); the ruling replaced it, and the
   alternatives "Shares only" and "Keep as coded" were declined.
   Owner ruling, 2026-12-05, made after the results ("Reject: unranked !=
   same"; declined: "Accept, state as ruling"): the code first compared
   ranks with `==`, so two unranked terms read as equal ranks and four Y1
   words (code and measured, R5 and RP) read "same attribution". That
   reading was the earlier implementation's (G1 commit `9dc9cae6`), which
   the G1 and G3 reviews asked the documentation to state; it is not the
   card's rule, which says "if their ranks are equal". The rule above replaces it and the attribution
   was recomputed (19.17); the four Y1 words changed to "not determined"
   and nothing else did, apart from the script sha256 (19.17). The earlier
   record `g3-attribution-2/` is kept as history.
   Owner ruling, 2026-12-06, also after the results ("Ratify one-sided";
   declined: "Two-sided only"): the 2026-12-05 ruling covered a pair of
   two unranked terms. The code also reads "not determined" when only
   one of S9 and S10 is unranked; that one-sided branch was the
   implementer's reading of the 2026-12-05 ruling, not part of it, and
   the owner ratified it on 2026-12-06. Original rule (card): "the same
   attribution" if the ranks are equal and the shares differ by at most
   0.1, else the two shares with their difference; the card has no word
   for an unranked term. The record of record has no such row; only the unit
   fixtures exercise it.
4. The combined models (19.12) per class, and the residual list: every
   class or item where neither combined model agrees within 10 % (5 deg
   for phase).
5. The interactions (19.11) per pair, class, and item set.
6. No reading is called a validation. Code-to-code items (the E1 and E2
   theory curves) are comparisons with the authors' models; each measured
   item is one data set. The limits of sections 15.2 and 16.3.5 stand with
   every number; deck c2 and the one-salt-speed approximation stand with
   every S10 number. The record repeats these as `item6`, with R-13.
7. Expectations, recorded before any attribution and never a criterion
   (planner arithmetic from the published maxima), are stored in the config
   under `expectations` and copied to the record as `item7`: Y1 on R5, the
   plant share near 1 on the E1 Fig. 8 items and S9 within the floor on
   `e2_fig13/gain/cabs` B1; Y2 on R5, an S9 share of about 0.5, the plant
   about 0.2 to 0.3, and S9 + plant agreeing within 10 % at 4.85 to
   6.68 MW; Y3 on R5, S9 about 0.35 and the plant about -0.8; the state
   "below the reading floor" and decay heat "second order" in every class.

### 19.15 The record and its checks

`attribute` first checks the extraction glue (CA-G1): the values it reads
from P5c, P6c, and P7 equal P7's `readings.headline` and `readings.shares`
entries bit for bit, and the gain-band changes of `a1` and `d2` recomputed
from P5's readings equal P5's change rows within 1e-14 decade
(`GLUE_P5_TOL`). The command exits 1 if either fails. Every summary read
must carry `passed` and `of_record` true, and the pinned sha256 when the
config pins one, else the command exits 2. A `--g2-summary` with the
config pin null is read with no sha256 check, and the record is then not of
record. `attribution.json` holds no time, host, or path, so it is
byte-equal across hosts; the manifest follows it. The record reads
`of_record` false, with the reasons listed, when S10 or G2 is pending, when
the G2 summary is not pinned in the config (`summaries.g2.sha256`, null until
the G2 runs are of record), when the config's rule tables differ from the
shipped ones, or when the glue fails. The script holds the sha256 of the
canonical JSON (sorted keys, no spaces) of the config's `classes`,
`r5_powers`, `terms`, `interactions`, `not_computed`, and `combined`
tables, which carry the items (R-1), terms and alternatives (R-4),
interactions (R-11), and combined models (R-12), as read from YAML
(`RULE_TABLES_SHA256` 9cfe6974...). The record stores it as `rule_tables`
(`sha256`, `pinned`, `equal`). A config whose tables differ, for example an
edited item list or term table, still runs and exits 0, but its record reads
`of_record` false with the reason "the R-1, R-4, R-11 or R-12 tables of the
config differ from the pinned ones (rule_tables sha256)" in
`of_record_reasons`.

### 19.16 The graphite runs of record (phase G2)

Phase G2 runs the plan of 19.4: two graphite variants of the P5c and P6c
models, at 4096 and 2048 cells. N1 keeps E1's salt coefficient
(-8.712e-5 per K) and sets the graphite coefficient to E3's, -7.2e-5 per K;
N2 keeps the salt coefficient and sets the graphite coefficient to 0. Each
variant and mesh has 25 units: `sys` (1), `m1` at 1, 5, and 8 MW with
`r_T` = 0.5 (3), `p1` at 1, 5, and 8 MW (3), `m2` at `r_T` = 0.5 and the nine
powers of 2 MW and above (9), and `p2` at the same nine (9). The 100 units
carry the ids `g1__...` (N1) and `g0__...` (N2). Values below are from
`00runs/feedback/2026-12-05/` (`g2-summary/summary.json`,
`g2-run/OF_RECORD.json`); all run from a clean clone of master `8abdb39a`
(tree `142fd96d`), with the script and config of section 19.15
(`b86f524a...`, `14befb26...`) and P5c's and P6c's scripts unchanged
(`d128636a...`, `07af8b54...`).

The checks are P5c's, applied to the variants, plus the five of the phase.
The summary reads `passed` true and `of_record` true.

| Check | What it verifies | Value |
| --- | --- | --- |
| CR-N0 | 100 planned units, each with its manifest; chunk records and gathers | 100 of 100, none missing or unplanned |
| V1, V2 | pinned files; every system critical | no failures |
| V3 | `reactivity_coefficients` within 1e-6 of the variant's coefficients per channel | worst 7.58e-9 relative (salt, 2048 cells) and 5.19e-9 (graphite, N1, 2048 cells); N2's graphite coefficient is exactly 0; worst `rho_A` difference 2.94e-8 |
| V4 | kernel backward error at most 1e-10 | worst 4.44e-16 over 96 runs |
| V5 | M = 4096 against 2048 within a quarter of the consistency band, no ladder | 48 pairs, 1436 readings, worst ratio 0.0469 (bound 1) |
| V7 | record completeness | 100 of 100 planned, none unplanned |
| V8 | plant units, P5c's and P6c's thresholds | 48 plant units, no failures |
| CR-N3 | overlap under the spec: manifests byte-equal, omega within 1e-15 relative, continuous values within 1e-7 relative, flags equal | all 100 files of chunk 0 byte-equal |
| CR-N4 | base: the P5c and P6c units on the run's commit and kernel class, `result.npz` bit for bit | `m1__235U__P8__rT0p5__N4096` equals P5c's (`ef2af879`) on the workstation; `p1__235U__P8__N4096` equals P6c run 2's (`bbfbfc5e`) on a c01 worker |

Records, hashed (sha256, first eight digits):

1. The tolerance spec, written by `tolerance-spec` before the map:
   `g2-run-tolerance/tolerance.json`, `9bc4d0fa`.
2. The map `fb-g2-run-2026-12-05` (`map.json` `4dbe2981`): two chunks,
   Haswell asked and probed, environment `49819ede`, 25 processes of one
   thread each, one exclusive job per worker, no `--overlap-sites`. Chunk 0
   ran on necluster worker 1 (driver wall 103.7 s, job 108.6 s; chunk
   manifest `806af62e`), chunk 1 on worker 3 (92.1 s, 97.2 s; `0c59d463`).
3. The plain gather `8698bf0d`: complete and consistent, no leaks in any
   fetched attempt.
4. The overlap: chunk 0 repeated on the workstation with
   `OPENBLAS_CORETYPE=Haswell` forced and the `numpy_simd` variable of
   NRH 55 (12 processes, driver wall 164.0 s; chunk manifest `4383a766`).
   Its gather `3a3d7ab4` reads complete and consistent, no leaks, `overlap`
   true, `of_record` true.
5. The base checks (CR-N4): the workstation run `g2-base-owl-m1`
   (SkylakeX, 90.95 s; `base-compare.json` `0cc931e4`), and one c01 gateway
   job `20261205T061808Z-f57a54b9` on necluster worker 4 (Haswell asked and
   probed, 80.0 s; `base-compare.json` `907c8a79`).
6. The summary of record `g2-summary/summary.json`, sha256
   `3e660317b1417b5124f7f87e4c12169cea082dee79d0bd81d692e74c4ca61d22`
   (workstation, 1.64 s). The merged unit records with the chunk manifests
   are in `g2-run/` (`OF_RECORD.json` `81d50725`).

The G2 summary is not pinned in `configs/feedback/msre_attribution.yaml`
at this phase; the attribution run (phase G3) sets `summaries.g2.sha256` to
the sha256 of item 6, and until then the attribution record reads
`of_record` false (19.15).

### 19.17 The attribution of record (phase G3)

The attribution is computed from the six pinned summaries of P5, P5c, P6c, P7,
R4a4 (S10), and G2, with no transport and no new kernel run. The record of
record is `00runs/feedback/2026-12-05/g3-attribution-3/` (fix commit
`a38443b1`): `attribution.json`, sha256
`1ecfb31b54fd092e46927f9be3b92103d78acdf9ade49ab32539b99601fac9ec`, and
`manifest.json`, sha256
`12654fdf300fd8ea1bd773684e97ed10bd10407e28345417367ea8648121b888`. It
follows the owner's ruling of 2026-12-05, made after the results, on outcome
item 3 (19.14): the four Y1 words changed from "same attribution" to "not
determined", and no other value or word changed
(`diff-vs-attribution-2.json`, which also lists the new `script_sha256`).
The record `g3-attribution-2/` (`attribution.json` sha256
`0d6a8f3de2cc3b2e31d43be4511e145ddc5ffc862923b1bc98c50b8e17b005d7`, script
`b86f524a`) read those four words "same attribution" and is kept as history;
the c01 repeat, glue check, and record tree of `-3` are given below. The
record `-3` reads `passed` true and `of_record` true, with no `of_record_reasons`, no
pending summary (`pending`: `g2` false, `s10` false), and the rule tables
equal to their pin
(`9cfe69740dbff7f1937155cb449c99414277fce03c1b43ff609328d58431c217`). The
script is `876374a4...` (sha256
`876374a491764244fde7f5188e0a2740ad1e7769732372a80a3b0673a52fc7f8`) and the
config `configs/feedback/msre_attribution.yaml` is `821abbf8...`
(`821abbf84b5d029b54ae48334e9663ca105a116db0c55587e9b68cb48c479415`), with
`summaries.g2` pinned to the G2 summary of section 19.16 (sha256
`3e660317b1417b5124f7f87e4c12169cea082dee79d0bd81d692e74c4ca61d22`).

Checks of `-3`. The extraction glue (19.15), stored in the record, compares
104 values bitwise with no mismatch and 98 P5 change rows with a worst
absolute difference of 0.0 (tolerance 1e-14 decade). The c01 repeat is
`00runs/feedback/2026-12-05/g3-attribution-3-c01/`, gateway job
`20261205T201850Z-ae51c115` on necluster worker 1 (Haswell, env `49819ede`);
its manifest has `attribution_sha256` `1ecfb31b...`, equal to owl's.
CR-A2 as preregistered read "byte-equal records on owl and c01". The
orchestrator changed it, without asking, to a comparison of the two
manifests' `attribution.json` digests, because the gateway re-indents JSON
files on return and fetched bytes cannot be equal. The owner ratified the
change on 2026-12-05, after the results ("Ratify both, state them"). The
record's own commit, `adf7ccd8`, was made in a throwaway clone and is not in
the repository; its tree, `d7da6719`, equals the tree of `a38443b1`. (The
record `-2` was made at 428b647b, tree 5c3ad746, equal to that of
`cbf3b1a5`.) The
first record `g3-attribution/` differs from `g3-attribution-2/` only in the
config sha256 and the G2 path field. Against the record of record it also
differs in the four Y1 item-3 words and the script sha256 (7 leaves in
all). It is superseded.

CR-A1, R4a4 part: not applicable. Paper B prints no S10 value, since S10 is
reserved for paper G (owner, 2026-12-02, "Freeze B at S9, S10 to G"), so no
S10 comparison with B exists. The S9 part holds: paper B's measured table
equals the B3 and B4 E2 Fig. 13 CABS values of P5c, P6c, and P7 in all 16
printed cells.

The tables below are the readings of R-8 to R-10 for every class, reference
(R5 from P5c, RP from P6c), and item set (`code`: comparisons with the
authors' models; `measured`). Delta units are decades for every class but
`phase`, which is in degrees. S_t is the median share, lambda_t the median
|delta|, "closer / farther / within" the counts of 19.8. Words are given only
for ranked-eligible terms with a share; "-" in Words means neither. Rank is
the R-10 order, kept for Y1 to Y3. A word on a term below first order
(second order or below the reading floor) is the word of its share alone, not
an R-10 reading, since R-10 ranks first-order terms only. The values below are the record's
`views.unambiguous`; `views.with_ambiguous` is stored beside it and never
ranked.

#### Readings of R-8 to R-10

**Y1, reference R5, code items** (4 formed of 4; units decades)

| Term | S_t | lambda_t | max abs delta | closer / farther / within | Tier | Words | Rank |
| --- | --- | --- | --- | --- | --- | --- | --- |
| N1 | 0.0475 | 0.0167 | 0.0167 | 4 / 0 / 0 | second order | leaves the mismatch | - |
| N2 | -0.725 | 0.263 | 0.264 | 0 / 4 / 0 | first order | - | - |
| S10 | -0.0544 | 0.0196 | 0.0244 | 0 / 4 / 0 | second order | leaves the mismatch | - |
| S2 | -0.776 | 0.274 | 0.283 | 0 / 4 / 0 | first order | increases the mismatch | 4 |
| S3 | -0.051 | 0.0181 | 0.0211 | 0 / 4 / 0 | second order | leaves the mismatch | - |
| S9 | -0.00624 | 0.00238 | 0.00798 | 0 / 0 / 4 | below the reading floor | leaves the mismatch | - |
| a1 | 0.00554 | 0.00208 | 0.00256 | 0 / 0 / 4 | below the reading floor | leaves the mismatch | - |
| d1 | -0.041 | 0.0145 | 0.0155 | 0 / 1 / 3 | second order | - | - |
| d2 | -0.0676 | 0.0238 | 0.0248 | 0 / 4 / 0 | second order | leaves the mismatch | - |
| d3a | -0.0394 | 0.014 | 0.0166 | 0 / 1 / 3 | second order | - | - |
| d3b | -4.72e-05 | 1.77e-05 | 4.3e-05 | 0 / 0 / 4 | below the reading floor | - | - |
| d3c | -0.0337 | 0.012 | 0.0142 | 0 / 0 / 4 | below the reading floor | - | - |
| nodes1 | 0.215 | 0.076 | 0.0787 | 4 / 0 / 0 | first order | removes part of the mismatch | 3 |
| plant | 0.926 | 0.39 | 0.395 | 4 / 0 / 0 | first order | removes most of the mismatch | 1 |
| rT0 | -0.909 | 0.32 | 0.321 | 0 / 4 / 0 | first order | increases the mismatch | 5 |
| rT1 | 0.52 | 0.526 | 0.537 | 4 / 0 / 0 | first order | removes most of the mismatch | 2 |

**Y1, reference R5, measured items** (1 formed of 1; units decades)

| Term | S_t | lambda_t | max abs delta | closer / farther / within | Tier | Words | Rank |
| --- | --- | --- | --- | --- | --- | --- | --- |
| N1 | 0.0724 | 0.00759 | 0.00759 | 0 / 0 / 1 | below the reading floor | leaves the mismatch | - |
| N2 | -1.19 | 0.125 | 0.125 | 0 / 1 / 0 | first order | - | - |
| S10 | -0.143 | 0.015 | 0.015 | 0 / 0 / 1 | below the reading floor | leaves the mismatch | - |
| S2 | -2.99 | 0.313 | 0.313 | 0 / 1 / 0 | first order | increases the mismatch | 5 |
| S3 | -0.466 | 0.0489 | 0.0489 | 0 / 1 / 0 | second order | increases the mismatch | - |
| S9 | -0.0629 | 0.00659 | 0.00659 | 0 / 0 / 1 | below the reading floor | leaves the mismatch | - |
| a1 | 0.0249 | 0.00261 | 0.00261 | 0 / 0 / 1 | below the reading floor | leaves the mismatch | - |
| d1 | -0.184 | 0.0193 | 0.0193 | 0 / 1 / 0 | second order | - | - |
| d2 | -0.246 | 0.0258 | 0.0258 | 0 / 1 / 0 | second order | increases the mismatch | - |
| d3a | -0.277 | 0.029 | 0.029 | 0 / 1 / 0 | second order | - | - |
| d3b | -0.00222 | 0.000232 | 0.000232 | 0 / 0 / 1 | below the reading floor | - | - |
| d3c | -0.235 | 0.0247 | 0.0247 | 0 / 1 / 0 | second order | - | - |
| nodes1 | 0.83 | 0.087 | 0.087 | 1 / 0 / 0 | first order | removes most of the mismatch | 1 |
| plant | -0.167 | 0.227 | 0.227 | 0 / 1 / 0 | first order | leaves the mismatch | 2 |
| rT0 | -2.91 | 0.305 | 0.305 | 0 / 1 / 0 | first order | increases the mismatch | 4 |
| rT1 | -1.47 | 0.364 | 0.364 | 0 / 1 / 0 | first order | increases the mismatch | 3 |

**Y1, reference RP, code items** (4 formed of 4; units decades)

| Term | S_t | lambda_t | max abs delta | closer / farther / within | Tier | Words | Rank |
| --- | --- | --- | --- | --- | --- | --- | --- |
| N1 | -0.553 | 0.0144 | 0.0151 | 0 / 1 / 3 | second order | increases the mismatch | - |
| N2 | -4.88 | 0.192 | 0.199 | 0 / 4 / 0 | first order | - | - |
| S10 | 0.119 | 0.0067 | 0.00935 | 0 / 0 / 4 | below the reading floor | leaves the mismatch | - |
| S9 | 0.0241 | 0.00214 | 0.0058 | 0 / 0 / 4 | below the reading floor | leaves the mismatch | - |
| a1 | -0.0266 | 0.00103 | 0.00128 | 0 / 0 / 4 | below the reading floor | leaves the mismatch | - |
| d1 | 0.423 | 0.0134 | 0.0144 | 0 / 0 / 4 | below the reading floor | - | - |
| d2 | 0.804 | 0.0227 | 0.0232 | 3 / 1 / 0 | second order | removes most of the mismatch | - |
| d3a | 0.267 | 0.00996 | 0.0137 | 0 / 0 / 4 | below the reading floor | - | - |
| d3b | 4.48e-05 | 3.96e-06 | 1.4e-05 | 0 / 0 / 4 | below the reading floor | - | - |
| d3c | 0.226 | 0.00846 | 0.0117 | 0 / 0 / 4 | below the reading floor | - | - |
| mix0 | -0.000384 | 1.48e-05 | 2.67e-05 | 0 / 0 / 4 | below the reading floor | leaves the mismatch | - |
| mix5 | 0.00201 | 7.67e-05 | 0.000136 | 0 / 0 / 4 | below the reading floor | leaves the mismatch | - |
| nodes1 | -0.134 | 0.00243 | 0.00505 | 0 / 0 / 4 | below the reading floor | leaves the mismatch | - |
| s8 | 0.657 | 0.0182 | 0.0209 | 3 / 0 / 1 | second order | removes most of the mismatch | - |

**Y1, reference RP, measured items** (1 formed of 1; units decades)

| Term | S_t | lambda_t | max abs delta | closer / farther / within | Tier | Words | Rank |
| --- | --- | --- | --- | --- | --- | --- | --- |
| N1 | -0.0787 | 0.00962 | 0.00962 | 0 / 0 / 1 | below the reading floor | leaves the mismatch | - |
| N2 | 0.955 | 0.128 | 0.128 | 1 / 0 / 0 | first order | - | - |
| S10 | 0.132 | 0.0162 | 0.0162 | 1 / 0 / 0 | second order | leaves the mismatch | - |
| S9 | 0.0712 | 0.00871 | 0.00871 | 0 / 0 / 1 | below the reading floor | leaves the mismatch | - |
| a1 | -0.0103 | 0.00125 | 0.00125 | 0 / 0 / 1 | below the reading floor | leaves the mismatch | - |
| d1 | 0.14 | 0.0172 | 0.0172 | 1 / 0 / 0 | second order | - | - |
| d2 | 0.202 | 0.0247 | 0.0247 | 1 / 0 / 0 | second order | removes part of the mismatch | - |
| d3a | 0.203 | 0.0248 | 0.0248 | 1 / 0 / 0 | second order | - | - |
| d3b | 0.000579 | 7.08e-05 | 7.08e-05 | 0 / 0 / 1 | below the reading floor | - | - |
| d3c | 0.173 | 0.0212 | 0.0212 | 1 / 0 / 0 | second order | - | - |
| mix0 | -0.000474 | 5.8e-05 | 5.8e-05 | 0 / 0 / 1 | below the reading floor | leaves the mismatch | - |
| mix5 | 0.00226 | 0.000277 | 0.000277 | 0 / 0 / 1 | below the reading floor | leaves the mismatch | - |
| nodes1 | -0.0247 | 0.00302 | 0.00302 | 0 / 0 / 1 | below the reading floor | leaves the mismatch | - |
| s8 | 0.119 | 0.0146 | 0.0146 | 0 / 0 / 1 | below the reading floor | leaves the mismatch | - |

**Y2, reference R5, code items** (13 formed of 18; units decades)

| Term | S_t | lambda_t | max abs delta | closer / farther / within | Tier | Words | Rank |
| --- | --- | --- | --- | --- | --- | --- | --- |
| N1 | -0.00534 | 0.00115 | 0.00289 | 0 / 0 / 13 | below the reading floor | leaves the mismatch | - |
| N2 | 0.0553 | 0.0122 | 0.024 | 2 / 0 / 11 | second order | - | - |
| S10 | 0.542 | 0.134 | 0.266 | 13 / 0 / 0 | first order | removes most of the mismatch | 3 |
| S2 | 0.941 | 0.245 | 0.245 | 3 / 0 / 0 | first order | removes most of the mismatch | 1 |
| S3 | 0.15 | 0.0388 | 0.0388 | 3 / 0 / 0 | second order | leaves the mismatch | - |
| S9 | 0.56 | 0.136 | 0.257 | 13 / 0 / 0 | first order | removes most of the mismatch | 2 |
| a1 | -0.00301 | 0.00078 | 0.000887 | 0 / 0 / 3 | below the reading floor | leaves the mismatch | - |
| d1 | 0.0531 | 0.0138 | 0.0138 | 0 / 0 / 3 | below the reading floor | - | - |
| d2 | 0.0581 | 0.0151 | 0.0151 | 2 / 0 / 1 | second order | leaves the mismatch | - |
| d3a | 0.0698 | 0.0181 | 0.0181 | 2 / 0 / 1 | second order | - | - |
| d3b | 0.00364 | 0.000942 | 0.000942 | 0 / 0 / 3 | below the reading floor | - | - |
| d3c | 0.0591 | 0.0153 | 0.0153 | 2 / 0 / 1 | second order | - | - |
| nodes1 | -0.381 | 0.0992 | 0.0992 | 0 / 2 / 0 | first order | increases the mismatch | 6 |
| plant | 0.264 | 0.0683 | 0.101 | 13 / 0 / 0 | first order | removes part of the mismatch | 4 |
| rT0 | -0.201 | 0.566 | 0.574 | 3 / 10 / 0 | first order | increases the mismatch | 5 |
| rT1 | 0.127 | 0.0249 | 0.0382 | 10 / 2 / 1 | second order | leaves the mismatch | - |

**Y2, reference R5, measured items** (3 formed of 9; units decades)

| Term | S_t | lambda_t | max abs delta | closer / farther / within | Tier | Words | Rank |
| --- | --- | --- | --- | --- | --- | --- | --- |
| N1 | -0.00492 | 0.00113 | 0.00143 | 0 / 0 / 3 | below the reading floor | leaves the mismatch | - |
| N2 | 0.0381 | 0.00975 | 0.0122 | 0 / 0 / 3 | below the reading floor | - | - |
| S10 | 0.535 | 0.137 | 0.245 | 3 / 0 / 0 | first order | removes most of the mismatch | 2 |
| S2 | not formed | - | - | - | - | - | - |
| S3 | not formed | - | - | - | - | - | - |
| S9 | 0.542 | 0.139 | 0.24 | 3 / 0 / 0 | first order | removes most of the mismatch | 1 |
| a1 | not formed | - | - | - | - | - | - |
| d1 | not formed | - | - | - | - | - | - |
| d2 | not formed | - | - | - | - | - | - |
| d3a | not formed | - | - | - | - | - | - |
| d3b | not formed | - | - | - | - | - | - |
| d3c | not formed | - | - | - | - | - | - |
| nodes1 | not formed | - | - | - | - | - | - |
| plant | 0.277 | 0.0709 | 0.101 | 3 / 0 / 0 | first order | removes part of the mismatch | 3 |
| rT0 | -0.241 | 0.57 | 0.574 | 1 / 2 / 0 | first order | increases the mismatch | 4 |
| rT1 | 0.13 | 0.028 | 0.0382 | 3 / 0 / 0 | second order | leaves the mismatch | - |

**Y2, reference RP, code items** (13 formed of 18; units decades)

| Term | S_t | lambda_t | max abs delta | closer / farther / within | Tier | Words | Rank |
| --- | --- | --- | --- | --- | --- | --- | --- |
| N1 | -0.0126 | 0.00233 | 0.00358 | 0 / 0 / 13 | below the reading floor | leaves the mismatch | - |
| N2 | 0.154 | 0.0284 | 0.0445 | 13 / 0 / 0 | second order | - | - |
| S10 | 0.883 | 0.145 | 0.17 | 13 / 0 / 0 | first order | removes most of the mismatch | 1 |
| S9 | 0.867 | 0.141 | 0.167 | 13 / 0 / 0 | first order | removes most of the mismatch | 2 |
| a1 | -0.0021 | 0.000401 | 0.000453 | 0 / 0 / 3 | below the reading floor | leaves the mismatch | - |
| d1 | 0.0921 | 0.0176 | 0.0176 | 2 / 0 / 1 | second order | - | - |
| d2 | 0.103 | 0.0197 | 0.0197 | 2 / 0 / 1 | second order | leaves the mismatch | - |
| d3a | 0.125 | 0.0241 | 0.0241 | 3 / 0 / 0 | second order | - | - |
| d3b | 0.00493 | 0.00094 | 0.00099 | 0 / 0 / 3 | below the reading floor | - | - |
| d3c | 0.106 | 0.0204 | 0.0204 | 2 / 0 / 1 | second order | - | - |
| mix0 | -0.0097 | 0.00185 | 0.00225 | 0 / 0 / 3 | below the reading floor | leaves the mismatch | - |
| mix5 | 0.0415 | 0.00791 | 0.00791 | 0 / 0 / 3 | below the reading floor | leaves the mismatch | - |
| nodes1 | -0.388 | 0.0739 | 0.133 | 0 / 3 / 0 | first order | increases the mismatch | 3 |
| s8 | 0.0393 | 0.00758 | 0.00758 | 0 / 0 / 3 | below the reading floor | leaves the mismatch | - |

**Y2, reference RP, measured items** (3 formed of 9; units decades)

| Term | S_t | lambda_t | max abs delta | closer / farther / within | Tier | Words | Rank |
| --- | --- | --- | --- | --- | --- | --- | --- |
| N1 | -0.013 | 0.00241 | 0.00337 | 0 / 0 / 3 | below the reading floor | leaves the mismatch | - |
| N2 | 0.157 | 0.029 | 0.0426 | 3 / 0 / 0 | second order | - | - |
| S10 | 0.874 | 0.148 | 0.17 | 3 / 0 / 0 | first order | removes most of the mismatch | 1 |
| S9 | 0.874 | 0.148 | 0.167 | 3 / 0 / 0 | first order | removes most of the mismatch | 2 |
| a1 | not formed | - | - | - | - | - | - |
| d1 | not formed | - | - | - | - | - | - |
| d2 | not formed | - | - | - | - | - | - |
| d3a | not formed | - | - | - | - | - | - |
| d3b | not formed | - | - | - | - | - | - |
| d3c | not formed | - | - | - | - | - | - |
| mix0 | not formed | - | - | - | - | - | - |
| mix5 | not formed | - | - | - | - | - | - |
| nodes1 | not formed | - | - | - | - | - | - |
| s8 | not formed | - | - | - | - | - | - |

**Y3, reference R5, code items** (1 formed of 1; units decades)

| Term | S_t | lambda_t | max abs delta | closer / farther / within | Tier | Words | Rank |
| --- | --- | --- | --- | --- | --- | --- | --- |
| N1 | -0.00151 | 0.000297 | 0.000297 | 0 / 0 / 1 | below the reading floor | leaves the mismatch | - |
| N2 | 0.0229 | 0.00449 | 0.00449 | 0 / 0 / 1 | below the reading floor | - | - |
| S10 | 0.474 | 0.093 | 0.093 | 1 / 0 / 0 | first order | removes part of the mismatch | 2 |
| S2 | 0.739 | 0.145 | 0.145 | 1 / 0 / 0 | first order | removes most of the mismatch | 1 |
| S3 | 0.175 | 0.0343 | 0.0343 | 1 / 0 / 0 | second order | leaves the mismatch | - |
| S9 | 0.359 | 0.0704 | 0.0704 | 1 / 0 / 0 | first order | removes part of the mismatch | 3 |
| a1 | -0.00655 | 0.00128 | 0.00128 | 0 / 0 / 1 | below the reading floor | leaves the mismatch | - |
| d1 | 0.0614 | 0.012 | 0.012 | 0 / 0 / 1 | below the reading floor | - | - |
| d2 | 0.0443 | 0.00868 | 0.00868 | 0 / 0 / 1 | below the reading floor | leaves the mismatch | - |
| d3a | 0.0723 | 0.0142 | 0.0142 | 0 / 0 / 1 | below the reading floor | - | - |
| d3b | 0.00432 | 0.000846 | 0.000846 | 0 / 0 / 1 | below the reading floor | - | - |
| d3c | 0.0618 | 0.0121 | 0.0121 | 0 / 0 / 1 | below the reading floor | - | - |
| nodes1 | 0.268 | 0.34 | 0.34 | 1 / 0 / 0 | first order | removes part of the mismatch | 4 |
| plant | -0.809 | 0.159 | 0.159 | 0 / 1 / 0 | first order | increases the mismatch | 5 |
| rT0 | not formed | - | - | - | - | - | - |
| rT1 | -4.96 | 0.972 | 0.972 | 0 / 1 / 0 | first order | increases the mismatch | 6 |

**Y3, reference RP, code items** (1 formed of 1; units decades)

| Term | S_t | lambda_t | max abs delta | closer / farther / within | Tier | Words | Rank |
| --- | --- | --- | --- | --- | --- | --- | --- |
| N1 | -0.000714 | 0.000253 | 0.000253 | 0 / 0 / 1 | below the reading floor | leaves the mismatch | - |
| N2 | 0.0122 | 0.00434 | 0.00434 | 0 / 0 / 1 | below the reading floor | - | - |
| S10 | 0.343 | 0.122 | 0.122 | 1 / 0 / 0 | first order | removes part of the mismatch | 3 |
| S9 | 0.266 | 0.0943 | 0.0943 | 1 / 0 / 0 | first order | removes part of the mismatch | 4 |
| a1 | -0.00169 | 0.000599 | 0.000599 | 0 / 0 / 1 | below the reading floor | leaves the mismatch | - |
| d1 | 0.0365 | 0.0129 | 0.0129 | 0 / 0 / 1 | below the reading floor | - | - |
| d2 | 0.0248 | 0.00878 | 0.00878 | 0 / 0 / 1 | below the reading floor | leaves the mismatch | - |
| d3a | 0.044 | 0.0156 | 0.0156 | 1 / 0 / 0 | second order | - | - |
| d3b | 0.00231 | 0.000818 | 0.000818 | 0 / 0 / 1 | below the reading floor | - | - |
| d3c | 0.0373 | 0.0132 | 0.0132 | 0 / 0 / 1 | below the reading floor | - | - |
| mix0 | -0.282 | 0.0999 | 0.0999 | 0 / 1 / 0 | first order | increases the mismatch | 5 |
| mix5 | 0.577 | 0.204 | 0.204 | 1 / 0 / 0 | first order | removes most of the mismatch | 2 |
| nodes1 | 0.568 | 0.508 | 0.508 | 1 / 0 / 0 | first order | removes most of the mismatch | 1 |
| s8 | 0.0861 | 0.0305 | 0.0305 | 1 / 0 / 0 | second order | leaves the mismatch | - |

**B2_gain, reference R5, code items** (4 formed of 4; units decades)

| Term | S_t | lambda_t | max abs delta | closer / farther / within | Tier | Words | Rank |
| --- | --- | --- | --- | --- | --- | --- | --- |
| N1 | 0.0763 | 0.00539 | 0.00682 | 0 / 0 / 4 | below the reading floor | leaves the mismatch | - |
| N2 | -0.596 | 0.0418 | 0.0627 | 1 / 3 / 0 | second order | - | - |
| S10 | -0.00108 | 0.00784 | 0.156 | 0 / 0 / 4 | first order | leaves the mismatch | - |
| S2 | -4.29 | 0.308 | 0.31 | 0 / 4 / 0 | first order | increases the mismatch | - |
| S3 | -0.76 | 0.053 | 0.0568 | 0 / 4 / 0 | first order | increases the mismatch | - |
| S9 | 0.0137 | 0.00658 | 0.157 | 0 / 0 / 4 | first order | leaves the mismatch | - |
| a1 | 0.0291 | 0.00207 | 0.00262 | 0 / 0 / 4 | below the reading floor | leaves the mismatch | - |
| d1 | -0.286 | 0.02 | 0.0213 | 0 / 3 / 1 | second order | - | - |
| d2 | -0.362 | 0.026 | 0.0262 | 0 / 3 / 1 | second order | increases the mismatch | - |
| d3a | -0.411 | 0.0296 | 0.0303 | 0 / 3 / 1 | second order | - | - |
| d3b | -0.00652 | 0.000449 | 0.000786 | 0 / 0 / 4 | below the reading floor | - | - |
| d3c | -0.35 | 0.0252 | 0.0257 | 0 / 3 / 1 | second order | - | - |
| nodes1 | 0.532 | 0.101 | 0.12 | 3 / 0 / 1 | first order | removes most of the mismatch | - |
| plant | -0.742 | 0.0446 | 0.177 | 0 / 3 / 1 | first order | increases the mismatch | - |
| rT0 | -1.7 | 0.115 | 0.17 | 1 / 3 / 0 | first order | increases the mismatch | - |
| rT1 | 0.581 | 0.0867 | 0.199 | 3 / 1 / 0 | first order | removes most of the mismatch | - |

**B2_gain, reference R5, measured items** (1 formed of 1; units decades)

| Term | S_t | lambda_t | max abs delta | closer / farther / within | Tier | Words | Rank |
| --- | --- | --- | --- | --- | --- | --- | --- |
| N1 | -0.00109 | 0.000227 | 0.000227 | 0 / 0 / 1 | below the reading floor | leaves the mismatch | - |
| N2 | 0.0252 | 0.00526 | 0.00526 | 0 / 0 / 1 | below the reading floor | - | - |
| S10 | 0.681 | 0.142 | 0.142 | 1 / 0 / 0 | first order | removes most of the mismatch | - |
| S2 | -0.463 | 0.0967 | 0.0967 | 0 / 1 / 0 | first order | increases the mismatch | - |
| S3 | -0.143 | 0.0298 | 0.0298 | 0 / 1 / 0 | second order | leaves the mismatch | - |
| S9 | 0.719 | 0.15 | 0.15 | 1 / 0 / 0 | first order | removes most of the mismatch | - |
| a1 | 0.00518 | 0.00108 | 0.00108 | 0 / 0 / 1 | below the reading floor | leaves the mismatch | - |
| d1 | -0.0612 | 0.0128 | 0.0128 | 0 / 0 / 1 | below the reading floor | - | - |
| d2 | -0.0652 | 0.0136 | 0.0136 | 0 / 0 / 1 | below the reading floor | leaves the mismatch | - |
| d3a | -0.0679 | 0.0142 | 0.0142 | 0 / 0 / 1 | below the reading floor | - | - |
| d3b | -0.00556 | 0.00116 | 0.00116 | 0 / 0 / 1 | below the reading floor | - | - |
| d3c | -0.058 | 0.0121 | 0.0121 | 0 / 0 / 1 | below the reading floor | - | - |
| nodes1 | 0.761 | 0.159 | 0.159 | 1 / 0 / 0 | first order | removes most of the mismatch | - |
| plant | -0.224 | 0.0467 | 0.0467 | 0 / 1 / 0 | second order | increases the mismatch | - |
| rT0 | 0.848 | 0.177 | 0.177 | 1 / 0 / 0 | first order | removes most of the mismatch | - |
| rT1 | -0.693 | 0.145 | 0.145 | 0 / 1 / 0 | first order | increases the mismatch | - |

**B2_gain, reference RP, code items** (4 formed of 4; units decades)

| Term | S_t | lambda_t | max abs delta | closer / farther / within | Tier | Words | Rank |
| --- | --- | --- | --- | --- | --- | --- | --- |
| N1 | 0.046 | 0.00482 | 0.00549 | 0 / 0 / 4 | below the reading floor | leaves the mismatch | - |
| N2 | -0.522 | 0.0547 | 0.0659 | 1 / 3 / 0 | first order | - | - |
| S10 | -0.342 | 0.0439 | 0.178 | 1 / 3 / 0 | first order | increases the mismatch | - |
| S9 | -0.282 | 0.0367 | 0.181 | 1 / 3 / 0 | first order | increases the mismatch | - |
| a1 | 0.00929 | 0.000969 | 0.00125 | 0 / 0 / 4 | below the reading floor | leaves the mismatch | - |
| d1 | -0.241 | 0.0243 | 0.0256 | 0 / 3 / 1 | second order | - | - |
| d2 | -0.288 | 0.0292 | 0.0309 | 0 / 3 / 1 | second order | increases the mismatch | - |
| d3a | -0.336 | 0.0339 | 0.0365 | 0 / 4 / 0 | second order | - | - |
| d3b | -0.00743 | 0.00084 | 0.00105 | 0 / 0 / 4 | below the reading floor | - | - |
| d3c | -0.285 | 0.0288 | 0.031 | 0 / 3 / 1 | second order | - | - |
| mix0 | -0.00157 | 0.000219 | 0.000594 | 0 / 0 / 4 | below the reading floor | leaves the mismatch | - |
| mix5 | 0.00985 | 0.00163 | 0.00315 | 0 / 0 / 4 | below the reading floor | leaves the mismatch | - |
| nodes1 | 0.76 | 0.0796 | 0.104 | 4 / 0 / 0 | first order | removes most of the mismatch | - |
| s8 | -0.096 | 0.0101 | 0.0127 | 0 / 0 / 4 | below the reading floor | leaves the mismatch | - |

**B2_gain, reference RP, measured items** (1 formed of 1; units decades)

| Term | S_t | lambda_t | max abs delta | closer / farther / within | Tier | Words | Rank |
| --- | --- | --- | --- | --- | --- | --- | --- |
| N1 | -0.00457 | 0.00117 | 0.00117 | 0 / 0 / 1 | below the reading floor | leaves the mismatch | - |
| N2 | 0.0281 | 0.00717 | 0.00717 | 0 / 0 / 1 | below the reading floor | - | - |
| S10 | 0.568 | 0.145 | 0.145 | 1 / 0 / 0 | first order | removes most of the mismatch | - |
| S9 | 0.595 | 0.152 | 0.152 | 1 / 0 / 0 | first order | removes most of the mismatch | - |
| a1 | 0.000362 | 9.24e-05 | 9.24e-05 | 0 / 0 / 1 | below the reading floor | leaves the mismatch | - |
| d1 | -0.0301 | 0.00771 | 0.00771 | 0 / 0 / 1 | below the reading floor | - | - |
| d2 | -0.034 | 0.00869 | 0.00869 | 0 / 0 / 1 | below the reading floor | leaves the mismatch | - |
| d3a | -0.0356 | 0.0091 | 0.0091 | 0 / 0 / 1 | below the reading floor | - | - |
| d3b | -0.00204 | 0.00052 | 0.00052 | 0 / 0 / 1 | below the reading floor | - | - |
| d3c | -0.0272 | 0.00695 | 0.00695 | 0 / 0 / 1 | below the reading floor | - | - |
| mix0 | -0.0199 | 0.00507 | 0.00507 | 0 / 0 / 1 | below the reading floor | leaves the mismatch | - |
| mix5 | 0.0612 | 0.0156 | 0.0156 | 1 / 0 / 0 | second order | leaves the mismatch | - |
| nodes1 | 0.652 | 0.167 | 0.167 | 1 / 0 / 0 | first order | removes most of the mismatch | - |
| s8 | 0.034 | 0.00868 | 0.00868 | 0 / 0 / 1 | below the reading floor | leaves the mismatch | - |

**dip_frequency, reference R5, code items** (1 formed of 4; units decades)

| Term | S_t | lambda_t | max abs delta | closer / farther / within | Tier | Words | Rank |
| --- | --- | --- | --- | --- | --- | --- | --- |
| N1 | - | 0 | 0 | 0 / 0 / 1 | below the reading floor | - | - |
| N2 | - | 0 | 0 | 0 / 0 / 1 | below the reading floor | - | - |
| S10 | - | 0 | 0 | 0 / 0 / 1 | below the reading floor | - | - |
| S2 | - | 0.00625 | 0.00625 | 0 / 0 / 1 | below the reading floor | - | - |
| S3 | - | 0 | 0 | 0 / 0 / 1 | below the reading floor | - | - |
| S9 | - | 0 | 0 | 0 / 0 / 1 | below the reading floor | - | - |
| a1 | - | 0 | 0 | 0 / 0 / 1 | below the reading floor | - | - |
| d1 | - | 0 | 0 | 0 / 0 / 1 | below the reading floor | - | - |
| d2 | - | 0 | 0 | 0 / 0 / 1 | below the reading floor | - | - |
| d3a | - | 0 | 0 | 0 / 0 / 1 | below the reading floor | - | - |
| d3b | - | 0 | 0 | 0 / 0 / 1 | below the reading floor | - | - |
| d3c | - | 0 | 0 | 0 / 0 / 1 | below the reading floor | - | - |
| nodes1 | - | 0.186 | 0.186 | 0 / 1 / 0 | first order | - | - |
| plant | - | 0.0126 | 0.0126 | 0 / 1 / 0 | second order | - | - |
| rT0 | not formed | - | - | - | - | - | - |
| rT1 | - | 0.0126 | 0.0126 | 0 / 1 / 0 | second order | - | - |

**dip_frequency, reference RP, code items** (1 formed of 4; units decades)

| Term | S_t | lambda_t | max abs delta | closer / farther / within | Tier | Words | Rank |
| --- | --- | --- | --- | --- | --- | --- | --- |
| N1 | 0 | 0 | 0 | 0 / 0 / 1 | below the reading floor | leaves the mismatch | - |
| N2 | 0 | 0 | 0 | 0 / 0 / 1 | below the reading floor | - | - |
| S10 | 0.3 | 0.00529 | 0.00529 | 0 / 0 / 1 | below the reading floor | removes part of the mismatch | - |
| S9 | 0.3 | 0.00529 | 0.00529 | 0 / 0 / 1 | below the reading floor | removes part of the mismatch | - |
| a1 | 0 | 0 | 0 | 0 / 0 / 1 | below the reading floor | leaves the mismatch | - |
| d1 | 0 | 0 | 0 | 0 / 0 / 1 | below the reading floor | - | - |
| d2 | 0 | 0 | 0 | 0 / 0 / 1 | below the reading floor | leaves the mismatch | - |
| d3a | 0 | 0 | 0 | 0 / 0 / 1 | below the reading floor | - | - |
| d3b | 0 | 0 | 0 | 0 / 0 / 1 | below the reading floor | - | - |
| d3c | 0 | 0 | 0 | 0 / 0 / 1 | below the reading floor | - | - |
| mix0 | 0 | 0 | 0 | 0 / 0 / 1 | below the reading floor | leaves the mismatch | - |
| mix5 | -1.2 | 0.0212 | 0.0212 | 0 / 1 / 0 | second order | increases the mismatch | - |
| nodes1 | -5.88 | 0.139 | 0.139 | 0 / 1 / 0 | first order | increases the mismatch | - |
| s8 | 0 | 0 | 0 | 0 / 0 / 1 | below the reading floor | leaves the mismatch | - |

**omega_pk, reference R5, code items** (1 formed of 4; units decades)

| Term | S_t | lambda_t | max abs delta | closer / farther / within | Tier | Words | Rank |
| --- | --- | --- | --- | --- | --- | --- | --- |
| N1 | -0.463 | 0.0126 | 0.0126 | 0 / 1 / 0 | second order | increases the mismatch | - |
| N2 | -11.8 | 0.376 | 0.376 | 0 / 1 / 0 | first order | - | - |
| S10 | -4.08 | 0.166 | 0.166 | 0 / 1 / 0 | first order | increases the mismatch | - |
| S2 | -4.8 | 0.185 | 0.185 | 0 / 1 / 0 | first order | increases the mismatch | - |
| S3 | 0.749 | 0.0204 | 0.0204 | 1 / 0 / 0 | second order | removes most of the mismatch | - |
| S9 | -3.64 | 0.154 | 0.154 | 0 / 1 / 0 | first order | increases the mismatch | - |
| a1 | -0.00938 | 0.000256 | 0.000256 | 0 / 0 / 1 | below the reading floor | leaves the mismatch | - |
| d1 | 0.462 | 0.0126 | 0.0126 | 1 / 0 / 0 | second order | - | - |
| d2 | 0.759 | 0.0207 | 0.0207 | 1 / 0 / 0 | second order | removes most of the mismatch | - |
| d3a | 0.836 | 0.0228 | 0.0228 | 1 / 0 / 0 | second order | - | - |
| d3b | -0.0176 | 0.000479 | 0.000479 | 0 / 0 / 1 | below the reading floor | - | - |
| d3c | 0.718 | 0.0196 | 0.0196 | 1 / 0 / 0 | second order | - | - |
| nodes1 | -1.87 | 0.0511 | 0.0511 | 0 / 1 / 0 | first order | increases the mismatch | - |
| plant | -3.66 | 0.0998 | 0.0998 | 0 / 1 / 0 | first order | increases the mismatch | - |
| rT0 | -7.77 | 0.266 | 0.266 | 0 / 1 / 0 | first order | increases the mismatch | - |
| rT1 | -6.87 | 0.187 | 0.187 | 0 / 1 / 0 | first order | increases the mismatch | - |

**omega_pk, reference RP, code items** (1 formed of 4; units decades)

| Term | S_t | lambda_t | max abs delta | closer / farther / within | Tier | Words | Rank |
| --- | --- | --- | --- | --- | --- | --- | --- |
| N1 | -0.032 | 0.00407 | 0.00407 | 0 / 0 / 1 | below the reading floor | leaves the mismatch | - |
| N2 | 0.416 | 0.0528 | 0.0528 | 1 / 0 / 0 | first order | - | - |
| S10 | 0.888 | 0.113 | 0.113 | 1 / 0 / 0 | first order | removes most of the mismatch | - |
| S9 | 0.866 | 0.11 | 0.11 | 1 / 0 / 0 | first order | removes most of the mismatch | - |
| a1 | -0.000373 | 4.74e-05 | 4.74e-05 | 0 / 0 / 1 | below the reading floor | leaves the mismatch | - |
| d1 | 0.08 | 0.0102 | 0.0102 | 1 / 0 / 0 | second order | - | - |
| d2 | 0.11 | 0.014 | 0.014 | 1 / 0 / 0 | second order | leaves the mismatch | - |
| d3a | 0.13 | 0.0165 | 0.0165 | 1 / 0 / 0 | second order | - | - |
| d3b | -0.000491 | 6.24e-05 | 6.24e-05 | 0 / 0 / 1 | below the reading floor | - | - |
| d3c | 0.111 | 0.0141 | 0.0141 | 1 / 0 / 0 | second order | - | - |
| mix0 | -0.00153 | 0.000195 | 0.000195 | 0 / 0 / 1 | below the reading floor | leaves the mismatch | - |
| mix5 | 0.00778 | 0.000989 | 0.000989 | 0 / 0 / 1 | below the reading floor | leaves the mismatch | - |
| nodes1 | 0.0829 | 0.0105 | 0.0105 | 1 / 0 / 0 | second order | leaves the mismatch | - |
| s8 | 0.0747 | 0.00949 | 0.00949 | 0 / 0 / 1 | below the reading floor | leaves the mismatch | - |

**phase, reference R5, code items** (13 formed of 16; units degrees)

| Term | S_t | lambda_t | max abs delta | closer / farther / within | Tier | Words | Rank |
| --- | --- | --- | --- | --- | --- | --- | --- |
| N1 | 0.00436 | 0.175 | 1.73 | 0 / 0 / 13 | below the reading floor | leaves the mismatch | - |
| N2 | -0.0535 | 2.7 | 24.2 | 2 / 4 / 7 | above the reading floor | - | - |
| S10 | -0.115 | 4.93 | 18.2 | 4 / 6 / 3 | above the reading floor | leaves the mismatch | - |
| S2 | -0.922 | 15 | 23.1 | 0 / 9 / 4 | above the reading floor | increases the mismatch | - |
| S3 | -0.23 | 3.46 | 5.18 | 3 / 7 / 3 | above the reading floor | increases the mismatch | - |
| S9 | 0.322 | 5.86 | 16.8 | 6 / 6 / 1 | above the reading floor | removes part of the mismatch | - |
| a1 | 0.00182 | 0.0684 | 0.171 | 0 / 0 / 13 | below the reading floor | leaves the mismatch | - |
| d1 | -0.0758 | 1.15 | 2.14 | 0 / 1 / 12 | above the reading floor | - | - |
| d2 | -0.104 | 1.15 | 2.14 | 1 / 1 / 11 | above the reading floor | leaves the mismatch | - |
| d3a | -0.0995 | 1.51 | 2.32 | 1 / 1 / 11 | above the reading floor | - | - |
| d3b | -0.00384 | 0.0785 | 0.179 | 0 / 0 / 13 | below the reading floor | - | - |
| d3c | -0.0849 | 1.28 | 1.98 | 0 / 0 / 13 | below the reading floor | - | - |
| nodes1 | -0.634 | 14.5 | 26.4 | 4 / 8 / 1 | above the reading floor | increases the mismatch | - |
| plant | -0.451 | 3.65 | 57.6 | 2 / 7 / 4 | above the reading floor | increases the mismatch | - |
| rT0 | -0.108 | 7.65 | 33.6 | 4 / 7 / 2 | above the reading floor | leaves the mismatch | - |
| rT1 | -0.853 | 14 | 73.2 | 1 / 10 / 2 | above the reading floor | increases the mismatch | - |

**phase, reference R5, measured items** (4 formed of 4; units degrees)

| Term | S_t | lambda_t | max abs delta | closer / farther / within | Tier | Words | Rank |
| --- | --- | --- | --- | --- | --- | --- | --- |
| N1 | 0.0104 | 0.388 | 1.15 | 0 / 0 / 4 | below the reading floor | leaves the mismatch | - |
| N2 | -0.166 | 4.22 | 17.9 | 0 / 2 / 2 | above the reading floor | - | - |
| S10 | -0.398 | 5.41 | 9.54 | 1 / 3 / 0 | above the reading floor | increases the mismatch | - |
| S2 | -0.0239 | 12 | 16.2 | 1 / 1 / 2 | above the reading floor | leaves the mismatch | - |
| S3 | 0.119 | 2.97 | 3.62 | 2 / 1 / 1 | above the reading floor | leaves the mismatch | - |
| S9 | -0.405 | 5.06 | 9.33 | 1 / 3 / 0 | above the reading floor | increases the mismatch | - |
| a1 | -0.00354 | 0.0837 | 0.195 | 0 / 0 / 4 | below the reading floor | leaves the mismatch | - |
| d1 | 0.0442 | 0.986 | 1.4 | 0 / 0 / 4 | below the reading floor | - | - |
| d2 | 0.0407 | 1.16 | 1.86 | 0 / 0 / 4 | below the reading floor | leaves the mismatch | - |
| d3a | 0.0487 | 1.2 | 2.1 | 0 / 1 / 3 | above the reading floor | - | - |
| d3b | 0.0056 | 0.0671 | 0.104 | 0 / 0 / 4 | below the reading floor | - | - |
| d3c | 0.0416 | 1.02 | 1.78 | 0 / 0 / 4 | below the reading floor | - | - |
| nodes1 | 0.257 | 4.73 | 6.89 | 2 / 1 / 1 | above the reading floor | removes part of the mismatch | - |
| plant | 0.618 | 6.72 | 38.7 | 3 / 0 / 1 | above the reading floor | removes most of the mismatch | - |
| rT0 | -0.547 | 10.9 | 33.3 | 0 / 4 / 0 | above the reading floor | increases the mismatch | - |
| rT1 | 0.401 | 22.8 | 48.6 | 2 / 1 / 1 | above the reading floor | removes part of the mismatch | - |

**phase, reference RP, code items** (13 formed of 16; units degrees)

| Term | S_t | lambda_t | max abs delta | closer / farther / within | Tier | Words | Rank |
| --- | --- | --- | --- | --- | --- | --- | --- |
| N1 | 0.0021 | 0.145 | 1.46 | 0 / 0 / 13 | below the reading floor | leaves the mismatch | - |
| N2 | -0.0257 | 1.71 | 23.8 | 2 / 4 / 7 | above the reading floor | - | - |
| S10 | 0.211 | 5.2 | 18 | 6 / 5 / 2 | above the reading floor | removes part of the mismatch | - |
| S9 | 0.359 | 5.03 | 17.8 | 6 / 5 / 2 | above the reading floor | removes part of the mismatch | - |
| a1 | 7.77e-05 | 0.00783 | 0.115 | 0 / 0 / 13 | below the reading floor | leaves the mismatch | - |
| d1 | -0.0487 | 1.13 | 1.89 | 0 / 0 / 13 | below the reading floor | - | - |
| d2 | -0.0652 | 1.04 | 2.5 | 1 / 0 / 12 | above the reading floor | leaves the mismatch | - |
| d3a | -0.0595 | 1.25 | 2.9 | 1 / 1 / 11 | above the reading floor | - | - |
| d3b | -0.00245 | 0.0663 | 0.123 | 0 / 0 / 13 | below the reading floor | - | - |
| d3c | -0.0508 | 1.07 | 2.45 | 1 / 0 / 12 | above the reading floor | - | - |
| mix0 | -0.011 | 0.5 | 6.27 | 3 / 0 / 10 | above the reading floor | leaves the mismatch | - |
| mix5 | 0.044 | 1.41 | 5.78 | 3 / 3 / 7 | above the reading floor | leaves the mismatch | - |
| nodes1 | -0.233 | 9.59 | 27.2 | 5 / 7 / 1 | above the reading floor | increases the mismatch | - |
| s8 | 0.0425 | 0.237 | 2.11 | 1 / 0 / 12 | above the reading floor | leaves the mismatch | - |

**phase, reference RP, measured items** (4 formed of 4; units degrees)

| Term | S_t | lambda_t | max abs delta | closer / farther / within | Tier | Words | Rank |
| --- | --- | --- | --- | --- | --- | --- | --- |
| N1 | -0.0024 | 0.305 | 0.767 | 0 / 0 / 4 | below the reading floor | leaves the mismatch | - |
| N2 | 0.0294 | 4.47 | 12 | 0 / 2 / 2 | above the reading floor | - | - |
| S10 | -0.0441 | 3.31 | 15.3 | 1 / 2 / 1 | above the reading floor | leaves the mismatch | - |
| S9 | -0.078 | 4.02 | 16.2 | 1 / 2 / 1 | above the reading floor | leaves the mismatch | - |
| a1 | -0.00177 | 0.0283 | 0.0542 | 0 / 0 / 4 | below the reading floor | leaves the mismatch | - |
| d1 | 0.0785 | 1.04 | 1.99 | 0 / 0 / 4 | below the reading floor | - | - |
| d2 | 0.0803 | 1.16 | 2.38 | 0 / 0 / 4 | above the reading floor | leaves the mismatch | - |
| d3a | 0.13 | 1.42 | 2.57 | 0 / 0 / 4 | above the reading floor | - | - |
| d3b | 0.00795 | 0.0868 | 0.113 | 0 / 0 / 4 | below the reading floor | - | - |
| d3c | 0.106 | 1.19 | 2.19 | 0 / 0 / 4 | above the reading floor | - | - |
| mix0 | 0.204 | 0.576 | 2.13 | 1 / 0 / 3 | above the reading floor | removes part of the mismatch | - |
| mix5 | -0.0274 | 0.856 | 2.62 | 1 / 0 / 3 | above the reading floor | leaves the mismatch | - |
| nodes1 | -0.452 | 5.67 | 10.5 | 1 / 2 / 1 | above the reading floor | increases the mismatch | - |
| s8 | -0.0503 | 0.293 | 0.924 | 0 / 0 / 4 | below the reading floor | leaves the mismatch | - |

#### Interactions (R-11)

Per pair, class, and item set: "additive" means every |I_i| is within the
floor, else "interacts"; the largest |I_i| is in decades (degrees for `phase`)
with its item. Pairs are from R5, except `a1+d2@RP`, which is from RP.

| Pair | Reference | Class | Set | Words | Largest abs I | Item |
| --- | --- | --- | --- | --- | --- | --- |
| plant+S9 | R5 | Y1 | measured | additive within the floor | 0.00211 | e2_fig13/gain/cabs@B1@P8 |
| plant+S9 | R5 | Y1 | code | additive within the floor | 0.00218 | e1_fig08/gain/p1MW@B1@P1 |
| plant+S9 | R5 | Y2 | measured | interacts | 0.0989 | e2_fig12/period/experimental@P2p46790636 |
| plant+S9 | R5 | Y2 | code | interacts | 0.127 | e2_fig12/period/theoretical@P2 |
| plant+S9 | R5 | Y3 | measured | not formed | - | - |
| plant+S9 | R5 | Y3 | code | interacts | 0.0239 | e2_fig13/gain/theory@P8 |
| plant+S9 | R5 | B2_gain | measured | additive within the floor | 0.00199 | e2_fig13/gain/cabs@B2@P8 |
| plant+S9 | R5 | B2_gain | code | interacts | 0.0391 | e1_fig08/gain/p8MW@B2@P8 |
| plant+S9 | R5 | phase | measured | interacts | 6.85 | e2_fig13/phase/cabs@B2@P8 |
| plant+S9 | R5 | phase | code | interacts | 4.8 | e2_fig13/phase/theory@B3@P8 |
| plant+S9 | R5 | omega_pk | measured | not formed | - | - |
| plant+S9 | R5 | omega_pk | code | interacts | 0.0439 | e1_fig08/gain/p1MW@P1 |
| plant+S9 | R5 | dip_frequency | measured | not formed | - | - |
| plant+S9 | R5 | dip_frequency | code | additive within the floor | 0.00529 | e2_fig13/gain/theory@P8 |
| plant+S10 | R5 | Y1 | measured | additive within the floor | 0.00121 | e2_fig13/gain/cabs@B1@P8 |
| plant+S10 | R5 | Y1 | code | interacts | 0.0171 | e1_fig08/gain/p8MW@B1@P8 |
| plant+S10 | R5 | Y2 | measured | interacts | 0.0998 | e2_fig12/period/experimental@P2p46790636 |
| plant+S10 | R5 | Y2 | code | interacts | 0.132 | e2_fig12/period/theoretical@P2 |
| plant+S10 | R5 | Y3 | measured | not formed | - | - |
| plant+S10 | R5 | Y3 | code | interacts | 0.0288 | e2_fig13/gain/theory@P8 |
| plant+S10 | R5 | B2_gain | measured | additive within the floor | 0.00288 | e2_fig13/gain/cabs@B2@P8 |
| plant+S10 | R5 | B2_gain | code | interacts | 0.0437 | e1_fig08/gain/p8MW@B2@P8 |
| plant+S10 | R5 | phase | measured | interacts | 5.71 | e2_fig13/phase/cabs@B2@P8 |
| plant+S10 | R5 | phase | code | interacts | 5.68 | e2_fig13/phase/theory@B3@P8 |
| plant+S10 | R5 | omega_pk | measured | not formed | - | - |
| plant+S10 | R5 | omega_pk | code | interacts | 0.0529 | e1_fig08/gain/p1MW@P1 |
| plant+S10 | R5 | dip_frequency | measured | not formed | - | - |
| plant+S10 | R5 | dip_frequency | code | additive within the floor | 0.00529 | e2_fig13/gain/theory@P8 |
| plant+a1 | R5 | Y1 | measured | additive within the floor | 0.00136 | e2_fig13/gain/cabs@B1@P8 |
| plant+a1 | R5 | Y1 | code | additive within the floor | 0.00128 | e2_fig13/gain/theory@B1@P8 |
| plant+a1 | R5 | Y2 | measured | not formed | - | - |
| plant+a1 | R5 | Y2 | code | additive within the floor | 0.000434 | e1_fig09/period/theory@P8 |
| plant+a1 | R5 | Y3 | measured | not formed | - | - |
| plant+a1 | R5 | Y3 | code | additive within the floor | 0.000685 | e2_fig13/gain/theory@P8 |
| plant+a1 | R5 | B2_gain | measured | additive within the floor | 0.00099 | e2_fig13/gain/cabs@B2@P8 |
| plant+a1 | R5 | B2_gain | code | additive within the floor | 0.00137 | e1_fig08/gain/p8MW@B2@P8 |
| plant+a1 | R5 | phase | measured | additive within the floor | 0.14 | e2_fig13/phase/cabs@B2@P8 |
| plant+a1 | R5 | phase | code | additive within the floor | 0.129 | e1_fig08/phase/p5MW@B3@P5 |
| plant+a1 | R5 | omega_pk | measured | not formed | - | - |
| plant+a1 | R5 | omega_pk | code | additive within the floor | 0.000208 | e1_fig08/gain/p1MW@P1 |
| plant+a1 | R5 | dip_frequency | measured | not formed | - | - |
| plant+a1 | R5 | dip_frequency | code | additive within the floor | 0 | e2_fig13/gain/theory@P8 |
| plant+d2 | R5 | Y1 | measured | additive within the floor | 0.00114 | e2_fig13/gain/cabs@B1@P8 |
| plant+d2 | R5 | Y1 | code | additive within the floor | 0.00187 | e1_fig08/gain/p8MW@B1@P8 |
| plant+d2 | R5 | Y2 | measured | not formed | - | - |
| plant+d2 | R5 | Y2 | code | additive within the floor | 0.00468 | e1_fig09/period/theory@P5 |
| plant+d2 | R5 | Y3 | measured | not formed | - | - |
| plant+d2 | R5 | Y3 | code | additive within the floor | 0.000103 | e2_fig13/gain/theory@P8 |
| plant+d2 | R5 | B2_gain | measured | additive within the floor | 0.00493 | e2_fig13/gain/cabs@B2@P8 |
| plant+d2 | R5 | B2_gain | code | additive within the floor | 0.00473 | e1_fig08/gain/p5MW@B2@P5 |
| plant+d2 | R5 | phase | measured | additive within the floor | 0.521 | e2_fig13/phase/cabs@B2@P8 |
| plant+d2 | R5 | phase | code | additive within the floor | 1.02 | e1_fig08/phase/p5MW@B3@P5 |
| plant+d2 | R5 | omega_pk | measured | not formed | - | - |
| plant+d2 | R5 | omega_pk | code | additive within the floor | 0.00669 | e1_fig08/gain/p1MW@P1 |
| plant+d2 | R5 | dip_frequency | measured | not formed | - | - |
| plant+d2 | R5 | dip_frequency | code | additive within the floor | 0 | e2_fig13/gain/theory@P8 |
| plant+N1 | R5 | Y1 | measured | additive within the floor | 0.00203 | e2_fig13/gain/cabs@B1@P8 |
| plant+N1 | R5 | Y1 | code | additive within the floor | 0.00348 | e1_fig08/gain/p5MW@B1@P5 |
| plant+N1 | R5 | Y2 | measured | additive within the floor | 0.00194 | e2_fig12/period/experimental@P2p46790636 |
| plant+N1 | R5 | Y2 | code | additive within the floor | 0.00194 | e2_fig12/period/theoretical@P2p46790636 |
| plant+N1 | R5 | Y3 | measured | not formed | - | - |
| plant+N1 | R5 | Y3 | code | additive within the floor | 4.36e-05 | e2_fig13/gain/theory@P8 |
| plant+N1 | R5 | B2_gain | measured | additive within the floor | 0.000939 | e2_fig13/gain/cabs@B2@P8 |
| plant+N1 | R5 | B2_gain | code | additive within the floor | 0.00132 | e1_fig08/gain/p8MW@B2@P8 |
| plant+N1 | R5 | phase | measured | additive within the floor | 0.385 | e2_fig13/phase/cabs@B1@P8 |
| plant+N1 | R5 | phase | code | additive within the floor | 0.264 | e1_fig08/phase/p1MW@B1@P1 |
| plant+N1 | R5 | omega_pk | measured | not formed | - | - |
| plant+N1 | R5 | omega_pk | code | additive within the floor | 0.00855 | e1_fig08/gain/p1MW@P1 |
| plant+N1 | R5 | dip_frequency | measured | not formed | - | - |
| plant+N1 | R5 | dip_frequency | code | additive within the floor | 0 | e2_fig13/gain/theory@P8 |
| a1+d2@R5 | R5 | Y1 | measured | additive within the floor | 0.000101 | e2_fig13/gain/cabs@B1@P8 |
| a1+d2@R5 | R5 | Y1 | code | additive within the floor | 0.000101 | e2_fig13/gain/theory@B1@P8 |
| a1+d2@R5 | R5 | Y2 | measured | not formed | - | - |
| a1+d2@R5 | R5 | Y2 | code | additive within the floor | 8.2e-06 | e1_fig09/period/theory@P8 |
| a1+d2@R5 | R5 | Y3 | measured | not formed | - | - |
| a1+d2@R5 | R5 | Y3 | code | additive within the floor | 7.74e-05 | e2_fig13/gain/theory@P8 |
| a1+d2@R5 | R5 | B2_gain | measured | additive within the floor | 9.97e-05 | e2_fig13/gain/cabs@B2@P8 |
| a1+d2@R5 | R5 | B2_gain | code | additive within the floor | 0.000114 | e2_fig13/gain/theory@B2@P8 |
| a1+d2@R5 | R5 | phase | measured | additive within the floor | 0.00787 | e2_fig13/phase/cabs@B3@P8 |
| a1+d2@R5 | R5 | phase | code | additive within the floor | 0.011 | e2_fig13/phase/theory@B2@P8 |
| a1+d2@R5 | R5 | omega_pk | measured | not formed | - | - |
| a1+d2@R5 | R5 | omega_pk | code | additive within the floor | 1.97e-05 | e1_fig08/gain/p1MW@P1 |
| a1+d2@R5 | R5 | dip_frequency | measured | not formed | - | - |
| a1+d2@R5 | R5 | dip_frequency | code | additive within the floor | 0 | e2_fig13/gain/theory@P8 |
| a1+d2@RP | RP | Y1 | measured | additive within the floor | 4.37e-05 | e2_fig13/gain/cabs@B1@P8 |
| a1+d2@RP | RP | Y1 | code | additive within the floor | 5.86e-05 | e2_fig13/gain/theory@B1@P8 |
| a1+d2@RP | RP | Y2 | measured | not formed | - | - |
| a1+d2@RP | RP | Y2 | code | additive within the floor | 6.58e-06 | e1_fig09/period/theory@P8 |
| a1+d2@RP | RP | Y3 | measured | not formed | - | - |
| a1+d2@RP | RP | Y3 | code | additive within the floor | 7.68e-06 | e2_fig13/gain/theory@P8 |
| a1+d2@RP | RP | B2_gain | measured | additive within the floor | 0.000176 | e2_fig13/gain/cabs@B2@P8 |
| a1+d2@RP | RP | B2_gain | code | additive within the floor | 5.05e-05 | e2_fig13/gain/theory@B2@P8 |
| a1+d2@RP | RP | phase | measured | additive within the floor | 0.00689 | e2_fig13/phase/cabs@B2@P8 |
| a1+d2@RP | RP | phase | code | additive within the floor | 0.058 | e1_fig08/phase/p5MW@B3@P5 |
| a1+d2@RP | RP | omega_pk | measured | not formed | - | - |
| a1+d2@RP | RP | omega_pk | code | additive within the floor | 2.45e-06 | e1_fig08/gain/p1MW@P1 |
| a1+d2@RP | RP | dip_frequency | measured | not formed | - | - |
| a1+d2@RP | RP | dip_frequency | code | additive within the floor | 0 | e2_fig13/gain/theory@P8 |

Not computed: S9 or S10 with the at-power state or with decay heat (the
library refuses decay heat with a separate heat transport or on a per-cell
system, and the at-power state with a separate heat transport).

#### Combined models (R-12)

Residuals of S9 + plant and S10 + plant against the measured and code
references, counted per class and set (agrees within 10 %, 5 degrees for
`phase`, per 19.7).

| Class | Set | Model | Agrees | Differs | No comparison |
| --- | --- | --- | --- | --- | --- |
| Y1 | code | S9+plant | 3 | 1 | 0 |
| Y1 | code | S10+plant | 3 | 1 | 0 |
| Y1 | measured | S9+plant | 0 | 1 | 0 |
| Y1 | measured | S10+plant | 0 | 1 | 0 |
| Y2 | code | S9+plant | 11 | 2 | 5 |
| Y2 | code | S10+plant | 11 | 2 | 5 |
| Y2 | measured | S9+plant | 2 | 1 | 6 |
| Y2 | measured | S10+plant | 2 | 1 | 6 |
| Y3 | code | S9+plant | 0 | 1 | 0 |
| Y3 | code | S10+plant | 0 | 1 | 0 |
| B2_gain | code | S9+plant | 0 | 4 | 0 |
| B2_gain | code | S10+plant | 0 | 4 | 0 |
| B2_gain | measured | S9+plant | 0 | 1 | 0 |
| B2_gain | measured | S10+plant | 0 | 1 | 0 |
| dip_frequency | code | S9+plant | 1 | 0 | 3 |
| dip_frequency | code | S10+plant | 1 | 0 | 3 |
| omega_pk | code | S9+plant | 1 | 0 | 3 |
| omega_pk | code | S10+plant | 1 | 0 | 3 |
| phase | code | S9+plant | 3 | 10 | 3 |
| phase | code | S10+plant | 2 | 11 | 3 |
| phase | measured | S9+plant | 1 | 3 | 0 |
| phase | measured | S10+plant | 1 | 3 | 0 |

"No comparison" items are those without a measured or code curve at the power
(reason `no comparison of this curve at this power`).

#### Reading the outcome (items 1 to 7 of 19.14)

1. Leading terms per headline class (19.10). The tiers of every term are in
   the tables above.

| Class | Code items | Measured items |
| --- | --- | --- |
| Y1 | plant (leads on R5 only) | nodes1 (leads on R5 only) |
| Y2 | S2 (leads on R5 only); S10 (leads on RP only) | S9 (leads on R5 only); S10 (leads on RP only) |
| Y3 | S2 (leads on R5 only); nodes1 (leads on RP only) | no ranked term |
| B2_gain | not a headline class | not a headline class |
| dip_frequency | not a headline class | not a headline class |
| omega_pk | not a headline class | not a headline class |
| phase | not a headline class | not a headline class |

2. The at-power state and decay heat. `stop_for_owner` is false: `a1` and `d2`
   are first order in no class. Named, and not a stop (19.14 item 2): `d2` of
   the `phase` class is above its reading floor on R5 code; RP measured; RP
   code. Words per class:

| Class | `a1` and `d2` |
| --- | --- |
| B2_gain | second order |
| Y1 | second order |
| Y2 | second order |
| Y3 | second order |
| dip_frequency | second order |
| omega_pk | second order |
| phase | not second order |

3. Calibrated against geometry-based importance (S9 against S10). S9 is ranked
   without S10 and S10 without S9; the difference is S_S9 minus S_S10; "same
   attribution" needs equal ranks and an absolute difference of at most 0.1.
   A term unranked on either side reads "not determined" (the owner's
   rulings of 2026-12-05 for a pair, extended to one side on 2026-12-06,
   "Ratify one-sided"; see 19.14 item 3), so Y1 reads
   "not determined" with both ranks "-" (neither term is first order in
   that class). Under the earlier reading of `g3-attribution-2/`, which the
   owner rejected on 2026-12-05 after the results, these four read "same
   attribution".

| Class / set / reference | S_S9 | S_S10 | Difference | Rank S9 | Rank S10 | Words |
| --- | --- | --- | --- | --- | --- | --- |
| Y1/code/R5 | -0.00624 | -0.0544 | 0.0482 | - | - | not determined |
| Y1/code/RP | 0.0241 | 0.119 | -0.095 | - | - | not determined |
| Y1/measured/R5 | -0.0629 | -0.143 | 0.0799 | - | - | not determined |
| Y1/measured/RP | 0.0712 | 0.132 | -0.0611 | - | - | not determined |
| Y2/code/R5 | 0.56 | 0.542 | 0.0175 | 2 | 2 | the calibrated and the geometry-based importance give the same attribution |
| Y2/code/RP | 0.867 | 0.883 | -0.0155 | 1 | 1 | the calibrated and the geometry-based importance give the same attribution |
| Y2/measured/R5 | 0.542 | 0.535 | 0.00665 | 1 | 1 | the calibrated and the geometry-based importance give the same attribution |
| Y2/measured/RP | 0.874 | 0.874 | -8.06e-05 | 1 | 1 | the calibrated and the geometry-based importance give the same attribution |
| Y3/code/R5 | 0.359 | 0.474 | -0.115 | 2 | 2 | the shares differ |
| Y3/code/RP | 0.266 | 0.343 | -0.0774 | 3 | 3 | the calibrated and the geometry-based importance give the same attribution |
| Y3/measured/R5 | - | - | - | - | - | not formed |
| Y3/measured/RP | - | - | - | - | - | not formed |

4. Combined models (R-12): counts per class above. The residual list, items
   where neither S9 + plant nor S10 + plant agrees:

| Class | Set | Item | S9 + plant | S10 + plant |
| --- | --- | --- | --- | --- |
| B2_gain | code | e1_fig08/gain/p1MW@B2@P1 | differs by a factor of 1.18 | differs by a factor of 1.19 |
| B2_gain | code | e1_fig08/gain/p5MW@B2@P5 | differs by a factor of 1.41 | differs by a factor of 1.43 |
| B2_gain | code | e1_fig08/gain/p8MW@B2@P8 | differs by a factor of 1.30 | differs by a factor of 1.32 |
| B2_gain | code | e2_fig13/gain/theory@B2@P8 | differs by a factor of 1.32 | differs by a factor of 1.34 |
| B2_gain | measured | e2_fig13/gain/cabs@B2@P8 | differs by a factor of 1.27 | differs by a factor of 1.29 |
| Y1 | code | e2_fig13/gain/theory@B1@P8 | differs by a factor of 0.898 | differs by a factor of 0.907 |
| Y1 | measured | e2_fig13/gain/cabs@B1@P8 | differs by a factor of 0.770 | differs by a factor of 0.783 |
| Y2 | code | e1_fig09/period/theory@P2 | differs by a factor of 0.875 | differs by a factor of 0.882 |
| Y2 | code | e1_fig09/period/theory@P2p46790636 | differs by a factor of 0.891 | differs by a factor of 0.898 |
| Y2 | measured | e2_fig12/period/experimental@P2p46790636 | differs by a factor of 0.895 | differs by a factor of 0.902 |
| Y3 | code | e2_fig13/gain/theory@P8 | differs by a factor of 0.549 | differs by a factor of 0.585 |
| phase | code | e1_fig08/phase/p1MW@B1@P1 | differs by +23.4 deg | differs by +23.2 deg |
| phase | code | e1_fig08/phase/p1MW@B3@P1 | differs by -8 deg | differs by -8.38 deg |
| phase | code | e1_fig08/phase/p5MW@B2@P5 | differs by -11.2 deg | differs by -10.9 deg |
| phase | code | e1_fig08/phase/p5MW@B3@P5 | differs by -12.9 deg | differs by -13.9 deg |
| phase | code | e1_fig08/phase/p5MW@B4@P5 | differs by -9.11 deg | differs by -10.6 deg |
| phase | code | e1_fig08/phase/p8MW@B2@P8 | differs by -11.8 deg | differs by -10.7 deg |
| phase | code | e1_fig08/phase/p8MW@B3@P8 | differs by -18.4 deg | differs by -18.7 deg |
| phase | code | e1_fig08/phase/p8MW@B4@P8 | differs by -10.3 deg | differs by -12.3 deg |
| phase | code | e2_fig13/phase/theory@B2@P8 | differs by +15.2 deg | differs by +15.1 deg |
| phase | code | e2_fig13/phase/theory@B3@P8 | differs by -13.7 deg | differs by -14.4 deg |
| phase | measured | e2_fig13/phase/cabs@B1@P8 | differs by -11 deg | differs by -10.6 deg |
| phase | measured | e2_fig13/phase/cabs@B2@P8 | differs by -14.3 deg | differs by -13.4 deg |
| phase | measured | e2_fig13/phase/cabs@B4@P8 | differs by +16.3 deg | differs by +14.9 deg |

5. Interactions: the table of R-11 above.

6. Limits, as stored in the record (`item6`):

   - No reading is a validation: code-to-code items (E1 and E2 theory curves)
     compare with the authors' models; each measured item is one data set.
   - The limits of docs/FEEDBACK.md 15.2 and 16.3.5 stand with every number.
   - Deck c2 and the one-salt-speed approximation stand with every S10 number.
   - R-13: records of the workstation and of both cluster worker classes agree
     within 1e-7 relative under their overlap rules, five orders below every
     floor; no kernel correction is made.

7. Expectations stored before the attribution (`item7`; planner arithmetic,
   never a criterion), with the record's reading beside each:

| Expectation (R5 unless stated) | Reading in this record |
| --- | --- |
| Y1: the plant share near 1 on the E1 Fig. 8 items | plant S_t 0.926 on the code items |
| Y1: S9 within the floor on e2_fig13/gain/cabs B1 | S9 S_t -0.0629 on the measured item, below the reading floor |
| Y2: S9 share about 0.5 | 0.560 (code), 0.542 (measured) |
| Y2: plant share about 0.2 to 0.3 | 0.264 (code), 0.277 (measured) |
| Y2: S9 + plant agrees within 10 % at 4.85 to 6.68 MW | agrees at P4p85, P5, and P6p68 on the code items (e1_fig09, e2_fig12 theoretical) and at P4p85 and P6p68 on the measured items |
| Y3: S9 share about 0.35 | 0.359 (code); measured not formed |
| Y3: plant share about -0.8 | -0.809 (code); measured not formed |
| The state below the reading floor in every class | `a1` below the reading floor in every class, set, and reference formed |
| Decay heat second order in every class | `d2` second order in Y1, Y2, omega_pk, and B2_gain code; below the reading floor in Y3, dip_frequency, and B2_gain measured; phase above the reading floor (R5 code, RP code, RP measured) and below it (R5 measured) |

## 20. Density and void feedback (card TASK-20261211-02)

### 20.1 Salt expansion with leakage and removal (phase DV1)

Commit 0a6416f1. The module is `msrnoise.density_void`.
The `density_channels` of section 3 ("Derivative form") moves only `sigma_a` and `nu_sigma_f`
with the salt density. `SaltExpansion` is the same law with the two
terms that law omits, the diffusion coefficient and the scattering
(removal). Nothing of record moves: `density_channels`, its records,
and sections 1-19 are unchanged but for two pointer lines.

**Model.** Per kelvin of node salt temperature, on the system's
critical values (`beta_V` the volumetric expansion coefficient, `s_X,g`
the salt share in [0, 1]):

- `d sigma_a,g = -beta_V s_a,g sigma_a,g`;
- `d nu_sigma_f,g = -beta_V s_f,g nu_sigma_f,g` (as `density_channels`);
- `d D_g = +beta_V s_D,g D_g`;
- `d scatter[g, h] = -beta_V s_S,h scatter[g, h]` for `g != h`, with the
  share per source group `h`; `scatter[g, g]` does not enter the block.

No graphite terms (row 1 of every array is zero). The salt speed is held:
constant volumetric flow at fixed geometry (card OQ-1, default). Salt
at constant mass flow is a velocity channel and is not modeled here.

The forcing column of node `j` of `B_T` gains, on the neutron rows of
group `g`, the leakage part `-L'(D_g)[dD_g 1_Nj] phi0_g` (the block
carries minus the leakage), and per pair `g != h` the removal part
`+dscatter[g, h] phi0_h` on row `h` and `-dscatter[g, h] phi0_h` on
row `g`. Precursor rows and the direct power term are unchanged.

**Leakage derivative.** `leakage_derivative(mesh, D, delta, left, right)`
is the sparse `L'(D)[delta]`. At every interior face the conductance is
the series resistance `K = 2 D_i D_j/(dx_i D_j + dx_j D_i)` and its
derivative is taken as such, so on a graded mesh it is the derivative
of the series form, not of the harmonic mean over the centre distance.
The two are one function at equal widths; at unequal widths and equal
`D` they agree in value but not in their partial derivatives, and
central differences of `flowing.leakage` converge to the series form.
A zero-flux face adds `-2 delta_b/dx_b^2` to the diagonal;
reflecting, vacuum, and robin faces contribute nothing (their face
currents do not depend on `D`).

**API.**

| Name | Role |
| --- | --- |
| `SaltExpansion(beta_V_per_K, shares)` | channel class for `FeedbackModel`; `shares` keys `sigma_a` (required), `nu_sigma_f`, `D`, `scatter` (default 1.0 each) |
| `.derivatives(system)` | `(dsa, dnf)`, each (2, G), as the other classes |
| `.leakage_derivatives(system)` | `dD`, (2, G) |
| `.removal_derivatives(system)` | `dS`, (2, G, G) |
| `.is_zero`, `.describe()` | true iff `beta_V == 0.0`; record entry |
| `leakage_derivative`, `leakage_columns` | the sparse derivative and its salt columns on `phi0` |

`reactivity_coefficients` moves `D` and `scatter` too in the salt
channel's `k_FV`; the records gain `D` and `scatter` entries only for
this class.

**Refusals** (`ValueError`, each naming its cause): non-finite
`beta_V`; a share outside [0, 1], an unknown key, or `sigma_a` missing;
a share of the wrong length; a `CellSystem`; and
`time_domain.from_noise_system` given a model holding `SaltExpansion`
(card OQ-6). `at_power` refused the class in phase DV1 and takes it
since phase DV4 (section 20.4).

**Single accounting (as far as DV1 goes).** A given physical effect is
to enter the kernel once. `SaltExpansion` carries the density effect of
the salt in full (cross sections, leakage, removal); a production
coefficient for the same effect must not be added beside it. DV1 does
not enforce this; the registry that does is phase DV2 (section 20.2).

**Criteria** (values recomputed independently on the committed code):

1. Zero identities (DE-0) hold bitwise: `SaltExpansion(0.0, ...)`
   against `ProductionChannels(0.0, 0.0)`, and the cross-section-only
   share set against `density_channels`.
2. Leakage derivative against central differences of `flowing.leakage`
   (DE-1a): 1.37e-10 against the bound 1e-8.
3. Uniform-temperature reactivity against the exact continuous model
   (DE-3): worst relative difference 3.40e-7 on tZ at 1024 cells
   against the bound 1.0e-6, a margin of a factor 2.9.
4. Closed loop against the exact route (DE-4a, FX-D rule, bound
   2e-2): worst 1.61e-2 on tZ2 at 256 cells, omega 0.5 rad/s, a margin
   of a factor 1.24 only. At 512 cells the worst is 8.8e-3 (reported).
5. Removal column (DE-5) equal in value to the forcing of
   `noise_field.RemovalTerm` (difference 0.0; not bitwise: the
   imaginary parts are +0.0 in the column and -0.0 in
   `RemovalTerm`'s, zeros of opposite sign); refusals (DE-6) 14 of 14.

**Limits.**

1. Constant volumetric flow; no speed coupling to density (OQ-1).
2. No graphite expansion (OQ-8).
3. Linear, frequency domain; per-cell systems and `time_domain` refuse
   the class (`at_power` takes it since phase DV4, section 20.4).
4. The expansion law is linear in the temperature; the exact stretch
   law (`D/rho`) differs from it at order `beta_V^2` (4e-8 relative at
   `beta_V = 2e-4`, card DE-3).
5. The closed-loop margin of item 4 is thin: a coarser mesh or a
   higher frequency than the judged cases is not covered.

### 20.2 One accounting of each effect (phase DV2)

Commit a35f62cd. The module is
`msrnoise.density_void`; `msrnoise.feedback` and `msrnoise.at_power`
call it. A physical effect enters a kernel once. The library now checks
this, where section 20.1 left it to the caller.

**Effect registry.** `density_void.EFFECTS` names nine effects:
`salt_temperature` (the total), `salt_temperature.density` (the salt's
expansion, `SaltExpansion`), `salt_temperature.spectral` (every other
salt-temperature mechanism, such as Doppler broadening and spectral
shift), `graphite_temperature`, `void`, `void.temperature`,
`void.pressure`, `void.gas_mass` (reserved), and `inlet_temperature`.
`overlaps(a, b)` is a pure string rule: true when the names are equal or
one is the other followed by "." and more, so `void` and `void_x` do not
overlap. Every channel class has an `effects` tuple: `SaltExpansion`
carries `salt_temperature.density`; `ProductionChannels` and
`DerivativeChannels` carry their `salt_effect` (default
`salt_temperature`, or `salt_temperature.spectral`) when the salt
coefficient is not exactly 0.0, and `graphite_temperature` when the
graphite coefficient is not. A part whose coefficients are all exactly
0.0 carries no effect.

**`salt_effect`.** A keyword-only field of the two classes above,
`salt_effect='salt_temperature.spectral'` declares the coefficient to be
the non-density part (the one measured or computed with the salt density
held), so it may sit beside a `SaltExpansion`. The default describes as
before: the record has no `salt_effect` key unless the value is not the
default.

**`ChannelSet(parts)`.** A nonempty sequence of `ProductionChannels`,
`DerivativeChannels`, and `SaltExpansion`, accepted by `FeedbackModel`.
Its `derivatives`, and the expansion parts' `dD` and `dscatter`, are
summed in part order; one part gives that part's arrays bit for bit.
A `ChannelSet` inside a `ChannelSet` is refused. `is_zero` is true when
every part is.

**`attributed(mode, effect)`.** Wraps a `noise_sim.Mode` as a prescribed
cause of one registry effect (an exact name; others are refused).
`feedback.kernel`, `feedback.augmented_block`, `at_power.kernel`, and
`at_power.augmented_block` solve it as the wrapped mode, so its column
is bitwise the wrapped mode's, on both routes. `InletTemperatureMode`
is a driver of `inlet_temperature`.

**Rules** (each refusal is a `ValueError` naming the effect and both
parties):

| Rule | Statement |
| --- | --- |
| A | two feedback parts with overlapping effects are refused, at `ChannelSet` and `FeedbackModel` construction |
| B | an attributed mode whose effect overlaps a feedback part's, or a driver mode's, is refused (owner ruling 2026-12-14; see below); the message names the state-variable route, or for a driver says to drop the attributed mode or the driver |
| C | drivers never conflict with a part or each other |
| D | an untagged `noise_sim.Mode` is accepted and listed `unattributed` |
| F | one void law per kernel call |

The letters skip E; the card defines A, B, C, D, and F.

**Rule B and drivers (owner ruling 2026-12-14).** As first committed
(`a35f62cd`), rule B compared an attributed mode with the feedback parts
only, and an effect that was both prescribed (attributed mode) and driven
(driver mode, such as `InletTemperatureMode`) was accepted and recorded
as one role. The owner ruled that rule B extends to drivers: the two
count the effect twice. Since `a4981cf9`, an attributed mode whose effect
overlaps a driver mode's effect (by `overlaps`) is refused with a
`ValueError` naming both modes; the record has no merged role.

**Accounting record (D7).** `density_void.accounting(channels, modes)`
applies the rules and returns `effects` (effect -> `role` `feedback`
with the part index and form; `prescribed` or `driver` with the mode
names; an effect both prescribed and driven is refused by rule B), `unattributed`, `rules`, and `card`. `feedback.kernel`,
`feedback.augmented_block`, `at_power.kernel`, and
`at_power.augmented_block` add it as `record['accounting']` only when
the model holds a `ChannelSet` or a `SaltExpansion` or a mode is
attributed or a driver of another kind; otherwise the record has no new
key and every array and record is bitwise the one before DV2.
`SaltExpansion` records therefore gain the key. A call without modes
(`augmented_block`) applies rule A only.

**Outcomes** (P = `ProductionChannels(-8.712e-5, -6.66e-5)`, P_s the
same with `salt_effect='salt_temperature.spectral'`, P_0 =
`ProductionChannels(0.0, 0.0)`, Dv = `DERIV_ABS`, Dn = `density_channels`
of section 3, E and E' = `SaltExpansion` with 2.0e-4 and 1.0e-4, m =
`absorption_mode('m')`):

| Call | Outcome |
| --- | --- |
| `ChannelSet((P, E))` | refused (A) |
| `ChannelSet((P_s, E))` | accepted |
| `ChannelSet((E, E'))` | refused (A) |
| `ChannelSet((Dv, E))`, `ChannelSet((Dn, E))` | refused (A) |
| `ChannelSet((P_0, E))` | accepted (the zero part has no effect) |
| E with `attributed(m, 'salt_temperature.density')` | refused (B) |
| P with `attributed(m, 'salt_temperature.spectral')` | refused (B; the parent covers it) |
| P_s with `attributed(m, 'salt_temperature.density')` | accepted, role `prescribed` |
| P_0 with `attributed(m, 'salt_temperature')` | accepted |
| `attributed(m, 'salt')`, `attributed(m, 'salt_temperature.')` | refused (unknown effect) |
| P with the inlet mode and the untagged m | accepted; m `unattributed` |

`ChannelSet((P_s, E))` has
`B_T` within 4 ulp of the largest entry of the sum of its parts' for the
S-mix share set on tN2 at 32 cells and tZ at 64 (margins 1.19x and
1.76x), bitwise equal on the four legs checked. The property depends
on the input: another share set reads 6.62 ulp, so later phases judge
`B_T` against the term scale. Its `reactivity_coefficients` salt value
differs from the sum of the parts' by 6.3e-8 and 6.5e-8 relative on the
two systems tried (development record, not of record).

**Refusals outside the kernels.** `at_power.solve` and `at_power.kernel`
accept a `ChannelSet` of production and derivative parts (rules A, B
apply in the kernel); they refused one holding a `SaltExpansion` in
phase DV2 and take it since phase DV4 (section 20.4). `time_domain.from_noise_system`
refuses a model with a `ChannelSet`; `integrate`, `discrete_kernel`, and
every plan refuse an `AttributedMode` (pass the wrapped mode).
`noise_sim.kernel` and `noise_field` do not take an `AttributedMode`.

**Limits.** An attributed mode is a label for the accounting, not a
check of its physics: the library cannot tell that an untagged mode
(rule D) stands for an effect the channels carry, and lists it as
unattributed. The default `salt_effect` is a total, so a production
salt coefficient beside `SaltExpansion` is refused until it is declared
spectral; the numerical value of that coefficient is the caller's.

### 20.3 Void feedback and the pressure mode (phase DV3)

Commit e01157c1. The module is
`msrnoise.density_void`; `msrnoise.feedback` takes the new objects,
`msrnoise.time_domain` refuses them, and `msrnoise.at_power` refused them
until phase DV4 (section 20.4). A void in the
salt (bubbles of gas carried with it) changes the salt's volume fraction
with its temperature and, in the core, with the pressure. Sections 20.1
and 20.2 supply the cross-section change and the accounting; this section
adds the void law that sets the change in volume fraction, the feedback
channel that acts through the temperature, and the pressure as a
prescribed mode. With no void object every array and record is bitwise
the one on master (checked on a dump of 208 entries, none differing).

**Void law.** Per node `j`, with `T_j` the node salt temperature (K) and
`dP/P0` the relative core pressure deviation,

    d alpha_j = c_T T_j + c_P dP/P0.

The pressure is uniform in the core and quasi-static, the assumption of
`docs/VOID_NOISE.md`, "Level c, second reading" (one scalar per
frequency; owner ruling 2026-12-14 on card question OQ-11). The cross
sections follow the salt volume fraction, with `alpha0` the mean void
fraction and `s_X` the shares of section 20.1:

- `d sigma_a,g = -s_a,g sigma_a,g d alpha/(1 - alpha0)`;
- `d nu_sigma_f,g = -s_f,g nu_sigma_f,g d alpha/(1 - alpha0)`;
- `d scatter[g, h] = -s_S,h scatter[g, h] d alpha/(1 - alpha0)`, `g != h`;
- `d D_g = +s_D,g D_g d alpha/(1 - alpha0)`.

**`ideal_gas_void_law(alpha0, gas_temperature_K, beta_V_per_K)`.** Fixed
gas moles per node, the gas ideal at the salt temperature `T_0`, the salt
volume `V_s = 1 + beta_V (T - T_0)`: `alpha = V_g/(V_g + V_s)` with
`V_g = alpha0/(1 - alpha0) (T/T_0)(P_0/P)`. Its derivatives at the
reference state are

    c_T = alpha0 (1 - alpha0) (1/T_0 - beta_V),
    c_P = -alpha0 (1 - alpha0).

Check VO-1: against a 50-digit derivative of `alpha(T, P)` at
`T_0` = 922 K, `beta_V` = 2.0e-4 per K, and `alpha0` in {1e-4, 6e-3, 0.3},
both coefficients agree within 1e-14 relative; the worst reading is
7.4e-17 (`tests/test_density_void_void.py`, VO-1).

**API.**

| Name | Role |
| --- | --- |
| `VoidLaw(mean_void_fraction, temperature_coefficient_per_K, pressure_coefficient)` | the three numbers; `.alpha0`, `.c_T`, `.c_P`; equal by value (rule F) |
| `ideal_gas_void_law(alpha0, gas_temperature_K, beta_V_per_K)` | the law above, as a `VoidLaw` with its origin recorded |
| `VoidChannels(law, shares)` | feedback channel for `FeedbackModel` or `ChannelSet`; effect `void.temperature`; `is_zero` iff `c_T == 0.0` |
| `PressureMode(name, law, shares)` | prescribed pressure mode; effect `void.pressure`, role driver, unit `relative pressure` |
| `expansion_forcing(channel, system)` | `(b_n, b_C)`, the forcing of a uniform salt-channel change on the neutron and precursor rows |
| `holds_void(channels)` | true for a `VoidChannels` or a `ChannelSet` holding one |

`VoidChannels` is computed as `SaltExpansion(c_T/(1 - alpha0), shares)`:
the same double through the same code, so `derivatives`,
`leakage_derivatives`, `removal_derivatives`, `B_T`, and every kernel
array are that expansion's bit for bit (check VO-2: every array of the
kernel output on tZ at 64 cells and tN2 at 32, nodes 1 and `'cells'`,
both routes; the test compares the key sets and each array, review r01
counts 15 arrays at nodes 1 and 16 at `'cells'`). Its record
entry is `form 'void'` with the law, the shares, and the equivalent
`beta_V`.

**`PressureMode`.** Amplitude `dP/P0`, the same in every cell. Through
the law it changes the salt cross sections as `SaltExpansion(c_P/(1 -
alpha0), shares)` would per kelvin, applied in every cell at once.
`PressureMode.forcing(system, omega)` is `expansion_forcing` of that
expansion: the `nu_sigma_f` part through `perturbations.fission_forcing`
(prompt births with `chi_prompt` on the neutron rows, `beta_ih` on the
precursor rows), the `sigma_a` part through
`perturbations.absorption_source`, and the leakage and removal parts with
the signs of section 20.1 reversed (the forcing is minus the column of
`B_T`). The argument `omega` is unused: the pressure is quasi-static. The
power fraction of the mode, `(1/Pi0) sum dnu_sigma_f phi0 dx`, enters the
thermal rows as a fission mode's direct power does (masked in the window
path like the fission terms). `feedback.kernel` and
`feedback.augmented_block` solve the pressure column like a noise mode,
on the open block; in the zero short-circuit (every temperature
coefficient exactly 0.0) the pressure column is solved on the open block
alone, as a noise mode would be. A model with a `VoidChannels` and no
pressure mode returns the open-block `K_open` of the zero model bit for
bit.

**Rules.** Rule F (section 20.2) now acts: two feedback parts, a part
and a mode, or two modes, holding void laws that differ in any of the three numbers are
refused with a `ValueError` naming both. Equal laws built twice are
accepted. `PressureMode` is a driver of `void.pressure`, so rule B
refuses a mode attributed to `void`, `void.pressure`, or the like beside
it, and one attributed to `void` beside `VoidChannels` as well;
`void.temperature` and `void.pressure` do not overlap. Rule B's message
for `void.pressure` names the route "drive the pressure with
`density_void.PressureMode` and let the void law carry the effect"; for
`void.gas_mass` (the transported gas mass of `docs/VOID_NOISE.md`,
M-C2) it says that the mass is neither a feedback channel nor a driver in
this model, so it is prescribed by one attributed mode and no other mode
or part carrying `void`. The latter replaces the earlier message,
which named the salt route.

**Refusals** (`ValueError`, naming the cause): `alpha0` outside [0, 1), a
non-finite or non-real coefficient, and `gas_temperature_K <= 0`; a
`CellSystem` (`VoidChannels` and `PressureMode`, as `SaltExpansion`); a
`PressureMode` given to `noise_sim.kernel` (its mode type check);
`time_domain.from_noise_system` for a model with `VoidChannels` and every
run for a `PressureMode` (frequency domain only, owner ruling OQ-6).

**Checks** (`tests/test_density_void_void.py`; readings on the owl
kernel and, where two are given, on the Haswell kernel):

1. VO-3, pressure column against `void_noise`: with every temperature
   coefficient 0.0, `ideal_gas_void_law(6.0e-3, 922.0, 2.0e-4)`, shares 1
   for `sigma_a`, `nu_sigma_f`, and `scatter` and 0 for `D`, the
   `PressureMode` column of `feedback.kernel` against `(c_P/(1 - alpha0))
   h_inf`, `h_inf` the compression factor of
   `void_noise.slab_continuum_transfers` with `noise_field.void_terms`
   and `propagating(system, 1.0, u_p=inf)`, uniform absolute detectors per
   group and a point detector, at omega 1e-2 to 1e2 rad/s, within 1e-12
   of the largest entry of the reference column `(c_P/(1 - alpha0)) h`:
   worst 2.59e-15 (owl) and 2.73e-15 (Haswell) on tZ at 256 cells, and
   4.52e-15 and 4.21e-15 on tN2 at 128 (with removal).
2. VO-4, pressure forcing against the expansion column, one node: the
   forcing of `PressureMode` against `-kappa B_T[:, salt]`, `kappa =
   c_P/((1 - alpha0) beta_V)`, of a `SaltExpansion(2.0e-4, S-mix)`.
   The column is a sum of terms that largely cancel. The leakage part,
   a second difference of face fluxes, carries most of the error. The
   bound of the card was 1e-15 of the largest entry of the reference
   column. That reading missed it, at 1.517e-15 on tZ at 64 cells and
   1.423e-15 on tN2 at 32, the largest entry of the reference being 0.094
   and 0.161 of the largest term scale (section "VO-4 and the term scale"
   below). The reading that now judges the code is stated there.
3. VO-5, the closed loop with `ChannelSet((P_s, E, V))` (`P_s` a
   production part with `salt_effect='salt_temperature.spectral'`, `E` a
   `SaltExpansion`, `V` a `VoidChannels`), the pressure mode, the inlet
   mode and the fixture modes, tZ and tN2 at 16 cells, nodes 1 and
   `'cells'`, `r_T` 0.5: the three rules of the RT-1 check hold; route A
   against the 50-digit route stands at 1.07e-4 of its bound at worst
   over the cases and kernels, and the loop route against route B's
   bound at 9.70e-5 or less. The direct power of the
   pressure mode equals the fission part's per node to 0 ulp (bound 4).

**VO-4 and the term scale (post-results decision).** The card defined the
check as `max|b + kappa B_T[:, 0]| <= 1e-15 max|ref|`, `ref` the
expansion column: the original definition and bound, written before the
runs. It gave 1.517e-15 (tZ at 64 cells) and 1.423e-15 (tN2 at 32), so
the check failed. The owner ruled on 2026-12-14, after the results, that
it be judged on the term scale, in line with the DV2 ruling for `B_T`
sums (card note on REV-79727a0-02): each entry's error must not exceed
1e-15 times that entry's term scale, the sum of the magnitudes of the
terms that make the entry, namely the fission part (neutron and
precursor rows), the absorption part, every leakage column entry (each
face's two partials counted separately, the zero-flux boundary entry
included), and the removal entries `dS phi0` of the rows they touch. The
bound is the one of the card, the denominator is not. Under it the worst
per-entry ratio is 2.51e-16 on tZ at 64 cells and 2.31e-16 on tN2 at 32,
so the check passes; the largest error against the largest term scale
reads 1.43e-16 and 2.30e-16 (checked against the
development record; the test records the per-entry ratio, VO-4; the
readings are bitwise equal on the owl, Haswell, and SkylakeX kernels). The check is not met under the
original definition, and the ruling is the reason it is stated this way.

**Limits.** The pressure is one scalar for the whole core and
quasi-static: no pressure wave and no time lag between the pressure and
the void. `c_P` and `c_T` come from an ideal gas of fixed moles per node;
a gas that dissolves or is added is not in the law (the transported gas
mass is prescribed with an attributed mode, above). The expansion and the
void are two effects and enter together only through
`ChannelSet((P_s, E, V))`.

The YAML forms of these objects in `run_noise` (phase DV5) are in
NOISE_OUTPUT.md, sections 14.11 and 15.7.

### 20.4 The at-power state with expansion, void, and pressure (phase DV4)

Only `src/msrnoise/at_power.py` changes (the commits are in
`docs/CAPABILITIES.md`). `at_power.solve`, `at_power.kernel`,
and `at_power.augmented_block` now take a `SaltExpansion`, a
`VoidChannels` (alone or in a `ChannelSet`), and a `PressureMode`. The
refusals of sections 20.1 to 20.3 for these objects are lifted; the
refusal of a thermal model with a separate heat transport (`ThermalModel`
`heat_speed_cm_s`, `heat_loop_time_s`) stays (section 5.8).

**State.** Rule D1 of `docs/AT_POWER.md` (section 1.1) is extended. Per
cell `i` of thermal node `j` and group `g`, with `dD` and `dS` the
reference-value derivatives of the model's channels
(`density_void.expansion_derivatives`; row 0 salt, row 1 graphite, and
row 1 is zero),

    D_g,i = D_ref,g + dD[0, g] T_j + dD[1, g] Gamma_j,
    scatter[:, :, i] = S_ref + dS[0] T_j + dS[1] Gamma_j,

with `sigma_a` and `nu_sigma_f` as before. A nonpositive or non-finite
`D`, or a negative or non-finite `scatter`, raises `ValueError`. The
lambda mode takes the per-cell `D` and `scatter`. As in NRH 54, every
Picard solve of this path is `lambda_mode(refine=1)`; the isothermal base
`k_iso` and the zero-power, zero-offset short-circuit keep the unrefined
call, so the short-circuit state is the one of
`ProductionChannels(0.0, 0.0)` bit for bit. The new path is taken only
when `D` or `scatter` has a nonzero law; a model whose laws are all zero
(`SaltExpansion` with `beta_V = 0.0`, or zero shares of `D` and
`scatter`) runs the unchanged statements.

**Kernel.** The open block uses the state's per-cell `D` and `scatter`.
In `B_T` the leakage part is `-L'(D_state)[dD_g 1_(N_j)] phi0_g` at the
state's per-cell `D`, taken on the series-resistance conductance (the
K form, NRH 5, `density_void.leakage_columns`), and the removal part is
`dS[g, h] phi0_h`. These two are not divided by `k_hot`; the
`nu_sigma_f` derivative is, as before (NRH 52), and the entries are
appended after the existing ones. The `PressureMode` forcing about the
state is minus the one-node column of `SaltExpansion(c_P/(1 - alpha0),
shares)` built the same way, per unit `dP/P0`; its direct power is
`(1/Pi0) sum_g (dnu_sigma_f,g/k_hot) phi0_g,i dx_i`, summed over the
nodes. Both routes (A and loop) and the decay-heat path take the mode.

**Judgment call: `D` and `scatter` of the state.** `AtPowerState` gains
the read-only properties `D` (shape `(G, n)`) and `scatter` (shape
`(G, G, n)`), `None` unless the model has a nonzero `D` or `scatter`
law. They are init-only values (an `InitVar`), not dataclass fields, so
the field set of the class is the one before DV4; a first version with
two new fields changed the field list that
`test_a1_at_power_unchanged_off_g_equals_n` compares (five failures of
the test suite). A state rebuilt with `dataclasses.replace` therefore drops
them. `at_power.kernel` refuses such a state when the model has a `D` or
`scatter` law and the state's temperatures are not all zero ("solve the
state again"); at zero temperatures the reference values are the state's.
The record gains `definitions['D_scatter']` and a `D_scatter` block
(refine 1, smallest and largest `D`) only on the new path; every other
record is unchanged.

**Checks** (`tests/test_density_void_at_power.py` is the test form). AP-M is the toy of `tests/at_power_exact.py`.

1. AS-0, no new channel: every array and record bitwise as on the base
   (643 arrays, 5434 record values).
2. AS-1, zero power and offset, `SaltExpansion(2.0e-4, S-one)`: state
   bitwise equal to the `ProductionChannels(0.0, 0.0)` state on AP-M at
   64 and 256 cells, temperatures exactly 0.0.
3. AS-2, uniform limit, `P0` = 0 and offset 10 K: `k_hot/k_iso - 1`
   against `k(10 K)/k(0) - 1` of `critical_nu_sigma_f` on the medium with
   the linear laws applied directly, relative difference at 256 cells:
   AP-M 6.832e-6, tZ 3.495e-6, tZ2 1.122e-5.
4. AS-3, DC: AP-M, 128 cells, nodes per cell, 8 MW, `ChannelSet((P_s,
   E))`, omega 1e-7 rad/s, inlet mode, route A, against central
   differences of the `control='power'` steady solve: relative difference
   of the real parts 1.107e-10 (`power`) and 7.45e-10 (`dT_outlet`),
   bound 1e-6; `|Im|/|Re|` 3.57e-6 and 2.20e-5, bound 1e-4.
5. AS-4, heat balance at 8 MW on AP-M at 256 cells, nodes 1, 4, 8, and
   per cell, with `ChannelSet((P_s, E))` and `ChannelSet((P_s, E, V))`:
   the bounds of TASK-20261111-01 SS-3 hold; the worst reading is 0.944
   of the last-change bound (the Picard stop is `tol_K` itself), the
   iterations 8 of at most 12.
6. AS-5, the three rules of RT-1 on a 16-cell state, `r_T` 0.5, `ChannelSet((P_s,
   E, V))` plus the pressure and inlet modes, nodes 1 and `'cells'`:
   worst reading over bound 1.2e-4 (tZ2, reported addition) and 5.3e-5
   (AP-M); backward error 2.6e-6 of its bound.
7. Own check, `B_T` and the pressure forcing against central differences
   of the state's block: 1.2e-11 to 8.5e-9 and 1.5e-10 or less.

**AS-2 at tZ2 (post-results decision).** The card defined AS-2 with a
relative bound of 1e-5 for every case. tZ2 at 256 cells read 1.122e-5,
0.89 of the bound (a fail). At 64 and 1024 cells the readings are
1.794e-4 and 7.064e-7 (ratios 16.0 and 15.9 per halving, second order),
and the value at 256 cells equals the finite-volume error of DE-3 on tZ2
at 256 cells. The owner ruled on 2026-12-15, after the results, that tZ2
at 256 cells be judged against 3.5e-5, the bound of DE-3 for tZ2; AP-M and
tZ keep 1e-5. Under the ruling the reading passes with a margin of 3.1;
the mutant with the scatter law dropped still fails (0.55). The original
1e-5 reading of tZ2 stays on record as a fail; the pass is not a
preregistered one.

**Limits.** The salt speed is held and there is no graphite expansion
(OQ-1, OQ-8). `time_domain` and a `CellSystem` still refuse these
objects. The Picard stop is `tol_K`, so the last change in AS-4 sits at
the stop value by construction.

# At-power state and decay heat

This document holds sections 1 to 5 (the numbering is the card's,
TASK-20261111-01). Section 1 is the self-consistent at-power state, written
with its library; section 2 is the noise kernel about that state; section 3
is the decay-heat data; section 4 is decay heat in the kernel and the
state; section 5 is the MSRE comparison rerun with the state and decay heat
(a run of record, reported and not judged).

## 1. The self-consistent at-power state (phase P1)

`msrnoise.feedback` takes the medium it is given as the at-power medium
(its section 3, D5): the cross sections are those at the at-power
temperatures, made critical by the existing scan, and the axial variation
of the steady temperatures does not enter them. `msrnoise.at_power`
replaces that assumption, for a flowing system, by a solved state: flux,
precursors, node salt and graphite temperatures, and temperature-dependent
cross sections together, with the criticality control stated. `feedback`
itself is unchanged and its D5 stays its default.

Code: `src/msrnoise/at_power.py`, commit `3778932` (branch `atpower-p1`,
base master `84fc307`). Tests: `tests/test_at_power_state.py` (65 tests)
and `tests/at_power_exact.py` (the tests' own references), commit
`2bfc34d`. The module has no command, schema, or YAML case. The noise
kernel linearized about the state is section 2.

Salt expansion, void, and the pressure mode (card TASK-20261211-02 DV4)
extend D1 to `D` and `scatter` and are described in `docs/FEEDBACK.md`,
section 20.4.

### 1.1 Definitions (D1 to D4, fixed in the card before any result)

Temperatures are differences, in K, from the reference temperature at
which the given isothermal, critical, uniform `noise_sim` system is
defined. `T_j` is the salt temperature and `Gamma_j` the graphite
temperature of thermal node `j` (the node partition is `feedback`'s;
`nodes=1`, `'cells'`, or edges on cell faces).

D1, cross sections. In cell `i` of node `j`, for `X` in
(`sigma_a`, `nu_sigma_f`) and every group `g`,

    X_g,i = X_ref,g + d_s,X,g T_j + d_g,X,g Gamma_j,

`X_ref` the system's critical values and `d` exactly
`feedback.channels.derivatives(system)` (row 0 salt, row 1 graphite; the
production form gives `d nu_sigma_f = nu_sigma_f alpha` and
`d sigma_a = 0`). A negative `sigma_a`, a negative `nu_sigma_f`, or a cell
whose group sum of `nu_sigma_f` is not positive raises `ValueError`.

D2, control. `nu_crit,g,i = nu_sigma_f,g,i / k_hot`, one common factor on
every `nu_sigma_f`, `k_hot` the finite-volume lambda-mode eigenvalue of the
per-cell system (`surrogate.lambda_mode`). With `control='k'` the thermal
model's `P0` (`power_W`) is given and `k_hot` found. With
`control='power'`, `k_target` and `power_bracket_W` are given and `P0` is
found by `scipy.optimize.brentq` on `k_hot(P) - k_target` (relative
tolerance 1e-13; a bracket without a sign change raises). The isothermal
base is the same call at zero temperature, `k_iso`, exactly the
`time_domain.from_noise_system(system, base='fv_critical')` call; the
record gives `k_hot/k_iso - 1`. The control factor is a choice (owner
question OQ-2, default held). The exact node-wise reference of section 1.4
uses the same common `nu_sigma_f` factor (`flowing.critical_nu_sigma_f`,
`sigma_a` held), so SS-4 compares like with like. The alternatives are a
common `sigma_a` factor and an inlet-temperature search at a fixed medium.
Neither alternative is run here.

D3, steady thermal field (flowing systems only). The node fission-power
fraction is `p_j = sum_{i in N_j} sum_g nu_crit,g,i phi0_g,i dx_i`, with
`phi0` at unit production. Salt: `T_j = T_{j-1} + P0 p_j / Wc`,
`T_{-1} = T_in`, so the node value is its outlet value, as in the upwind
rows of `feedback`. Graphite: `Gamma_j = T_j + (1 - gamma) P0 p_j / (w_j
hA)`, `w_j` the node's weight. Inlet: an open thermal inlet has `T_in`
equal to `inlet_offset_K`; a loop has `T_in = rho T_out + inlet_offset_K`,
`rho` the real part of `-feedback._thermal_loop_value(st, 0)` divided by
the first flow rate (today the loop return `r_T`; with a plant, the real
part of its transfer at zero frequency), solved exactly for `T_in` given
`p`: `T_in = (rho P0 sum p / Wc + inlet_offset_K)/(1 - rho)`.

D4, iteration and stop. Picard iteration from `T = Gamma = T_in` of zero
power on every node. Each pass evaluates D1 at the current temperatures,
solves the lambda mode, and updates `(T_in, T, Gamma)` by D3. It stops
when the largest change of any node temperature, salt or graphite, is at
most `tol_K` (default 1.0e-10 K); more than `max_iter` passes (default
200) raise "not converged" with the history. With `P0 == 0.0` and
`inlet_offset_K == 0.0` there is one eigen solve and no iteration: the
isothermal finite-volume-critical state. The stored cross sections,
`k_hot`, `phi0`, `C0`, and `p_j` are those of the last eigen solve; the
stored temperatures are computed from that `p_j`, so they differ from the
temperatures at which the cross sections were evaluated by at most the
last change.

### 1.2 API

```python
from msrnoise import at_power
state = at_power.solve(system, feedback, control='k', k_target=None,
                       power_bracket_W=None, inlet_offset_K=0.0,
                       tol_K=1e-10, max_iter=200)
```

`system` is a flowing `noise_sim.NoiseSystem`, `feedback` a
`feedback.FeedbackModel`. The result is a frozen `AtPowerState`:

| field | content |
| --- | --- |
| `system`, `feedback`, `control` | the inputs |
| `sigma_a`, `nu_sigma_f`, `nu_crit` | `(G, n)` per-cell values of D1 (`nu_sigma_f` unscaled) and D2 |
| `k_hot`, `k_iso` | lambda-mode eigenvalues at power and at zero temperature |
| `phi0`, `C0`, `phi0_iso` | flux `(G, n)` and precursors `(C, n)` of the critical per-cell system at unit production; the isothermal flux |
| `salt_K`, `graphite_K`, `inlet_K` | node temperatures `(n_T,)` and the inlet salt temperature (K) |
| `node_power_fraction` | `p_j`, summing to 1 |
| `power_W`, `k_target`, `inlet_offset_K`, `loop_return` | the power used (given or found), the target, the offset, `rho` |
| `history`, `iterations`, `partition` | largest temperature change per pass (K), its length, `feedback`'s partition |
| `record` | a JSON-serializable dict: the definitions, inputs, `history_K`, `k_hot_over_k_iso_minus_1`, the temperatures, the balance checks, `flux_change_over_max`, `flux_change_pointwise`, and the environment |

`ValueError`, each naming its cause: a system that is not a flowing
`NoiseSystem` (a stagnant system has no salt flow to remove the heat); an
unknown `control`; `control='power'` without `k_target` or
`power_bracket_W`, or either given with `control='k'`; non-finite inputs;
`tol_K <= 0`; `max_iter` not an integer of at least 1; `rho >= 1` at
power; `hA = 0` with `gamma < 1`; a negative `sigma_a`, a negative
`nu_sigma_f`, or a non-positive production from D1; no convergence; a
bracket without a sign change; and every refusal of
`surrogate.lambda_mode`.

The medium's per-group arrays (`D`, `v`, `sigma_a`, `nu_sigma_f`, each
length `G`) reach `surrogate.lambda_mode` as `(G, n)` when `G = n >= 2`,
where a 1-D length-`n` array is ambiguous to its per-cell layout, and as
given otherwise (`_eigen`, with `G != n` unchanged bit for bit).

### 1.3 Judgment calls made at implementation

Four choices the card did not fix; each is stated as made.

1. `rho` is formed in real arithmetic (the real part of the loop entry
   divided by the real flow rate). The first version divided in complex
   arithmetic, which rounds `r_T = 1` to `1 - 2^-53` and missed the refusal
   of check SS-6; the correction changed no criterion.
2. `hA = 0` with `gamma < 1` is refused at any power, including zero,
   following the card's wording; `hA = 0` with `gamma = 1` is accepted
   (no heat reaches the graphite; `Gamma = T`).
3. `rho >= 1` refuses a nonzero `inlet_offset_K` at zero power too, since
   the offset would be returned without bound; with zero offset and zero
   power the isothermal short-circuit is returned.
4. The stored temperatures come from the last pass's `p_j` (D4, last
   sentence), not from a further pass.

The tests add that `history[-1]` is the largest change of salt and
graphite together, and that `r_T` is ignored on an open inlet.

### 1.4 Results

The checks SS-1 to SS-7 were fixed in the card before the first result.
No bound was changed after a result. One check design was: SS-5's
bracket of 0.5 to 1.5 `P0` has `P0` at its midpoint, so the tests also use
the bracket 0.6 to 1.7 `P0`, which does not; the value below is for the
card's bracket. Fixtures: AP-M, the P5c 235U numbers
(`L` = 170.027 cm, `D` = 1 cm, loop 16.73 s, `Wc` = 3.6e5 W/K, `hA` =
3.6e4 W/K, `gamma` = 0.934, `r_T` = 0, `P0` = 8 MW; the card's Design
paragraph lists them), and AP-D, AP-M with density channels. Values are from
the first evaluation on owl (SkylakeX, six threads; scripts and records
under `00runs/tmp/TASK-20261111-01/P1/implementer/1/gates/`, scratch
records, not a run of record). A Haswell run of the tests on a cluster
worker repeats them
(`00runs/necluster_pytest_2026-11-13_atpower-p1-ta1-margins/outputs/margins.json`).

| Check | Bound | Value (owl) |
| --- | --- | --- |
| SS-1 zero power, zero offset against `time_domain` `fv_critical`: `k_hot`, `phi0`, `nu_crit` | bitwise; all temperatures 0.0 | bitwise equal at AP-M 64 and 256 cells and fixture C2 |
| SS-2 uniform limit, 10 K and -25 K, AP-M 256 cells: `k` ratio, flux, `nu_crit` | 1e-13, 1e-12, 1e-13 | worst 1.78e-15, 3.49e-15, 1.91e-15 |
| SS-3 heat the salt carries out against `P0` (relative) | 1e-13 | worst 4.4e-16 |
| SS-3 graphite balance (relative to the largest) | 1e-12 | worst 2.9e-16 |
| SS-3 `sum p - 1` | 1e-13 | worst 5.6e-16 |
| SS-3 last change (K) | 1e-10 | worst 7.9e-11 (AP-M, 8 nodes, 8 MW) |
| SS-3 passes at 8 MW | at most 12 | at most 8 (AP-M, 4 nodes) |
| SS-4 node temperature against the exact node-wise state, 8 MW, 4 and 8 nodes, 64 / 256 cells | 1.0e-2 K / 2.5e-3 K | 6.96e-3, 8.18e-3 / 1.82e-3, 2.10e-3 K |
| SS-4 `k_hot/k_iso` against `s_iso/s` | 2e-6 / 5e-7 | 4.90e-7, 5.26e-7 / 1.04e-7, 1.12e-7 |
| SS-4 node power fractions | 3e-4 / 8e-5 | 7.32e-5, 5.20e-5 / 1.99e-5, 1.35e-5 |
| SS-4 exact 4-node temperatures against the planner's probe | 1e-5 K | 3.4e-7 K |
| SS-5 `control='power'` returns `P0` (relative), 1 and 8 MW, bracket 0.5 to 1.5 `P0` | 1e-9 | 2.14e-13, 4.55e-14 |
| SS-5 loop `T_in` against `(0.5 P0/Wc + offset)/0.5`, offsets 0 and 5 K | 1e-12 | 1.6e-16, 0.0 |
| SS-6 refusals | each a `ValueError` naming its cause | 13 of 13 |

All of SS-0 to SS-6 pass. The 64- to 256-cell error ratios, reported and
not judged, are 3.8 to 3.9 (temperature), 4.7 (`k`), and 3.7 to 3.8 (power
fraction). The workflow commands (four `run_case`, V5 and V9 of
`run_tfm`, five `run_noise`, `verify_review`) exit 0 on the base and on the
tip, and the 12 `.npz` outputs have equal members except `source_sha256`
(`.../implementer/1/r2/compare.json`).

Margins. Three kinds of reading are tight and are stated as such.

1. SS-4's temperature bound was set from the planner's probe, which judged
   the salt only (3.1e-3 K at 64 cells and 7.9e-4 K at 256, about 3x
   inside the bounds). The check as written judges "the largest node
   temperature difference", and the graphite is the larger: with it
   included the margin is 1.22x at 64 cells and 1.19x at 256 (Haswell
   values 8.18e-3 K and 2.10e-3 K; the owl values are the same to three
   digits). The salt-only values 3.09e-3 K and
   7.94e-4 K reproduce the probe. The two kernels agree and the error
   falls by about 3.9 from 64 to 256 cells, so it is a discretization
   difference between the finite-volume and the exact node-wise state, not
   roundoff. The card's node temperature covers salt and graphite, and the
   test judges both and passes, with the margin above. The bound was not
   changed; the 1.22x and 1.19x figures are a reading made after the run
   of a bound that was not re-set. The `k` and power-fraction margins are
   3.8x to 4.5x
   (Haswell).
2. SS-3's last change (7.9e-11 K against 1e-10, margin 1.27x) and pass count
   (8 against 12, margin 1.5x) are values of the stopping rule, not
   roundoff: the rule stops at the first pass below `tol_K`, so the last
   change lies below it by construction, and by a factor that varies over
   the cases (0 to 7.9e-11 K here).
3. The roundoff-level checks have margins of 76x (SS-3 node balance
   1.3e-14 against 1e-12) to 4535x (SS-5 loop inlet), all Haswell values.

SS-7, reported and not judged (AP-M, 512 cells, one node per cell,
first run on owl):

| `P0` (MW) | flux change, over the largest | flux change, pointwise | `k_hot/k_iso - 1` | outlet (K) | largest graphite (K) | passes |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 1.08e-3 | 2.43e-3 | -3.743e-4 | 2.778 | 4.596 | 5 |
| 5 | 5.38e-3 | 1.22e-2 | -1.872e-3 | 13.889 | 22.94 | 7 |
| 8 | 8.60e-3 | 1.95e-2 | -2.997e-3 | 22.222 | 36.67 | 7 |

The flux change is the change of `phi0` against the isothermal flux, each
at unit production of its own critical system; "pointwise" matches the
production under the isothermal critical `nu_sigma_f` and takes the
largest relative difference.

Cross-run: the phase's test module and the kernel-aware set ran on both
kernels (native on owl, Haswell on a cluster worker): 581 tests, 70
skipped, no failure on either leg, with the equivalence record PASS
(`00runs/necluster_cross_TASK-20261111-01_P1_test-author_1/atpower-p1-ta1-cross.cross.json`).

### 1.5 Limits

1. Flowing systems only; one salt speed; uniform reference media; the
   per-cell cross sections vary only through the node temperatures.
2. Tested for one group, plus one two-group test
   (`test_two_group_scatter_against_reference`). That test checks the
   solver against the test module's own finite-volume fixed point (the same
   Picard iteration on `lambda_mode`), not against an independent
   two-group node-wise reference. The smoke run of fixture C3 (two nodes:
   the zero-power state bitwise against `time_domain`, 8 MW converged in 7
   passes with balances at roundoff) is not of record.
3. A loop is the real part of the steady return only: the imaginary part
   of a `PlantReturn`'s zero-frequency transfer is discarded, and no test
   covers a plant. With `control='power'`, `brentq` returns one root inside
   the bracket; a positive temperature coefficient is accepted, `k_hot(P)`
   need not then be monotonic, and another power root can lie in a wider
   interval. A Picard map that is not a contraction is refused only as
   "not converged".
4. The control is the common factor of D2 (OQ-2); the other two controls
   are not implemented.
5. Decay heat is optional and is in section 4 (without it, none). The
   noise kernel about the state is section 2; `feedback.kernel` still
   linearizes about the isothermal medium.
6. The state is on the finite-volume discretization; the exact node-wise
   reference differs from it by the amounts of section 1.4 and was run at
   4 and 8 equal nodes of AP-M only. The node value is the outlet value
   (D3), so on a linear rise it sits half a node above the node mean: at
   8 MW the whole rise is 22.222 K (SS-7 table). The power of AP-M is
   not uniform: four equal nodes rise by 3.25, 7.82, 7.85, and 3.30 K,
   and the outlet sits 1.1 to 4.1 K above the node mean (2.14, 4.13,
   3.72, 1.13 K; from the test reference `fv_state`, not of record). The
   continuum outlet field is approached only as the nodes shrink, that is
   with `nodes='cells'` under mesh refinement.

## 2. The noise kernel about the at-power state (phase P2)

`feedback.kernel` linearizes about the medium it is given (the
isothermal critical one, `feedback` section 3, D5). `at_power.kernel`
linearizes the same closed loop about the state of section 1: the
per-cell cross sections, the flux, and the node temperatures that
`at_power.solve` returned. `feedback.py`, `noise_sim.py`, and
`time_domain.py` are unchanged.

Code: `src/msrnoise/at_power.py`, commit `375e746` (branch `atpower-p2`,
base master `b2de979`; 455 lines added, 4 removed, the only file
changed). The tests are in `tests/test_at_power_kernel.py`; their mutant
matrix is not described here. The module has no command,
schema, or YAML case, and `run_noise` does not call it.

### 2.1 Definition (D-items of the kernel)

The kernel is the closed loop of `feedback` (its D6 block) with every
ingredient taken at the state. Unknowns are `z = (dx, theta)`, `dx` the
`noise_sim` state (fluxes and precursors per cell) and `theta = (T,
Gamma)` the node salt and graphite temperatures in K. For each frequency
`omega` the block is

    Z(omega) = [[A, B_T], [-P, T(omega)]],   Z z_m = (b_m, b_T,m).

1. `A(omega)` is `flowing.coupled_block_arrays` on the state's per-cell
   `sigma_a` and `nu_crit` (the call `flowing.coupled_block` makes, on
   per-cell values). It is not the uniform critical medium's block.
2. `B_T` is the response of the neutron rows to a temperature change,
   from the state flux `phi0` and the channel derivatives `d_X`
   (`feedback.channels.derivatives`): the `sigma_a` derivative as it
   stands, the `nu_sigma_f` derivative divided by `k_hot` (the control
   factor of section 1.1, D2, held fixed), with the prompt and the
   precursor births of a fission change (D1 prompt-only rule).
3. The power map `P` has the rows `nu_crit,i dx_i / Pi0`, `Pi0 = sum
   nu_crit phi0 dx` of the state (close to 1). The direct power term `e`
   of a fission change uses the state `phi0` and the same derivative.
4. The thermal rows `T(omega)` use the rates of `feedback` at the state's
   own power `state.power_W` (the solved power for `control='power'`).
5. A relative mode amplitude is scaled by the state's per-cell critical
   cross section (`sigma_a` for absorption, `nu_crit` for fission), not
   by the uniform reference value. An absolute amplitude in `1/cm` and a
   source term are as in `noise_sim`. A relative amplitude on a group
   whose per-cell value is zero in some cell raises.
6. Detectors and the `'own'` normalization read `y0` from the state flux.
7. `K_open` is the open-loop kernel solved on the state's own block `A`
   (no thermal coupling); it is 0 for an inlet-temperature mode.

At zero power and zero offset the state is the isothermal
finite-volume-critical state (section 1.1, D4). `B_T` does not vanish
there (AP-M, 32 cells, `P0` = 0: 448 nonzeros, largest 7.97e-7); the
coupling rows `-P` vanish, while the direct terms `e` are nonzero
(largest 8.7e-5 per K on the same case) and enter only through the
thermal rates `power_salt` and `power_graphite`, which are exactly 0
there. Hence `theta` is exactly 0 and the kernel must equal
`noise_sim.kernel` on the `fv_critical` system of `time_domain` (check
AK-1 below).

### 2.2 API

```python
from msrnoise import at_power
out = at_power.kernel(state, modes, detectors, omega_rad_s,
                      route='augmented', return_states=False)
blk = at_power.augmented_block(state, omega, modes=None)
```

`kernel` returns the keys of `feedback.kernel` (`omega_rad_s`, `f_hz`,
`K` of shape `(F, D, M)`, `y0`, `backward_error`, the band and advected
flags, `orientation`, `units`, `modes`, `detectors`, `system`,
`conventions`, `dT_salt` and `dT_graphite` `(F, M, n_T)`, `dT_outlet`,
`power` `(F, M)` as `dP/P0` of the whole core, `thermal_backward_error`,
`thermal_above_omega_res` with `thermal_omega_res`, `feedback`,
`response`, `record`) and adds `K_open` `(F, D, M)`. With
`return_states=True` it also returns `states` `(F, M, N + 2 n_T)` (each
mode's `z` as the route solved it) and `delta_phi_open` `(F, M, G, n)`,
the open-loop flux response on the state's block (0 for an inlet mode).
`record` gives the route, the linearization text, the state summary, and
the environment.

`augmented_block` returns the csc matrix `matrix` (square, `N + 2 n_T`)
with its parts `A`, `B_T`, `coupling` (the `-P` rows), `T`, and
`power_map`; with `modes` it adds `rhs` `(M, N + 2 n_T)` and
`mode_names`.

Routes (the names of `feedback.ROUTES`): `'augmented'` (of record) does
one `splu` of `Z` per frequency, solves every mode, and refines once on
the same factors (with decay heat, by two steps with a double-double
residual, section 4.7); `'loop'` factors the open-loop block `A`, forms `X_T =
A^-1 B_T` and the dense `S = T + P X_T`, and solves `theta = S^-1 (b_T +
P X_m)`, `dx = X_m - X_T theta`. `backward_error` is componentwise
against the augmented block for both routes.

`ValueError`, each naming its cause: a state that is not an
`AtPowerState`; `omega <= 0` (or not a nonempty 1-D real array); an
unknown route; duplicate mode or detector names; a relative amplitude on
a group with a zero per-cell cross section; and the refusals of the mode
and detector builders. An inlet-temperature mode is accepted on every
state.

### 2.3 Results (AK-0 to AK-6)

The checks were fixed in the card before the first result. Values are
from the first evaluations on owl (SkylakeX, six threads; scripts and
records under `00runs/tmp/TASK-20261111-01/P2/implementer/1/gates/`,
scratch records, not runs of record). AK-1 was changed twice after its
first result by owner rulings (2.4); the other checks were not changed.
Fixtures: AP-M (section 1.4), AP-D (AP-M with density channels), and
fixture C2, with the modes and detectors of
`feedback_exact.fixture_modes` and `fixture_detectors`.

| Check | Bound | Value (owl) |
| --- | --- | --- |
| AK-0 `git diff --stat` | only `at_power.py` | `at_power.py` only; 12 workflows bitwise against `b2de979` |
| AK-1 at zero power, 50-digit comparison, `at_power` route A | `10 kappa_1 eps` | worst 1.44e-10 (bound 1.49e-7, margin 1.04e3 at least) |
| AK-1 the same, `noise_sim` | `10 kappa_1 eps` | worst 1.77e-10 (bound 1.02e-7, margin 577 at least) |
| AK-1 unrefined solve against `noise_sim`, AP-M nodes 1 | bitwise | bitwise |
| AK-1 the same, AP-M `'cells'` | `10 kappa_1(Z) eps` | worst 2.08e-10 (margin 491 at least) |
| AK-1 the same, C2, both node choices | `10 kappa_1(Z) eps` | worst 5.8e-12 and 2.1e-12 (margins 2.6e4 and 7.0e4 at least) |
| AK-1 `K_open`; temperatures | bitwise; exactly 0 | bitwise; 0.0 on all 20 points |
| AK-2 `delta_phi_open` against the exact reference, 128 / 256 cells | 2e-2 / 1e-2 | 5.35e-3 / 2.68e-3 (both at 0.1 rad/s) |
| AK-3a AP-M, inlet mode: `power`, `dT_outlet` (relative real part) | 1e-6 | 7.8e-13, 7.1e-12 |
| AK-3a `abs(Im)/abs(Re)`: `power`, `dT_outlet` | 1e-4 | 3.4e-6, 2.8e-5 |
| AK-3b AP-M with `r_T` = 0.5: the same | 1e-6; 1e-4 | 2.6e-11, 4.0e-10; 1.8e-6, 2.6e-5 |
| AK-3c AP-D, relative absorption: `power` | 1e-5 | 3.4e-10 |
| AK-4 continuity to D5, coefficients times 1e-6, 256 cells: `K`, `power`, `dT_outlet` | 1e-5 | worst 2.1e-9, 2.1e-9, 6.6e-8 |
| AK-5 route A, state and `K`, against `C kappa_1(Z) eps` | 1 | worst 3.4e-5 of the bound |
| AK-5 route `'loop'` against RT-1's loop bound | 1 | worst 5.4e-5 of the bound |
| AK-5 backward error of route A | 1e-10 | at most 2.9e-16 |
| AK-6 refusals | each a `ValueError` naming its cause | all pass; inlet mode accepted on open inlet, `r_T` = 0.5, and `control='power'` |

The default test leg judges AK-1's 50-digit items on AP-M at 64 cells and
its exact items on AP-M at 256 cells and C2; the 50-digit and `kappa_1`
items on AP-M at 256 cells and on C2 (the card's AK-1 meshes) run only with
`MSRNOISE_ATPOWER_FULL=1`. The values above come from owl runs of all four
configurations, not from the default leg.

Sources: AK-1 `gates/ak1_r3.json` and `ak1_r3.log`; AK-2 `ak2.json`
(no frequency refused); AK-3 `ak3.json`; AK-4 `ak4.json`; AK-5
`ak5.json` (AP-M and AP-D, nodes 1 and `'cells'`, `r_T` 0 and 0.5, the
four `RT_OMEGA` of `tests/test_feedback_routes.py`); AK-6 `ak1_ak6.json`;
AK-0 and the workflows `wf/compare.json` (four `run_case`, V5 and V9,
five `run_noise`, `verify_review` exit 0; the 12 `.npz` outputs equal
except `source_sha256`). The loop route's backward error is larger
(at most 3.3e-12, `ak5.json`), as `feedback`'s section 8 reports for
that route; the 1e-10 bound applies to route A. AK-3 is at
omega = 1e-7 rad/s, 128 cells, nodes per cell, against central
differences of `control='power'` solves at fixed `k_hot` (steps 0.05 K,
and 1e-6 relative in `sigma_a` for 3c).

### 2.4 Decisions after the results (owner rulings of 2026-11-14)

AK-1 as written in the card: `K` of `at_power.kernel` against
`noise_sim.kernel` within 1e-10 (largest difference over the largest
`|K|`, per frequency), at zero power, on AP-M with 256 cells and
fixture C2, nodes 1 and `'cells'`, omega in {1e-2, 0.1, 1, 10, 1e2}
rad/s. These were not preregistered refinements; both rulings follow
failures.

1. First result (`ak1_ak6.json`, kept): AP-M, 256 cells, fails at
   omega = 1e-2 rad/s only, 1.82e-10 (nodes 1) and 1.69e-10 (`'cells'`)
   against 1e-10; 0.1 rad/s 4.8e-11 and 5.0e-11; C2 worst 9.6e-11.
   Temperatures were exactly 0 and `K_open` bitwise equal. A diagnostic
   (not of record, `diag_ak1_exact.json`) found the gap to be route A's
   one refinement step, and against a 50-digit solve of the same
   discrete system `noise_sim`'s own answer is off by 1.77e-10 while
   `at_power`'s is 1.6e-12 to 2.4e-11. `kappa_1` of the block is 4.6e7
   at 1e-2 rad/s, so `C kappa_1 eps` with C = 10 is 1.0e-7: the 1e-10
   bound lies below the reference's own roundoff at the 1/omega pole
   (NRH 41). The phase stopped for the owner's ruling.
2. Ruling 1, "Judge vs 50-digit solve": AK-1 compares both kernels, the
   route-A kernel and `noise_sim`, with an extended-precision solve of
   the same discrete system, bound `C kappa_1 eps`, C = 10, per
   frequency; the bitwise check of the unrefined route against
   `noise_sim` is kept. Result (`ak1_r2.json`, kept): every 50-digit
   comparison passes (route A worst 1.44e-10 against 1.49e-7, margin
   1.04e3 at least; `noise_sim` worst 1.77e-10 against 1.02e-7, margin
   577 at least). The kept bitwise item, unrefined augmented solve equal
   to `noise_sim`, failed on three of four configurations (it holds on
   AP-M nodes 1 only; AP-M `'cells'` differs by 2.1e-10 at 1e-2 rad/s,
   C2 by at most 5.8e-12). The earlier claim that it held in general had
   been checked for nodes 1 only. The cause is the `splu` column
   ordering: SuperLU orders the columns of `A` differently inside the
   larger augmented matrix. C2 has the same layout as AP-M (one group,
   one node, thermal columns last).
3. Ruling 2, "Bitwise for 1 node; else C kappa_1 eps". Its option text
   was: "Keep the bitwise check where the augmented system has the same
   structure (nodes 1); for more nodes compare the unrefined solve with
   noise_sim within C·κ₁·ε (C = 10). The 50-digit comparison stays the
   judged accuracy test." C2 nodes 1 does not hold the bitwise item (it
   differs from `noise_sim` by 5.8e-12, 3.9e-5 of the bound), although
   C2 has the same layout as AP-M. The owner then
   clarified, on 2026-11-14: "Bitwise only where it holds". The bitwise
   check therefore applies to AP-M nodes 1; every other configuration,
   C2 nodes 1 included, is judged within `C kappa_1(Z) eps`, C = 10.
   The 50-digit comparison stays the judged accuracy test. Result
   (`ak1_r3.json`): all 20 points pass, with the margins in the table
   above.
4. What the rulings widened. The route comparison against `noise_sim`
   was 1e-10 and is now `C kappa_1 eps`, 1.0e-7 at 1e-2 rad/s on AP-M
   with 256 cells, so a difference in the augmented block, other than on
   AP-M with one node, of relative size above 1e-10 and up to the
   per-frequency `C kappa_1 eps` (1.35e-9 to 1.49e-7, `ak1_r3.json`) now
   passes AK-1 where 1e-10 would have caught it. On AP-M with one node
   the comparison is bitwise, and `K_open` stays bitwise against
   `noise_sim` on all 20 points, so a difference in the open block is
   still caught.
5. Options put to the owner besides the chosen ones (recorded on the task
   card TASK-20261111-01, 2026-11-14). Ruling 1: keep
   `noise_sim` as the reference and replace 1e-10 by
   `C kappa_1 eps`; exclude 1e-2 rad/s and state it. Ruling 2: drop the
   bitwise item. Clarification: bitwise for every one-node case, which
   would have failed AK-1 on C2 at 5.8e-12.

### 2.5 Judgment calls at implementation

The card does not fix these six choices; each is stated as made.

1. No zero short-circuit: at zero power the chosen route still runs.
   `B_T` is not zero there (448 nonzeros, largest 7.97e-7, AP-M, 32
   cells); the coupling rows `-P` and the thermal rates that multiply `e`
   are, so `theta` is 0. `e` itself is nonzero (largest 8.7e-5 per K on
   the same case) but does not enter the response. This is why AK-1
   compares solves: it tests the solve, not `B_T`, `e`, the power map, or the
   thermal rows. No check AK-1 to AK-6 judges `B_T` or the thermal rows at
   omega of 1e-2 rad/s or above (AK-3 does, at 1e-7 rad/s only; AK-4's
   coefficients times 1e-6 leave a `B_T` error of that order inside its
   bound). The structural test `test_block_matches_own_assembly`
   (frequencies 1e-2 and 1.0 rad/s, cases up to 8 MW) does.
2. The thermal rates use the state's solved power `P0`, through a copy of
   the thermal model.
3. Absolute (`1/cm`) and source terms use `noise_sim`'s own forcing on the
   system with the state's `phi0`.
4. A zero per-cell cross section in a weighted group refuses a relative
   amplitude, whatever the shape (AK-6); use an absolute amplitude there.
5. AK-3c reading: the AP-D density channels are rebuilt on the replaced
   system (`dataclasses.replace` with `sigma_a` scaled by 1 +- 1e-6),
   since AP-D is defined from its system. The other reading, channels
   left as built on the unreplaced system, gives 1.1e-3 relative
   (`ak3.json`, `diagnostic_channels_not_rebuilt`); it is a diagnostic,
   not judged.
6. AK-5 is run at `r_T` = 0 (AP-M as defined) and 0.5 (RT-1's default),
   on both node choices.

### 2.6 Limits

1. Flowing systems only; one salt speed; the per-cell values vary only
   through the node temperatures.
2. Tested for one group and for the two-group fixture tN2. The response is first order in the mode
   amplitude.
3. The 1/omega pole: near criticality the bound of AK-1 is `C kappa_1
   eps` (about 1e-7 at 1e-2 rad/s on AP-M, 256 cells), not 1e-10.
4. The kernel is not in `run_noise`; `feedback.kernel` and its D5
   default are unchanged, and the two kernels agree at zero power
   within the bounds above and at 1e-6 of the coefficients within
   2.1e-9 (AK-4, `K`).
5. Decay heat is optional and is in section 4 (without it, none).
6. No comparison with an OpenMC model, and no `PlantReturn` test.

## 3. Decay-heat data (phase P3)

Phase P3 of card TASK-20261111-01 derives decay-heat families, the heat
released by the decay of fission products after a fission, from the
pinned ENDF/B-VII.1 thermal PWR depletion chain. Code: `tools/decay_heat.py`
(standalone, imports the helpers of `tools/gamma_chain.py` and
`tools/tfm_provenance.py`, never `msrnoise`; arguments in docs/reference/gamma.md,
"Decay-heat families (`tools/decay_heat.py`)"; `--help` on each
subcommand). Commits on branch `atpower-p3`: `bfa1bd0` (tool) and
`1206eac` (fit mask of the owner ruling of 3.4, and the two YAMLs). The
tool of `1206eac` has sha256
`a10595bd0e72793d1dba60fdbc1d86c3f9da2ca3b3e90b0851ab102438519e5f`.
Every number below is read from the records
`00runs/decay_heat/2026-11-13/` (owl, OpenMC `0.16.1.dev53+g1f95c65b9`,
numpy 2.5.3, scipy 1.18.1, SkylakeX kernel, 50-digit decimal arithmetic
for the exact terms): `*-exact`, `*-lump`, `u233-check` are the first run
under the preregistered rule (suffix-free directories), `*-exact-r2`,
`*-lump-r2`, `*-check-r2` the run under the ruling of 3.4. The `-r2`
records ran at `repo_head` `bfa1bd0` with the mask change of `1206eac`
uncommitted (`repo_dirty` true); their `tool_identity.sha256` equals that
of the committed tool above. The exact terms (`exact.json`) are
byte-identical between the two runs.

### 3.1 Definitions

Burst of one thermal (0.0253 eV) fission of U-235 or U-233. The chain's
independent fission yields at exactly that tabulated energy (no
interpolation) give the initial inventory `N_0`, and decay alone carries it,
`N(t) = exp(D t) N_0`, `D = openmc.deplete.Chain.decay_matrix`. The decay
energy released per second is

    E(t) = sum_j lambda_j eps_j N_j(t),

`lambda_j = ln 2 / T_j`, `eps_j` the chain's `decay_energy` of nuclide `j`
(eV per decay: the light, electromagnetic, and heavy average energies;
neutrinos excluded). On the relevant set of nuclides `gamma_chain.exact_terms`
gives, in 50-digit decimal arithmetic,

    E(t) = sum_i A_i exp(-lambda_i t),    F(s) = sum_i A_i/(lambda_i + s),

with `A_i` in eV s^-1 per fission at `t = 0`. `F(0) = sum_i A_i/lambda_i`
is the decay energy per fission at equilibrium (eV), and a family set is
a lumped `(lambda_k, A_k)` with `A_k >= 0`. The power fraction of family
`k` is `(A_k/lambda_k)/Q`, `Q` the library's recoverable energy per
fission at 0.0253 eV (`openmc.data.FissionEnergyRelease.recoverable`).
Capture heating is not in `Q`, so it is outside this model.

The tool refuses a chain with an equal decay constant on a decay path (a
`t exp(-lambda t)` term) or a cycle (exit 2).

### 3.2 Checks and values

| Check | Bound | U-235 | U-233 |
| --- | --- | --- | --- |
| DHD-1 exact terms against `CRAM48` bursts, `t = 10^k` s, `k = -2..6`, judged where `E(t) >= 1e-6 E(1e-2 s)` (8 of 9 points) | 1e-8 relative | 5.447e-15 | 3.061e-15 |
| DHD-1, all 9 points (reported) | none | 1.115e-14 | 7.329e-15 |
| DHD-2 `F(i omega)` of the terms against the sparse solve of `(i omega I - D) x = N_0`, `omega = 10^k`, `k = -8..2` | 1e-9 relative | 1.596e-16 | 2.044e-16 |
| DHD-3 lumped set, `abs(F_lump - F)/F(0)` on `omega = 10^(-6 + m/10)`, `m = 0..70`, `q = 6` | 5e-3 | 1.114e-3 | 1.464e-3 |
| DHD-3 inventory `sum A_k/lambda_k` against `F(0)` | 1e-3 relative | 1.13e-15 | 1.77e-16 |
| `check` on the shipped YAML (21 items, includes DHD-3 re-judged) | all pass | 21 of 21 | 21 of 21 |

DHD-1's `CRAM48` reference is the whole chain, one burst from `t = 0` per
time; its mask is G3a.1's rule as ruled on 2026-10-25
([GAMMA_NOISE.md](GAMMA_NOISE.md), 9.4). The rows are from
`*-exact-r2/dhd1.json`, `dhd2.json`, `*-lump-r2/dhd3.json`, and
`*-check-r2/check.json`. The 21 items are those of the records. Since
TASK-20261126-01 P2 (`bb18b671`) `check` also judges
`lumping.exact_json_sha256` against `--exact-sha256` and each
`half_life_s` against `gamma_chain.lump_grid(q_per_decade)`, which makes
23 items. That item also requires `q_per_decade` to equal the q that
`lump` selects on the exact record (first passing of 6, 8, 12, recorded
as `selected_q`; a non-candidate q or a raising lumping fails it).
The shipped U-235 YAML against `u235-exact-r2` gives 23 of 23 in
a scratch run, not of record, and the records above were not regenerated.
A non-positive decay constant now fails its item and ends the check with
the record written (exit 1). Before, a zero constant exited 2 (division
in the power fractions, no record) and a negative one exited 1 with the
record, with five items failed (a probe on the U-235 YAML, not of record). The exact terms number 841 (U-235) and 869
(U-233) (`dhd3.json`, `exact.terms`). The worst DHD-3 frequency is 1e-6
rad/s in every candidate.

Candidates for the lumped set (half-lives `10^(k/q)` s, `q` per decade,
tried in the order 6, 8, 12; the first that passes is of record), worst
`abs(F_lump - F)/F(0)` (bound 5e-3):

| Parent, mask | q = 6 | q = 8 | q = 12 |
| --- | --- | --- | --- |
| U-235, 1e-6 (original rule) | 1.938e-2 (fails) | 1.650e-2 (fails) | 5.265e-3 (fails) |
| U-235, 1e-8 (ruling) | 1.114e-3 (selected) | 2.846e-4 | 4.016e-4 |
| U-233, 1e-6 (original rule) | 4.947e-3 (passes) | 4.337e-3 | 3.017e-3 |
| U-233, 1e-8 (ruling) | 1.464e-3 (selected) | 2.704e-4 | 9.149e-4 |

The U-235 `q = 12` failure under the original mask depends on the solver:
the review's BVLS (`scipy.optimize.lsq_linear`) fit of the same problem gives
4.055e-3, inside the bound; the recorded `nnls` value 5.265e-3 is the
preregistered result and stays the one of record (review, REV-75f01c6-04).

Source: `*-lump/dhd3.json` and `*-lump-r2/dhd3.json`. The set of record has
37 families for each parent (half-lives 3.16e-2 s or 0.1 s to 1e7 s). The
time-domain measure of G3a.2 (reported, 2e-2 quoted) reads 2.131e-4
(U-235) and 9.534e-5 (U-233) at the selected set.

### 3.3 Readings (DHD-4, reported, not judged)

| Quantity | U-235 | U-233 |
| --- | --- | --- |
| `F(0)` (MeV) | 13.1365 | 10.5452 |
| Library betas plus delayed photons (MeV) | 12.8300 | 10.1700 |
| `F(0)` over that sum | 1.0239 | 1.0369 |
| Photon part of `F(0)` (MeV) | 5.8110 | 4.8793 |
| Photon part over the library's delayed photons | 0.9180 | 0.9739 |
| `Q` (MeV) | 193.405 | 191.041 |
| `F(0)/Q` | 0.067922 | 0.055199 |
| Share of `F(0)` from emitters with `T_1/2 >= 1e12` s | 2.92 % | 3.02 % |

Source: `*-exact-r2/dhd4.json` (the share is summed from
`share_per_half_life_decade.by_emitting_nuclide`, decades 12 and above; the
card quotes 2.9 % for U-235). The total energy with neutrinos, kept
as a contrast, is 202.155 MeV (U-235). The planner's earlier probes (12.925
MeV, 0.0668, and 10.373 MeV, scratch and not of record) were expectations
only; the records differ from them by 1.6 % (`F(0)` of U-235) and 1.7 % (U-233).

`abs(F)/F(0)` and its phase for U-235 at the angular frequencies of the
card (`transfer` in `dhd4.json`):

| omega (rad/s) | 1e-8 | 1e-6 | 1e-4 | 1e-3 | 1e-2 | 0.1 | 0.25 | 1 | 10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `abs(F)/F(0)` | 0.9610 | 0.9228 | 0.8079 | 0.6547 | 0.4851 | 0.2628 | 0.1754 | 0.07600 | 0.01136 |
| phase (deg) | -0.263 | -1.343 | -5.798 | -10.28 | -18.06 | -35.18 | -45.88 | -62.11 | -80.62 |

The U-233 values are in the same file. A heat share of 54 % of `F(0)` of
U-235 comes from emitters of half-life below 100 s and 46 % from longer
ones (`by_emitting_nuclide`, decades below 2 and from 2 up).

The long-lived part matters for a steady-state source: the heat per fission
at equilibrium counts emitters whose inventory takes years to reach
equilibrium. Section 4 of this document (a later phase) takes the
irradiation history (OQ-6): every family is at equilibrium with the
fission rate, and the table above shows how much that assumption carries.

DHD-5, the burst curve beside a tabulated standard (ANSI/ANS-5.1), was not
run: the standard is not obtained (owner question OQ-7, default holds), and
the library's betas plus delayed photons above are the outside check.

### 3.4 Decision after the results: the NNLS time mask

The tool's lumping is `gamma_chain.lump_nnls` with one bin (the decay-energy
column), in which the NNLS rows are the grid times `10^(-2 + m/20)` s where
`E(t)` is at least a fraction of `E(1e-2 s)`.

1. Original (preregistered): the `gamma_chain` default, 1e-6. Result: U-235
   failed DHD-3 at every candidate (1.938e-2, 1.650e-2, 5.265e-3 against
   5e-3, worst at 1e-6 rad/s); U-233 passed at `q = 6` (4.947e-3, within
   1 % of the bound). The mask drops the rows after 1.41e5 s, so the fit does not
   see the long-lived tail and misses `F` below about 3e-6 rad/s (diagnostic
   values, not of record).
2. Decision (owner, 2026-11-13, "(a) Mask 1e-8"): the decay-heat tool's fit
   keeps time rows down to 1e-8 of `E(1e-2 s)`; both parents are rerun with
   the same candidates (6, 8, 12) and the same bound of 5e-3. `gamma_chain`'s
   own use, and G3a.2's mask, are unchanged.
3. Result: the table of 3.2: U-235 selected at `q = 6` with 1.114e-3, U-233
   at `q = 6` with 1.464e-3. The original-rule records stay (`u235-lump`,
   `u233-lump`).

Before the choice the stop report already quoted about 1.11e-3 for U-235
at `q = 6` under mask 1e-8, so 1.114e-3 was known, to three digits, when the
mask was chosen; the choice was not made blind to it. The other options put
to the owner, recorded on the task card (TASK-20261111-01, 2026-11-14),
were the same mask with a time grid extended to 1e9 s, and accepting the
U-235 failure. U-233's preregistered result (4.947e-3 at `q = 6`, a pass)
was replaced by the 1e-8 result; the original records stay.

The refinement is a post-results rule and is not presented as preregistered;
the ruling concerns DHD-3's fit only. DHD-1 and DHD-2 are untouched.

### 3.5 Files, limits

The YAMLs `configs/feedback/decay_heat_u235.yaml` and
`decay_heat_u233.yaml` (the card's names were `decay_heat_235u` and
`decay_heat_233u`; the implementation uses these) (format `msrnoise-decay-heat/1`, keys in the README
entry, signed exponents) are the tracked outputs (owner question OQ-8);
their sha256 are `81a82812d20cf9f87cb996e2e239951faac567621b9c7dcf5527accbcb8f3a73`
(U-235) and
`461ca3a426184002c77df3db7fe62d8d97ff92aa7618690e29f541f3a29881fe` (U-233),
equal to the records `u235-lump-r2` and `u233-lump-r2`. The amplitudes depend
on the OpenBLAS kernel in their last digits (`kernel_dependence` in the
manifest); the files of record are those pinned above and are not
regenerated elsewhere. The numbers are computed from ENDF/B-VII.1 data and
are listed under "Not offered under MPL-2.0" in the README.

Limits:

1. The model is a single burst of one thermal fission; the irradiation
   history, fast and epithermal fission energies, and other fissioning
   nuclides are not covered.
2. `Q` holds no capture heating.
3. The longest-lived family has a half-life of 1e7 s, and the 2.92 %
   (U-235) of `F(0)` from emitters with `T_1/2 >= 1e12` s sits in the
   inventory row of the fit, not in a family of its own. DHD-3 judges only
   from 1e-6 rad/s. Below it the 37 lumped families are off: re-judged by
   the review on the shipped YAMLs, `abs(F_lump - F)/F(0)` is 3.81e-2
   (U-235) and 4.35e-2 (U-233) at 1e-8 rad/s and 2.26e-2 and 2.76e-2 at
   1e-7 rad/s (review `2026-11-13-atpower-p3-claude__claude-opus-5-5-r1.md`,
   REV-75f01c6-01; not a record of the tool), against 1.114e-3 and 1.464e-3
   at 1e-6 rad/s. A use below 1e-6 rad/s must not rely on the families.
4. The families are fitted to the decay-energy column; the photon part is
   reported only (3.3) and is not a separate family set.
5. No external decay-heat standard has been used (DHD-5, OQ-7).

## 4. Decay heat in the kernel and the state (phase P4)

Phase P4 of card TASK-20261111-01 puts the decay heat of section 3 into
the power-to-temperature path: a fraction of the fission energy is
deposited with delay, by families that are either fixed where the fission
happened or carried by the salt through the core and the external loop.
Code: `src/msrnoise/decay_heat.py` (new), `feedback.py`, `at_power.py`,
`time_domain.py`, commit `81a7d54` (branch `decayheat-p4`, base master
`58ee721`). `FeedbackModel` gains `decay_heat` (default `None`); `run_noise`
and its schema get no key. This is a library, with no command. Tests are
a separate commit. P4 is on master (merge `fd36b8b`). The refinement of
the solve was changed afterwards by phase P4-fix1 (on master since merge
`3cf01ad`; commit `2d023d8`, base `7aabfda`; 4.5 item 4 and 4.7). The definitions are the card's D5, fixed before any
result; owner questions OQ-5 (loop-released heat) and OQ-6 (irradiation
history) were not answered separately, so their defaults hold (card entry
of 2026-11-13: "Defaults of the open owner questions hold").

### 4.1 Definitions (D2 and D5)

Harmonic convention exp(+i omega t), `s = i omega`. Family `k`:
decay constant `lambda_k` (1/s), `power_fraction` `f_k >= 0` (equilibrium
decay power over fission power), `carrier` `'fixed'` or `'salt'`,
`return_fraction` `r_k` (salt only; `None` takes the system's),
`salt_power_fraction` `gamma_k` (`None` takes the thermal model's gamma).
The total `f_d = sum f_k` must be below 1; the prompt part is `1 - f_d`.

With `pi(x)` the fission-power density fraction (per cm, summing to 1 over
the core at steady state; production counts every fission, and includes
the feedback's direct term and the mode's direct term) and `h_k` the
family's stored heat per unit `P0`:

```text
salt:  (s + lambda_k) h_k + u dh_k/dx = f_k pi,
       h_k(0) = r_k exp(-(lambda_k + s) tau_L) h_k(L)    (open inlet: 0)
fixed: (s + lambda_k) h_k = f_k pi
```

Salt transport is `gamma_noise._Block` with `'plug_linear'`, the exact
cell transfer of a linearly reconstructed production (NRH 43 of
`docs/NUMERICS_RULES_HISTORY.md`: never the precursors' upwind rows). A
fixed family is the exact local factor `f_k lambda_k/(lambda_k + s)` on the
node's power, with no unknowns. The heat deposited in node `j` is

```text
q_j = (1 - f_d) pi_j + sum_k lambda_k * integral over node j of h_k dx
```

the prompt part split into salt and graphite by gamma and family `k`'s part
by `gamma_k`. In `feedback.kernel` and `at_power.kernel` the thermal rows
take this deposited power in place of the fission node power. `power` stays
the fission power `dP/P0`; the new output `deposited_power` is `dP_dep/P0`,
the power deposited in the core.

Steady record (DC): the core-deposited fraction `c = sum_j q_j`, the
loop-released fraction `l = sum_k u h_k(L) (1 - exp(-lambda_k tau_L))`, and
the discharged fraction `d = sum_k u h_k(L) exp(-lambda_k tau_L)
(1 - r_k)`, with `c + l + d = 1`. For an open inlet `l = 0` and `d` is all
the outlet heat `u h_k(L)`. The loop-released heat is recorded and is not
returned to the core inlet (OQ-5); the alternative, adding it to the
returning salt as `Q_loop/Wc` ahead of the return fraction, is not
implemented. Every family is at equilibrium with the fission rate (OQ-6).

At-power state (D2 kept, D3 extended). The control is unchanged: the
common factor `1/k_hot` on every `nu_sigma_f`, and the family production
is built from the critical cross section `nu_crit` and the state's flux,
not from the reference `nu_sigma_f`. The steady thermal field takes the
deposited node power at every Picard pass,

```text
T_j = T_{j-1} + P0 q_j/Wc,   Gamma_j = T_j + P0 q^g_j/(w_j hA),
T_in = (rho P0 c/Wc + offset)/(1 - rho),
```

`q^g_j` the graphite part of `q_j`, `rho` the steady return of section 1.1:
the salt carries `c P0`, not `P0`, out of the core. With `hA = 0` the state
is refused when any family sets `gamma_k < 1`.

The block (route A, `'augmented'`) gains one set of `n` outlet-edge
unknowns `e_k` per salt family:

```text
z = (dx, theta, e_1..e_K)
Z = [[ A,        B_T,            0     ],
     [-Dep0 Pc,  Tb - Dep0 Ec,  -Dep_e ],
     [-F Pc,    -F Ec,           op    ]]
```

`Pc`, `Ec` are the per-cell power per unit state and per unit temperature
(with the direct term), `Dep0` the node deposition of the prompt part and
the fixed families, `Dep_e` the deposition by the salt families' edge
unknowns, `F` the family production, and `op` each family's
`gamma_noise._Block` rows. One `splu` of `Z` serves every right side,
refined by two steps with a double-double residual (P4-fix1, 4.7; P4
refined once, with a plain residual). Route `'loop'` eliminates the `e_k`
densely by each family's cyclic recursion, an algorithm of its own (a
cross-check).

A `DecayHeat` whose every `power_fraction` is exactly 0.0, and
`decay_heat=None`, take the code paths without decay heat, bit for bit.
`msrnoise.time_domain` refuses any non-`None` `decay_heat` with a
`ValueError` (it has no emitter state; frequency domain only).

### 4.2 API

```python
from msrnoise import at_power, feedback
from msrnoise.decay_heat import HeatFamily, DecayHeat, from_yaml

fams = DecayHeat((
    HeatFamily('tS1', 1.0, 0.03, 'salt'),
    HeatFamily('tF', 0.0053, 0.066, 'fixed')))
dh = from_yaml('configs/feedback/decay_heat_u235.yaml', carrier='salt',
               return_fraction=None, salt_power_fraction=None)
model = feedback.FeedbackModel(thermal, channels, decay_heat=fams)
out = feedback.kernel(system, model, modes, detectors, omega)
out['deposited_power'], out['record']['decay_heat']
state = at_power.solve(system, model, control='k')
state.decay_heat_steady     # q, q_salt, q_graphite, core, loop, discharged
at_power.kernel(state, modes, detectors, omega)['deposited_power']
```

`from_yaml` reads format `msrnoise-decay-heat/1` (a `ValueError` on another
format or a missing key); every family takes the one carrier given. The
record `decay_heat` of a kernel or state holds the families, `f_d`, the
transport, the loop-heat statement, the YAML's sha256, and the steady
record; with every fraction zero it holds `used = False`.
`decay_heat.family_field(system, family, production, omega)` returns one
family's stored heat for a prescribed production, and
`decay_heat.steady(...)` the steady deposition.

### 4.3 Checks and results (DH-0 to DH-7)

The bounds are the card's. Every setting (fixtures, frequencies, node
choices, comparison rules) was fixed in scratch notes before the
first evaluation; no bound was changed after a result. Fixtures:
AP-M (section 1.4) at 64, 128, and 16 cells as stated, fixture C2 (512
cells), and the card's toy families `tF` (one fixed family, 0.066,
0.0053 /s) and `tS3` (salt families (0.03, 1 /s), (0.02, 0.1 /s),
(0.015, 0.01 /s), the system's return fraction). The decay-heat families of
section 3 are not used by these checks (only DH-7 loads them).

Values are from `00runs/at_power/2026-11-17/p4-gates-native/` (owl,
SkylakeX native kernel, one thread, clean tree at `81a7d54`, 47.9 s,
`all_judged_pass` true) and `p4-gates-owl-haswell/` (the same with
`OPENBLAS_CORETYPE=Haswell`, forced on owl, `all_judged_pass` true), as
`summary.json` and the per-check JSON files give them; the scripts and
their sha256 are in `p4-gate-scripts/`.

| Check | Bound | SkylakeX | Haswell (forced, owl) |
| --- | --- | --- | --- |
| DH-0(a) every array of both kernels and the state, `decay_heat` `None` and all-zero, against a clone at `58ee721` | bitwise | 296 of 296 arrays equal, both variants (`p4-dh0a/`) | not run |
| DH-0(b) P5c unit `m1__235U__P8__rT0p5__N1024` against `00runs/feedback/2026-11-09/p5c-run-M1024/` | bitwise | 17 of 17 `.npz` arrays equal (`00runs/feedback/2026-11-17/atpower-dh0/`) | not run |
| DH-0 13 workflows against `58ee721` | `.npz` bitwise | equal except `source_sha256` (`p4-workflows/`) | not run |
| DH-1 RT-1 part, route A against a 50-digit solve, fraction of its bound | 1 | worst 1.28e-4 | 1.50e-4 |
| DH-1 RT-1 part, route B with the factor, fraction of its bound | 1 | worst 3.10e-5 | 3.10e-5 |
| DH-1 FX-1 part, C2 at 512 cells, 108 judged points | 2e-2 | worst 5.77e-3 | 5.77e-3 |
| DH-2(a) uniform production, cell averages against the closed form | 1e-12 | worst 7.18e-14 | 7.18e-14 |
| DH-2(b) state production against `gamma_noise.emitter_response` | 1e-13 | 0.0 | 0.0 |
| DH-3 balance `abs(c + l + d - 1)` | 1e-12 | worst 4.44e-16 | 6.66e-16 |
| DH-3 `d` exactly 0 at return fraction 1 | exact | 0.0 in every row | 0.0 |
| DH-3 slow limit, core share against 8.46/25.19 | 1e-6 | 6.49e-11 | 6.49e-11 |
| DH-4 fast limit (0.05, 1e4 /s), `K`, `power`, `dT_outlet` | 2e-3 | worst 5.02e-5 | 5.02e-5 |
| DH-5 heat out of the salt against `c P0` | 1e-12 | worst 3.49e-16 | 5.96e-16 |
| DH-5 AK-3a with `tS3` plus `tF`, relative real part (`power`, `dT_outlet`) | 1e-6 | 1.28e-10, 9.10e-10 | 1.89e-10, 1.40e-9 |
| DH-5 AK-3a `abs(Im)/abs(Re)` (`power`, `dT_outlet`) | 1e-3 | 4.76e-6, 2.60e-5 | 4.76e-6, 2.60e-5 |
| DH-6 `at_power` route A, fraction of its bound | 1 | worst 1.52e-5 | 9.68e-6 |
| DH-6 `at_power` route `'loop'`, fraction of its bound | 1 | worst 2.93e-5 | 2.81e-5 |
| DH-6 backward error of route A | 1e-10 | at most 3.91e-16 | 3.08e-16 |
| DH-6 the same on `feedback.kernel` (reported) | none | A 9.35e-6, loop 2.70e-5 of the bounds; 4.36e-16 | 1.23e-5, 2.68e-5; 3.78e-16 |
| DH-7 refusals | each names its cause | 16 of 16 | 16 of 16 |

Notes on the table:

1. DH-1 uses the factor `1 - f s/(lambda + s)` on the node power input of
   RT-1's route B assembled in the test module's own code, so the
   comparison does not share code with the library for route B. The RT-1
   part ran `tN1` and `tZ` at 16 cells on both node choices at
   `RT_OMEGA`; the FX-1 part ran C2 nodes 1, `r_T` of 0 and 1, the nine
   FX-1 frequencies, and judged the 108 points whose `R_c` estimate is at
   most 2e-3. The `r_T` = 1 part of FX-1 is in the check scripts above and
   in the test module only with `MSRNOISE_DH_FULL=1`; the default test
   leg runs `r_T` = 0.
2. DH-2(b) is 0.0 because the library calls `gamma_noise.emitter_response`
   itself (J7 below); its bound of 1e-13 judges a call the library makes
   itself, with the right production and return fraction, and does not
   show that two implementations agree. A shared error in the salt-family
   block of `at_power.kernel` at the closed-loop frequencies is judged
   by two balance tests of the test module,
   `test_feedback_kernel_balance_and_family_rows` and
   `test_at_power_kernel_balance_and_family_rows`, at `CL_OMEGA` = (1e-3,
   1e-1, 1, 10) rad/s on AP-M with 32 cells, `tS3` plus `tF`, both routes,
   not by DH-1 to DH-7:
   the thermal energy balance within 1e-11 of the term sum, the emitter
   unknowns against `emitter_response` of the production within 1e-10 of
   their largest, and the deposited power within 1e-11 of the term sum.
   The family production in these tests is written in the test module from
   D2; the emitter transfer is again the library's own call.
3. DH-3: for `tS3` at return fraction 1 the core keeps 0.976381 of the
   fission power (one node) and 0.976426 (nodes per cell), the loop
   releases the rest (0.023619, 0.023574), `d` = 0. At return fraction 0.5
   (one node): core 0.971943, loop 0.016797, discharged 0.011260. These are
   toy families at 8 MW on AP-M with 128 cells. The slow limit is one salt
   family with `lambda` = 1e-8 /s at return fraction 1.
4. DH-5's real parts differ between kernels by a factor of 1.5 (1.28e-10
   against 1.89e-10; 9.10e-10 against 1.40e-9), both at least 700 times
   under the bound.
5. The smallest margins: DH-2(a) 13.9 (a roundoff-level check, above the
   factor 10 the card asks for) and the FX-1 part of DH-1, 3.5 (a
   modeling error of the exact loop algebra, not roundoff). Neither kernel
   changes them.
6. The values above are those of `81a7d54`. After phase P4-fix1 (`2d023d8`,
   4.7) the checks were rerun with every bound unchanged; every judged
   check passes on both kernels, and a few values moved (4.7, "Checks
   rerun").

DH-0 manifests of the P5c unit differ from the P5c record in `commit`,
`tree`, and `script_sha256` only (`dh0b-compare.json`); the commit and the
driver script differ from those of the P5c run. DH-0(a) and DH-0(b) were
run on owl's native kernel only. The workflows are the four `run_case`
cases, `run_tfm` V5 and V9, five `run_noise` examples, `verify_review`,
and `run_benchmark` `ane90_1g`; the `ane90_1g` manifest differs only in run
fields (`p4-workflows/NOTES.md`).

### 4.4 Facts rechecked, and judgment calls at implementation

Facts rechecked at master `58ee721` before any code: the `time_domain`
refusal sits at `:474` as the card says, and the card's `:691-704` is now
`:695-708` (the plant return of P6b added four lines); P6b had landed, so
`_thermal_loop_value` takes the plant's `H_T`, which decay heat does not
touch; `route_b` and `fx1_exact` of `tests/feedback_exact.py` exist; no
test or record pins the sha256 of `feedback.py`, `at_power.py`, or
`time_domain.py`; the two YAMLs are `decay_heat_u235.yaml` and
`decay_heat_u233.yaml` (the card's `_235u` names are the known deviation of
section 3.5), 37 families each; fixture C2 is 512 cells.

These judgment calls were made at implementation; the card sets none
of them:

1. A `DecayHeat` of all-zero fractions, and `decay_heat=None`, short-circuit
   to the old code, so DH-0 is bitwise by construction, not by a
   cancellation that happens to hold; the record then says `used = False`.
2. Salt families are unknowns of the augmented block (route A, one `splu`),
   not eliminated; route `'loop'` eliminates them densely, which makes it
   an independent cross-check but a large one (4.6, item 5). Fixed
   families need no unknowns.
3. Open inlet: loop-released heat is 0 and the discharged part is the whole
   outlet heat `u h(L)`.
4. `time_domain` refuses any non-`None` `decay_heat`, an all-zero one
   included.
5. `feedback.thermal_block` is unchanged: it stays the model without decay
   heat, and its docstring says so. The kernel builds the decay-heat
   thermal rows itself.
6. In `at_power`, `hA = 0` is refused when any family sets
   `salt_power_fraction < 1`, as section 1.3 item 2 does for the model's
   gamma.
7. DH-2(b) calls `gamma_noise.emitter_response` from
   `decay_heat.family_field` (see note 2 above): a bitwise comparison.

### 4.5 Decisions after the results

No bound, definition, or fixture of DH-0 to DH-7 was changed. Five items
followed results; items 1 to 3 had no owner ruling, item 4 followed owner
rulings, and item 5 is two record fixes.

1. Original (`81a7d54`): in the zero short-circuit of `feedback.kernel`
   (every channel coefficient exactly 0) with decay heat active, the
   thermal and family rows were solved without a refinement step. The test
   author measured, in scratch, a thermal backward error of 6.6e-11
   (unrefined, 1e-3 rad/s, AP-M, 32 cells, nodes per cell) against 1.4e-16
   after one refinement on the same factors (`00runs/tmp/TASK-20261111-01/
   P4/test-author/1/report.txt`). The unrefined value was reported in the
   test module, not judged: no bound stood against it (AK-5's `BE_MAX` of
   1e-10 would have passed 6.6e-11).
2. Fix (`3d6d7f1`): that solve is refined once on the same factors, as route
   A did then. The implementer measured at most 1.5e-11 before and at most
   2.2e-16 after, for all noise modes of the same case, again in scratch
   (`00runs/tmp/TASK-20261111-01/P4/implementer/1/report-3-refine.md`). The
   two before-values come from different reports and are not the same
   quantity; neither is a record of the checks.
3. Test (`ad23560`): the module asserts a thermal backward error of at
   most 1e-14 on the noise modes there (inlet modes excluded; a mutant that
   drops the refinement is killed). The bound of 1e-14 was set after the
   refined result (2.2e-16, 1.4e-16); it is not a bound that the unrefined
   6.6e-11 was measured against. It has a row in `docs/CAPABILITIES.md`,
   section 11. Reading: for an inlet-temperature mode in that
   short-circuit the componentwise thermal backward error reads 1.0
   (0.99999999 at 1 rad/s), because the emitter unknowns are roundoff
   (about 3e-31) where they are exactly 0; the answer is right (deposited
   power about 1e-30, `power` 0). The value is reported, not judged.
4. The refinement of the decay-heat solves of route A (phase P4-fix1, commit
   `2d023d8`; owner rulings of 2026-11-17, card execution record). Each
   ruling is stated with its original and the options declined; the
   method and the measurements are in 4.7.
   - Original (P4): route A refined every right side once with a plain
     residual. The check V4 of phase P5 (componentwise backward error at
     most 1e-10, all rows; kept as written throughout) was predicted to
     fail on every salt-carried set: P5's probe read d2 at M = 4096 above it
     at 12 of 24 frequencies, worst 1.07e-9 at 0.272 rad/s (M = 2048:
     1.88e-10; b1: 1.86e-10), only in the emitter rows of the family `dh01`
     at inlet cells 0 to 2, with the state and thermal rows at 3e-16 (card,
     entry "P5 implementer STOP before code").
   - Ruling 1 (before any P5 run), "Fix: 2 refinement steps": two
     refinement steps on the same factors, V4 kept. Declined: "Judge
     state+thermal rows" (emitter rows reported only) and "Keep V4; salt
     sets fail". Result of the two plain steps (stop of the P4-fix1
     implementer): d2, 235U, M = 4096 at 1.036e-10, at 1 of 24 probe
     frequencies (0.00496 rad/s; 7.3e-11 with Haswell forced); b1, 235U,
     M = 4096 at 9.87e-11; 233U and every M = 2048 set passed
     (`00runs/at_power/2026-11-17/p4fix1-be/`). The error stagnated: at
     0.00496 rad/s steps 1 to 6 read 7.36e-10, 1.04e-10, 4.93e-11, 1.02e-11,
     9.59e-12, 4.47e-11 (`diag6_4096.out`).
   - Ruling 2, "Probe row scaling first": row equilibration of the
     emitter rows before the `splu`, plus two steps, on P5's frequency grid
     for d2 and b1. Declined: "Extended-precision residual" and "Judge
     emitter rows on own scale" (a term-scale bound, a change of V4's
     reading). Result: the emitter rows' largest entry is exactly 1.0 (the
     `plug_linear` diagonal), so the ruled scaling is the identity; the
     floor of 1e-11 to 6e-11 comes from the conditioning (the state's
     relative error is about 3e-10). A diagnostic that was not ruled,
     equilibrating all rows with two steps, passed 24 of 24 with worst
     5.75e-11, a margin of 1.7 (card, execution record).
   - Ruling 3, "Double-double residual" (supersedes ruling 2's probe):
     the residual `b - Z z` is computed in double-double arithmetic and the
     correction is solved on the same `splu` factors. Declined: "Equilibrate
     all rows + 2 steps" and "Loosen V4 for salt sets" (1e-9). V4 stays as
     written; the result is in 4.7. The residual taken here is the
     extended-precision residual declined at ruling 2.
   - Ruling 4, tF-only solves, "Yes, same solve": every solve through
     `solve_augmented` gets the same treatment, including the sets with
     fixed families only, and the moved values are recorded beside the P4
     records (4.7, "Checks rerun"). Declined: "No, salt-carried only".
5. Two record fixes of the same commit (Grok review of 2026-11-17, not
   preregistered, not owner rulings): `steady_core_rise_K` of the kernel
   records is `c P0/Wc`, `c` the core-deposited fraction, while decay heat
   is active (it was `P0/Wc`, the fission-power rise; unchanged bit for bit
   without decay heat; REV-81a7d54-03), and the zero short-circuit's `used`
   and `thermal_backward_error` strings describe the coupled thermal and
   family solve when decay heat is active (REV-81a7d54-04). No solved value
   depends on either.
6. One label change after the results (commit `dc014bd`, Grok review
   GROK-20261118-01, REV-2d023d8-01, 2026-11-18; not preregistered, not an
   owner ruling). While decay heat is active, `at_power.kernel`'s
   `record['thermal_backward_error']` reads "the thermal and decay-heat
   family rows of the augmented block"; it read "the thermal rows of the
   augmented block". The label understated the rows judged. No number
   changed: 1712 arrays are bitwise equal old to new. A record written
   before `dc014bd` carries the old label for the same rows.
7. Documentation only (OQ-9, owner 2026-11-24; no value change): with
   decay heat, the state record's
   `record['checks']['salt_heat_out_over_P0_minus_1']` reads `c - 1`, one
   less than the core-deposited fraction `c`, because the salt carries out
   `c P0`; the salt balance is
   `record['decay_heat']['salt_heat_out_over_deposited_minus_1']`,
   `heat_out/(c P0) - 1`. Both are `None` at `P0 = 0`.

No record of 4.3 exercises the short-circuit branch of item 1 (the check
scripts use nonzero channels; DH-0 takes the path without decay heat), so
none was rerun for item 2; a rerun of the check scripts on the round-1
landing tree `7873504f` gave records equal to those of 4.3 (review of
2026-11-17, round 1).

### 4.6 Limits

1. Every family is at equilibrium with the fission rate (OQ-6); there is
   no irradiation history and no burst, and decay heat of the long-lived
   tail is not separated. The 37 families of section 3 are accurate only
   from 1e-6 rad/s (section 3.5, item 3); below it they are off by up to
   3.81e-2 (U-235) of `F(0)` at 1e-8 rad/s.
2. The loop-released heat is not returned to the core (OQ-5). In the toy
   cases of DH-3 it is 0.017 to 0.024 of the fission power; the share with
   the 37 families of the YAMLs on the MSRE circuit is not measured here
   (phase P5).
3. The kernel and the state only. `time_domain` refuses decay heat,
   `run_noise` and its schema have no key, and there is no command.
4. The check scripts use the toy families, on one group, with AP-M and
   fixture C2. The two shipped YAMLs load (DH-7);
   `tests/test_decay_heat_refine.py` runs the 37 families of
   `decay_heat_u235.yaml` (section 4.7).
5. Size: a salt family adds `n` unknowns to route A, so 37 salt families
   at the 4096 cells of the P5c mesh add 151,552 unknowns per frequency to
   `splu`; route `'loop'` forms a dense `n x n` complex matrix per family
   (4096^2 x 16 bytes = 268 MB each, 37 of them). Neither has been run at
   that size; whether route A fits P5 is an open question for P5.
6. A fixed family needs no mesh; a salt family's rows are the
   `plug_linear` cell transfer, exact for a linear production. The module
   sets no resolution flag for them.
7. The Haswell leg of the check scripts has since run on a cluster worker
   (job `20261118T024018Z-f433b96e`, worker 7, `--kernel haswell`, one
   thread): every check passes and every value equals the owl forced-Haswell
   column of 4.3, except one unjudged diagnostic of DH-2 (`outlet_rel`, one
   ulp). The landing suite and the tests' mutant matrix are not in this
   section.
8. Decay-heat capture heating is not in `Q` (section 3.5); no external
   standard was used (OQ-7).
9. The default `return_fraction` of a salt family is the system's precursor
   return, which is right for salt-soluble products. Removal of a volatile
   family (stripped xenon and krypton, say) is not modeled: a family with
   `carrier='salt'` and return `None` is returned like a precursor.

### 4.7 The double-double residual (phase P4-fix1)

Why. V4 of phase P5 judges the componentwise (Oettli-Prager) backward error
of every solve at 1e-10, all rows. With a plain-double residual, iterative
refinement of the augmented block stops improving near 1e-11 to 6e-11 in the
emitter rows of the fast salt families at the inlet cells of the MSRE d2
case at M = 4096, however many steps (4.5 item 4): the residual `b - Z z` is formed with roundoff of the
size of the error it is meant to correct. The rows are not badly scaled (the
largest entry of each emitter row is exactly 1.0), so equilibration does not
help; the floor is the conditioning of the block at M = 4096.

Method (`src/msrnoise/decay_heat.py`). `z0 = Z^-1 r` on the `splu` factors of
`Z`, then `REFINE_STEPS = 2` steps in residual-correction form

```text
z <- z + Z^-1 (r - Z z)
```

on the same factors, with the residual in double-double arithmetic:
`DDResidual(Z)` forms every product of a sparse entry and an entry of `z`
exactly (Veltkamp split with the constant 2^27 + 1, TwoProduct), sums the
two products of each complex entry and the entries of each row by the
accurate double-double addition (TwoSum), starts the accumulator at the right
side and subtracts each entry in turn (the residual `q = r - Z z`), and
rounds once to complex double; the docstring states an absolute error of
about 1e-30 of `(|Z||z| + |r|)_i` per row beyond that rounding (not measured separately
here). The layout is built once per `Z`: rows ordered by decreasing length,
so the k-th entries of all rows long enough are one contiguous slice and the
accumulation is a sequence of vectorized steps. `refined_solve(lu, Z, r)` is
the loop; `residual_dd(Z, z, b)` is the single residual.

Where it applies: `Omega.solve_augmented` (route `'augmented'` of
`feedback.kernel` and `at_power.kernel` with decay heat) and the thermal and
family solve of the zero short-circuit of `feedback.kernel` with decay heat.
It applies to every decay-heat solve of those two paths, the fixed-only
sets (`tF`) included (ruling 4). Route `'loop'`, and every path without decay
heat or with all-zero fractions, are unchanged: DH-0 stays bitwise, 296 of
296 arrays for `decay_heat` `None` and for all zeros
(`00runs/at_power/2026-11-17/p4fix1-final-dh0a/compare.json`, sha256
`2a3d596e...`). The record strings `solve` and `used`
name the double-double residual (`decay_heat.RESIDUAL`);
`thermal_backward_error` names the rows it judges, the decay-heat family
rows included (4.5 item 6).

Measurements. All are development measurements of the fix, not of record:
phase P5's own run judges V4.

1. Steps on d2, 235U, M = 4096, 8 MW, `r_T` = 0.5, 24 frequencies
   (1e-3 to 10 rad/s), owl, one thread
   (`00runs/at_power/2026-11-17/p4fix1-dd-be-owl/dd_steps_235U_4096_24.out`):
   the largest backward error over the frequencies is 0.999 before any step,
   1.10e-9 after step 1, and 3.16e-16 after step 2 and after steps 3 and 4 (the plain-double
   measure at its floor);
   the plain-residual steps stagnate at 1e-11 to 6e-11 (4.5 item 4). This
   is the MSRE grid; on graded inlet meshes two steps stop higher: the
   componentwise backward error is near 1e-13 in the reviewer's own check
   (also with six steps) and at most 1.2e-12 in the graded case of
   `tests/test_decay_heat_refine.py` (300 and 256 cells; the test's
   bound is 1e-10, a margin of at least 80), not 3e-16 everywhere. Review:
   `.collab/reviews/2026-11-18-atpower-p4fix1-claude__claude-opus-5-5-r1.md`,
   REV-4625a0f-02.
2. Cost per frequency, `feedback.kernel` d2, 8 MW, `r_T` = 0.5, owl, one
   thread, the timing probe's frequencies (`cost_4096.out`, `cost_2048.out`
   in the same directory):

| M | refinement | s per frequency | largest backward error |
| --- | --- | --- | --- |
| 4096 | one plain step (P4) | 2.519 | 6.71e-10 |
| 4096 | two plain steps | 2.550 | 2.87e-11 |
| 4096 | two steps, double-double residual | 3.497 | 3.30e-16 |
| 2048 | two plain steps | 1.119 | 2.25e-12 |
| 2048 | two steps, double-double residual | 1.580 | 2.76e-16 |

   The double-double residual costs +37% per frequency against two plain
   steps at M = 4096 (3.497 against 2.550 s; +39% against one plain step)
   and +41% at M = 2048. The residual alone took 1.226 s against 0.0124 s
   for the plain one at one frequency (`dd_steps_235U_4096_24.out`, last
   line).
3. The full P5 frequency grid, farmed as one gateway job (job
   `20261118T042921Z-1cc3d235`, necluster worker 6, kernel probed Haswell,
   environment `49819ede`, 24 processes, driver wall 1154.5 s; record
   `00runs/necluster_pytest_2026-11-18_p4fix1-dd-full/`, `chunk-manifest.json`
   sha256 `844ec0ec...`): d2 and b1, 235U and 233U, M = 4096 and 2048, 84
   units, 11448 frequencies. The worst backward error is 3.87e-16 (the plain-double
   measure at its floor, near 3.5 u, u = 2^-53) and none
   exceeds 1e-10; the worst of each of the eight sets lies between 3.59e-16
   and 3.87e-16 (`outputs/be/*.json`, `chunk-driver.json`). The run took
   `decay_heat.py` and `at_power.py` as committed in `2d023d8` and a
   `feedback.py` that differs from the commit only in the two record fixes
   of 4.5 item 5 (`p4fix1-dd-code/`), which do not touch the solve. There
   is no overlap chunk on owl, so this is not a run of record.

Checks rerun. The check scripts of 4.3 ran again with every bound and
fixture unchanged, on owl's native kernel and with Haswell forced (owl),
`p4fix1-final-gates-{native,haswell}/`: `all_judged_pass` is true on both
(the trees were the fix's working tree on `7aabfda`, `tree_dirty` true in
the manifests, not the commit). The records equal those of
`p4fix1-dd-gates-{native,haswell}/` leaf for leaf (the comparison of
`p4fix1-dd-compare/` is against those). Values that moved at roundoff,
`81a7d54` to the fix (`gate_compare.py` over the check JSON files; DH-2, DH-3,
and DH-7 are unchanged):

| Check | `81a7d54`, SkylakeX | fix, SkylakeX | `81a7d54`, Haswell (forced, owl) | fix, Haswell |
| --- | --- | --- | --- | --- |
| DH-1 RT-1 route A, fraction of its bound | 1.28e-4 | 7.34e-7 | 1.50e-4 | 7.78e-7 |
| DH-6 `at_power` route A, fraction of its bound | 1.52e-5 | 4.99e-7 | 9.68e-6 | 4.95e-7 |
| DH-6 same on `feedback.kernel`, route A | 9.35e-6 | 4.89e-7 | 1.23e-5 | 4.89e-7 |
| DH-6 backward error of route A | 3.91e-16 | 4.11e-16 | 3.08e-16 | 4.11e-16 |
| DH-5 AK-3a relative real part (`power`) | 1.28e-10 | 1.28e-10 | 1.89e-10 | 1.88e-10 |

The DH-1 FX-1 worst (5.77e-3) and DH-4 (5.02e-5) are unchanged at the
printed precision; individual leaf values of the FX-1 rows moved by up to a
relative 3.5e-4 (the smallest rows, near 3e-10), and the tF-only values of
DH-1 moved at roundoff because the same solve is used. The route A errors
against the 50-digit solves fell by factors of 170 to 190 (DH-1) and 20 to
30 (DH-6). The forward error is tested: `test_augmented_decay_heat_
forward_error` and its zero-short-circuit counterpart in
`tests/test_decay_heat_refine.py` assert the refined states within 1e-14 of
a 50-digit solve (measured 0) and the one plain step at least 1e-12 off
(measured 5.8e-11 to 9.6e-10 and 2.0e-10 to 3.3e-10). The reviewer's check
against an exact-residual reference gives 6e-17 to 1.0e-16 refined and
1.5e-13 to 3.5e-10 for one plain step (AP-M 12 cells, 233U; REV-4625a0f-01).

Limits of the fix. The cost of the larger solve is +37% per frequency at
M = 4096 (item 2). The double-double residual removes the roundoff of the
residual, not the conditioning of `Z`: the double-double residual brings the
forward error of the state to the working precision where the iteration
converges (the evidence above), the conditioning of `Z` still bounds what a
plain-double solve can reach, and V4 is a backward-error check. The factors are still one
`splu` per frequency, so the size note of 4.6 item 5 stands.

## 5. The MSRE comparison with the at-power state and decay heat (phase P5)

Phase P5 of card TASK-20261111-01 reruns the comparison of
[FEEDBACK.md](FEEDBACK.md) section 15 (P5c) and 16.3 (P6c) with the
self-consistent at-power state (section 1) and the decay heat (section 4),
so that the sizes expected in the card's "Stated first", item 1, are
measured in the 1-D model: at most 0.013 decade of band-median gain for
decay heat (a lumped point-kinetics probe) and at most 0.009 decade for
the state (a hand estimate). The objective is the physics capability, not a
better agreement with the MSRE. Only validity checks are judged; every
other value is reported, and this section draws no verdict on the MSRE or
on E1. Code: `scripts/msre_feedback_physics.py` (new) and
`configs/feedback/msre_physics.yaml`, landed as `8cf4cd9` (script and
config), `4ac4b54` (inlet hold), and `cf14e22` (tests) on master `a043a93`
(branch `atpower-p5`). The run of record ran the earlier head `6a79394`
(gateway code-copy id `2a6c6f0`; `git rev-parse 2a6c6f0` is a different
object, the run's commit is `6a79394`), whose script and config blobs are
identical to the landed ones; that head is kept at `refs/pre-rebase/atpower-p5`. The
command is in
`docs/reference/feedback_runs.md`, "MSRE comparison with the
at-power state and decay heat". It is a run of record on the cluster with
an owl overlap, not a CI step.

### 5.1 What was run

The script imports `scripts/msre_feedback_compare.py` (P5c, sha256
`d128636a...`) and `scripts/msre_feedback_plant.py` (P6c, `a40e2822...`)
unchanged, and uses the model, the digitized sources, the grids, the input
(the uniform absolute absorption mode, group 0, 1/cm, amplitude 1), the
reading functions, the plant (variant `primary`), and the units `sys` and
`v6` as they are. Sets, each for 235U and 233U at 1, 5, and 8 MW and at
M = 4096 and M/2 cells, `r_T` the loop return fraction of the temperature:

| Set | What | `r_T` | Plant units |
| --- | --- | --- | --- |
| `a1` | the at-power state, no decay heat | 0, 0.5 | yes |
| `d1` | the 37 chain families, all fixed in place (D5 medium) | 0, 0.5, 1 | yes |
| `d2` | the same families, all carried by the salt | 0, 0.5, 1 | yes |
| `d3a` | one fixed family, 0.066 of the power, 0.0053 /s | 0, 0.5, 1 | yes |
| `d3b` | one fixed family, 0.0053 of the power, 0.066 /s | 0, 0.5, 1 | yes |
| `d3c` | one fixed family, 0.0564 of the power, 0.0053 /s | 0, 0.5, 1 | yes |
| `b1` | `a1` with the `d2` families | 0, 0.5 | yes |

The three `d3` readings are E1's one-family form, `P = lambda N + (1 -
gamma) n` (TASK-20261027-03 F-3; E1 p. 120, Eqs. (4)-(5), and Table I for
0.0564); the card put them in `d3` as three readings. A plant unit takes
E1's plant return of P6c (heat exchanger, secondary loop, radiator, and
piping) in the place of `r_T`. The family YAMLs are
`configs/feedback/decay_heat_u235.yaml` and `decay_heat_u233.yaml`
(section 3). Per fuel and mesh the units `sys` and `v6` of P5c run again.
There are 320 units in all: 312 kernel runs and 8 of `sys` and `v6`.

The compared transfer is `K_rho = power/rho_A`. On the D5 medium (sets
`d`) `rho_A` is P5c's. About an at-power state (`a1`, `b1`) it is the
central difference about the state: `k(d)` the finite-volume lambda mode of
the state's per-cell `sigma_a + d` (group 0) and per-cell `nu_sigma_f`
with the temperatures held, `rho_A = k0 (1/k(-d) - 1/k(+d))/(2 d)`, with
`d` = 1.0e-4 of the reference `sigma_a` (and `d/2` for the pair). The
state's pair is stored and reported in the overlap; V3 judges the
isothermal `sys` units. P5c's
`rho_A` is recorded beside it (owner, 2026-11-17, "Accept all four"; the
declined option was P5c's `rho_A` for `a1` and `b1`). The two differ by a
relative -9.1e-6 to -1.8e-7 over the 72 `a1`/`b1` kernel runs, and the
readings of both normalizations are in the summary (`changes`,
`changes_p5c_rho`; 5.5).

### 5.2 Decisions before the run

The card's original is stated with each, in the order of the card's
execution record (all dated 2026-11-17; each was put to the owner before
the run of record, and none after a result of record, except the
dip-frequency ruling of 5.5, made after the run; the probe numbers
of item 2 and of 5.3 are in the card's
execution record, not of record):

1. Where the code lives. Original (card P5, "Paths"): `run --physics` in
   `scripts/msre_feedback_compare.py`. The void replication configs pin
   that file's sha256, so the owner chose "New script"; the card's test
   "run without `--physics` plans exactly P5c's 217 units" became "the
   file is byte-identical to its pin". Declined: add `--physics` to
   `msre_feedback_plant.py`; edit the file and re-pin the two void configs
   and the RC/RD tests.
2. V4 on the salt-carried sets. A probe before the code (not of record,
   owl) predicted that V4 (backward error at most 1e-10) fails on every
   salt-carried set: d2 at M = 4096 at 12 of 24 frequencies, worst 1.07e-9.
   Owner: fix the solve, V4 as written (phase P4-fix1, section 4.7: two
   refinement steps with a double-double residual). Declined: judging only
   the state and thermal rows; keeping V4 and letting the salt sets fail.
   The fix ran before this run.
3. Scope. Owner: "Run everything" (both fuels, 1, 5, and 8 MW, M and M/2,
   every `r_T`, `d3` in full, and the plant leg). Declined: `d2` and `b1`
   at `r_T` = 0.5 only; a narrower `d3`.
4. Settings, "Accept all four": `rho_A` about the state (5.1); the overlap
   tolerance as of P6c run 2 (`omega` relative 1e-15, continuous values
   relative 1e-7, backward errors reported, flags equal); V10's balance
   taken from `record['decay_heat']['steady']`; `sys` and `v6` rerun per
   fuel and mesh.

The run placement (the cluster, the shipped P5c and P6c summaries, one
chunk repeated on owl) follows the standing rule of 2026-11-15, not a
ruling. The card's "owl, not farmed" predates it.

### 5.3 The heat-exchanger state of the plant units

Original (card P5): the plant units of `a1` and `b1` take the plant's
`H_T(0)` as the steady return, so the steady inlet follows from the
energy balance, `T_in = H_T(0) (T_out - T_s) + T_s`, with the sink `T_s` at
the reference. With `H_T(0)` = 0.956628 (P6c, `docs/VERIFICATION.md`,
rung 64) and an outlet rise of 22.22 K at 8 MW this puts the steady inlet
at `H_T(0) dT/(1 - H_T(0))`, with `dT` the core rise, about 490 K above the
reference. A probe
of the first code (64 cells, 8 MW, 235U; card execution record,
not of record) gave
`k_hot/k_iso - 1` = -7.8e-2, against -6.4e-3 at `r_T` = 0.5 in the same
probe. The state about which the plant is linearized would be a state that
the MSRE never had.

Decision (owner, 2026-11-17, after that probe; the first answer was that a
heat exchanger is needed, the second chose among the sink options):
"P6c HX at operating point". The plant units of `a1` and `b1` hold the core
inlet at the MSRE operating inlet (the reference temperature of P5c's D1)
at each power by the owner's ruling (the tracked inlet comment is for
8 MW only); the heat-exchanger sink is a model number set per power (the option
description read "as the MSRE radiator was"; that was not an owner's
statement). The state is built with `at_power.solve`'s existing
`inlet_offset_K` (no change to `src/`): `offset = -H_T(0) P0 c/Wc`, `c` the
core-deposited fraction (the sum of the node power fractions without decay
heat, the decay-heat core fraction with it), iterated on `c` until
`|T_in|` is at most 1e-12 K (`solve_held`; more than 8 solves is a refusal).
The implied sink temperature, `T_in = T_s + H_T(0) (T_out - T_s)` in
deviations from the reference, is recorded per unit. The plant's `H_T(omega)`
enters the dynamics only. Declined: the state at `r_T` = 0.5 with the plant
in the dynamics; running as the card says; dropping the `a1` and `b1` plant
units; a fixed sink tuned at 8 MW; a new heat-exchanger model in `at_power`.
This replaces the card's definition and was not preregistered.

Result (`summary.json`, `states`, M = 4096; the `a1` values are the same
for both fuels, the `b1` values differ by fuel because the families do):

| Set | MW | `inlet_offset_K` | sink `T_s` (K) | solves for `c` |
| --- | --- | --- | --- | --- |
| `a1` | 1 | -2.657 | -61.27 | 1 |
| `a1` | 5 | -13.29 | -306.34 | 1 |
| `a1` | 8 | -21.26 | -490.14 | 1 |
| `b1`, 235U | 1 | -2.550 | -58.80 | 3 |
| `b1`, 235U | 5 | -12.75 | -294.02 | 4 |
| `b1`, 235U | 8 | -20.40 | -470.44 | 4 |
| `b1`, 233U | 1 | -2.566 | -59.16 | 3 |
| `b1`, 233U | 5 | -12.83 | -295.80 | 4 |
| `b1`, 233U | 8 | -20.53 | -473.29 | 4 |

The sink at 8 MW, -490.14 K, is the mirror of the 490 K above: the sink
that the energy balance requires to hold the inlet at the reference with
the return `H_T(0)`. It is a number of the one-node model of P6c, not a
temperature of the MSRE radiator, and it scales with power as the core
rise (-61.27 K at 1 MW, -306.34 K at 5 MW). The held inlet is reached in
every one of the 24 plant units of `a1` and `b1` (2 fuels, 3 powers, 4096
and 2048 cells; counted in the run directory of record): the worst `|T_in|`
is 8.2e-14 K (V10). With the inlet
held, the plant units of `a1` have the state of the `r_T` = 0 units (the same
`k_hot/k_iso - 1` to the printed digits, 5.6).

### 5.4 Validity checks (judged)

V1 to V8, V10, and V11 pass (`passed` true in `summary.json` of
`00runs/feedback/2026-11-18/atpower-p5-summary-M4096-r2/`, sha256
`d5af21d6...`, from 320 runs; `of_record` true). The summary of the
first run, `atpower-p5-summary-M4096/` (sha256 `2ce65bfb...`), is kept;
every check value and reading in the r2 summary equals it. The r2
summary is the one cited because it is made by the corrected command
(`d785cdb`, REV-8cf4cd9-01 and REV-4ac4b54-01): `of_record` comes from
the overlap gather, not from `not smoke`, and V4, V8, and V10 are
recomputed from stored values. Summary options and rules:

1. `summary --overlap-gather FILE` takes the farmed run's overlap
   `gather.json`. `of_record` is true only when that gather is a
   farm-gather record with `of_record` and the overlap verdict true and
   a passing overlap, bound to the chunk records (same run, map, and
   chunk-record sha256 set). A smoke is never of record; a farmed set
   without the gather reads false; `of_record_source` states why.
2. V4, V8, and V10 are recomputed from the stored values against the
   unchanged bounds. The stored `V4_pass`, `V8_pass`, and `V10_pass`
   flags are only compared (`stored_flag_disagreements`).
3. A value that a set requires but lacks now fails V10. `_v10_recomputed`
   returns a failed item for a set that lacks `dh_balance`,
   `state_last_change_K`, or `state_inlet_K` (it does not raise). A record
   that lacks the whole block fails V10, `summary` still writes its
   records, and it exits 1. Exit 2 (the bare `except` in `main`) occurs
   only when a parent key is present and a nested key is not, for example
   `state_k_hot` without `state_inlet_K`. V7 lists `dh_balance` and
   `state_last_change_K`, not `state_inlet_K`.

What `summary` does not fail on: V7 lists run ids outside the plan
(`checks.V7.unplanned_run_ids`), and V1 passes a driver record with no
`endf_h5` block (`checks.V1.endf_h5` shows the blocks read). Read both fields.
In the record of record no run id is unplanned, and 8 of 8 driver records hold
the block, all `match` (TASK-20261223-01).

The bounds below are unchanged. V1 to V7 are P5c's with
its thresholds (V5 over each set's (M, M/2) pair), V8 is P6c's check of the
plant on the plant units, V10 and V11 are the card's. Values at M = 4096:

| Check | What it verifies | Bound | Measured |
| --- | --- | --- | --- |
| V1 | config, digitized, and PDF pins; ENDF h5 sha256 | match | all match |
| V2 | every system critical | no failures | no failures |
| V3 | coefficients and `rho_A` at `delta`, `delta/2` | 1e-6 | 1.2e-8; 1.17e-7 |
| V4 | backward error of each kernel solve | 1e-10 | 7.1e-15 over 312 runs |
| V5 | M against M/2 within a quarter of the band | ratio at most 1 | worst 0.84 over 156 pairs |
| V6 | zero-power FV against the expm reference | 2e-2 | worst 1.2e-3 |
| V7 | completeness | 320 planned | 320 of 320, none unplanned |
| V8 | plant: sums 1e-9; `abs(Im H_T(0))` 1e-12; `0 <= H_T(0) < 1`; balance 1e-12 | as stated | 2.2e-16; 0; in range; 6.5e-15 |
| V10 | state last change 1e-10 K; decay-heat balance 1e-12; plant inlet held | as stated | 7.7e-11 K; 8.9e-16; 8.2e-14 K |
| V11 | the P5c and P6c summaries have the sha256 of record | equal | equal |

The V4 value is the one that the owner's decision of 5.2 item 2 was for:
the largest backward error is 7.1e-15, against 1.07e-9 predicted before the
fix. V6's 1.2e-3 is the 233U system at M/2 (`checks.V6`); at M = 4096 it is
5.2e-4 (235U) and 6.2e-4 (233U), P5c's values. V5's ratio 0.84 is 0.8435;
P5c's own was 0.84 over 74 pairs (FEEDBACK.md, 15.3).

Farmed run (`summary.json`, `gateway`; the two `gather.json` files). Map
`fb-atpower-p5-run-2026-11-18` (sha256 `ff8236bd...`): 8 chunks of 12
processes, necluster workers 1, 4, 5, 7, 8, and 10 (two workers took two
chunks each, one after the other), kernel asked and probed Haswell,
environment `49819ede`, chunk walls 1405 to 3314 s (19976 s in all).
`gather`: complete and consistent, no problems, no leaks
(`gather.json` `cc1244e0...`). Overlap: chunk 1 (80 files) rerun on owl with
Haswell forced, under the tolerance spec of
`00runs/feedback/2026-11-18/atpower-p5-run-M4096-tolerance/tolerance.json`
(`81f93a59...`, written by `tolerance-spec` before the map), passes
through `gather --overlap` (`gather.json` `80b239de...`, `of_record` true).
The largest relative differences: `omega` 8.9e-17 (bound 1e-15), `dT_outlet`
5.9e-10 and `K` 5.9e-10 (bound 1e-7); every `state_*` and `dh_*` key differs by a
relative 0.0 (15 and 25 files). The summary names `tree_dirty` false.

### 5.5 Readings, reported and not judged

Each P5c reading (band medians of gain and phase, `omega_pk`, dip frequency
and ratio, `T_pk`) is read for each unit and set beside P5c's value at the
same fuel, power, and `r_T` (P6c's `p1` for the plant units); the change is
in decade (log10 of the ratio of the set's value to the reference value),
degrees (phase), or decade in `omega`. The phrases are fixed by the card:
"below the reading floor" at a change of at most 0.015 decade, 2 deg, or
0.01 decade in `omega`, else "above the reading floor". The bands (rad/s)
are B1 [1e-3, 2e-2), B2 [2e-2, 0.15), B3 [0.15, 0.40], B4 (0.40, 10]
(FEEDBACK.md, 15.5). The table is the largest absolute change over every
unit of the set (both fuels, three powers, every `r_T`, the plant unit) at
M = 4096, with the number of readings above the floor over the number
formed. The gain row is the band-median gain, the unit decade (floor 0.015).

| Set | Gain (decade) | Gain above floor | Phase (deg) | Phase above floor | `omega_pk` (decade) | `omega_pk` above floor |
| --- | --- | --- | --- | --- | --- | --- |
| `a1` | 0.0027 | 0 of 81 | 0.28 | 0 of 102 | 0.0009 | 0 of 18 |
| `d1` | 0.0263 | 58 of 108 | 4.18 | 11 of 136 | 0.0237 | 12 of 24 |
| `d2` | 0.0312 | 82 of 108 | 4.16 | 14 of 136 | 0.0267 | 18 of 24 |
| `d3a` | 0.0381 | 65 of 108 | 5.27 | 23 of 136 | 0.0404 | 18 of 24 |
| `d3b` | 0.0019 | 0 of 108 | 0.40 | 0 of 136 | 0.0042 | 0 of 24 |
| `d3c` | 0.0323 | 57 of 108 | 4.50 | 14 of 136 | 0.0341 | 16 of 24 |
| `b1` | 0.0301 | 61 of 81 | 2.68 | 5 of 102 | 0.0264 | 12 of 18 |

Largest gain change by power (decade; readings above the floor over
readings formed; M = 4096; `summary.json` `changes`, recomputed from its
rows):

| Set | 1 MW | 5 MW | 8 MW |
| --- | --- | --- | --- |
| `a1` | 0.0004 (0/12) | 0.0017 (0/15) | 0.0027 (0/54) |
| `d1` | 0.0235 (7/16) | 0.0257 (11/20) | 0.0263 (40/72) |
| `d2` | 0.0277 (12/16) | 0.0312 (17/20) | 0.0309 (53/72) |
| `d3a` | 0.0381 (11/16) | 0.0369 (11/20) | 0.0361 (43/72) |
| `d3b` | 0.0011 (0/16) | 0.0015 (0/20) | 0.0019 (0/72) |
| `d3c` | 0.0323 (5/16) | 0.0313 (11/20) | 0.0306 (41/72) |
| `b1` | 0.0268 (8/12) | 0.0301 (13/15) | 0.0283 (40/54) |

Other readings, largest change over the same units (above the floor over
formed): `T_pk`, `a1` 0.0009 (0/18), `d1` 0.0237 (2/24), `d2` 0.0267
(7/24), `d3a` 0.0404 (11/24), `d3b` 0.0042 (0/24), `d3c` 0.0341 (8/24), `b1`
0.0264 (4/18) (the decade change of `T_pk` is minus that of `omega_pk`;
a change between 0.01 and 0.015 decade is below the `T_pk` floor and
above the `omega_pk` floor, so the counts differ); dip ratio, `a1` 0.0014 (0/14), `d1` 0.0245 (3/20), `d2` 0.0213
(2/20), `d3a` 0.0334 (10/20), `d3b` 0.0019 (0/20), `d3c` 0.0283 (5/20), `b1`
0.0102 (0/14); dip frequency, 0 in `a1` and `d3b` and 0.0100 in the other
five sets (1 reading each above the floor). The 14 dip-frequency changes
of one grid step (the grids are spaced 0.01 decade apart in `omega`, equal
to the floor) read either way by roundoff: 5 are 0.010000000000000231,
above the floor, and 9 are 0.009999999999999787, below it (one or two in
each of `b1`, `d1`, `d2`, `d3a`, and `d3c`). The rule is kept as fixed.
This was a ruling made after the run of record (owner, 2026-11-18, to the
question whether to keep the reading): original, change above 0.01 decade
reads above the floor, unchanged; decision, "Keep as written, note it"
(declined: "One grid step = at floor", an allowance for roundoff); result,
the counts above, with the roundoff stated. The refined reading was not
preregistered. The largest phase change of every set is in one reading, the E2
four-coefficient series, band B3 (`e2_fig14/phase/fourco_cabs_cpsd@B3`),
for 233U at 8 MW (`a1` at `r_T` = 0.5, `b1` the plant unit, the other
sets at `r_T` = 1). The largest gain changes are in B2 for `a1`, `b1`,
`d1`, `d2`, `d3a`, and `d3c` (`e1_fig08`, `e1_fig14`, `e2_fig13`) and in B3
for `d3b` (`e1_fig14/gain/p8MW@B3`).

Beside the expectations (reading floor 0.015 decade):

1. The state alone (`a1`): the largest band-median gain change is 0.0027
   decade, 0 of 81 readings above the floor, against the expectation of at
   most 0.009 decade (a factor of 3.3 below it). With P5c's `rho_A` in the
   place of the state's (`changes_p5c_rho`, recomputed from its rows) the
   largest is 0.00272, the same to three digits.
2. Decay heat, chain families (`d1`, `d2`): 0.0263 and 0.0312 decade
   against the expectation of at most 0.013 decade (factors of 2.0 and
   2.4 above it), with 58 of 108 and 82 of 108 readings above the floor.
   The largest change of the salt-carried set (`d2`) exceeds that of the
   fixed one (`d1`) by 0.0049 decade.
3. Decay heat, E1's one-family forms: `d3a` 0.0381 and `d3c` 0.0323 decade
   (above the floor in 65 and 57 of 108), `d3b` 0.0019 (0 of 108). The
   difference between `d3b` and the other two is the delayed power fraction
   (0.0053 against 0.066 and 0.0564).
4. State with decay heat (`b1`): 0.0301 decade, against 0.0312 for `d2`.
   `b1` has readings for `r_T` of 0 and 0.5 only (81 formed against 108
   for `d2`), with 61 above the floor.

The expectations were for the gain band medians; the table above is not
corrected for them. Whether a change above the reading floor changes a
reading of the sources, or what it means for the MSRE or for E1's models, is
not judged here; FEEDBACK.md sections 15 and 16.3 hold the readings
against the sources and stay as written.

### 5.6 The state and the heat split (the F-10 quantities)

`states` (`a1`, M = 4096; `flux_change_pointwise` is the largest relative
change of the unit-production flux against the isothermal flux,
`flux_change_over_max` the largest change over the isothermal maximum;
`k_hot/k_iso - 1` the shift of the critical factor):

| Fuel | MW | `flux_change_pointwise` | `flux_change_over_max` | `k_hot/k_iso - 1`, `r_T` = 0 | `r_T` = 0.5 |
| --- | --- | --- | --- | --- | --- |
| 235U | 1 | 2.43e-3 | 1.08e-3 | -3.74e-4 | -8.01e-4 |
| 235U | 5 | 1.22e-2 | 5.38e-3 | -1.87e-3 | -4.01e-3 |
| 235U | 8 | 1.95e-2 | 8.60e-3 | -2.99e-3 | -6.41e-3 |
| 233U | 1 | 2.58e-3 | 1.18e-3 | -3.75e-4 | -8.43e-4 |
| 233U | 5 | 1.30e-2 | 5.88e-3 | -1.88e-3 | -4.22e-3 |
| 233U | 8 | 2.08e-2 | 9.40e-3 | -3.01e-3 | -6.75e-3 |

The 235U values at 1 and 8 MW (2.43e-3, 1.95e-2, and -2.99e-3 at 4096
cells) are the planner's probes of the card (F-10: 2.43e-3, 1.95e-2, and
-2.997e-3 at 512 cells). The hottest graphite is 4.59 K above the inlet at
1 MW and 36.6 K at 8 MW (`r_T` = 0, 235U); at 8 MW and `r_T` = 0.5 it is
36.65 K above the inlet, and 58.9 K above the reference (the inlet is
22.2 K above the reference there).
Every state converged in 5 to 7 Picard passes with a last change of at
most 7.7e-11 K.

Decay-heat split (`heat_fractions`; every unit of the set shows the same
values, and the balance `c + l + d - 1` is at most 8.9e-16 in magnitude):

| Set | Fuel | Total `f_d` | Core `c` | Loop `l` | Discharged `d` |
| --- | --- | --- | --- | --- | --- |
| `d1` (fixed) | 235U | 0.06792 | 1 | 0 | 0 |
| `d1` (fixed) | 233U | 0.05520 | 1 | 0 | 0 |
| `d3a`, `d3b`, `d3c` (fixed) | either | 0.066, 0.0053, 0.0564 | 1 | 0 | 0 |
| `d2`, `b1` (salt) | 235U | 0.06792 | 0.9598 | 0.0402 | 0 |
| `d2`, `b1` (salt) | 233U | 0.05520 | 0.9656 | 0.0344 | 0 |

For the salt families `c` is 0.9598 (235U) and 0.9656 (233U); the heat
released in the external loop is 0.0402 and 0.0344 of the fission power.
The card's arithmetic for a family much slower than the circuit (core share
0.336, decay-heat fraction 0.067) put it at about 4%. The values do not depend on `r_T` or on the plant unit:
the discharged fraction is 0 in every unit, including `r_T` = 0, which
opens the thermal inlet only: the salt
families return with the system's fraction 1, hence `d` = 0.
Loop-released heat is recorded and not returned to the inlet (OQ-5).

### 5.7 Limits and the backlog

1. The readings are of the 1-D MSRE model of P5c at M = 4096 (the mesh
   of record: V5 passed there for every set). They are reported for the
   sets as stated; no other fuel, power, or `r_T` was run.
2. The plant units (24, those of `a1` and `b1`) hold the core inlet at
   the operating point (5.3), so the steady state of an `a1` or `b1` plant
   unit is the `r_T` = 0 state,
   and the plant enters the dynamics through `H_T(omega)` only. The
   implied sink temperature is a number of the P6c plant model at one
   node, not a temperature of the MSRE radiator. P6c's `H_T` is the one plant at
   every power, so a load set by radiator air flow is outside this run. The units with
   `r_T` = 1 carry decay heat only, because a pure-delay return of 1 has
   no at-power state (card, "Stated first", item 2).
3. Decay heat is at equilibrium with the fission rate (OQ-6). The 37
   families are the pinned chain's, fitted by NNLS (section 3); the heat
   released in the loop is not returned to the inlet. Capture heating is
   not in the model.
4. The state's control is one common factor on `nu_sigma_f` (NRH 52).
   Another control would change the flux tilt and the `rho_A` of the
   state; the options are OQ-2.
5. Backlog (owner's remark, 2026-11-17, with the heat-exchanger ruling):
   the heat-exchanger state is set by a recorded sink temperature per
   power, not by a model of the system. The owner noted that this should
   later be coupled to a more explicit system dynamic model, which would
   compute the steady inlet from the plant and the loop-released heat
   instead of holding the inlet. That is the P6 outline item "returning
   loop-released heat through a plant model" of the card and is not
   started; nothing in P5 anticipates its design.

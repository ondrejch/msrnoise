# Void-fraction continuum noise (`msrnoise.void_noise`)

> The MSRE cases with a 9.4 s core transit correspond to 981 gpm on the
> model's core salt, not to the reactor's 1200 gpm.

Card TASK-20261025-07 P1 (branch `oc/void-noise-p1`, tip `42a3be8`,
merged into master at `9f53b13`). The
module adds a void-fraction continuum on a 1-D flowing slab: a mean helium
void fraction `alpha0` perturbed by the pump-bowl pressure (model M-C1)
and, as a labeled option off by default, by a gas-mass fluctuation
carried through a dispersive loop (model M-C2). Its grounding is the two
MSRE helium-void reports, ORNL-TM-2315 (Fry, Kryter, Robinson 1968;
kb card `fry-1968-ornltm2315`, cited below as [ornl2315]) and ORNL-TM-2318
(Robinson, Fry 1969; kb card `robinson-fry-1969-ornltm2318`, cited as
[ornl2318]). The module is a library only: no command line, no schema,
and no YAML case; `run_noise` and the `configs/noise/` cases are
unchanged.

Phase P2a adds standing localized sources (V8 blockage, V10 hot spot)
to the same module; see "Standing localized sources (P2a)" below.

Phase P2c adds V9, a blockage as a flow change in one channel; see
"Blockage as a flow change in one channel (P2c)" below.

Phase P2d carries V9 to the cylinder (a ring and an azimuthally
localized channel); see "Blockage as a flow change on the cylinder (P2d)"
below.

## Model

Conventions (`spectra.conventions()` everywhere): one-sided per-Hz
densities, `S_ij = E[Y_i conj(Y_j)]`, harmonic `exp(+i omega t)`,
`K[omega, detector, mode]`. Coordinates: the core coordinate `x` in
`[0, L]` cm is measured along the upward flow, with salt speed `u` in
cm/s; `omega` is in rad/s, times in s, and pressures in the caller's unit
(default `psi`).

### M-C1: compression (grounded; on by default)

The reports' own postulated mechanism: the entrained helium is
compressible, its density proportional to the absolute pressure
([ornl2318] pp. 6-8, 21), so that a quasi-static pressure perturbation moves
the void fraction everywhere at once,

```text
delta alpha_C(x, omega) = -alpha0 delta P(omega)/P0,   uniform in x,
```

acoustic transit and the hydrostatic profile neglected (labeled; see
table A). The compression cell factor is 1 in every cell — the rank-1
factor of `noise_field.propagating` at `u_p = math.inf` — and the
detector transfer is

```text
h_inf = field_csd(..., propagating(system, 1.0, u_p=math.inf))['rank1_factor'].
```

### M-C2: transported option (off by default; the driver is not supported by the reports)

A relative gas-mass fluctuation `theta(omega)` with one-sided per-Hz PSD
`S_theta`, independent of `delta P`, is created at the pump bowl, reaches
the core inlet through the loop, and recirculates with return fraction
`r` of the core-outlet fluctuation:

```text
L(omega) = phi(omega)/(1 - r phi(omega) exp(-i omega tau_c)),
tau_c = L_core/u_g,
```

`phi` the loop law. Two laws are provided (`LOOP_LAWS`):

- `'gamma'` (tank-in-series mixing; labeled — no law or value appears in
  the reports, whose plug-flow calculation predicts sharp `n/T_c` humps
  that the data lack, mixing suspected ([ornl2318] pp. 17, 39)):
  `phi = (1 + i omega tau_L/n)^(-n)`, computed exactly as
  `exp(-n*log(1 + i*omega*tau_L/n))`, with mean `tau_L` and `n >= 1`
  integer stages (relative spread of the loop transit `1/sqrt(n)`).
- `'plug'`, `phi = exp(-i omega tau_L)`. `'plug'` with `r = 1` is refused
  (the denominator vanishes at `omega tau_c = 2 pi m`; poles on the real
  axis).

`r` lies in `[0, 1]`. The transported field is

```text
delta alpha_T(x, omega) = alpha0 theta(omega) L(omega) exp(-i omega x/u_g),
```

with cell factor `w(u_g)` and detector transfer `h_g`, the rank-1 factor
at `u_p = u_g`. The carrier speed uses the reports' slip form
([ornl2318] p. 7), `u_g = S u` with `S = (1 - alpha0)/(K - alpha0)` and
`K > alpha0`; the default `K = 1` gives `S = 1` exactly, no slip.
`tau_c = L_core/u_g` is stored on the
continuum whatever the component set is.

The M-C2 driver itself (the PSD `S_theta` of the pump-bowl gas-mass
fluctuation) is a labeled synthetic input: the reports considered a
gas-injection fluctuation and eliminated it by its spectral shape
([ornl2315] p. 15), so no MSRE value exists.

### Detector CSD and channels

The detector CSD is built from rank-1 factors only — never from
`K_T Sigma K_T^H` (msrnoise builds low-rank CSDs from their factors;
SPACE_TIME_NOISE.md, section 9.5). The augmented channels are the
pressure first (channel 0, recorded in the caller's `pressure_unit`; only
`delta P/P0` enters the physics) and then the `D` detectors. The modes
are `q = 0` (`delta P`) and, when the transported option is on,
`q = 1` (`theta`); the modes are independent, so their contributions add
as powers:

```text
K_aug(omega) = [[1, 0], [-(alpha0/P0) h_inf, alpha0 L(omega) h_g]],   (1 + D) x Q per omega
S_aug = sum_q S_q,q k_q k_q^H + S_e,aug,   S_q = diag(S_P, S_theta),
```

`Q = 1` without the transported option and `Q = 2` with it. With
`compression=False` the `delta P` mode still drives the pressure channel
(`K_aug[:, 0, 0] = 1`) and its detector entries are 0. `S_e,aug` holds
the detector noise (if any; `noise_csd`, checked by `spectra.check_csd`)
with a zero pressure row and column — no noise on the pressure record.
The detector block of `S_aug` is `S_y`. Both detector components are
proportional to `alpha0^2` at fixed `S_P/P0^2` and `S_theta` (a model
property, table A); the reports' NPSD proportional to `V^2` does not by
itself discriminate compression from a bubble stream ([ornl2315] p. 26).

### Records

`continuum_records` samples Gaussian time-domain records through
`synthesis.synthesize_modes` unchanged (the two-stage route: mode records
`x_q` first — `delta P` then `theta` when on — then the detector noise,
with the same draw order, scaling, and checks). The pressure record is
channel 0 of `x` and equals `x_q[0]` bitwise, as the reports'
pressure-and-flux experiment had.

## API summary

| Object | Purpose |
| --- | --- |
| `ALPHA0_MAX = 0.01` | strict upper bound on the modeled mean void fraction |
| `LOOP_LAWS = ('gamma', 'plug')` | the loop-dispersion laws of M-C2 |
| `GROUNDING_STATUSES` | `'grounded'`, `'labeled assumption'`, `'not supported by the MSRE reports'` |
| `VoidContinuum` | frozen dataclass; `describe()` lists every input with its grounding status and note |
| `void_continuum(...)` | keyword-only constructor with full validation of every input |
| `loop_factor(omega, ...)` | the recirculation factor `L(omega)` of M-C2 |
| `slab_continuum_transfers(system, detectors, terms, cont, omega)` | per-component detector transfers on a 1-D slab from the rank-1 factors, with `field_csd`'s flag records |
| `continuum_csd(h_inf, h_g, cont, omega, noise_csd=None)` | the analytic detector CSD `S_aug` and `S_y`, APSD, coherence, and phase |
| `continuum_records(h_inf_band, h_g_band, cont, fs, N, band_hz, seed, ...)` | Gaussian time-domain records through `synthesize_modes` |
| `conventions()` | `synthesis.conventions()` plus the continuum's own definitions |

Validation highlights (every refusal raises `ValueError` naming the
input): `alpha0` strictly in `(0, ALPHA0_MAX)`; `P0 > 0`; `S_P` and
`S_theta` finite, nonnegative, on the omega grid (a flat scalar or a
callable); `K > alpha0`; `r` in `[0, 1]` with `'plug'` at `r = 1`
refused; `n` an integer `>= 1` for `'gamma'` and `None` for `'plug'`;
transport-only inputs (`return_fraction`, `loop_time_s`, `loop_law`,
`loop_stages`) set only when `transport_psd` is given; at least one
component on (`compression` or `transport_psd`); the slab route requires
a `flowing` noise system whose salt speed and mesh length match the
continuum's within 1e-12 relative.

## Table A: grounding of every input

The statuses come from the card's grounding table, as
`VoidContinuum.describe()` reports them. Locators: [ornl2315] =
ORNL-TM-2315 (kb card `fry-1968-ornltm2315`), [ornl2318] = ORNL-TM-2318
(kb card `robinson-fry-1969-ornltm2318`); report pages are named as
`p. N` and kb-card lines as `kb :N`.

| Input | Status | Note |
| --- | --- | --- |
| `mean_void_fraction` (`alpha0`) | grounded | the mean void fraction, uniform, of the salt column; the reports' 5-MW value is 0.023-0.045 vol % ([ornl2318] pp. 39-42), beside the historical scales (0.1-0.15 vol % cited earlier, up to about 0.3 vol % displaced, and 2 to 3 % by volume at an earlier pressure release), which the reports leave unreconciled ([ornl2315] pp. 4, 24; [ornl2318] p. 21) |
| `pressure_abs` (`P0`) | grounded | absolute cover-gas pressure; the MSRE normal cover gas is 5 psig ([ornl2315] pp. 19-21), plus the atmosphere 14.696 psi gives 19.696 psia (our arithmetic); only `delta P/P0` enters the physics |
| `compression` | grounded | M-C1, the mechanism the reports themselves postulate and use ([ornl2318] pp. 6-8, 21); quasi-static pressure, acoustic transit, and the hydrostatic profile neglected (labeled) |
| `pressure_psd` (`S_P`) | labeled assumption | pump-bowl pressure-noise PSD in `pressure_unit^2/Hz`; the level and flat shape are the caller's; the reports need about 0.01-0.05 psi ([ornl2315] p. 15) |
| `pressure_unit` | labeled assumption | the caller's unit, carried through the pressure record; only `delta P/P0` enters the physics |
| `salt_speed_cm_s` (`u`) | labeled assumption | the toy slab's speed; the MSRE fuel-salt loop time is about 25 s ([ornl2315] p. 12; [ornl2318] p. 39), and its split between core and loop is a labeled choice (the reports give times, not speeds) |
| `core_length_cm` (`L`) | labeled assumption | the slab length (meters of core it stands in is the caller's labeled choice); with `u` it fixes `tau_c = L/u_g` |
| `transport_psd` (`S_theta`) | not supported by the MSRE reports | the driver of M-C2, `theta` at the pump bowl, is a labeled synthetic input: the reports considered a gas-injection fluctuation and eliminated it by spectral shape ([ornl2315] p. 15) |
| `return_fraction` (`r`) | labeled assumption | the returned fraction; the reports' Model A reads full return, the void-continuity boundary condition ([ornl2318] p. 21) — a labeled reading |
| `loop_time_s` (`tau_L`), `loop_law`, `loop_stages` (`n`) | labeled assumption | the mean loop transit of the gas; about 25 s grounds the total ([ornl2315] p. 12; [ornl2318] p. 39), its loop-only value and its dispersion law are labeled (tank-in-series `'gamma'` or pure delay `'plug'`; no law or value in the reports) |
| `slip_K` (`K`) | labeled assumption | the reports' slip form, `S = (1 - alpha0)/(K - alpha0)` ([ornl2318] p. 7), `K` unvalued there; `K = 1` gives `S = 1` (no slip) |

Derived quantities (`transport`, `slip_ratio`, `carrier_speed_cm_s`,
`tau_core_s`) carry no status: plain arithmetic of the inputs.

## Checks C1-C12

Check definitions are in the card (TASK-20261025-07, section E; B14 kept
as C12). Default mode runs C1-C3, C4 on 512 cells (compression on and
off), C5 (four omegas), C6,
C7, C8 on C-A, and C11; `MSRNOISE_VOID_P1_FULL=1` adds C4 on 1024 cells (both component sets),
C9, and C10. Tests: `tests/test_void_noise_p1.py`. The values are from the
development runs on the 256-core development host (SkylakeX and
Haswell, six threads, 2026-10-25), which also fixed the owner's
compression-off decision; no per-leg JSON of C1-C11 survives from them.
Where a value is host- or kernel-specific, the round-1 review of record
(`.collab/reviews/2026-10-26-void-noise-p1-claude__claude-opus-5-5-r1.md`,
owl, both kernels) gives the per-kernel
values, listed in the table.

| Check | Rule | Measured |
| --- | --- | --- |
| C1 loop factor | `loop_factor` against the truncated Neumann series, relative error `<= 1e-12`; `'gamma'` `phi` against stored mpmath references, `<= 1e-12`; `'gamma'` at `n = 1e6` against `'plug'`, `<= 1e-4` at `omega tau_L <= 10` | pass |
| C2 compression scaling | `S_y` ratio `(alpha_hi/alpha_lo)^2` within 1e-14 relative, every entry and omega; `S_aug` pressure-detector cross term `-(alpha0/P0) h_inf,d S_P` within 1e-14; `K = 1` gives `u_g == u` bitwise (and `K = 0.8` the slip formula, `tau_c` likewise) | pass |
| C3 reductions to P2 | CON-M and the transport-only `'plug'`, `r = 0` case reduce to `field_csd` with a propagating covariance within 1e-13 per omega on the 512-cell C8 system at the 14 omegas of `OMEGA_Q_RAD_S` | pass |
| C4 factor route | with compression on, the Hermitian part of the double-precision product route `K_T Sigma_p K_T^H` against the factor route, `e <= 1e-9` per omega on 512 cells; with compression off, the same discrete product evaluated in extended precision (mpmath, more than 50 working digits) against the factor route, `e <= 2e-9` per omega (the preregistered `1e-9` was exceeded by the development-host measurement `1.0433e-9` at 512 cells, and the bound was raised to `2e-9` on 2026-10-25; the reference was raised to extended precision on 2026-10-26, the bound unchanged); the factor-route `S_aug` passes `spectra.check_csd` at every bin of C-S | per-omega maximum. Compression on, against the double-precision product route: development host `e = 1.49e-15` (512 cells); owl `1.4879e-15` / `1.2502e-15` (512) and `1.6407e-15` / `1.7436e-15` (1024), SkylakeX / Haswell. Compression off, against the extended-precision reference: owl `e = 1.4004e-13` (512) and `3.4152e-13` (1024), identical on both kernels. The double-precision product route, no longer the check's reference, is `1.4561e-9` / `1.2662e-9` (512) and `5.3944e-10` / `3.8645e-10` (1024) on owl, `1.0433e-9` (512) and `4.7137e-10` / `4.7165e-10` (1024) on the development host, SkylakeX / Haswell; `check_csd` passes on C-S |
| C5 slab transfers | `h_inf` and `h_g` bitwise equal to separate `field_csd` calls; the flags equal; the compression component's `exact_route_checked` False at every omega, hence `exact_route_all` False where compression is on; on C-S at 1024 cells `unverified` all False | pass |
| C6 records | `continuum_records` bitwise equal to `synthesis.synthesize_modes` with the module's `K_aug`, `S_q`, and `S_e,aug`; `K_aug` against the test's own build within 1e-14; the pressure record equals `x_q[0]` bitwise; `rfft(x) = X` within 1e-13 | pass |
| C7 variance (Y3) | C-A: record covariance against `sum_j Re S_aug,j df`, Sidak bound, `m = 10`, `R = 64` | `max abs t = 1.7153` (bound 4.1544) |
| C8 Welch (Y4) | C-A: `welch_csd` against `expected_welch(S_aug on the band)`, Sidak bound, `m = 4864`, no exclusion | `max abs t = 4.8116` (bound 5.8305) |
| C9 solver spectrum (full) | C7 and C8 on C-S, both kernels | variance `max abs t = 0.2813` (bound 4.1544, `m = 10`); Welch `max abs t = 4.4597` (bound 5.8305, `m = 4864`); identical on the two owl kernels to the printed digits |
| C10 (reported, not a pass/fail check) | the reports' CPSD transfer estimate, band APSD ratios, the APSD drop on C-S, the transported share, and runtimes beside `expected` values | the expected-Welch transfer ratio against `-(alpha0/P0) h_inf,d`, `e = 2.803e-3`; the seed-mean measured ratio `S_hat[1+d,0]/S_hat[0,0]` against the expected-Welch ratio differs by up to `0.43` at the lowest bin (0.03125 Hz) and `0.36` on the bins from 0.0625 Hz upward, the estimator's own error at coherence `0.156` over 64 records of 31 Welch segments, so it is reported and not judged; mean coherence pressure-detector `[0.15635, 0.15635, 0.15635]`; 0.5-2 Hz APSD, `alpha0 = 2.3e-4`: about `2.96e-16`, `alpha0 = 4.5e-4`: about `1.13e-15` per detector (ratio the model's `alpha0^2`); C-S APSD drop 0.2 -> 1.0 Hz, about `2.06e-9` to `8.12e-10` (about three decades calculated and about one decade measured in the reports, [ornl2315] p. 15; a toy slab, no claim); the transported share of the APSD per decade on C-S, the `S_theta alpha0^2 |L(omega)|^2 |h_g|^2` term over the noise-free APSD, per detector at the omegas 0.1, 1, 10, and 30 rad/s (one per decade of the band, identical on both kernels): 0.99634027 / 0.99634347 / 0.99634680 with `|L|^2 = 1.77067e-1` at 0.1 rad/s, 1.42365e-3 / 1.44851e-3 / 1.46225e-3 with `|L|^2 = 2.18518e-6` at 1 rad/s, 2.15002e-18 / 6.94440e-19 / 2.21862e-18 with `|L|^2 = 2.55591e-14` at 10 rad/s, and 7.88642e-24 / 6.75796e-24 / 1.02164e-23 with `|L|^2 = 3.90115e-18` at 30 rad/s; the APSD is carried by the transported term at 0.1 rad/s and by the local term at 1 rad/s upward |
| C11 refusals and imports | every refusal raises `ValueError` naming the input; a fresh interpreter import of the module loads none of `flowing`, `noise_sim`, `noise_field`, `modal` | pass |
| C12 = B14 | shipped workflows bitwise except `source_sha256`, at base and tip | rerun with the landing set on owl (not in this branch's default or full mode) |

## Limits

- Two models only: M-C1 (compression) and M-C2 (transported gas mass).
  The module has no static solver. C10(v) reports a one-group buckling
  estimate for the default void element (absorption and fission scaled
  with density, no delta D), `rho = -D B^2/(sigma_a + D B^2)` with
  `B = pi/L`, `D = 1` cm and `sigma_a` the critical value of the
  `1g-zero_flux-loop` configuration, `-0.0991 %` dk/k per vol %, beside
  the reports' -0.18 % dk/k per vol % ([ornl2315] kb :105); the
  absorption-only void of C-S (`noise_field.void_terms` with
  `c_f = c_r = 0`) has the opposite sign, `+sigma_a/(sigma_a + D B^2)`
  = `+0.901` per unit void; the estimate is a comparison only.
- `alpha0 < ALPHA0_MAX = 0.01` (strictly under 1 %): a slug-flow-scale
  restriction. The reports' 5-MW value is 0.023-0.045 vol %
  ([ornl2318] pp. 39-42).
- `S_theta` has no MSRE value ([ornl2315] p. 15); M-C2 is a labeled
  synthetic driver, off by default.
- The loop laws are labeled (tank-in-series or plug delay); the reports'
  plug-flow calculation predicts sharp `n/T_c` humps the data lack
  ([ornl2318] pp. 17, 39). Precursor-loop mixing of the card's OQ-A7 is
  recorded in the backlog.
- The slab route takes one flowing noise system whose salt speed and mesh
  length match the continuum (1e-12 relative); the compression component
  is never covered by an exact route (`u_p = inf` is not a carrier speed
  of `EXACT_ROUTE_DOMAINS`), so `exact_route_checked` is False there by
  construction, and the flag records it rather than marking an error.
- The statistical C7-C9 values are single-stage Gaussian-record checks
  (the `synthesis` P3 precedent) with fixed seeds; a failure stops for
  the owner rather than reseeding.

## Not a reproduction of the reports

msrnoise does not reproduce the spectra of ORNL-TM-2315 or ORNL-TM-2318.
The two reports ground the mechanisms, the slip form, the loop time, and
the void scale, but the hydraulic matrices their calculations used are
not printed in them ([ornl2318] kb :185-190 only refers to them), so no
nuisance-free reconstruction of their figures is defined here. The module
gives a self-consistent synthetic model per table A and reports its
numbers as comparisons only.
The replication card adds one estimate with stated stand-ins for the
hydraulics, the void coefficient, and the pressure at the voids ("Level c
(phase RC)" below); it does not change this statement.

## Standing localized sources (P2a)

Phase P2a of card TASK-20261025-07 (implementation commit `99ab264` on
branch `void-p2a`, base master `d20e034`; card addendum of 2026-11-11,
section D) adds a thin layer to `msrnoise.void_noise` for two localized
disturbances of a 1-D slab: V8, a blockage as an absorber of variable
strength, and V10, a standing hot spot. No solver code is added: each
source reaches the detectors through `noise_field.element_kernel`, and
the module supplies the source descriptors, the hot-spot term forms,
the detector CSD of several independent sources from factors only, and
Gaussian records that keep each source's strength record as a channel,
the truth for the inverse methods. The continuum of phase P1 (the
sections above) is unchanged: `void_continuum`, `loop_factor`,
`slab_continuum_transfers`, `continuum_csd`, and `continuum_records`
are not touched, and check L12 below compares their outputs bitwise.

Decisions recorded before any result (owner, 2026-11-12, answers to the
card's OQ-B1 to OQ-B7, all defaults): P2a then P2b (OQ-B1 (a)); all
three hot-spot coefficient forms (OQ-B2 (a), (b), and (c)); a
non-positive-definite CSD is refused for the Cholesky record, with
`factor='eigh'` as the opt-in (OQ-B5 (a)). The Cholesky default itself
is the owner's decision of 2026-11-07 (`docs/INVERSE_UQ.md`, 35-43).

### The same sources without this module

A standing localized absorber of variable strength is already a
`noise_sim` mode with a `window` or `gaussian` shape
(`noise_sim.window`, `noise_sim.gaussian`, `noise_sim.explicit`), whose
source spectrum is `spectra.white_csd` or `spectra.lowpass_csd` (the
Lorentzian below is `lowpass_csd` at corner `1/(2 pi tau)`).
`run_noise` takes the modes and spectra from YAML (the CI case
`configs/noise/flowing_slab_1g_windows.yaml` uses window detectors and
white sources), `synthesis.synthesize_modes` makes records from them,
and `feedback.kernel` gives the same modes at power. This module is
what those routes lack: independent sources with their own spectrum laws
and source-channel records that reproduce across BLAS kernels. It is
not a different physical model.

### Model (L1-L6)

A source is one real scalar process `q(omega)` with a fixed real spatial
factor `s_q(x)`, `p_q(x, omega) = q(omega) s_q(x)`; it is coherent in
space (a rank-1 contribution).

1. **L1 spectrum laws** (one-sided per Hz, in the source's amplitude
   unit squared): a nonnegative scalar (white);
   `lorentzian_psd(level, correlation_time_s)`,
   `level/(1 + (omega tau)^2)` with `tau > 0`; `band_psd(level, f_lo_hz,
   f_hi_hz)`, `level` where `f_lo <= omega/(2 pi) <= f_hi` (both edges
   included) and 0 elsewhere, `0 <= f_lo < f_hi`; or any callable of
   `omega` (rad/s). `level` is finite and nonnegative.
2. **L2 shapes** (real, one value per cell, never normalized):
   `'window'` `[x_lo, x_hi]`, the overlap fraction of each cell;
   `'gaussian'` `(x0, width)`, `exp(-(x_c - x0)^2/(2 width^2))` sampled
   at the cell centers `x_c` (the `noise_sim` definition, not a cell
   average); `'explicit'`, a finite real `(n,)` array, not all zero. A shape
   whose cell values are all zero is refused, a gaussian included
   (center far off the slab, or every cell value underflows; added in
   `d38ee28` after round 1, REV-99ab264-01, not a card rule). On
   a slab the factor is the `cell_values` of the `noise_sim` shape.
3. **L3 terms.** The blockage takes the caller's element terms (for
   example a relative absorption term). The hot spot takes
   `hot_spot_terms`, per kelvin of salt temperature, in exactly one of
   three forms:
   - `'production'`: one relative fission term with weight 1 on every
     group with `nu_sigma_f > 0` and coefficient `alpha_per_K` (finite,
     nonzero), the default channel form of `msrnoise.feedback`;
   - `'derivative'`: `sigma_a_per_cm_K` and `nu_sigma_f_per_cm_K` (a
     scalar or one value per group, not both all zero), as `'1/cm'`
     absorption and fission terms whose group weights are the
     derivatives and whose coefficient is 1.0; or `channels=`, a
     `feedback.DerivativeChannels` whose graphite arrays are all exactly
     zero (refused otherwise: the graphite follows the salt only in
     P2b);
   - `'expansion'`: `noise_field.void_terms(system, c_a=beta_V c_a,
     c_f=beta_V c_f, c_r=beta_V c_r)` with `expansion_per_K = beta_V >
     0` (a temperature rise acts as a void of fraction `beta_V dT`).

   No delta D enters any form.
4. **L4 transfer.** `h_q(omega) = K_T(omega) s_q`, with `K_T =
   noise_field.element_kernel(system, detectors, terms_q, omega)` of
   shape `(D, n)`. No exact route covers a standing localized source, so
   `exact_route_checked` is False at every omega by construction, with
   the note "standing localized sources: partial windows and explicit
   covariances are not exact-route checked
   (`EXACT_ROUTE_NOT_CHECKED`)".
5. **L5 CSD.** The sources are independent:
   `S_y = sum_q g_q g_q^H + S_e`, `g_q = sqrt(S_q) h_q`, each term
   exactly Hermitian. Powers add; amplitudes never do.
6. **L6 records.** Channels `0..Q-1` are the source strengths (the unit
   of each source) and `Q..Q+D-1` the detectors:
   `S_aug = sum_q S_q k_q k_q^H + (0 (+) S_e)`, `k_q = (e_q; h_q)`.
   One call of `synthesis.synthesize_csd` makes the records with
   `factor='cholesky'` by default (owner, 2026-11-12, OQ-B5). The module
   refuses before that call, with a `ValueError` naming the detector or
   the source and the first band bin, when a detector's noise level is
   not positive at a band bin (no noise counts as 0) or a source's `S_q`
   is not positive at a band bin. `factor='eigh'` is the opt-in and takes
   those cases, at the price of a record that depends on the BLAS kernel
   when eigenvalues repeat (`docs/SPACE_TIME_NOISE.md`, 15.5).

### API summary (localized sources)

| Object | Purpose |
| --- | --- |
| `LOCALIZED_SHAPES = ('window', 'gaussian', 'explicit')` | the spatial factors of L2 |
| `HOT_SPOT_FORMS = ('production', 'derivative', 'expansion')` | the hot-spot term forms of L3 |
| `LOCALIZED_KINDS = ('absorber', 'hot_spot')` | V8 and V10 |
| `lorentzian_psd(level, correlation_time_s)` | callable of omega, with a `.record` dict (law, inputs, corner, definition) |
| `band_psd(level, f_lo_hz, f_hi_hz)` | callable of omega, with a `.record` dict |
| `localized_source(name, *, kind, psd, amplitude_unit, shape, x_lo_cm=None, x_hi_cm=None, x0_cm=None, width_cm=None, values=None)` | frozen `LocalizedSource` with full validation; `psd_column(omega)`, `describe()` |
| `hot_spot_terms(system, *, form, alpha_per_K=None, sigma_a_per_cm_K=None, nu_sigma_f_per_cm_K=None, channels=None, expansion_per_K=None, c_a=1.0, c_f=1.0, c_r=1.0)` | the element terms of a hot spot, one form per call |
| `slab_localized_transfers(system, detectors, terms, source, omega_rad_s)` | `h` `(F, D)`, `shape_cells`, band flags, all-False `exact_route_checked` with its note, descriptions; flowing and stagnant systems |
| `localized_csd(h, sources, omega_rad_s, noise_csd=None)` | `S_y`, the factors `(Q, F, D)`, `S_q` `(F, Q)`, APSD, coherence, phase; source names unique |
| `localized_records(h_band, sources, fs, N, band_hz, seed, *, noise_csd_band=None, factor='cholesky', verified_band_hz=None, outside='refuse', unverified=None, provenance=None)` | the `synthesize_csd` result plus `channels`, `units`, `S_aug`, `S_q`, `h`, descriptions |
| `conventions()` | gains the localized definitions; nothing landed changes |

Module-level imports are unchanged (numpy, `spectra`, `synthesis`);
`noise_sim`, `noise_field`, and `feedback` are imported inside the
functions that need them.

Grounding: `LocalizedSource.describe()` reports the strength, spectrum,
position, and extent of every source as `'labeled assumption'`. No
knowledge-base card gives a blockage strength, a blockage spectrum, a
hot-spot temperature spectrum, or a hot-spot size; the literature
pointers it lists are the handbook's local-component reach of 10-20 cm
(p. 1666), Figs. 12-13 (p. 1693) and the usable band above 0.1 Hz
(p. 1694), the temperature coherence below 1 Hz (p. 1727), the MSRR
study's eight radial positions for a channel blockage (p. 5, sec. 3.4),
and the MSR temperature coefficients of Suzuki and Shimazu (Table 3,
p. 577). `amplitude_unit` is a recorded label (`'relative'`, `'1/cm'`,
`'K'`) and is not checked against the terms.

### Test systems and spectra (labeled assumptions)

Fixed by the card before any result; every number is a labeled
assumption (nothing in the reports or the knowledge base grounds it).

- **SYS-1**: the C8 system `1g-zero_flux-loop` (`sigma_a` supplied, loop
  8.0 s, return fraction 1.0, zero-flux faces, `verified_band_rad_s =
  (0.1, 1.0e+3)`) on `mesh.slab_1d(100.0, n)` with `n = 512` (default)
  and 1024 (full); window detectors `w<z>` over `[z - 1, z + 1]` cm,
  `z = 15, 45, 75`, normalization `'own'`. **SYS-2**: the same with
  `msr_2g_flowing`, `sigma_a` = `C8_CRITICAL_SIGMA_A['2g-zero_flux-loop']`,
  detector `groups=(1.0, 1.0)`, 512 cells.
- **BLK** (kind `'absorber'`): window `[29.0, 31.0]` cm, one relative
  absorption term of coefficient 1.0, `lorentzian_psd(1.0e-6, 1.0)`
  (relative^2/Hz, tau 1 s; rms 5.0e-4 over all frequencies, our
  arithmetic `sqrt(level/(4 tau))`).
- **HS** (kind `'hot_spot'`): gaussian `x0 = 60.0`, `width = 3.0` cm,
  `hot_spot_terms(system, form='production', alpha_per_K=-8.712e-5)`,
  `lorentzian_psd(1.0, 5.0)` (K^2/Hz, tau 5 s; rms 0.224 K).
- **L-A** (default records): synthetic transfers on `z = (15, 45, 75)`
  cm, `tau = 0.5` s, `h_BLK,d = exp(-|z_d - 30|/10)/(1 + i omega tau)`,
  `h_HS,d = -4.356e-3 exp(-|z_d - 60|/10)/(1 + i omega tau)`;
  `S_e = diag(1e-3 max_f APSD_d)`; `fs = 16` Hz, `N = 2**14`,
  `M = 2**10`, band `(0.1/(2 pi), 30.0/(2 pi))` Hz (4873 bins); `R =
  64` records; seeds `numpy.random.SeedSequence(2026111101).spawn(64)`.
- **L-S** (full): SYS-1 at 1024 cells, `h` from
  `slab_localized_transfers` for BLK and HS, `S_e` and grid as L-A,
  seeds `SeedSequence(2026111102).spawn(64)`.

### Checks L1-L12

Definitions are in the card (addendum of 2026-11-11, section D);
`e(x, ref) = max|x - ref|/max|ref|` unless stated, and a statistic
exactly at its bound passes. Tests: `tests/test_void_noise_p2a.py`
(default mode; `MSRNOISE_VOID_P2A_FULL=1` adds the full mode).
The measured values are in the review of this phase
(`.collab/reviews/2026-11-12-void-p2a-claude__claude-opus-5-5-r1.md`,
"Values of record") and are entered below the table and in
`docs/VERIFICATION.md`, rung 50.

| Check | Rule (fixed before any result) |
| --- | --- |
| L1 spectra | the three laws against the test's own closed forms within 1e-15 relative at 50 log-spaced omegas on [1e-3, 1e+3] rad/s; `lorentzian_psd` against `spectra.lowpass_csd(f, level, 1/(2 pi tau))[:, 0, 0]` within 1e-14 relative; the band law equals `level` exactly at `f_lo` and `f_hi` and 0.0 at `numpy.nextafter` outside each |
| L2 shapes | `shape_cells` bitwise equal to the `noise_sim` shape's `cell_values`; the window against the test's own overlap fractions within 1e-15 absolute, for three windows: [29, 31] and [29.03, 31.07] cm (the card's pair) and [28.90625, 31.0546875] cm (= [148 dx, 159 dx], added before any result). At 512 cells (dx = 0.1953125 cm) the first two are not on faces (29/dx = 148.48, 31/dx = 158.72; at 1024 cells 296.96 and 317.44), so only the third is; the card's statement that [29, 31] lies on faces is wrong, and the bound is unchanged; the gaussian's maximum is not rescaled (value at the cell whose center is nearest `x0` within 1e-15 of the test's formula) |
| L3 transfers | BLK and HS on SYS-1 at the 14 omegas of `OMEGA_Q_RAD_S`: (a) `h` bitwise equal to the test's `element_kernel(...) @ s`; (b) `e` against `noise_field.kernel(..., method='adjoint')['K'][:, :, 0]` `<= 1e-13` per omega; (c) BLK against `field_csd(system, D, terms, propagating(system, 1.0, u_p=math.inf, window=(29.0, 31.0)))['rank1_factor']`, `e <= 1e-13` per omega. Reported: `e` against `method='forward'` and against `noise_sim.kernel` (a route difference; the near-pole rule forbids a fixed bound) |
| L4 hot-spot forms | SYS-1 and SYS-2 (512 cells) at 0.1, 1, 10, and 30 rad/s, HS shape, `beta_V = 2.0e-4` /K: (a) `'production'` bitwise equal to the test's relative fission term; (b) `'expansion'` with `c_r = 0` against `'derivative'` built from `feedback.density_channels(beta_V, {'sigma_a': 1.0, 'nu_sigma_f': 1.0}, system)` as `channels=`, `e <= 1e-13`; (c) `'expansion'` with defaults against `beta_V` times `element_kernel(system, D, void_terms(system), omega) @ s`, `e <= 1e-13`; (d) per-group arrays against `channels=` with the same numbers, bitwise |
| L5 CSD | BLK + HS on SYS-1 at the 14 omegas: (a) `S_y` against the test's `sum_q S_q h_q h_q^H` in mpmath at 50 digits, `e <= 1e-14` per omega; (b) `S_y == S_y^H` bitwise; (c) BLK alone with white level 2.5e-6 against `field_csd(..., propagating(system, 2.5e-6, u_p=math.inf, window=(29.0, 31.0)))['S_y']`, `e <= 1e-13` per omega; (d, full) `S_y` passes `spectra.check_csd` at every band bin of L-S. Reported: whether `field_csd` with `explicit_covariance(S_q s s^T)` is refused at each omega |
| L6 records | (a) `localized_records` bitwise equal, every array, to `synthesis.synthesize_csd(S_aug, ..., factor='cholesky')` with the same seed; (b) `S_aug` against the test's own build within 1e-14 relative; (c) `rfft(x) = X` within 1e-13 and the channel order as fixed; (d) `factor='eigh'` equals the `eigh` call bitwise; (e) record 0 of L-A against the committed fixture `tests/fixtures/void_noise_p2a_record0.json` (first 64 samples of each of 5 channels, written on owl's native kernel by `tests/fixtures/make_void_noise_p2a_references.py`), `max|x - fixture| <= 1e-12 max|x|` per channel on both kernels |
| L7 variance | L-A: the record covariance of the 5 channels against `sum_{j in B} Re S_aug,j df`, upper triangle with the diagonal, `m = 15`, `max abs t <= 4.2719` (the card's Sidak bound) |
| L8 Welch | L-A: `welch_csd` against `expected_welch(S_aug on the band, ...)['E']` on Welch bins 2 to 305: Re of the diagonal, Re and Im of the strict upper triangle (`m = 7600` with no exclusion, bound 5.9450; recomputed from the actual `m`), with the exclusion rule of the P1 Y4 reading; single stage, no reseeding |
| L9 slab spectrum (full) | L7 and L8 on L-S, both kernels |
| L10 (reported, full) | (i) the phase of BLK's `h_d` across the three detectors on SYS-1 at 1024 cells and 1 Hz, beside the handbook's Fig. 12 spread of 174-180 deg for an absorber of variable strength (a 1-D one-group toy against a 2-D two-group figure: no claim); (ii) BLK's `abs(h_d)` against the detector's distance from the window beside the 10-20 cm local-component reach (handbook p. 1666); (iii) BLK's normalized `S_y` against the `inverse.dictionary` raw atom of the same window, type `abs`, on SYS-1 at 512 cells at `omega_ref = 0.3` rad/s, both scaled to unit trace (coherent against spatially white); (iv) the band-integrated detector variance of BLK and of HS; (v) runtimes |
| L11 refusals and imports | each refusal raises `ValueError` naming the input: unknown law, shape, kind, or form; a negative or non-finite level; `tau <= 0`; `f_lo >= f_hi` or `f_lo < 0`; shape inputs missing, superfluous, or non-finite; a window outside the slab; an explicit shape of the wrong length, complex, or all zero, and a gaussian whose cell values on the slab are all zero (the latter added in `d38ee28` after round 1, REV-99ab264-01, not a card rule); zero or two hot-spot forms; a `channels` with a nonzero graphite array; `alpha_per_K` zero; `beta_V <= 0`; duplicate source names; `h` of the wrong shape or not finite; a `noise_csd` of the wrong shape; the two Cholesky refusals of L6 (each shown to pass with `factor='eigh'`). A fresh interpreter `import msrnoise.void_noise` loads none of `flowing`, `noise_sim`, `noise_field`, `modal`, `feedback`, `time_domain`, `inverse` |
| L12 = C12/B14 | the shipped workflows bitwise except `source_sha256`, at base and tip, and `tests/test_void_noise_p1.py` unchanged and passing in both modes on both kernels |

The card also lists a minimum set of mutants to kill (among them the Lorentzian without the square or in Hz, a band edge
excluded, amplitudes summed in place of powers, `h` conjugated, a
normalized shape, `'production'` as an absorption term, a flipped
`beta_V` sign, detectors ordered before sources, the default factor
`'eigh'`, the Cholesky pre-check dropped, and `exact_route_checked`
True). The kill matrix is the cluster record
`00runs/necluster_pytest_2026-11-13_void-p2a-ta3-mut-b/` (job
`20261113T011012Z-f0ef6933`, worker 0, Haswell): 64 mutants, 63
killed, M23 not killed (the earlier record,
`00runs/necluster_pytest_2026-11-12_void-p2a-ta-mut/`, had 55 killed
and M23). M23 (the
triangle mirrored from the other side) differs from the module by at
most 1 ulp (2.2e-16 relative) and is exactly Hermitian either way, so
it is equivalent. The two mutants that survived the earlier record (a
window ending exactly at `L` refused, and `apsd` of the noiseless `S_y`
returned) are killed in this one.

The card quotes planner probes made before the code existed (not of
record): the BLK window route is bitwise `field_csd` with a propagating
covariance at `u_p = inf` (L3 (c), L5 (c)), and the adjoint route differs
from the forward route by about 1.3e-12 near the pole, a route
difference. The values of record, below, replace them: the forward
route differs by 2.87e-13 (BLK) and 3.13e-13 (HS) at 512 cells and
1.33e-12 and 1.16e-12 at 1024 cells (owl native); L3 (c) is bitwise at
both meshes; L5 (c) is not bitwise but within 3.4e-16, unlike the probe.

#### Values of record

Source: the review above, "Values of record"; native is owl
(SkylakeX), Haswell is cluster worker 0 (job `20261113T005231Z-470d7188`).
`e` is the relative maximum difference defined above; 512 / 1024
are the mesh sizes.

| Check | Native | Haswell |
| --- | --- | --- |
| L3 (b) `e` vs adjoint, BLK, HS; 512 / 1024 | 2.11e-16, 1.56e-15 / 2.56e-16, 9.92e-16 | 2.11e-16, 1.56e-15 / 2.56e-16, 1.12e-15 |
| L3 (c) BLK vs rank-1 factor; 512 / 1024 | 0 (bitwise) / 0 | 0 / 0 |
| L3 reported, vs forward route, BLK, HS; 512 / 1024 | 2.87e-13, 3.13e-13 / 1.33e-12, 1.16e-12 | 2.83e-13, 3.13e-13 / 1.33e-12, 1.17e-12 |
| L4 (b) G = 1, 2 / (c) G = 1, 2 | 0, 0 / 1.75e-15, 1.11e-15 | 0, 0 / 1.64e-15, 1.11e-15 |
| L5 (a) vs mpmath; 512 / 1024 | 4.15e-16 / 2.58e-16 | 4.14e-16 / 2.78e-16 |
| L5 (c) vs `field_csd`; 512 / 1024 | 3.35e-16 / 3.15e-16 | 3.35e-16 / 3.15e-16 |
| L6 (e) max abs difference to the fixture, 5 channels | 0.0 | sources 0.0; detectors 2.1e-16, 9.7e-16, 8.1e-16 relative (bound 1e-12) |
| L7 L-A max abs t (m = 15, bound 4.2719) | 0.7775 | 0.7775 |
| L8 L-A max abs t (m = 7600, bound 5.9450, 0 excluded) | 5.1503 | 5.1503 |
| L9 L-S variance max abs t (m = 15) | 1.0879 | 1.0879 |
| L9 L-S Welch max abs t (m = 7600, 0 excluded) | 4.2521 | 4.2521 |

Readings, reported, no claim (both kernels agree to the last printed
digit unless noted):

1. L5 reported: `explicit_covariance` is refused at 0 of 14 omegas on
   both meshes. Probe P-3 of the card refused a different, rank-2
   class covariance on another system, so the two do not contradict.
2. L10 (i): the phase of BLK's `h_d` at 15, 45, 75 cm is 126.27,
   125.38, 124.48 deg, a spread of 1.79 deg, against the handbook's
   174-180 deg for a 2-D two-group figure. The absolute phase of this
   toy is about 125 deg, not 174-180 deg.
3. L10 (ii): `|h_d|` is 6.60, 6.53, 6.43 at distances 15, 15, 45 cm.
   It is flat, because the global component dominates this
   near-critical toy; the 10-20 cm local reach is not visible.
4. L10 (iii): `e_pair` is 2.576e-5.
5. L10 (iv): band variances of BLK 3.847e-5, 3.798e-5, 3.724e-5 and of
   HS 1.867e-6, 1.893e-6, 1.899e-6 (dimensionless: the detectors use
   the `'own'` normalization, so these are relative readings squared,
   integrated over the band).
6. L10 (v): the L-S campaign of 64 records took 30.3 s native and
   24.2 s on Haswell.

### Limits of the localized sources

1. One real scalar strength per source, coherent in space (the
   dictionary's atoms are spatially white).
2. Gaussian strength records: no intermittent or growing blockage. The
   time domain takes a sampled law, `time_domain.sampled_law`, for that.
3. No delta D and no flow change (the blockage as a flow change is
   phase V9, later).
4. A prescribed salt temperature, not one driven by the flux; the
   closed loop is `msrnoise.feedback`'s, and its `kernel` output for a
   `noise_sim` mode may be passed as `h`. The salt-carried hot spot with
   heat exchange is phase P2b (next section).
5. The gaussian is sampled at the cell centers, not averaged over cells.
6. No exact route covers these sources; `exact_route_checked` is False
   by construction.
7. Every test number above is a labeled assumption.

## Salt-carried hot spot with heat exchange (P2b)

Phase P2b of card TASK-20261025-07 (implementation commit `cb43fa1` on
branch `void-p2b`, base `dc64274`; card addendum of 2026-11-11, section
E) adds V10 as a plume to `msrnoise.void_noise`: a salt temperature
fluctuation imposed at `x_s` is carried downstream by the salt and
exchanges heat with the graphite. It is the continuum limit of the
salt and graphite rows of `msrnoise.feedback`, so the transport law is
grounded there; every number below is a labeled assumption. P2a is used
unchanged: `localized_csd` and `localized_records` take a `PlumeSource`
wherever they take a `LocalizedSource`, with the same arithmetic. No
other module is edited. The values of the checks are in "Values of
record" below.

### Model (PL-M)

1. **Temperature.** For `x >= x_s` and zero upstream,
   `T(x, omega) = T_s(omega) exp(-kappa (x - x_s))`, with
   `kappa(omega) = (i omega/u)(1 + a_f/(i omega + a_g))`, where
   `a_f = hA/M_f` and `a_g = hA/M_g` (1/s, both >= 0). With `a_f = 0`
   the pattern is frozen, `kappa = i omega/u`. `a_f > 0` needs
   `a_g > 0` (otherwise the graphite would have no heat capacity) and
   is refused otherwise. Re `kappa = omega^2 a_f/(u (a_g^2 + omega^2))
   >= 0`. Single pass: the temperature does not return through the
   loop. Harmonic convention exp(+i omega t).
2. **Graphite.** `Gamma(x, omega) = T(x, omega) a_g/(i omega + a_g)`.
3. **Plume factor.** `w_k` is the exact cell average of
   `exp(-kappa (x - x_s))` over the part `[alpha_k, beta_k]` of cell `k`
   at or beyond `x_s` (length `l_k`, cell width `dx_k`):
   `w_k = (l_k/dx_k) exp(-kappa (alpha_k - x_s)) E1(kappa l_k)`,
   `E1(z) = (1 - exp(-z))/z`. Cells wholly upstream of `x_s` are exactly
   0.0; the phase is referenced to `x_s`. For `|z| <
   PLUME_SERIES_RADIUS` (0.5, a choice of the implementation, not
   fixed by the card) `E1` is
   summed by its series, degree 20 (21 terms), to avoid the cancellation of the
   plain form.
4. **Transfer.** `h = K_T,salt w + [a_g/(i omega + a_g)] K_T,graphite
   w`, with `K_T,* = noise_field.element_kernel(system, detectors,
   terms_*, omega)`; the second term only when graphite terms are
   given. The graphite terms are element terms per kelvin of graphite
   temperature (for example `hot_spot_terms(...)` with the graphite
   coefficient), with the same unit set as the salt terms.
5. **CSD and records.** As L5 and L6 of P2a, with the plume's
   temperature PSD `S_T` (K^2/Hz) as `S_q`; the strength channel of
   `localized_records` has unit `'K'`.

`exact_route_checked` is False at every omega by construction, with the
note that partial windows and exchange-decayed patterns are not
exact-route checked. `thermal_note` reads "analytic transport: no
upwind damping; compare `feedback.thermal_omega_res`; for fission terms
(the delayed-neutron source riding the plume) the bound is
`noise_sim.advected_omega_res` (`noise_field.field_csd` flags
`propagating_unverified` above it)": the analytic plume has none of the
first-order upwind damping of the feedback rows above `omega_T`.

### API summary (plume)

| Object | Purpose |
| --- | --- |
| `plume_source(name, *, psd, x_s_cm, salt_speed_cm_s, core_length_cm, exchange_salt_per_s=0.0, exchange_graphite_per_s=0.0)` | frozen `PlumeSource` with full validation; `psd_column(omega)`, `decay(omega)`, `graphite_factor(omega)`, `describe()` (transport law `'grounded'`, every number `'labeled assumption'`) |
| `plume_decay(omega_rad_s, *, salt_speed_cm_s, exchange_salt_per_s, exchange_graphite_per_s)` | `kappa` `(F,)` in 1/cm |
| `plume_factor(edges_cm, omega, plume)` | `w` `(n,)` at one omega on cell edges that span the plume's core within 1e-12 relative |
| `slab_plume_transfers(system, detectors, terms_salt, plume, omega_rad_s, terms_graphite=None)` | `h` `(F, D)`, `kappa`, `graphite_factor`, `plume_factor` `(F, n)`, band flags, all-False `exact_route_checked` with its note, `thermal_note`, descriptions |
| `PLUME_SERIES_RADIUS`, `PLUME_THERMAL_NOTE` | the series threshold and the note |
| `localized_csd`, `localized_records` | accept a `PlumeSource` wherever a `LocalizedSource` is accepted |

`slab_plume_transfers` refuses a system that is not flowing (a
stagnant one included) and one whose salt speed or mesh length differs
from the plume's by more than 1e-12 relative. `conventions()` gains the
keys `plume`, `plume_factor`, and `plume_transfer`. Module-level imports
are unchanged; `noise_sim` and `noise_field` are imported inside
`slab_plume_transfers`.

### Test systems and spectra (labeled assumptions)

Fixed by the card before any result.

- **SYS-1** as in P2a. Exchange sets from `M_f` = 1.8e+6 J/K and
  `M_g` = 6.444e+6 J/K (the thermal model of `msrnoise.feedback`):
  **EX-0**, `a_f = a_g = 0`; **EX-M**, `hA` = 3.6e+4 W/K (`a_f` =
  2.0e-2 1/s, `a_g` = 3.6e+4/6.444e+6 1/s); **EX-S**, `hA` = 3.6e+6 W/K,
  100 times EX-M (a labeled strong exchange).
- **PLM**: `x_s` = 30.0 cm, `lorentzian_psd(1.0, 5.0)` K^2/Hz, EX-M,
  salt terms `hot_spot_terms(form='production', alpha_per_K=-8.712e-5)`,
  graphite terms of the same form with `-6.66e-5`.
- **Feedback model of PL3**: `ThermalModel(power_W=0.0,
  salt_heat_capacity_J_per_K=1.8e+6,
  graphite_heat_capacity_J_per_K=6.444e+6, conductance_W_per_K=hA,
  salt_power_fraction=0.934, loop_return_fraction_T=0.0, nodes='cells')`
  with `ProductionChannels(-8.712e-5, -6.66e-5)` and one
  `inlet_temperature_mode`.

### Checks PL1-PL8

Definitions are in the card (addendum of 2026-11-11, section E);
`e(x, ref) = max|x - ref|/max|ref|` unless stated. Tests:
`tests/test_void_noise_p2b.py` (default mode;
`MSRNOISE_VOID_P2B_FULL=1` adds the full mode).

| Check | Rule (fixed before any result) |
| --- | --- |
| PL1 factor | `plume_decay` against the test's closed form within 1e-15 relative; `plume_factor` against an mpmath (50 digits) cell average on 512 and 1024 uniform cells of 100 cm, `x_s` in {0.0, 30.0, 30.03} cm, EX-0, EX-M, EX-S, the 14 omegas of `OMEGA_Q_RAD_S`: absolute error <= 1e-13 (every `abs(w_k) <= 1`); at omega = 1e-6 rad/s: <= 1e-14; cells upstream of `x_s` exactly 0.0 |
| PL2 reduction to the landed route | (a) EX-0: `plume_factor * exp(-i omega x_s/u)` against `noise_field.propagating(system, 1.0, u_p=u, window=(x_s, L)).factor(omega)`, absolute difference <= 1e-12 at the three `x_s`, 512 and 1024 cells, 14 omegas. (b) at `x_s = 0` with absorption terms, `h` against `field_csd(..., propagating(system, 1.0))['rank1_factor']`, judged by the term-scale bound in the decision below |
| PL3 against `msrnoise.feedback` at zero power | `x_s = 0`; EX-M and EX-S; the seven omegas of `OMEGA_Q_RAD_S` at or below 1.0 rad/s, all below `omega_T` = 1.280 rad/s at 1024 cells. (a) `e_T = max_k abs(dT_salt,k - w_k)/max_k abs(w_k) <= 2e-2` at 1024 cells and `e_T(1024) < e_T(256)`, per omega and exchange set. (b) `e_K = max_d abs(h_d - K_d)/abs(K_d) <= 2e-2` at 1024 cells and `e_K(1024) < e_K(256)`, `K` the inlet mode's column of `feedback.kernel`, salt and graphite coefficients both on. The 2e-2 is `feedback.THERMAL_EPS`; these are first-order upwind differences of the feedback rows; accuracy and the decrease are judged, not an order |
| PL4 graphite follower | at zero power, per cell with `abs(dT_salt) > 1e-6 max abs(dT_salt)`: `dT_graphite/dT_salt` of `feedback.kernel` against `a_g/(i omega + a_g)` within 1e-12 relative; the module's graphite factor against the test's formula within 1e-15 |
| PL5 CSD and records | PLM + BLK on SYS-1: `localized_csd` and `localized_records` with the plume bitwise equal to the test's own P2a-route calls with `h` from `slab_plume_transfers`; L6 (a)-(c) repeated on L-A with `h_PLM,d = -4.356e-3 exp(-kappa_M (z_d - 30)_+) 1[z_d >= 30]/(1 + i omega tau)` (`kappa_M` of EX-M at `u` = 20 cm/s) and seeds `SeedSequence(2026111103).spawn(64)`; one statistical family, L8's reading with `m` recomputed (single stage); P2a's test module passes unchanged |
| PL6 (reported, full) | see "Reported items" below |
| PL7 refusals and imports | each raises `ValueError` naming the input: `x_s` outside [0, L); `u <= 0`; a negative exchange rate; `a_f > 0` with `a_g = 0`; the slab mismatches; a stagnant system; graphite terms whose unit differs from the salt terms'; shape errors. The import rule of L11 |
| PL8 = L12 | the shipped workflows and P1, P2a outputs bitwise unchanged |

The card also lists the minimum mutants to kill: `kappa` without the
exchange term; `a_f` and `a_g` swapped; `a_f/(i omega - a_g)`;
`exp(+kappa ...)`; the phase referenced to 0; cell-center sampling in
place of the cell average; the cut cell's `l_k/dx_k` dropped; upstream
cells filled; the graphite factor as `i omega/(i omega + a_g)`; the
graphite term added without its factor; `terms_graphite` ignored; the
series threshold moved so that the plain formula is used at `|z|` =
1e-9; `u` taken from the system without the match check; and
`exact_route_checked` True. The kill matrix is in "Values of record".

#### Post-results decision: PL2 (b) (owner, 2026-11-13)

Original definition (card, section E): PL2 (b) compared the two routes
within 1e-12, `e <= 1e-12` per omega. Implementation `cb43fa1` read
2.27e-12 at 512 cells and omega = 17.78 rad/s (1024 cells: 2.42e-13,
passing). At that point the sum `sum_k abs(K_dk) abs(w_k)` exceeds
`abs(h)` by a factor of 8.3e3, both routes' cell factors are about
1e-14 off the exact ones, and the landed `field_csd` route is itself
1.32e-12 off an extended-precision transfer, so no faithful route meets
a fixed 1e-12 there (card execution record, 2026-11-13). The check
stopped for the owner.

Decision (owner, 2026-11-13, "Term-scale bound, NRH 40 style"): PL2 (b)
is judged as `max abs(h - h_fc) / max_d sum_k abs(K_dk) abs(w_k) <=
1e-13`, with `h_fc` the `field_csd` route's transfer, the term scale of
the NRH 40 rule. The card records about 2.7e-16 at the former failing
point (512 cells, omega = 17.78 rad/s); the independent recomputation
reads 2.75e-16 there (see "Values of record"). The bound
was not fixed before the result: it replaces the original after it, and
the original reading, 2.27e-12 at that point, stays on record. Declined
by the owner: judging each route against an extended-precision solve
within `C kappa_1 eps` (NRH 41), and keeping 1e-12 at 1024 cells only.

### Reported items (PL6; settings fixed, none judged)

Each uses a later landing as it stands. The values are in "Values of
record" (full mode).

1. **R-F1, `inverse.flow`.** A one-channel `void_speed_model` on SYS-1
   at 1024 cells with the salt terms as the channel's terms; `B` = 12
   block frequencies `numpy.geomspace(0.3, 10.0, 12)` rad/s, `L_b` =
   64; fixed part `diag(1e-3 max_b APSD_d)` of the EX-0 plume from
   `x_s = 0` at `S_T = lorentzian_psd(1.0e-2, 5.0)`; levels the truth.
   Reported: `model.m([20.0])` against the plume transfer (`e`);
   `void_speed_fisher` at `u` = 20 cm/s for `'level'` and `'per_block'`
   (`se_rel`, `identifiable`); `void_speed_bias` with `delta_S = c
   S_BLK`, `c` such that `sum_b tr(delta_S_b) = 0.01 sum_b
   tr(S_plume,b)`.
2. **R-F2, the limit of `inverse.flow`.** `inverse.flow` builds
   `propagating(system, 1.0, u_p=1.0)` with no window, so it is
   full-window only. A plume from the inlet without heat exchange is
   one of its rank-1 channels; a plume that starts at `x_s > 0`, or one
   with heat exchange, cannot be fitted by it. The inverse code is not
   changed; the orchestrator records the item in the backlog for
   TASK-20261012-03.
3. **R-T1, time domain.** `time_domain.gain` of the BLK mode on SYS-1
   at 256 cells, omega = 1 rad/s, `linear=True` against `linear=False`
   at amplitudes 1e-4, 1e-3, 1e-2 (zero power), and with `feedback=`
   the at-power model (`power_W` 8.0e+6) at 1e-3, 1e-2, 1e-1. A run over
   15 min wall on owl is recorded as not finished, with its wall time.
4. **R-U, above `omega_T`.** PL3's errors at the seven omegas above
   1 rad/s, where the analytic factor lacks the upwind damping of the
   feedback rows.

### Values of record

Sources: the full-mode run of the shipped tests on a Haswell cluster
worker (`00runs/necluster_pytest_2026-11-13_void-p2b-ta-mut/outputs/
p2b-full.log`), and the independent recomputation and run list of the
review `.collab/reviews/2026-11-13-void-p2b-claude__claude-opus-5-5-r1.md`
(owl native, owl forced Haswell, and a worker; identical to the digits
printed). Where the two differ the review's number is marked. Probes
quoted in the card (for example 1.12e-2 for the PL3 (a)
temperature error, measured 1.115e-2) were made before the code
existed and are not of record.

| Check | Bound | Measured |
| --- | --- | --- |
| PL1 decay | 1e-15 relative | 2.312e-16 largest (log); 2.82e-16 against a 40-digit kappa (review) |
| PL1 factor | 1e-13 absolute | 2.461e-14 largest (EX-M, 1024 cells, `x_s` = 0); EX-0 1.337e-14, EX-S 8.886e-16 |
| PL1 factor, omega = 1e-6 | 1e-14 | 2.220e-16 largest |
| PL1 one-cell E1 | series radius 0.5 | 2.414e-16 largest relative |
| PL2 (a) | 1e-12 | 1.698e-14 largest (1024 cells, `x_s` = 30.0) |
| PL2 (b), ruled bound | 1e-13 | 4.091e-16 (512 cells), 5.270e-16 (1024); 2.75e-16 at 512 cells, 17.78 rad/s (review) |
| PL2 (b), original definition `e` (not the judged bound) | 1e-12 | 2.274e-12 (512 cells, 17.78 rad/s), 2.418e-13 (1024) (review) |
| PL3 (a) `e_T(1024)` | 2e-2 | 1.115e-2 (EX-M), 5.804e-3 (EX-S); ratio to `e_T(256)` at most 0.257 |
| PL3 (b) `e_K(1024)` | 2e-2 | 6.060e-3 (EX-M), 1.190e-2 (EX-S); ratio at most 0.255 |
| PL4 | 1e-12 relative | 6.638e-16 largest (log); 5.73e-16 (review) |
| PL5 `S_y` against mpmath | - | 2.595e-16 |
| PL5 family | max abs t <= 5.945, m = 7600 | 4.527 (seed 2026111103); 3.842 (review, seed 7031113) |

`omega_T` is 1.2800 rad/s at 1024 cells. In PL2 (b) the sum over
terms exceeds `abs(h)` by a factor of 8.26e3 at the point read, and the
`field_csd` route is 1.28e-12 (relative) off the product of the kernel
with the exact cell factors (review).

PL6 (reported, none judged; log lines of `p2b-full.log`):

1. R-F1: `e` of `model.m([20])` against the plume transfer 1.643e-15;
   `void_speed_fisher` `'level'`: `se_rel` 0.0242, identifiable True;
   `'per_block'`: 0.3204, identifiable False; `void_speed_bias`
   `'level'` +14.50 %, `'per_block'` +7.33 %. R-F2: the limit as in
   item 2 above.
2. R-T1, zero power, `max |K_nl/K_l - 1|` at amplitudes 1e-4, 1e-3,
   1e-2: 1.275e-05, 1.486e-03, 1.635e-01. At power 8.0e+6 W, amplitudes
   1e-3, 1e-2, 1e-1: 5.076e-05, 1.465e-03, 1.043e-01. Longest wall 86.3 s.
3. R-U, EX-M, `e_T(1024)` at omega = 1.778, 3, 10, 30 rad/s: 3.442e-02,
   9.424e-02, 6.376e-01, 9.497e-01; EX-S: 7.182e-03, 9.359e-03,
   4.403e-02, 2.667e-01. The `e_K(1024)` and the 256-cell values for
   all seven omegas are in the log.

PL7: the default module of `tests/test_void_noise_p2b.py` ran 86 passed
and 5 skipped, the full mode 91 passed (review, worker job
`20261113T080541Z-696bfb6c` and farm job `20261113T082445Z-e0fc55da`).
PL8: the 14 workflow runs at the base and at the landing tree give 13
npz files and 415 arrays bitwise equal except `source_sha256` (review).

Mutants: 57 of the 59 matrix mutants are killed on both matrices; E1
and E2 survive and are equivalent mutants (review, `mutants.md` of the
test run). The review's own spot mutants M07, M12, M14, and M26 are
killed; the subset-of-salt-units mutant of the graphite unit check
(review finding REV-693509a-02) is killed since `a3b8216` by the PL7
refusal test (the refusal must name `terms_graphite`). The review is the
path above.

### Limits of the plume

1. Single pass: no return of the temperature through the loop.
2. Uniform exchange (one `hA` for the core), no axial conduction.
3. A prescribed `T_s` at `x_s`: not driven by the flux, and no closed
   loop for a hot spot inside the core at power. That needs a
   heat-source mode in `msrnoise.feedback`, which this card does not
   own.
4. Analytic transport: no upwind damping, so the plume differs from the
   feedback rows above `omega_T` (PL3 compares only below it).
   The advected-precursor bound of NRH 34 applies: with production
   (fission) terms the delayed-neutron source is carried in the
   plume's own pattern, the case for which `noise_field.field_csd` flags
   a propagating covariance `propagating_unverified` above
   `noise_sim.advected_omega_res` (0.567 rad/s at 512 cells, 0.801 at
   1024 on SYS-1). `slab_plume_transfers` returns no such flag; the
   card's API fixed none. Measured for EX-M, `x_s` = 30 cm, salt
   terms only: the transfer differs from its 4096-cell value by at most
   5.4e-3 at 512 cells (at 1 rad/s) and 2.4e-3 at 1024 cells, first
   order in dx, and 1e-4 to 1e-5 above 3 rad/s (review, REV-5ddd5a1-02,
   its probe `adv_probe.py`).
5. `inverse.flow` is full-window only (R-F2).
6. No exact route covers the plume; `exact_route_checked` is False by
   construction.
7. Every test number is a labeled assumption.

## Blockage as a flow change in one channel (P2c)

Phase P2c of card TASK-20261025-07 (implementation commit `2ea26b7`, merged at
`c8bd07a`; base master `3893cc5`; card addendum of 2026-11-19,
section C) adds V9 to `msrnoise.void_noise`: a blockage modeled as a
change of the salt speed in one channel of a 2-D x-z `fv2d` system. It
rests on the estimate that about eight radial detector positions would
identify a channel blockage ([ssl], a memo, no experiment), on several channels at different speeds ([ssm09]), and on the result
that the velocity term enters only the precursor source ([ane90]). No
other module is edited (`fv2d.py` unchanged; check FL10). The owner
accepted the card's defaults for the four questions OQ-D1 to OQ-D4 on
2026-11-19: both redistributions with a required keyword and records on
`'conserved'` (OQ-D2), x-z only (OQ-D3). The numbers below are
the values of record: the full-mode run (job `20261119T152446Z-96006b99`,
worker 9, Haswell, `00runs/necluster_pytest_2026-11-19_void-p2c-full/`,
73 passed) and the printed values of the same module run with `-s`
(`00runs/necluster_pytest_2026-11-19_void-p2c-full-s/outputs/p2c-full.log`,
worker 10, since the suite kind runs pytest without `-s`). The kill
matrix (`00runs/necluster_pytest_2026-11-19_void-p2c-v1-mut/`, worker 8)
kills 65 of 69 mutants, the 4 survivors being equivalent; the cross run
(`00runs/necluster_cross_TASK-20261025-07_P2c_verifier_1/`) has 589 tests
and 0 failures on both kernels. The landed commits are feat `2ea26b7`,
docs `8dbd520` and `43a6885`, tests `74a31d8` and `6dacbf8`; they are the
rebase of the first-round commits `33a3deb`, `9a1d1fd` and `d5a360d` and
leave `void_noise.py` unchanged. The landing suite of round 2 (job
`20261119T180910Z-0e658e46`, worker 7, 4 shards) has 21474 passed and 2
failures, the declared site rows S4 and S8; the S021 record of the landed
source is `00runs/benchmarks/2026-11-19/void-p2c-d2`. Reviews:
`.collab/reviews/2026-11-19-void-p2c-claude__claude-opus-5-5-r1.md` and
`.collab/reviews/2026-11-19-void-p2c-claude__claude-opus-5-5-r2.md`.
The mixed-inlet values among them were replaced on 2026-12-21 by those of
the corrected code (next section).

### Correction (TASK-20261221-02)

Dated 2026-12-21; implementation commit `14ee9cf1` (base `e4b809e5`). It
applies to P2c and to P2d.

**Defect.** The earlier form (up to `e4b809e5`) multiplied the change of
the outlet mixing weights of a `'mixed'` inlet by the static loop factor
`h_c(0)`. The weights are formed at the core outlet, so their change
reaches the inlet one loop time later, and the factor is `h_c(omega)`.

**Corrected forcing.** The inlet row of column i and family c holds two
terms:

    b_i = -(c_i/dz_0) [C0_i,0 - C0_in]
          + (u_i/dz_0) h_c(omega) sum_j dw_j C0_(c,j,out)

    C0_in = h_c(0) sum_j w_j C0_(c,j,out)
    dw_j  = (c_j A_j - w_j sum_l c_l A_l)/Q
    w_j = u_j A_j/Q,  Q = sum_k u_k A_k
    h_c(omega) = r exp(-(lambda_c + i omega) tau_L)

with `r` the return fraction, `tau_L` the loop time, and `C0_i,0` the
static value in the first axial cell. The first term is salt that enters
now and keeps `h_c(0)`. The second takes `h_c(omega)`, so `b = b(omega)`.
`|h_c(omega)| = h_c(0)`: the delay changes the phase only.

**API.** `channel_flow_forcing` and `rz_flow_forcing` take
`omega_rad_s` (a finite real scalar >= 0, rad/s). It is required, with no
default, on a mixed inlet (for `rz_flow_forcing`, at order 0 with nonzero
weights); elsewhere it is optional and changes nothing. Both return it.
The transfer functions keep their signatures and use `b(omega)` at each
frequency; their `forcing['max_abs_b']` is the maximum over the frequency
axis.

**Affected:** flow sources on a `'mixed'` inlet, order 0, `omega > 0`
(the x-z channel, the ring, and the localized section at order 0).
**Not affected:** `omega = 0` (bitwise unchanged); `'channel'` and
`'open'` inlets; orders `m >= 1`; a speed change proportional to the
static speeds (`dw = 0`, for example all columns of a uniform-speed
system, hence the reductions FL3, FL5, and CF4); the functions of P1, P1s,
P2a, and P2b; and the inverse studies P6a and P6b (P6b uses a channel
inlet). A plenum inlet still refuses flow sources.

**Size of the error.** `max_d |h_new - h_old| / max_d |h_new|` over the
detectors `d`, in percent, `h_new` the corrected transfer. These are
readings, not judged and not of record; the command under "Regenerating the
readings" below gives them. SYS-V is at 32^2 with column 16 and the DV
detectors; SYS-R is at (15, 32) with the three in-core detectors, the ring
on ring 3 (`m_max = 0`), and CHAN (`m_max = 1`, a truncated order sum).

| Source, redistribution | 0.1 | 0.2 | 0.4 | 1 | 3 | 10 | 30 rad/s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| SYS-V, `'none'` | 14.19 | 19.84 | 30.06 | 30.88 | 6.09 | 2.80 | 1.43 |
| SYS-V, `'conserved'` | 17.15 | 22.67 | 33.64 | 41.12 | 8.68 | 3.88 | 1.97 |
| SYS-R ring, `'none'` | 4.12 | 7.99 | 10.28 | 12.61 | 1.98 | 0.92 | 0.47 |
| SYS-R ring, `'conserved'` | 6.91 | 16.66 | 1.96 | 1.08 | 0.24 | 0.12 | 0.06 |
| SYS-R CHAN, `'none'` | 3.15 | 5.74 | 7.61 | 9.24 | 1.46 | 0.67 | 0.30 |
| SYS-R CHAN, `'conserved'` | 12.05 | 16.13 | 6.07 | 3.63 | 0.75 | 0.37 | 0.17 |

**Loop time.** The model holds `tau_L`. With `'none'` the total flow `Q`
changes by `dQ = sum_j c_j A_j`, so a loop of fixed volume would also change
its transit time, and the model does not. With `'conserved'` `Q` is held,
so on a mixed inlet (one loop) there is no such term. The term **omitted**
under `'none'` would add to the inlet row

    (u_i/dz_0) lambda_c (dQ/Q) E C0_in,
    E = (1 - exp(-i omega tau_L))/(i omega).

It scales with `dQ/Q`, so the thin column of SYS-V understates it for a wide
ring. Size on a mixed inlet with `'none'`, `max_d |h_om,d/h_d|` in percent,
`h_om` the transfer of the omitted row alone and `h` the model's:

| Source | 0.1 | 0.2 | 0.4 | 1 | 3 | 10 | 30 rad/s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| SYS-V, column 16 of 32 | 11.4 | 8.0 | 6.0 | 2.5 | 0.2 | 0.02 | 0.00 |
| SYS-R ring 3 | 67.5 | 66.9 | 42.2 | 20.7 | 1.1 | 0.15 | 0.03 |
| SYS-R CHAN | 69.8 | 72.3 | 42.9 | 21.3 | 1.2 | 0.16 | 0.03 |

SYS-V has the DV detectors. SYS-R has all the DR detectors, `m_max = 0` for
the ring and 1 for CHAN; at `m_max = 8` CHAN reads 68.9, 69.7, 42.3, and
20.8 % at 0.1 to 1 rad/s.

So for a loop of fixed volume, a low-frequency reading (1 rad/s and below)
on a mixed inlet is meaningful with `'conserved'`, not with `'none'` on a
wide ring or channel.

**Channel inlet.** A channel inlet has one loop per column, and the model
holds each loop time. A loop of fixed volume per column would change its
transit by `-(c_i/u_i) E` under **both** redistributions, adding `(c_i/dz_0)
lambda_c E C0_in` to the inlet row of column i at every order. This limit
predates the correction. It presumes one fixed-volume loop per column, with
a speed that follows the column. With `'conserved'` and columns that return
through common external piping at a constant total flow, the transit time
does not change: the term is zero and the held loop time is consistent. This
holds for the loop time alone: common piping would also mix the columns'
precursors, which a channel inlet returns unmixed to their own column, so
the inlet combines the loop time of common piping with the return of
separate loops, and neither piping gives exactly this model. For separate
column loops the size of the omitted term, `max_d |h_om| / max_d |h|` in
percent (SYS-V as above; SYS-R with the DR detectors, CHAN at `m_max = 8`),
is:

| Source, redistribution | 0.1 | 0.2 | 0.4 | 1 | 3 | 10 | 30 rad/s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| SYS-V, `'none'` | 84.8 | 93.1 | 37.6 | 4.1 | 0.4 | 0.1 | 0.0 |
| SYS-R ring, `'none'` | 83.9 | 90.1 | 36.2 | 3.9 | 0.4 | 0.1 | 0.0 |
| SYS-R CHAN, `'none'` | 77.6 | 74.7 | 33.0 | 4.7 | 0.6 | 0.2 | 0.1 |
| SYS-V, `'conserved'` | 82.5 | 88.5 | 38.5 | 3.3 | 0.2 | 0.1 | 0.0 |
| SYS-R ring, `'conserved'` | 123.5 | 89.5 | 64.6 | 21.4 | 1.5 | 0.2 | 0.0 |
| SYS-R CHAN, `'conserved'` | 56.5 | 41.2 | 55.3 | 21.4 | 1.5 | 0.3 | 0.1 |

Hence, for separate column loops, neither redistribution removes the term,
and a reading at 1 rad/s and below holds only under the model's assumption
of a fixed loop time per column. The tables are readings of these test
systems, not of record.

#### Regenerating the readings

From the repository root (about 35 s on owl). It prints the size table above
(`table ring`, `table CHAN`, and `SYS-V` rows of `old-new`) and the two
tables of the omitted term (`omitted` rows). The earlier form is the
forcing at `omega_rad_s = 0` used at `omega`.

```
.venv/bin/python - <<'END'
import sys
import numpy as np
sys.path.insert(0, 'tests')
import test_void_noise_p2c as C, test_void_noise_p2d as D
from msrnoise import fv2d, void_noise as vn

OM = np.array([.1, .2, .4, 1, 3, 10, 30])

def run(s, dets, src, mm=None):
    """% per omega: (old - new, omitted loop-transit term)"""
    mixed = s.inlet == 'mixed'
    if mm is None:                                  # x-z
        res = vn.channel_flow_transfers(s, dets, src, OM)
        W = [(vn.channel_flow_weights(s, src), 1.0,
              fv2d.detector_rows(s, dets), {})]
    else:                                           # r-z, by order
        res = vn.rz_flow_transfers(s, dets, src, OM, m_max=mm)
        w = vn.rz_flow_weights(s, src, m_max=mm)
        W = []
        for m in range(mm + 1):
            r = fv2d.rz_detector_rows(s, dets, m, m_max=mm)
            W.append((w['cos'][m], np.asarray(r['cos']), r['rows'],
                      dict(order=m)))
    N = 1/np.asarray(res['y0'])                     # all 'own' detectors
    dz = s.grid.z_mesh.cell_widths[0]
    out = np.asarray(s.c0)[:, :, -1]
    u, A = np.asarray(s.profile, float), np.asarray(s.grid.column_areas())
    old_new, omitted = [], []
    for k, om in enumerate(OM):
        E = (1 - np.exp(-1j*om*s.loop_time_s))/(1j*om)
        h, d, x = res['h'][k], 0, 0
        for m, (c, cs, rows, kw) in enumerate(W):
            def resp(q):
                return cs*(rows @ fv2d.solve(s, om, source_c=q, **kw)['x'])*N
            if mixed and m == 0:
                if mm is None:
                    f = lambda o: vn.channel_flow_forcing(
                        s, src, o)['source_c']
                else:
                    f = lambda o: vn.rz_flow_forcing(
                        s, src, 0, m_max=mm, omega_rad_s=o)['source_c_cos']
                d = resp(f(0.0) - f(om))
            if mixed and m > 0:
                continue
            e = np.zeros(s.c0.shape, complex)
            for i, p in enumerate(s.precursors):
                lam = p['lambda']
                g = s.return_fraction*np.exp(-lam*s.loop_time_s)
                if mixed:       # one loop: (u/dz) lam (dQ/Q) E C0_in
                    Q = u @ A
                    cin = g*np.sum(u*A/Q*out[i])
                    e[i, :, 0] = u/dz*lam*(c @ A)/Q*E*cin
                else:           # one loop per column
                    e[i, :, 0] = c/dz*lam*E*g*out[i]
            x = x + resp(e)
        old_new.append(100*np.abs(d).max()/np.abs(h).max())
        omitted.append(100*(np.abs(x/h).max() if mixed
                            else np.abs(x).max()/np.abs(h).max()))
    return np.array(old_new), np.array(omitted)

for red in ('none', 'conserved'):
    for inlet in ('mixed', 'channel'):
        v = C.sys_v(32, inlet)
        r = D.build(D.sys_r(inlet))
        ring = D.ring(red, (10, 11, 12))
        cases = [('SYS-V', C.build(v), C.dv(v), C.flw(red, (16,)), None),
                 ('ring', r, D.dr(), ring, 0),
                 ('CHAN', r, D.dr(), D.chan(red),
                  1 if inlet == 'mixed' else 8)]
        if inlet == 'mixed':                        # table: in-core only
            cases += [('table ring', r, D.dr()[-3:], ring, 0),
                      ('table CHAN', r, D.dr()[-3:], D.chan(red), 1)]
        for name, s, dets, src, mm in cases:
            a, b = run(s, dets, src, mm)
            if inlet == 'mixed':
                print(red, inlet, name, 'old-new', np.round(a, 2))
            if not name.startswith('table'):
                print(red, inlet, name, 'omitted', np.round(b, 2))
END
```

#### Checks of the correction

`tests/test_void_noise_mixed_inlet.py` holds M0 to M4 of the card, with
references that never call `fv2d.block_velocity_derivative`, on non-uniform
speeds. The bounds were fixed on 2026-12-21 before any product result, with
planning-probe values in view. Worst values are from the full-mode run on
the corrected code (`00runs/void/2026-12-21/p1-mixed-inlet-full/`, class c02,
native SkylakeX):

| Check | Reads | Bound | Worst |
| --- | --- | --- | --- |
| M0 | every row of `b` against the closed form | 1e-12 of `max abs(b)` | 4.8e-15 |
| M1 | weight term against the first harmonic of the nonlinear time-dependent mixing | 1e-6 | 1.4e-8 |
| M2 | state against an own dense FV solve, x-z and r-z | 1e-9 | 6.7e-12 |
| M3 | first harmonic of the nonlinear time-domain residual | 1e-6 of `max abs(b)` | 1.9e-8 |
| M4, (48, 48) | flux L2 error against a continuous r-z collocation reference | 0.06 at 0.1 and 0.3 rad/s, 0.10 at 1 rad/s | 0.0435, 0.0841 |
| M4, (96, 96), full mode | same; error ratio per mesh halving at least 1.5 | 0.03 and 0.06 | 0.0219, 0.0438; ratios 1.92 to 1.99 |

The same module holds the refusals (M6) and the uniform-speed reductions
(M7). In default mode it gives 86 passed and 1 skipped, the corrected P2c
module 64 passed and 9 skipped, and the P2d module 112 passed and 10
skipped. A cross-run of the new module
with the kernel-aware set gave 603 tests and no failures on both the Haswell
and the SkylakeX leg (class c02; `00runs/void/2026-12-21/p1-ta-cross1/`; run
on a temporary commit, as a check).

**Superseded values.** The mixed-inlet flow values from the record
directories `00runs/necluster_pytest_2026-11-19_void-p2c-full/`,
`00runs/necluster_pytest_2026-11-19_void-p2c-full-s/`,
`00runs/necluster_pytest_2026-11-19_void-p2c-v1-fl7/`, and
`00runs/necluster_pytest_2026-11-20_void-p2d-ta2-runs/` were superseded:
FL1b, FL1c, FL2, FL4, FL7, and FL8 (i), (ii), (iv), and (vii); CF1, CF2,
CF3, CF5, CF6a (mixed), and CF7 (i), (ii), (iv), and (vii); and the
mixed-inlet, order-0 values of CF1 (f) (the upwind rows by hand) and of the
two per-column precursor balances (forcing and response) of the P2d module.
The references of the last two held `h_c(0)` on the weight term too, so
those checks agreed with the defect. The records are kept unchanged.

#### Values from the corrected code

The full-mode run of the three test modules on the corrected code replaced
them (`00runs/void/2026-12-21/p1-mixed-inlet-full/`): 87 passed (mixed
inlet), 73 (P2c), and 125 (P2d), on class c02 with the native SkylakeX
kernel. The new values are SkylakeX only; the values they replace were from
Haswell runs. **No check changed its verdict: all pass, at unchanged
bounds.** Residuals of the judged checks stay at roundoff. The transfers
themselves change by up to the percentages of the size table above. Of the
recorded readings, examples of those that moved by more than 10 % are
(mixed inlet; value before the correction, then after):

| Reading | Before | After |
| --- | --- | --- |
| FL8 (iv) band variance, `'none'`, first of four detectors | 1.5141e-06 | 2.5702e-06 |
| FL8 (iv) band variance, `'conserved'`, first of four detectors | 1.0224e-06 | 1.9467e-06 |
| FL8 (i) spread, `'conserved'`, 32^2, 0.562 rad/s | 2.776e-02 | 1.730e-02 |
| FL8 (ii) phase, `'conserved'`, 32^2, 0.1 rad/s | +0.0076 | +0.0049 |
| CF5 `d(16)`, (15, 32) | 1.29e-4 | 1.16e-4 |
| CF5 `d(64)`, (30, 64) | 4.47e-11 | 3.97e-11 |
| CF7 (i) `l = 0`, CHAN `'conserved'`, 0.1 rad/s | 3.531e-05 | 3.104e-05 |
| CF7 (ii) phase, CHAN `'none'`, 1 rad/s | -0.0061 | -0.0031 |
| CF7 (ii) phase, CHAN `'conserved'`, 0.3 rad/s | +0.2870 | +0.1874 |

FL8 (i) spreads move by -39 to +23 %, and CF7 (i) standoff spreads by -38
to +45 %. Run times, FL8 (vii) and CF7 (vii), differ with the machine and
load and say nothing about the correction.

The FL8 (iv) variance follows the transfer's change of 20 to 41 % at 0.2 to
1 rad/s: the corrected term alone gives the factors 1.70 and 1.90, and 89 %
of the added variance lies in that range.

Two values have no printed number in the new log: CF6a on a mixed inlet (a
bitwise test, which passed) and FL2's `method='forward'` (the 1.85e-15 above
is the worst of the comparison with the test's own forward route). The FL8
(iv) full-band rectangle sum was not rerun by the test module; a separate
solve at all 4873 bins puts it 2.94 to 2.97 % (`'none'`) and 3.48 to
3.52 % (`'conserved'`) above the trapezoid value.

**Public release.** `msrnoise` v0.4.0 contains the earlier form.

### Model (V9-M1 to V9-M5)

1. **Source.** One real scalar speed fluctuation `delta_u(t)` (cm/s)
   with a one-sided PSD `S_u` by the laws of P2a, applied uniformly along
   z to every column of the set B (an incompressible channel, k = 0; a
   speed pattern carried with the salt is not modeled). Per unit
   `delta_u` the column speeds move by `c_j`. With `redistribution =
   'none'`, `c_j = 1` for j in B and 0 elsewhere (the total flow
   changes). With `'conserved'`, `c_j = 1` for j in B and `-A_B/A_R`
   elsewhere, with `A_j = grid.column_areas()` and `A_B`, `A_R` the sums
   over B and over the rest R, so that `sum_j c_j A_j = 0`: the total
   volumetric flow is held and the rest takes up the change as one
   common speed shift. `'conserved'` with R empty is refused.
2. **Forcing.** `b = -sum_j c_j (dA/du_j)|_(omega=0) x0`, plus, on a
   mixed inlet, the delay of the outlet-weight term (see the correction
   above). The first part is computed as
   `-(D_B @ x0) + (A_B/A_R)(D_R @ x0)` (the second term for `'conserved'`
   only), with `D_S = fv2d.block_velocity_derivative(sys2, 0.0, S)` and
   `x0 = sys2.pack(sys2.phi0, sys2.c0)`. Only the precursor rows are
   forced: the linearized product `delta_u C` of the upwind rows about the
   static state at its own speeds, with the loop time held and the
   steady inlet `C0_in = h(0) C0_out` (the unmodulated loop transit of
   NRH 31). For a mixed inlet the change of the outlet mixing weights is
   included (a faster column weighs more); it reaches the inlet one loop
   time later, which adds `(u_i/dz_0) [h_c(omega) - h_c(0)] sum_j dw_j
   C0_(c,j,out)` to the inlet rows (corrected 2026-12-21). On open and
   channel inlets
   the rows equal `perturbations.velocity_forcing` per column at the FV
   steady state. A channel inlet holds each column's loop time, which
   separate column loops of fixed volume would not (see "Correction
   (TASK-20261221-02)").
3. **Transfer.** `h_d(omega) = E_d(omega) N_d y_d(omega)^T b(omega)` with
   `y_d = A(omega)^{-T} r_d` from `fv2d.importance` (method `'adjoint'`,
   the default; NRH 35), or `r_d^T x` with `x = fv2d.solve(sys2, omega,
   source_c=...)['x']` (method `'forward'`). `N_d = 1/y0_d` for `'own'`
   detectors, else 1; `E_d` is the detector's electronics factor. The
   unit is detector response per cm/s. x-z only: an r-z system is
   refused (OQ-D3).
4. **Flags.** `advected_above_omega_res` is true for every omega above
   `fv2d.advected_omega_res(sys2)['omega_res_rad_s']` (every omega when it
   is None); it is reported, not refused, with that record. The source
   acts on the precursor rows, whose upwind transport damps above the
   advected bound (NRH 34); FL5 measures the actual FV error.
   `exact_route_checked` is False at every omega, with the note that no
   exact route covers a 2-D flow source (FL5 compares a
   one-dimensional reduction with the exact 1-D reference). The band
   flags are `spectra.band_flags(omega, sys2.verified_band_rad_s)`.
5. **CSD and records.** A `FlowSource` is accepted wherever a
   `LocalizedSource` is; `localized_csd` and `localized_records` do the
   same arithmetic. The record channel is `'q:<name>'` with unit
   `'cm/s'`.

### API

| Object | Purpose |
| --- | --- |
| `FLOW_REDISTRIBUTIONS = ('none', 'conserved')` | the two stated redistributions |
| `flow_source(name, *, psd, columns, redistribution)` | frozen `FlowSource`; `redistribution` is keyword-only with no default; `columns` a nonempty sequence of distinct nonnegative integers, stored sorted |
| `channel_flow_weights(sys2, source)` | the `c_j`, shape `(n_x,)` |
| `channel_flow_forcing(sys2, source, omega_rad_s=None)` | `b`, `source_c`, `omega_rad_s`, `weights`, `columns`, `areas`, `definition` |
| `channel_flow_transfers(sys2, detectors, source, omega_rad_s, *, method='adjoint')` | `h` (F, D), `y0`, `backward_error`, the band flags, `advected_above_omega_res`, `advected_omega_res`, `exact_route_checked`, `exact_route_note`, the descriptions |

`describe()` lists every input with its grounding: the transport law is
`'grounded'` in the `fv2d` block; the strength, the spectrum, the
channel, and the redistribution are `'labeled assumption'`.
`conventions()` gains the flow keys. Refusals (`ValueError` naming the
input): a system that is not `System2D`; an r-z system; no critical state
(`phi0` None, a supplied `nu_scale`); a column outside `[0, n_x)`, a
duplicated, non-integer, or boolean column, or an empty set; an unknown
redistribution; `omega_rad_s` missing on a mixed inlet, or not a finite
real scalar >= 0; `'conserved'` with every column in B; detectors that are
not modal x-z detectors; an unknown method; omega not finite or <= 0;
the P2a refusals of `psd`. The module also refuses a system with no
precursor family and a bare integer for `columns`, and does not check
that the columns are adjacent (calls of the implementation, not fixed by
the card).

### Test systems (all labeled assumptions)

SYS-V is the C8 `msr_1g_flowing` medium on `fv2d.grid_xz(100.0, 100.0, n,
n)`, n = 32 (default) and 64 (full), zero-flux faces, the U1 cell-mean
speed profile with column `n/2` at half its U1 speed (a static partial
blockage), inlets `'mixed'` (8.0 s, r = 0.9; primary), `'channel'`
(8.0 s, r = 1.0), and `'open'`, and `verified_band_rad_s = (0.1,
1.0e+3)`. SYS-V2 is the same with `msr_2g_flowing`; SYS-G is SYS-V's
mixed system on graded edges (non-uniform areas). RED32 and REDZ are
uniform-speed reductions (RED32 has 32 columns, all at 20.0 cm/s, and FL3 reads column 0; REDZ two columns with
128, 256, and 512 axial cells) used by FL3 and FL5. The source FLW is
`flow_source('blk', psd=lorentzian_psd(1.0, 1.0), ...)`, (cm/s)^2/Hz.

### Checks FL1 to FL10 and values of record

| Check | Reads | Bound | Value of record |
| --- | --- | --- | --- |
| FL1 | forcing against the test's per-column `velocity_forcing` and closed forms; weights and conservation | 1e-12 (a, b); 1e-14 (c); 1e-15 (d) | worst 3.78e-14 (a, the test log); (c), (d) 0.0, bitwise; mixed inlet after the correction: (b) rows `k >= 1` 3.83e-14, inlet rows 7.36e-15, (c) 3.30e-16 with omega, 0.0 without |
| FL2 | adjoint against forward route, and `method='forward'` | 1e-12 per omega | worst 1.85e-15 after the correction |
| FL3 | 1-D reduction RED32 against the 1-D FV solve | max(1e-12, 10 kappa_1 eps) | worst 2.78e-11; smallest margin 736 (open, 0.1 rad/s) |
| FL4 | linearity in the columns, term scale | 1e-13 | worst 1.16e-15 after the correction |
| FL5 | REDZ against the exact 1-D reference, three inlets, six omegas | e(512) <= 2e-2 and e(512) < e(256) < e(128) | worst e(512) 1.694e-2 (channel and mixed, 1 rad/s), margin 1.18; ratios at most 0.580; order 0.79 to 1.10 (reported) |
| FL6 | `localized_csd` and `localized_records` against a `LocalizedSource` stand-in | bitwise | passes; 4873 bins; channel `'q:blk'`, unit `'cm/s'` |
| FL7 | statistical family on F-S records (full) | the P1s readings | L7 max\|t\| 1.4792 against t_crit 4.2719 (m = 15); L8 4.1947 against 5.9450 (m = 7600); pass (after the correction) |
| FL8 | readings: local against global, phase of `h_b75/h_b25`, static blockage, band variance, `advected_omega_res`, FL5 order | reported, not judged | readings (i) to (vii) in `p2c-full.log` (old and corrected records); (iv) sums every 16th band bin by the trapezoid rule, a full-band rectangle sum was 1.06 % to 1.56 % higher before the correction (review r1); (i), (ii), (iv), and (vii) after the correction are in the record below; the corrected rectangle sum is under "Values from the corrected code" |
| FL9 | every refusal; `advected_above_omega_res` against `fv2d.advected_omega_res`; import rule | tested | passes |
| FL10 | P1, P2a, P2b functions bitwise; `fv2d.py` unchanged | bitwise | 367 workflow arrays bitwise equal to the base (review r1) |

Mixed-inlet values marked "after the correction" are from
`00runs/void/2026-12-21/p1-mixed-inlet-full/outputs/p2c-full.log` (SkylakeX).

FL5 is a deterministic first-order discretization difference between two
critical systems (the FV at its own eigenvalue, the reference at the exact
`nu_sigma_f`; NRH 7): accuracy and the decrease are checked, not an order.
The margin of 1.18 is thin, set by the 1 rad/s point. The card fixed the
bound 2e-2 before any P2c result, but after the planner's probe (Q-5) had
measured 1.694e-2 on this construction (card section A): the bound was
chosen with that value in view.

### Limits

1. **The advected flag covers the whole band at 32^2 only.**
   `fv2d.advected_omega_res` is 0.0994 rad/s on SYS-V at 32^2, below the
   band's lower edge of 0.1 rad/s, so `advected_above_omega_res` is true
   on the whole band (fraction flagged 1.0 over all 4873 band bins in the
   verifier's rerun). At 64^2 the bound is 0.141 rad/s, so 0.1 rad/s is
   not flagged there. The cause is the blocked column itself, at 9.85
   cm/s (half its U1 mean): the slowest unblocked column runs at 14.01
   cm/s and its bound, 0.1186 rad/s, lies above the band's lower edge.
   The flag follows from the static blockage on the 3.125-cm axial mesh,
   `sqrt(2 lambda u eps/dz)` with lambda = 0.0784 /s and eps = 2e-2. The
   transfers are reported with the flag, not refused. FL5 measures the
   error on the reduction only. On the same exact 1-D reference the
   relative transfer error reaches 0.209 at 1 rad/s at 32 axial cells
   (mixed and channel inlets; 6.80e-2 open) and 0.119 at 64 cells (open
   3.52e-2), so about 21 % at SYS-V's 32^2 mesh (review r1, a rerun, not
   of record). The transfers behind FL7 and the FL8 readings at 32^2
   belong to the discrete 32^2 system and carry discretization errors of
   order 10 % to 20 % near 1 rad/s. FL7 is unaffected, since it compares
   records with the CSD of the same transfers.
2. **Geometry is x-z only.** A channel is a column of the slab; the
   ring of the cylinder and an azimuthally localized channel are
   covered by "Blockage as a flow change on the cylinder (P2d)".
3. The speed change is uniform along the channel: a carried speed pattern
   is not modeled (dropped by the owner's decision of 2026-11-20, OQ-E4;
   see P2d, judgment call 6).
4. The loop time is held fixed (SPACE_TIME_NOISE.md 68, item 5) and the loop
   transit is unmodulated. On a mixed inlet `'conserved'` holds the total
   flow, so this is exact there; `'none'` changes it by `A_B delta_u`, and
   the transit term of a loop of fixed volume is omitted: up to 11 % of the
   transfer on the thin column of SYS-V, and up to 72 % on a ring or channel
   of SYS-R. On a channel inlet with a separate loop per column the term
   arises under both redistributions (up to 124 %); with common external
   piping at a constant total flow (`'conserved'`) it is zero. This holds
   for the loop time alone: common piping would also mix the columns'
   precursors, which a channel inlet returns unmixed to their own column, so
   the inlet combines the loop time of common piping with the return of
   separate loops, and neither piping gives exactly this model. Readings,
   with norms and frequencies, under "Correction (TASK-20261221-02)".
5. The static state at the blocked speed is prescribed, not computed
   from a flow resistance.
6. No void, no temperature, and no change of D.
7. The redistribution is one of two stated limits, `'none'` and
   `'conserved'`; the keyword is required and records use `'conserved'`.
8. No exact route covers the 2-D flow source; `exact_route_checked` is
   False by construction.
9. Full mode (FL7, FL8, FL2 and FL3 at 14 omegas, SYS-V at 64^2 in FL1)
   ran on a worker (records above). Every test system is a labeled
   assumption. Cross-references: SPACE_TIME_NOISE.md 54 and
   64.2.

## Synthetic bubble stream (P1s)

Phase P1s of card TASK-20261025-07 (implementation commit `e89870b` on
branch `void-p1s`, documentation `f7ce065` and `cdb8cf7`, tests `bd7e418`
and `885abe4`, rebased onto master `a313b97` after P2c (merge `c8bd07a`,
rung 73) and P4a1; card addendum of
2026-11-19, section B; owner go for P1s, 2026-11-19) adds a Poisson stream
of bubbles to `msrnoise.void_noise`: size classes with slip, an exact
sphere form factor, and recirculation with a per-pass survival
probability through a plug or a gamma loop. It gives the analytic CSD from
factors and shot-noise records whose statistics are checked against that
CSD. Its use is a non-Gaussian input with several known speeds for
`inverse.flow` and the inverse studies.

**The stream is synthetic.** The MSRE reports give no bubble size, rate,
slip value, or stripping efficiency ([ornl2315] `:122-123`, `:218-223`;
[ornl2318] `:231-233`; kb cards `docs/kb/sources/fry-1968-ornltm2315.md`
and `robinson-fry-1969-ornltm2318.md`). Every population carries
`SYNTHETIC_NOTE`, the sentence "synthetic: no bubble size, rate, slip
value or stripping efficiency is given in the MSRE reports". The note is
reachable from `describe()`, from the CSD's `population` (which is
`describe()`), and from the records of `synthetic_bubble_train` (key
`synthetic`); the class-transfer dictionary of
`slab_synthetic_class_transfers` carries none. Every
number of a test population below is a labeled assumption, not a
measurement and not a prediction for the MSRE. The earlier "stripping
efficiency" of 50 to 100 % ([ornl2315] `:104`, p. 4) is not defined per
pass, so the input is the per-pass survival probability `q` itself.

### Model (M1-M6)

Core coordinate `x` in [0, L], flow along `x`, salt speed `u`, classes
`c = 0, ..., C-1` in the order given. The
definitions in `describe()` and the docstrings are the full text.

1. **Population (M1).** Injection rate `nu` (1/s) of bubbles entering
   the core for the first time, class fractions `p_c > 0` with
   `|sum p_c - 1| <= 1e-12` (refused otherwise, never renormalized),
   `nu_c = nu p_c`, diameter `d_c`, volume `V_c = pi d_c^3/6`, void per
   unit transverse area `v_c = V_c/A` with `A` = `area_cm2`.
2. **Slip (M2).** `u_slip,c` is 0 (`'none'`), the class's `slip_cm_s`
   (`'table'`, signed along the flow), `(rho_l - rho_g) g d_c^2/(18 mu)`
   (`'stokes'`), or `(rho_l - rho_g) g d_c^2/(12 mu)` (`'hadamard'`,
   inviscid gas), with `g = GRAVITY_CM_S2 = 980.665`. For the two
   buoyant laws `orientation` `'up'` gives `u_c = u + u_slip,c` and
   `'down'` gives `u_c = u - u_slip,c`, and the Reynolds number
   `rho_l u_slip d_c/mu` must not exceed `RE_MAX = 1.0`. Every `u_c` is
   finite and positive.
3. **One pass (M3).** The class's void amplitude per bubble at `x` is
   `a_c F_c(k_c) exp(-i k_c x) exp(-i omega t_n)`, `a_c = v_c/u_c` (s),
   `k_c = omega/u_c`, and `F_c = 1` (`form='point'`) or
   `F(z) = 3 (sin z - z cos z)/z^3`, `z = k_c d_c/2` (`form='sphere'`;
   a 16-term series about `z = 0`, radius 1, `F(0) = 1`).
4. **Recirculation (M4).** Each injected bubble makes `K_n >= 1` passes,
   geometric with `P(K >= j + 1) = q^j`; `q =` `pass_survival_probability`
   in [0, 1). `q = 0` is the single pass: gain exactly 1.0, nothing
   drawn, `loop_time_s` ignored. The loop transit is one value for all
   classes. With core time `L/u_c` and loop time `tau_L`, the plug law has
   `T_c = L/u_c + tau_L` and
   `G_c = (1 + q)/|1 - q exp(-i omega T_c)|^2` (the original closed
   form). The gamma law (`loop_stages` `n >= 1`, `tau_L > 0`) has the
   characteristic function `phi_c = exp(-i omega L/u_c)
   (1 + i omega tau_L/n)^(-n)` and
   `G_c = (1 - q^2 |phi_c|^2)/((1 - q)|1 - q phi_c|^2)`; it is the
   dispersive option, and the plug law is its sharp-peak limit
   (the MSRE data show no plug-flow humps, [ornl2318] `:231-233`). The
   mean void fraction is `alpha_c = nu_c v_c/((1 - q) u_c)`.
5. **Analytic CSD (M5).** Class weight, the one-sided per-Hz PSD of the
   class's inlet void signal, `s_c = 2 nu_c a_c^2 F_c^2 G_c`; the classes
   are independent, so `S_y = sum_c g_c g_c^H + S_e` with
   `g_c = sqrt(s_c) h_c`, built from factors (NRH 36), never from
   `K_T Sigma_p K_T^H`.
6. **Records (M6).** On the FFT grid of `synthesis.fft_grid(fs, N)` and a
   band `B`: `X_d,j = fs sum_c a_c F_c h_c,d sum_n sum_p exp(-i omega_j
   tau_n,p)` for `j` in `B`, `x = irfft(X, n=N)`, every pass superposed
   directly. Draw order per class: `count = rng.poisson(nu_c T)`,
   `t = rng.uniform(0, T, count)`, then only at `q > 0`
   `K = rng.geometric(1 - q, count)`, then only at `q > 0` with the gamma
   law `rng.gamma(n, tau_L/n, size=K.sum() - count)`, assigned bubble by
   bubble, pass by pass. Pass times are formed in double before any
   phase: `t_n + p T_c` (plug) or `(t_n + p L/u_c) + sum of the loop
   draws` (gamma). The grid is periodic, so the expected CSD is M5 with
   the same `G_c`, exactly. No detector noise is drawn.

### API summary (synthetic stream)

| Object | Purpose |
| --- | --- |
| `SyntheticBubbleClass(diameter_cm, fraction, slip_cm_s=None)` | frozen class record; `slip_cm_s` is required by `'table'` and refused by the other laws |
| `synthetic_population(classes, *, rate_per_s, area_cm2, salt_speed_cm_s, core_length_cm, slip='none', liquid_density_g_cm3=None, gas_density_g_cm3=0.0, viscosity_g_cm_s=None, orientation='up', form='point', pass_survival_probability=0.0, loop_time_s=None, loop_law='plug', loop_stages=None)` | frozen `SyntheticBubblePopulation` with per-class arrays and `describe()` |
| `synthetic_form_factor(z)` | the sphere's `F(z)` |
| `synthetic_recirculation_gain(omega_rad_s, pass_survival_probability, *, core_time_s, loop_time_s, loop_law='plug', loop_stages=None)` | `G(omega)` `(F,)` |
| `synthetic_class_weights(pop, omega_rad_s)` | `s_c(omega)` `(C, F)` |
| `slab_synthetic_class_transfers(system, detectors, terms, pop, omega_rad_s)` | per class `noise_field.field_csd` with `propagating(system, 1.0, u_p=u_c)`: `H` `(C, F, D)`, flags `(C, F)`, `unverified` (OR) and `exact_route_all` (AND) `(F,)` |
| `synthetic_bubble_csd(H_classes, pop, omega_rad_s, noise_csd=None)` | M5, checked by `spectra.check_csd` |
| `synthetic_bubble_train(H_band, pop, fs, N, band_hz, seed, *, verified_band_hz=None, outside='refuse', unverified=None, provenance=None)` | M6: `x`, `X`, `counts`, `injection_times_s`, `passes`, `n_passes`, `expected_csd`, and the synthesis fields |
| `GRAVITY_CM_S2`, `RE_MAX`, `SYNTHETIC_SLIP_LAWS`, `SYNTHETIC_FORMS`, `SYNTHETIC_ORIENTATIONS`, `SYNTHETIC_NOTE` | constants and the label |

`slab_synthetic_class_transfers` refuses a system that is not flowing,
one whose salt speed differs from the population's by more than 1e-12
relative, and one whose mesh length differs from `core_length_cm` by
more than 1e-12 relative; it imports `noise_field` inside the function,
so a fresh `import msrnoise.void_noise` still loads none of `flowing`,
`noise_sim`, `noise_field`, `modal`, `feedback`, `time_domain`,
`inverse`, or `fv2d`. `__all__` and `conventions()` are extended; no
earlier function changes.

**API change: core and loop times are given separately.** The card's
first text gave the gain one circuit time, `recirculation_gain(omega,
circuit_time_s, stripping_efficiency)`, with `T_c = L/u_c + tau_L` formed
by the caller. The gamma law applies the dispersion to the loop transit
only, not to the core transit, so one `T_c` cannot express it. So
`synthetic_recirculation_gain` takes `core_time_s` and `loop_time_s`
separately, and the plug law forms `T_c = core_time_s + loop_time_s`
itself. The card's addendum fixed the gain formula and the loop law but
not this signature; the choice was made at implementation
(2026-11-19), and the plug values are unchanged by it. The checks B3
and B3' judge it against the original closed form.

### Test systems and spectra (labeled assumptions)

- **POP-A.** Classes `SyntheticBubbleClass(0.05, 0.6, 0.0)` and
  `(0.08, 0.4, 20.0)`, `slip='table'`, salt 20.0 cm/s (so `u_c` is 20.0
  and 40.0 cm/s), core 100.0 cm, `area_cm2 = 0.1`, `rate_per_s = 2.0`,
  `pass_survival_probability = 0.75` (the original text's
  `eta = 0.25`), `loop_time_s = 8.0`
  (`T_c` = 13.0 and 10.5 s), `form='sphere'`; `alpha` = 3.7155e-4 (this value holds at 0.75 only).
- **POP-D.** POP-A with `loop_law='gamma'`, `loop_stages=4`.
- **B-A.** POP-A with the synthetic transfer `h_c,d = exp(-i omega z_d/u_c)
  /(1 + i omega tau)`, `z` = 15, 45, 75 cm, `tau = 0.5` s, `fs` = 16 Hz,
  `N = 2^14`, Welch segment `M = 2^10`, band 0.1 to 30 rad/s (4873 bins),
  64 records on `SeedSequence(2026102507).spawn(64)`.
- **B-S.** POP-A on the C8 slab `1g-zero_flux-loop` (1024 cells, loop 8 s,
  windows at 15, 45, 75 cm, verified band 0.1 to 1e+3 rad/s), the void
  element with `c_f = c_r = 0`; seeds `SeedSequence(2026102508).spawn(64)`.
- POP-D seeds `SeedSequence(2026111107).spawn(64)`. Stage-2 seeds of the
  two-stage reading (below): B-A `SeedSequence(2026102607)`, B-S
  `SeedSequence(2026102608)`, POP-D `SeedSequence(2026111108)`, each
  spawned 64.

### Checks B1-B14

| Check | What is compared | Bound |
| --- | --- | --- |
| B1 | slip laws and Reynolds number against closed forms at `rho_l = 2`, `rho_g = 0`, `mu = 0.08`, `d` = 0.005, 0.01, 0.02 cm, both orientations; the listed refusals raise | 1e-14 relative |
| B2 | `synthetic_form_factor` against 50-digit mpmath values at 11 `z` from 0 to 100; `'point'` gives 1.0 exactly | 1e-14 absolute |
| B3 | plug gain against the truncated double sum (`q` in 0.1, 0.5, 0.75, 0.95, `T` = 13 s); `q = 0` exactly 1.0; `(1+q)/(1-q)^2` at `omega T = 2 pi m` | 1e-12 relative (1e-13 at the peaks) |
| B3' | gamma gain, `n` in 1, 4, 16, against the double sum; `n = 10^6` against plug at `q` = 0.5 | 1e-12 relative; 1e-3 |
| B4 | (a) one class, `q = 0`, against `field_csd` with `propagating(system, 2 nu a^2)` on 512 cells at 14 omegas; (b) the stream against `synthesis.poisson_void_train` with the same seed | 1e-13 per omega; counts and times bitwise, X, x, expected CSD 1e-13 |
| B5 | per-class transfers bitwise equal to separate `field_csd` calls; flags OR and AND; a constructed case at 20 and 25 cm/s where `exact_route_all` is False | bitwise |
| B6 | (a) `synthetic_bubble_csd` against the Hermitian part of `K_T Sigma_p K_T^H`; (b) `check_csd` at every omega and bin of B-S | 1e-9 per omega |
| B7, B7' | `rfft(x) = X`, Parseval, regeneration from the seed record (draws bitwise), with the plug and the gamma draws | 1e-13, 1e-12, 1e-12 |
| B8 | seed means of `(1/N) x x^T` against the band integral of the expected CSD; `m` = 6 | Sidak `t` 4.0041 |
| B9 | seed means of the Welch estimate against `synthesis.expected_welch`; `m` = 2736, no exclusion | Sidak `t` 5.6821 |
| B10 | seed means of counts and pass counts per class (`m` = 4), and exactly: every pass count at least 1, all ones at `q = 0` | Sidak `t` 3.8828 |
| B11 | B8-B10 on B-S (full mode); POP-D likewise on B-A's transfers | as B8-B10 |
| B12 | refusals raise `ValueError` naming the input; the import rule above | exact |
| B13 | reported items (i)-(vii), including `inverse.flow.void_speed_fisher` for two channels at 20 and 40 cm/s | reported |
| B14 | the four cases, V5 and V9, three noise cases, and `verify_review` at base and tip: arrays bitwise except `source_sha256` | bitwise |

The full statement of each check is in the card (addendum of
2026-11-19, section B, with the original P1 text and its section F); the
table gives what each check compares.

**Two-stage reading of B8-B11 and POP-D.** The records are shot noise
with recirculation clusters, so the `t` statistics near the recirculation
peaks have heavier tails than Student's `t` and the Sidak level is
nominal. A family is judged on its stage-1 seeds; only if it fails there
does it run once on its stage-2 seeds, with both stages and the standard
deviation of `t` reported. Stage 2 passing with the stage-1 deviation in
[0.9, 1.15] reads as a tail false alarm; otherwise it is a defect. No
third stage.

### Values of record

Source: the full mode (`MSRNOISE_VOID_P1S_FULL=1`) on necluster worker 10
(Haswell, job `20261119T155422Z-c6503825`), 74 passed, every value
printed with `-s`:
`00runs/necluster_pytest_2026-11-19_void-p1s-full/outputs/p1s-full.log`
(code and test blobs those of the commits above). A rerun in review r1 on
worker 9, `00runs/necluster_pytest_2026-11-19_void-p1s-v1-all/`, also
gives 74 passed with values equal to the record in every printed digit.
No value of the earlier development runs on owl is cited.

| Check | Bound | Value of record |
| --- | --- | --- |
| B1 slip and Reynolds number | 1e-14 | 0.0 |
| B2 form factor | 1e-14 | 1.110e-16 |
| B3 plug gain | 1e-12 | 1.217e-13 (peaks 0.0) |
| B3' gamma gain | 1e-12 | 3.33e-15 |
| B3' `n = 10^6` against plug | 1e-3 | 6.55e-5 |
| B4 (a) | 1e-13 | 2.90e-16 |
| B4 (b) X, x, expected CSD | 1e-13 | 5.98e-16, 5.88e-16, 2.00e-16 |
| B6 (a), 512 cells | 1e-9 | 3.88e-11 |
| B6 (a), 1024 cells | 1e-9 | 2.84e-11 |
| B7, B7' regeneration of X | 1e-12 | 2.563e-15, 1.532e-15 (B-A and four default POP-D records; the log's largest: 2.825e-15, B7 on B-S, and 2.007e-15, B7' on all 64 POP-D records) |
| B8 B-A, max abs `t` (sd of `t`) | 4.0041 | 1.5703 (0.596) |
| B9 B-A | 5.6821 | 3.2968 (1.021) |
| B10 B-A | 3.8828 | 2.0951 (0.743) |
| POP-D B8, B9, B10 | 4.0041, 5.6821, 3.8828 | 2.2915, 3.9605, 1.7776 (0.878, 1.096, 0.681) |
| B-S B8, B9, B10 (stage 1) | 4.0041, 5.6821, 3.8828 | 0.9834, 3.3984, 1.1045 (0.003, 1.032, 0.640) |
| B5 on B-S: `unverified` any, `exact_route_all` all | False, True | False, True |

The B1-B6 values are the largest the log prints for each check; B5 and
B6 (b) on B-S passed. Every family passed at stage 1, so no stage 2 was
run. The standard deviations of `t` are those printed in the log, and
the B11 B8 value (0.003) is small because the three own-normalized
windows are almost fully coherent, so the six variance `t` values are
nearly equal; had that family failed at stage 1, the standard-deviation
window alone would have called it a defect. With `m` = 4 or 6 the
standard deviation of `t` is itself noisy (the review's own seeds
gave 1.30 and 2.11 for B10), so the window [0.9, 1.15] is narrow for
those families. Neither applies here.

**B13 readings (reported, none judged)**, same log:

1. (i) On B-S the phase-slope delay between the windows at 15 and 75 cm
   is 0.1269 s (sd 0.0137 s, R = 64), against class delays of 3.0 and
   1.5 s and a CSD-weighted mixture of 1.7787 s. It is near neither
   class delay. The review's check (review
   `.collab/reviews/2026-11-19-void-p1s-claude__claude-opus-5-5-r1.md`):
   the expected CSD's coherence between the two windows has median
   0.994, its coherence-weighted phase slope is 0.484 s, and the
   per-class slopes of `h_0 conj(h_2)` over the band are 1.50 and
   0.49 s. The in-phase (global) component dominates the B-S response at
   low frequency, so a transit estimate there reads neither class's
   delay.
2. (ii) Seed-mean excess kurtosis of `x_0`: 0.3132 (shot), -0.0182
   (Gaussian `synthesize_csd` records of the same CSD).
3. (iii) `alpha` of POP-A: 3.715457e-4.
4. (iv) The leakage, `e(expected_welch, S)` over `f >= 10 fs/M`: 0.400.
5. (v) The product route fails `check_csd` at 10 rad/s on 512 cells
   (Haswell worker) and at 10 and 17.8 rad/s on 1024 cells. On 512 cells
   the failing omega depends on the kernel: the review's owl native run
   fails at 30 rad/s.
6. (vi) Campaign times on the worker: B-A 96.5 s, B-S 88.0 s, POP-D
   102.4 s for 64 records each.
7. (vii) `inverse.flow.void_speed_fisher` at 20 and 40 cm/s: `se_rel`
   0.0699 and 0.0216, identifiable False and True.

**Kill matrix and cross-kernel runs (reviews r1 and r2).** Record
`00runs/necluster_pytest_2026-11-19_void-p1s-v1-all/outputs/matrix.json`
(worker 9): 80 mutants, 75 killed. The 55 mutants of the test module's own matrix are all
killed (`00runs/necluster_pytest_2026-11-19_void-p1s-ta-mut/`, E1 and E2
the card's equivalents). The five survivors are E1, E2, and V27 (one pass
per phase chunk, summation order only), all equivalent, and V30 and V31
(the slab route's 1e-12 tolerances widened to 1e-6), which the first
round (REV-66b926c-01) asked the tests to probe; both are killed since
`885abe4` (base 9 passed; 2 failed for each mutant). Trigger (b)
(`pytest_job cross`, native owl and Haswell worker 3, the test author's
second cross on the final test module,
`00runs/necluster_cross_TASK-20261025-07_P1s_test-author_2/`): 598 tests,
0 failures on both kernels. Landing suite on tree `300b6c42` (worker 3,
Haswell, 8 shards, job `20261119T230419Z-f100823c`): 21654 passed, 2
failed, the declared site rows S4 and S8. Review:
`.collab/reviews/2026-11-19-void-p1s-claude__claude-opus-5-5-r2.md`. S021 record `00runs/benchmarks/2026-11-19/void-P1s-d1`
(source hash `573b2d07`): bitwise equal to `void-p2c-d2` except
`source_sha256`.

### Limits of the synthetic stream

1. The population is synthetic: no value is grounded in the reports,
   and the model makes no prediction for the MSRE.
2. Plug flow at one salt speed: the precursors move at `u`, bubbles at
   `u_c`; constant speed per bubble (no acceleration, no growth with the
   hydrostatic pressure, no dissolution), no coalescence or breakup.
3. Independent injections (Poisson); one loop transit for all classes;
   the gamma law is the only dispersion, applied to the loop only.
4. The plena are not modeled; the void element has no change of `D`.
5. Linear response only; `alpha` must stay small; linearity is not
   checked.
6. Records carry no detector noise.
7. Physical accuracy is P2's: the flags and the exact-route record
   travel per class, and slip speeds other than 10, 20, and 40 cm/s are
   not covered by an exact route.
8. The Sidak level of B8-B11 is nominal for shot-noise records.
9. Full mode (`MSRNOISE_VOID_P1S_FULL=1`) runs on a Haswell worker only;
   there is no native full leg (OQ-D4).

## Blockage as a flow change on the cylinder (P2d)

Phase P2d of card TASK-20261025-07 (branch `void-p2d`, implementation
commit `2cf6fb5`, fix `ee2cf7f`, base master `e18fa12`; card addendum
of 2026-11-20, section D) carries V9 of P2c from the x-z slab to the
r-z cylinder of
`fv2d`. It adds two forms of the fluctuating salt speed: a ring (a set of
radial columns, azimuthally uniform) and an azimuthally localized channel
(a `modal.disk_channel` section). Only `msrnoise.void_noise` is edited
(`fv2d.py` and `modal.py` unchanged; check CF9). The grounding is that of
P2c: the estimate that about eight radial detector positions would
identify a channel blockage ([ssl], a memo), several channels at
different speeds ([ssm09]), and the velocity term entering only the
precursor source ([ane90]). Every number of a test system is a labeled
assumption.

The owner accepted the planner's defaults on 2026-11-20 (card, same
date): OQ-E1 both forms with both redistributions, OQ-E2 the static
state with ring 3 at half speed, OQ-E3 the inverse coupling as a backlog
line, OQ-E4 the carried speed pattern dropped, OQ-E5 two groups within
P2d's own system only, OQ-E6 the card closed after P2d lands.

**Status of the numbers.** The checks CF1 to CF9 were fixed before any
result. The values below for CF1 to CF5 and CF7 are those of the full-mode run
of the test module (its own references) at `df3c615`, Haswell, necluster
worker 11, 125 passed (`00runs/necluster_pytest_2026-11-20_void-p2d-ta2-runs/outputs/p2d-full.log`
and `void_p2d_values.json`; the verifier's rerun on worker 4 gave the same
values, round 2 of the review). Where a value is smaller than the first
one quoted from the implementer's development script (job
`20261120T163742Z-dab76444`, worker 5, 81 entries, none failing,
`00runs/necluster_pytest_2026-11-20_void-p2d-impl2-fix/script/gates/`;
not of record), the test run's value is given. The code before the fix
(`2cf6fb5`) gave the values of the first development job
(`00runs/necluster_pytest_2026-11-20_void-p2d-impl-gates`); those are
superseded, since every mixed-inlet channel value changed.
The test records are in the verification record, rung 85 (test round at
`df3c615`, `00runs/necluster_pytest_2026-11-20_void-p2d-ta2-runs`:
default mode 115 passed and 10 skipped, full mode 125 passed; cross-run
641 tests, no failures, on Haswell and SkylakeX; kill matrix 86 of 88
mutants killed, the other two equivalent). The test round adds the
per-column precursor balance checks, production + inflow = outflow +
decay, of the forcing and of the response. The review's reruns are
entered with the review. CF7 (readings) is reported by the full-mode
run only.

**Corrected values (2026-12-21).** The mixed-inlet values from these
records used `h_c(0)` on the mixing-weight term (see "Correction
(TASK-20261221-02)" under P2c). Those below are from the full-mode run of
the corrected code, `00runs/void/2026-12-21/p1-mixed-inlet-full/outputs/p2d-full.log`
(125 passed, class c02, native SkylakeX only). The statements above that a
second run or both kernels gave the same values hold for the old record
only.

**Amendment after results (owner, 2026-11-20, "Amend V9c-M2 and fix").**
The review (REV-2cf6fb5-01) found that the first implementation left the
static inflow term out of the mixed inlet at orders `m >= 1`. The
original rule, as fixed before any result, read: "at `m >= 1` the mixed
system's block is the open inlet and the derivative has no mixing term".
That wording implied no inlet-row term at `m >= 1` at all, and the
code followed it: the per-column precursor balance then removed the
outflow of a speed change without the matching inflow (forcing off by
1.02 of `max|b|`; the readings of the first code are not of record). The
owner's amended rule is: the static inflow term `delta_u_m C0_in/dz_0`
stays on the inlet row at every order `m`, and the mixing-weight term
(the change of the outlet weights `W_j`) stays at order 0 only. The
checks CF1 (d) and CF2 use references that carry the inflow term; their
bounds are unchanged. The owner declined the option
'Restrict P2d to open/channel inlets'. The new values below are the result under the
amended rule, not a preregistered one.

### Model (V9c-M1 to V9c-M5)

1. **Source.** One real scalar speed fluctuation `delta_u(t)` (cm/s)
   with a one-sided PSD `S_u` by the laws of P2a, applied uniformly
   along z (an incompressible channel, k = 0).
   - Ring: `FlowSource` on radial columns, with `c_j` exactly as in
     V9-M1 of P2c, except that `A_j = grid.column_areas()` is the annulus
     `pi (r_(j+1)^2 - r_j^2)`.
   - Channel: `DiskFlowSource`, the indicator `1_S` of a section S of
     radius `a` about `(r_0, theta_0)`. Its projections on the radial
     columns by azimuthal order `m` are `w^c_(m,i)` (cos) and `w^s_(m,i)`
     (sin), from `fv2d.rz_source_weights(sys2, shape, m_max)`.
   - `'none'`: the speed changes by `delta_u` inside S and not elsewhere
     (the total flow changes). `'conserved'`: the rest of the
     cross-section takes the common shift `-A_S/A_R`, with `A_S = sum_i
     w^c_(0,i) A_i` and `A_R = sum_i A_i - A_S`. The weights become
     `w^c_0 - (A_S/A_R)(1 - w^c_0)` at order 0 and `(1 + A_S/A_R) w_m` at
     `m >= 1`, since the rest's indicator is `1 - 1_S`. `'conserved'`
     with `A_R <= 0` is refused.
   - The static state is the system's own and axisymmetric. A static
     localized blockage is not representable; only a localized
     fluctuation about the ring's state is.
2. **Forcing.** Per order, `b_(c,m) = -sum_i w^c_(m,i) D_i^(m) x0` and
   `b_(s,m)` likewise with `w^s`, where `D_i^(m) =
   fv2d.block_velocity_derivative(sys2, 0.0, [i], order=m)` and `x0 =
   sys2.pack(sys2.phi0, sys2.c0)`. Only the precursor rows are nonzero (a
   nonzero neutron row raises `RuntimeError`, as in P2c). Inlet row of
   column `i`, family `c`, as amended (owner, 2026-11-20): at every order
   `m` of a mixed inlet the static inflow term `+ w_(m,i) C0_in,c/dz_0`
   is added, `C0_in,c = h_c(0) sum_j W_j C0_(c,j,out)`, `W` the flow
   weights of the plenum and `h_c(0)` the unmodulated loop factor (the
   block derivative of order `m >= 1` is that of an open inlet and lacks
   it); the mixing-weight term (the change of `W_j` with the speeds)
   enters at order 0 only. The original rule had no inlet-row term at
   `m >= 1`. A channel inlet's loop term enters at every order
   (SPACE_TIME_NOISE.md 59.2), with each column's loop time held (see
   "Correction (TASK-20261221-02)" under P2c); an open inlet has no inlet
   term. A ring
   is order 0 only and uses P2c's set
   form `-(D_B x0) + (A_B/A_R)(D_R x0)`, the second term for `'conserved'`.
   Orders whose weights are all zero are not solved. At order 0 of a mixed
   inlet the mixing-weight term carries `h_c(omega)`, the loop delay, with
   `c = w^c_0` (corrected 2026-12-21): `b_(c,0)` depends on omega, and the
   inflow term keeps `h_c(0)`.
3. **Transfer.** The ring is the azimuthal average of the source: only
   order 0 enters. The localized channel is a sum over orders,
   `h_d(omega) = E_d N_d sum_(m=0)^(m_max) [c_(d,m) y_(d,m)^T b_(c,m) +
   s_(d,m) y_(d,m)^T b_(s,m)]`, with `y_(d,m) = A_m(omega)^(-T) r_(d,m)`
   (a transposed solve of `sys2.block(omega, order=m)`, not conjugate
   transposed, NRH 35; method `'adjoint'`, the default). Method
   `'forward'` forms `r_(d,m)^T x` from `fv2d.solve(..., order=m)` per
   cos and sin. The rows `r_(d,m)`, factors `c_(d,m)`, `s_(d,m)` and
   `y0` come from `fv2d.rz_detector_rows(sys2, detectors, m,
   m_max=m_max)`. `N_d = 1/y0_d` for `'own'` detectors, else 1; `E_d` is
   the electronics factor. The unit is per cm/s of `delta_u`.
4. **Flags.** `advected_above_omega_res` compares omega with
   `fv2d.advected_omega_res(sys2)` (reported, not refused);
   `exact_route_checked` is all False with a note, since no exact route
   covers a 2-D flow source (CF4 compares the one-dimensional reduction
   with the landed x-z route); the band flags are as elsewhere.
5. **CSD and records.** `DiskFlowSource` is accepted wherever
   `FlowSource` is (`_check_sources`). `localized_csd` and
   `localized_records` are unchanged: the record channel is
   `'q:<name>'`, the unit `'cm/s'`.

### API

| Object | Purpose |
| --- | --- |
| `DiskFlowSource` | frozen; `name`, `psd`, `shape` (a `modal.DiskShape` of kind `'channel'`), `redistribution`; `psd_column(omega)`, `describe()` |
| `disk_flow_source(name, *, psd, shape, redistribution)` | validated constructor; `redistribution` has no default |
| `rz_flow_weights(sys2, source, *, m_max)` | `cos`, `sin` `(m_max + 1, n_r)`, `areas`, `area_set`, `area_rest`, `conserved_coefficient`, `source_weights` (None for a ring) |
| `rz_flow_forcing(sys2, source, order, *, m_max, omega_rad_s=None)` | `b_cos`, `b_sin` `(N,)`, `source_c_cos`, `source_c_sin`, `omega_rad_s`, `max_abs_b`, `definition` |
| `rz_flow_transfers(sys2, detectors, source, omega_rad_s, *, m_max, checkpoints=None, method='adjoint')` | `h` `(F, D)`, `h_checkpoints` `(Q, F, D)`, `orders_solved`, `y0`, `backward_error`, the band and advected flags, descriptions, `definition` |

`FlowSource`, `channel_flow_*`, and every P1, P2a, P2b, and P1s function
are unchanged; `conventions()` gains the r-z flow keys, and the refusal
text of the x-z functions names the `rz_flow_*` functions. `fv2d` and
`modal` are imported inside the functions only, so a fresh import of
`msrnoise.void_noise` loads neither. Refusals are `ValueError` naming the
input: not a `System2D`; an x-z system in the `rz_flow_*` functions; no
critical state; no precursor family; ring columns outside `[0, n_r)`,
duplicated, non-integer, or boolean; a shape that is not a channel section
or lies outside the disk; an unknown redistribution or method;
`'conserved'` with `A_R <= 0`; `m_max` not a nonnegative integer (or
boolean); `omega_rad_s` missing at order 0 of a mixed inlet with nonzero
weights, or not a finite real scalar >= 0; checkpoints outside `[0, m_max]`;
detectors that are not disk
detectors; omega not finite or not positive; the L1 refusals of `psd`.

### Test systems (labeled assumptions)

- SYS-R: the C8 `msr_1g_flowing` medium; `fv2d.grid_rz(75.0, 100.0, n_r,
  n_z)` at (15, 32) (default) and (30, 64) (full); zero-flux wall and
  axial faces; `fv2d.ring_profile(grid, [0, 30, 50, 65, 75], [24, 22,
  9.5, 16])` (ring 3 at half of 19.0 cm/s, a static partial ring
  blockage, OQ-E2); inlets `'mixed'` (8.0 s, r = 0.9), `'channel'`, and
  `'open'`; band 0.1 to 1.0e+3 rad/s. SYS-R2 is `msr_2g_flowing` at
  (15, 32), mixed, the only two-group system of P2d (OQ-E5).
- Sources: RING on columns 10, 11, 12 (the centers in (50, 65) cm) and
  CHAN `disk_channel(57.5, 0.0, 5.0)` inside ring 3, both with
  `lorentzian_psd(1.0, 1.0)`; CHAN45 at 45 deg; both redistributions.
- Detectors, all `'own'`: `standoff_array(100.0, 8, 6, 30.0)` (48
  detectors) and three in-core detectors.
- REDR: `grid_rz(75.0, 100.0, 2, 64)` against its x-z twin, for CF4.

### Checks CF1 to CF9

Each bound is fixed before any result; a value exactly at its bound
passes. Values that include a mixed inlet are those of the corrected code
(record above, "Corrected values"); the others are those of the full-mode
test run at `df3c615`. The inlets are the three of SYS-R unless stated.

1. **CF1, forcing.** (a) A ring with `'none'` against the per-column
   `perturbations.velocity_forcing` of P2c's FL1: at most 1e-12 (3.75e-14
   worst at (15, 32), SYS-R2 channel inlet; 9.32e-14 worst over all
   systems, (30, 64) channel inlet). (b) Mixed inlet: rows `k >= 1` as (a),
   at most 1e-12 (4.51e-14 worst at (15, 32); 6.70e-14 over all systems);
   inlet rows against the closed form with the annulus areas, at most 1e-12
   of `max|b|` (7.43e-15 worst at (15, 32); 1.44e-14 over all systems).
   (c) Ring `'none'` bitwise equal to `-(D_B x0)` (true), `'conserved'`
   against `b_none(B) - (A_B/A_R) b_none(R)`, at most 1e-14 (0.0 without
   omega; mixed inlet with omega 1.95e-15 worst). (d) Channel at `m` in
   {0, 1, 2, 5, 16}, three inlets, against a reference that includes the
   inflow term for a mixed inlet, at most 1e-14 (2.58e-15 worst, mixed
   inlet; 0.0 for the channel and open inlets). (f) The upwind rows by hand,
   CHAN and CHAN45, at most 1e-12 (4.83e-15 worst on a mixed inlet, 5.71e-15
   over all).
   (e) Weights: `|sum_j c_j A_j| <= 1e-14 A_B` for a ring (1.05e-16), the
   same for a channel at order 0 against `A_S` (1.58e-16; the ring
   value 1.05e-16 and the order `m >= 1` value 0.0, equal to
   `(1 + A_S/A_R) w_m` within 1e-15, are from the implementer's script,
   not in the test log). The per-column precursor balances, at most 1e-12:
   forcing 2.62e-16 worst (mixed and overall); response 2.26e-15 worst on a
   mixed inlet, 5.85e-15 over all.
2. **CF2, adjoint equals forward.** Both sources, both redistributions,
   `m_max = 16`, four omegas (0.1, 1, 10, 30 rad/s): the module's adjoint
   `h` against the test's own forward route, and `'forward'` against
   `'adjoint'`, at most 1e-12 per omega (6.73e-14 worst, SYS-R1 mixed ring
   `'conserved'`).
   The default test run covers a strength-2 subset of the 18 cases (15);
   `MSRNOISE_TRIM_FULL=1` or `MSRNOISE_VOID_P2D_FULL=1` runs all 18.
3. **CF3, symmetry and linearity** (mixed, `m_max = 16`). (a) CHAN45
   against CHAN on the standoff array with the azimuth shifted by one:
   within 1e-12 of `max|h|` (3.9e-16). (b) The mirror `a <-> 8 - a`:
   within 1e-12 of `max|h|` (0.0). (c) The order-0 checkpoint of CHAN
   against `sum_i w^c_(0,i) h(ring {i})`: at most 1e-13 of the term scale
   (NRH 40; 5.2e-16). (d) Ring sums, `h('none', B)` as the sum over single
   columns and `h('conserved', B)` as `h('none', B) - (A_B/A_R)
   h('none', R)`: at most 1e-13 of the term scale (6.5e-16).
4. **CF4, one-dimensional reduction.** REDR against the landed P2c x-z
   twin, three inlets: at most `max(1e-12, 10 kappa_1 eps)` per omega
   (P2c's FL3 rule; 4.51e-11 worst, at 0.1 rad/s with the open inlet,
   against a bound of 6.3e-8). Reported: REDR at `n_z` from 32 to 512
   against the exact 1-D reference of FL5 (no development value).
5. **CF5, order-sum convergence.** One call at `m_max = 128` with
   checkpoints (16, 32, 64, 128), mixed, CHAN `'conserved'`, standoff
   `d(M) = max_omega max_d |h_M - h_2M| / max_d
   |h_2M|`. Checks: `d(32) <= 1e-5`, `d(64) <= 1e-6`. Values at (15, 32): `d(16)`
   1.16e-4 (reported), `d(32)` 2.25e-7, `d(64)` 6.09e-10; at (30, 64)
   1.04e-4, 9.31e-8, 3.97e-11. The
   in-core detectors (reported) converge slowly, since the channel
   contains the point: `d(16)` 8.1e-2, `d(32)` 7.4e-3, `d(64)` 7.8e-4.
   The `m_max` of record for channel readings is 64.
6. **CF6, CSD and records plumbing.** `localized_csd` with CHAN is
   bitwise equal to the same call with a `LocalizedSource` stand-in of
   the same name and PSD, `S_q` equals `psd_column`, the records on two
   seeds are bitwise equal, the channel is `'q:ch'`, the unit `'cm/s'`
   (true). The P1, P2a, P2b, P2c, and P1s test modules pass unchanged:
   329 passed, 41 skipped (25 + 70 + 84 + 86 + 64 passed and
   7 + 12 + 8 + 5 + 9 skipped, in that order) on a Haswell worker at
   `df3c615` (source blob `3f2abd3`; `00runs/necluster_pytest_2026-11-20_void-p2d-ta2-runs`); the same totals
   as at `2cf6fb5` (implementer's job `20261120T135939Z-dcb4e5cd`,
   worker 6, `00runs/necluster_pytest_2026-11-20_void-p2d-impl-mods`).
7. **CF7, readings (full mode; none judged).** The (30, 64) values
   come first; the (15, 32) values are in the same log (`p2d-full.log` of
   the corrected-code record; items 3, 5, and 6 are unaffected and equal in
   the old log).
   1. Localization, CHAN `'none'`, mixed, `max_k |Y_l,k|` over the
      standoff array at 0.1 rad/s: azimuthal detector `l = 0` (nearest
      the channel) 4.704e-04 against 6.9e-06 to 1.5e-05 for `l = 1`
      to 7; at 1 rad/s 1.111e-04 against 1.6e-06 to 3.9e-06; at 30 rad/s
      4.016e-07 against 4.9e-08 to 1.2e-07. With `'conserved'` the
      `l = 0` value at 0.1 rad/s is 3.104e-05.
   2. Phase of the in-core transfers, `arg(h_c75/h_x75)`, CHAN
      `'none'`: +0.2705 at 0.1 rad/s, -0.0869 at 0.3, -0.0031 at 1,
      +0.1185 at 3 (`'conserved'`: -2.3630 at 0.1, +0.2560 at 1).
   3. Static readings against the speed of ring 3 (19.0 cm/s times
      0.75, 0.5, 0.25): `s/s(1.0) - 1` is -5.813e-05, -1.330e-04,
      -2.506e-04 at (30, 64) (-5.813e-05, -1.329e-04, -2.500e-04 at
      (15, 32)).
   4. Band variance (trapezoid on 37 omegas in 0.1 to 30 rad/s,
      Lorentzian 1.0, 1.0 s), (30, 64): RING `'conserved'` SA
      3.5680e-06 to 3.5999e-06, c75 3.6233e-06, o75 3.6233e-06, x75
      3.6815e-06; CHAN `'conserved'` SA 3.4359e-10 to 4.0320e-10, c75
      6.0407e-10, o75 3.7864e-10, x75 3.8079e-10.
   5. Advected bound `advected_omega_res` 0.1381 rad/s at (30, 64) with
      0.9988 of the 4873 band bins flagged (0.09764 rad/s and 1.0000 at
      (15, 32)).
   6. CF4's reference errors, REDR against the exact 1-D reference,
      `n_z` 32 to 512 (mixed / channel / open at 1 rad/s): 1.909e-01,
      2.095e-01, 6.796e-02 at 32, falling to 1.519e-02, 1.694e-02,
      4.534e-03 at 512; orders from 0.82 to 1.10 (the last step 0.97,
      0.97, 0.99 at 1 rad/s; 0.79 for the channel at 10 rad/s).
   7. Runtimes, 37 omegas: ring 5.7 s and 5.6 s (`'none'`,
      `'conserved'`, `m_max` 0); channel 352.9 s and 353.9 s
      (`m_max` 64), at (30, 64), on the corrected-code record's worker.
8. **CF8, API and refusals.** Every refusal above raises; the advected
   flag equals the comparison with `fv2d.advected_omega_res`; a fresh
   interpreter importing `msrnoise.void_noise` loads none of `flowing`,
   `noise_sim`, `noise_field`, `modal`, `feedback`, `time_domain`,
   `inverse`, `fv2d`. The flags pass in the check script
   (`advected_omega_res` 0.0976 rad/s, so all four omegas are flagged;
   16 flag entries in `gates.json` of the implementer's job);
   the import check is one test of the module
   (`test_cf8_fresh_import_loads_no_solver`).
9. **CF9, shipped outputs.** The four `configs/cases/` workflows, the V5
   and V9 `run_tfm` cases, the five `configs/noise/` cases, and
   `verify_review` at base and tip: 12 = 4 + 2 + 5 + 1 workflows exit 0,
   367 arrays bitwise equal, the JSON differing only in provenance
   fields (implementer's record at the fix, owl native kernel, tip
   against the base `e18fa12`, scratch under
   `00runs/tmp/TASK-20261025-07/P2d/implementer/2/l12`; the first-attempt
   record is under `.../implementer/1/l12`); the diff of the
   phase is `src/msrnoise/void_noise.py` only.

Before the correction, the implementer's native SkylakeX run of CF1 at the
card's settings gave
27 passing entries, worst 4.51e-14 (owl, scratch, at `2cf6fb5`, not
rerun at the fix). A SkylakeX run of the whole script on c02 was not
placed; the native leg of the test round (the cross-run's SkylakeX leg on c02
worker 16, 641 tests, no failures) is in the test records above.

### Order-sum convergence

The channel's response is a sum over azimuthal orders. For the standoff
array, the partial sums converge in `m_max` as the values of
CF5 show (`d(M)` of 1.16e-4, 2.25e-7, and 6.09e-10 at `M` = 16, 32, and
64, (15, 32), corrected code, `00runs/void/2026-12-21/p1-mixed-inlet-full/`).
In-core detectors inside the channel converge slowly (7.8e-4 at
`M` = 64); the cause is not analyzed here. A reading from an
in-core detector inside a localized channel is therefore truncated at
`m_max`, and the size of the truncation is reported with the reading
(`h_checkpoints`).

### Judgment calls

1. **Ring in P2c's set form.** The ring's order-0 forcing uses the set
   derivative of P2c, not a sum of single-column derivatives; CF1 (c)
   demands bitwise equality with it, and CF3 (d) shows the sum rule at
   round-off.
2. **Columns with a nonzero weight only.** A channel's forcing sums
   columns in ascending order over the columns with a nonzero weight; an
   order whose weights are all zero is not solved. This changes round-off
   only.
3. **Loop order.** Orders are the outer loop and omegas the inner loop, so
   the detector rows are built once per order.
4. **Backward error.** The adjoint's backward error is componentwise
   against `A^T` (the formula of `noise_sim`'s backward error); the
   forward method reports the larger of the cos and sin solves.
5. **Mixing-weight term at order 0 only; inflow term at every order
   (amended, owner, 2026-11-20).** A mixed inlet couples order 0 only in
   the landed r-z block, so the weight term of the derivative is kept at
   order 0 and dropped at `m >= 1`. The first reading of this rule also
   dropped the static inflow term at `m >= 1`; the owner's amendment
   keeps it (model item 2); the owner declined
   'Restrict P2d to open/channel inlets'. The loop term of a channel inlet enters at
   every order. For a mixed inlet the channel transfers at `SA` moved
   (|new - old| over max|new|, SYS-R at (15, 32), four omegas 0.1 to
   30 rad/s) by 0.080 to 0.159 for `'none'` and 0.146 to 1.549 for
   `'conserved'` (the largest at 0.1 rad/s); implementer's scratch
   comparison of the old and new code, not of record, job
   `20261120T163742Z-dab76444`, `script/transfers_cmp.log`; open and
   channel inlets and a ring are
   bitwise unchanged. These shifts compare two states of the code that
   both predate the correction of 2026-12-21.
6. **Carried speed pattern dropped (OQ-E4, owner, 2026-11-20).** A
   speed pattern carried with the salt would need a density change that
   single-phase salt does not allow; the model keeps `delta_u` uniform
   along z and the carried pattern is not built. P2c's limit 3 is
   superseded by this sentence.
7. **Two groups within P2d's system only (OQ-E5, owner, 2026-11-20).**
   SYS-R2 is the only two-group check; two-group coverage of P1, P1s, and
   P2b is a backlog line.

### Limits

1. The static state is axisymmetric: a static localized blockage is not
   representable, only a localized fluctuation about the ring's state.
2. The speed change is uniform along the channel; the loop time is held
   and the loop transit is unmodulated. Under `'none'` on a mixed inlet the
   omitted transit term of a loop of fixed volume reaches 67 % (ring) and
   72 % (channel) of the transfer on SYS-R at low frequency; on a channel
   inlet it depends on how the column loops are piped (P2c limit 4).
3. The static ring blockage is prescribed, not computed from a flow
   resistance.
4. The redistribution is one of two stated limits.
5. The order sum is truncated at `m_max`; CF5 gives its size for the
   standoff array, and in-core points inside the channel converge slowly.
6. The advected flag and the discretization error of P2c's limit 1
   apply: at (15, 32) with ring 3 at half speed every band omega is
   flagged (0.0976 rad/s against the band's 0.1 rad/s lower edge), and
   transfer errors of order 10 % to 20 % near 1 rad/s are expected there.
7. No void, no temperature, no change of D; no exact route covers the
   flow source.
8. This section lifts P2c's limit 2 (x-z only): the cylinder is
   covered by the ring and the localized channel. Cross-references:
   SPACE_TIME_NOISE.md 59 to 64.

## Replication of the MSRE void-fraction measurement

Card TASK-20261025-07, addendum of 2026-11-12, phase RA (level a); phase
RB (level b, digitized figures and refits) follows the RA material, from
"Level b (phase RB)" on, and phase RC (level c, the msrnoise estimate)
from "Level c (phase RC)" on, and phase RD (level d, the closed loop)
from "Level d (phase RD)" on. Labels: [ornl2315] and [ornl2318] as
above; page numbers are printed pages.

### Scope and what is missing

1. Neither report prints a record: the measurement cannot be repeated or
   re-reduced. What is printed is two tables of `|G|`, one table of
   inferred voids, five spectra, and about 60 plotted points.
2. Level a asks one question: does each printed inference follow from the
   printed inputs of the same report? It computes no msrnoise model value
   (`msrnoise_model_values_seen: false` in the manifest).
3. The authors' hydraulic model is not rebuilt: the matrices, region
   lengths, steady profiles, the slip constant, and the reactivity
   coefficients are not printed ([ornl2318] Eq. (14), p. 9; card
   addendum, section C, gap G2).
4. Later levels (digitized figures, an msrnoise estimate, a closed loop)
   will use stated stand-ins. An msrnoise estimate then neither confirms
   nor refutes the reports: both sides rest on assumptions that are not
   shared. Level a gives no such estimate.

### Rules (fixed before any value was computed)

1. A printed decimal string whose last printed digit has unit `q` stands
   for the closed interval `[s - q/2, s + q/2]` ("0.00121": `q` = 1e-5;
   "5.0 x 10^-3": `q` = 1e-4; an integer: `q` = 1). A negative printed
   number is used by its magnitude.
2. Products and quotients of positive intervals go by their endpoints,
   a difference as `[a_lo - b_hi, a_hi - b_lo]`, in exact rational
   arithmetic; `pi` is enclosed by `[3.141592653589793,
   3.141592653589794]`. A square root is compared by squaring the printed
   interval.
3. A recomputed and a printed interval are "consistent within rounding"
   when they intersect (closed) and "different" otherwise. The deviation
   is `d` = (recomputed midpoint - printed midpoint)/printed midpoint.
4. Judgment call: a value printed with "about", "approximately", or
   "almost" is transcribed with its qualifier and used, where a reading
   needs it, as an exact point, never as an interval; a comparison with
   such an input gets `d` and no word (the sawtooth amplitude, the loop
   time, and 1.5 vol % in A3 and A7).
5. Headline words (fixed): "the printed void bracket follows from the
   printed inputs" if all 8 Table 5 entries at 0.025 cps are consistent
   within rounding; otherwise "follows except k of the 8 entries at
   0.025 cps (largest d = x %)". No other verdict word is used.

### Judgment calls of the implementation

These are readings of the card's rules that were fixed before the first
evaluation, set by hand by the implementation (the record's
`conventions` block states the rules of the previous list):

1. `VF_ref` = "0.064" is an interval like every other printed decimal.
2. A1 uses the 26 entries of Table 5 only. The analog `|G|_exp` is the
   0.00128 of [ornl2318] p. 33; D-analog, FOURCO, and CABS take the `G`
   column of Tables 1 to 3 and `|G|_calc` the Table 4 column of the model.
   The CABS coherence column is not read as `|G|`.
3. The harmonic number is `n = f/0.025`; `n = 1` is the fundamental, the
   `P_0` of Eq. (50) of [ornl2318] is read as `P_1`.
4. A4 gives two readings per model: the mean of the four printed Table 5
   entries, and the mean of the four A1 intervals (midpoint: the mean of
   the A1 midpoints).
5. A5 weights Table 5 entries (not A1 recomputations) by `1/n^2`. The
   primary reading pools all 13 entries of a model; the secondary reading
   takes the weighted mean per scheme and then the plain mean of the four
   schemes.
6. "The same results" ([ornl2318] p. 39) is read as the same three
   decimals, i.e. the interval rule applied to "0.045" and "0.023".
7. A6 is read with the printed `+- 0.004` carried (interval
   `[0.2115 - 0.004, 0.2125 + 0.004]` % dk/k) and without it.
8. The labels "0" and "-0.28" of the KNET axis of [ornl2315] Fig. 9 are
   one transcription item added beyond the card's list, for A7.
9. The headline's `d` is the signed percentage of the "different" entry
   with the largest `|d|`, formatted to one decimal.

### Headline of record

`follows except 1 of the 8 entries at 0.025 cps (largest d = +3.4 %)`.
The record is `00runs/void/2026-11-12/ra-r2/` (commit `c965d98`):
`readings.json` sha256
`03868c80c5b5cd202bef22032f2accf496ab0c3965975c3502c625be6bdd47e1`,
`manifest.json` sha256
`b1e92bab0dd4cdcf2db2373df30030d90f6a512777b63cd9e177618c4ab33a76`.
Its `readings.json` is byte-identical to that of the earlier record
`ra-r1`, which was written before the implementation commit. The
manifest of `ra-r2` shows a dirty tree only because an unrelated,
then-untracked test fixture
(`tests/fixtures/msre_void_printed_independent.yaml`) sat in the
worktree; a rerun on the clean tree gives the same `readings.json`
bytes. Both report pins matched. The transcription
`configs/void/msre_printed.yaml` and the script are identified by the
hashes in the manifest.
No post-results decision was taken: the rules above are the preregistered
ones.

The one entry is the analog scheme, Model A, at 0.025 cps. Eq. (57)
([ornl2318] p. 37) gives an interval 0.04587 to 0.04723 vol %
(midpoint 0.04655) against the printed 0.045 (interval 0.0445 to 0.0455):
the intervals are disjoint, `d` = +3.4 %. Beside it, the same Model A
reading comes out different in A5, below. The other 25 of 26 entries
intersect their printed intervals; four of them have `|d|` above 3 %
(for example Model B, CABS, 0.050 cps, printed 0.012, `d` = +3.7 %),
which is rounding of a two-digit number, not an agreement of any
particular quality. Consistency within rounding is a weak statement for
small printed values.

### Readings A1 to A8 (all from `readings.json` of the record)

| Reading | What is compared | Result |
| --- | --- | --- |
| A1 | 26 entries of Table 5 from Eq. (57) | 25 consistent, 1 different (analog, Model A, 0.025 cps, `d` = +3.4 %); Model A 12 of 13, Model B 13 of 13; analog 1 of 2, D-analog 10 of 10, FOURCO 8 of 8, CABS 6 of 6; harmonics 1 to 5: 7 of 8, 6 of 6, 6 of 6, 4 of 4, 2 of 2 |
| A2 | analog chain: 1.652e-8 / 2 against 8.26e-9; `sqrt(8.26e-9 / 5.0e-3)` against 0.00128 | both consistent (`d` = 0 and +0.42 %). Without the halving, `|G|` = 0.001818 (midpoint) and every analog void is larger by a factor 1.414; the analog voids would be 0.0661 (Model A) and 0.0339 vol % (Model B) against the printed 0.045 and 0.024 |
| A3 | ideal sawtooth, `a^2/(2 pi^2)` for the printed 0.3 psi | 0.004559 psi^2 against 0.0045 (`d` = +1.3 %) and 0.0050 (`d` = -8.8 %), no word (qualified input). The amplitudes that give the printed 0.0045 and 0.0050 are 0.298 and 0.314 psi. The printed "10%" follows from 0.0050 and 0.0045 as 10.0 % over the analyzer value (consistent) and 11.1 % over the calculated value (consistent). Eq. (50), `P_n/P_1 = 1/n^2`, is exact for harmonics 1 to 6 |
| A4 | means at 0.025 cps against 0.045 and 0.023 | Model A: 0.04425 (mean of printed entries, `d` = -1.7 %) and 0.04473 (mean of A1 midpoints, `d` = -0.6 %); Model B: 0.02325 (`d` = +1.1 %) and 0.02295 (`d` = -0.2 %); all four consistent |
| A5 | `1/n^2`-weighted average of Table 5 entries | Model A pooled 0.04670 (`d` = +3.8 %) and mean of schemes 0.04652 (`d` = +3.4 %), both different from 0.045; Model B pooled 0.02324 (`d` = +1.0 %) and mean of schemes 0.02329 (`d` = +1.3 %), both consistent with 0.023 |
| A6 | 0.00666 - 0.212e-2 against 0.00454 | consistent, `d` = 0, with and without the `+- 0.004` carried ([ornl2318] pp. 17-18) |
| A7 | `4.34/1.17` beside the abscissa scale 3.7 of [ornl2315] Fig. 10; 1.5 vol % times 0.18 % dk/k per vol % beside the KNET axis of Fig. 9; 1/25 s beside 0.05 cps | ratio 3.709 against 3.7, consistent (`d` = +0.26 %); 0.27 % dk/k is 0.964 of the axis span 0.28 as a point value (0.97 is the midpoint of the interval; no word); 0.04 cps against 0.05 (`d` = -20 %, no word, "about 25 sec") |
| A8 | ratio of Models A and B | Table 4, B over A: 1.95 at 0.025 cps, 3.25 at 0.050, 1.27 at 0.075, 6.81 at 0.100, 10.1 at 0.125, 3.93 at 0.150; Table 5 at 0.025 cps, A over B: 1.88 (analog), 1.91 (D-analog), 1.92 (FOURCO), 1.91 (CABS); pressure release `2.5/1.6` = 1.5625 as a point value (1.57 is the midpoint of the interval). No words |

### What the reading shows and does not show

Several features are noteworthy:

1. The printed void bracket of 0.023 to 0.045 vol % follows from the
   printed `|G|` and Table 4 by Eq. (57), apart from one entry that
   differs by +3.4 % (a recomputed 0.0465 against 0.045). The kb card
   made the same check by hand
   (`docs/kb/sources/robinson-fry-1969-ornltm2318.md`).
2. The Model A weighted average of 0.045 is not reproduced by weights
   `1/n^2` over the printed Table 5 entries (+3.4 % to +3.8 %). This is a
   statement about our reading of the weights and the pooling, which the
   report does not specify further ([ornl2318] p. 39); Model B reproduces
   at +1.0 % and +1.3 %.
3. The halving of the analog spectrum ([ornl2318] p. 33) is not explained
   in the report. Without it, the analog voids would be larger by a factor
   of 1.414 (A2). The reading is reported; the cause is not known.
4. The sawtooth of 0.3 psi and the two printed fundamentals differ
   (+1.3 % and -8.8 %). The 0.3 psi is an "about" value, so no word is
   given.
5. That the arithmetic follows says nothing about the model underneath it
   or about the measurement. The printed 0.023 to 0.045 vol % depends on
   `|G|_calc` of Table 4, which is the hydraulic model's output and
   cannot be re-derived here. The pressure-noise bound of 0.01 to 0.05 psi
   ([ornl2315] p. 15) is not tested by level a.

### Reproduce

```bash
.venv/bin/python scripts/msre_void_replication.py arithmetic --output-dir 00runs/void/<date>/<fresh-dir>
```

Help text, exit codes, and the manifest: `docs/reference/msre_void.md`, "MSRE void-fraction
replication (`scripts/msre_void_replication.py`)". Exit 0 means the record
is written; level a has no judged criterion that can exit 1.

### Level b (phase RB): digitized figures and refits

Card TASK-20261025-07, addendum of 2026-11-12, section G. Level b asks
two questions of the plotted figures that level a could not: how well can
the plotted points of the reports be read, and do the reports' fits and
their reading of the spectra follow from those points? It computes no
msrnoise model value (`msrnoise_model_values_seen: false` in every YAML and
manifest). The seven panels were read before any msrnoise MSRE value was
opened.

#### Procedure

The procedure is the one of the P5b digitizer
(`docs/FEEDBACK.md`, section 14.2 steps 1-8 and the survey): the PDFs are
checked against their sha256 pins, the pages rendered at 300 dpi with
poppler 24.02.0, labeled gridlines or ticks located and fitted by one
least-squares affine map per axis, symbols found by template match, and
every value stored with its pixel coordinates, flags, and a reading
uncertainty `u = max(floor, 2 r_cal + w/2)` per axis (`r_cal` the RMS
calibration residual, `w` the line width in axis units; floors 0.01 decade
on a frequency log axis, 0.015 decade on other log axes, 0.5 % of the
labeled span on a linear axis). A panel whose RMS residual exceeds 0.05
decade (log axis) or 0.5 % of the span (linear axis) is unusable. The
additions of the card are a linear axis, calibration by labeled ticks
for panels without gridlines, histogram bins (Fig. 8), and the bar ends of
Fig. 10. The tool is `scripts/msre_void_digitize.py`; it loads
`scripts/msre_digitize.py` by path and does not edit it. A curve's nodes
are explicit abscissas, or mantissas times powers of ten on a log axis;
mantissa nodes are only those inside the traced span, while an explicit
node outside it is recorded as missing (ambiguous, with a reason).

Not digitized, with the reason: [ornl2315] Fig. 2 (7.3 MW; Fig. 8 gives
the 5 MW spectra), Figs. 5 and 6 (the data of Fig. 7 against other
abscissas, p. 18), Fig. 9; [ornl2318] Figs. 2, 3b, 4, and 10 (arbitrary or
uncalibrated units, or not used by a reading).

#### The seven panels

All seven calibrations are usable (`calibrate` manifest of
`00runs/void/2026-11-13/rb-calibrate-r3/`; residuals from the committed
YAMLs, `panels[0].calibration.residual_rms`). Log axes are in decades,
linear axes in axis units.

| Panel | Printed page | Calibration | RMS residual x, y | Read |
| --- | --- | --- | --- | --- |
| [ornl2315] Fig. 4 | 17 | gridlines | 0.0037, 0.0032 | 23 and 24 calculated symbols (0.30 and 0.095 vol %) |
| [ornl2315] Fig. 7 | 22 | gridlines | 0.062 F, 0.0029 | 10 symbols (9, 5, 3 psig: 4, 4, 2) |
| [ornl2315] Fig. 8 | 23 | gridlines, piecewise x | 0.0167 cps, 0.0080 | 34 bins of each of 2 spectra |
| [ornl2315] Fig. 10 | 27 | gridlines | 5.0e-5, 2.7e-4 | 12 symbols, 10 bar ends, 2 curves |
| [ornl2318] Fig. 3a | 20 | ticks | 0.0017, 0.0016 | 23 symbols, the calculated curve |
| [ornl2318] Fig. 9 | 32 | ticks | 0.0017, 0.0053 | 17 and 18 symbols (curves A and B) |
| [ornl2318] Fig. 11 | 41 | ticks | 8.4e-5 cps, 0.00017 | 18 marks (6 callouts, 6 dots, 6 symbols) |

The 0.1025 label on the frequency axis of Fig. 11 is a misprint (the label
sits at the tick where linear spacing gives 0.125, and Table 1 lists
0.125 cps); it is left out of the map and recorded in the YAML.

#### Post-results decisions

Four decisions were taken after the first read, by the owner on
2026-11-13 (card, orchestrator entries of that date). None of the
rules below is preregistered in its refined form. Each is stated with
its original.

1. **Fig. 8, bin geometry.** Original (card G, rule iii): bin `k` spans
   `[k d, (k + 1) d]`, `d = 15/128` cps, on the global affine x map of
   the panel; the level of a bin is the median of the dark-run centers
   over the central half of its horizontal run (window
   `[k d + d/4, k d + 3 d/4]`). The first read found the windows on the
   risers of the drawn steps: the steps are centered on `k d`, and the
   global affine map has an RMS residual of 0.0167 cps (0.14 `d`, from
   the committed calibration). No bin was read. Decision: a piecewise
   x map (linear between the labeled gridlines at the row), bin `k`
   spanning `[(k - 1/2) d, (k + 1/2) d]`, level read over the window
   `[(k - 1/4) d, (k + 1/4) d]`. Declined: literal rule (iii) on a
   piecewise map, and the centered bins on the global map. Consequence:
   the weights of B5 change from 11/15, 1, ..., 1/15 to 7/30, 1, ..., 1,
   17/30 (bins `k` = 4 to 17 against the band 0.5-2.0 cps). New result:
   66 bins are read (bin 1 of each spectrum has no drawn step); with
   bin 1, 3 bins of the upper spectrum (maximum void) and 5 of the lower
   (minimum void) are flagged ambiguous (below).
2. **Fig. 11, arrows.** Original (DG-4): every Fig. 11 mark lies within
   2`u` of the Table 1-3 or analog value of its scheme and frequency, or is
   flagged. Result before the decision: at 0.025 cps the arrows give the
   stack order CABS, FOURCO, D-analog, analog; by value the order of CABS
   and analog is the reverse. Decision: keep the arrows as printed;
   DG-4 stays failed on the two dots (CABS 3.32 `u`, analog 2.27 `u`
   from their table values); those two are excluded from every refit that
   uses them. If the two arrow labels were swapped, the distances would be
   0.71 `u` and 0.33 `u` (a reading, not applied). Declined: reassign by
   value, and stop RB. B1-B8 use no Fig. 11 value, so no reading changes.
3. **B5, flagged bins.** Original (card G, B5): an ambiguous bin in
   `k` = 4 to 17 makes the reading unavailable. Result: B5 is unavailable
   for both spectra (upper spectrum: bins 6 and 10 flagged; lower
   spectrum: bins 4, 5, and 6). Decision: B5 stays unavailable under the
   card rule; the mean over all stored bins, flagged bins included, is
   reported beside it and labeled as including them. Declined: letting the
   all-bins value stand for B5, and narrowing the window to re-read. B8
   uses the all-bins value only as a labeled reading.

#### Judged checks (records `rb-check-r3` and `rb-check-r4`)

The paragraph below describes `rb-check-r3`; `rb-check-r4` follows it.
The check ran on a clean tree (tree `ab1a793b`, which is the tree of
commit `1a0b91d`; the manifests name the pre-commit scratch commit
`9e64f56`, `dirty` false) with both PDFs given (`check.json`, 666 items,
exit 1). `rb-check-r3-haswell` repeats the same check and gives the same
counts. Its manifest names Python, numpy, Pillow, and PyYAML only and
records no OpenBLAS kernel; the judged path (exact rational refit, then
the map applied in Python floats) calls no BLAS, so the repeat is not a
kernel comparison:

| Check | What it judges | Result |
| --- | --- | --- |
| DG-1 | fields and format of the seven YAMLs | 239 passed, 0 failed (`rb-check-r3`: 203, below) |
| DG-2 | every stored value recomputed from its pixels and map within 1e-12 axis units; every uncertainty from the rule | 422 passed, 0 failed |
| DG-3 | PDF sha256; PNG sha256 and size of a fresh re-render | 23 passed, 0 failed |
| DG-4 | every Fig. 11 mark within 2`u` of its table value, or flagged | 16 passed, 2 failed (the two dots of decision 2) |
| survey | no unexplained mark in the six symbol panels | 0 unexplained (`rb-survey-r3/survey.json`, exit 0) |

Post-results addition to DG-1 (owner defaults accepted 2026-11-24, card
TASK-20261124-03, OQ-7). Original: the table above, 203 DG-1 items, which
check the fields and the format of each YAML. Decision: `check` also binds
each YAML to its source: the figure's PDF page is among the panel pages
and the rendered pages; its printed page is the PDF page plus the pin's
offset; `source.url` equals the pin's; at least one panel holds data; no
panel is `pending`; and each bar-end set has one end per hint, each of a
stored point of its set. New result, on the seven committed YAMLs
(card record of 2026-11-25): DG-1 239 passed (the 203 and 36 new items),
DG-2 422, DG-3 23, and DG-4 16 passed and 2 failed, as in the table. The
record `rb-check-r3` keeps its 203 DG-1 items. The check was rerun with the
current digitizer as `rb-check-r4` (`00runs/void/2026-12-08/rb-check-r4`,
`SHA256SUMS-rb-check-r4` sha256 `b3c28e2c`, both PDFs given), which replaces
`rb-check-r3` in the data deposit: `check.json` gives DG-1 239 passed, DG-2
422, DG-3 23, and DG-4 16 passed and 2 failed, as in the table.

The six callouts are stored flagged (displaced for legibility, the arrow
leads to the dot that carries the value), the other four dots and the six
symbols lie within 2`u` (largest 0.42 `u`). Three table values inside the
panel have no symbol and are listed, not failed: CABS at 0.125 cps
(0.00102), FOURCO at 0.075 cps (0.00220), and FOURCO at 0.100 cps
(0.00104). DG-5, an independent blind re-read of the 37 values, is stored apart from the check records.
It is the blind pass of the 2026-11-13 verifier review of level b, copied
into a record directory on 2026-12-05
(`00runs/void/2026-11-13/rb-dg5-blind/`: `DG5_blind_values.json`, sha256
`62d14ff8`, `DG5_compare.json`, `SHA256SUMS`): 37 of 37 lie within 2`u`,
the largest at 0.3253 of 2`u`.

#### Post-results decision: exact calibration refit (4)

Original (card G): DG-2 recomputes every stored value from its pixels and
the calibration map within 1e-12 axis units, and the map was a floating
least-squares fit (`numpy.linalg.lstsq`). Result of the first complete
check (`rb-check-r2`, SkylakeX): DG-2 passed 422 of 422. On the Haswell
kernel the refit of the Fig. 7 map differed from the stored coefficients by
up to 6.8e-13, too close to the rule to leave it kernel dependent.
Decision (owner, 2026-11-13, "Exact refit, keep 1e-12"): every map is
fit in exact rational arithmetic (normal equations over fractions,
coefficients rounded once to the nearest double), with no BLAS call; the
1e-12 axis-unit rule of DG-2 is unchanged. Declined: loosening the
tolerance. New result (commit `1a0b91d`, records `-r3`): DG-2 passes 422 of
422 in both records (`rb-check-r3`, `rb-check-r3-haswell`), a path that
uses no BLAS; the 6.8e-13 figure above is the reason the rational fit
replaced `numpy.linalg.lstsq`. The
coefficients moved by at most 4.55e-13 (Fig. 7) and the stored values by at
most 1.1e-12 axis units; no flag changed, and the DG-4 counts are as
before (16 passed, 2 failed). The readings moved by at most 3.9e-8
relative (the first-order `u` of `alpha` in B2 and the difference of
the estimators in units of `u`); every value quoted below is unchanged at
the digits shown. The records `-r2` are superseded.

#### Fig. 8 flagged bins

Bin 1 of both spectra is flagged because the spectrum starts at about
0.18 cps. Upper spectrum (maximum void, 1180 F, 9.2 psig): bins 6 and 10,
whose run centers spread over 35.5 and 19.5 px against 5.0 px line
width. Lower spectrum (minimum void, 1225 F, 3 psig): bins 3 to 6 (spreads
36.0, 14.5, 16.0, and 11.0 px). The rule is that run centers spread by
more than two line widths do not form one horizontal run, so the bin is
flagged and never replaced by a neighbor.

The digitized values of level b are also written as plain CSV, with
their sources, calibrations, and uncertainties, by
`scripts/msre_data_package.py` (card TASK-20261202-01 G6; docs/reference/msre_void.md, "MSRE
digitized data package"). The package holds no model value.

#### Readings B1-B8 (record `rb-refit-r3`)

All values are from `readings.json` of `00runs/void/2026-11-13/rb-refit-r3/`
(sha256 `ffc8fce8...`). The card gives no headline words for level b: the
readings are reported, not judged, and the refit has no exit 1. "u" is the
reading uncertainty of the quantity.

| Reading | What is compared | Result |
| --- | --- | --- |
| B1 | Fig. 10 curve nodes against `V = sqrt(3.7e-6 x / alpha)` with the printed `alpha` | `V0` = 0: 9 of 9 nodes read within 2`u` (the node at 0.050 is outside the traced span); `V0` = 0.1: 3 of 4, the node at 0.020 is 2.82`u` low (0.2475 read against 0.2515) |
| B2 | `alpha` from the six points by three estimators, beside the printed constant | `V0` = 0: 4.77e-6 (N on `V^2`), 4.52e-6 (least squares in `V`), 4.16e-6 (`sqrt(N)` on `V`) against 4.34e-6, i.e. 1.099, 1.042, 0.959 times the printed; `V0` = 0.1: 1.54e-6, 1.35e-6, 1.03e-6 against 1.17e-6, i.e. 1.316, 1.156, 0.881 times. All six differ from the printed value by more than 2`u` (the first-order `u` of `alpha` is 6.5e-8 to 7.3e-8 for `V0` = 0 and 1.2e-8 to 1.9e-8 for 0.1) |
| B3 | the two-parameter fit of `V0` and `alpha` that the report declined (p. 26), `V0` in [0, 0.3] | minimum at the lower bound `V0` = 0, `alpha` = 4.52e-6; residual sum (vol %)^2 0.00230 at `V0` = 0 and 0.0272 at `V0` = 0.1, a ratio of 11.8 |
| B4 | identifiability: 10,000 draws, seed 2026111202, each true `delta V` times an independent uniform factor on [0.5, 1.5] | fraction of fitted `V0` <= 0.05: 1.0 under truth `V0` = 0 and 0.0002 under truth 0.1; quantiles of the fitted `V0` under truth 0.1: 0.066 (5 %), 0.100 (50 %), 0.134 (95 %) |
| B5 | `NPSDbar` of each Fig. 8 spectrum over 0.5-2.0 cps | unavailable for both (decision 3). All stored bins, flagged included: 2.05e-7 (maximum void) and 2.72e-9 (minimum void). Beside it: Fig. 7 symbols 1.40e-7 (1180 F, 9 psig) and 2.67e-9 (1225 F, 3 psig); Fig. 10 extreme abscissas times 3.7e-6: 1.65e-7 and 2.69e-9. Fig. 7 ratios of 1180 F to 1225 F: 49.5 at 9 psig (printed "almost 50"); 18.9 and 15.9 at 5 psig for the two symbols at 1179.0 and 1180.0 F (printed 15) |
| B6 | [ornl2315] Fig. 4 ratio of the 0.30 % to the 0.095 % curve at paired points, beside `(0.30/0.095)^2` = 9.972 | 14 pairs from 0.20 to 2.97 cps, geometric mean 13.19; 10.05 to 11.77 up to 1.0 cps, 12.6 to 36.3 above; one unflagged pair (11.51 at 0.40 cps). Fall from 0.2 to 1 cps: 0.0096 decade (0.095 %) and -0.061 decade (0.30 %, a rise) |
| B7 | the reports' own chain at 0.025 cps | `d rho / d P` = `|G|_calc` over the Fig. 3a curve (588.8): 2.99e-6 per psi (Model A) and 5.82e-6 per psi (Model B); pressure at which a uniform quasi-static compression with the quoted -0.18 % dk/k per vol % reproduces the model: 38.5 psia (A) and 19.78 psia (B), beside the stand-in 19.696 psia. The Fig. 3a symbol nearest 0.025 cps (0.0233 cps, 446.1) is 0.758 of the curve at 0.025 cps |
| B8 | [ornl2318] Fig. 9 | curve A minus curve B at 0.025 cps: 2.39e-6 (A 2.84e-6, B 4.46e-7); `1.652e-8` over it: 0.0069 cps beside the printed 0.0125; mean of the curve B symbols in 0.5-2 cps: 1.82e-9 (5 symbols) or 1.94e-9 (3 unflagged); 0.670 of the all-bins minimum of B5; beside `4.34e-6 V^2` at `V` = 0.023 and 0.045: 2.30e-9 and 8.79e-9 (ratios 0.79 and 0.21), beside `1.17e-6 V^2`: 6.19e-10 and 2.37e-9 (2.94 and 0.77). Neither report states the sidedness of its density (a factor of 2) |

Several features are noteworthy:

1. The printed curves of Fig. 10 follow the printed constants to within
   the reading uncertainty at 12 of the 13 nodes read, so the constants
   4.34e-6 and 1.17e-6 do belong to the curves drawn (B1).
2. The report does not say how `alpha` was estimated. Three plausible
   estimators on the six digitized points scatter by 14 % of the printed value for
   `V0` = 0 (4.16e-6 to 4.77e-6 against 4.34e-6) and by 44 % of it for `V0` = 0.1
   (1.03e-6 to 1.54e-6 against 1.17e-6), and the printed
   value lies inside both ranges; none reproduces it to within the
   reading uncertainty (B2). The ordinates are the points as plotted, not
   the six values of the private communication.
3. The six points prefer `V0` = 0 by a factor of 11.8 in the residual
   sum, with the fit on the boundary (B3), which agrees with the report's
   conclusion that `V0` is nearer zero than 0.1 ([ornl2315] pp. 26, 28).
   With errors of +-50 %
   (read as a uniform factor on [0.5, 1.5]) the fit separates the two
   truths: 2 of 10,000 draws under truth `V0` = 0.1 fit `V0` <= 0.05 (B4).
   The factor is our reading of "approximately +-50 %" ([ornl2315]
   p. 26); a wider error distribution would blur the separation.
4. B5 is not available on the card's rule. The all-bins values are close
   to the Fig. 7 and Fig. 10 values at the minimum (2.72e-9 against 2.67e-9
   and 2.69e-9) and 24 % and 46 % above them at the maximum (2.05e-7
   against 1.65e-7 and 1.40e-7, with 2 of the 14 bins flagged).
5. The curves of [ornl2315] Fig. 4 show a ratio near 10 to 12 up to
   1 cps, which is the square of the void ratio at 9.97 within 18 %,
   and a nearly flat shape (a fall of 0.01 decade between 0.2 and 1
   cps). The fall of about three decades on p. 15, for a white driver in
   that range, is for the three drivers the report eliminated (inlet salt
   temperature, velocity-induced void, and gas-flow void); Fig. 4 (p. 17)
   is the pressure driver, which was retained, so the two do not conflict.
6. Under the quoted coefficient and the stand-in bowl pressure, Model B
   of [ornl2318] gives 19.78 psia at 0.025 cps against 19.696 psia,
   a difference of 0.4 % between the two point values, and Model A needs
   a pressure larger by a factor of 1.96 (B7). The 0.4 % is finer than
   both inputs that scale it: the printed 0.064 of the reference void
   fraction has a relative half-width of 0.78 %, and the Fig. 3a curve
   node carries a reading uncertainty of 0.015 decade (3.5 % in the
   modulus). This depends on the stand-in pressure (not printed), on the
   coefficient being the one the model used (not stated), and on reading
   the ordinate of Fig. 3a as the flux-to-reactivity modulus (its units
   are not printed).
7. The noise level of [ornl2318] curve B at 5 MW is 0.79 of
   `4.34e-6 V^2` and 2.9 times `1.17e-6 V^2` at `V` = 0.023, and 0.21 and
   0.77 of them at `V` = 0.045 (B8). With the sidedness of the densities
   unstated, no verdict is given on whether the two reports agree.

Level b reads plotted marks at 300 dpi. It does not recover the authors'
data, and it reads no value that a figure does not print. The blind
re-read DG-5 is an independent check (the 2026-11-13 blind pass,
stored on 2026-12-05), kept in
`00runs/void/2026-11-13/rb-dg5-blind/` (37 of 37 within 2`u`).

#### Reproduce

```bash
.venv/bin/python scripts/msre_void_digitize.py render --sources-dir <dir with both PDFs> --output-dir 00runs/void/<date>/<fresh-dir>
.venv/bin/python scripts/msre_void_digitize.py check --sources-dir <dir with both PDFs> --output-dir 00runs/void/<date>/<fresh-dir> configs/void/msre_digitized/*.yaml
.venv/bin/python scripts/msre_void_replication.py refit --output-dir 00runs/void/<date>/<fresh-dir>
```

Help text, exit codes, and manifests: `docs/reference/msre_void.md`, "MSRE void-figure
digitizer (`scripts/msre_void_digitize.py`)" and "MSRE void-fraction
replication (`scripts/msre_void_replication.py`)". `check` exits 1 on the
two Fig. 11 dots (decision 2), as in the record.

Two behaviors changed after the record (TASK-20261124-03 P3), with no
change to any stored value. `refit` writes `readings.json` as strict JSON:
an undefined reading is `null` with a `reason` (B3's `alpha` when `b` is
not positive, its ratios when `R_min` is zero, B2's estimators when the
denominator `sum V sqrt(N)`, `sum V^4`, or `sum V^2` is not positive), and
a NaN or an infinity left in a reading exits 2 with no directory written.
`refit` on the committed digitized set writes a `readings.json` byte-equal
to that of `rb-refit-r3`. `survey` binds the render directory as `read`
does (its manifest, each PNG's sha256 against it, and the YAML's render
record), and `survey.json` records each PNG's sha256 and the render
manifest's. `survey` on `rb-render-r3` with the committed YAMLs gives the
same `unexplained` and the same count in every panel as `rb-survey-r3`.

### Level c (phase RC): the msrnoise estimate

Card TASK-20261025-07, addendum of 2026-11-12, sections C and H, with the
owner confirmation of 2026-11-13 stated below. Level c computes what the
P5c model of the 235U MSRE and the quasi-static compression M-C1 give for
the two quantities that level a and level b read off the reports: the
void fraction that the measured `|G|` of [ornl2318] implies, and the
pressure noise that the measured NPSD of [ornl2315] needs. The model
values were first seen after the seven panels of level b were read
(`msrnoise_model_values_seen: true` in the manifest of the summary).

The caveat first, because it governs every reading below. The estimate
is proportional to two numbers that neither report states: the absolute
pressure at the voids (stand-in G5) and the void reactivity coefficient
that [ornl2318] used (G4). An estimate inside the range of the reports
would not confirm them, and one outside does not refute them. The
readings are comparisons with stated stand-ins.

#### Model and stand-ins

1. The flux-to-reactivity response `K_rho(omega) = power/rho_A` is the
   one of the 1-D MSRE model of `docs/FEEDBACK.md` (P5c: unedited
   builders of `scripts/msre_feedback_compare.py`, loaded by path, config
   `configs/feedback/msre_235u.yaml`), absorption input, 4096 cells (2048
   for the mesh check), at 5 MW with `r_T` = 0, 0.5, and 1 (none
   preferred) and at 0 MW.
2. The void enters through M-C1 (`void_noise.void_continuum` and
   `continuum_csd`) with the transfer row `h_inf = -a_V K_rho`, so that
   `G_P(omega; V) = (a_V V/P0) K_rho(omega)` in psi^-1 for a mean void
   fraction `V` and a pressure fluctuation of the bowl cover gas.
3. Three labeled stand-ins, each a card default (OQ-C4 (a), OQ-C5 (a),
   and gap G2): (i) M-C1, a uniform quasi-static compression, for the
   authors' hydraulic model; it has no analog of their Model B and is
   read as the low-frequency form of Model A, so it is not used above
   4 cps; (ii) `a_V` = 0.18 per unit void fraction, the -0.18 % dk/k per
   vol % that [ornl2315] p. 4 quotes from ORNL-TM-1796, used by its
   magnitude with the sign carried by the model and uniform in the core,
   quoted and not stated as the coefficient of [ornl2318]; (iii) `P0` =
   19.696 psia, the bowl cover gas of 5 psig ([ornl2315] pp. 19-21) plus
   one atmosphere. The detector is the core-average power response of
   P5c (gap G9). The loop is a pure delay in P5c, so the humps of the
   data at 0.05 cps and above are not reproduced (gap G12).
4. `VF_ref` = 0.064 vol % is the reference of [ornl2318] Eq. (57), p. 40.

#### Frequencies

F1 is 0.025 n cps, n = 1 to 6. F2 is the 14 bin centers `k d` of Fig. 8
of [ornl2315], `d` = 15/128 cps and `k` = 4 to 17, with the weights of
B5 (7/30, twelve times 1, 17/30). F3 is 0.2, 0.3, 0.5, 0.7, 1, 1.5, 2, 3,
and 4 cps. F4 is the node and symbol abscissas of the digitized Fig. 3a
of [ornl2318] (19 nodes, 23 symbols). F5, the bins 1 to 3 of Fig. 8, was
added by the implementation because R6 reads bins 1 to 17.

Post-results decision on F2 (the owner, 2026-11-13). The card wrote the
bin centers of F2 as `(k + 0.5) d`, under the bin layout `[k d, (k + 1) d]`
that was in force before the RB ruling on Fig. 8. That ruling put the
bin `k` at `[(k - 1/2) d, (k + 1/2) d]`, and B5's weights changed with it.
The implementation therefore used `k d` as primary and asked the owner,
who confirmed it on 2026-11-13 ("Confirm k d"), consistent with the RB
ruling. The card's literal `(k + 0.5) d`, with the weights of the old
layout (11/15, twelve times 1, 1/15), is kept as a labeled secondary
("pre-ruling layout") and is reported for R5 only. Its result is the same
within 3e-4: for 5 MW and `r_T` = 0.5, `Kbar2` is 54559.56 against 54547.28
(relative difference 2.25e-4), the rms of the one-sided reading with
`alpha` = 1.17e-6 is 0.062060 psi against 0.062067 psi, and all 24
R5 words are identical between the two layouts (`rc-summary/readings.json`).

#### Judged checks V-C1 to V-C9 (the record is sound)

V-C1 to V-C9 judge the record, not any agreement with the reports.
All nine passed on the record (`rc-summary/summary.json`):

| Check | Bound | Measured |
| --- | --- | --- |
| V-C1 pins | model config, printed and digitized YAMLs, P5c script, ENDF/B-VII.1 U235 file | all match |
| V-C2 | the system is critical (library refusals stand) | built at 2048 and 4096 cells |
| V-C3 `rho_A` at `delta` and `delta/2` | 1e-6 | 1.92e-9 (4096), 2.94e-8 (2048) |
| V-C4 backward error of every kernel solve | 1e-10 | at most 4.04e-16 |
| V-C5 `\|K_rho\|` 4096 against 2048 cells | 2e-2 relative at every frequency | worst 2.92e-3 (`r_T` = 1, 0.0402 cps) |
| V-C6 open-loop FV against `harmonic_reference_cell_averages` | 2e-2 from 1e-2 rad/s | worst 4.46e-4; 80 of 81 frequencies judged; none refused, excluded, or unavailable |
| V-C7 feedback share in the band | switch at 5e-2 | `x` = 6.85e-3 (`r_T` = 0, 0.469 cps), so the band readings use 5 MW |
| V-C8 wiring `K_aug` against `(a_V V/P0) K_rho` | 1e-14 | worst 2.91e-16 (6 units at 3 void fractions) |
| V-C9 completeness | every planned unit | 13 of 13 |

The one frequency below 1e-2 rad/s (0.0015 cps) is outside V-C6's range,
as in `run_v6` of P5c. The record flags 11 grid frequencies (1.64 cps and
above, among them the bins `k` = 14 to 17) as above the verified band of
the noise system and 38 above `omega_T` = 1.513 rad/s; these flags
are in `summary.json` and are not removed from any reading.

#### Readings R1 to R7 (reported; every value for 5 MW)

1. **R1, Table M.** Eq. (57) with msrnoise and M-C1 as the model,
   `V_M = |G|_exp/|G_P(omega_n; VF_ref)| VF_ref`, for the 17 entries of
   Tables 1 to 3 and the analog value 0.00128 at 0.025 cps. At 0.025 cps
   and `r_T` = 0.5, `|G_P|` is 5.918e-3 psi^-1 and the four schemes
   (analog, D-analog CPSD, FOURCO, CABS) give `V_M` = 0.01384, 0.01309,
   0.01363, and 0.01265 vol %. The full tables for the three `r_T` are in
   `readings.json`, R1.
2. **R2, headline.** `V_M1(r_T)`, the mean of the four schemes at 0.025
   cps, is 0.0154 (`r_T` = 0), 0.0133 (0.5), and 0.0117 (1) vol %. Against
   the printed 0.023 to 0.045 vol % the fixed word is "outside by a factor
   1.49" (from 0.023/0.0154). `V_M` is proportional to the assumed
   pressure, so the pressures at which the estimate would equal the means
   of Model A (0.045) and Model B (0.023) are 57.4 and 29.3 psia (`r_T` =
   0), 66.6 and 34.1 (0.5), and 75.5 and 38.6 (1); the pressures of B7
   (RB, from the refit of Fig. 10 and Fig. 8) are 38.5 psia (A) and 19.8
   psia (B). These equivalent pressures are not a finding of a pressure
   at the voids: nothing printed fixes it.
3. **R3, Fig. 3a.** `|K_rho|` at the F4 abscissas against the digitized
   calculated curve (19 nodes) and the experimental symbols (23), judged
   consistent within twice the reading uncertainty (0.03 decade). For
   `r_T` = 0.5, 0 of 19 nodes and 1 of 23 symbols are consistent. Above
   0.007 cps (13 nodes, 17 symbols) the ratio of `|K_rho|` to the
   digitized value is 1.21 to 2.03 at the nodes and 1.39 to 2.54 at the
   symbols (`r_T` = 1: 1.21 to 2.86 and 0.39 to 3.66). Below 0.007 cps
   the ratio at the nodes falls from 1.17 (0.007 cps) to 0.165 (0.0015
   cps; 0.0015 cps is the `below_band_f_cps` entry of the flags in
   `rc-summary/summary.json`, outside the verified band of V-C6).
   The ordinate of Fig. 3a is read as a flux-to-reactivity modulus
   because its units are not printed (finding 6 of level b).
4. **R4, ratios along the harmonics.** `|G_P(omega_n)|/|G_P(omega_1)|` for
   n = 2 to 6 at `r_T` = 0.5 is 0.750, 0.438, 0.419, 0.369, and 0.337.
   Table 4 of [ornl2318] gives 0.926, 0.830, 0.339, 0.282, and 0.403 for
   Model A and 1.545, 0.539, 1.184, 1.466, and 0.813 for Model B. The
   `1/n^2`-weighted mean of R1 over the harmonics is 0.0156 vol % pooled
   over all entries and 0.01547 vol % as the mean of the schemes
   (`r_T` = 0.5).
5. **R5, the pressure noise the hypothesis needs.** With `Kbar2` the
   weighted mean of `|K_rho|^2` over F2, 54547 (`r_T` = 0.5; 54547.29 and
   54547.28 for `r_T` = 0 and 1; the bins `k` = 14 to 17, flagged above
   the verified band, carry 107/384 = 27.9 % of its weight), `S_P = alpha (100 P0/a_V)^2/Kbar2` is
   2.568e-3 psi^2 per cps for `alpha` = 1.17e-6 and 9.526e-3 for 4.34e-6
   (per (vol %)^2, the fits printed in Fig. 10 of [ornl2315]). The band
   rms is `sqrt(1.5 S_P)` under the one-sided reading of the NPSD and
   `sqrt(3 S_P)` under the two-sided one:

   | `alpha` per (vol %)^2 | one-sided rms (psi) | two-sided rms (psi) |
   | --- | --- | --- |
   | 1.17e-6 | 0.0621, "outside by a factor 1.24" | 0.0878, "outside by a factor 1.76" |
   | 4.34e-6 | 0.1195, "outside by a factor 2.39" | 0.1691, "outside by a factor 3.38" |

   All four lie above the printed 0.01 to 0.05 psi ([ornl2315] p. 15; the
   band is taken as 0.5 to 2 cps, gap G7). The words are the same for the
   three `r_T`. Because both sides of the relation scale as `V^2`, `S_P`
   does not depend on the void; it is proportional to `P0^2`.
6. **R6, shape from 0.2 to 4 cps.** The model `|K_rho|^2` normalized at 1
   cps (`r_T` = 0.5) is 1.659, 1.403, 1.213, 1.111, 1, 0.841, 0.698,
   0.473, and 0.327 at 0.2, 0.3, 0.5, 0.7, 1, 1.5, 2, 3, and 4 cps; it
   falls by 0.22 decade from 0.2 to 1 cps. The printed falls are "about
   three decades" (calculated for a white driver, for each of the three
   eliminated drivers) and "about one decade" (measured) ([ornl2315]
   p. 15). The fall of the digitized Fig. 8
   spectrum between bins 2 and 9 (the bins containing 0.2 and 1 cps) is
   0.705 decade at minimum void and -0.174 decade (a rise) at maximum
   void, and the digitized curves of Fig. 4 give 0.0096 and -0.061
   decade (B6). The implied `S_P(f)/S_P(bin 9)` (normalized at bin 9, center 1.055 cps,
   the bin containing 1 cps) at the bins 1 to 17 is in
   `readings.json`, R6; bin 1 is unavailable (no stored value).
7. **R7, sensitivities** (5 MW, `r_T` = 0.5). With the E3 coefficients
   (`s3_channels` of P5c) `V_M1` changes by -3.03 % and `Kbar2` by
   -0.097 %. With the fission input in place of the absorption input
   `V_M1` changes by -6.3e-6 and `Kbar2` by 4.2e-5 (relative).

#### Implementation choices

These were made while the code was written, before any value of record,
and are stated so that none is read as part of the card:

1. F2 at the bin centers `k d` per the RB ruling, confirmed by the owner;
   the card's `(k + 0.5) d` is kept as a labeled secondary for R5. Both
   layouts were in the code before the run. The owner confirmed `k d`
   after the values were reported, and no word changed (see the
   post-results decision on F2 above).
2. Frequencies added: bins `k` = 1 to 3 (R6 reads bins 1 to 17). V-C5
   and V-C6 are judged on every grid frequency, which is stricter than
   the card.
3. V-C6 follows `run_v6` of P5c with one change: a refusal makes a
   frequency unavailable, not a failure. A failing frequency below 1e-2
   rad/s would also be unavailable (none was). An unavailable frequency
   is so in every reading and is never replaced by a neighbor.
4. V-C4 also judges the thermal backward error.
5. The unit manifests hold no computed number, host, or time, so the
   overlap compares them byte for byte; the ENDF status, the host label,
   and the refusal messages go to `chunk-driver.json`.

Two more choices are read from the script: R3 takes the
uncertainty of the curve or symbol set of Fig. 3a (0.015 decade, so twice
is 0.03), and the overlap also compares every `K_rho` per element (1e-9
relative) and the 151 words of R1 to R7.

#### Run of record and overlap

One chunk of 13 units on one cluster worker (index 0; Haswell asked and
probed; environment `49819ede`; thin job venv; six processes of one
thread; 63.9 s wall), with the same chunk on owl with the kernel forced to
Haswell. The overlap tolerance was fixed before the map (every `K_rho`
within 1e-9 relative, every word identical); the result is 0.0 relative
difference in all ten `K_rho` units and 151 identical words
(`rc-summary/summary.json`, `overlap`; `rc-model-M4096/gather.json`,
`of_record` true). The records name the commit `970c70a` of the scratch
clone, whose tree `fb9a7e2` is the tree of the implementation commit
`c5f99a0`. Sources: `scripts/msre_void_replication.py` (sha256 prefix
`e3bcdb0c`) and `configs/void/msre_void_model.yaml` (prefix `6e322551`).
The record ran under these pins. At 2026-11-14 (owner, "Fix and re-pin
both", GROK-20261114-04) the config is re-pinned to `e05d2a3b`, because
`scripts/msre_feedback_compare.py` changed (`e7043470` to `d128636a`;
`FEEDBACK.md`, 16.3.1). The 13 units rerun on the new script are
bitwise equal to the stored `result.npz` files
(`00runs/tmp/grok1114c/implementer/1/repin/compare_all.json`, `rc`).
After the re-pin, `summary` on the stored RC record on the current tree
fails V-C1: 13 unit-pin messages with the default config, 14 with the
record's own config (`--config`), because the compare script is hashed
from the tree. Every other RC check and `readings.json` re-judge
unchanged. `fb9a7e2` is the tree object of the commit `c5f99a0` that the
record names; no run from that tree is reported. The re-judgment that
exited 0 on RC was made from commit `2ec1780bd`; from the current tree it
exits 1 (above).
The summary manifest has sha256 prefix `3b66438f`.

#### What the readings show and do not show

1. At the stand-ins, the estimate of the void fraction is lower than the
   range of the reports by a factor 1.49, and the pressure noise it needs
   is higher than the printed 0.01 to 0.05 psi by factors of 1.24 to 3.38.
   Both move with `P0` and `a_V`, as item 2 states.
2. `V_M` is proportional to `P0/a_V` and `S_P` to `(P0/a_V)^2`. A pressure
   at the voids 1.5 to 2.0 times the bowl's would bring the estimate to
   the mean of Model B, and 2.9 to 3.8 times to the mean of Model A (R2,
   the three `r_T`). The pressure at the core is not printed;
   the card did not add a second reading at it (OQ-C5 (b) is not done
   there; it is added after the results in "Level c, second reading"
   below).
3. The model falls by 0.22 decade from 0.2 to 1 cps (R6), against 0.705
   decade for the minimum-void spectrum of Fig. 8, and its response is
   1.2 to 2.0 times the calculated curve and 1.4 to 2.5 times the
   experimental symbols of the reports' Fig. 3a above 0.007 cps (R3,
   `r_T` = 0.5). The card stated beforehand that M-C1 with the P5c
   neutronics is not a rebuild of the authors' model (gaps G2, G3).
4. No reading is a verdict on either report.

#### Reproduce

```bash
.venv/bin/python scripts/msre_void_replication.py model --output-dir 00runs/void/<date>/<fresh-dir> [--chunk i/N] [--procs P] [--inputs-dir DIR]
.venv/bin/python scripts/msre_void_replication.py summary --runs <model dir> --output-dir 00runs/void/<date>/<fresh-dir> [--driver-record FILE] [--overlap-runs <dir> [--overlap-driver-record FILE]]
```

A gathered gateway run holds `chunk-manifest.json` and no
`chunk-driver.json`; the summary takes the first of the two that exists as
the driver record, also in the directory above a gateway
`outputs/` directory, for the main runs and for the overlap. The overlap
record is found the same way, and a failed overlap exits 1 with the record
written (`overlap.failures` lists the failed checks). The record's own
summary command names the driver records explicitly:

```bash
.venv/bin/python scripts/msre_void_replication.py summary --runs 00runs/void/2026-11-13/rc-model-M4096 --driver-record 00runs/void/2026-11-13/rc-model-M4096/chunk-manifest.json --overlap-runs <overlap outputs dir> --overlap-driver-record <overlap run dir>/chunk-manifest.json --output-dir 00runs/void/<date>/<fresh-dir>
```

Help text, exit codes, and the manifest: `docs/reference/msre_void.md`, "MSRE
void-fraction replication (`scripts/msre_void_replication.py`)". Exit 0
means every judged V-C (and the overlap, when given) passed.

Three behaviors changed after the record (TASK-20261124-03 P3). A unit id
found twice in one run directory exits 2, naming both copies. V-C9 now
fails on an unplanned unit as well as on a missing or an errored one (its
`passed` was true with an unplanned unit before). `model --procs 0` exits 2
(`0` was read as unset and took `NOISEDT_GW_PROCS`).

### Level c, second reading: the core pressure and the measured modulus

Card TASK-20261121-04, phase P1 (`scripts/msre_void_pressure.py`,
`configs/void/msre_loop_pressures.yaml`). Level (c) above gave the
estimate at the bowl pressure of 19.696 psia and, in item 2 of "What the
readings show and do not show", stated that a second reading at the
pressure in the core was not done (OQ-C5 (b)). This section adds it.

**Disclosure.** These readings were made after the results of level (c)
were known (R1 to R7, record `00runs/void/2026-11-13/rc-summary`), and
the rules below were written with that outcome in view. They are a
second reading chosen after the first; the rules were fixed on the
card before the script ran, but they are not a preregistered test of
level (c). The pressure at the core is not printed; every number below
is an estimate under a labeled rule, and none of the readings is judged.
The 5 MW test is read at the design flow of 1200 gpm and the design bowl
pressure, which is a labeled assumption.

#### Inputs

The script transcribes items T1 to T11 from ORNL-TM-728 (Robertson,
1965) and the `T0/P0` sentence of
ORNL-TM-2318, p. 8, from 300 dpi page images, never from the text layer
(three pinned PDFs, TM-728, TM-2315, and TM-2318, sha256 in the YAML).
The loader refuses unknown and missing keys. It also reads the RC
summary, the P5c and P6c summaries, and the P5 summary (recorded only);
each is pinned by sha256. Pressure arithmetic is in `Fraction`; one
atmosphere is 14.696 psi and a salt head is `H_ft rho/144` psi with
`rho` in lb/ft3.

#### Readings (reported, not judged)

1. Q1, the pressure at the voids in the core: Q1a, the lower bound
   `T3 + 14.696` (reactor outlet); Q1b, the upper bound
   `max(T2, T4) + 14.696 + 8 ft rho/144` (inlet plus the whole vessel
   head); Q1c, the primary estimate `T3 + 14.696 + (64 in/2) rho/144`
   (mean hydrostatic head over the graphite height). Sensitivity: `rho`
   at the smallest and largest fuel column of T9.
2. Q2, the authors' `P0` from `T0/P0 = 40` with `T0` the mean of T11
   (1200 F), in four absolute scales (Rankine or kelvin, psia or atm),
   each marked inside or outside the Q1 bracket; none is preferred.
3. Q3, level (c) at a pressure `P`: `V_M1(r_T) P/19.696` and the R5 rms
   times `P/19.696` at Q1a, Q1c, Q1b, Q2(i), and Q2(ii).
4. Q4, the void from the measured modulus: `V_A(n, scheme; P) = 100
   |G|_exp P/(a_V K_meas(f_n))` with `K_meas` from the experimental
   symbols of ORNL-TM-2318 Fig. 3a, a_V = 0.18, primary `V_A1` (mean of
   four schemes at n = 1) at 19.696 psia and at Q1c, the `1/n^2`-weighted
   pooled mean over Tables 1 to 3, and the model-form factor
   `m(r_T) = V_A1/V_M1(r_T)`.
5. Q5, the 8 MW ratio `g(omega_n)` of model to measurement (E2 Fig. 13)
   for P5c `r_T` 0, 0.5, 1 and the P6c plant unit, and `V_M1(r_T) g`
   labeled as the 8 MW ratio applied at 5 MW. Points flagged `ambiguous`
   or `excluded_v6` in the comparison summaries' readings are left out, as
   are points without a model value.

Labeled assumptions: the Fig. 3a ordinate is `|K_rho|` per unit dk/k
(finding 6 of RB, as R3); M-C1; a_V.

#### Judged checks (the record is sound)

| Check | What it tests |
| --- | --- |
| CP-J1 | pins of the inputs and, with `--sources-dir`, of the three PDFs |
| CP-J2 | transcription complete (T1 to T11), every string parses to its unit |
| CP-J3 | Q3 at 19.696 psia equals R2's `V_M1` and R5's rms bit for bit (a null R2 `V_M1` is matched by Q3's unavailable entry) |
| CP-J4 | Q4's formula with R1's model modulus reproduces R1's `V_M` (17 entries per `r_T`, three `r_T`) within 1e-12 relative |
| CP-J5 | every planned item formed or unavailable with a reason (a null R2 `V_M1` enters Q3 as unavailable, reason "R2 V_M1 unavailable") |
| CP-J6 | no `numpy`, no BLAS; modules counted without `sitecustomize` and `usercustomize` (`count_excludes`), all judged |

The run writes `chunk-driver.json` before `manifest.json`: host label,
times, input paths, Python version, the full module list,
`OPENBLAS_CORETYPE`, and the gateway's `units`, `unit_count`, and
`blas_kernel` (null). The overlap does not compare it. `readings.json` and
the slimmer `manifest.json` (counted modules, `modules_rule`, `provenance`)
hold no host field, so two hosts compare bit for bit. Every path they
record is tree-relative (the pinned files, the default record locations) or
scrubbed (`<repo>`, `<home>`); the input paths as given go into
`chunk-driver.json`. The counted modules in the manifest are a compared
field: two interpreters that load a different non-site module write
different manifests.

Post-results change (TASK-20261124-03 P3, owner default accepted
2026-11-24, OQ-6 and OQ-10). Original: CP-J5 passed a Q3 entry that was
`null` (an R2 `V_M1` of `null` was stored as `null`). Decision: the entry is
stored as `unavailable` with the reason "R2 V_M1 unavailable", and CP-J5
accepts only a formed or reasoned entry.
The script `scripts/msre_void_replication.py`
changed (sha256 prefix `7b998635`), so `TREE_PINS['replication_script']` of
`scripts/msre_void_pressure.py` is re-pinned from `3042ae6b`. `run` on the
changed tree writes a `readings.json` equal to that of `pressure-run`
except the replication script's sha256 in `pins` and in CP-J1's file
entries (card record of 2026-11-25). The record `pressure-run` keeps its
old pin; it is not rerun as a run of record.

Post-results change (TASK-20261025-07 RD2a, 2026-11-27). Phase RD2a
changes `scripts/msre_void_replication.py` again, so
`TREE_PINS['replication_script']` of `scripts/msre_void_pressure.py`
moves from `7b998635` to `cdb56d77` (full sha256
`cdb56d7750e4c9ade7665e6606f765cbb14c395950fdedca1e69296e17f72e02`). The pressure tool
uses nothing that RD2a changes, and `pressure-run` keeps its old pin.

Post-results change (TASK-20261025-07 RD2a-fix, 2026-11-28; finding
REV-c74b8ed-01). The fix (commit `c74b8ed5`) makes the chunk drivers
report `unit_count` as the plan length, so the gateway gathers farmed
runs. `TREE_PINS['replication_script']` of `scripts/msre_void_pressure.py`
moves from `cdb56d77` to `c0844b61` (full sha256
`c0844b61a8c872f7609d7c482973fefe6ff76aea2243af561f3a06909c0b1d3c`).
The pressure tool uses nothing that changed, and `pressure-run` keeps its
old pin.

Two driver fields changed in TASK-20261128-01 P2 (accepted defaults of the
card's owner question 5, 2026-11-28; records of record keep their
old form, new runs get the new one). The RC `model` and RD `closed-loop`
drivers recorded `blas_kernel` as `OPENBLAS_CORETYPE` or `'native'`, so on a
native-kernel farmed run the gateway's probed kernel name differed from it
and it set `kernel_conflict`. They now record `blas_kernel`, the OpenBLAS
core numpy loaded in the driver process (`msrnoise.synthesis._blas_kernel()`,
for example `'SkylakeX'` or `'Haswell'`), and `blas_kernel_asked`, the
`OPENBLAS_CORETYPE` asked for (`'native'` when unset). When the probe fails,
`blas_kernel` is null with `blas_kernel_reason`, and the summaries fail that
driver record as missing `blas_kernel`. `summary.json` copies `blas_kernel`
as before and adds `blas_kernel_asked` to the driver blocks and, when the
overlap's driver record has it, to `overlap_driver`; records without it
show no such key. For the same change `TREE_PINS['replication_script']` of
`scripts/msre_void_pressure.py` moves from `c0844b61` to `6e36afc9` (full
sha256
`6e36afc9a73701691668c7a658676c9ebf6e71045868336ab47d5735a5a73ef9`), and the
old pin now exits 2 as a pin mismatch.

#### Judgment calls of the implementation

1. R1 has 17 entries per `r_T`, not the 18 the card stated; CP-J4
   covers the 17 that exist (card, entry of 2026-11-21).
2. The 134 lb/ft3 density column is the partially enriched column, used
   as a labeled stand-in for the 1968 fuel: no printed locator ties the
   1968 fuel to a Table 2.1 column (OQ-8, owner default). The extremes
   are the sensitivity.
3. Q5 at n = 6 is unavailable: the CABS curve ends at 0.823 rad/s, below
   omega_6 = 0.942 rad/s. The plant `g` is not multiplied by `V_M1`, since the plant unit has
   no `r_T`.
4. Inputs `--rc-summary`, `--p5c-summary`, `--p6c-summary`, and
   `--p5-summary` were added to the CLI, each sha256 pinned.

#### Development readings (not of record)

A development run on a c01 worker (card entry of 2026-11-21, not of
record) passed CP-J1 to CP-J6.

#### Readings of record

Owner ruling 2026-11-21, on the stop at the first run of record: "Fix
the script, rerun". The first run (not of record) passed CP-J1 to CP-J6
but failed the gateway's completeness and overlap comparison (no
`chunk-driver.json`; host fields inside the compared outputs; a module
count that differed by one `sitecustomize` between the two hosts).
Declined option: rule and accept that run. Decision: the script writes
`chunk-driver.json`, keeps host fields out of the compared outputs, and
counts modules without site customizations; the run was repeated.

The record is `00runs/void/2026-11-21/pressure-run` (`readings.json`,
`manifest.json`); CP-J1 to CP-J6 all passed. The readings are reported,
not judged. Values are from `readings.json`.

1. Q1, the pressure at the core (psia; `rho` = 134 lb/ft3, the labeled
   stand-in of item 2 above): Q1a 21.696, Q1c 24.177, Q1b 57.140. The
   density extremes, 130 and 140 lb/ft3, move Q1c to 24.103 and 24.289
   and Q1b to 56.918 and 57.474; Q1a does not depend on it.
2. Q2, the `P0/T0` sentence read in four ways: (i) 41.492 psia and
   (ii) 23.051 psia lie inside the Q1 bracket (Q1a to Q1b); (iii) 338.757
   psia and (iv) 609.763 psia lie outside it. A non-absolute temperature
   scale is not a reading, and none is preferred.
3. Q3, the model `V_M1` (vol %) at `r_T` = 0, 0.5, 1: 0.0154, 0.0133,
   0.0117 at the bowl pressure 19.696 psia; 0.0190, 0.0163, 0.0144 at
   Q1c; 0.0170, 0.0147, 0.0129 at Q1a; 0.0448, 0.0386, 0.0340 at Q1b.
   Relative to the bowl-pressure reading the pressure factor is 1.102
   (Q1a), 1.228 (Q1c), and 2.901 (Q1b). At Q2(i) and Q2(ii) the values
   are 0.0325, 0.0280, 0.0247 and 0.0181, 0.0156, 0.0137. Against the
   reports' bracket the model reads outside by a factor 1.49 at the
   bowl pressure, 1.35 at Q1a, and 1.21 at Q1c, inside at Q1b; at Q2(i)
   inside, at Q2(ii) outside by a factor 1.27. The R5 rms entries (24
   per pressure) are all outside, by factors 1.24 to 3.38 (bowl), 1.37
   to 3.72 (Q1a), 1.52 to 4.15 (Q1c), 3.60 to 9.81 (Q1b), 2.61 to 7.12
   (Q2(i)), and 1.45 to 3.96 (Q2(ii)).
4. Q4, the void from the measured modulus (`a_V` = 0.18, 22 unflagged
   Fig. 3a symbols). `V_A1` (vol %): 0.0311 at the bowl pressure,
   0.0343 (Q1a), 0.0382 (Q1c), 0.0903 (Q1b). Pooled means (weights
   `1/n^2`): 0.0341, 0.0375, 0.0418, 0.0989. All but Q1b lie inside the
   reports' bracket; Q1b is outside it by a factor 2.01. The ratio
   `m(r_T)` = `V_A1`(19.696 psia)/`V_M1`(`r_T`) is 2.016, 2.341, 2.653
   for `r_T` = 0, 0.5, 1. The reading uses no model of the reactor
   dynamics and is not a measurement of the void.
5. Q5, the 8 MW model-to-measurement ratio applied at 5 MW (labeled):
   `V_M1(r_T)` times the P5c `g` of the same `r_T` at n = 1 is 0.0214,
   0.0237, 0.0255 vol % for `r_T` = 0, 0.5, 1. The ratios `g` at
   n = 1 to 5 are 1.385, 1.332, 1.646, 1.626, 1.602 (`r_T` = 0);
   1.784, 1.768, 1.313, 1.722, 1.625 (0.5); 2.174, 2.520, 1.105,
   1.781, 1.723 (1); and, for the plant unit, which has no `r_T` and is
   not multiplied by `V_M1`, 1.899, 1.851, 1.424, 1.704, 1.576.
   Harmonic n = 6 is unavailable: the CABS curve ends below omega_6.

#### Reproduce

```bash
.venv/bin/python scripts/msre_void_pressure.py run --output-dir 00runs/void/<date>/<fresh-dir> (--host-label TEXT | --chunk 0/1) [--sources-dir DIR] [--config CONFIG] [--rc-summary DIR] [--p5c-summary FILE] [--p6c-summary FILE] [--p5-summary FILE]
```

Help text and exit codes: `docs/reference/msre_void.md`, "MSRE void replication at the
core pressure (`scripts/msre_void_pressure.py`)". Exit 0 means every
CP-J passed.

### Level d (phase RD): the closed loop

Card TASK-20261025-07, addendum of 2026-11-12, section I, started on the
owner's go of 2026-11-13. Level d asks a question that levels a to c cannot
reach: if the void fraction were known, would the estimators of [ornl2318]
recover it from records of the length and noise of the pressure test? A
pressure record and a flux record are synthesized with a known void, the
authors' three estimators (E1 to E3) and Eq. (57) are applied to them, and
the result is compared with the truth. There is no post-results decision in
this phase; one disclosure about a smoke run is stated below.

The caveat first. The flux response is the `G_P` of level c, so it carries
the stand-ins of level c (the void coefficient 0.18 per unit void
fraction, the bowl pressure 19.696 psia, the quasi-static compression
M-C1). The truth `alpha0` = 4.5e-4 (0.045 vol %, the printed mean of
Model A at 0.025 cps) is a chosen input, not a finding. The study measures
what the estimators do to a known signal in noise; it says nothing about
the size of the void in the MSRE.

D1's void line is an identity whenever the signal's `G_P` and the Eq. (57)
reference are the same linear function of the void fraction, as they are
here (both come from `rc_gp`). A wrong linear coefficient in `G_P`, used
on both sides, is therefore not what D1 refuses; the harmonic-power line
and D2 judge other parts. Recovery under noise is reported as D3.

#### Records

1. Time base: sampling frequency 6.4 Hz, N = 2^15 samples, 5120 s, which
   is 128 periods of the 40 s sawtooth; harmonic n of 0.025 cps sits on
   FFT bin 128 n and on Welch bin 8 n (`nperseg` 2048, 8 periods).
2. Pressure: the band-limited ideal sawtooth
   `p(t) = -(a/pi) sum_{n=1}^{127} sin(2 pi n f0 t)/n`, `a` = 0.3 psi,
   `f0` = 0.025 cps ([ornl2318] p. 22); harmonic n has power
   `a^2/(2 pi^2 n^2)` ([ornl2318] Eq. (50)).
3. Flux (dN/N0): the periodic response
   `sum_n Re[G_P(omega_n; alpha0) c_n e^(i omega_n t)]` with `c_n` the
   complex amplitude of the pressure harmonic, `G_P` of level c at 5 MW,
   `r_T` = 0.5, and 4096 cells. `K_rho` is recomputed at all 127 harmonics
   (the flux needs every harmonic of the pressure; the RC record holds
   n = 1 to 6) by the same call as the RC unit, and `rc_identity` compares
   n = 1 to 6 with that record.
4. Background: one `synthesis.synthesize_csd` record of two independent
   channels, `factor='cholesky'`, band (0.005, 3.0) Hz. The pressure
   background is flat with `S_n` = 1.0e-6 psi^2/Hz, the study's setting,
   not a sensor property and not the 0.01 to 0.05 psi rms range of the
   card. One FFT bin of it is 1.0e-6/5120 = 1.95e-10 psi^2, which is
   4.3e-8 of the fundamental's 4.559e-3 psi^2, so the pressure noise is
   negligible in E1 and E3 (4.3e-8 of the line) and in the E2 Welch bin
   (1.03e-6: 1.0e-6/(4.559e-3/0.0046875)), not zero. The flux
   background is flat with
   `S_b = |G_P(omega_1)|^2 a^2/(2 pi^2)/(SNR x 0.0125 cps)`, one-sided per
   Hz: the signal-to-noise ratio is the fundamental's flux line power over
   the background in the 0.0125 cps analog bandwidth ([ornl2318] p. 27).
   This definition is a labeled stand-in: the report states "approximately
   10" at the fundamental with no definition (p. 42). The values are
   `S_b` = 6.315e-7 per Hz at SNR 10 and 6.315e-6 at SNR 1
   (`summary.json`, `G_P.S_b_per_hz`). The labeled SNR refers to that
   analog band. One FFT bin is 6.4/32768 = 1/5120 Hz, so the single
   unwindowed bin that E1 and E3 read has a signal-to-background ratio 64
   times the label (0.0125 x 5120), 640 at SNR 10. The Welch estimate of
   E2 has a Hann bin of equivalent noise bandwidth 1.5 x 6.4/2048 =
   0.0047 Hz, which is 3/8 of that band, so its signal-to-noise ratio is 8/3
   of the label and its coherence at SNR 10 is
   `s/(1 + s)` with `s` = 10 x 8/3, 0.964 (the table below: 0.965 at
   n = 1). The scatter and bias in the readings are properties of this
   choice, not of the report's analyzer.
5. Replicates: R = 64 per study, study SNR 10 from
   `SeedSequence(2026111201)` and SNR 1 from `SeedSequence(2026111203)`;
   replicate `r` takes `spawn(64)[r]` and splits it with `.spawn(2)` into
   the test record's background and an independent no-test record.

#### Estimators

For harmonic n = 1 to 6, with `X` the `rfft` of the full record without a
window and `L = 2|X|^2/N^2` the line power:

1. E1: the flux line power of the test record minus that of the no-test
   record at bin 128 n ([ornl2318] Eq. (49)), over the pressure line power
   of the test record as measured (Eq. (47)); it estimates `|G_P|^2`.
2. E2: `S_hat[N, P]/S_hat[P, P]` at Welch bin 8 n (`welch_csd`), with the
   magnitude-squared coherence (Eqs. (51) and (52)).
3. E3: the ratio of the two FFTs at bin 128 n (Eq. (53)).
4. Void: Eq. (57), `V = |G_e|/|G_P(omega_n; VF_ref)| VF_ref` with
   `VF_ref` = 0.064 vol % (p. 40), from moduli; `|G_E1| = sqrt(E1)`. A
   replicate whose E1 difference is negative gives no E1 void; it is
   counted and left out of E1's statistics. CABS is the quantity of E2
   computed another way and is not implemented.

#### Judged checks (the record is sound)

Every judged item passed on the record
(`rd-closed-loop/summary/summary.json`):

| Check | Bound | Measured |
| --- | --- | --- |
| Completeness | 130 planned units, each present and `ok` | 130 of 130, no error, none unplanned |
| `rc_identity`, `K_rho` at n = 1 to 6 against the RC unit | 1e-9 relative per element | 0.0 (bitwise equal) |
| D1 harmonic powers, no background, n = 1 to 6 | 1e-12 relative to `a^2/(2 pi^2 n^2)` | 1.11e-15 |
| D1 E1, E2, E3 against `\|G_P\|^2`, `G_P`, `G_P` | 1e-10 relative per harmonic | 1.29e-15, 4.66e-16, 6.57e-16 |
| D1 Eq. (57) for E1, E2, E3 against `alpha0` | 1e-10 relative | 7.77e-16, 3.33e-16, 7.77e-16 |
| D2, SNR 10, n = 1, R = 64: max `\|t\|` of five statistics | 2.648467 (Sidak, m = 5, 63 degrees of freedom) | 1.9991 (Im E2) |
| Overlap, worker against owl | each unit's estimates 1e-9 relative, the five `t` 1e-6, verdicts identical | 0.0 and 0.0 over 129 units |

Completeness compares the planned spawn keys, seeds, entropy, unit ids,
and script hash with the units' records. It does not rebuild an array from
its seed, and `tree_dirty` is recorded in the driver summary and not
judged. `--cells 4096` marks the run a smoke (`of_record` false) while
`rc_identity` passes and the exit code is 0.

The five D2 statistics are the real and imaginary parts of the mean of
`G_E2 - G_P` and of `G_E3 - G_P`, and the mean of E1's line-power
difference minus `|G_P|^2 a^2/(2 pi^2)`, each over its standard error. Their
`t` are 0.2188 (Re E2), 1.9991 (Im E2), 0.2593 (Re E3), 1.8465 (Im E3), and
-0.9897 (E1 line power) (`readings.json`, `d2_t`). The test was a single
stage with no reseeding; a failure would have stopped for the owner.
No bias of E2, E3, or E1's line power is detected at SNR 10, n = 1,
within 64 replicates; the largest statistics are those of Im E2 and
Im E3, at 1.9991 and 1.8465 standard errors. The test does not detect a
bias below the Sidak bound of 2.648467 standard errors: one unsubtracted
background line at SNR 10 is 1.23e-10, 0.23 of the E1 line-power standard
error of 5.356e-10 (`summary.json`, `checks.D2.statistics.E1_line`).

The record flags 118 harmonics of the sawtooth (n = 10 to 127) as above
`omega_T` = 1.513 rad/s, the thermal verified band of the noise system
(`G_P.thermal_above_omega_res`). Harmonics n = 1 to 6 (at most 0.942 rad/s)
are inside it. The flagged harmonics enter the flux record, and the judged
and reported quantities read only the bins of n = 1 to 6.

#### Readings D3 (reported; none judged)

For each estimator and harmonic n = 1 to 6 the record gives the mean and
standard deviation of the inferred void over `alpha0`, the modulus bias,
the mean coherence, and the fraction of replicates with a negative E1
difference (`readings.json`, `D3`). The modulus bias is the mean of
`|G_e|/|G_P|` minus 1, and equals the mean of `V/alpha0` minus 1 (the
identity of D1). Entries are the mean of `V/alpha0`, with the standard
deviation in parentheses; E1 is over the replicates with a nonnegative
difference, and the number of those is in brackets when below 64.

SNR 10 (seed 2026111201):

| n | E1 | E2 | E3 | Coherence (E2) | E1 difference < 0 |
| --- | --- | --- | --- | --- | --- |
| 1 | 0.996 (0.027) | 0.996 (0.028) | 0.997 (0.027) | 0.965 | 0 |
| 2 | 1.015 (0.072) | 1.023 (0.073) | 1.021 (0.071) | 0.797 | 0 |
| 3 | 0.940 (0.210) | 0.982 (0.189) | 0.977 (0.193) | 0.365 | 0 |
| 4 | 0.965 (0.287) [62] | 1.021 (0.291) | 1.016 (0.297) | 0.244 | 0.031 |
| 5 | 0.968 (0.397) [58] | 1.054 (0.374) | 1.047 (0.393) | 0.149 | 0.094 |
| 6 | 1.105 (0.486) [50] | 1.115 (0.515) | 1.106 (0.517) | 0.109 | 0.219 |

SNR 1 (seed 2026111203):

| n | E1 | E2 | E3 | Coherence (E2) | E1 difference < 0 |
| --- | --- | --- | --- | --- | --- |
| 1 | 1.007 (0.092) | 1.018 (0.090) | 1.017 (0.091) | 0.738 | 0 |
| 2 | 0.983 (0.236) | 1.041 (0.204) | 1.043 (0.204) | 0.305 | 0 |
| 3 | 1.127 (0.563) [52] | 1.283 (0.494) | 1.275 (0.520) | 0.093 | 0.188 |
| 4 | 1.425 (0.731) [41] | 1.490 (0.737) | 1.473 (0.739) | 0.078 | 0.359 |
| 5 | 1.778 (1.032) [37] | 1.735 (0.961) | 1.699 (0.952) | 0.053 | 0.422 |
| 6 | 2.287 (1.122) [39] | 2.389 (1.137) | 2.364 (1.150) | 0.056 | 0.391 |

Table 5 of [ornl2318] beside them (`readings.json`, `table5_spread`; vol
%; standard deviation with one degree of freedom removed; the single-entry
columns have no spread):

| Column | Entries | Mean | sd/mean | (max - min)/mean |
| --- | --- | --- | --- | --- |
| CABS, Model A | 3 | 0.0463 | 0.201 | 0.367 |
| CABS, Model B | 3 | 0.0263 | 0.643 | 1.253 |
| D-analog CPSD, Model A | 5 | 0.074 | 0.602 | 1.473 |
| D-analog CPSD, Model B | 5 | 0.021 | 0.650 | 1.571 |
| FOURCO, Model A | 4 | 0.071 | 0.542 | 1.127 |
| FOURCO, Model B | 4 | 0.0315 | 0.959 | 2.095 |
| Four schemes at 0.025 cps, Model A | 4 | 0.04425 | 0.0386 | 0.0904 |
| Four schemes at 0.025 cps, Model B | 4 | 0.02325 | 0.0412 | 0.0860 |

Several features are noteworthy:

1. At SNR 10 and n = 1 the three estimators recover the void within 0.4 %
   in the mean, with a standard deviation of 2.7 % to 2.8 % of `alpha0`; at
   SNR 1 the mean is within 1.8 % and the standard deviation is 9.0 % to
   9.2 %. The four printed schemes at 0.025 cps differ among themselves by
   sd/mean 0.039 (Model A) and 0.041 (Model B), which is larger than the
   2.7 % of one record at SNR 10 but smaller than the 9 % at SNR 1.
2. The standard deviation grows by a factor of 18 from n = 1 to n = 6 at
   SNR 10 (E2: 0.028 to 0.515) and a factor of 13 at SNR 1 (0.090 to
   1.137). The coherence falls from 0.965 to 0.109 and from 0.738 to
   0.056, because the harmonic power falls as `1/n^2` while the background
   is flat.
3. The modulus bias is small and positive at SNR 10 for E2 and E3 (up to
   0.115 and 0.106 at n = 6) and large at SNR 1 (1.39 and 1.36 at n = 6),
   as expected when noise adds power to a modulus. E1's bias at SNR 10 is
   negative at n = 3 to 5 (-0.060, -0.035, and -0.032). At n = 3 no
   replicate is left out, so the cause is not the exclusion: E1's power
   is unbiased, and the square root of an unbiased power is biased low.
   The share of such replicates reaches 0.219 at n = 6 (SNR 10) and 0.422
   at n = 5 (SNR 1).
4. The report ascribes the scatter of Table 5 to the `1/n^2` powers and to
   mixing (p. 39). The records here have exact `1/n^2` powers and no
   mixing, so any scatter in them is statistical; the supplementary
   computation below sets it beside the printed columns.

A supplementary computation, not of record and not in `readings.json`. It
was added after the D3 values were seen, in neither the card nor the
settings fixed beforehand, and was made for this section from the unit files
of the record. Per replicate it takes the sd/mean of `V/alpha0` across the
harmonics that each Table 5 column prints (the standard deviation with one
degree of freedom removed; with none removed the SNR 10 values are 0.073,
0.109, and 0.165), and gives the median over the 64 replicates for E2. E1 is
within 0.04 of it, but only over replicates whose E1 differences are
nonnegative at all harmonics used: at SNR 1, 12, 33, and 45 of the 64
replicates are dropped for three, four, and five harmonics. At SNR 10 it is
0.089 (n = 1 to 3), 0.126 (n = 1 to 4), and 0.185 (n = 1 to 5); at SNR 1 it
is 0.235, 0.349, and 0.442. The printed columns read 0.20 (CABS A, three
harmonics), 0.54 (FOURCO A, four), and 0.60 (D-analog A, five). At SNR 1 the
statistics of this setup give 0.235 against the CABS column's 0.20, and 0.35
and 0.44 against 0.54 and 0.60 for the other two.

#### Implementation choices

Fixed in a settings note written on 2026-11-13 before any RD value was
computed:

1. `K_rho` at 127 harmonics in one call and the `rc_identity` check (above).
2. The line power is `2|X|^2/N^2` of the unwindowed `rfft`; the phases of
   the sawtooth use the exact table `(n j) mod 256`.
3. E1 divides by the measured pressure line power of the test record, as
   the report divided by its measured 5.0e-3.
4. A replicate with a negative E1 difference gives no E1 void and is
   counted.
5. The coherence is the magnitude-squared coherence
   `|S_NP|^2/(S_PP S_NN)` at Welch bin 8 n.
6. D1 is judged per harmonic, with the modulus of the reference at that
   harmonic as the denominator, which is stricter than a maximum over n.

The overlap compares 129 units, `d1` and the 128 replicates
(`summary.json`, `overlap.n_units`).

#### Disclosure: smoke run before the record

Before the run of record a smoke run on a 64-cell `G_P` with the same seeds
checked the structure of the code. Its D2 statistics were seen, so the
outcome of D2 was previewed: max `|t|` 1.999 (Im E2) at 64 cells (the smoke
log, not of record), and 1.9991 on the record. The smoke is not of record
(it fails `rc_identity`, as it must at 64 cells), and no definition,
setting, tolerance, or seed was changed after it. The D2 bound was fixed in
the card (2.648467); the disclosure is stated because the D2 pass of the
record was not a blind test.

#### Run of record and overlap

One chunk of 130 units on one cluster worker (index 0; Haswell asked and
probed; environment `49819ede`; thin job venv; six processes of one thread;
42.4 s driver wall, 48.4 s job wall, job `20261113T225839Z-a3e5dd57`), with
the same chunk on owl with the kernel forced to Haswell. The overlap
tolerance specification was fixed before the map (sha256 prefix `5d126a72`):
the estimates within 1e-9 relative, the five `t` within 1e-6. The result is
0.0 in both (`summary.json`, `overlap`; `units/gather.json`, sha256 prefix
`38e21a56`, `of_record` true). The records name the commit `8f247fa` of the
scratch clone, whose tree `2b99a6e` is the tree of the implementation commit
`0a0555d`. Sources: `scripts/msre_void_replication.py` (sha256 prefix
`5614bcb7`) and `configs/void/msre_void_closed_loop.yaml` (prefix
`6ec14148`). The summary manifest has sha256 prefix `36edc06d`.
The record ran under these pins. Re-pinned at 2026-11-14 (owner, "Fix
and re-pin both", GROK-20261114-04) to `1a6ba412` with the script
(`d128636a`, as for level c). The 130 units rerun on the new script are
bitwise equal to the stored units and to the owl overlap
(`compare_all.json`, `rd`). A re-judgment of the stored record passes
the record's own config with `--config`: exit 0.

#### What the readings show and do not show

1. With the model of level c as the truth and a pressure test with the
   authors' record length, the estimators E1 to E3 recover the void at the
   fundamental to 0.4 % in the mean at SNR 10 and 1.8 % at SNR 1, and
   the statistical scatter alone is about 3 % and 9 % there.
2. At the higher harmonics the scatter and the bias of the modulus grow
   because the harmonic power falls as `1/n^2`: at SNR 1 and n = 6 the mean
   of the inferred void is 2.29 to 2.39 times the truth.
3. Statistics alone give a scatter across harmonics of 0.09 to 0.19 (SNR 10)
   and 0.24 to 0.44 (SNR 1) in sd/mean (the supplementary computation, added
   after the D3 values were seen; one seed set per SNR, and E1's mean is
   conditional on a nonnegative difference), against 0.20 to 0.60 for the
   three Model A columns of Table 5. It does not follow that the
   report's explanation (`1/n^2` powers, mixing) is wrong; the study does
   not separate the causes.
4. The study does not test the size of the void, the stand-ins of level c,
   or the hydraulic model. It tests the estimators on records whose truth
   is set by hand.

#### Reproduce

```bash
.venv/bin/python scripts/msre_void_replication.py closed-loop --output-dir 00runs/void/<date>/<fresh-dir> --host-label TEXT [--chunk i/N] [--procs P] [--inputs-dir DIR]
.venv/bin/python scripts/msre_void_replication.py closed-loop-summary --runs <closed-loop dir> --driver-record <chunk-manifest.json> --output-dir 00runs/void/<date>/<fresh-dir> [--overlap-runs <overlap outputs dir> --overlap-driver-record <overlap chunk-manifest.json>]
```

`--host-label` is required outside the gateway, which sets
`NOISEDT_GW_WORKER_LABEL`. The summary also reads the RC unit pinned in the
config (`--rc-record` overrides the path). Help text, exit codes, and the
manifest: `docs/reference/msre_void.md`, "MSRE void-fraction replication
(`scripts/msre_void_replication.py`)". The exit codes are 0 every unit ran
(`closed-loop`) or completeness, `rc_identity`, D1, D2 (and the overlap,
when given) pass (`closed-loop-summary`), 1 one of those fails with the
records written, and 2 invalid input or any other error.

Two records changed after the run (TASK-20261124-03 P3). The unit and
driver pins of `closed-loop` carried `actual_path`, the config file read
(tree-relative or scrubbed), beside `path` and the sha256: `path` is the
config of record, and a copy passed by `--config` records its own path
under `actual_path`. Only `path` and the sha256 are judged. Since
TASK-20261128-01 P2 (accepted default of the card's owner question 4,
2026-11-28) new unit manifests carry `path` and the sha256 only, so units
of two sites that read the config at different paths are byte-equal;
`chunk-driver.json` keeps `actual_path`. Units written before it keep the
key, and `closed-loop-summary` reads both forms. The summary's
driver block carries `mesh_M`. `closed-loop-summary` on `rd-closed-loop`
gives the files of its `summary/` except `runs.directory` and the added
`driver.mesh_M`. `closed-loop --procs 0` exits 2, as for `model`.

#### R = 1024 replicates per SNR (phase RD2a, options only)

TASK-20261025-07, addendum 2026-11-26 (RD2). Phase RD2a adds options and
summary outputs; it runs nothing at R = 1024, and this section holds no
value from such a run. The run and its readings are phase RD2r.

1. Options. `closed-loop` and `closed-loop-summary` take `--replicates R`
   (default 64) and `--first-replicate R0` (default 0). The plan has
   2 + 2R units, and replicate r in [R0, R0 + R) of a study with entropy
   `e` takes its seeds from `SeedSequence(e).spawn(R0 + R)[r].spawn(2)`.
   Entropies (2026111201 at SNR 10, 2026111203 at SNR 1) and the unit ids
   `snr<s>__r{r:02d}` are unchanged.
2. Admitted pairs (R, R0): (64, 0), the record's, and (1024, 0). Any other
   pair exits 2. The pair (1024, 64), 1024 replicates disjoint from the
   record's, is not admitted (card choice OQ-G1 (a), the default).
3. Nesting. A probe found `spawn(1024)[r].spawn(2)` equal to
   `spawn(64)[r].spawn(2)` for both entropies and every r < 64 (spawn
   keys and state), and an independent re-check confirmed it, so the
   1024 replicates from r = 0 contain the 64 of the record, with the
   same streams.
4. D2 bound. The Sidak bound (m = 5 statistics, two-sided family level
   0.05, Student `t` with R - 1 degrees of freedom) comes from a constant
   table:

   | R | df | bound |
   | --- | --- | --- |
   | 64 | 63 | 2.648467 |
   | 1024 | 1023 | 2.573542 |

   The value at df 1023 is the card's (scipy 1.18.1, card addendum A.6).
5. Chunk records. `closed-loop-summary --chunk-records FILE...` takes the
   chunk records of a farmed run (`chunk-driver.json` or the gateway's
   `chunk-manifest.json`) in place of `--driver-record`; the two exclude
   each other. Each chunk i/N must appear once, with one commit, tree,
   probed kernel, and environment `h8` across the chunks, and their units
   must be disjoint with the plan as their union; otherwise the summary
   exits 2 (missing, repeated, and foreign chunks included).
6. Partial overlap. With `--overlap-chunk i/N`, `--overlap-runs` holds
   the units of chunk i/N only (for example chunk 0 of 32, which is
   under 40 s on owl). With `--chunk-records`, the N of
   `--overlap-chunk i/N` must equal their chunk count; otherwise the
   summary exits 2. Each unit's E1, E2, and E3 must agree within 1e-9
   relative (and `gp` and `d1`, when present), and the five D2 `t` are
   recomputed with the overlap's units substituted for the cluster's and
   must agree within 1e-6; every verdict must be identical. Without the
   option an overlap is judged as a whole run, as before.
7. `subset_r64`. At every (R, R0) other than (64, 0), `readings.json`
   gains a block `subset_r64` holding D3 and `d2_t` over the replicates
   r < 64 alone, the R = 64 record's replicates under item 3. It reads
   `unavailable` when those replicates are not all present.
8. `readings_scatter.json` (OQ-G4, an output of every summary). Per study
   and per n_max = 3, 4, 5, the median over replicates of the ratio of the
   sd (ddof 1) to the mean of V/alpha0 over the harmonics n = 1 to n_max,
   for E2 over every replicate and for E1 over the replicates whose E1
   is nonnegative at every n <= n_max (`n_used`, `n_dropped`). This is
   the supplementary computation of item 3 of "What the readings show
   and do not show". On the R = 64 record the card's check K3 reads
   0.089, 0.126, and 0.185 at SNR 10 and 0.235, 0.349, and 0.442 at
   SNR 1 (E2, n_max 3, 4, 5), and E1 drops 12, 33, and 45 replicates at
   SNR 1 (card execution record, 2026-11-27, RD2a implementation).
9. Defaults. With the defaults the outputs of the R = 64 record are
   unchanged: the card's check K1 found `summary.json` byte-equal and
   `readings.json` equal (sha256 prefix `8eb789f0`) between the base
   tree and the RD2a tree at the same paths, and K2 found the units of
   `--chunk 0/4` and `3/4` byte-equal to the record's (same card entry),
   on the record's kernel, Haswell (`OPENBLAS_CORETYPE=Haswell` on owl;
   on owl's native SkylakeX kernel the `result.npz` files differ, as
   they do between kernels in general).
   `summary/` gains `readings_scatter.json`, a file the R = 64 record
   does not hold.

Reproduce (a smoke at R = 1024 is never of record; `--cells N` as above):

```bash
.venv/bin/python scripts/msre_void_replication.py closed-loop --output-dir 00runs/void/<date>/<fresh-dir> --host-label TEXT --replicates 1024 --chunk i/32 [--procs P]
.venv/bin/python scripts/msre_void_replication.py closed-loop-summary --runs <units dir> --chunk-records <chunk-manifest.json>... --replicates 1024 --output-dir 00runs/void/<date>/<fresh-dir> [--overlap-runs <overlap dir> --overlap-driver-record <overlap chunk-manifest.json> --overlap-chunk 0/32]
```

#### R = 1024 run (phase RD2r)

The run of record is `00runs/void/2026-11-27/rd2-closed-loop-r1024/`
(`SHA256SUMS` sha256 `2ff449bd`). Its overlap, a repeat of chunk 0 on owl,
was compared under the rule fixed before the run: the gateway's overlap
comparison fails on any differing file that is not an array (criterion
N5). 65 of 65 unit manifests differ, only in the staging path of the
input configuration (`pins.closed_loop_config.actual_path`), and 65 of 65
`result.npz` files are equal, maximum relative difference 0.0. On
2026-11-28, after the overlap verdict and before any summary value was
read, the owner ruled "Accept, then fix driver"; declined: "Fix driver,
rerun". The gateway verdicts are kept as written
(`gather/gather-overlap.json` reads failed), and `judgement/judge.json`
reads N5 false as computed; the pass under the ruling is in
`judgement/owner-ruling-overlap.json`. The driver fix that keeps the path
out of new unit manifests is TASK-20261128-01 P2 (the `actual_path`
passage under "Reproduce" above).

### Post-results restatement of the RC re-summary check (V6)

This item concerns the changes of TASK-20261124-03 P3 to the RC summary
(the repeated-unit refusal and V-C9's unplanned-unit rule).

1. Original criterion: `summary` on `rc-model-M4096` with its driver
   record writes `summary.json` and `readings.json` equal to those of
   `rc-summary/`, `runs.directory` removed.
2. Result at the base tree, before any change: the summary fails V-C1 (13
   unit pins name the compare script `e7043470`, the tree has `d128636a`;
   see "Run of record and overlap" of level c). Hence the criterion could
   not hold for `summary.json`.
3. Owner decision, 2026-11-25: restate the criterion. Now: the summary
   and readings from the changed tree are byte-equal to those from the
   base tree (the same V-C1 failure), and the readings equal those of
   `rc-summary/`.
4. New result (card record of 2026-11-25): the changed tree's `summary.json`
   and `readings.json` are byte-equal to the base tree's, and the
   readings equal those of `rc-summary/`. `summary.json` differs from
   that of `rc-summary/` by the V-C1 failure and its consequences only
   (`overlap.passed`, `overlap.overlap_checks_passed`, `overlap.failures`,
   and the top-level `passed`), as before.

This is a post-results restatement, not the criterion fixed beforehand.

### Level c at the calibrated circulating fraction (S9; card TASK-20261027-03 P7a2)

The method is that of phase P7a2; the values are those of phase P7b. The
`ker` units of
`scripts/msre_feedback_residence.py` (235U; 0 and 5 MW; `r_T` 0, 0.5, 1; RC's
grid; M = 4096 and M/2; `docs/FEEDBACK.md`, section 17) carry the precursors
at the calibrated in-vessel residence while the void continuum keeps the salt
speed. RC's own functions are applied to an `_RC` built from these units, so
that R1, R2 (`V_M1(r_T)` at 19.696 psia, with RC's bracket word), R3, and R5
are those of RC at S9. The readings of the second reading follow:

1. `V_M1` at S9 times Q1c/19.696, with RC's word.
2. `m_S9(r_T) = V_A1/V_M1_S9(r_T)`, with `V_A1` read from the pressure-run
   record (pinned by sha256; model-free, never recomputed), at the same
   pressure, 19.696 psia.
3. Q5 at S9, by Q5's rule: the E2 Fig. 13 points flagged `ambiguous` or
   `excluded_v6`, and points without a model value, are left out (the
   mask is that of the S9 summary's readings, as in Q5), and `V_M1_S9 g1`
   labeled as the 8 MW ratio applied at 5 MW.

The summary reproduces RC's R1, R2, R3, and R5 bit for bit when applied to the
RC run itself (criterion CR-6). The readings are reported, not judged.

Readings of phase P7b (`p7-summary-M4096/summary.json` under
`00runs/feedback/2026-12-01/`, `readings.void_level_c`, sha256 `1eb71b1a`;
M = 4096; `V_M1` in vol %, for `r_T` = 0, 0.5, 1; reported, not judged, and
not a validation):

1. `V_M1` at 19.696 psia (R2) is 0.02240, 0.02055, and 0.01894 against
   0.01544, 0.01330, and 0.01174 at the baseline; the reports' bracket is
   [0.023, 0.045], and the word changes from "outside by a factor 1.49" to
   "outside by a factor 1.03".
2. `V_M1` at Q1c (24.177 psia) is 0.02750, 0.02522, and 0.02325, "inside the
   reports' bracket"; the factor against 19.696 psia is 1.2275.
3. `m_S9(r_T) = V_A1/V_M1_S9(r_T)` with `V_A1` = 0.03114 vol % from the
   pressure-run record (read, not recomputed) is 1.390, 1.516, and 1.644,
   against 2.016, 2.341, and 2.653 at the baseline.
4. Q5: `V_M1_S9 g1` is 0.02300, 0.02457, and 0.02577 vol %, the 8 MW ratio
   applied at 5 MW.
5. R3: the curve nodes of Fig. 3a consistent at 13, 9, and 7 of 19, the
   symbols at 4 of 22 for `r_T` = 0 and 1 of 22 at 0.5 and 1.
6. R5: `Kbar2` = 39949 at the three `r_T`; the one-sided rms words read
   "outside by a factor 1.45" at alpha 1.17e-6 per vol %^2 and 2.79 at 4.34e-6
   (two-sided 2.05 and 3.95), at every `r_T`.

The importance-weighted circulating fraction that S9 calibrates and the
other readings are in [FEEDBACK.md](FEEDBACK.md), section 17.8.

### Level c at the geometry-based importance (S10; card TASK-20261201-01 R4a3)

The method is that of phase R4a3; the values are those of phase R4a4. The
`ker` units of `scripts/msre_feedback_geometry.py`
(235U; 0 and 5 MW; `r_T` 0, 0.5, 1; RC's grid; the meshes of the ladder and
the variants at the mesh of record; `docs/FEEDBACK.md`, section 18) carry
the precursors and the delayed neutrons of the axial surrogate state of deck
c2 (the CASMO-2 plane set, zero-flux faces), with the rod input of the
model an absorption mode in the thermal group over the lattice window of
slices 45 to 130 (W = 170.65625 cm), and with K_rho = power/rho_A.

Two choices fix the void side, as in S9:

1. The void continuum of `rc_gp` takes the salt speed of the heat side,
   W/8.46 cm/s, never the precursor speed (170.027/9.4 cm/s in S10, the
   speed of E1's map in S10-F).
2. RC's own functions are applied to an `_RC` built from these units at the
   mesh of record, so that R1, R2 (`V_M1(r_T)` at 19.696 psia, with RC's
   bracket word), R3 (Fig. 3a ratios above 0.007 cps, consistent counts), and
   R5 are those of RC at S10.

The readings that follow, reported and not judged: `V_M1` times
Q1c/19.696 with RC's word; `m_S10(r_T) = V_A1/V_M1,S10(r_T)`, with `V_A1`
read from the pressure-run record (pinned by sha256, model-free, never
recomputed); and the rule of outcome B of paper B (`sec:modulus`,
x <= m_min) read again with `m_S10`. The summary reproduces RC's R1, R2, R3,
and R5 bit for bit when applied to the RC run itself (CR-G8 of
`docs/FEEDBACK.md`, section 18.6, item 5), on the kernel of RC's record.

Readings of phase R4a4 (`00runs/feedback/2026-12-02/r4a-summary/summary.json`,
`readings.void_level_c`, sha256 `ce62b41f`; mesh of record M = 32 cells per
slice; `V_M1` in vol %, for `r_T` = 0, 0.5, 1; reported, not judged, and not
a validation). Every number is for deck c2 and the one-salt-speed
approximation (6m); the void continuum takes the salt speed
20.172 cm/s (W/8.46 cm/s with W = 170.65625 cm).

1. `V_M1` at 19.696 psia (R2) is 0.02202, 0.02021, and 0.01865 at S10 against
   0.01544, 0.01330, and 0.01174 at the baseline; the reports' bracket is
   [0.023, 0.045], and the word changes from "outside by a factor 1.49" to
   "outside by a factor 1.04" (S10-F: 0.02005, 0.01820, 0.01665, "outside by
   a factor 1.15"; S10-N: 0.02165, 0.01984, 0.01828, "outside by a factor
   1.06"). The S9 words were "outside by a factor 1.03" (section "Level c at
   the calibrated circulating fraction").
2. `V_M1` at Q1c (24.177 psia) is 0.02703, 0.02481, and 0.02289 at S10,
   "partly inside" the reports' bracket; the factor against 19.696 psia is
   1.2275 (S10-F: 0.02461, 0.02234, 0.02044; S10-N: 0.02658, 0.02435,
   0.02244; both "partly inside").
3. `m_S10(r_T) = V_A1/V_M1,S10(r_T)` with `V_A1` = 0.03114 vol % from the
   pressure-run record (read, not recomputed) is 1.414, 1.541, and 1.670,
   against 2.016, 2.341, and 2.653 at the baseline and 1.390, 1.516, and
   1.644 at S9 (S10-F: 1.553, 1.711, 1.870; S10-N: 1.438, 1.570, 1.703). The
   rule of outcome B of paper B (`x <= m_min`) has `m_min` = 1.414 at S10
   (baseline 2.016); the file holds no `x` for S10 (null), against 1.2133 at
   the baseline, so the rule is not evaluated.
4. R3: the curve nodes of Fig. 3a consistent at 12, 9, and 6 of 19 (S10-F: 5,
   3, 3; S10-N: 12, 7, 6), the symbols at 4 of 22 for `r_T` = 0, 1 of 22 at
   0.5, and 2 of 22 at 1 (S10-F: 1, 1, 1; S10-N: 4, 1, 1).
5. R5: `Kbar2` = 39668, 39673, and 39678 at S10 (S10-F: 42636 to 42647; S10-N:
   39708 to 39718); the one-sided rms words read "outside by a factor 1.46"
   at alpha 1.17e-6 per vol %^2 and 2.8 at 4.34e-6 (two-sided 2.06 and
   3.96), at every `r_T`.
6. V-C7, the feedback share in the band (switch at 5e-2), is `x` = 3.20e-3
   at S10 (0.469 cps, `r_T` = 1), so the band readings use 5 MW; no
   frequency is unavailable.

The importance-weighted circulating fraction and the other readings of S10
are in [FEEDBACK.md](FEEDBACK.md), section 18.7.

## Cross-references

- SPACE_TIME_NOISE.md, sections 9.5 and 15-18: the rank-1 CSD rule and
  the `synthesize_modes` route `continuum_records` rides unchanged.
- SPACE_TIME_NOISE.md, sections 9.7 and 9.9: the propagated-system
  checks that `slab_continuum_transfers` reads the flags of.
- VERIFICATION.md: the check rung for this card.
- Standing localized sources (P2a): `noise_sim.window`,
  `noise_sim.gaussian`, `spectra.lowpass_csd`, and
  `synthesis.synthesize_csd` (`factor`); SPACE_TIME_NOISE.md, 15.5 for
  the factor rule.
- Salt-carried plume (P2b): `noise_field.element_kernel`,
  `noise_field.propagating` (PL2), `feedback.kernel` and
  `feedback.THERMAL_EPS` (PL3, PL4), `feedback.thermal_omega_res`; the
  rung is VERIFICATION.md, rung 55.
- MSRE void replication, levels c and d: the rungs are VERIFICATION.md,
  rungs 56 and 59.
- Synthetic bubble stream (P1s): `synthesis.poisson_void_train` (B4),
  `noise_field.propagating` (B5, B6), `synthesis.welch_csd` and
  `expected_welch` (B9); the rung is VERIFICATION.md, rung 75.
- Closed-loop form of M-C1 in the feedback kernel (TASK-20261211-02 DV3,
  library): void law, `VoidChannels`, `PressureMode`; `docs/FEEDBACK.md`,
  section 20.3.

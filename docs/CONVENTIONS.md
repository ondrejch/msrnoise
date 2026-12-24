# Common conventions for shared UT/Mines work

Status: proposed from the v0.1.1 code (2026-10-01); group order corrected
to match the code on 2026-10-02; boundary, delayed-fraction and forcing
sections updated to the code on 2026-10-02 (commit `7a958b6`; `leakage()`
gamma defaults at `ca089e6`; solver-level robin gamma at `d8e23da`);
material, region, input-shape, case-loading and case-gate rules added from
the code at `05b9d3d` (2026-10-03); the neutron-source layout and the
1-group criticality scan updated to the code at `df52d9d` (2026-10-03);
the TFM-C comparison, Monte Carlo uncertainty and gate rules added from
the code at `498b3c6` (2026-10-03); the multigroup prompt fission spectrum
added from the code at `88fa9bf` (version 0.3.0, 2026-10-04); the
stored noise-output spectral convention added from the code at `75d63c6`
(2026-10-05) and `7c12f0b` (2026-10-06). WP0
gate item — both institutions must sign off before case files exchange;
that sign-off is still pending (table below). Where a choice is "fixed by
code", changing it requires a versioned schema and migration note.

## State layout and units

- State ordering for all shared files: `phi[group, cell]`, `C[family, cell]`,
  plus explicit group boundaries and family order. Array shape alone is not
  metadata; every shared file carries these indices.
- Groups are indexed 0..G-1 in **decreasing**-energy order: index 0 is the
  highest-energy (fastest) group and group g+1 lies below group g; prose
  "group g" means the 0-based index g. This is fixed by code: the 2-group
  material `configs/materials/msr_2g_flowing.yaml` (`v` decreasing with
  index, dominant downscatter 0 -> 1), the case workflow's forcing and
  reported transfer function on group 0 (`src/msrnoise/workflows/run_case.py`;
  its gate covers every group, see Numerical reporting), and
  the `mpact.noise_kernel` fast-group default `response_group=0`. It matches
  openmc.mgxs group numbering (1-based there, group 1 = highest energy =
  index 0 here); OpenMC `EnergyFilter` bins ascend and must be reversed on
  export. (Corrected 2026-10-02 from an earlier "increasing-energy"
  statement that contradicted the code; single-group cases are unaffected.
  msrnoise material files do not yet carry group boundaries, so the order is
  implicit there.)
- Units: cm, s, flux in neutrons/(cm^2 s), concentration in precursors/cm^3,
  cross sections in 1/cm, macroscopic coefficients in 1/cm, volumes in cm^3.
  Neutron speed `v` and salt velocity `u` are distinct quantities and never
  share a field.
- Scattering storage is `scatter[to_group, from_group]`; self-scattering is
  excluded from the removal term.
  The per-cell form of the FV block builders (`flowing.coupled_block_arrays`,
  `solve_coupled_arrays`, since `5c61027`) is `scatter[to, from, cell]`,
  shape `(G, G, n)`, each cell's matrix in that orientation. A cell-first
  `(n, G, G)` array raises `ValueError`; when `G == n` the layout cannot be
  checked and `(G, G, n)` is assumed.
- The diffusion-surrogate artifact (`msrnoise.surrogate`,
  `DIFFUSION_SURROGATE.md`) follows both rules above: `group_edges_ev`
  strictly decreasing (group 0 the highest energy; increasing edges are
  refused) and `scatter[r, g_to, g_from]` per region.

## Materials, regions and input shapes (flowing solvers, `mpact`)

Fixed by code at `05b9d3d` (2026-10-03); the source layout and the
1-group root medium at `df52d9d` (2026-10-03).

- Coefficient signs: `D` and `v` finite and positive; `sigma_a` and
  `nu_sigma_f` finite and nonnegative, per region and group
  (`flowing._group_arrays`), per cell in `flowing.coupled_block_arrays` and
  `mpact.BasisState`. A non-fissile reflector has `nu_sigma_f = 0` (no
  fission and no precursor source there); a pure scatterer has
  `sigma_a = 0`. Until `05b9d3d` the medium-dict path and `BasisState`
  required both to be positive (the per-cell arrays path did not check
  them).
- Interface diffusion coefficient: `flowing.leakage` takes the harmonic
  face `D` over the centre distance. Where cells of unequal width meet
  across a `D` jump this is first order: the finite-volume `k` converged at
  order 1.2 to 1.5 on a manufactured two-region slab with unequal cells
  (measured, not derived; `00runs/tmp/TASK-20261015-01/
  P4b/test-author/1/PROGRESS.md`, line 16). Equal cells at a jump keep
  second order.
- A medium with `nu_sigma_f = 0` in every region and group has no critical
  fundamental mode: `critical_sigma_a`, `static_reference_cell_averages` and
  `harmonic_reference_cell_averages` raise `ValueError`
  (`flowing._require_fission`), and `mpact.BasisState` rejects a basis
  without fission. Source-driven solves (`solve_coupled*`,
  `steady_source_cell_averages`) still accept it.
- Root medium: with `regions`, the criticality scale multiplies every
  region's `sigma_a` and is read off the root medium's (the `medium`
  argument); returned `sigma_a` values refer to the root medium. A group
  that absorbs (`sigma_a > 0`) in any region must therefore absorb in the
  root medium, else `ValueError`: pass the fuel as the root medium
  (`flowing._absorbing_groups`). A group with `sigma_a = 0` in every region
  stays at zero under any scale, and a supplied `sigma_a` must be 0 there
  (`flowing._sigma_scale`). Some group must absorb somewhere. A 1-group
  root medium must absorb but need not be fissile. The 1-group scan first
  tries the grid over the root medium's `sigma_a` in `[0.4, 1]*nu_sigma_f`
  (fissile root medium only) and keeps its root when that root's state is
  determined and certified positive (the flux exceeds the state's own
  estimated error times its maximum at every probe point, since
  `d0f0f8e`); otherwise it searches the common scale between
  (1 - beta_T)*min and max of `nu_sigma_f/sigma_a` over the regions with
  `sigma_a > 0` (beta_T the total delayed fraction; see
  `docs/VERIFICATION.md`, 1-group criticality scan). A fissile region with
  `sigma_a = 0` leaves that search without an upper bound and raises
  `ValueError` when the search is needed. Until `df52d9d` the 1-group scan
  searched only the root medium's grid and required `nu_sigma_f > 0`
  there.
- YAML: the material schema (`src/msrnoise/schemas/material_set.schema.json`)
  still requires `D`, `v`, `sigma_a` and `nu_sigma_f` > 0 and YAML cases
  have no regions, so zero coefficients are reachable only through the
  Python API.
- One salt speed: every region must have the root medium's `u`, else
  `ValueError` (`flowing._region_tables`, used by the expm references, the
  scan and `shooting`). The expm state carries `C` continuously across
  region interfaces, whereas the conservative condition at a speed jump is
  continuity of `u*C`, and the FV block takes one scalar `u`. Per-region
  `u` waits for a `u*C` interface condition and a per-cell FV `u`. Until
  `05b9d3d` differing speeds were accepted without an error.
- Input shapes, coefficients (per-cell arrays API: `D`, `v`, `sigma_a`,
  `nu_sigma_f`; `flowing._per_cell`): a scalar applies to every group and
  cell; a 1-D array of length `n_cells` is per cell (the same value in
  every group) and one of length `G` (`G != n_cells`) per group; values
  per group and cell are a 2-D `(G, n_cells)` array. When
  `G == n_cells >= 2` a 1-D array of that length reads both ways and
  raises `ValueError` ("ambiguous"; `flowing._ambiguous`): pass `(G, n)` or
  a scalar. Without a stated group count,
  `coupled_block_arrays` / `solve_coupled_arrays` read `G` from `D`: the
  rows of a 2-D `D`, 1 for a scalar or a 1-D `D` of length `n_cells` (per
  cell), else its length; a 1-D `D` of length `n_cells >= 2` beside an n x n
  scatter, a length-`n` precursor `beta`/`chi` or (since `88fa9bf`) a
  `chi_prompt` for `n_cells` groups (1-D of length `n`, or 2-D with `n`
  rows) raises instead (`flowing._group_count`). Both functions take
  `groups=G`; `coupled_block` (medium dict) and `mpact.noise_kernel` pass
  it. Until `05b9d3d` a length-`n` coefficient was taken per cell and a
  length-`G` source per group when `G == n_cells`, without an error.
- Input shapes, neutron source `source_n`: one rule for the FV solves
  (`solve_coupled`, `solve_coupled_arrays`), the expm reference
  (`steady_source_cell_averages`) and the multiple-shooting reference
  (`shooting.harmonic_source_cell_averages`), all through
  `flowing._source_layout` (since `df52d9d`). Accepted:
  - a scalar or any one-element array: the same value in every group and
    cell;
  - a 1-D array of length `G` (`G != n_cells`): one value per group,
    uniform over the cells;
  - a 1-D array of length `n_cells`: one value per cell, for 1 group only;
  - a 2-D `(G, n_cells)` array: row g is group g's per-cell source.

  Everything else raises `ValueError`, and the message names the fix: a
  1-D array of length `G == n_cells >= 2` (ambiguous); a 1-D length-`n`
  array with `G >= 2`, which does not say which group it drives (unlike a
  coefficient it is not spread over the groups: pass `(G, n)`); a
  transposed `(n_cells, G)` array, a 1-group `(n_cells, 1)` column
  included; a flat array of length `n_cells*G`; any other 2-D shape; and
  3-D input. Until `df52d9d` the solvers disagreed: a 1-D length-`n`
  source with `G >= 2` raised in the FV solves but drove every group in
  the expm and shooting references; the FV solves read 2-D and 3-D arrays
  by their size alone, so a transposed `(n, G)` array was misread without
  an error and a flat length-`n*G` array was taken as `(G, n)` flattened
  (the references rejected both); and the references rejected one-element
  2-D and 3-D arrays (with `G = 2`, `n_cells = 1` even a scalar failed
  there with an `IndexError`). Valid layouts give bitwise the same results
  as before.

  At `G == n_cells >= 2` a square `(n, n)` array is read as `(G, n)`:
  row g is group g's source. The two layouts have the same shape there, so
  a transposed `(n_cells, G)` array cannot be refused and is read as
  `(G, n)`; build the array as `(G, n)` (`flowing._source_layout`).
  The precursor source `source_c` is checked by one rule in the FV solves,
  `uzero.solve_coupled` included, and in `steady_source_cell_averages`
  (`_precursor_source_entries`): exactly one entry per family, each a scalar
  or of length `n_cells`, else `ValueError`. A 1-D array of length
  `n_cells = C` is read as one scalar per family.

## Fission spectrum (multigroup prompt fission)

Fixed by code at `88fa9bf` (version 0.3.0, 2026-10-04; card
TASK-20261004-01). Before 0.3.0 multigroup prompt fission was in-group:
the prompt neutrons of fission in group g were born in group g.

- Equations (exp(+i omega t), s = i omega; `beta_h = sum_i beta_ih`, the
  delayed fraction of fission in group h; `S[g, h] = scatter[g, h]`;
  `out_g` the out-scatter of group g, the column sum of `scatter` minus
  its diagonal):
  - neutron row g:
    `(s/v_g + sigma_a,g + out_g) phi_g - sum_{h != g} S[g, h] phi_h -
    chi_p,g sum_h (1 - beta_h) nu_sigma_f,h phi_h -
    sum_i chi_ig lambda_i C_i - div(D_g grad phi_g) = q_g`;
  - precursor row i (unchanged):
    `(lambda_i + s) C_i + u dC_i/dx = sum_h beta_ih nu_sigma_f,h phi_h`;
  - steady state: the same equations at omega = 0, so prompt plus delayed
    emission is full fission;
  - production normalization (unchanged):
    `sum_g integral nu_sigma_f,g phi_g dx = 1` for a unit transverse area
    (`flowing._production_integral`); it involves no spectrum.

  The prompt production matrix is `F_p[g, h] = chi_p,g (1 - beta_h)
  nu_sigma_f,h`: the form of `docs/REVIEW.md` 4.1 with the delayed fraction
  taken per fissioning group h. Delayed neutrons of family i are born with
  that family's spectrum `chi` (`precursors[i].chi`, `chi_ig` above).
- One formula everywhere multigroup fission appears: the FV neutron block
  (`flowing._neutron_block`, used by `coupled_block*`, `solve_coupled*`
  and `eliminated_neutron_operator`), the expm system matrix
  (`flowing._a_matrix`, used by the expm references, both criticality
  scans, the positivity test and the multiple-shooting checks), the
  shooting reference (`shooting._shoot_matrix`; with its `J = -D phi'` the
  coupling enters with the opposite sign), `mpact.noise_kernel` (through
  `coupled_block_arrays`) and the forcing generators
  (`perturbations.fission_forcing`, `fission_source`).
- `chi_prompt` is a material property, `medium.chi_prompt`: one value per
  group, finite, >= 0, summing to 1 within 1e-12 (`|sum - 1| <= 1e-12`,
  the rule of the delayed `chi`; `flowing._chi_prompt_spectrum`,
  `config.validate`).
  - Required for G >= 2, in YAML and in the Python API. A missing or
    invalid spectrum is a `ConfigError` in YAML (the case CLI exits 2) and
    a `ValueError` in Python; the message names the fix. There is no
    default spectrum.
  - Optional for G = 1. When given it must be exactly `[1.0]`. With one
    group the arithmetic is the former in-group one bit for bit.
  - Per-cell arrays APIs (`coupled_block_arrays`, `solve_coupled_arrays`,
    `mpact.BasisState`, `perturbations.fission_forcing` and
    `fission_source`): `chi_prompt=` of shape `(G,)`, the same spectrum in
    every cell, or `(G, n_cells)`, each cell's column a spectrum
    (`flowing._chi_prompt_cells`). A 1-D `chi_prompt` is always one value
    per group, so the `G == n_cells` ambiguity rule of the coefficients
    does not apply to it (see Input shapes above for its role in reading
    the group count).
  - Regions: each region medium carries its own `chi_prompt`, a
    non-fissile one included. The rule is the same in every region; there
    is no per-region default.
  - `coupled_block`, `solve_coupled`, `eliminated_neutron_operator`, the
    expm references, the scans and the shooting reference read it from the
    medium dict.
- No in-group legacy mode. The in-group model is reproducible only from a
  commit before 0.3.0 (e.g. `4dcec36`). TASK-20261004-01 P2 records the
  old and new numbers of the 2-group verification record.
- `mpact` basis files are `format_version` 2, which adds `chi_prompt`,
  stored as `(G, n_cells)` (`/medium/chi_prompt` in HDF5, key `chi_prompt`
  in `.npz`; `mpact.FORMAT_VERSION`). A version-1 file reads as
  `chi_prompt = [1.0]` for one group and is refused (`ValueError`) for
  G >= 2, since its producer assumed in-group prompt fission. A file
  without `format_version`, a version-2 file without `chi_prompt` and any
  other version are refused too.
- The shipped 2-group material `configs/materials/msr_2g_flowing.yaml`
  sets `chi_prompt: [1.0, 0.0]` and the delayed `chi: [1.0, 0.0]`: every
  fission neutron is born fast, as in standard two-group theory.

## Boundary conditions (1-D slab, per group)

- The flowing solvers (`flowing` FV and expm) carry the state current
  `J = +D*phi'`, the negative of the physical net current `-D*phi'`, so
  leakage out of either face reads `J(0) > 0` and `J(L) < 0`. The shooting
  reference uses `J = -D*phi'`; the two sign conventions are intentional and
  agree on the flux.
- Reflecting: `J(0) = J(L) = 0`.
- Vacuum (toy linear-extrapolation rule): `J(0) = +g*phi(0)`,
  `J(L) = -g*phi(L)` with `g = 1/0.7105` for every D (dimensionless,
  independent of D), i.e. the flux extrapolates to zero a distance
  `d = 0.7105*D` outside each face (`g = D/d`). 0.7105*D is a toy distance,
  not the Milne value `0.7104*lambda_tr = 2.131*D`.
- Robin: the same form with a user-supplied `g` per face (extrapolation
  distance `D/g`).
- `flowing.leakage` gamma arguments: `gamma_left`/`gamma_right=None`
  (default) means `g = 1/0.7105` on a vacuum face and is a `ValueError` on a
  robin face (a robin `g` has no default); an explicit value is used as given
  on a vacuum or robin face and ignored on a reflecting face. Until
  `ca089e6` (2026-10-02) the default was `0.0`, so a direct
  `leakage(..., 'vacuum')` call without gamma built a reflecting face.
- Solver-level gamma arguments (`coupled_block`, `coupled_block_arrays`,
  `solve_coupled`, `solve_coupled_arrays`): these functions resolve `g`
  per group before calling `leakage`. A reflecting face is `g = 0` and a
  vacuum face `g = 1/0.7105` for every D; their `gamma_left`/`gamma_right`
  are ignored on both. A robin face requires them (a scalar or one value
  per group, finite and nonnegative): they default to `None`, and `None` on
  a robin face raises `ValueError`, as in `leakage()`. Until `d8e23da`
  (2026-10-02) the solver-level default was `0.0`, so a robin face without
  gamma silently built a reflecting face. Results with a vacuum or
  reflecting face, or a robin face with an explicit gamma, are unchanged.
- Vacuum and Robin are implemented on the FV side only (first order: the
  boundary cell's flux stands in for the face value); the expm and shooting
  references implement reflecting and zero-flux faces only (since
  `437824a`; reflecting-only before). A YAML geometry selects
  `bc: reflecting` or, for a flowing case, `bc: zero_flux`, for both
  faces; all four shipped cases are reflecting.
- Corrected 2026-10-02: the FV vacuum coefficient was `1/(0.7105*D)` at the
  edge cell, an extrapolation distance of `0.7105*D**2`. The two definitions
  coincide at D = 1, so results at D = 1 are unchanged.

### Zero-flux faces (`zero_flux`, since `437824a`)

- Meaning: `phi_g = 0` on the face for every group. The face is the
  extrapolated boundary of a bare slab, as in the literature benchmarks
  (card TASK-20261003-01, P2). Selected per face by `left` / `right`
  (default `reflecting` everywhere).
- FV: the half-cell current `J(0) = +2*D_0*phi_0/dx_0`,
  `J(L) = -2*D_n*phi_n/dx_n`, with the boundary cell's D and width
  (`flowing.leakage`: `diag -= 2*D_b/dx_b**2`); gamma is ignored on such a
  face. It is second order where `phi''` vanishes with `phi` at the face
  (a source-free boundary cell).
- expm, both criticality scans and shooting: the rows `phi_g(0) = 0`,
  `phi_g(L) = 0` replace `J_g(0) = 0`, `J_g(L) = 0` on that face, in the
  single-shooting boundary system and in every multiple-shooting
  duplicate. These solvers accept only `reflecting` and `zero_flux`
  (`ValueError` otherwise). The precursor loop rows are unchanged.
- Positivity of a fundamental on a zero-flux face: the flux probe at the
  face (1e-12 cm inside) is not judged, since its sign is roundoff; the
  interior probes are judged, and the outward slope must be positive in
  every group (`J_g(0) > 0` on a left face, `J_g(L) < 0` on a right one).
  The 1-group scan applies its error margin to the slopes as to the flux
  and walks down to `sigma_a = 0` when a face leaks. The determinacy
  checks are unchanged.
- Cases: geometry `bc: zero_flux` sets both faces of a flowing case; a
  stagnant case with it is a `ConfigError` (Case loading rules, below).
  Details: `docs/BENCHMARKS.md`, section 10.

## Green's-function normalizations

msrnoise returns literature Green's functions in two normalizations,
selected by a keyword-only `form` with no default (`msrnoise.literature`,
since `93474da`; `flowing.green_function` and `flowing.fv_green_function`,
since `437824a`): `'D'`, where `L G = I delta` with every row written as
production minus loss, so `G_D` is minus the msrnoise response to a unit
point source density; and `'grad2'`, where each neutron row is divided by
its `D`, so a neutron-source column `j` is `G_D` times `D_j` at `x0` (one
group: `G_grad2 = D*G_D`) and a precursor-source column is unchanged.
An FV one-cell box source of density `1/dx` is the finite-volume point
source: it converges to the point-source Green's function at the box-cell
center, not to the box-averaged one. The forms, their literature sources
and the comparison rule are in `docs/BENCHMARKS.md`, sections 3 and 10.

## Static fuel (u = 0)

`msrnoise.uzero` solves the slab at u = 0 (TASK-20261012-01 P4). The
flowing finite-volume block is regular as u -> 0 (its upwind term is
u/dx), and `flowing.coupled_block` refuses u = 0 itself by a guard, for
every group count; the expm and multiple-shooting references carry
dC/dx ~ 1/u and are singular at u = 0. Precursors are algebraic,

    (lambda_i + i omega) C_i - sum_h beta_ih nu_sigma_f,h phi_h = source_c,i,

and the delayed fission that remains after eliminating them is born with
each family's delayed spectrum chi_i, weighted by
lambda_i / (lambda_i + i omega). The point-source jump is
[J_group] = -strength, with J = +D phi'. There is no loop, and
`medium['u']` is exactly 0. The reference takes reflecting and zero_flux
faces only; the finite-volume block still takes vacuum and robin.
`green_function` uses the same `form` keyword as the section above, with
no default: form D is minus the response, and form grad2 multiplies that
column, flux and precursors, by D of the source group. A precursor-row
source is refused. The comparison on the ten IET systems is in
`docs/BENCHMARKS.md`, section 24.10.

## Harmonic and spectral conventions

- Real signal = Re{complex amplitude * exp(+i omega t)}. Then s = i*omega and
  a positive delay contributes exp(-s*tau).
- Angular frequency is rad/s; sampled-data frequency is Hz; conversion
  omega = 2*pi*f must be explicit at every domain boundary.
- CSD matrix convention: `S_ij = E[Y_i * conj(Y_j)]`, one density normalization
  declared per file. SciPy `signal.csd(x, y)` estimates conj(X)*Y, so a matrix
  assembled as `csd(channel_i, channel_j)` must be transposed/conjugated to
  match this convention. For a delayed signal y(t) = x(t-tau), the cross phase
  is +omega*tau under this convention (SciPy's own cross phase is -omega*tau).
  The Welch estimator of `msrnoise.synthesis` (`welch_csd`, TASK-20261012-03
  P3) follows it bitwise: `S_hat[:, i, j]` is `conj(csd(x_i, x_j))`, with
  the Hann window, `nperseg = M`, half overlap, and no detrending. Its
  records satisfy `S_de = S exp(+i omega tau)`: channel e lags d by tau, and
  the circular cross-correlation peaks at lag +tau fs. The record variance is
  the band sum `sum Re S df` (`docs/SPACE_TIME_NOISE.md`, section 15).
- PSD per rad/s and PSD per Hz differ by 2*pi: `S_w(w) = S_f(w/2pi)/(2*pi)`.
  Every spectral file records its frequency unit.
- Stored noise-output spectra (`msrnoise.spectra`, `msrnoise.noise_sim`;
  card TASK-20261003-02, owner decision 2026-10-04; since `75d63c6`, with
  the round-1 fixes of `7c12f0b`; details in `docs/NOISE_OUTPUT.md`):
  - every stored density is **one-sided, per Hz**: `variance =
    integral_0^inf S(f) df`, with `S_ij = E[Y_i * conj(Y_j)]` as above. The
    frequency axis is stored twice, `f_hz` and `omega_rad_s = 2*pi*f_hz`,
    and kernels are evaluated at `omega_rad_s > 0` (omega <= 0 is
    rejected);
  - an input density says its convention (`per='Hz' | 'rad/s'`,
    `sides='one' | 'two'`) and is converted on input
    (`spectra.to_one_sided_per_hz`): per rad/s `S_f(f) = 2*pi*S_w(2*pi*f)`;
    two-sided (a real process) `2*S(f)` for `f > 0`; both `4*pi`;
  - the kernel orientation is `K[f, detector, mode]` (as TFM-C and
    `propagate_csd`), per unit mode amplitude, and `S_y = K S_q K^H + S_e`.
    Coherence is `|S_ij|^2 / (S_ii S_jj)` (NaN where `S_ii <= 0` or `S_jj <= 0`), and
    phase is `arg S_ij` in `[-pi, pi]` (`numpy.angle`; detector 2 a delay
    `t2 - t1` behind detector 1: `+omega*(t2 - t1)`);
  - mode amplitudes are relative (`delta X / X`) by default; absolute ones
    carry an explicit unit (`1/cm`, `n/(cm^3 s)`). Detector normalization
    is `absolute` (per unit production, not watts) or `own`
    (`delta y / y0`), and electronics are applied only when given, after
    the normalization (as TFM-C);
  - values below the case's verified band are flagged, never removed. The
    critical kernel's `1/omega` pole gives white forcing no stationary
    variance. So the band-variance helper (`spectra.band_variance`), when
    given the verified band's lower edge (`verified_min_hz`), refuses a band
    that reaches below it unless asked to flag it. Without that argument it
    checks nothing and reports `below_verified_band = None` (unchecked;
    since `7c12f0b`);
  - an advected mode (a pattern `exp(-i omega x/u)` carried by the salt) is
    verified only up to `omega_res = sqrt(2*lambda*u*eps/dx)`
    (`eps = 2e-2`, `lambda` the smallest decay constant, `dx` the largest
    cell width). Above it the kernel flags the mode per frequency
    (`advected_above_omega_res`) and records the bound
    (`advected_omega_res`; since `7c12f0b`);
  - the `run_noise` command line (card phase P2, since `66bfa74`) follows
    these conventions: its `spectra.npz` and `manifest.json` store the
    densities one-sided per Hz with both frequency axes, and the manifest
    states the conventions in words and as fields. A case YAML declares the
    convention of every input density (`unit: {per, sides}`), and its
    `output_convention` must be `{per: Hz, sides: one}`
    (`docs/NOISE_OUTPUT.md`, sections 14 and 16).

## Case type: every case file declares one of

- `derivative` — infinitesimal unit sensitivity (the only type implemented
  in v0.1.1; the seed case is this type);
- `finite_transient` — finite-amplitude forced transient; requires a
  linearity-envelope statement (compare epsilon and epsilon/2);
- `stochastic` — a defined random process with declared source statistics.
  A response library plus a PSD is not a stochastic case by itself.

## Case loading rules

`config.load_case` enforces, beyond the JSON Schemas, with `ConfigError`
(the case CLI exits 2):

- A stagnant case (no `flowing:` section) needs material `u = 0`, `groups: 1`,
  scalar medium `D`, `v`, `sigma_a`, `nu_sigma_f` and a scalar `beta` in every
  precursor family: the stagnant path (operators, noise sweep, analytical
  gate) is 1-group. The material schema admits multigroup lists, which that
  path would fail on at run time (`config._require_stagnant_one_group`,
  since `05b9d3d`). It also needs geometry `bc: reflecting`: the stagnant
  path is reflecting-only, and `zero_flux` exists in the flowing solvers
  only (since `437824a`).
- A flowing case (`flowing:` section) needs material `u > 0` and an explicit
  `verification:` block (`rtol`, `max_backward_error`). The default that
  applies when the block is absent (`rtol 1e-8`, `max_backward_error 1e-12`)
  is meant for the stagnant closed-form gate and cannot be met by the
  first-order FV vs expm comparison (5.3e-3 to 9.4e-3 on the shipped flowing
  cases at 0.3.0; 4.6e-3 to 9.4e-3 with the pre-0.3.0 2-G medium). The four
  shipped cases set the block explicitly. Since `05b9d3d`.

- YAML numbers are decimal. `load_yaml` (the `_UniqueLoader` only; plain
  `yaml.safe_load` is unchanged) refuses with `ConfigError` (exit 2),
  naming the text, the line, and the file, every plain scalar that YAML
  1.1 reads as an integer other than `[-+]?(0|[1-9][0-9]*)` (octal `010`,
  hexadecimal `0x1A`, binary `0b101`, base 60 `1:30`, underscore
  `1_000`) and every float containing `:` or `_` (`1_000.5`, `1:30.5`).
  An explicit `!!int 010` and an explicit `!!float "1:30"` are refused
  too. Quote a string that looks like
  one (`"010"`). Decimal floats, signed exponents, quoted scalars, and
  `.inf`/`.nan` load as before; 82 shipped YAML files load to the same
  objects as at `e18fa12` (checked at `715b628`).
  Write exponents signed: `1.0e3` is a string.

- YAML merge keys (`<<:`) are not supported as a feature: `load_yaml`
  (the `_UniqueLoader` only; plain `yaml.safe_load` is unchanged)
  flattens a merge into ordinary keys, so a merge that repeats a key
  already present — in the mapping itself or in the merged value — is
  refused as the ordinary duplicate it becomes, with the file and the
  line of the second key in the message, `duplicate YAML key: <key> at
  <file>:<line>` (a loader built without the file path reports
  `line <n>` only); a merge that repeats no key passes through silently.
  "Second" is the order of the keys in the flattened mapping, not file
  order: the line is that of the key that comes second there: an
  explicit key of the mapping when it repeats a merged one (before or
  after the `<<:`), else the earlier merge item's key, which PyYAML
  lists second (for `<<: [*m, *n]` with a shared key the line is the
  earlier anchor's, e.g. 1), never the `<<` line.
  The file and line are named since `5b310a5e`; the duplicate-key
  refusal itself since `feb51949`.

## Delayed-neutron and normalization conventions

- `beta` values are **material** delayed fractions. They are not
  automatically adjoint-weighted effective fractions; a file claiming
  effective kinetics parameters must say so and carry the weighting record.
- `beta` is a scalar (applied to every group) or one value per group for
  each family. The physical limit is per group: `sum_i beta_ig < 1` for
  every group g, checked by `operators.check_precursors` and material-set
  validation (`config.validate`); it is not summed over groups. Thus
  `beta: [6.4e-3, 6.4e-3]` (`configs/materials/msr_2g_flowing.yaml`) is a
  0.64% delayed fraction in each group, not 1.28%. (Corrected 2026-10-02;
  the earlier check summed over families and groups.)
- Reference-state normalization is the integrated nu-fission source,
  `integral(nu*Sigma_f * phi dx) = 1` for a unit transverse area. It is not
  thermal power. Watts require energy-deposition coefficients kappa*Sigma_f
  and geometry volumes; none are present in the toy material.
- A k-eigenvalue rescaling may scale prompt production and precursor birth
  together for normalization; physical operating points must be identified
  separately and never implied by fission rescaling.

## Forcing interface

- Target (WP4): one common forcing interface returns (neutron source,
  precursor source, return-boundary source) in physical units. No code
  assembles the return-boundary source yet.
- The YAML case workflow implements `sigma_a_modulation` only, with
  `b_n = -delta_sigma_a * phi0` on group 0.
- Library generators (`perturbations`), in the solver convention
  (`source_n` on the neutron rows, `source_c` on the conservative FV
  precursor rows), each scaled by a per-cell `shape`:
  - `absorption_source`: `b_n,g = -delta*shape*phi0_g` on the perturbed
    group (exact; sigma_a is absent from the precursor rows);
  - `temperature_density_source`: the v1 chain
    `delta_sigma_a = -kappa*delta_T`, i.e. `b_n,g = +kappa*delta_T*shape*phi0_g`
    (the density-to-reactivity feedback loop is not closed);
  - `fission_forcing`: the operator-consistent pair for
    `nu_sigma_f,h -> nu_sigma_f,h + delta_h*shape`,
    `b_n,g = chi_p,g*sum_h (1 - sum_i beta_ih)*delta_h*shape*phi0_h` and
    `b_C,i = sum_h beta_ih*delta_h*shape*phi0_h`, passed together as
    `solve_coupled(source_n=b_n, source_c=b_C)`. `chi_p` is the medium's
    prompt fission spectrum (`chi_prompt=`, `(G,)` or `(G, n_cells)`,
    required for G >= 2; see Fission spectrum), so the extra prompt
    production is born in every group with `chi_p,g > 0`, not in the
    perturbed group. Until `88fa9bf` it was in-group:
    `b_n,g = (1 - sum_i beta_ig)*delta_g*shape*phi0_g`;
  - `fission_source` (v1): the total extra production
    `delta*shape*phi0_h` of the perturbed group h, emitted with the prompt
    spectrum (`b_n,g = chi_p,g*delta*shape*phi0_h`, since `88fa9bf`), on
    the neutron rows only; exact only at beta = 0; never combine it with a
    precursor source;
  - `velocity_forcing` (since `255d531`): the fuel-velocity perturbation
    `u -> u + delta_u*shape`, `b_n = 0` and
    `b_C,i = -delta_u*shape*dC0_i/dx` with
    `dC0_i/dx = (sum_h beta_ih*nu_sigma_f,h*phi0_h - lambda_i*C0_i)/u`.
    This is ANE 90's non-conservative form (no `-C0*d(delta_u)/dx`
    term), and the loop transit time is not modulated: the inlet keeps
    `C_i(0) = H_i(omega)*C_i(L)`.
- `mpact.noise_kernel` returns `K(omega, j, r)`, the flux response at cell r
  to a unit absorption perturbation in cell j (`b = -phi0` in the perturbed
  group), from the FV sweep about a critical basis.
- Shapes: `uniform_shape`, `cosine_mode`, `gaussian_bump` (real), and
  `advected_wave_shape(mesh, k, u, omega)`, which requires `omega = k*u` and
  returns the complex amplitude `exp(-i*k*x)` at cell centers: the pattern
  `cos(k*(x - u*t)) = Re[exp(-i*k*x) exp(+i*omega*t)]` carried by the salt.
  Its phase ratio between `x + dx` and `x` is `exp(-i*k*dx)`: the downstream
  point lags by `k*dx` (delay `dx/u`), so under the CSD convention above the
  upstream-downstream source cross phase is `+k*dx`. A real `cos(k*x)` at
  the same omega is a standing wave. (Corrected 2026-10-02: the helper
  previously returned the real `cos(k*x)`.) Every source builder accepts
  real or complex shapes; a real shape gives the same source as before.
- A perturbation is a first-order forcing derived from the parameter
  derivative of the equilibrium residual, not an independent mode-specific
  source. Velocity perturbations act on concentration (advective flux),
  never on neutron flux; `advected_wave_shape` is the shape of a
  cross-section anomaly carried by the salt (used with an absorption or
  fission generator), not a velocity perturbation.
- Precursor sources in the exact references (since `255d531`):
  `flowing.steady_source_cell_averages(source_c=)` takes `source_c` in
  the FV convention (the conservative-row source `b_C`, one entry per
  family) and carries its ODE form `b_C/u` in the state equation;
  `shooting.harmonic_source_cell_averages` still takes a neutron source
  only. With regions, each of its segments must lie inside one region; the
  default segment count does not look at the regions, so pass `n_segments`
  if a segment crosses a boundary (`mesh.n_cells` always works when every
  cell lies inside one region).
- Propagating (fuel-carried) perturbations (since `255d531`,
  `flowing.propagating_reference_cell_averages`):
  `dX(x, omega) = dX*exp(-i*k*x)`, `k = omega/u` by default, with the
  phase origin at the inlet face `x = 0` (ANE 90's `x = -a`). The
  amplitudes `{'sigma_a', 'nu_sigma_f', 'u'}` are absolute (1/cm, 1/cm,
  cm/s), real and in phase (a complex amplitude is a `ValueError` since
  `8e3d415`). The response is per unit fission production
  of the steady state (`sum_g int nu_sigma_f,g*phi0_g dx = 1`). The
  returned `source_n` and `source_c` are the exact cell averages of the
  continuous source in the FV convention (`source_c` the conservative
  `b_C`, not divided by `u`), for driving `solve_coupled` or
  `steady_source_cell_averages` with the same source. Details:
  `docs/BENCHMARKS.md`, section 12.
- TFM-C kernels (`msrnoise.tfm`; `docs/TFM_NORMALIZATION_ORIENTATION.md`
  section 12.3) are `K[omega, detector, mode]` per unit mode amplitude and
  per unit steady total birth rate. Their modes are sources of real
  births:
  - `production_scaling` (the nu mode, the default forcing): the
    production of the scaled types in bin d times `1 + eps*w[d]`, at the
    fission instant. The source is `eps * sum_i H_i(s) w o P_i`, with
    `P_i = G_i x0/k` and `H_f = lambda_f/(lambda_f + s)`, and production
    detectors take the direct term `eps * sum_i w o P_i`. It is the TFM
    counterpart of `fission_forcing`;
  - `source`: external prompt-born births; the default shape is the
    prompt-born part of x0, normalized to unit rate;
  - `absorption` with closure B: exact in 1-G only, approximate
    elsewhere; no TRIGA absorption-mode kernels are produced (OD-2);
  - `births_scaling_tfmb_step` (`q = eps*x0`) and `kernel_scaled`
    (`q = K(s) x0`) are flagged regression variants, not physical modes.

  A region multiplies the weights without renormalizing, so the regional
  modes of a partition sum to the uniform mode.

## Detector conventions

- The seed detector is an ideal volume average, not a calibrated ex-core
  channel. Detector response (transport/adjoint weight, shielding, gamma
  discrimination, efficiency) is part of the physics model when present and
  must carry units and a reference signal `y_d0`.
- Electronics (gain, low-pass, delay) is a separate API, never silently
  applied by the seed workflow.
- Gamma detectors (`msrnoise.gamma_noise`, card TASK-20261022-01 P1;
  `docs/GAMMA_NOISE.md`): the signal
  `y_d = sum_b eps_db sum_i w_bi (emission_b,i + delayed terms)`, with
  `eps_db >= 0` the per-bin efficiency (a threshold is zero below it).
  Units: `GammaDetector` returns `PHOTON_FLUX_UNIT`, the
  efficiency-weighted uncollided photon flux in photons cm^-2 s^-1 per
  unit transverse area; `LoopDetector` returns `LOOP_UNIT`, decays per
  second per unit core transverse area. Both are per unit production
  normalization, and counts per second only with an efficiency in counts
  per unit flux. `normalization='absolute'` is in those units per unit
  amplitude; `'own'`
  divides by the steady rate `y_d0`, so `y_d0` is the reference signal
  and is returned (`steady_signal`). Gamma emission counts every
  fission, not `(1 - beta_T) nu_sigma_f` (the neutron operator keeps its
  prompt-only rule). Photons propagate instantaneously and uncollided
  (no scatter, buildup or attenuation modulation); the planar kernel is
  `(1/2) E1(tau)`, from `scipy.special`, not `noise_field._e1`. A
  detector's shot noise is `2 R_d` per Hz one-sided (`S_e`), added only
  when asked.
- TFM-C detectors (`msrnoise.tfm`; `docs/TFM_NORMALIZATION_ORIENTATION.md`
  section 12.3), per unit steady total birth rate (`normalize='absolute'`)
  or relative to their own steady value (`'own'`):
  - `births`: real births (prompt and delayed emission plus any external
    source); closure B's fictitious births are excluded;
  - `production`: neutrons produced at the physical fission instant,
    every production type through its element flight kernel
    (`delayed_production='fission'`, the default); `'kinetics'` (the P2a
    counting) is an opt-in for TFM-B parity;
  - `absorption`: only where the export carries born-type absorption
    moments (TFM-B P3 mesh A), not divided by k;
  - electronics only when given (`electronics=`), as for the case
    detectors.

## Numerical reporting

- Away from response zeros: relative gate. Near zeros: combined
  `abs <= eps_abs + eps_rel * abs(ref)` with the floor declared.
- Componentwise backward error is recorded for direct solves; a small
  backward error is never reported as a forward-error guarantee on
  ill-conditioned systems.
- Phase is reported via `angle(num/ref)`, never by subtracting wrapped angles.
- Transport evidence records relative L2 **and** maximum gain/phase error in
  a fixed physical detector region (source-onset cells have O(dx) exact
  averages where relative gain and phase are not meaningful).
- Flowing case gate (`workflows/run_case.py`, since `05b9d3d`): the forcing
  acts on group 0, and every group's ideal-detector transfer
  `G_g(omega)` is compared, FV vs expm, as
  `|G_num,g(omega) - G_expm,g(omega)| / |G_expm,g(omega)|` (the reference
  magnitude at that omega as denominator, never a signed value).
  `max_rel_err` is the maximum over groups and frequencies; the case passes
  when it is at most `rtol` and the largest backward error at most
  `max_backward_error`. `max_phase_error_rad`, the maximum over groups of
  `|angle(G_num,g/G_expm,g)|`, is reported, not gated. `g_num`, `g_exact`,
  `relative_error` and `phase_error_rad` in the npz remain the group-0 (case)
  transfer function; `*_by_group` arrays have shape `(omega, G)`. Until
  `05b9d3d` only group 0 was gated. `t1_flowing_slab_2g` (rtol 2e-2): fast
  4.579e-3, thermal 4.589e-3 (the same with `max_omega |G_expm,g|` as the
  denominator), so `max_rel_err` moved from 4.579e-3 to 4.589e-3 and the
  case still passes; the 1-group cases are unchanged. (Those 2-G values
  are for the pre-0.3.0 medium with in-group prompt fission. At 0.3.0,
  `88fa9bf`, the case gives 5.631e-3 in both groups; see
  `docs/VERIFICATION.md`.)
- TFM-C comparisons (`msrnoise.tfm.compare`, since `498b3c6`;
  `docs/TRIGA_OPENMC_TFM.md`, "P4"):
  - The complex error is `e = theta/ref - 1`, with the magnitude ratio
    `|theta/ref|` and the phase `angle(theta/ref)`.
  - A declared floor passes a point when
    `|theta - ref| <= eps_abs + eps_rel*|ref|`, with both values finite
    and >= 0, so a reference zero is judged by `eps_abs`.
  - Band and region summaries use `np.abs(ref).max()` denominators, over
    closed decade intervals of 1e-2..1e4 rad/s by default.
  - Two omega grids must agree pointwise to 1e-12, relative. A mismatch
    raises `OmegaGridMismatch` (a `TFMDataError`, exit 2), and grids are
    never interpolated.
- TFM-C Monte Carlo uncertainty (`msrnoise.tfm.uncertainty`):
  - The point estimate is the replica mean. Sigma is the replica scatter
    only: the sd with ddof 1, `se = sd/sqrt(R)`, and the 2 x 2 (Re, Im)
    covariance of the mean.
  - The pooled-matrix estimate and the leave-one-out jackknife are
    reported beside it, with a bias flag where `|pooled - mean| > se`.
  - Per-element tally std is never propagated. The binned kernel, mesh,
    kernel form, kernel shape source and nuclear data are systematic
    diagnostics, never folded into sigma. One exception, for the band
    only: a binned kernel given as a kernel replica set (next bullet).
  - The reported uncertainty band of a TRIGA kernel (TFM-C P5, owner
    decision 2026-10-04) is a disk about the replica mean with half-width
    `2 se + |pooled - mean|` above 100 rad/s and `2 se` at and below,
    the systematic term added linearly (`reporting.statistics.band`). No
    gate, candidate or claim uses it.
  - With a fixed-source kernel replica set (at least two kernels of
    independent runs) bound on the source mesh to a binned primary
    (TFM-C P7b3, owner decision 2026-10-06), the pooled kernel is the
    point kernel. The
    band's statistical part becomes `2 sqrt(se_rep^2 + se_ker^2)`, where
    `se_ker = |Kbar_1 - Kbar_2|/2` for two kernels (in general
    `sqrt(sum |Kbar_k - mean Kbar|^2 / (n (n - 1)))`) and Kbar_k is the
    replica mean of K with kernel k alone, in the complex plane. The
    replica statistics and the claim band still use replica means with
    the pooled kernel only (`uncertainty.KERNEL_TERM`).
  - A TRIGA K(omega) value is claimed only where mesh A
    (`binned_moment`) and R1 (`two_moment`) replica means differ by less
    than 2% in gain and 0.02 rad in phase for every observable (OD-3):
    0.01-31.6 rad/s in P5.
- TFM-C gate statistics:
  - K(omega), MC against a deterministic reference: Hotelling
    `T2 = d^T S_mean^-1 d` on (Re, Im), referred to
    `(2(R-1)/(R-2)) F(2, R-2)` at a Sidak family-wise 1%.
  - The gate points are the 13 preregistered gate omegas
    `REPORTING_OMEGA[::5]` (1e-2, 10^-1.5, ..., 1e4 rad/s; since
    `3572feb`). They are located on the comparison grid by value, never
    as every fifth point of whatever grid is passed. A grid that lacks any
    of them, or a custom set of gate indices, is reported only.
  - The Sidak family is per observable by default
    (`family_scope='observable'`): the 13 gate points of each
    detector/mode pair, with critical T2 44.979 at R = 10 and 470.986 at
    R = 5. A gate that requires m observables to pass then false-fails at
    up to about `1 - 0.99^m` (3.94% at m = 4, 5.85% at m = 6), and every
    result records this rate. `family_scope='gate'` takes Sidak over all
    13 m points instead, 1% for the whole gate (critical T2 67.33 at
    m = 4 and 75.47 at m = 6, R = 10).
  - The P6b V7/V8 field gates use one family per gate (owner,
    2026-10-05): `family_scope='gate'` with the Holm-Sidak step-down
    (`procedure='holm_sidak'`; `tools/tfm_c.py` `FIELD_SCOPE`,
    `FIELD_PROCEDURE`). The gate-level false-fail is 1% over all 13 m
    points (critical T2 44.98 for V7's m = 1 and 105.14 for V8's m = 20,
    R = 10). The step-down orders a family's points by T2 and tests the
    k-th of n against the critical T2 of n - k + 1 points. Its first step
    is the single-step test, so the gate verdict and the false-fail rate
    are the single-step Sidak family's; later steps only locate further
    rejected points. Per observable, `pass` under the step-down means
    that none of its gate points is rejected. The single-step verdict is
    kept as `pass_single_step` (since `3f9537f`, REV-1c8c250-02). The
    gate's `pass` is the same under both procedures. `procedure='sidak'`,
    the single-step test, stays the default (`run_tfm` and the P5
    records).
  - A comparison that is algebraically identical to a gate is recorded as
    an identity of that gate (`kind: identity`, `identity_of`,
    `independent: false`; no verdict of its own), not as a second gate.
    V8's FV comparison is one (owner, 2026-10-06, REV-1c8c250-01).
  - A field gate needs replicas with their own kernel shapes
    (`shape_source='own'`) and R >= 10; R = 5 comparisons are reported
    only.
  - Scalars, MC against an exact value:
    `|mean - exact| <= t_{1-alpha/2, R-1} se`, with
    `alpha = 1 - 0.99^(1/n)` over the gate's n scalars (t = 4.29 for
    n = 5, R = 10).
  - Scalars, MC against MC: the unpaired
    `|mean_a - mean_b| <= 2 sqrt(se_a^2 + se_b^2)`, with the paired
    statistic reported.

## Sign-off

| Institution | Conventions above | Date |
|---|---|---|
| UT | | |
| Mines | | |

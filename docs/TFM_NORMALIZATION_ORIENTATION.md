# TFM normalization, orientation, and phase conventions (WP0)

> The MSRE cases with a 9.4 s core transit correspond to 981 gpm on the
> model's core salt, not to the reactor's 1200 gpm.

Status: revised 2026-10-02 (TASK-20261001-03, handoff review
`wf_b637f9f4-dc3`; TASK-20261001-02, TFM-B P2 and P3) and 2026-10-04
(TASK-20261002-02, TFM-C P5: section 12). The exchange anchors of
this WP0 contract for the first Mines exchange are re-frozen (section 9)
from the TFM-A export regenerated on the develop-branch OpenMC build,
`00runs/tfm_a/2026-10-02-develop/`. The 2026-10-01 export, scored by stock
OpenMC 0.15.3, stays a smoke artifact and the historical comparison, not
the exchange artifact. Section 10 adds the TFM-B P2 lifetime-moment
export and closes the section 8 comparison with IFP; section 11 adds the
TFM-B P3 born-type export; both note the 2026-10-02 owner gate
redefinitions and the P3 tool-provenance resolution. Section 12 fixes
the conventions of the TFM-C kernel `K[omega, detector, mode]` and maps
the WP5 collaborators' TFM notation onto ours; it corrects the
kernel-form reading of section 10.5. Section 13 (2026-10-13, card
TASK-20261012-04 P5, branch `msre-flow`) adds the flowing-fuel form of
the operator: the precursors are carried between TFM bins by a
prescribed flow network.
The TASK-20261001-03 revision corrects the normalization statement, the
inverse-velocity layout, the active-batch count, the units summary, the
energy-group order and the section 8 time estimate of the earlier
(2026-10-01) version, and records what `tools/tfm_a.py` writes at
`artifact_schema_version` 2 (commit `8a2e4e1`, with the provenance
additions of commit `a86934b` in section 9).

Sources: `tools/tfm_a.py` (generator, run wrapper and exporter),
`tools/tfm_b.py` (TFM-B P2, section 10), `tools/tfm_b_p3.py` (TFM-B P3,
section 11), `reactors/TRIGA-OpenMC_v0/`
(reference deck, `deck_sha256` `ed421e66...`), the local export manifests
`00runs/tfm_a/2026-10-02-develop/export/manifest.json` (develop anchor),
`00runs/tfm_a/2026-10-01-reexport/export/manifest.json` (stock smoke
comparison) and
`00runs/tfm_b_p2/2026-10-02/analysis_run/eig_seed1/export/manifest.json`
and `00runs/tfm_b_p3/2026-10-02/analysis_run/eig_seed1/export/manifest.json`
(run outputs under the gitignored `00runs/`, not in the repository),
`docs/TRIGA_OPENMC_TFM.md`,
and the conventions in `docs/CONVENTIONS.md` and `docs/BLUEPRINT.md`
(sections 3, 4, 7, and the section 8 review addendum).

## 1. Scope

This spec fixes, in writing, the conventions for every quantity exchanged
between the TRIGA TFM route and the msrnoise/Mines comparison (WP5 work
item 4; REVIEW 7.3). It covers: matrix orientation, normalization basis,
harmonic phase convention, energy-group ordering, delayed-family indexing,
the units of every exchanged quantity, the one TFM-A time quantity, the
unweighted generation time (section 8), the TFM-B P2 lifetime-moment
export (section 10), the TFM-B P3 born-type export (section 11), and the
conventions of the TFM-C kernels computed from them (section 12).

## 2. Harmonic phase convention

Real signals are recovered from complex amplitudes as

`signal(t) = Re{ A * exp(+i omega t) }`, hence `s = i omega`.

Consequences (shared with `docs/CONVENTIONS.md` and the `[A0 + i omega
V^-1]` block system of `docs/BLUEPRINT.md` section 3):

- A positive physical delay `tau` multiplies the complex amplitude by
  `exp(-s tau) = exp(-i omega tau)`.
- Angular frequency is rad/s. Where a sampled-data frequency in Hz is
  used, `omega = 2 pi f` must be stated at the domain boundary.
- The same `exp(+i omega t)` convention applies to every exported
  frequency-domain kernel, detector kernel, and precursor return factor
  (a plug-flow loop return of family `i` carries `exp(-lambda_i tau_loop)
  * exp(-i omega tau_loop)`).
- CSD matrix convention (per `docs/CONVENTIONS.md`):
  `S_ij = E[Y_i * conj(Y_j)]`; with this convention the cross phase of a
  delayed signal `y(t) = x(t - tau)` is `+omega tau`.

## 3. Matrix orientation and array layout

All fission/absorption matrices are stored **birth -> destination**:
element `[d, b]` refers to production (or absorption) in destination mesh
bin `d` by neutrons born in birth mesh bin `b`. Its normalization is joint
over `b` and `d`, per total source neutron (section 4); it is not "per
neutron born in `b`". Exported keys (npz and HDF5 carry the same keys;
`manifest["orientation"]`):

- `nu_fission_*`, `prompt_nu_fission_*`, `absorption_*` (`*` = `mean`,
  `std_dev`): shape `(n_dest, n_birth)` -- rows = destination bin,
  columns = birth bin.
- `delayed_nu_fission_*`: shape `(n_dest, n_birth, 6)` -- destination,
  birth, delayed family `f` (section 6).
- `inverse_velocity_*`: shape `(n_dest,)`, a flat vector on the matrices'
  destination axis (MeshFilter only, no birth axis).
- `inverse_velocity_*_xyz`: shape `(nx, ny, nz)`, a 3-D view with
  `[ix, iy, iz] = inverse_velocity.reshape((nx, ny, nz), order='F')`.
- `generation_time_unweighted_s` (scalar, s; section 8) and `mesh_dims`
  (`[nx, ny, nz]`).

Mesh-bin index: every mesh axis (destination, birth, and the flat
inverse-velocity vector) uses OpenMC's flat `RegularMesh` bin index

`d = ix + nx*(iy + ny*iz)`, 0-based, x fastest

(`manifest["orientation"]["flat_mesh_bin_index"]`). The exporter transposes
OpenMC's native tally layout (first filter slowest: flat bin `b*n + d` for
`[MeshBorn, Mesh]`, `(b*n + d)*6 + f` for `[MeshBorn, Mesh, DelayedGroup]`,
`d` for `[Mesh]`, with `n = nx*ny*nz`) into the `(dest, born)` arrays above;
receivers should not re-transpose on import. Do not reshape the flat
inverse-velocity vector in numpy's default C order: `reshape(nx, ny, nz)`
scrambles the bins. Artifact schema version 1 (the superseded
`00runs/tfm_a/2026-10-01/export/`) did exactly that. Each export rebuilds the
OpenMC flat order from the re-read arrays with the index formulas above and
compares it with the raw statepoint tally means
(`manifest["statepoint_mapping_check"]`; maximum absolute difference 0.0
for every key on the 2026-10-01 re-export).

Binning: regular mesh, 8 x 8 x 4 bins, lower-left corner `(-90, -90, -40)`
cm, upper-right `(90, 90, 40)` cm, checked against the statepoint's mesh
filters at export (`manifest["mesh_binning"]["checked_against_statepoint"]`).

### 3.1 Cylindrical meshes (TFM-MSRE P2)

The TFM-MSRE exports (producer `('TFM-MSRE P2', 'ce eigenvalue export',
1)`, `tools/tfm_msre.py eigen export`) use OpenMC `CylindricalMesh` bins
(r, phi, z) with one azimuthal bin [0, 2 pi). The flat bin index of every
mesh axis (destination, birth, and the vectors on them) is

`d = ir + nr*(iphi + nphi*iz)`, 0-based, r fastest

(OpenMC's structured-mesh order; with one azimuthal bin
`d = ir + nr*iz`; `layout.CYL_FLAT_INDEX`, and
`manifest["meshes"][M]["flat_index"]`). Matrices stay `(dest, born)`, as
above. The arrays of mesh M carry the npz key prefix `M_` (the
multigroup exports' convention), for example `C2_nu_fission_mom_mean`,
`C2_bt_nu_fission_mean`, `C2_bin_volume_cm3`, `C2_salt_volume_cm3`
(material 11), and `C2_fueled_bins` (1 where the salt volume exceeds
1e-9 of the bin volume); the global arrays carry no prefix
(`nu_fission_global_mean`, `k_combined_mean`, the IFP arrays). Born type
0 is prompt-born and 1 to 6 are born from delayed family `i`. The mesh
descriptor in the manifest holds the exported r, phi, and z edges and the
origin, so a receiver can check the bin volumes
`(r_{i+1}^2 - r_i^2)/2 (phi_{j+1} - phi_j)(z_{k+1} - z_k)` against
`M_bin_volume_cm3`. A permuted or transposed export is refused by the
checks `layout`, `fixed_strings`, `cylindrical_mesh`, `transposition`,
and `msre_identities` ([MSRE_OPENMC_TFM.md](MSRE_OPENMC_TFM.md), "The
eigenvalue tool (P2)").

## 4. Normalization basis

Exported entries are OpenMC **active-batch tally means per total source
neutron**: each active batch's scores are divided by that batch's 10000
source neutrons and averaged over the 100 active batches (150 batches
total; the first 50 inactive batches are discarded and not tallied, so the
statepoint has `n_realizations = 100`). `*_std_dev` values are the standard
deviations of these means. `manifest["normalization_basis"]` reads `per
total source neutron (OpenMC active-batch tally means): M[d, b] is joint
over birth bin b and destination bin d, not per neutron born in b; not per
watt`.

**Joint matrices and the fission matrix.** The `MeshBornFilter x
MeshFilter` entries are joint over birth and destination bins:

`M[d, b] = s_b * G[d, b]`,

where `s_b` is the fraction of source neutrons born in bin `b`
(`sum_b s_b = 1`) and `G[d, b]` is the production (or absorption) in `d`
per neutron born in `b`, the fission (absorption) matrix proper that a TFM
consumer needs. Column `b` of `nu_fission_mean` therefore sums to `s_b`
times the multiplication of a neutron born in `b`, and `sum(nu_fission_mean)`
is close to `k`. The same holds for `prompt_nu_fission_mean`,
`delayed_nu_fission_mean` (per family) and `absorption_mean`.

Conversion: `G = M diag(1/s)`, applied only to columns with `s_b > 0`;
zero-birth columns are dropped, not divided (on the TFM-A data they are
identically zero in every exported matrix). For a converged eigenvalue run, stationarity gives
`s = rowsum(M0) / sum(M0)`, with `M0 = nu_fission_mean` and the row sum
taken over the birth axis (the next-generation source per destination bin).
Use the same `s` for the prompt, delayed and absorption matrices. With this
`s`, the dominant eigenvalue of `G` equals `sum(M0)` by construction: it is
a consistency identity, not an independent check of `k`.

Measured on the TFM-A data
(`00runs/tfm_a/2026-10-01-reexport/export/tfm_a_matrices.npz`, stock 0.15.3
statepoint): `sum(nu_fission_mean)` = 1.0091; 26 of the 256 birth bins
have births; the dominant eigenvalue of `M` is 0.129, and that of `G` is
1.0091 = `k`. Never use `M` directly as a fission matrix or kernel.

Caveats:

- `MeshBornFilter` bins the particle's birth position `r_born`, which
  restarts for (n,xn) secondaries and split particles, while `s` counts
  source sites. "Born in `b`" therefore includes such secondaries, and `G`
  is approximate at that (small) level.
- Do not estimate `s` from the TFM-B P1 `birth_mesh_bin` tags (they hold
  the birth bin of the neutron that created each site, not the site's own
  bin) or from the statepoint `source_bank` alone (one final generation,
  not an active-batch average).
- `absorption_mean` counts absorption inside the mesh only (`|z| <= 40` cm;
  the geometry's vacuum boundary is at `|z| = 80` cm):
  `sum(absorption_mean)` = 0.987 per source neutron on the TFM-A data.

The 2026-10-01 TFM-A statepoint was scored by stock OpenMC 0.15.3, a smoke
comparator; exports exchanged under this contract come from the
develop-based build (section 9).

This is *not* thermal power. Integrated nu-fission source is a neutron
production normalized per source neutron (each active batch's scores
divided by its 10000 source neutrons), not watts; watts require
energy-deposition coefficients `kappa Sigma_f` and geometry volumes, which
TFM-A does not carry (also recorded in the `docs/BLUEPRINT.md` section 8
review addendum). Production and absorption matrix entries are therefore
dimensionless expected counts per source neutron (`inverse_velocity_*` is
in seconds, section 7), and multiplying by a source-neutron rate (or, with
the appropriate `kappa` given separately, thermal power) is the receiver's
choice, not the exporter's. A k-eigenvalue rescaling may scale prompt
production and precursor birth together for normalization; physical
operating points are identified separately (per `docs/CONVENTIONS.md`).

## 5. Energy-group ordering

TFM-A is a **single-group** export (`manifest["group_structure"]["energy"]
= "single"`): the fission and absorption matrices cover the full
emission/endpoint spectrum in one energy bin, so there is no group axis
in the exported arrays. When a multigroup export is introduced (TFM-B/C),
groups are indexed `0..G-1` in **decreasing**-energy order: index 0 is the
highest-energy (fastest) group, as declared in `docs/CONVENTIONS.md` and as
the msrnoise code uses it (`configs/materials/msr_2g_flowing.yaml` has `v`
decreasing with group index and dominant downscatter 0 -> 1; the case
workflow forcing and detector transfer act on group 0, the fast group).
OpenMC `EnergyFilter` bins ascend in energy, so a multigroup exporter must
reverse the energy axis before writing (export group `g` = `EnergyFilter`
bin `G-1-g`) and must record the group boundaries in eV and their order in
its manifest -- array shape alone is not metadata. msrnoise inputs do not
yet carry group boundaries (the material schema has no such field), so the
order is implicit there until a versioned schema change adds it. Per-cell sources/spectral details follow
the blueprint's existing `phi[group, cell]` / `C[family, cell]`
state-layout discipline.

## 6. Delayed-family indexing

The delayed-family axis uses OpenMC's native 6-family split
(`DELAYED_FAMILIES = 6` in `tools/tfm_a.py`; `DelayedGroupFilter` bins
`1..6`). Concretely:

- OpenMC delayed families are numbered 1..6 on the `DelayedGroupFilter`
  axis (OpenMC's own ordering; no re-sorting).
- In the exported array `delayed_nu_fission[dest, born, f]`, the
  zero-based axis index `f = 0..5` corresponds to OpenMC families
  `1..6` (`f + 1`).
- Precursor family data (`beta_i`, decay constants) exchanged alongside
  must use the same family order; `beta_i` values are material delayed
  fractions and are not automatically adjoint-weighted effective
  fractions (per `docs/CONVENTIONS.md`).

## 7. Units of every exchanged quantity

System of units: cm, s, per `docs/CONVENTIONS.md` and the section 8
blueprint addendum. Neutron speed `v` and salt velocity `u` are distinct
quantities and never share a field.

| Quantity | Symbol / file key | Units |
|---|---|---|
| Flux (reference state) | `phi` | neutrons/(cm^2 s) |
| Precursor concentration | `C_i` | precursors/cm^3 |
| Macroscopic cross sections | `Sigma_a, Sigma_f, ...` | 1/cm |
| Volumes / cell volumes | `V`, `dV` | cm^3 |
| Neutron speed | `v` | cm/s |
| Salt velocity | `u` | cm/s |
| Fission matrix mean | `nu_fission_mean[dest, born]` | expected nu-fission neutrons produced in `dest` by neutrons born in `born`, per total source neutron (joint, `M = s_b G`, section 4; dimensionless) |
| Prompt-fission matrix | `prompt_nu_fission_mean[dest, born]` | same basis as above |
| Delayed-fission matrix | `delayed_nu_fission_mean[dest, born, f]` | same basis as above, per family `f` |
| Absorption matrix | `absorption_mean[dest, born]` | expected absorptions in `dest` (inside the mesh) by neutrons born in `born`, per total source neutron (joint; dimensionless) |
| Tally standard deviations | `*_std_dev` | same units as the corresponding mean |
| Inverse-velocity tally | `inverse_velocity_mean[dest]` (flat; `_xyz` view) | population time `integral phi/v dV` inside destination bin `d`: neutron-seconds per source neutron (s) |
| Unweighted generation time | `generation_time_unweighted_s` | s; unweighted, mesh-restricted ell/k, not Lambda_eff (section 8) |
| Mesh corners | `manifest["mesh_binning"]` | cm |
| Angular frequency in kernels | `omega` | rad/s |
| Sampled frequency (when used) | `f` | Hz, with `omega = 2 pi f` stated |

Every exported tally shares the per-total-source-neutron basis of section
4. The production, delayed-production and absorption matrix entries and
their standard deviations are dimensionless expected counts per source
neutron. `inverse_velocity_mean` and `inverse_velocity_std_dev` are in
seconds: OpenMC scores flux / v (particle-cm per source particle divided by
cm/s). Multiplied by a source rate `S` (source neutrons/s) they give the
steady neutron population in the bin, a count, not a rate.
`generation_time_unweighted_s` = `sum(inverse_velocity_mean) /
sum(nu_fission_mean)` is in s. A time-base conversion applies to
`inverse_velocity_*` and `generation_time_unweighted_s` together. The mesh
corners are in cm.

## 8. TFM-A time information: the unweighted generation time

TFM-A has no fission-to-fission timing score. It exports one time
quantity,

`generation_time_unweighted_s = sum_d inverse_velocity_mean[d] / sum_{d,b} nu_fission_mean[d, b]`
       = ( integral over the mesh of phi/v dV ) / ( nu-fission production ),

both per source neutron, so the ratio is in seconds
(`manifest["time_approximation"]`). It is the unweighted (importance = 1),
mesh-restricted ell/k: the population time per neutron produced, including
the time of neutrons that never cause fission (reflector and pool neutrons
absorbed without progeny). It is **not** Lambda_eff, it is not
adjoint-weighted, and it is not a bound on Lambda_eff
(`time_approximation.is_lambda_eff = false`). Do not use it as Lambda in
point kinetics, transfer functions or beta/Lambda work.

Values:

- 2026-10-02 develop TFM-A statepoint (exchange anchor):
  `generation_time_unweighted_s = 1.3925665738733297e-04 s`
  (`00runs/tfm_a/2026-10-02-develop/export/manifest.json`,
  `time_approximation.generation_time_unweighted_s`). The TFM-B P2 seed-1
  run on the same build and seed reproduces it to every printed digit
  (`lambda_p_hat_s` 1.3925665738733297e-04 s in
  `00runs/tfm_b_p2/2026-10-02/analysis_run/analysis/analysis.json`,
  `replicas[0]`).
- 2026-10-01 TFM-A statepoint (stock 0.15.3, smoke):
  `generation_time_unweighted_s = 1.2592937730099673e-04 s` (re-export
  manifest). The schema-1 key `lambda_p_estimate_s` held the same number;
  the sum does not depend on bin order.
- It is a factor of 2.4-2.7 above the IFP Lambda_eff. Reviewer short runs on the same deck
  (10000 particles, 60 batches, 20 inactive;
  `00runs/tmp/claude/review/tfm-spec-science/run_{stock,develop}`) gave the
  in-mesh ratio 1.264e-4 s against IFP Lambda_eff 5.34e-5 s on stock 0.15.3
  (a factor of 2.37) and 1.393e-4 s against 5.13e-5 s on develop (a factor of 2.72).
- On the TFM-A data, 230 of the 256 destination bins have no nu-fission
  production; 212 of them carry inverse-velocity, and these bins hold 49%
  of the summed population time.
- Mesh restriction: the inverse-velocity sum covers the mesh only (`|z| <=
  40` cm against the geometry's `|z| = 80` cm). About 1.3-1.4% of the
  population time and essentially none of the production lie outside it
  (in-mesh population-time fraction 0.986 on stock, 0.987 on develop, in
  the reviewer runs).

Withdrawn: the 2026-10-01 version of this section presented
`sum_b P_b tau_b / sum_b P_b` with `tau_b = (inverse-velocity in b) / P_b`
as a "bound" on the per-bin moment route. That relation is an identity (the
per-bin terms add up to the global ratio); it bounds nothing and is
withdrawn, together with the per-bin `tau_b` route, which is undefined in
the bins with `P_b = 0`.

Quantitative comparison (TFM-B P2, TASK-20261001-02 card addendum D.1;
develop build `7fccc8a50`, seed 1; `00runs/tfm_b_p2/2026-10-02/analysis_run/analysis/gates.json`,
key `G1`; details in section 10):

| quantity | value | ratio to IFP Lambda_eff | role |
|---|---|---|---|
| IFP Lambda_eff | 5.119e-5 s (`G1.reference`) | 1 | reference |
| `Lambda_TFM` on R1 (10x10x10) | 5.181e-5 s (`G1.value`) | 1.012 (`G1.relative_difference`) | gated, pass (z = 0.83) |
| `Lambda_TFM` on the 8x8x4 exchange mesh | 5.508e-5 s (`G1.diagnostics.exchange_mesh_A_bias.lambda_TFM_A_seed_primary_s`) | 1.076 | mesh bias, not gated |
| `Lambda_fwd = sum(M1)/(k sum(M0))` (no importance) | 5.774e-5 s (`analysis.json` `replicas[0].meshes.A.lambda_fwd_s`) | 1.128 (`G1.diagnostics.context_not_gated`) | context |
| `generation_time_unweighted_s` (this section) | 1.393e-4 s | 2.72 (`context_not_gated.lambda_p_hat_over_IFP`) | context |

The unweighted ell/k thus overstates Lambda_eff by a factor of 2.72 on develop; the
importance-weighted moment route closes the gap to +1.2% on R1 and to
+0.34% on the finest (20x20x20) sensitivity mesh (section 10.4).

## 9. Provenance recorded with every export

`tools/tfm_a.py export` (artifact schema 2) writes `manifest.json` with:
`artifact_schema_version` (2), `phase`, `generation_date`; `exporter`
(the exporter itself: `path` and `sha256` of `tools/tfm_a.py`, plus `repo`,
`repo_head` and `repo_dirty` of the git repository that holds it;
`repo_dirty_scope` records that only tracked files count, so untracked
files leave `repo_dirty` false; outside a usable git repository the repo
fields are null and `repo_unavailable_reason` says why); `statepoint`,
`statepoint_sha256` and `statepoint_metadata` (seed, `n_particles`,
`n_batches`, `n_inactive`, `n_realizations`, `date_and_time`,
`openmc_version`, `file_version`, all read from the statepoint);
`run_inputs_sha256` (geometry/materials/settings/tallies.xml next to the
statepoint) and `run_inputs_match_generation`; `run_info` (path and sha256
of `tfm_a_run_info.json` when exported with `--run-info`, else null);
`openmc_run_binary` (listed below); `cross_sections` (path, resolved path,
sha256, source); `openmc_python_package` (version, location, install
source); `openmc_clone_at_export` (clone path, HEAD, branch, tracked-file
dirty flag; export-time context only, not the build that produced the
statepoint); `deck_sha256`, `deck_dir`; `mesh_spec` (path, sha256);
`mesh_binning`; `group_structure`; `normalization_basis`; `orientation`;
`time_approximation`; `statepoint_mapping_check`; `round_trip`
(serialization only: re-read files against the in-memory arrays); and
`artifacts_sha256`.

`openmc_run_binary` holds:

- `path` and `resolved` of the executable, and `sha256` and `mtime_local`
  of the resolved file;
- `version`, the release triple parsed from `--version` (for example
  `[0, 16, 1]`); `version_string`, the full printed version (for example
  `0.16.1-dev52`); `version_output`, the whole `--version` text; and
  `commit_hash_printed`;
- `libopenmc`: `path`, `sha256` and `mtime_local` of the shared library
  that `ldd` resolves for the executable (null when `ldd` resolves none);
- `source`, `binding` and `binding_note`. `binding` is
  `"asserted at export"` for `--openmc-binary` and `"recorded at run time"`
  for `--run-info`. `binding_note` states that only `--run-info` ties a
  binary to a run;
- `mtime_check`, with `--openmc-binary` only: `statepoint_date_and_time`,
  `clock`, `mtimes_local` (`executable`, `libopenmc`),
  `newer_than_statepoint`, `passed`, and the `heuristic` and `limits` text
  of the check described below.

The `mtime_local` values are naive local-time ISO timestamps on the host
that probed the binary. With `--run-info`, the binary fields come from the
run record, where `tfm_a run` probed them at run time. A run record written
before commit `a86934b` lacks `version_string` and the `mtime_local` fields.

Rules enforced by the tool:

- The producing binary is never assumed. `export` takes exactly one of
  `--run-info` or `--openmc-binary`:
  - `--run-info` (`tfm_a_run_info.json`, written by `tfm_a run`) is the
    only option that ties a binary to a run. `run` probes the binary, runs
    it, and records it with the sha256 of the run inputs and of every
    statepoint the run produced. `export` refuses the record unless it
    comes from a successful `tfm_a run` (return code 0), lists the sha256
    of the given statepoint, and holds the same input sha256 as the files
    next to the statepoint.
  - `--openmc-binary` is asserted at export by the caller. It is probed
    with `--version` at export time and must also pass the mtime check
    below.
- Release check, for both options: the binary's release triple must equal
  the statepoint's `openmc_version`. The check only separates releases.
  Every develop build of a release reports the same triple, and the
  statepoint records no build identifier. For example, both 2026-10-01
  develop statepoints (`00runs/tfm_b_p1/2026-10-01/{clean_base,tfm_b}/`)
  record `[0, 16, 1]`, which is also the release triple of the 2026-10-02
  rebuild that prints `0.16.1-dev52`. `version_string` and `commit_hash_printed` are recorded,
  but the statepoint cannot be checked against them. The commit hash
  printed by `openmc -v` is also fixed at CMake configure time and can be
  stale (the TFM-B P1 build printed its base commit). For these reasons the
  executable and `libopenmc` sha256 and the clone HEAD are recorded
  separately.
- mtime check, with `--openmc-binary` only: `export` refuses (exit 2) when
  the executable, or the `libopenmc` that `ldd` resolves for it at export
  time, has an mtime later than the statepoint's `date_and_time`. A file
  modified after the statepoint was written cannot be the build that wrote
  it. OpenMC stamps `date_and_time` with the local wall-clock time at which
  it wrote the statepoint (whole seconds, no time zone). The tool reads the
  mtimes as naive local time on the exporting host and truncates them to
  whole seconds, so an mtime in the same second as `date_and_time` passes.
  A `date_and_time` that carries a time zone is converted to the exporting
  host's local time, and one that does not parse as a timestamp is
  refused. When `ldd` resolves no `libopenmc`, only the executable is
  compared. Limits of this heuristic:
  - It is one-sided. An earlier mtime does not prove that the binary wrote
    the statepoint: another build, a rebuild before the run, or a binary
    whose mtime was preserved or set back all pass.
  - A copy or reinstall that resets the mtime of an identical build is
    refused. Either restore its mtime, or regenerate with `run` and export
    with `--run-info`.
  - It assumes that the run host and the exporting host share a local time
    zone and a clock. Another zone or clock skew on a shared filesystem
    shifts the comparison.
  - A fall-back DST transition breaks it. Each side is naive local time at
    the UTC offset of its own instant: the mtime is converted with
    `datetime.fromtimestamp`, and `date_and_time` is stamped at write time.
    A DST change between the run and the export therefore has no effect.
    Naive local time is not monotonic across a fall-back transition,
    however. When the build and the statepoint write both fall in the
    repeated hour, a build up to an hour after the run can pass, and one
    up to an hour before it can be refused.
  - The `libopenmc` it checks is the one the loader resolves at export
    time, which is not necessarily the one loaded at run time.

  For example, the develop install at `~/git/noisedt-sim/openmc/` was
  rebuilt on 2026-10-02 at 08:32 (`bin/openmc` and `lib/libopenmc.so`).
  It therefore fails the check against both 2026-10-01 develop statepoints
  (written at 21:43 and 21:50), which the release check alone accepts.
  `--run-info` is not subject to the mtime check, because the run record
  binds the binary. For develop builds, `run` followed by
  `export --run-info` is the only way to bind a binary to a run.
- The cross-section library is `--cross-sections` (default
  `$OPENMC_CROSS_SECTIONS`), asserted at export; with `--run-info` it is the
  library that `run` gave OpenMC.
- Outputs are append-only (existing outputs are refused), the manifest is
  written last and atomically (completion marker), and any failure exits
  with code 2.

Exchange anchors (re-frozen 2026-10-02 from the develop-build
regeneration; `00runs/tfm_a/2026-10-02-develop/export/manifest.json`,
artifact schema 2, `generation_date` 2026-10-02T12:42:52Z; local,
gitignored run output):

- statepoint `00runs/tfm_a/2026-10-02-develop/tallies_run/statepoint.150.h5`,
  sha256 `4f91cd3b42544cb666bc40f216b1687663db496a4aac30bce06c19e6c18ebf5f`
  (`statepoint_metadata`: OpenMC `[0, 16, 1]`, file version `[18, 2]`,
  seed 1, 10000 particles, 150 batches, 50 inactive, 100 realizations,
  `date_and_time` 2026-10-02 08:42:39);
- OpenMC build: `~/git/noisedt-sim/openmc/bin/openmc`, printing `OpenMC
  version 0.16.1-dev52` and commit
  `7fccc8a5056fbe8c4421aaf4464e59dbdbbca024`, executable sha256
  `c9cf7cfe23aafcb2fc6239b62135c3875842d469981c73d87fe7f4dea0490d44`,
  loading `~/git/noisedt-sim/openmc/lib/libopenmc.so`, sha256
  `e603ca1e0969357815c94e95fbfca05396a19f5d05ea36c3a66a1d1f6b0c48f0`;
  bound to the run by `--run-info` (`openmc_run_binary.source` "recorded
  at run time by tfm_a run"; `run_info` sha256
  `26ad8b29ac211277ab8c2c23bbcdad77dc49701d699accafda1b5d45ae3befa9`,
  return code 0);
- clone HEAD at run and at export: `~/git/openmc` `tfm-tallies`
  `7fccc8a5056fbe8c4421aaf4464e59dbdbbca024`, no tracked changes
  (`openmc_clone_at_run` in the run record, `openmc_clone_at_export`),
  equal to the printed commit; Python package `0.16.1.dev52+g7fccc8a50`
  installed from the clone `~/git/openmc`;
- cross sections `/opt/OpenMC_DATA/endfb-vii.1-hdf5/cross_sections.xml`
  (ENDF/B-VII.1), sha256
  `2789cb61537a56a14b555ca97f439ed14896bd6db9bfe6460e066db3c96843db`,
  given to OpenMC by `tfm_a run`;
- `deck_sha256`
  `ed421e664cd31355eeccb975fb71e49eff4dff567c2d3168de270955aac4a6fa`;
- `tfm_a_matrices.npz` sha256
  `3732ad9350f67ad5241f641d2f926c92dc59d76e3a56d83a82e6b70afcadf81a`,
  `tfm_a_matrices.h5` sha256
  `782584a23f7d285ffdb560bb07c612195a6ce0db6702ba49ad1a9a414342dd11`;
  `generation_time_unweighted_s` 1.3925665738733297e-04 s;
  statepoint-mapping and round-trip checks 0.0.

This manifest was written before tool commit `a86934b` (committed
2026-10-02 09:02:55 -0400, i.e. 13:02:55Z), by the tool at commit
`8a2e4e1` (file time 08:42:52 -0400). It therefore has no `exporter` key (the
exporting tool is identified by that commit, not by the manifest), and its
`openmc_run_binary`
lacks `version_string`, `mtime_local`, `binding` and `binding_note` (the
printed version is in `version_output`). The binary fields come from the
run record (`run_info`, written by `tfm_a run`).

Historical smoke comparison: the 2026-10-01 stock 0.15.3 statepoint,
re-exported at schema 2 into `00runs/tfm_a/2026-10-01-reexport/export/`
(local, gitignored run output; not an exchange artifact):

- statepoint `00runs/tfm_a/2026-10-01/tallies_run/statepoint.150.h5`,
  sha256 `445d3b95356b23501663440e5f53104cc17fdee9e8c6339527e8c99457661de0`
  (OpenMC 0.15.3, seed 1, 10000 particles, 150 batches, 50 inactive, 100
  realizations);
- run binary `/usr/local/bin/openmc` 0.15.3, commit
  `27e38e894697bb32a1dac7848d2618818b6b8daf`, loading
  `/usr/local/lib/libopenmc.so`, asserted at export with
  `--openmc-binary`. The executable and library mtimes (2026-06-30) predate
  the statepoint `date_and_time` (2026-10-01 20:03:35), so a re-export
  with the current tool passes the mtime check;
- cross sections `/opt/OpenMC_DATA/endfb-vii.1-hdf5/cross_sections.xml`
  (ENDF/B-VII.1), sha256
  `2789cb61537a56a14b555ca97f439ed14896bd6db9bfe6460e066db3c96843db`;
- `deck_sha256`
  `ed421e664cd31355eeccb975fb71e49eff4dff567c2d3168de270955aac4a6fa`;
- `tfm_a_matrices.npz` sha256
  `85c18eb1bc721bbd4043053e353cb523b437b6137006a1dd3ad7cecf6004edf6`,
  `tfm_a_matrices.h5` sha256
  `d5a76270cb7cad841501967185a873ac030391410601b423d36e276babea30c1`
  (re-exporting the same statepoint reproduces both, also with the tool at
  `a86934b`, which changed only the provenance records and the refusal
  rules, not the exported arrays); `generation_time_unweighted_s`
  1.2592937730099673e-04 s; statepoint-mapping and round-trip checks 0.0.

The anchor manifest
(`00runs/tfm_a/2026-10-01-reexport/export/manifest.json`) was written
before `a86934b`. It therefore lacks
`exporter` and, in `openmc_run_binary`, the `version_string`,
`mtime_local`, `binding`, `binding_note` and `mtime_check` fields. A
re-export with the current tool into a fresh directory adds them and leaves
both artifact sha256 values unchanged.

The schema-1 export `00runs/tfm_a/2026-10-01/export/` is superseded (C-order
scrambled `inverse_velocity_mean`, "bound" wording); do not use it.

Regeneration (fresh directories only; `run` uses the run directory's
`settings.xml`, so this recipe runs the deck's budget of 10000 particles,
150 batches, 50 inactive):

```bash
export OPENMC_CROSS_SECTIONS=/opt/OpenMC_DATA/endfb-vii.1-hdf5/cross_sections.xml
D=00runs/tfm_a/<fresh-dir>
.venv/bin/python tools/tfm_a.py generate --deck-dir reactors/TRIGA-OpenMC_v0 --out-dir $D/tallies_input
mkdir -p $D/tallies_run
cp reactors/TRIGA-OpenMC_v0/{geometry,materials,settings}.xml $D/tallies_input/tallies.xml $D/tallies_run/
.venv/bin/python tools/tfm_a.py run --openmc-binary ~/git/noisedt-sim/openmc/bin/openmc --run-dir $D/tallies_run
.venv/bin/python tools/tfm_a.py export --statepoint $D/tallies_run/statepoint.150.h5 \
    --mesh-spec $D/tallies_input/tfm_a_mesh.json --run-info $D/tallies_run/tfm_a_run_info.json \
    --out-dir $D/export
```

An existing statepoint is re-exported without transport by naming its
binary, for example the 2026-10-01 re-export:

```bash
.venv/bin/python tools/tfm_a.py export \
    --statepoint 00runs/tfm_a/2026-10-01/tallies_run/statepoint.150.h5 \
    --mesh-spec 00runs/tfm_a/2026-10-01/tallies_input/tfm_a_mesh.json \
    --openmc-binary /usr/local/bin/openmc \
    --cross-sections /opt/OpenMC_DATA/endfb-vii.1-hdf5/cross_sections.xml \
    --out-dir 00runs/tfm_a/<fresh-dir>/export
```

This path works only while the named executable and its `libopenmc` have
not been rebuilt or reinstalled since the run, as with the stock 0.15.3
install here. Develop builds all report the same release triple and are
rebuilt in place, so for them use `run` and `export --run-info`.

`--no-h5` skips the HDF5 copy (npz only).

Shared provenance module (commit `45e7393`): `tools/tfm_a.py`,
`tools/tfm_b.py` and `tools/tfm_b_p3.py` take their provenance and I/O
helpers from `tools/tfm_provenance.py`. The module covers file and deck
hashes, timestamps, git and clone context, the `exporter` identity, the
`openmc` python package record, the executable and `libopenmc` record
above, the cross-section record, append-only refusal, atomic writes and
the round-trip diff. TFM-A output is unchanged: re-exporting the
2026-10-02 develop run reproduces its npz and h5. The TFM-B record
(`openmc_binary` in `run_info.json` and the export manifests, sections 10
and 11) now has the same executable fields as TFM-A, including
`version_string` and `mtime_local` for both the executable and
`libopenmc`. It also keeps the UTC `mtime` fields that the TFM-B
neutrality check compares. TFM-B run records written before `45e7393`,
which includes every P2/P3 run cited here, lack `version_string` and
`mtime_local`.

Git environment (since `525c935`, TASK-20261011-01 H3, backlog B95): the
module's read-only git queries (`git`, `git_returncode`; the clone
context, the `exporter` identity, and the code snapshot of
`tools/tfm_c.py`) keep `--no-optional-locks` and run without the caller's
`GIT_*` variables, so an exported `GIT_DIR`, `GIT_WORK_TREE`,
`GIT_INDEX_FILE`, or `GIT_COMMON_DIR` no longer overrides `-C <repo>`.
They keep `GIT_CEILING_DIRECTORIES`, which can only stop the repository
search. That exception was decided after the results:

- Preregistered rule: strip every `GIT_*`
  (`not k.startswith('GIT_')`).
- Result of that rule: the tests that set the ceiling, so that a
  `tmp_path` under the repository counts as outside one, failed:
  `tests/test_tfm_a.py::test_exporter_identity_outside_git_repo` and
  `test_t1a_fixture_tests_never_touch_a_sentinel_repository[A]`, `[B]`,
  and `[C]` in `tests/test_git_env_hygiene.py` (first H3 implementation,
  native kernel,
  `00runs/tmp/TASK-20261011-01/H3/implementer/1/logs/s1_tip_native.log`).
- Owner decision, 2026-10-12 (question Q-H3-1, option (c)): keep the
  ceiling variable.
- With it (the files of `525c935`), no suite node differs from the
  base `5566db5` on either kernel (5085 nodes; only the four records
  nodes that the card expects to fail until H5 fail):
  `s1_base_native.xml` against `s1_tip2_native.xml`, and the same for
  Haswell, same directory.

## 10. TFM-B P2 lifetime-moment export (`tools/tfm_b.py`)

TFM-B P2 (TASK-20261001-02) adds the clone's `LifetimeMomentFilter`
(`docs/TRIGA_OPENMC_TFM.md`, "TFM-B P2 status"): bin `n` weights a score
by `tau^n`, with `tau = p.lifetime()` the time since the particle left its
source site (the fission site in eigenvalue mode; restarted for (n,xn)
secondaries and split particles), using the collision estimator. Values
below come from the seed-1 export
`00runs/tfm_b_p2/2026-10-02/analysis_run/eig_seed1/export/manifest.json`
(`artifact_schema_version` 1, `kind` "eigenvalue export") unless another
artifact is named; `AR` = `00runs/tfm_b_p2/2026-10-02/analysis_run/`.

Reproducibility: the Perron solves of `analyze` and `pk-transient` use
dense LAPACK up to 400 states and ARPACK above that (the R1 and R2
meshes). Since `45e7393`, ARPACK starts from the ones vector, not from a
random vector. Analyses are therefore bitwise reproducible only at a fixed
thread count; other BLAS thread counts differ at round-off level
(`00runs/tfm_b_p3/2026-10-02/canonical/manifest.json` `threads.note`).
Gate criteria changed on 2026-10-02 (owner, after the results were known)
are re-evaluated in `00runs/tfm_b_p2/2026-10-02/gates_v2/` and
`00runs/tfm_b_p3/2026-10-02/gates_v2/` (`docs/TRIGA_OPENMC_TFM.md`, "TFM-B
gate redefinitions").

### 10.1 Arrays, axes and orientation

`tools/tfm_b.py export` writes `tfm_b_matrices.npz` and `.h5` (same keys)
and `manifest.json`. Orientation (`manifest["orientation"]`): matrices
`(dest, born)`; moment matrices `(moment n = 0..2, dest, born)`; delayed
moments `(moment, dest, born, family)` with families 1..6 on axis
positions 0..5; flat vectors `(dest,)` on the matrices' destination axis.
Every mesh axis uses the flat index `d = ix + nx*(iy + ny*iz)` of section
3. The OpenMC flat layout has the first filter slowest, e.g.
`((b*n + d)*6 + f)*3 + m` for `[MeshBorn, Mesh, DelayedGroup,
LifetimeMoment]`; `statepoint_mapping_check` rebuilds it and finds 0.0 for
every key. Standard deviations use the suffix `_std` (TFM-A uses
`_std_dev`).

| key (`_mean` / `_std`) | shape (seed 1) | tally, estimator |
|---|---|---|
| `nu_fission_mom`, `prompt_nu_fission_mom` | (3, 256, 256) | A: MeshBorn x Mesh x LifetimeMoment(2), collision |
| `delayed_nu_fission_mom` | (3, 256, 256, 6) | A: ... x DelayedGroup x LifetimeMoment(2), collision |
| `nu_fission_tl` | (256, 256) | A: MeshBorn x Mesh, track-length (cross-estimator check) |
| `absorption` | (256, 256) | A: MeshBorn x Mesh, track-length |
| `inverse_velocity` | (256,) | A: Mesh, track-length |
| `r1_nu_fission_mom`, `r1_prompt_nu_fission_mom` | (3, 1000, 1000) | R1: MeshBorn x Mesh x LifetimeMoment(2), collision |
| `r1_delayed_nu_fission` | (1000, 1000, 6) | R1: MeshBorn x Mesh x DelayedGroup, collision |
| `r2_nu_fission` | (2744, 2744) | R2: MeshBorn x Mesh (n = 0 only), collision |
| `r2_nu_fission_rowmom` | (3, 2744) | R2: Mesh x LifetimeMoment(2), summed over births |
| `ifp_time_num`, `ifp_beta_num`, `ifp_denom` | scalars | IFP scores, collision |
| `ifp_beta_num_by_family`, `delayed_nu_fission_global`, `decay_rate` | (6,) | DelayedGroup |

Also exported: `birth_fraction` (256,), `r1_birth_fraction` (1000,),
`r2_birth_fraction` (2744,), `decay_constant_per_s` (6,),
`k_combined_mean`/`_std`, and `mesh_dims`/`mesh_lower_left`/
`mesh_upper_right` with `r1_` and `r2_` variants. Meshes (`meshes`): A =
8x8x4 over [-90,90]^2 x [-40,40] cm (the TFM-A exchange mesh), R1 =
10x10x10 and R2 = 14x14x14 over [-26,26]^2 x [-40,20] cm (gate meshes).

### 10.2 Units and normalization

Units (`manifest["units"]`): `M_n` is the base score x s^n (n = 0, 1, 2)
per source neutron; `inverse_velocity` s per source neutron; `decay_rate`
1/s per source neutron; mesh coordinates cm. `decay_constant_per_s` =
`decay_rate_i / delayed_nu_fission_i` (the same events), the
production-weighted `lambda_i` in 1/s (`derived`).

The normalization is that of section 4, per total source neutron and joint
over births: `M_n[d, b] = s_b G_n[d, b]`. `birth_fraction` is
`s = rowsum(M0)/sum(M0)` of the total n = 0 matrix (stationarity), zero
outside active bins (`derived.birth_fraction`), and the fission matrix is
`G_n = M_n diag(1/s)` on the bins with `s_b > 0`. Seed 1 has 26, 627 and
1678 active birth bins on A, R1 and R2 and `sum(M0)` = 0.99495
(collision) against 0.99486 track-length and `k_combined` 0.99473 +/-
0.00101 (`quick_values`). The elementwise ratio `T[d, b] = M1[d, b] /
M0[d, b]` is the mean fission-to-fission time of element `(d, b)` in s;
`s_b` cancels in it.

### 10.3 Lambda_TFM and IFP Lambda_eff

With `G0 = M0 diag(1/s)` (total nu), `k_TFM` its Perron root (= `sum(M0)`
by construction) and `psi_dag` its left Perron vector on the active bins
(the importance of a neutron born in each bin),

`Lambda_TFM = psi_dag . rowsum(M1) / (k_TFM psi_dag . rowsum(M0))`,

with row sums over the birth axis (`AR/analysis/analysis.json`,
`definitions.lambda_TFM`). It is the fission-matrix analog of OpenMC's IFP
definition `Lambda_eff = S(ifp-time-numerator) / (S(ifp-denominator) *
k_combined)` (`definitions.lambda_IFP`): both weight the time to
fission-site creation by the importance of the produced neutrons (card
addendum D.1). The raw ratio `sum(M1)/sum(M0)` has neither the 1/k nor the
importance and is not comparable. Only row sums of `M1` enter, which is why
R2 tallies `r2_nu_fission_rowmom` instead of full moment matrices. The
type-blind delayed fraction is `beta_TFM = psi_dag . rowsum(sum_i D_i) /
psi_dag . rowsum(M0)` (`definitions.beta_TFM_typeblind`).

### 10.4 Mesh convergence

Seed 1, `Lambda_IFP` = 5.119e-5 s (single-run sd 7.28e-7 s;
`AR/analysis/gates.json` `G1.reference`, `G1.sd_IFP`):

| mesh | `Lambda_TFM` [s] | `Lambda_TFM/Lambda_IFP - 1` | source |
|---|---|---|---|
| A, 8x8x4 (exchange) | 5.508e-5 | +7.6% | `gates.json` `G1.diagnostics.exchange_mesh_A_bias` |
| 12x12x6 over [-27,27]^2 x [-40,20] cm | 5.218e-5 | +1.9% | `AR/sensitivity_analysis/analysis.json` `replicas[0].meshes.A` |
| R1, 10x10x10 | 5.181e-5 | +1.21% | `gates.json` `G1.value` |
| R2, 14x14x14 | 5.147e-5 | +0.53% | `G1.refinement_R2_vs_R1.value_R2` |
| R3, 20x20x20 | 5.137e-5 | +0.34% | `AR/sensitivity_analysis/analysis.json` `replicas[0].meshes.R2` |

The excess falls monotonically as the importance is resolved. R1 passes the
primary gate (z = 0.83). The original R2 - R1 refinement sub-check, a
1-sigma rule, fails (2.0 sigma; paired replica-mean R2 - R1 = -3.04e-7
+/- 1.1e-8 s): R1 is not converged within its 0.34% statistical sigma.
On 2026-10-02, after these results were known, the owner replaced that
rule with a 1% relative limit. R1 passes it: the R1 -> R2 change is
-0.670% on seed 1 and -0.589% as paired replica means
(`00runs/tfm_b_p2/2026-10-02/gates_v2/analysis/gates.json`
`G1.refinement_R2_vs_R1.relative_change`,
`.paired_replica_mean_relative_change`; `G1.pass` true). A Richardson
extrapolation from R1 and R2 (order 2) gives -0.18% (diagnostic). Use a
refined mesh for Lambda; the 8x8x4 exchange mesh (decision 5) carries a
+7.6% Lambda bias.

### 10.5 Kernel shape: R (diagnostic) and the kernel-form finding

`R = M0 M2 / (2 M1^2)` is 1 for a pure exponential time kernel. Globally
R = 4.72 +/- 0.07 (replica mean and sd; `gates.json`
`G3.per_mesh.A.R_total_global`). Per element on A, seed 1, the two
elements with R relative error below 5% (14% of the production) have R
1.27-1.30 (`G3.per_mesh.A.per_element_prompt_primary.R_rel_error_lt_5pct`);
selected on the replica spread instead, five elements (20% of the
production) span 1.39-5.20, median 3.66 (`per_element_replica_spread`).
R is a diagnostic only, never pass/fail.

The kernel form is decided by the fixed-source time-dependent check
(`AR/fixed_source_check/fixed_source_check.json`, `kernel_adequacy`):
against the binned transfer function over 0.1-1e4 rad/s, the per-element
exponential kernel with mean `T = M1/M0` reaches a maximum complex relative
error of 14.2% globally and 2.6% for the dominant element (both at 1e4
rad/s); the moment-matched gamma kernel `(1 + i omega theta)^(-kappa)`,
`kappa = M1^2/(M0 M2 - M1^2)`, is worse (22.6% and 7.0%). (Corrected
in section 12.7: this open-loop ranking at 1e4 rad/s does not hold in
the band, and the raw uniform-in-bin binned kernel is not a reference;
the M1-matched `binned_moment` kernel is.) The
binned kernel is the reference time distribution:
`fixed_source_kernel.npz` holds `A_mean`/`A_std` `(dest, born, time
bin)` on mesh A (nu-fission per source neutron produced in
`[t_j, t_j+1)` after a t = 0 birth; `edges_A_s`, 72 edges), `M_mean`
`(moment, dest, born)`, the global histogram `hist_B_mean` (`edges_B_s`,
322 edges) and `time_bin_moments_B_mean` `(moment, time bin)`.

For receivers that build elementwise exponential kernels: the prompt
renewal model `rho_dom(G0p ./ (1 + alpha T_p)) = 1` has a pole at
`-1/T_p[d, b]` for every element, and its dominant root lies above the
slowest element's pole. On R1 that element (max `T_p` 9.66e-3 s, 5.0e-7
of the production) puts the pole at -103.5 /s, so the model has no root
near the bulk prompt mode (`gates.json` `G2.per_mesh.R1.prompt_alpha_diagnostics`).
Since 2026-10-02 (owner) this renewal root is only a diagnostic
(`renewal_root_diagnostic`). G2 is now the point-kinetics alpha
`(rho - beta_eff,TFM)/Lambda_TFM` from the TFM's own parameters, compared
with `alpha_PK(IFP)` (`docs/TRIGA_OPENMC_TFM.md`, "TFM-B gate
redefinitions").

### 10.6 Phase convention of F(omega)

Per section 2 (`exp(+i omega t)`, `s = i omega`), a delay `t` multiplies
an amplitude by `exp(-i omega t)`. The fixed-source check computes the bin integral
`F(omega) = sum_j A_j (exp(-i omega t_j) - exp(-i omega t_{j+1}))
/ (i omega (t_{j+1} - t_j)) / sum_j A_j`, uniform density inside each
bin, with the midpoint limit `exp(-i omega (t_j + t_{j+1}) / 2)` for
`|omega (t_{j+1} - t_j)| <= 1e-8`, and records that sentence in
`kernel_adequacy.convention`. TFM-B exports written before this change
carry the earlier point-sample sentence
`F(omega) = sum_j A_j exp(-i omega t) / sum_j A_j` and are still
accepted by the reader. TFM-C's records still carry the earlier
point-sample sentence, although its binned kernels are uniform within
each bin. The phase sentence is unchanged: a causal kernel lags, the exponential
kernel of mean `T` is `1/(1 + i omega T)`, i.e. `1/(1 + s T)`, the same
form as the `1 + alpha T_p` denominators of the renewal model and the
`sT/(1 + sT)` one-bin inhour form (`AR/pk_transient/pk_transient.json`,
`model_form`).

## 11. TFM-B P3 born-type export (`tools/tfm_b_p3.py`)

TFM-B P3 (TASK-20261001-02) adds the clone's `DelayedGroupBornFilter`
(`docs/TRIGA_OPENMC_TFM.md`, "TFM-B P3 status"). Its bin is the birth type
of the scoring neutron, read from `ParticleData::delayed_group_born()`,
which is set from the source site in `Particle::from_source()`. (n,xn)
secondaries and weight-window split copies count as prompt-born. Values
below come from the seed-1 export
`00runs/tfm_b_p3/2026-10-02/analysis_run/eig_seed1/export/manifest.json`
(`artifact_schema_version` 1, `kind` "eigenvalue export", `phase` "TFM-B
P3") unless another artifact is named; `AR3` =
`00runs/tfm_b_p3/2026-10-02/analysis_run/`. The export also carries every
P2 array of section 10 on meshes A and R1; R2 is not tallied in P3. These
exports were written by uncommitted working versions of the tool. Re-export
with the committed tool reproduces every npz/h5 file bitwise (65 of 65
arrays per seed; `00runs/tfm_b_p3/2026-10-02/reprov/manifest.json`
`per_seed.<N>.export_npz`, `.export_h5`). The P3 record of reference for
the analysis is `00runs/tfm_b_p3/2026-10-02/canonical/`
(`docs/TRIGA_OPENMC_TFM.md`, "Tool provenance").

### 11.1 Born-type axis and arrays

Born type `t` (`orientation.born_type`): **axis index 0 = prompt-born,
1..6 = born from delayed family 1..6**. The index is the family number
itself, unlike the family axis of section 6, where position `f = 0..5`
holds family `f + 1`. The born-type arrays put `born_type` first
(`orientation.axes`); mesh axes use the flat index of section 3, and
matrices are `(dest, born)`. The OpenMC flat layout has the first filter
slowest, `((t*n + b)*n + d)*6 + f` for `[DelayedGroupBorn, MeshBorn, Mesh,
DelayedGroup]`; `statepoint_mapping_check` and `statepoint_reader_cross_check`
find 0.0 for every key, and the npz/h5 round trip is exact
(`round_trip`).

| key | axes | shape A / R1 | tally (collision estimator) |
|---|---|---|---|
| `bt_nu_fission_mean`/`_std`, `bt_prompt_nu_fission_mean`/`_std` | (born_type, dest, born) | (7, 256, 256) / (7, 1000, 1000) with `r1_` prefix | DelayedGroupBorn x MeshBorn x Mesh, `nu-fission`, `prompt-nu-fission` |
| `bt_delayed_nu_fission_mean`/`_std` | (born_type, dest, born, family) | (7, 256, 256, 6) / (7, 1000, 1000, 6) | ... x DelayedGroup(1..6), `delayed-nu-fission` |
| `bt_birth_fraction` | (born_type, dest) | (7, 256) / (7, 1000) | derived |
| `bt_transfer_nu_fission` | (born_type, dest, born) | (7, 256, 256) / (7, 1000, 1000) | derived |
| `bt_column_status` (int8), `bt_column_rel_error` | (born_type, born) | (7, 256) / (7, 1000) | derived |
| `bt_absorption_mom_mean`/`_std` | (born_type, moment, dest, born) | (7, 3, 256, 256), A only | DelayedGroupBorn x MeshBorn x Mesh x LifetimeMoment(2), `absorption` |
| `r1_delayed_nu_fission_rowmom_mean`/`_std` | (moment, dest, family) | (3, 1000, 6), R1 only | Mesh x DelayedGroup x LifetimeMoment(2), `delayed-nu-fission` |

Consistency (`born_type.<mesh>.checks`): summed over born type, the
arrays reproduce the P2 `nu`, `prompt` and `delayed` tallies to at most
2.6e-15 relative (the exporter refuses above 1e-9), and the R1 row moments
of order 0 reproduce the R1 delayed row sums to 1.6e-14.

### 11.2 Birth fractions, per-type transfers and column status

Normalization is that of sections 4 and 10.2, per total source neutron and
joint over the birth bin and the birth type: `M^(t)[:, b] = s^(t)_b
G^(t)[:, b]` (`normalization_basis`, `derived`).

- Per-type birth fractions (`derived.bt_birth_fraction`):
  `s^(i)_d = sum_{j,b} M_i^(j)[d, b] / sum(M)`. Here `M_0` is `nu-fission
  - sum_f delayed-nu-fission_f`, the prompt-born sites, and `M_i` is the
  family-i `delayed-nu-fission`. By stationarity, the type-i births of the
  next generation are the type-i sites banked by this one. The fractions
  sum to 1 over `t` and `d` (`checks.birth_fraction_sum`). The delayed-born
  share is 0.006464 on both meshes (`quick_values.delayed_born_birth_share`),
  the unweighted delayed fraction.
- Per-type transfer (`derived.bt_transfer_nu_fission`):
  **`G^(t) = M^(t) diag(1/s^(t))`** on the columns with `s^(t)_b > 0`, and
  0 elsewhere. Its units are neutrons produced in `dest` per type-t birth in
  `born` (`units.bt_transfer_nu_fission`). `G^(j)` for `j = 1..6` is the
  per-family delayed *emission* matrix of card addendum E (production per
  neutron emitted by family j). The family-resolved *production* of
  type-i births by type-j births is `bt_delayed_nu_fission[j, :, :, i-1]`
  (with `diag(1/s^(j))` for the per-birth form).
- Column status (`derived.bt_column_status`), per born type and birth bin:
  `0` none (no births, no tallied production); `1` sampled (`s > 0` and
  tallied production > 0); `2` empty (`s > 0` but no tallied production);
  `3` dropped (tallied production but `s = 0`, i.e. births not from fission
  production such as (n,xn) secondaries; dropped as in P2).
  `bt_column_rel_error` is `sqrt(sum_d std^2) / sum_d mean` of the
  nu-fission column, without covariance, and -1 where nothing was tallied.
  `expected_histories` is
  `s^(t)_b x n_particles x n_realizations x generations_per_batch`. The last
  factor is 1 in all runs so far; the text in the export manifest leaves it
  out.

Seed-1 column status (sampled / empty; `born_type.<mesh>.column_statistics`,
no dropped columns; 26 and 627 columns with births on A and R1):

| mesh | prompt | f1 | f2 | f3 | f4 | f5 | f6 |
|---|---|---|---|---|---|---|---|
| A | 26 / 0 | 15 / 11 | 25 / 1 | 25 / 1 | 26 / 0 | 25 / 1 | 18 / 8 |
| R1 | 626 / 1 | 167 / 460 | 434 / 193 | 419 / 208 | 519 / 108 | 435 / 192 | 266 / 361 |

### 11.3 Empty-column policy

Empty columns are **kept at zero, never filled** (`AR3/analysis/analysis.json`
`definitions.empty_columns`; `tools/tfm_b_p3.py` module docstring).
`s^(j)_b` comes from the well-sampled production rows, so each column
`M^(j)[:, b] / s^(j)_b` is an unbiased estimate even when the expected
number of type-j histories born in `b` is much less than one, as for most
delayed-family columns on R1. A zero column is a legitimate realization,
and the sampled columns carry the compensating `1/s` weight. Filling empty
columns with a pooled transfer double counts: the docstring reports
+53% on pooled and +120% on family beta in a test on a 6e4-history run.
Importance-weighted sums over columns, such as `beta_TFM` and
`Lambda_TFM`, are linear in the columns and stay unbiased.

For receivers: do not fill, smooth or renormalize empty columns. Read
`bt_column_status` before using a column element by element. Use the
pooled born types or mesh A where per-column accuracy matters, because
individual delayed-family columns on R1 are mostly zero-or-one-history
realizations (`docs/TRIGA_OPENMC_TFM.md`, "Delayed-born column
statistics").

### 11.4 Absorption per birth and absorption time moments (mesh A)

`bt_absorption_mom[t, m, d, b]` is the absorption rate in `d` (collision
estimator) by neutrons born in `b` with born type `t`, weighted by
`tau^m`, with `tau` the time since birth. It is per total source neutron,
in absorptions x s^m per source neutron (`score_semantics.bt_absorption_mom`,
`units.bt_absorption_mom`).

- Absorption per type-t birth: `A_m^(t) diag(1/s^(t))`, with the same
  normalization and the same `s^(t)` as the production transfer.
- **`A_1/A_0` elementwise is the mean time from birth to absorption [s]**,
  and `A_2/A_0` its second moment [s^2]. They are undefined where
  `A_0 = 0`.
- Summing over `t` gives the type-blind absorption matrix (collision
  estimator). Its total is 0.99986 of the P2 track-length `absorption`
  total (`born_type.A.absorption.sum_collision_over_P2_tracklength`).

Seed-1 summaries (`born_type.A.absorption`; per birth = total type-t
absorption / `sum_d s^(t)_d`; mean time = `sum A_1^(t) / sum A_0^(t)`):

| type | prompt | f1 | f2 | f3 | f4 | f5 | f6 |
|---|---|---|---|---|---|---|---|
| absorption per birth | 0.9879 | 0.9762 | 1.0409 | 1.0010 | 1.0286 | 1.0690 | 1.0020 |
| mean time to absorption [s] | 1.372e-4 | 7.91e-5 | 1.082e-4 | 1.440e-4 | 1.124e-4 | 1.197e-4 | 1.076e-4 |

Semantics are for **interpolation-model use only**. These arrays are not
gated and enter no P3 result, and no interpolation model is built here
(TFM-C/WP5 scope). The restart of `tau` and the prompt-born assignment for
(n,xn) secondaries and split copies (section 10; clone limitation) apply
unchanged. The delayed-family values rest on the sparse columns of 11.2.

### 11.5 Type-resolved beta and Lambda inputs

`beta_TFM,resolved` and `Lambda_TFM,resolved` (definitions in
`AR3/analysis/analysis.json` `definitions` and `docs/TRIGA_OPENMC_TFM.md`,
"Type-resolved operator and groupings") use the left Perron vector of
`K[i<-j] = M_i^(j) diag(1/s^(j))` over the grouped born types, the type-i
production rows, and their time-moment rows: P2 `delayed_nu_fission_mom`
on A, and `r1_delayed_nu_fission_rowmom` on R1, with the type-0 row equal
to the total minus the delayed rows. The `blind` grouping reproduces the
P2 type-blind `beta_TFM` and `Lambda_TFM` of section 10.3 to 4.4e-16 on
R1 (`replicas[0].resolved.R1.blind_vs_P2_*`). With the `pooled` grouping,
the operator is the 2x2 prompt/delayed block matrix of Laureau et al.
(NSE 199 (sup1) 2025, Eq. (2), p. S349), and `beta_TFM,resolved` has the
form of their `beta_eff`. Their `l_eff` uses the prompt-to-prompt block
only and no 1/k. The comparison is in `docs/TRIGA_OPENMC_TFM.md`,
"Methodology alignment with Laureau/CNRS OpenMC TFM".

### 11.6 Born-type moment arrays (`--tally-set p3bt`, TASK-20261121-03 P1a)

Opt-in arrays of `tools/tfm_b_p3.py` (`BT_EXPORT_MAP`); absent under the
default `p3`. The born type `t` follows 11.1 (0 = prompt-born, 1..6 =
delayed family 1..6). The moment axis `m` is the `LifetimeMoment(2)` order
0..2 (weight tau^m, tau the time since birth, per total source neutron).
The OpenMC filter order is `[DelayedGroupBorn, MeshBorn, Mesh, (DelayedGroup,)
LifetimeMoment]` (`BT_TALLIES`: `bt_mom` 51 and `bt_del_mom` 52 on A,
`r1_bt_mom` 61 on R1); the exporter transposes it to the layout below.

| key (`_mean`/`_std`) | axes | shape A / R1 |
|---|---|---|
| `bt_nu_fission_mom`, `bt_prompt_nu_fission_mom` | (born_type, moment, dest, born) | (7, 3, 256, 256) / `r1_` prefix, (7, 3, 1000, 1000) |
| `bt_delayed_nu_fission_mom` | (born_type, moment, dest, born, family) | (7, 3, 256, 256, 6), A only |

Check: the sum over born type of each array reproduces `nu_fission_mom`,
`prompt_nu_fission_mom`, `delayed_nu_fission_mom`, `r1_nu_fission_mom` and
`r1_prompt_nu_fission_mom` (`BT_SUM_REFERENCE`) per moment, as the largest
absolute difference over the largest absolute value of that moment's
reference. The manifest records it as `bt_moment_sum_check` against the
tolerance 1e-12 (`BT_SUM_RTOL`); it is recorded, not a refusal. This
layout agrees with a statepoint written by the cluster build (mapping 0.0,
worst sum 9.61e-16; P1a T-2 and T-3, worker smoke not of record,
`docs/TRIGA_OPENMC_TFM.md`, "Paper-H limits (TASK-20261121-03 P1a)").

## 12. TFM-C kernel conventions (`msrnoise.tfm`)

TFM-C (card TASK-20261002-02) reads the TFM-B exports of sections 10 and
11 into the package `msrnoise.tfm`, builds the born-type kinetics operator
and solves for the frequency-domain kernel. This section fixes the
conventions of that kernel for receivers and for the WP5 exchange: axes and
units, normalization, the forcing modes and the observables, the two
parameter conventions, the kernel representations, the born-type
independence assumption, the traps a receiver meets, a notation map to
the WP5 collaborators' TFM papers (12.8) and the definitions of the WP5
comparability quantities (12.9, TFM-C P8). The implementation and the TRIGA
results are in `docs/TRIGA_OPENMC_TFM.md`, "TFM-C status" (P1-P5); the case
files and keys in `docs/reference/tfm.md`, "TFM kernel cases". Values quoted from the
P5 TRIGA runs refer to `00runs/tfm_c/2026-10-04/p5-r5/{A,R1}/manifest.json`
and its `evidence/attribution/` (local, gitignored; the arrays equal those
of `p5-r3` and `p5-r4` bitwise). The committed tool
`tools/tfm_c_attribution.py` reproduces that attribution evidence
(`00runs/tfm_c/2026-10-05/attribution-p5-r5/`; `docs/TRIGA_OPENMC_TFM.md`,
P5, "From `p5-r5` to `p5-r6`").

### 12.1 Kernel axes, layout and units

- **Layout.** `K[omega, detector, mode]`: the response of a detector to a
  unit-amplitude perturbation mode (`tfm.solve`, `Response.K`). It is the
  layout of `spectra.propagate_csd` (`K[f, detector, source]`). A replica
  set adds a leading axis: the `run_tfm` npz holds
  `K[replica, omega, detector, mode]`, with the axis names in `axes`.
  `tfm.to_mpact_layout` returns `[omega, j, r]` (j = mode, r = detector,
  the `mpact.noise_kernel` layout) by an explicit transpose and carries the
  axis names; never transpose by position.
- **Harmonic convention.** `exp(+i omega t)`, `s = i omega` (section 2),
  omega in rad/s. The public API refuses omega <= 0, non-finite and empty
  grids. The reporting grid `REPORTING_OMEGA` has 61 log points over
  1e-2..1e4 rad/s; the 13 preregistered gate omegas are every fifth of
  them, located by value.
- **Units.** Everything is per unit steady total birth rate (x0 sums to
  1). Each mode and detector declares its unit, carried in
  `Response.units` and in the manifest's `axes`.
  - Modes: `source`, prompt-born births/s; `production_scaling`, the
    relative change eps of the production of the scaled types;
    `absorption`, eps = delta Sigma_a/Sigma_a.
  - Detectors: births/s, neutrons produced/s, or absorptions/s, under
    `normalize='absolute'`; relative to the detector's own steady value
    under `'own'`.
  - K is complex and dimensioned as detector unit per mode unit. A
    detector's electronics response multiplies it only when asked for.

### 12.2 States and normalization

- **Inputs.** The TFM-B matrices are joint, per total source neutron
  (sections 4, 10.2 and 11.2): `M^(t)[d, b] = s^(t)_b G^(t)[d, b]` for born
  type t (0 prompt-born, 1..6 born from delayed family 1..6). Production
  types are i = 0 (nu-fission minus the delayed production, clipped at 0)
  and i = f, the delayed family f.
- **Per-birth transfer.** `G = M diag(1/s)` on the columns with births.
  Status-3 columns (tallied production, no births) are dropped, as in
  TFM-B.
- **States** are `(g, d)`: births of birth group g in mesh bin d, group
  major. The grouping maps born types to groups: `blind` (one group),
  `pooled` (prompt-born, delayed-born; the primary) or `family` (prompt-born
  and the six families). Mesh A pooled has 52 states, R1 pooled 1254 and
  R1 family 4389.
- **Operator.**
  `K(s)[(g(i), d), (h, b)] = (1/k) sum_i H_i(s) G_i^(h)[d, b] F_i[d, b](s)`,
  with `H_0 = 1`, `H_f = lambda_f/(lambda_f + s)` (precursors emit in the
  bin where they are born; zero flow; section 13 gives the flowing form)
  and F_i the element flight kernels (12.5).
- **Critical normalization** (`normalization='critical'`, the default):
  k is the computed Perron root of `K0 = K(0)`, as the two-sided Rayleigh
  quotient of the computed vectors. It is never `sum M`. The two agree only
  without status-3 columns; `k/sum M - 1` is recorded and is -3.654e-8 and
  -2.113e-7 on mesh-A seeds 4 and 5 and -1.826e-7 on R1 seed 5 (P5,
  `identity_k`). `'none'` divides by 1 (identity tests).
- **Perron vectors.** x0, the steady births, sums to 1; psi, the left
  vector (importance of a birth), is scaled to `psi^T x0 = 1`.
- **Absorption per birth** (`bt_absorption_mom`, mesh A only) is a
  transport property and is not divided by k; the critical normalization
  rescales production only.

### 12.3 Forcing modes and observables

Response, per omega:
`K[omega, det, mode] = R_det(s) (I - K(s))^-1 q_mode(s) + direct(det, mode, s)`.
`q_mode` is a source of real births, so `(I - K(s))^-1 q_mode` are the
real births the perturbation causes.

| mode | perturbation | real-birth source `q(s)` | direct term | status |
|---|---|---|---|---|
| `source` | external prompt-born births; default shape the prompt-born part of x0, normalized to unit rate | the shape itself | none | physical |
| `production_scaling` (nu) | production of the scaled types in bin d times `1 + eps w[d]`, at the fission instant | `eps sum_i H_i(s) w o P_i`, `P_i = G_i x0/k` | `eps sum_i w o P_i` on production detectors | physical; the default nu forcing |
| `absorption`, closure B | `Sigma_a -> Sigma_a (1 + eps w[d])`; each removed neutron's future replaced by a fictitious negative birth at the absorption site | first generation of the fictitious births, `K(s) q_B` | their production or absorption, `R(s) q_B`, and the extra absorptions | exact in 1-G only; no TRIGA absorption kernels (OD-2) |
| `births_scaling_tfmb_step` | the TFM-B step model | `eps w o x0` | | flagged; regression only |
| `kernel_scaled` | | `eps w o K(s) x0` | | flagged; regression only |

- A region multiplies the weights by its mask without renormalizing, so
  the regional modes of a partition sum to the uniform mode (P5 gates this
  at 1e-13 on the TRIGA axial halves: 1.6e-15).
- **Observables.**
  - `births`: real births, the prompt and delayed emission plus any
    external source. Closure B's fictitious births are excluded.
  - `production`: neutrons produced at the physical fission instant, every
    production type through its element flight kernel
    (`delayed_production='fission'`, the default). The P2a counting
    (`'kinetics'`, delayed production at the birth instant under
    `delayed_kernel='instantaneous'`) is an explicit opt-in for TFM-B
    parity.
  - `absorption`: absorptions in the region's bins with a two-moment
    kernel per element, only where the export carries `bt_absorption_mom`
    (TFM-B P3 mesh A).
- **Point-kinetics references.** With
  `D(s) = s Lambda + sum_f beta_f s/(lambda_f + s)` and
  `N(s) = 1 - sum_f beta_f s/(lambda_f + s)`, each mode/detector pair has
  one matched form (`compare.PK_FORMS`): source `(1 + s Lambda)/D` on
  births and `1/D` on production; nu `N (1 + s Lambda)/D` and
  `(1 + s Lambda)/D`; closure B `-N/D` and `-1/D`. Regional modes use the
  worth-weighted forms (P4). `parameters: tfm_own` takes `beta_f^op` and
  the `Lambda_c^op` of the kernel used (12.4); `ifp` takes
  `Lambda_c,IFP = k_combined Lambda_IFP` and the IFP family fractions.

### 12.4 The two parameter conventions

- **P3 convention**, for identity with the TFM-B record
  (`tools/tfm_b_p3.resolved_parameters`; sections 10.3 and 11.5): beta
  over the operator's active columns, birth-fraction weighted;
  `Lambda_TFM = psi . rowsum(M1)/(k psi . rowsum(M0))` from the moment rows
  summed over all births, status-3 included. It divides by k like OpenMC's
  IFP `Lambda_eff`.
- **Operator convention**, for the residue and PK:
  `beta_f^op = psi^T G_f x0/k` and
  `Lambda_c^op = psi^T (sum_i G_i o T_i) x0/k`, with `T_i` the declared
  means of the kernel actually used and `o` the elementwise product.
  `Lambda_c^op = k Lambda_TFM` when x0 is proportional to the birth fraction
  and the kernel means are the eigenvalue element means.
- **Low-frequency residue.** `psi^T K1 x0 = Lambda_c^op + sum_f
  beta_f^op/lambda_f`, with `K1 = -dK/ds(0)`. On TRIGA the delay part is
  99.93% of it, so the residue alone tests Lambda more loosely by a factor of about 1400; V6 gates the two parts separately (TRIGA doc, P5).
- **Measured on TRIGA** (P5, `parameters.<label>[].parameters.difference`):

  | | mesh A, seeds 1-5 | R1, seeds 1-5 |
  |---|---|---|
  | `beta^op/beta^p3 - 1` | 0, 0, 0, -3.45e-9, -2.74e-8 (status-3 on seeds 4 and 5) | <= 2.2e-16 on seeds 1-4, -6.59e-8 on seed 5 |
  | `Lambda_c^op/(k Lambda_TFM) - 1`, eigenvalue-moment kernels | 3.42e-8 to 9.42e-8 | 2.9e-10 to 2.62e-7 over five operators |
  | `Lambda_c^op` with `binned_moment>two_moment` over `two_moment` - 1 | +0.145%, +0.877%, +0.393%, +0.781%, +0.528% | (no binned kernel on R1) |

- Both conventions, and their difference, are in every manifest.
- Against IFP, compare `Lambda_c` with `k_combined Lambda_IFP` (the
  `ifp` PK adapter does this) or `Lambda_TFM` with `Lambda_IFP`, never
  `Lambda_c` with `Lambda_IFP`.

### 12.5 Kernel representations, policy and shape source

Each element kernel F gives `F(s)` (exactly 1 at s = 0), a
cancellation-free `1 - F(s)`, declared moments M0..M2, its mean `-F'(0)`
and a validity flag (`kernels.py`; TRIGA doc, P2a).

| form | definition | role |
|---|---|---|
| `exponential` | `1/(1 + sT)`, `T = M1/M0` | diagnostic only |
| `gamma` | `exp(-log1p(s T c2)/c2)`, `c2 = M0 M2/M1^2 - 1` | diagnostic |
| `two_moment` | balanced-means H2 where `c2 >= 1`, gamma where `tau < c2 < 1`, pure delay `exp(-sT)` where `\|c2\| <= tau`, refused below `-tau` (`tau = 64 eps`, or `64 eps kappa` for difference-derived moments) | default from eigenvalue moments; R1 primary |
| `binned` | raw fixed-source histogram, uniform in each time bin | diagnostic; **not a reference** (12.7) |
| `binned_moment` | the histogram with one linear in-bin tilt per element so the mean equals the run's tallied M1/M0 (`\|a\| <= 1`, clipped and flagged beyond); M2 not matched | mesh-A primary (`binned_moment>two_moment`) |
| `binned_shift` | the histogram shifted to the tallied mean | diagnostic; tilt minus shift is the binning-shape systematic |
| `instantaneous` | `F = 1` | `delayed_kernel` parity switch |
| `exact` | a matrix-valued callable | manufactured cases (V5) |

- **Policy** `'a>b'`: each element takes the first form available to it.
  Binned forms need the element's fixed-source histogram and a positive
  fixed-source M0 and M1. With a binding the default is
  `binned_moment>two_moment`: elements without a fixed-source tally use
  `two_moment` from the eigenvalue moments (1.2e-5 to 1.9e-5 of the
  mesh-A production; swapping that fallback for `exponential` moves K by
  at most 3.17e-5). Without a binding it is `two_moment`.
- **Binned kernels** come from the fixed-source run's total production,
  so they are type-blind: all production types share them. The TFM-B P2
  fixed-source kernel has 72 time edges, `[0, 1e-8, ..., 0.1]` s: a first
  bin `[0, 1e-8)` s, then 70 log bins at 10 per decade. P7 keeps these
  edges (owner, 2026-10-04).
- **Kernel replica sets** (since TFM-C P7b3). A binding may be a set of
  fixed-source kernels from independent runs of one source, build,
  mesh, time edges and tally layout. Its point kernel is the pooled
  kernel: the histories-weighted mean of the kernels' tallies, the plain
  mean for the equal histories a set requires. The spread of the
  kernels' replica means, `se_ker = |Kbar_1 - Kbar_2|/2` for two
  kernels (in general `sqrt(sum_k |Kbar_k - mean|^2/(n (n - 1)))`),
  enters the uncertainty band in quadrature with the replica
  se. The point estimate and the claim band stay on replica means
  (owner, 2026-10-06; TRIGA doc, P7b3). A cross mesh can have its own
  binding, `reporting.cross_mesh.fixed_source`.
- **Jackknife kernel term** (opt-in, `fixed_source.kernel_term:
  jackknife`, TASK-20261121-03 P1c; default `spread`). For `n >= 3`
  kernels let `K_(-j)(omega)` be the replica-mean primary solved with the
  pooled kernel of the set without kernel j. Then
  `se_ker(omega) = sqrt((n-1)/n sum_j |K_(-j) - mean_j K_(-j)|^2)`.
  The band half-width stays `k sqrt(se_rep^2 + se_ker^2)` plus
  `|K_pooled-matrix - K_replica-mean|` above 100 rad/s, as before. `n = 2`
  is refused (`ConfigError`): the jackknife of two kernels equals the
  spread and carries no held-out information (criterion L-4 of card
  TASK-20261121-03 P1c, preregistered). Bands of record made before P1c
  use `spread`.
- **Held-out halves, KT-2** (reported with the jackknife, not judged by
  the library). For every split of the `n` kernels into two halves of
  `n/2` (even `n`; three splits for `n = 4`), `K_H` is the replica-mean
  primary with the pooled kernel of the half. Per observable (detector,
  mode) the statistic is the fraction of grid points with
  `omega > 100 rad/s` (strict) where `|K_H1 - K_H2| <= 4 se_ker`, with
  the whole set's jackknife `se_ker` (the factor 4 is 2 sd of the half
  difference, sd = 2 `se_ker`). A split meets the test where the
  fraction is at least 0.9. The constants `KT2_OMEGA_MIN_RAD_S`,
  `KT2_K`, `KT2_FRACTION` are in `tfm/uncertainty.py` and recorded with
  the statistic (npz `kernel_set_half_K`, `kt2_fraction`, `kt2_meets`;
  manifest `reporting.kernel_set.kt2_halves`). The reported
  `max_ratio_above` is the largest `|K_H1 - K_H2| / se_ker` above the
  cut, with 0/0 taken as 0 and x/0 (x > 0) as infinity, the rule of the
  record's `_safe_max_ratio`; an all-zero kernel gives 0, not infinity.
- **Common support** (diagnostic SD-1, `fixed_source.support: common`;
  default `own`). Every kernel of the set, the pooled kernel and the
  leave-one-out and half pools are restricted to the elements sampled in
  all kernels (positive `sum A`, M0 and M1); the other elements take the
  policy's fallback. The manifest records the elements in the
  common support and `per_kernel_elements`, the elements each kernel
  samples.
- **Shape source.** `shape_source='pooled'` (the default for a replica
  set) takes c2 and tau from the pooled replica moments, and the
  leave-one-out pooled moments in the jackknife; `'own'` uses each run's
  moments. T and the element weights always come from the replica itself.
- **Delayed kernel.** `delayed_kernel='element'` (default): delayed
  production carries the element kernel. On R1, which has no per-family
  delayed element moments, all families share the family-summed kernel
  derived as `r1_nu_fission_mom - r1_prompt_nu_fission_mom` (clipped at
  0; kappa up to 339.5). `'instantaneous'` is kept for TFM-B parity.

### 12.6 The born-type independence assumption

- **Statement.** By default (`operator.born_kernels: independent`) the
  production kernel `F_i[d, b]` does not depend on the born type h of
  the birth (`operator.BORN_TYPE_ASSUMPTION`; recorded in the manifest as
  `born_type_independence_assumption`). Exports without born-type
  production moments cannot do otherwise, so a delayed-born neutron is
  given the flight-time distribution of the element's total production.
  Since TASK-20261121-03 P1c the assumption is optional, and the manifest
  records it only under `independent`; under `resolved` the key holds
  `null` and a `born_kernels` key is added (see "Born-group kernels"
  below). With `grouping: blind` the assumption stands: its key is kept
  and `born_kernels` records that `resolved` is identical to
  `independent`.
- **Evidence that it is approximate.** The born-type absorption mean
  times differ: 7.9e-5 to 1.44e-4 s for the delayed-born types against
  1.372e-4 s for prompt-born (section 11.4). The WP5 collaborators'
  figures also show delayed-born time kernels that differ from the
  prompt-born ones (card execution record, 2026-10-04).
- **Size on TRIGA, closed loop** (P5 register entry
  `born-type-independence`, match `{comparison: none}`; restated in
  `3a48918`, REV-dccc277-02).
  - A born-type error shifts the generation time by delta = (delayed-born
    birth share 0.646%) x (importance ratio 1.103) x (prompt-born minus
    share-weighted delayed-born mean absorption time, 2.18e-5 s) =
    1.55e-7 s; the absorption times stand in for the production flight
    times. Through the matched PK forms this moves K by 0.14%, 0.18% and
    0.30% on R1 in 1e1..1e2, 1e2..1e3, and 1e3..1e4 rad/s, and by 0.28%
    in the top decade on A. The committed tool takes the share from the
    exports (0.0064638, not the rounded 0.00646): delta and these values
    rise by 0.059%, unchanged at this precision.
  - The bound from the full spread of those mean times (about 6e-5 s,
    delta = 4.2e-7 s) gives 0.39%, 0.50%, and 0.81% on R1
    (`00runs/tfm_c/2026-10-04/p5-r5/evidence/attribution/born_type_closed_loop.json`).
  - It shifts only the mean generation time, so it acts on absolute
    comparisons such as PK with IFP parameters; the TFM's own PK follows
    `Lambda_c^op`, so a TFM-against-own-PK comparison is insensitive to it
    to first order.
  - The earlier open-loop statement, "`0.0065 omega dt`, 4e-4 at
    1e3 rad/s", was below the closed-loop effect of the same
    6e-5 s spread at 1e3 rad/s by a factor of about 19 (P5 review, round 1).
- **Removing it** needs born-type-resolved production moments. TFM-B P3
  tally set `p3bt` and the MSRE tally set `full-bt` (P1a, P1b) tally
  them; the readers below declare their arrays.

**Born-group kernels** (`operator.born_kernels: resolved`; TASK-20261121-03
P1c). Born types are grouped as the operator's `grouping` says (a born
group h is a set of born types). For production type i the element
kernel becomes `F_i^(h)[d, b]`, one per born group:

1. The mean (M0, M1) comes from the replica's own slice of group h: the
   sum of the group's born types of the born-type moments that the policy
   reads for type i (prompt: `bt_prompt_nu_fission_mom`; delayed: the
   tallied family moments, or `clip(bt_nu - bt_prompt, 0)` with its
   kappa where the export has none).
2. The shape c2 follows `shape_source`: the replica's own slice (`own`)
   or the pooled replicas' slice (`pooled`).
3. Where the slice has `M0 <= 0` or `M1 <= 0` the element takes the
   independent moments of the type (those keep their own fallback to the
   total moments). The count and production share of these elements are
   recorded (`form_shares.born_slice_fallback_*`), under `resolved` only.
4. A fixed-source kernel set applies to the prompt-born group only and
   must be declared `born: prompt`. Under `resolved` an undeclared
   binding is refused (`ConfigError`); the binned forms are skipped on
   the other groups, which take the policy's next form. The V6 kernel
   check substitutes the fixed-source moments into the prompt-born slice
   only. `born: prompt` with a `blind` grouping has no prompt-born group
   and is refused.
5. With `grouping: blind` there is one group, no born-type array is read,
   and `resolved` equals `independent` bitwise (identity L-2).

Judgment calls made in P1c (post-plan, recorded for the reader, not
preregistered): the slice replaces the type-level moments for both mean
and shape; the slice fallback is the independent type moments, not the
total; the `born: prompt` declaration also restricts the binned forms
under `independent`.

**Data contract.** TFM-B P3 exports with `tally_set` `p3bt` declare
`bt_nu_fission_mom`, `bt_prompt_nu_fission_mom` (axes born_type, moment,
dest, born) and `bt_delayed_nu_fission_mom` (plus family) on mesh A, and
`r1_bt_nu_fission_mom`, `r1_bt_prompt_nu_fission_mom` (`_mean`, `_std`)
on R1. MSRE exports with `tally_set` `full-bt` declare
`M_bt_{nu,prompt_nu,delayed_nu}_fission_mom` per mesh; their layout is
the manifest key `born_type_moment_arrays` (`arrays`), and the
orientation string stays the P2 one. The validator checks such an export
against a P1b `full-bt` spec (`_check_msre_chain` with tally set
`full-bt`), not the default spec. Absent
arrays leave every path unchanged. `msrnoise.tfm.validate` checks, per
moment m, `max|sum_t bt_X[t, m] - X[m]| / max|X[m]| <= 1e-12`
(`BT_MOMENT_SUM_RTOL`; the older born-type sum check stays at 1e-9),
for X = total, prompt and delayed where tallied. The MSRE manifest name
`full-bt` follows P1b's committed tool (`977cdc5`).

**Pooled exports.** A manifest key `pooled_from`, a non-empty list of
`{seed (integer), export_sha256, statepoint_sha256 (64 hex)}`, marks an
export pooled from several runs. A malformed list or a seed repeated
inside it is refused. Replica distinctness (seeds, statepoints) is judged
on the union of the runs of each export, and two replicas that share any
run are refused. A pooled export of one run gives results bitwise equal
to the run's own (identity L-7). The provenance seed of a pooled export
is the run seeds joined by `+`.

### 12.7 Receiver traps

Each of these has produced a wrong number in this project or in its
design probes. This list covers the card's "T1/T2 traps" item (a label
the card does not define), by name.

- **Joint is not conditional.** M is joint over birth and destination
  (`M = s_b G`). Never use M as a fission matrix (its dominant eigenvalue
  is 0.129 on the TFM-A data, section 4); divide by the birth fraction on
  the active columns first.
- **Orientation.** Matrices are `(dest, born)` and are never re-transposed
  (section 3). P1 refuses a transposed export by a physics check.
- **k is not sum M.** Normalize by the computed Perron root (12.2).
- **Type-blind beta.** The P2 type-blind operator gives beta 8.5% below
  IFP (G5); use the born-type-resolved operator. `blind` is refused
  unless `allow_typeblind`, and in P5 it differs from `pooled` by 10.3%
  (A) and 10.9% (R1) below 10 rad/s.
- **Empty columns** are kept at zero, never filled (section 11.3).
- **The nu perturbation is neither `q = K(s) x0` nor `q = eps x0`.** The
  kernel-scaled source carries the flight kernel, so its births response
  goes to 0 at high frequency instead of to `eps (1 - beta)`; the TFM-B
  births-scaling step differs from the operator-consistent source by
  `N(s)`. Both exist only as flagged variants.
- **Production instant.** Counting delayed production at the birth
  instant (the P2a detector) changes the observable, not only the
  kinetics: by up to 2.52e-3 on real mesh A, and 2.9e-3 at 1e3 rad/s on
  the 1-G infinite medium, against 3.5e-5 for the kinetic effect itself.
- **Time parameters that are not Lambda.** `generation_time_unweighted_s`
  (TFM-A, section 8) is above IFP `Lambda_eff` by a factor of 2.72; `sum(M1)/(k sum(M0))`
  without importance is above it by a factor of 1.128 on mesh A (section 8). Only the
  importance-weighted, k-divided `Lambda_TFM` compares with IFP, and the
  8 x 8 x 4 exchange mesh A still carries a +7.6% Lambda bias (section
  10.4). In P5 this bias ends the OD-3 claim band at 31.6 rad/s.
- **The open-loop kernel ranking does not transfer to the closed loop.**
  At 1e4 rad/s, open loop, the exponential kernel beat the gamma kernel
  (P2, section 10.5). In band the closed loop amplifies kernel errors by
  about `1/|1 - mu(i omega)|` (about 110 at 100 rad/s), and the
  two-moment kernel is closer to the binned reference at every grid point
  (P5: 3.4e-3 against 1.06e-2 at 100 rad/s).
- **The raw binned kernel is not a reference.** Uniform density in each
  bin overstates the element mean times by +0.889% (production-weighted)
  and M2 by +2.7%; in the closed loop that is 5.3e-3 at 100 rad/s on
  mesh A. Use `binned_moment` (M1-matched), with the tilt-vs-shift spread
  as its binning-shape systematic.
- **The residue alone barely tests Lambda,** and a complex step of the
  whole operator carries the delay factor's truncation `(h/lambda_f)^2`.
  At h = 1e-8 rad/s the flight part read as the total minus the analytic
  delay part is off by -2.3e-10 to -3.4e-10 on TRIGA. This holds alike
  for the total of the assembled `K_hat(i h)` (`assembled_total_s`, since
  `3a48918`) and for the sum of the split parts, which agree to 3.9e-16
  of the residue. Split the step by part (verifier note O2).
- **A TFM-against-PK departure is not all kernel form.** On a mesh that
  resolves the flight-time spread across its elements, the elements'
  different mean times depart from the one-pole PK even with exponential
  kernels. On R1 (5 cm) this element-mean-time dispersion is 0.95%,
  2.38% and 10.3% in 1e1..1e2, 1e2..1e3, and 1e3..1e4 rad/s (about a
  third of it sparse-element-mean noise), and the kernel form only 0.24%,
  0.45% and 2.56%. On A (22.5 cm) the kernel form dominates (0.81%,
  2.41% and 13.6%). These are maxima over the four PK observables of
  max_band |X| / max_band |PK|. Separate them with an exponential variant
  and an exponential operator with one common mean (P5,
  `p5-r5/evidence/attribution/`).
- **Sparse elements make per-replica estimates nonlinear.** On R1 the
  per-replica c2 is biased low (seed 1: production-weighted 1.35 against
  1.95 pooled), and the replica mean departs from the pooled-matrix
  estimate by 2.45% (1e2..1e3 rad/s) and 3.48% (1e3..1e4 rad/s), 14 and
  37 replica se. Use pooled shapes, report the pooled estimate, and carry
  the difference as a systematic term (the P5 uncertainty band).
- **Comparisons** use `np.abs(ref).max()` denominators (an all-negative
  reference passes a signed-max test vacuously) and the phase as
  `angle(theta/ref)`, never a difference of wrapped angles
  (`docs/CONVENTIONS.md`, Numerical reporting).

### 12.8 Notation map to the WP5 collaborators' TFM papers

Owner decision of 2026-10-04 (card execution record). The two papers are
Mascolino & Haghighat, Nucl. Sci. Eng. 198:592 (2024), the tRAPID
formulation, and Laureau et al., Nucl. Eng. Des. 316:112 (2017), the TFM
of the Molten Salt Fast Reactor. Their JSI TRIGA validation is Mascolino
et al., Prog. Nucl. Energy 176:105391 (2024). Page numbers below refer to
these articles. The map changes no TFM-C convention, gate or result; it
records what must be converted before a comparison. P8 reports the
RAPID-comparable scalars and the RAPID-slow variant beside ours; their
definitions are in 12.9.

TFM-C P8a (2026-10-11) corrected and completed this map after the
knowledge-base finding of 2026-10-08 (card execution record; verified by
KB fidelity review A). The kinetics-model row called the slow model
"instantaneous delayed production", the wording of the 2026-10-04 owner
note. That is not the papers' model: its prompt-born columns are lagged
for every production type, and only its delayed-born columns are
instantaneous. The row now says so; the owner note keeps its wording as
history. From the same finding and the P8 addendum's reading of the
papers (card, H-3 and H-13) come the missing locators, the exactness of
`k/k_p = 1/(1 - beta)` under tRAPID Eq. (19), the overflow time bin and
the three readings of l_eff.

| item | tRAPID (NSE 198:592) | Laureau et al. (NED 316:112) | `msrnoise.tfm` (this document) | before comparing |
|---|---|---|---|---|
| matrix element | `a_xy;i;j`: type-x neutrons produced in region i per type-y source neutron born in region j (pp. 599-600) | element ij of `G`: production in cell i per source neutron created in cell j (pp. 113-114) | exports: `M[d, b] = s_b G[d, b]`, joint per total source neutron; operator: `G = M diag(1/s)`, and `K0 = G/k` | theirs are conditional per source neutron; compare their matrices with our G, never with M |
| subscript order | `x` = produced (next generation), `y` = source: `A_xy`, `g_xy` (p. 596) | `G_{chi_y nu_x}`: first the source's emission spectrum (born type), then the produced type (p. 113) | named axes: production type i, born group h, destination d, birth bin b | the two papers order the type subscripts oppositely (tRAPID `A_pd` = Laureau `G_{chi_d nu_p}`: prompt production by delayed-born neutrons = our `G_0^(delayed-born)`); map by axis name, never by position |
| born and produced types | prompt and delayed; the time-dependent equations carry F precursor families, with per-region family fractions (p. 599) | prompt and delayed, one delayed group; precursor families by the fractions `beta_f/beta_0` in the kinetics (Eq. (3), p. 114) | born types prompt and families 1..6 (`DelayedGroupBornFilter`); groupings `blind`, `pooled`, `family` | our `pooled` grouping is their 2 x 2 prompt/delayed block (section 11.5) |
| multiplication factors | `k_eff`; `k_p` of `A_pp`; `k_d` of the delayed-born block, prompt production by delayed-born neutrons (Eqs. (12)-(14), p. 596; pp. 596-597) | `k_p` of `G_pp` (p. 113) | k = Perron root of the grouped K0; P8: `k_p = rho(A_pp)`, `k_d = rho(A_pd)` (12.9) | P8 reports `k_p`, and `k_d` with a resolution flag (12.9) |
| beta_eff | the prompt method, `1 - k_p/k` (Eq. (19), p. 597; PNE Eq. (4), p. 3) | deduced from the generated matrices, by a method this article cites rather than restates (p. 113) | importance-weighted: P3 convention over active columns, or `beta_f^op = psi^T G_f x0/k` (12.4); IFP-checked (+1.42% on R1) | the prompt method assumes the prompt and total critical shapes agree (p. 597); P8 reports `1 - k_p/k` beside ours, with the bound C1 (12.9) |
| generation time | `l_eff` from the prompt-to-prompt time matrix weighted by the prompt eigenfunction and prompt importance (Eq. (20), p. 598; Eq. (37), p. 601, with the bin-midpoint element times of Eq. (36), p. 600; PNE Eq. (6), p. 4); `Lambda_eff = l_eff/k_p` (Eq. (21), p. 598; PNE Eq. (7), p. 4) | `l_eff`, the prompt block weighted by the prompt importance, a lifetime with no division by k (Eq. 1, p. 113); no Lambda | `Lambda_TFM` over k (k_eff) from all production types (P3); `Lambda_c^op = k Lambda_TFM`; P8: `l_eff` by reading R-a (12.9) | tRAPID Eqs. (20) and (37) as printed are not normalized means; P8 reads them three ways (12.9): R-a, Laureau Eq. (1), `P*^T (A_pp o T_0) P / P*^T A_pp P`, the reading of record; R-b, Eq. (20) with `T_pp = A_pp o tau`, `P*^T (A_pp o T_0) P / P*^T P = k_p l_eff`; R-c, Eq. (37) as printed, `P*^T T_0 P / P*^T P`, recorded and not a mean. `k/k_p = 1/(1 - beta)` holds exactly for the prompt-method beta, by Eq. (19); for our `beta^op` it holds to `(k/k_p)(1 - beta^op) - 1`, which P8 reports. Dividing Lambda by `k_p` instead of k is an O(beta) (about 0.7%) difference. P8 reports `l_eff/k_p` and `-beta/Lambda` |
| delayed spectrum | one delayed spectrum per region, averaged over families by beta_f (p. 606) | one delayed emission spectrum `chi_d` | each family's own emission, as transported by OpenMC (born types 1..6) | our delayed-born transfers are family-resolved; theirs average them |
| time representation | `g_xy;i;j;k` per time bin; for the JSI TRIGA, 100 log bins from 1e-10 s to 1 ms plus a bin before 1e-10 s and an overflow bin after 1 ms, 102 in all (pp. 611-612). The validation paper's 102 bins (PNE Table 4, p. 10) end with the overflow bin [1e-3, 1] s; neither paper states the time given to that bin's content, while the element times are bin-midpoint means (Eq. (36), p. 600) | the mean time response `T_pp` only (p. 113) | element moments M0..M2 for every type, turned into element kernels (12.5); on mesh A the fixed-source time-binned kernel, 71 bins to 0.1 s | on mesh A, times >= 1 ms hold 0.58% of the production but 18.6% of M1 and 77% of M2 (card execution record): an overflow bin from 1 ms carries most of M2, so how RAPID times it matters for l_eff; P8 measures that effect in four readings (12.9, overflow-bin sensitivity) |
| kinetics model | fast transients: the discretized time convolution (Eqs. (38)-(40), pp. 601-602); slow transients, the validated model (Eqs. (41)-(44), pp. 602-603; PNE Eq. (5), p. 3): time-integrated `A_xy` and one global `l_eff`, the prompt population decaying at `N_p/l_eff`. The prompt-born births are lagged by `1/(1 + s l_eff)` for every production type: `S_p = N_p/l_eff` feeds both the prompt production `A_pp S_p` and the precursor creation `A_dp S_p` (Eqs. (41)-(42), p. 602). Only the delayed-born births enter without a lag (`A_pd S_d`, `A_dd S_d`) | the same structure: `G_{chi_p nu_p} N/l_eff` and `G_{chi_p nu_d} N/l_eff` lagged, `G_{chi_d nu_p} sum lambda P` and `G_{chi_d nu_d} sum lambda P` instantaneous (Eqs. 2-3, p. 114) | exact element kernels in the frequency domain, `K[omega, detector, mode]`; the kernel depends on the production type and the element, never on the born group (12.6) | the slow model's kernel depends on the born group, which our operator cannot express; P8 builds it beside the operator as a derived operator, the `rapid_slow` variant (12.9). A slow model is one exponential, so it was expected to compare with our K only near the PK band (below about 10 rad/s; card execution record, 2026-10-04, before any measurement); P8 reports where it does, the informative band (12.9) |
| coefficient source | fixed-source runs with a uniform source in each region j (p. 606); the JSI validation attributes a consistent ~300 pcm k bias to that (PNE 176:105391, Section 5.1.1, p. 10, with Table 6, p. 11) | a criticality run, each fission neutron tagged with its birth cell and type (p. 113) | eigenvalue runs: the actual in-bin birth distribution (`MeshBornFilter`); the P2 fixed-source kernel starts from an eigenvalue source bank | the in-cell source shape is a convention difference; compare on converged meshes or quantify it |
| domain | time domain | time domain (coupled to OpenFOAM) | frequency domain, `exp(+i omega t)` | convert through the transfer function of the same model, not through fitted time constants |

The papers are private copies outside the repository; they are cited, not
reproduced.

### 12.9 WP5 comparability (TFM-C P8)

TFM-C P8 puts the quantities of the papers in 12.8 beside ours, on the
same operator: the RAPID-comparable scalars and a RAPID-slow variant of
the kernel. Its sources are the owner decision of 2026-10-04, the card's
P8 addendum of 2026-10-10 and the owner's answers OQ-P8-1..9 of
2026-10-11 (card execution record). The library is `msrnoise.tfm.wp5`
(P8a, commit `2deb7d1`). An exports case runs it with `reporting.wp5`
(`docs/reference/tfm.md`, "WP5 comparability").

Everything here is reported only. No V6 gate, discrepancy candidate,
register entry or claim band uses it (the record's `used_by`). P8 changes
no TFM-C convention, V6 gate, threshold, register entry, register pin,
claim rule, variant or systematic. The values of record come from P8b,
which opts the two TRIGA cases in (runs
`00runs/tfm_c/2026-10-11/p8-r1/`; "Measured values" below). The P8a
smokes, not of record, are in `docs/TRIGA_OPENMC_TFM.md`, "P8a".

**Blocks** (`wp5.operator_blocks`). Take the primary operator of a
replica (pooled grouping, critical normalization). Its unnormalized
`K0 = sum_i G_i`, in its state order (prompt-born states first, then
delayed-born), has four blocks:

- `A_pp = K0[p, p]`, prompt production by prompt-born births;
- `A_pd = K0[p, d]`, prompt production by delayed-born births;
- `A_dp = K0[d, p]` and `A_dd = K0[d, d]`, the delayed production of
  every family.

They are tRAPID's `A_xy` (x produced, y the source; Eqs. (12)-(14),
p. 596) and Laureau's `G_{chi_y nu_x}` (Section 2.2, p. 113), conditional
per birth.

- k is the operator's Perron root, V6-gated against `gates_v2`.
- P and P* are the right and left Perron vectors of `A_pp`
  (`operator.perron`: sum P = 1, `P*^T P = 1`), with root `k_p`.
- D is the Perron vector of `A_pd`, with root `k_d`. `k_d` is defined
  only when the prompt-born and delayed-born active bin sets are equal,
  so that `A_pd` is square; otherwise the record says "not defined on
  this state set".
- `T_0[d, b]` is the declared mean `-F_0'(0)` of the primary's type-0
  element kernel (12.5). On a `binned_moment` element it is the tallied
  fixed-source `M1/M0` where the tilt is not clipped. Where it is
  clipped (`|a| > 1` needed), it is the clipped kernel's own mean: the
  histogram mean plus the tilt, clipped to +-1, times the mean shift per
  unit tilt (`kernels.py`, `binned_moment`). On case A that is 66 of the
  567 type-0 `binned_moment` elements of seed 1 (63 to 69 per replica;
  their `clipped_weight` 3.1e-4; the P8a A smoke's
  `operators.primary.per_replica[].record.kernels['0'].parts[0]`). On
  the fallback elements it is the eigenvalue `two_moment` mean. The
  kernel is born-type independent (12.6), so these are also the means
  of the pp block.

**The scalars** (`wp5.rapid_scalars`), per replica and on the
pooled-matrix primary:

| name | definition | locator | beside it (ours, IFP) |
|---|---|---|---|
| `k` | Perron root of K0 | tRAPID Eq. (12), p. 596 | `k_combined_ifp` |
| `k_p` | `rho(A_pp)` | tRAPID Eq. (13), p. 596; PNE Eq. (2), p. 3; Laureau Section 2.3, p. 113 | |
| `k_d` | `rho(A_pd)`, with the resolution flag below | tRAPID Eq. (14), p. 596 | `k_d_prompt_shape = P*^T A_pd P / P*^T P` (ours, not tRAPID's) |
| `beta_prompt_method` | `1 - k_p/k` | tRAPID Eq. (19), p. 597; PNE Eq. (4), p. 3 | `beta_op = psi^T G_d x0/k` (12.4; the importance-weighted form named after Eq. (19), with our pooled importance; tRAPID's S*, Eq. (35), p. 600, is type-blind); `beta_p3`; `beta_ifp` |
| `l_eff_s` | `P*^T (A_pp o T_0) P / P*^T A_pp P` (reading R-a) | Laureau Eq. (1), p. 113; tRAPID Eqs. (20), (37), pp. 598, 601, read as normalized | `Lambda_c_op_s` (all types and born groups) |
| `l_eff_eq20_production_weighted_s` | `P*^T (A_pp o T_0) P / P*^T P = k_p l_eff` (R-b) | tRAPID Eq. (20), p. 598, with `T_pp = A_pp o tau` | recorded |
| `l_eff_eq37_as_printed_s` | `P*^T T_0 P / P*^T P`, with `T_0 = 0` where `A_pp = 0` (R-c) | tRAPID Eq. (37), p. 601; PNE Eq. (6), p. 4 | recorded; not a mean |
| `Lambda_eff_rapid_s` | `l_eff/k_p` | tRAPID Eq. (21), p. 598; PNE Eq. (7), p. 4 | `Lambda_c_op_over_k_s` (`Lambda_c^op/k`); `Lambda_TFM_p3_s`; `Lambda_c_op_over_k_p_s` (`Lambda_c^op/k_p`); `Lambda_ifp_s` |
| `alpha_rapid_per_s` | `-beta_prompt_method/Lambda_eff_rapid` | tRAPID Eq. (22), p. 598 | `alpha_op_per_s = -beta^op k/Lambda_c^op` (k-divided, comparable); `alpha_pk_per_s = -beta^op/Lambda_c^op` (the PK pole of our critical-normalized model); `alpha_ifp_per_s = -beta_IFP/Lambda_IFP` |
| ratios | `k/k_p`; `(k/k_p)(1 - beta^op) - 1`; `beta_prompt_method/beta^op - 1`; `k_d/k_p`; `k_d_prompt_shape/k_p`; `l_eff/Lambda_c^op` | | |

- **The l_eff readings.** tRAPID Eqs. (20) and (37), as printed, are not
  normalized means: their weights `P*_i P_j` do not sum to their
  denominator `sum_i P*_i P_i`. P8 takes reading R-a, Laureau's Eq. (1),
  for the scalar and for the kernel: the importance- and
  production-weighted mean of `T_0` over the pp entries (owner,
  OQ-P8-2, the default, 2026-10-11). R-b and R-c are recorded beside
  it. A weighted mean lies within its values (W2 below); R-c does not.
- **Statistics.** Each scalar is given per replica, with the replica
  mean, sd (ddof 1) and `se = sd/sqrt(R)`. The point estimate is the
  replica mean, the card's settled rule; `k_d` is the exception below.
  Beside it come the pooled-matrix value, where the case computes the
  pooled estimate, and the paired per-replica ratios of each headline
  scalar to the values beside it (mean, sd, se). There is no z, no
  candidate and no floor.
- **`k/k_p = 1/(1 - beta)`.** For `beta_prompt_method` it holds exactly,
  by the definition in Eq. (19), so it is not checked as a result. For
  `beta^op` it holds to `(k/k_p)(1 - beta^op) - 1`, which is reported.
  The 12.8 phrase "an O(beta) (about 0.7%) difference" is about
  dividing Lambda by `k_p` instead of k (`k/k_p - 1`, about 0.72%).
- **The k_d resolution flag.** `k_d` is resolved when the participation
  ratio `PR(v) = (sum v)^2 / sum v^2` of D is at least 0.5 times that of
  P (`wp5.K_D_RESOLUTION_RATIO`). The rule was fixed after the planner's
  probe (card H-11, scratch, not of record), which found the R1 Perron
  vector of `A_pd` localized on a few sparse delayed-born columns in 4
  of 5 replicas; it is recorded as such. An unresolved value is reported
  with its flag and is not quoted as a k_d of the deck.
- **The k_d of record: an owner decision (OQ-P8-5, 2026-10-11).**
  - Original definition (the addendum's default, (b)): the replica mean
    of k_d is the point estimate, with the localization flag and the
    pooled-matrix value beside it. The third option, (c), k_d on mesh A
    only, was declined as well.
  - Decision: the owner chose (a), "Pooled value of record", on
    2026-10-11. This was after the planner's probe values were known
    (card H-11) and before any P8a code. The pooled-matrix k_d is the k_d
    of record where the pooled-matrix operator's own flag says resolved.
    The replica mean, its localization flag and the per-replica values
    are reported beside it.
  - Where the pooled k_d is not resolved, not defined or not computed,
    there is no k_d of record: `scalars.k_d.of_record` is null, and
    `of_record_basis` says why.
  - New result: the runs of record (P8b, `p8-r1`) give a resolved
    pooled k_d on both meshes, the k_d of record: 1.09338 (A) and
    1.09996 (R1). The R1 replica mean, 2.087, is localized in 4 of 5
    replicas ("Measured values" below). The P8a smokes, not of record,
    gave the same values (`docs/TRIGA_OPENMC_TFM.md`, "P8a").
- **The family split.** Our tallied, family-resolved delayed production
  is kept. tRAPID splits one delayed production matrix by per-region
  fractions `beta~_d,f` (Eq. (42), p. 602). With one average delayed
  spectrum (PNE p. 9) that split is a data simplification, not part of
  the slow kinetics, and P8 does not impose it (owner, OQ-P8-1,
  2026-10-11).
- **Normalization.** Every K is divided by the Perron root k, as RAPID
  divides its coefficients by its own `k_eff` (PNE Section 4.2, p. 9).

**The RAPID-slow variant** (`wp5.rapid_slow_operator`; the variant of
record is `rapid_slow`; owner, OQ-P8-1, "As the papers", 2026-10-11).
On a replica's primary operator, with `l_eff` its `l_eff_s`:

```text
K_slow(s)[(g(i), d), (h, b)] = (1/k) sum_i H_i(s) G_i^(h)[d, b] F^(h)(s)
F^(prompt-born)(s)  = 1/(1 + s l_eff)   for every production type i
F^(delayed-born)(s) = 1
```

In tRAPID's variables, `S_p = F B_p` and `S_d = B_d`, where B are the
births. This is the frequency-domain form of tRAPID Eqs. (41)-(42),
p. 602 (Euler form Eqs. (43)-(44), p. 603), of PNE Eq. (5), p. 3, and of
Laureau Eqs. (2)-(3), p. 114:

- `(1 + s l_eff) S_p = (A_pp S_p + A_pd S_d)/k + q_p`;
- `S_d = sum_f H_f (G_f^(p) S_p + G_f^(d) S_d)/k + q_d`, the pooled
  delayed-born births (tRAPID keeps one `S_d,f` per family).

The 2026-10-04 owner note described this kernel as "one exponential,
global l_eff, instantaneous delayed production". That is not the papers'
model: tRAPID's precursor creation by prompt-born neutrons is lagged
(`A_dp S_p`, Eq. (42)). The note stays as history; the addendum and
OQ-P8-1 supersede its definition (12.8, kinetics-model row).

The kernel depends on the born group h. The operator of 12.2, whose
kernel depends only on the production type and the element (12.6),
cannot express that, so P8 builds the variant beside it.
`wp5.RapidSlowOperator` is a `TFMOperator` subclass derived from the
primary. Its type blocks are split by the column's born group, and each
sub-block has its own kernel:

| flavor | prompt-born columns | delayed-born columns | role |
|---|---|---|---|
| `rapid_slow` | `kernels.exponential`, mean `l_eff` | `kernels.Instantaneous` (F = 1) | the variant of record |
| `rapid_slow_prompt_only` | `kernels.exponential`, mean `l_eff` | the primary's element kernels | reported (OQ-P8-8) |
| `rapid_slow_delayed_only` | the primary's element kernels | `kernels.Instantaneous` (F = 1) | reported (OQ-P8-8) |

The two partial flavors separate RAPID's two simplifications. With the
primary's element kernels on both column sets
(`prompt_born='element', delayed_born='element'`) the derived operator
reproduces the primary's K to rounding (2.4e-16 on the implementer's
synthetic smoke; its `PROGRESS.md`).

- **Shared with the primary**, without recomputation: K0 and its
  entries, k, x0, psi, the decay constants and `H_i`, `G_i x0` per
  production type (the modes' sources and direct terms) and the
  detectors' definitions. Only the time kernels change. Production
  detectors count production at the fission instant through `F^(h)`,
  which is RAPID's production rate `A S_p`.
- **The primary is never modified.** The derived operator has its own
  evaluation caches and carries no absorption data. `tfm.solve` and
  `verification.complex_step_residue` take it unchanged.
- **Applies to** the primary operator of each replica. It does not apply
  to the variants, the per-kernel operators of a kernel set, the
  kernel-check operator, the leave-one-out or pooled operators (the
  pooled-matrix primary gets the scalars only) or the cross mesh.
- **Observables:** `reporting.wp5.modes` x `detectors`. The P8b block
  names [nu, src] x [births, production] in both TRIGA cases, the claim
  band's observables.
- **Refusals** (load time, `ConfigError`, exit 2): a manufactured source;
  a primary that is not pooled, critical and `delayed_kernel: element`;
  and, among the wp5 observables, an absorption mode or detector (the
  RAPID-slow variant defines no form of closure B's absorption kernel)
  or a `production` detector with `delayed_production: kinetics`
  (RAPID-slow production is counted at the fission instant).
- **The same refusals in the library** (since `38abaf9`,
  REV-2deb7d1-01). The definitions above hold only on a pooled,
  critical, `delayed_kernel='element'` primary: there K is divided by
  the Perron root k, and delayed production is counted at fission
  through the element kernels. So `operator_blocks`, `rapid_scalars`,
  `rapid_slow_operator`, `overflow_sensitivity` and `evaluate_replica`
  raise a plain `ValueError`, named by the entry point and before any
  work, on any other operator (`wp5.PRIMARY_RULE`); `operator_blocks`
  also takes a derived operator. `evaluate_replica` refuses the
  observables above, and `informative_band` bounds that are not finite
  and > 0. A manufactured source, unknown ids and the schema's shapes
  have no operator counterpart and stay loader rules.

**Identities and consistency** (`wp5.IDENTITY_LIMITS`, `wp5.C1_LIMIT`).
The identities hold to rounding. A broken one raises `TFMDataError`,
naming the identity with its value and limit; `run_tfm` then exits 2 and
publishes nothing (the P6b precedent). Each is recorded under
`reporting.wp5.identities` with its value, limit and `holds`.

| id | identity | limit |
|---|---|---|
| W1 | `\|rho(A_pp + A_pd (k I - A_dd)^-1 A_dp)/k - 1\|`, per replica and pooled: the blocks that `k_p` and `k_d` use reproduce k; it catches a transposed or swapped block | 1e-12 |
| W2 | `0 < k_p < k`, `0 < beta_prompt_method < 1`, `k_d > 0` where defined, and `min T_0 (1 - 1e-12) <= l_eff <= max T_0 (1 + 1e-12)` over the pp entries with positive weight `P*_d A_pp,db P_b` | every check holds |
| W3a | per flavor and replica, the complex-step residue at h = 1e-8 rad/s, split by part as in V6: the delay part against `sum_f beta_f^op/lambda_f` | 1e-12 |
| W3b | the flight part against the flavor's declared Lambda_c | 1e-10 |
| W3c | `rapid_slow`'s declared Lambda_c against `l_eff (1 - beta^op)` | 1e-12 |
| W4 | `\|Lambda_c(primary) + Lambda_c(rapid_slow) - Lambda_c(prompt_only) - Lambda_c(delayed_only)\| / Lambda_c(primary)`, exact by linearity in the columns | 1e-12 |
| W5 | the backward error of every WP5 solve, outside the `backward_error` gate | the case's `max_backward_error` (1e-12) |

W3c cannot tell `rapid_slow` from the 2026-10-04 wording (lagged prompt
production, instantaneous delayed production): `psi^T G_0 x0/k =
1 - beta^op`, so both declare `l_eff (1 - beta^op)`. The closed-form
source and nu responses tell them apart (card, mutant MW9).

C1, `|beta_prompt_method/beta^op - 1| <= 1e-3` per replica and pooled,
is a consistency bound, not an identity. It is recorded with `holds` and
never raised; a violation in a run of record stops the phase for the
owner. C2 (mesh A against R1, per replica) is P8b evidence.

**The informative band** (`wp5.informative_band`; owner, OQ-P8-4, the
default, 2026-10-11). The rule was written into the planner's
`PROGRESS.md` before any probe. It is the OD-3 claim rule
(`verification.claim_band`) on the replica means of `rapid_slow` and of
the primary: a grid point is informative when every wp5 observable has
a gain spread `| |K_slow/K| - 1 | < gain_max` and a phase spread
`|angle(K_slow/K)| < phase_max_rad`. The inequalities are strict. The
P8b block sets `informative_rule` to 2e-2 and 2e-2 rad, OD-3's values.

- **Headline:** on the R1 case of record, the contiguous run of
  informative grid points that contains 0.01 rad/s. If 0.01 rad/s is not
  informative, the headline is "no informative band at the low end".
- **Reported beside it:**
  - every other run, as "also within the rule at ...", never part of the
    headline (a lone point above it is not a band);
  - the per-replica runs, and at each grid point the number of replicas
    that are informative there;
  - the per-decade maxima of both spreads, per observable;
  - the A case's band;
  - the same rule for the two partial flavors;
  - `rapid_slow` against PK(tfm_own), where every wp5 observable has a
    PK form: its spreads and mask, never the informative band (otherwise
    omitted, with a note);
  - on R1, the intersection with the case's claim band: its run from
    0.01 rad/s and its count.
- **Reading.** The informative band is where the slow model's own
  departure from our K stays inside the tolerance at which we claim our
  own K (OD-3). There, a comparison with RAPID-slow tests data and
  implementation, not the slow approximation. Where the replica-mean
  band and a per-replica band differ, the replica-mean band stands and
  the difference is recorded. Nothing is decided from the band: no
  gate, threshold or claim depends on it.

**The overflow-bin sensitivity** (`wp5.overflow_sensitivity`; owner,
OQ-P8-8, the default). PNE Table 4, p. 10, puts RAPID's overflow bin at
[1e-3, 1] s, and neither paper states the time given to its content
(12.8). On the case's own fixed-source binding, per replica, every pp
entry with a fixed-source histogram gets the tRAPID Eq. (36) (p. 600)
bin-midpoint mean on our time edges. The bins at and above
`overflow_bin_s[0]` = 1e-3 s, located by value to 1e-12 relative, are
read four ways:

- O0: the bins as they are;
- O1: all their mass at 1e-3 s;
- O2: all their mass at 0.5005 s, the midpoint of [1e-3, 1] s;
- O3: the bins dropped and the rest renormalized (an entry with no mass
  below 1e-3 s keeps `T_0`).

Entries without a histogram keep `T_0`. Reported: `l_eff^(O)/l_eff_s`
for O0-O3; and, over the entries with a histogram, the share of the
importance- and production-weighted histogram mass at and above 1 ms
and the share of its O0 first moment. With no time edge equal to
1e-3 s, or no binding on the source mesh, the record says "not
computable". It is never gated. The TRIGA kernels' time edges end at
0.1 s (12.5; card H-12), so their bins at and above 1 ms stop there.

**Not P5 post-results.** P8b's guards G1-G7 (card) require, among other
things, that the two TRIGA configs differ from `1437e08` only by the
`reporting.wp5` block, that `physics_sha256` is unchanged, and that every
pre-existing npz array of the P8b runs, apart from `case_sha256` and
`source_sha256`, equals that of the runs of record `p7c-r1/r2` bitwise.

**Measured values** (TFM-C P8b, the runs of record
`00runs/tfm_c/2026-10-11/p8-r1/{A,R1}`: `reporting.wp5` of each
`manifest.json` and the `wp5_*` arrays of `tfm_kernel.npz`; the full
record, with C2, the guards and the run times, is
`docs/TRIGA_OPENMC_TFM.md`, "P8b"). Owl, 12 threads, every V6 gate
passing; reported only. Replica means, se in parentheses where given:

| quantity | A | R1 |
|---|---|---|
| `k` | 0.995447 (2.1e-4) | 0.995447 (2.1e-4) |
| `k_p` | 0.988353 (2.3e-4) | 0.988310 (2.3e-4) |
| `k_d` of record (pooled, resolved) | 1.09338 | 1.09996 |
| `k_d` replica mean | 1.0991, resolved in 5 of 5 | 2.087, localized in 4 of 5 |
| `beta_prompt_method`; `beta^op` | 7.1267e-3; 7.1267e-3 | 7.1702e-3; 7.1711e-3 |
| `l_eff` R-a; R-b; R-c [s] | 5.4943e-5; 5.4303e-5; 3.717e-3 | 5.1763e-5; 5.1157e-5; 2.922e-2 |
| `Lambda_c^op` [s] | 5.4915e-5 | 5.1711e-5 |
| `l_eff/k_p` (`Lambda_eff_rapid`) [s] | 5.5591e-5 | 5.2375e-5 |
| `alpha_rapid`; `alpha_pk`; `alpha_ifp` [1/s] | -128.20; -129.78; -138.87 | -136.90; -138.68; -138.87 |

- **Identities and bounds.** W1-W5 hold on both meshes, the largest
  being W3a 1.81e-13 and W5 9.88e-14 (limits 1e-12). C1 is at most
  4.27e-5 (A) and 1.79e-4 (R1), against 1e-3. C2 holds per replica:
  `|k_A/k_R1 - 1|` <= 3.65e-8, `|k_p,A/k_p,R1 - 1|` <= 8.30e-5, and
  the l_eff ratio of A to R1 is that of `Lambda_c^op` to within 6.55e-4
  (limits 1e-6, 1e-3, and 1e-2).
- **`k/k_p = 1/(1 - beta)`** holds for `beta^op` to
  `(k/k_p)(1 - beta^op) - 1` in -3.1e-7..1.1e-7 (A) and
  -1.31e-6..-5.8e-7 (R1), per replica; `k/k_p` is 1.00718 and 1.00722.
- **`l_eff/Lambda_c^op`** is 1.00051 (A) and 1.00100 (R1); R-c is 67.6
  and 564.5 times R-a, so it is not a mean.
- **The informative band** of `rapid_slow` against the primary, the
  headline on R1: [0.01, 158.5] rad/s, 43 of the 61 grid points, the
  same on A and in every replica. The phase spread ends it (0.0236 rad
  on R1 at 199.5 rad/s). Its intersection with R1's claim band is 37 of
  the 38 claimed points, [0.01, 39.81] rad/s; 1e4 rad/s is not
  informative. A slow model was expected to compare with our K only
  below about 10 rad/s (12.8, kinetics-model row); measured, the band
  reaches 158.5 rad/s.
- **The partial flavors:** `rapid_slow_prompt_only` has the same band;
  `rapid_slow_delayed_only` is informative at every grid point (gain
  spread <= 2.4e-5, phase spread <= 1.2e-5 rad). The band's end comes
  from the prompt-born exponential.
- **`rapid_slow` against PK(tfm_own):** within the rule at every grid
  point (gain spread <= 1.6e-3, phase spread <= 5.7e-4 rad).
- **The overflow-bin sensitivity**, `l_eff^(O)/l_eff_s` on A and R1:
  O0 1.0089 and 1.0087; O1 0.9316 and 0.9405; O2 44.66 and 39.53; O3
  0.8508 and 0.8750. The bins at and above 1 ms hold 0.48% and 0.40%
  of the weighted histogram mass and 16.3% and 14.4% of its O0 first
  moment, which is why the time RAPID gives that bin's content matters
  for l_eff (12.8, time-representation row).
- **Haswell** (case A, `OPENBLAS_CORETYPE=Haswell`): every V6 gate and
  W1-W5 pass, and the informative masks equal the native ones.

The P8a smokes ("P8a" in `docs/TRIGA_OPENMC_TFM.md`) gave these values
bitwise; they stay labeled there as smokes, not of record.

**Measured values: the MSRE, deck c2** (deck c2; superseded by c3 for
results of record (P12); the c3 values follow the overflow-bin readings
below). TASK-20261012-04 P9, code `ace95e4`; the
runs of record `00runs/tfm_msre/2026-11-12/p9-r1/{C2,C1}` and
`eval/p9_eval.json`; the record is `docs/MSRE_OPENMC_TFM.md`, "WP5
comparability (P9; local, not CI)"). The static MSRE cases of P4 set
`reporting.wp5` with the same modes, detectors, and rule as the TRIGA
cases and no `overflow_bin_s`. `wp5.summarize` takes the label
(`applicability=`) and the case named in the headline (`headline_case=`)
as keyword-only arguments, whose defaults are the TRIGA strings, so an
MSRE record carries `msr_static_fuel_workflow_verification` and the
headline "the MSRE C2 case of record's rapid_slow informative run from
0.01 rad/s". Owl, 12 threads, reported only; replica means, se in
parentheses:

| quantity | C2 | C1 |
|---|---|---|
| `k` | 0.990649 (2.5e-4) | 0.990649 (2.5e-4) |
| `k_p` | 0.983833 (2.5e-4) | 0.983833 (2.5e-4) |
| `k_d` of record (pooled, resolved) | 1.03978 | 1.03976 |
| `k_d` replica mean | 1.0398, resolved in 5 of 5 | 1.0399, resolved in 5 of 5 |
| `beta_prompt_method`; `beta^op` | 6.8800e-3; 6.8799e-3 | 6.8802e-3; 6.8801e-3 |
| `l_eff` R-a; R-b; R-c [s] | 3.1894e-4; 3.1378e-4; 0.1043 | 3.1848e-4; 3.1333e-4; 0.0288 |
| `Lambda_c^op` [s] | 3.1888e-4 | 3.1843e-4 |
| `l_eff/k_p` [s] | 3.2418e-4 | 3.2371e-4 |
| `alpha_rapid`; `alpha_pk`; `alpha_ifp` [1/s] | -21.22; -21.58; -21.33 | -21.25; -21.61; -21.33 |
| informative run of `rapid_slow` | [0.01, 501.2] rad/s, 48 of 61 | [0.01, 631.0] rad/s, 49 of 61 |

W1-W5 hold (largest W3a 1.81e-13, W5 9.95e-14 against 1e-12), the bound C1 is
at most 9.0e-6 (C2 mesh; limit 1e-3), and C2 against C1 holds per replica (k 6.7e-16,
`k_p` 1.45e-6, l_eff ratio 1.85e-5, against 1e-6, 1e-3, and 1e-2). As on
the TRIGA cases, `rapid_slow_delayed_only` is informative at every grid
point and the band's end follows the prompt-born exponential. R-c depends
on the mesh (a factor of 3.6) and is not a mean. The informative masks on
the Haswell kernel equal the native ones. Flowing fuel has no WP5
quantity (the RAPID-slow model has no flow).

**The MSRE overflow-bin readings, deck c2** (TASK-20261012-04 P10b, code
`4d79f12`; runs `00runs/tfm_msre/2026-11-13/p10b-r1/{C2,C1}`,
`eval/p10b_eval.json`; the record is `docs/MSRE_OPENMC_TFM.md`, "Binned
static kernels (P10b; local, not CI)"). The binned cases
`msre_c2_{C2,C1}_binned.yaml` bind the P10a time-binned kernels and set
`overflow_bin_s: [1.0e-3, 1.0e+0]`, so the overflow-bin sensitivity,
"not computable" on the P9 cases, is now computed. The P9 cases and the
values above are unchanged. Owl, 12 threads, replica 1 (the five
replicas agree to the digits shown); `l_eff^(O)/l_eff_s` as for A and
R1 above:

| reading | C2 | C1 |
|---|---|---|
| O0 (bins as they are) | 1.0088 | 1.0089 |
| O1 (mass at 1e-3 s) | 0.956 | 0.956 |
| O2 (mass at 0.5005 s, past the last edge at 0.1 s) | 74.5 | 74.5 |
| O3 (bins dropped) | 0.853 | 0.853 |

The bins at and above 1 ms hold 4.70 % (C2) and 4.69 % (C1) of the
weighted histogram mass and 19.8 % of its O0 first moment on both
meshes, against 0.48 % and 0.40 % of the mass and 16.3 % and 14.4 % of
the first moment on TRIGA A and R1. O2 is 74.5 here against 44.66 and 39.53 on A
and R1. The readings are reported only.

**Measured values: the MSRE, deck c3** (TASK-20261012-04 P12d; code
`c17a5a98`; runs of record `00runs/tfm_msre/2026-11-23/p12d-r1/
msre_c3_{C2,C1}` and `msre_c3_{C2,C1}_binned`; evaluation
`eval/p12d_eval-r2.json`, sha256 `2741a0b5`, with `eval/static_eval.json`
and `eval/binned_eval.json`; the record is `docs/MSRE_OPENMC_TFM.md`,
"Deck c3 and the records of record (P12)"). The cases are the deck c2
cases of P9 and P10b on the five replica exports of deck c3, the same
settings, modes, and detectors; c3's salt is the CoreForge post-fix
composition. Cluster c01, 12 threads, Haswell kernel; replica means,
standard errors in parentheses; reported only, as above:

| quantity | C2 | C1 |
|---|---|---|
| `k` | 1.023600 (1.1e-4) | 1.023600 (1.1e-4) |
| `k_p` | 1.016545 (8.9e-5) | 1.016544 (8.9e-5) |
| `k_d` of record (pooled, resolved) | 1.07590 | 1.07605 |
| `k_d` replica mean | 1.0760, resolved in 5 of 5 | 1.0762, resolved in 5 of 5 |
| `beta_prompt_method`; `beta^op` | 6.8922e-3; 6.8921e-3 | 6.8926e-3; 6.8925e-3 |
| `l_eff` R-a; R-b; R-c [s] | 2.8152e-4; 2.8618e-4; 0.0885 | 2.8111e-4; 2.8576e-4; 0.0246 |
| `Lambda_c^op` [s] | 2.8147e-4 | 2.8106e-4 |
| `l_eff/k_p` [s] | 2.7694e-4 | 2.7653e-4 |
| `alpha_rapid`; `alpha_pk`; `alpha_ifp` [1/s] | -24.89; -24.49; -25.07 | -24.92; -24.52; -25.07 |
| informative run of `rapid_slow` | [0.01, 631.0] rad/s, 49 of 61 | [0.01, 631.0] rad/s, 49 of 61 |

(`static_eval.json`, R9.7; `p12d_eval-r2.json`, `readings`.) The W
identities hold, with W3a at most 1.81e-13 and W5 at most 9.97e-14
against 1e-12 (C2), and the bound C1 is at most 9.4e-6 (C2 mesh; limit
1e-3, `binned_eval.json`, B4). The informative run on the binned cases
is 0.01 to 501.2 rad/s, 48 of 61 points, on both meshes. The
overflow-bin readings of the binned cases, replica means of
`l_eff^(O)/l_eff_s`:

| reading | C2 | C1 |
|---|---|---|
| O0 (bins as they are) | 1.0089 | 1.0089 |
| O1 (mass at 1e-3 s) | 0.9725 | 0.9725 |
| O2 (mass at 0.5005 s, past the last edge at 0.1 s) | 57.56 | 57.54 |
| O3 (bins dropped) | 0.8907 | 0.8905 |

The bins at and above 1 ms hold 3.19 % (C2) and 3.18 % (C1) of the
weighted histogram mass and 14.8 % of its O0 first moment on both
meshes (`binned_eval.json`, B5). Against deck c2 (values above) the
overflow share is smaller by a factor of about 1.5 in mass and 1.3 in
first moment, and O2 is 57.6 here against 74.5. No reading here is
judged. The deck c2 values of the three paragraphs above
stay as they were; they are not the MSRE values of record.

## 13. Flowing fuel: precursor transport on TFM bins

Phase P5 of card TASK-20261012-04 (the library; commit `af4497a` on the
branch `msre-flow`, base `c8ec0cf`, 2026-10-13) lets the precursors of a
TFM move with the fuel salt. The neutron transfer stays the static-fuel
one that OpenMC tallies in a medium at rest (sections 10-12). A
prescribed flow network on the mesh bins carries each precursor from the
bin where a fission makes it to the bin where it decays. This is the
structure of Laureau et al. (NED 316:112, 2017): neutron matrices from
one criticality calculation (Section 2.2, p. 113) and precursors
transported outside the Monte Carlo, there by OpenFOAM (Section 4.2,
p. 116; `docs/kb/sources/laureau-2017-ned316.md`), here by the network.
A flowing operator is therefore a model, static-fuel neutronics plus a
prescribed precursor flow, and its records carry the label
`applicability: msr_flowing_fuel_model` (card D9).

The subsections give the emission operator (13.1), the flowing operator
and its parameters (13.2), the network kinds (13.3), the default MSRE
network (13.4), the manufactured flowing TFM (13.5), what is exact and
what is approximate (13.6), the limits of the library (13.7), and the
replaced delayed-born columns of P7b (13.8). The
checks FL0-FL8 and their values are in `docs/VERIFICATION.md`,
"Flowing-fuel TFM (TASK-20261012-04 P5, V9): library checks". The code
is `src/msrnoise/tfm/flow.py` and the flowing parts of `operator.py` and
`manufactured.py`, at `af4497a`, with the refusals of
`realization.realize` and the WP5 entry points added in `d370057`
(13.7). P5 adds no case keys: `run_tfm` runs no flowing case before P6.

### 13.1 The emission operator

Let a precursor of family f, with decay constant lambda_f, be created in
bin d at t = 0, and let `P(x(t) in d' | d)` be the probability that its
salt parcel is in bin d' at time t. The parcel may leave the modeled
geometry (the external loop, an exit). The emission operator is the
Laplace transform, in the time from creation to emission, of the
probability density that the precursor decays in d':

    E_f(s)[d', d] = int_0^inf lambda_f exp(-(lambda_f + s) t) P(x(t) in d' | d) dt,

with `s = i omega` under `exp(+i omega t)` (section 2). It is
dimensionless: precursors emitted in d' per precursor created in d,
with the Laplace weight. Three properties fix its meaning:

1. A network without motion gives `E_f = H_f I`, with
   `H_f = lambda_f/(lambda_f + s)`: the static operator of 12.2.
2. `E_f(0)[d', d]` is the probability that the precursor decays in d'.
   The out-of-model fraction `L_f(d)` is the probability that it decays
   in the external loop or leaves the model. Every created precursor
   decays somewhere, so `sum_d' E_f(0)[d', d] + L_f(d) = 1` for every
   network bin d, and `E_f(0) >= 0`.
3. `-dE_f/ds(0)[d', d]` is the first moment of the emission time,
   restricted to emissions in d'. With no motion it is `I/lambda_f`.

`FlowNetwork` (`flow.py:535`) evaluates, per decay constant,
`emission(lam, s)` (n x n, real at s = 0; zero columns outside the
network), `emission_difference(lam, s)` (`E(0) - E(s)` without
cancellation, O(s) near DC, and finite wherever `E(s)` is: on an open
network or a loop with return fraction below 1, `s = -lambda` included;
a closed loop with return fraction 1 (the default of `msre_network`)
has a pole at `s = -lambda`, where `emission` and `emission_difference`
both raise `TFMDataError`; 13.3), `emission_derivative(lam)` (`dE/ds` at
s = 0, analytic), `out_of_model(lam)` (L at s = 0, NaN outside the
network), and `conservation(lam)` (the identity of item 2 and min E(0)).
`record()` and `fingerprint()` (a sha256 of the specification) identify
the network in every operator record.

### 13.2 The flowing operator

With `flow=` a `FlowNetwork` on the operator's bins
(`TFMOperator.from_arrays(..., flow=)`, `build_operator(..., flow=)`)
the delayed blocks of 12.2 become

    K_flow(s)[(g(f), d'), (h, b)] = (1/k) sum_d E_f(s)[d', d] G_f^(h)[d, b] F_f[d, b](s),

and the prompt block (i = 0) is unchanged. `G_f^(h)[d, b]` is the static
production of type f in bin d per birth of group h in bin b, and `F_f`
its element flight kernel (12.2, 12.5): the precursor is created at the
fission site d and emitted in d'. `flow=None`, the default, is the
static operator bit for bit. The rules are:

- **States.** `E_f` acts on the states of the receiving group g(f). Its
  columns are the bins with a state of g(f); a static export has such a
  state wherever type f produces, so the columns hold all of type f's
  production, and every one of them must be a network bin
  (`TFMDataError` otherwise). Its rows are the same bins: emission into
  a bin without a state of g(f) is dropped. The dropped share of the
  steady in-model delayed emission, at the flowing Perron pair, is
  recorded as `no_column_share`, and above `NO_COLUMN_SHARE_MAX` = 1e-3
  (`flow.py:93`) the operator is refused (`TFMDataError`). Card P7 gives
  the MSRE delayed-born states in every fueled bin for this reason.
- **Perron pairs.** k, x0, and psi are the Perron pair of `K_flow(0)`
  (`k_flow`). The static pair of the same columns is kept as `k_static`,
  `x0_static`, `psi_static`, and `perron_static`. The circulation
  reactivity loss (card D7) is

      drho_circ = (1/k_flow - 1/k_static) x 1e5 pcm,

  positive for a loss (`parameters()['flow']['drho_circ_pcm']`).
- **Difference and derivative.** With the network's cancellation-free
  difference, `T_i` the declared kernel means and `o` the elementwise
  product (12.4):

      dA(s) = (1/k)[G_0 o (1 - F_0) + sum_f E_f(0)(G_f o (1 - F_f)) + (E_f(0) - E_f(s))(G_f o F_f)],
      K1 = -dK/ds(0) = (1/k)[G_0 o T_0 + sum_f (E_f(0)(G_f o T_f) - E_f'(0) G_f)].

- **Parameters** (operator convention, card D8), on the flowing pair:

      beta_f^op,flow = psi^T E_f(0) G_f x0 / k,
      Lambda_c^op = psi^T (G_0 o T_0 + sum_f E_f(0)(G_f o T_f)) x0 / k,
      delay part = sum_f psi^T (-E_f'(0)) G_f x0 / k,

  and the residue `psi^T K1 x0 = Lambda_c^op + delay part`. Without
  motion, `E_f(0) = I` and `-E_f'(0) = I/lambda_f` give the static values
  of 12.4. `parameters()` returns these under `operator`, the static
  operator of the same columns under `static`, the flow scalars (k_flow,
  k_static, drho_circ, and beta flow over static minus 1) under `flow`,
  and the P3 convention, evaluated on the static pair, under `p3`.
- **No scalar H_f.** `H(s)` returns an object array: 1 for the prompt
  type and, for each family, the emission operator `E_f(s)`, which
  multiplies state vectors only; a scalar use raises `TypeError`.
  `emit(i, s, vec)` applies one. The per-entry `entry_values(s, 'HF')`
  and `entry_values(s, 'D')` are refused (`ValueError`), and so are
  `realization.realize` and the WP5 entry points (`TFMDataError`,
  13.7). `K(s)`, `dA(s)`, `K_times`, `dA_times`, `K1()`, `residue()`,
  `static_products()`, and `frequency.solve` include the flow.
- **Dense only.** Flow needs a dense operator, n_states <=
  `DENSE_MAX_STATES` = 3000 (`TFMDataError` otherwise).
- **Records.** `record()['flow']` holds the network record, k_static,
  k_flow, drho_circ, the conservation record per family, the
  no-column share, the out-of-model share (precursors that decay out of
  the model over those created, at the flowing steady state), the named
  approximations of 13.6, and the applicability label.
  `static_products()` gives the delayed emission per family and bin
  (`E_f(0)` of the creation, kept emissions) and the in-model precursor
  population, emission over lambda_f.

### 13.3 Network kinds, connections, and the loop

`FlowNetwork(n_bins, regions, connections, loop, volumes=...)` takes the
salt volume of every mesh bin. Every network bin must hold salt
(`TFMDataError` otherwise), regions do not overlap, and bins in no region
are outside the network. With `a = lambda_f + s`,
`phi1(z) = (1 - e^-z)/z` and `phi2(z) = (z - 1 + e^-z)/z^2` (a 48-term
series for |z| < 2, `expm1` forms above, so neither form cancels), and
`v_k` the salt-volume fraction of bin k in its region, the kinds are
listed below. The difference `E(0) - E(s)` of the emission operator is
built from `phi_difference(m, z0, w) = phi_m(z0) - phi_m(z1)`,
`z0 = lambda tau`, `z1 = z0 + w`, `w = s tau`, in three branches
(`flow.py`, `phi_difference`; `_SERIES_R` = 2, `_DIFF_CLOSED` = 1.5):

1. the divided-difference series where `|z0| < 2` and `|z1| < 2`;
2. otherwise the rearranged closed forms where `|z0| >= 1.5` and
   `|z1| >= 1.5`: they divide by `z0 z1`, so both ends must stay away
   from 0;
3. otherwise the plain difference through `phi1` and `phi2`: one modulus
   is below 1.5 and the other at least 2, so `|w| > 0.5` and the
   subtraction does not cancel catastrophically. At `z1 = 0` it gives
   the limits `phi1(z0) - 1 = -z0 phi2(z0)` and `phi2(z0) - 1/2`.

Until the fix of REV-63043ee-03 (`f3def54`, 2026-10-17) branch 2
required only `|z0| >= 1.5`, so a pair with `z1` near 0, for example
`s = -lambda_f` on a bin with `lambda tau >= 2`, lost its digits in the
closed forms. The harmonic axis (`z0 = lambda tau > 0`, `Re s >= 0`,
hence `|z1| >= |z0|`) is unaffected: no pair there changes branch. The
kinds are:

| kind | times | emission of a precursor created in bin j | role |
|---|---|---|---|
| `plug` | `times_s`, one transit time tau_j per bin, bins in flow order | in j: `lambda tau_j phi2(a tau_j)`; in k downstream: `phi1(a tau_j) exp(-a sum_{j<i<k} tau_i) lambda tau_k phi1(a tau_k)`; to the outlet: `phi1(a tau_j) exp(-a sum_{i>j} tau_i)` | exact characteristic transfer, creation uniform in residence time within a bin |
| `plug_compartment` | `residence_s`, one time tau | in k: `v_k lambda tau phi2(a tau)`; to the outlet: `phi1(a tau)` | every parcel stays exactly tau; the heads of N1 |
| `mixed` | `residence_s`, mean residence tau | in k: `v_k lambda tau/(1 + a tau)`; to the outlet: `1/(1 + a tau)` | one well-mixed compartment; the heads of N0 |
| `mixed_cells` | `times_s`, one time tau_j per cell | in k >= j: `prod_{i=j}^{k-1} p_i lambda tau_k p_k`, `p_i = 1/(1 + a tau_i)`; to the outlet: `prod_{i>=j} p_i` | the first-order upwind chain of `transport.precursor_operator` (tau = dx/u) |
| `stagnant` | none | `H_f` in j only; no inlet or outlet | zero flow, the static limit |

A precursor that enters a region at its inlet is emitted in bin k with
`exp(-a sum_{i<k} tau_i) lambda tau_k phi1(a tau_k)` (`plug`),
`v_k lambda tau phi1(a tau)` (`plug_compartment`),
`v_k lambda tau/(1 + a tau)` (`mixed`), or
`lambda tau_k prod_{i<=k} p_i` (`mixed_cells`). It reaches the outlet
with `exp(-a sum_i tau_i)`, `exp(-a tau)`, `1/(1 + a tau)`, or
`prod_i p_i`, in the same order. Times are finite and positive.

Connections are `{'from': region | 'loop', 'to': region | 'loop' |
'exit', 'fraction': f}`. The outlet of every flowing region, and of the
loop, is split over its targets with fractions in [0, 1] that sum to 1
within `FRACTION_TOL` = 1e-12 (`flow.py:92`); `'exit'` leaves the model,
and a stagnant region has no inlet or outlet. The loop
`{'time_s': tau_L, 'return_fraction': r}` (tau_L >= 0, r in [0, 1]) is a
pure delay with a return fraction, the law of `transport.loop_transfer`,
`r exp(-(lambda + s) tau_L)`, with no emission in the model; it must
receive flow.

Recirculation is solved exactly. Let W (n x n) be the emission within
the creation region, Q (nodes x n) the transfer from creation to the
region outlet, P (n x nodes) from a region inlet to emission, T the
inlet-to-outlet transfer of each node (the flowing regions and the
loop), and C the connection fractions, `C[target, source]`. The inlet
fluxes of a precursor created in d solve `(I - C diag(T)) J = C Q e_d`,
so

    E_f(s) = W + P (I - C diag(T))^-1 C Q.

`flow._solve_circuit` (`flow.py:488`) solves this system by Gaussian
elimination without pivoting, with every pivot formed from the node
losses `(1 - T_k) + e_k T_k` (e_k the exit fraction; `1 - T_k` written
without cancellation) carried through the elimination: the
Grassmann-Taksar-Heyman form. The pivot that closes a nearly lossless
circuit is then a sum of losses, not a difference of numbers of order
1, which keeps the fast-circulation limit accurate (FL5 in
VERIFICATION.md). At s = 0 the matrix is an M-matrix and every step
adds nonnegative terms, so `E_f(0) >= 0` exactly. The out-of-model
fraction L is computed from the outflows (the exits, the loop's
unreturned part, and the decay in the loop), not as `1 - sum E`, so the
conservation identity of 13.1 is a test. `dE/ds(0)` follows from the
product rule over the factors, and `E(0) - E(s)` from telescoping
products of the factor differences.

Specification errors raise `ValueError`: an unknown kind or key; empty,
repeated, or out-of-range bins; overlapping regions; duplicate ids or the
reserved ids `loop` and `exit`; times that are not finite or not
positive (the loop time may be 0), or one time per bin missing; a
fraction outside [0, 1] or a split that sums to 1 only beyond 1e-12; a
duplicate connection, a connection to an unknown node or a stagnant
region; a loop without inflow; a return fraction outside [0, 1]; or a
decay constant that is not positive and finite. Data errors raise
`TFMDataError`: a network bin without salt, a singular recirculation
system (a closed circuit without decay or loss).

Builders: `stagnant_network(n_bins, bins=None)`, the zero-flow network;
`channel_network(times_s, kind='plug' | 'mixed_cells',
loop_time_s=None, return_fraction=1.0)`, one channel closed by a loop or
open (`loop_time_s=None`, the open inlet of the 1-D solvers); and
`msre_network` (13.4).

### 13.4 The default MSRE network N0 and the variant N1

`msre_network(volumes, layout='C2', heads='mixed', tau_core_s=8.4,
tau_circuit_s=25.2, return_fraction=1.0)` (`flow.py:924`) builds the
network of card D6 on an r-z mesh with flat index `d = ir + nr iz`.
`MSRE_LAYOUTS` holds C2 (nr = 12, nz = 28, 10 core rings, 4 lower and
4 upper layers) and C1 (7, 14, 5, 2, and 2); a dict gives another
layout. C2 and C1 are the card's r-z bin layouts (D2), not the decks
c1 and c2 of phase P0 (`docs/MSRE_OPENMC_TFM.md`).
From the salt volumes V of the bins:

1. **Core.** One `plug` channel per core ring, flow +z, every ring with
   the transit time tau_core. The flow rate is Q = V_core/tau_core, so
   ring i carries V_ring,i/tau_core and its bin j takes
   tau_core V_j/V_ring,i.
2. **Downcomer.** The outermost ring in the core layers, one `plug`
   channel, flow -z, bin time V_j/Q.
3. **Heads.** Every salt bin of the lower layers, and of the upper
   layers, forms one compartment: `mixed` in N0 (mean residence
   V_head/Q), `plug_compartment` in N1 (`heads='plug_compartment'`,
   residence exactly V_head/Q); emission by salt volume.
4. **Connections.** Loop to the downcomer top, downcomer bottom to the
   lower head, lower head to ring i with fraction V_ring,i/V_core, ring
   tops to the upper head, upper head to the loop.
5. **Loop.** A pure delay
   tau_L = tau_circuit - (tau_dc + tau_LH + tau_core + tau_UH) with
   return fraction r. A loop time tau_L <= 0 is refused (`TFMDataError`),
   as are salt in the can ring (ir = n_core_rings) in a core layer, a
   head without salt and a core or downcomer bin without salt.

`meta` records Q, the region times, tau_L, the volumes, and the source.
The defaults are those of Dulla et al., ANE 31 (2004) 1709, p. 1723,
for the MOST benchmark's MSRE-like cylinder (`DULLA_2004`;
`docs/kb/sources/dulla-2004-ane31.md:110-117`, card K2): core transit
8.4 s, each plenum 3.4 s, external loop 10.0 s, 25.2 s in all. Only the
core time and the total enter the network; the head and loop times
follow from the deck's salt volumes, and P8 reports them beside Dulla's
3.4 s. The owner answered Q6 on 2026-10-12, "Default now, ORNL data
later": the flowing case of record in P8 takes ORNL-TM-728, Table 5.4
(card R3), with tau_core = 9.4 s and the same 25.2 s in all, and reports
TM-728's head and inlet times beside the deck's; the Dulla network
becomes a variant there. The library default stays Dulla's. Either way
the network is a model input (13.6, item 6).

### 13.5 The manufactured flowing TFM

`ManufacturedFlowTFM(mesh, medium, precursors, loop_time_s=None,
return_fraction=1.0, transport='mixed_cells')` (`manufactured.py:510`;
from a 1-G material set and a reflecting `slab_1d` geometry,
`manufactured_flow_from_config`) is the
TFM of the flowing 1-G FV slab, the object of checks FL3 (V9a) and FL4
(V9b). Its neutronics are those of `ManufacturedTFM` (V5, rung 6): the
stagnant 1-G FV resolvent with exact kernels on a reflecting slab.
Neutrons do not advect (the neutron rows of `flowing.coupled_block` are
the stagnant ones), so the born-type arrays are the stagnant system's,
as a static-fuel eigenvalue export would tally them. The salt moves
through the cells in +x at the medium's speed u > 0, and
`channel_network` carries the precursors with residence dx/u per cell:

1. `transport='mixed_cells'` (the default) is the first-order upwind
   chain, the precursor scheme of `flowing.coupled_block`. The flowing
   TFM and the flowing FV block are then the same discrete system, and
   `fv_response` returns the FV kernel for the TFM's modes and detectors
   (V9a, an identity).
2. `transport='plug'` is the exact characteristic transfer, second order
   in dx against the continuous problem. `absorption_flux_response`
   gives the cell-average flux response to a uniform absorption change,
   the counterpart of
   `flowing.harmonic_reference_cell_averages(..., delta_sigma_a=1)`
   (V9b).

The outlet at x = L returns through the loop to x = 0 or, with
`loop_time_s=None`, leaves the model (the open inlet of both 1-D
solvers). Further conventions:

- The steady state is computed apart from the operator's assembly:
  births x0 and k_flow are the Perron pair of
  `[(1 - beta) I + sum_f beta_f E_f(0)] P`, P the per-birth production
  transfer, and the FV comparison uses `nu_sigma_f/k_flow`. The stagnant
  values stay as `k_static` (= nu_sigma_f/sigma_a), `x0_static`,
  `psi_static`, and `phi0_static`.
- The shapeless source mode takes the prompt-born births per cell
  (groupings `pooled` and `family`) or x0 (`blind`); with flow the two
  differ, since the delayed births are transported.
- A births detector with `normalize='own'` divides by the steady births
  in its region, not by the production.
- `absorption_flux_response` is per unit delta sigma_a and per unit
  steady production, the normalization of the expm reference (card
  FL4). The steady production per unit birth rate is the production
  detector at s = 0, nu_sigma_f/sigma_a on the reflecting slab, and it
  exceeds 1 when delayed neutrons are lost out of the model. The first
  development run of FL4 normalized per unit birth, so it differed from
  the reference by exactly that factor (5.25e-3 at every mesh); the
  helper was then corrected to the card's definition, which is not a
  change of the criterion.
- `kernel_form_report` refuses a flowing model: its rule uses the
  stagnant N(s).

### 13.6 What is exact and what is approximate

Exact within the model, up to the Monte Carlo statistics of the
columns (card, "Physics"):

1. the neutron transfer of each born type from each birth bin, with its
   lifetime moments, for the static deck at the stated state (OpenMC,
   the build of record);
2. the precursor balance for the prescribed flow: decay at lambda_f, the
   transit times, the loop delay and return fraction, and recirculation
   to all orders; every created precursor decays somewhere, in or out
   of the model (FL1);
3. the zero-flow limit: with a stagnant network the flowing operator is
   the static operator (FL0).

Approximations, each named with its bound in every flowing operator
record (`flow.FLOW_APPROXIMATIONS`, `flow.py:110`):

1. **In-bin birth shape** (`in_bin_birth_shape`). A TFM column is
   conditional on the static in-bin birth distribution of its born type;
   flow moves the delayed births within a bin. Bounded by mesh
   refinement (C1 against C2, card P8 F3) and by eigen against
   uniform-in-fuel delayed-born columns (P7 DC6, a P8 variant).
2. **In-bin precursor creation** (`in_bin_precursor_creation`).
   Precursors are created uniformly in residence time within a `plug`
   bin, while the true creation follows the fission density; `mixed` and
   `mixed_cells` bins are well mixed. The error is second order in the
   bin length on smooth fields (FL4) and bounded by C1 against C2 (P8 F3).
3. **Delayed-born spectrum by family**
   (`delayed_born_spectrum_by_family`). A pooled delayed-born column
   mixes the family spectra in their static proportions, and flow
   changes the family mix per bin. Bounded by the `family` grouping
   (P4, P8).
4. **Born-type independence** (`born_type_independence`) of the
   production kernel, as for the static operator (12.6).
5. **Neutron transport in a moving medium**
   (`neutron_transport_in_a_moving_medium`). The salt speed, about
   20 cm/s in the core with the default flow, is about 1e-4 of the
   thermal neutron speed of about 2.2e5 cm/s. The frame effect on the
   reaction rates is neglected, not measured.
6. **The flow model** (`the_flow_model`). A flat core velocity (one
   transit time for every ring), well-mixed or plug heads, one volumetric
   flow rate, and a loop time from the literature (13.4). Not verified;
   P8 compares one integral value with a measurement, the circulation
   loss against the measured 212 pcm (card K1, P8 F2). The value of
   record is 210.840 +- 0.131 pcm on deck c3 (P12d, F2; deck c2: 216.09
   pcm, `docs/MSRE_OPENMC_TFM.md`, "Flowing fuel (P8)").
7. **Zero power** (`zero_power`). No temperature or density feedback, no
   at-power state, no void.

### 13.7 Limits of the P5 library

1. **No case keys.** The `run_tfm` schema and loader know no flow; the
   V9 case, the exports-case keys, and the flowing records come in P6.
2. **The residue cross-check.** `verification.complex_step_residue`, the
   split complex step of the V6 residue checks, uses scalar H_f and
   raises `TypeError` on a flowing operator. The flowing primary of P6
   needs a flow-aware split complex step; FL6 uses its own (the flight
   part with `E_f(0)`, the delay part with F = 1).
3. **Realization.** `realization.realize` refuses an operator built
   with a flow network, a stagnant network included (`TFMDataError`,
   since `d370057`); `tfm.solve` gives the flowing response. The
   realization reads the static blocks, the scalar decay constants, and
   `k_norm`, never the flow network: it carries one precursor state per
   family and receiving state with the stagnant H_f(s), so each
   precursor would decay where it is created and the transport would be
   omitted. Before the refusal it ran without a warning, and its
   frequency response for the source mode differed from the flowing
   solve by 0.795 of max|K| on a 16-cell manufactured slab
   (`msr_1g_flowing`, loop 40 s, `exponential` kernels; births and
   production detectors at 0.1, 1, and 10 rad/s), by 0.826 on the same
   slab with the open inlet, and by 1.017 on the graded 12-cell slab of
   the test module (D = 1.3 cm, two families, loop 3 s, r = 0.6; births
   detector at 0.01, 0.1, and 1 rad/s). These values were measured on
   the source of `df7a01c`, before the refusal, on the native and
   Haswell kernels alike, and are not of record
   (`00runs/tmp/TASK-20261012-04/P5/doc-writer/3/measure/before_guard_*.log`).
   Static operators still realize: on the V5 operator with
   `exponential` kernels, the default source mode, and the births and
   production detectors, the realization agrees with `tfm.solve` to
   1.7e-14 (native) and 1.4e-14 (Haswell) at 0.1, 1, and 10 rad/s, on
   the source of `d370057` (not of record;
   `00runs/tmp/TASK-20261012-04/P5/doc-writer/5/measure/static_realize_*.log`).
   The test module checks the same agreement on an 8-cell slab, within
   1e-11 (`test_static_operators_still_realize_and_give_the_wp5_scalars`).
4. **WP5.** The WP5 entry points that take an operator,
   `operator_blocks`, `rapid_scalars`, `rapid_slow_operator`,
   `overflow_sensitivity`, and `evaluate_replica`, refuse an operator
   built with a flow network, a stagnant network included
   (`TFMDataError` from `wp5._require_primary`, since `d370057`): the
   WP5 definitions are static-fuel ones and read the static production
   blocks. Before the refusal, on the 64-cell manufactured slab
   (`msr_1g_flowing`, loop 40 s), `wp5.rapid_slow_operator` returned a
   RAPID-slow variant built from the static blocks, and
   `wp5.rapid_scalars` stopped only because its identity W1 failed
   (5.270e-3 against 1e-12); with `check=False` it returned its scalars
   (the same logs, not of record). The card reports no flowing WP5
   quantity (P9: the RAPID-slow model has no flow).
5. **Dense operators only** (n_states <= 3000).
6. **One flow.** One transit time per channel, one volumetric flow
   rate, and no radial velocity profile. Flow-noise modes (a flow-rate
   fluctuation that modulates `E_f`, salt-carried perturbations along
   the path, voids) are out of the card's scope.
7. **Delayed-born states.** Emission is kept only where the static
   export has delayed-born states (13.2). The eigen delayed-born columns
   of the MSRE are sparse where the flow puts delayed births (the heads,
   the downcomer); card P7 replaces them with uniform-in-fuel columns
   (P7b, 13.8).
8. **Detector kinds of `realize`.** `realization.realize` raises
   `TFMDataError` before assembly for a detector whose `kind` is not in
   `DETECTOR_KINDS` (births, production, absorption), the manufactured
   `FluxDetector` included: the state-space realization has no output
   for it. The message names the kind and `tfm.solve` as the route. The
   realizations of the three kinds are unchanged.
9. **Default source mode.** `SourceMode` without `shape=` or
   `state_vector=` weights the prompt-born part of the steady births
   `x0`. When that part does not sum to a finite positive number, the
   mode raises `TFMDataError` ("no prompt-born birth state ...; give
   shape= or state_vector="). `check` runs it, so `tfm.solve` refuses
   before its first factorization; it was a scipy `ValueError` from a
   later step.

### 13.8 Replaced delayed-born columns (P7b)

Phase P7b of card TASK-20261012-04 (commit `aa9f779`, branch
`msre-p7b`, base `18e6be9`; merged into master at `fd9083a`) replaces the
delayed-born columns of the
pooled operator, and their time kernels, by the delayed-column kernel
of P7a (`docs/MSRE_OPENMC_TFM.md`, "Delayed-born columns (P7)"). The
case key is `operator.delayed_columns` (`docs/reference/tfm.md`, "Replaced
delayed-born columns"). The columns come from fixed-source runs whose
t = 0 source is uniform in the salt of one fueled C2 bin, so each is a
production per delayed-born neutron measured from that bin, where the
eigenvalue column divides the tallies of a few delayed-born births by
those births. The MSRE eigen columns are sparse where the flow puts
delayed births (13.2), and this removes that sparseness.

*Columns.* Let `b` be a born bin with a column and `i` a production
type (0 prompt, 1 to C the delayed families). The kernel's per-birth
array is the tally divided by the source share of the bin (zero outside
the source bins). In the pooled grouping the replaced column is

    G_i^(1)[d, b] = Gbar_i[d, b],

where `Gbar_i[d, b]` is the pooled per-birth production of type i in
destination d. The kernels of a set are averaged per born bin with the
weights `born_histories` (the plain mean in set order when equal), and
their standard deviations add in quadrature as for independent runs.
Type 0 is nu-fission minus the six delayed families, clipped at 0, the
form `operator.py` uses for prompt production; types 1 to C are the
delayed-nu-fission by family. A replaced column is not divided by the
eigen births `s_1[b]`: it is per birth already. The P3-convention
production rows weight it by the eigen birth fraction of its bin. The
prompt-born columns stay the eigen ones.

*State set.* The delayed-born states are exactly the bins with a column
(C2: 298, C1: 84), with or without eigen delayed-born births there. A
bin with eigen delayed-born births in any bound replica and no column is
refused, so no eigen state is lost. A replaced state at a bin without
eigen delayed-born births is a new state; the steady share of births in
such states is recorded.

*C1.* On the coarse mesh the columns are the salt-weighted aggregation
of the C2 columns (owner Q33):

    G^(C1)[D, B] = sum_{b in B} w_b sum_{d in D} G^(C2)[d, b],
    w_b = V_salt_eq[b] / sum_{b' in B, fueled} V_salt_eq[b'],

with `V_salt_eq = V_11 + phi_32 V_32` of the volume record the kernel
pins, and the destinations summed by nesting. The moments are
aggregated the same way. The raw C1 tally of the kernel is not used,
so a comparison of C1 with C2 (card P8 F3) does not test the delayed
columns independently on C1.

*Kernels.* A replaced element `(i, d, b)` takes its time kernel from
its own pooled moments: the mean time `M1/M0` and the shape from
`M0 M2/M1^2`, in the first form of the kernel policy (`two_moment`,
`gamma`, or `exponential`), directly tallied (kappa = 1) and whatever
`shape_source` says (owner Q34). Where the type's own moments lack a
positive M0 and M1, the total moments of the element stand in. Binned
and other non-moment policies are refused with the key, and so is
`delayed_kernel: instantaneous` (owner, 2026-10-23, after the P7b
review): it would give the replaced delayed-type elements F = 1 while
type 0 kept its own kernel, and the variant that needs F = 1 sets
`delayed_columns: null`. Approximation 4
of 13.6, born-type independence, then holds for the prompt-born columns
only.

*Steady shares.* At the operator's Perron pair, with `sum x0 = 1`, the
operator records: the share of steady births in the replaced states, the
share in states the eigen operator lacks, the eigen production by
delayed-born births over the total (which the columns replace), and the
share of the replaced columns' steady production that lands in bins
without a state of its receiving group. On the MSRE C2 case with the
P7a set (five replicas, `00runs/tfm_msre/2026-10-23/p7b-r1/C2_dc/`,
`eval/dc6b.json`; deck c2, superseded by c3 for results of record
(P12)) the first is 0.0065141 in every replica, the second and fourth
are 0, and the third is 0.00678 to 0.00692. On deck c3
(`00runs/tfm_msre/2026-11-23/p12d-r1/eval/dc6b.json`) the first is
0.0065157 in every replica, the second and fourth are 0, and the third
is 0.00684 to 0.00695.

*What stays approximate.*

1. The replaced columns have a uniform-in-bin salt birth shape
   (approximation 1 of 13.6, now with the shape of the source rather
   than of the eigenvalue run's few births), and flow moves the delayed
   births within a bin.
2. One pooled delayed-born energy spectrum serves every bin (P7a, limit
   1).
3. The set is a static-fuel kernel, and carries no claim about flowing
   fuel; the precursor flow is the network's (13.1 to 13.3).
4. Born-type independence holds for the prompt-born columns.
5. Only the pooled grouping takes the set. The `family` and `blind`
   variants of the MSRE cases run on the eigen columns, since a
   delayed-born column of the set is pooled (owner Q35).

*Checks.* The V6 identity checks run on the static operator with eigen
columns, as for flow, so they equal those of the case without the key.
The operators with replaced columns add a residue check (delay and
flight parts) and an additivity check; their values are in
`docs/VERIFICATION.md`, W3.

## 14. References

- `tools/tfm_a.py` (generator, run wrapper and exporter; artifact schema 2
  at commit `8a2e4e1`, first committed at `1597c83`; commit `a86934b` adds
  the `--openmc-binary` mtime check, the `binding` labels, `version_string`
  and the `exporter` identity, with the artifact schema unchanged).
- `tools/tfm_b.py` (TFM-B P2 generator, run wrapper, exporter, analysis,
  fixed-source and point-kinetics checks; commit `5d4d277`; deterministic
  ARPACK and shared provenance at `45e7393`; owner gate definitions at
  `108ec3f`).
- `tools/tfm_b_p3.py` (TFM-B P3 born-type generator, run wrapper,
  exporter, type-resolved analysis with gates G6 and G2, point-kinetics
  re-run; commit `bfeb4f8`, revised at `45e7393` and `108ec3f`; imports
  `tools/tfm_b.py`).
- `tools/tfm_provenance.py` (provenance and append-only I/O helpers shared
  by the three tools; commit `45e7393`; section 9).
- `reactors/TRIGA-OpenMC_v0/`: reference deck (geometry/materials/settings
  XML, sha256 per manifest).
- `00runs/tfm_a/2026-10-02-develop/export/manifest.json`: local,
  gitignored export manifest holding the exchange anchors (not in the
  repository); `00runs/tfm_a/2026-10-01-reexport/export/manifest.json`:
  the stock 0.15.3 smoke comparison.
- `00runs/tfm_b_p2/2026-10-02/analysis_run/`: local, gitignored TFM-B P2
  run tree (exports, `analysis/gates.json`, fixed-source and
  point-kinetics checks).
- `00runs/tfm_b_p3/2026-10-02/analysis_run/`: local, gitignored TFM-B P3
  run tree (born-type exports, `analysis/gates.json` G6, point-kinetics
  re-run); P3a neutrality evidence in `00runs/tfm_b_p3/2026-10-02/neutrality/`.
  `reprov/` (committed-tool regeneration, re-export and re-analysis,
  no transport) and `canonical/` (the P3 analysis of reference, made with
  the HEAD tools at `6c2a53a`) sit beside it.
- `00runs/tfm_b_p2/2026-10-02/gates_v2/` and
  `00runs/tfm_b_p3/2026-10-02/gates_v2/`: local, gitignored re-analyses
  under the owner's 2026-10-02 gate definitions (no transport).
- `src/msrnoise/tfm/` (TFM-C, card TASK-20261002-02; section 12) and the
  TFM-C P5 TRIGA runs `00runs/tfm_c/2026-10-04/p5-r5/{A,R1}/` (local,
  gitignored; cases `configs/tfm/triga_p3_{A,R1}.yaml`, code `c06aea7`;
  `p5-r3` (code `367b451`) and `p5-r4` (code `3a48918`) kept as
  history).
- `tools/tfm_c_attribution.py` (TFM-C P5, commit `502693c`): the
  attribution evidence of the TRIGA discrepancy register from committed
  code (`decompose`, `table`, `born-type`); its reproduction of the
  `p5-r5` evidence is `00runs/tfm_c/2026-10-05/attribution-p5-r5/`.
- `src/msrnoise/tfm/wp5.py` (TFM-C P8a, commit `2deb7d1`; section 12.9):
  the RAPID-comparable scalars, the RAPID-slow variant and its flavors,
  the identities W1-W5, the informative band and the overflow-bin
  sensitivity, with `WP5_DEFINITIONS` (each definition with its
  locator), run through `reporting.wp5` of an exports case. The P8a
  smokes `00runs/tfm_c/2026-10-11/p8a-smoke{,-r2}/` (local, gitignored)
  are scratch, not of record.
- `src/msrnoise/tfm/flow.py` and the flowing parts of `operator.py` and
  `manufactured.py` (card TASK-20261012-04 P5, commit `af4497a` on the
  branch `msre-flow`; section 13): the emission operator of a prescribed
  flow network, the flowing operator, and the manufactured flowing TFM.
- S. Dulla, P. Ravetto, and M. M. Rostagno, Ann. Nucl. Energy 31:1709
  (2004), doi:10.1016/j.anucene.2004.05.004: the MSRE-like hydraulics of
  the MOST benchmark, p. 1723 (section 13.4; knowledge-base card
  `docs/kb/sources/dulla-2004-ane31.md`).
- R. C. Robertson, "MSRE Design and Operations Report, Part I:
  Description of Reactor Design", ORNL-TM-728 (1965), Table 5.4,
  p. 102: the fuel-loop residence times that card TASK-20261012-04 takes
  for its P8 case (section 13.4; the card's fact R3). Private copy, cited
  only.
- The knowledge-base cards `docs/kb/sources/laureau-2017-ned316.md`,
  `mascolino-haghighat-2024-nse198.md` and `mascolino-2024-pne176.md`
  (the 2026-10-08 finding behind the 12.8 corrections).
- `docs/TRIGA_OPENMC_TFM.md`: TFM-A scope, WP5 work items 2-4, the OpenMC
  develop baseline, and the WP0 conventions items this document records.
- `docs/CONVENTIONS.md`: WP0 conventions draft (state layout, groups,
  harmonic/spectral conventions, normalization, delayed-beta semantics).
- `docs/BLUEPRINT.md` sections 3-4 (block-system harmonic equations,
  TFM role T4) and section 8 review addendum (nu-fission source is not
  thermal power; near-criticality conditioning caveats).
- Laureau, PhD thesis, Univ. Grenoble Alpes (2015); Laureau et al., NED
  316:112 (2017) -- TFM formulation and safety role (Blueprint section 7
  references; sections 12.8-12.9: Sections 2.2-2.3 and Eq. (1),
  p. 113, and Eqs. (2)-(3), p. 114).
- V. Mascolino and A. Haghighat, Nucl. Sci. Eng. 198:592 (2024),
  doi:10.1080/00295639.2023.2197844: the tRAPID TFM formulation and
  algorithm (sections 12.8-12.9: Eqs. (12)-(14), p. 596, (19), p. 597,
  (20)-(22), p. 598, (35)-(36), p. 600, (37), p. 601, (38)-(40),
  pp. 601-602, (41)-(42), p. 602, and (43)-(44), p. 603). V. Mascolino
  et al., Prog. Nucl. Energy 176:105391 (2024),
  doi:10.1016/j.pnucene.2024.105391: the RAPID kinetics validation on
  the JSI TRIGA Mark-II (sections 12.8-12.9:
  Eqs. (2)-(5), p. 3, Eqs. (6)-(7), p. 4, Section 4.2 and p. 9, Table 4,
  p. 10, and Section 5.1.1, p. 10, with Table 6, p. 11). Private copies,
  cited only.
- A. Laureau, T. Le Meute, T. Ligonnet and E. Merle, "Tool Developments in
  the OpenMC Code: Correlated Sampling and Transient Fission Matrix
  Approach Coupled to OpenFOAM", Nucl. Sci. Eng. 199 (sup1), published
  online 2024-06-20, print 2025, pp. S342-S354,
  doi:10.1080/00295639.2024.2357422 (journal text, Sec. IV: born-type
  fission matrices, `beta_eff` and `l_eff` from the block adjoint, Eqs.
  (2)-(3), MPI-version/jackknife uncertainty, Table I TFM vs IFP; kb card
  `laureau-2025-nse199`, which also lists the M&C 2023 values).

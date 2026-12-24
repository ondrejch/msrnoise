# Diffusion surrogate: the artifact contract

> The MSRE cases with a 9.4 s core transit correspond to 981 gpm on the
> model's core salt, not to the reactor's 1200 gpm.

Status: P1 of card TASK-20261015-01 (library only, no OpenMC),
code commits `a524815`, `b18da95`, `69e7df1`, `8511252`, and `04334bd`
on branch `wp2-p1`, merged into master at `35a3500`. Source:
`src/msrnoise/surrogate.py`, whose module docstring this note
follows. Sections 1 to 7 report no result of a run: P1 holds the
contract, the validation and the adapters. Section 8 (P2, branch
`wp2-p2`, tool commits `21a9fdd` and `ce74f36`, merged into master at
`beb0338`) documents the import tool and records the TRIGA pilot.
Section 8.8 (P3a, branch `wp2-p3a`, tool commit `4478096`) documents
the amendments made before the campaign of record. Section 8.9 (P3b,
merged at `c11e0f2`, tool commit `e4c75fe`) documents the second run
route, on a cluster worker. Section 8.10 (P4c1, merged into master at `5866cfd`, tool
commit `0316df3`) documents the plane-moment tallies and one pilot.
Section 10 (P4a, merged into master at `5f573b2`, code commit `5c61027`) documents the
per-cell scatter, the FV lambda-mode and the static comparison; its
S4 stopped at Delta rho = +2726 pcm.
Section 10.8 (P4c2, branch `wp2-p4c2`, code commit `f7bc1a3`) documents the
optional `transverse_leakage` member, `with_plane_homogenization`, and the
FV axial currents of `static_comparison`.
Section 11 (P4b, code commit `16d8d02`, master since `d730666`) documents the
noise kernels `K[omega, detector, mode]` of the TRIGA surrogate.
Section 12 (P7, master since `888c437`) records the evaluation of
FEMFFUSION, an outside program: license, build, tests, model map, and limits.
Sections 12.7 to 12.14 (P8, branch `wp2-p8`, tool commits `9aa38ab`,
`802484e`, `7a1e966`, and `e83e9d8`) record the cross-check of the surrogate's
solves against FEMFFUSION's.
Section 13 (P6c, branch `wp2-p6c`, code commit `9c0bc28`) documents the
flowing states and kernels with a loop of the MSRE sets.
Section 14 (P6b, branch `wp2-p6b`, runs only) records the MSRE campaign
of record, with its N10 change made after the results.
Section 15 (P9, branch `wp2-p9`, tool commits `751acc3`, `8be90f4`, and
`b650ea0`) states the
comparison of the surrogate with the TFM-C layer kernels; its runs of
record and readings are in 15.8 to 15.11 (P9b); 15.12 (P9c) is the
counterfactual method; 15.13 (P9d1) is the method of the attribution of
the beta and Lambda gaps; its readings of record (P9d1r) are in 15.13.5.
Section 16 (P6d, branch `wp2-p6d`, runs only) records the MSRE readings
and kernels with flowing fuel: the static readings, the circulation loss,
the flowing kernels against the exact reference, and the kernels of record.
Section 17 (P5s, branch `wp2-p5s`, runs only) reports the static birth
importance of the surrogate against the TFM's, with two owner rulings
made after the results.

## Contents

1. What a surrogate set is
2. The artifact (D1)
3. Arrays and conventions
4. Validation V1-V10 and the further refusals
5. Adapters A1-A5
6. The label (D13)
7. Judgment calls of the implementation
8. The import tool (`tools/mgxs_surrogate.py`, P2)
   - 8.8 P3a: the D4' estimators, the check verdict, and `--budget`
   - 8.9 P3b: the necluster run path
   - 8.10 P4c1: plane moments and radial leakage
   - 8.11 P6a: the MSRE deck profile
   - 8.12 R4b2a: the msre-c3 profile, raw RZ tallies, and the 'rz' layout
   - 8.13 R4b2b: the c3 r-z campaign of record
9. TRIGA campaign of record (P3)
10. Static state and static comparison (P4a)
    - 10.8 P4c2: the transverse-leakage member and the FV axial currents
11. Noise kernels (P4b)
12. FEMFFUSION evaluation (P7) and cross-check (P8)
13. Flowing states and kernels with a loop (P6c)
14. MSRE campaign of record (P6b)
15. The surrogate against the TFM-C layer kernels (P9)
16. The MSRE surrogate with flowing fuel (P6d)
17. Static importance against the TFM (P5s)

## 1. What a surrogate set is

A diffusion surrogate is multigroup diffusion data condensed and
homogenized from a continuous-energy (CE) OpenMC run (`openmc.mgxs`)
over the axial slices of a 1-D slab (layout `'z'`) or the cells of an
x-z grid (layout `'xz'`, y integrated). It is a model: CE neutronics
reduced to diffusion theory. It is a diffusion surrogate, a model, and
is labeled as one (section 6). A surrogate that matches the CE run
in a static quantity (k, the fission source) agrees statically; that
verifies no frequency response, and the dynamic comparison is a
separate question.

## 2. The artifact (D1)

An artifact is a directory with two files:

| File | Content |
|---|---|
| `surrogate.npz` | every array (mean and `<name>_std`) and one member `metadata` (0-d string, the metadata as JSON) |
| `manifest.json` | written last, the completion marker: `format` (`msrnoise.surrogate`), `format_version` (1), `model_fidelity`, `npz`, `surrogate_sha256`, an `arrays` table (per member: sha256 of its `.npy` bytes, shape, dtype), `metadata`, `labels` |

`SurrogateSet.write(directory)` writes the npz, then the manifest.
It creates the directory when absent and refuses (`ArtifactExistsError`,
a `ValueError` and a `FileExistsError`) a directory that holds any file:
artifacts are append-only. `SurrogateSet.read(directory)` checks, in
order, the manifest and its format, `model_fidelity`, the npz name and
sha256 against the manifest, the member set against the manifest's
table, every member's sha256, shape, and dtype, the npz metadata
against the manifest's metadata, the full validation of section 4, and
last the manifest's `labels` block against `labels()`. Every
refusal of a malformed artifact is a `ValueError`, within the limits
listed in section 4: since `b18da95` this includes a manifest `npz`
that is not the string `surrogate.npz`, an unreadable or corrupt zip
member, a member that is not a `.npy` array, and a metadata member
that is not JSON; the underlying zip, `.npy`, or JSON error is chained
as the cause.
`SurrogateSet.sha256` of a set in memory equals the sha256 of the file
`write` writes (section 7, item 3). A set read from another file that
section 4 accepts keeps that file's sha256, and `write` rewrites it
under another sha256.

## 3. Arrays and conventions

R regions, G groups, C precursor families. Every float array in the
table below has a partner `<name>_std` of the same shape, the standard
deviation of the mean (section 7, item 6); the edge arrays of the
metadata and the bool `chi_fallback` have none.

| Array | Shape | Meaning |
|---|---|---|
| `D`, `v`, `sigma_a`, `sigma_t`, `nu_sigma_f` | (R, G) | diffusion coefficient (cm), speed (cm/s), reduced absorption, total (diagnostic), nu times fission cross section (1/cm) |
| `chi_prompt` | (R, G) | prompt spectrum, each row sums to 1 |
| `scatter` | (R, G, G) | `scatter[r, g_to, g_from]` |
| `flux`, `fission_production` | (R, G), (R,) | CE run, per source neutron |
| `beta` | (C, G) | `beta[i, h]`, by the FISSIONING group h (flowing's convention) |
| `chi_delayed` | (C, G) | delayed spectrum of family i, by birth group |
| `lambda` | (C,) | decay constants (1/s), strictly increasing; attribute `lambda_` |
| `beta_region`, `lambda_region` | (R, C, G), (R, C) | diagnostics; 0 where a region has no fission |
| `chi_fallback` | (R,) bool | region without fission, given the global chi-prompt |
| `axial_current` | (R + 1, G) | optional, `'z'` only: CE axial net currents on the slice faces |
| `transverse_leakage` | (R, G) | optional, `'z'` only, >= 0 (1/cm), P4c2: a removal Sigma_L per slice and group (section 10.8) |

Metadata: `group_edges_ev` (G + 1, strictly decreasing),
`group_structure`, `layout` with `z_edges_cm` (`'z'`: R + 1 edges;
`'xz'`: Nz + 1) and, for `'xz'` only, `x_edges_cm` (Nx + 1),
`model_fidelity`, `approximations` and `provenance`.

Orientation conventions (also pointed to from `CONVENTIONS.md`):

1. Group 0 is the highest energy, and `group_edges_ev` decreases with
   the index, as `CONVENTIONS.md` fixes for the solvers. An artifact
   with increasing edges is refused (V5); the reader never reverses
   anything.
2. `scatter[r, g_to, g_from]`, the orientation of `flowing` and
   `mpact` (`flowing._neutron_block` removes the out-scatter without
   self-scattering, `scatter[:, g].sum() - scatter[g, g]`, and couples
   with `-scatter[g, h]`). Upscatter
   entries are accepted.
3. Slab coordinate `x = z - z_lo`, `z_lo = z_edges_cm[0]` (`'z'`).
4. In the `'xz'` layout, region `r = iz * Nx + ix`, x fastest (the
   OpenMC mesh-bin order). Only A3 (`material_set`, `material_yaml`)
   reads an `'xz'` cell in P1, as one region; the other layout-bound
   adapters refuse it (section 5). The layout is stored for the
   space-time work.

`provenance` must hold every key of `PROVENANCE_KEYS`: `generator`
(`'openmc.mgxs'` for the import tool), `openmc_version`,
`executable_sha256`, `libopenmc_sha256`, `openmc_commit`,
`build_record_sha256`, `deck_path`, `deck_sha256`, `cross_sections`,
`cross_sections_sha256`, `statepoint_sha256` (one per replica),
`seeds` (one integer per replica), `particles`, `batches`, `inactive`,
`mgxs`, `tallied_structure`, `condensation`, `domain`, `truncation`,
`host`.

## 4. Validation V1-V10 and the further refusals

Every rule is a `ValueError`, raised at construction of a
`SurrogateSet` and again by `read`. No reader renormalizes anything.
V1-V10 and the further refusals check the set; `read` adds the checks
on the artifact itself, listed after the table.

| Rule | Refused |
|---|---|
| V1 | a wrong shape or an unknown layout; `x_edges_cm` with layout `'z'`; `z_edges_cm` of another length than R + 1 (`'z'`); `axial_current` or `transverse_leakage` with layout `'xz'`; Nx * Nz != R (`'xz'`) |
| V2 | `D` or `v` not positive and finite; `sigma_a`, `nu_sigma_f` or `scatter` negative or non-finite |
| V3 | a `chi_prompt` or `chi_delayed` row with a negative entry or with `abs(sum - 1) > 1e-12`; with G = 1, any `chi_prompt` other than exactly 1.0 |
| V4 | `beta` negative, or a group with `sum_i beta_ig >= 1` (`operators.check_precursors`); `lambda` not positive or not strictly increasing |
| V5 | `group_edges_ev` not G + 1 finite, nonnegative, strictly decreasing entries |
| V6 | `model_fidelity` other than `'diffusion_surrogate'` (also in the manifest) |
| V7 | a missing provenance key; a `*_sha256` key that is not 64 lowercase hex digits; `statepoint_sha256` empty or malformed; `seeds` not one integer per state point |
| V8 | a `_std` array negative, non-finite or of another shape than its mean (also `_std` given without its mean) |
| V9 | no region with `nu_sigma_f > 0` |
| V10 | any NaN in an array or in the provenance |

Further refusals in the code, beyond V1-V10: a complex or non-numeric
array; non-finite or negative `sigma_t`, `flux`, `fission_production`,
`beta_region` and `lambda_region`; a non-finite `axial_current`;
a non-finite or negative `transverse_leakage`;
spatial edges not finite and strictly increasing; `chi_fallback` not a
bool array; a metadata string empty, `approximations` not a non-empty
list of non-empty strings; provenance values that are not JSON data;
metadata `regions`, `groups` and `families` that differ from the
arrays; unknown or missing npz members; a missing key in the
metadata.

Checks of `read` on the artifact (`b18da95`; before it, `read`
ignored the manifest's `labels` block and the `shape` and `dtype`
fields of its `arrays` table, so a tampered label or a false shape
was accepted):

- the manifest `labels` block must be a mapping equal, key by key, to
  `labels()` of the loaded set (D13): a changed `model_fidelity`,
  `surrogate_sha256`, `normalization`, or `approximations`, and a
  missing or extra key, are refused;
- each `arrays` entry must be a mapping whose `shape` (a list of
  integers) and `dtype` (the numpy `dtype.str`) equal the loaded
  member's;
- the `metadata` member must be a 0-d string array holding JSON;
- zip, member, `.npy`, and JSON errors, an unreadable file, and a
  manifest `npz` of another type or name become a `ValueError`,
  never a `TypeError` or `zipfile.BadZipFile`.

Checks added at `69e7df1`. Before it, a huge `.npy` shape raised
`MemoryError` and a deeply nested provenance `RecursionError`; both
are now a `ValueError`. `read` converts nothing. It accepts a member
only in these forms: a format 1.0 or 2.0 header; dtype `<f8`, `|b1`,
or `<U` as listed below; C order, or Fortran order when the manifest
entry's shape and dtype agree (the same values, read as stored, not
reordered or converted). Pickled objects are refused. The manifest
and the metadata member may be any JSON text of the same data, and
the npz any zip container that Python's `zipfile` reads. Manifest,
arrays-entry, and metadata keys that `write` does not write are
ignored. A set read from such a file keeps that file's sha256
(`SurrogateSet.sha256` and `labels()`), and `write` rewrites it
under another sha256.

- each member's `.npy` header (format 1.0 or 2.0) is parsed before
  the array is read. The header's shape and dtype must equal the
  manifest entry, and the data after the header must be exactly
  shape x itemsize bytes, so no declared shape allocates more than
  the member holds;
- the accepted member dtypes are `<f8` for every float array (the
  group and spatial edges included), `|b1` for `chi_fallback` (bytes
  0 and 1 only), and a 0-d `<U` string for `metadata` (no code point
  above U+10FFFF); a big-endian, float32, or integer member is refused;
- `format_version` (manifest and metadata), `regions`, `groups`, and
  `families`, and each of the `seeds` are checked by type: a JSON
  integer, not a boolean or a float;
- the manifest's `metadata` is compared with the npz metadata as JSON
  text with sorted keys, so `1`, `1.0`, and `true` differ;
- JSON data (the provenance) nest at most 64 levels, the provenance
  mapping itself level 1, at construction of a `SurrogateSet` and in
  `read`.

Header dimensions, added at `04334bd` (not at `69e7df1`). Each
dimension in a member's `.npy` header must be an integer from 0 to
2^63 - 1 on a 64-bit host (the code's bound is
`np.iinfo(np.intp).max`); a boolean, a negative value, or a larger
value is refused as a `ValueError` before the array is read.

Limits that remain:

- the npz file is read into memory whole, and a member is inflated to
  its zip-declared size before its sha256 is checked (`write` stores
  members uncompressed, so only a hand-made compressed member costs
  more than the file);
- a JSON key given twice keeps its last value (Python `json`);
- provenance values other than those V7 checks stay untyped JSON
  (e.g. `particles: 1000.0` stays a float);
- `write` writes native float64, so on a big-endian host `read`
  refuses `write`'s own files.

## 5. Adapters A1-A5

`regions`, `cell_arrays`, and `basis_state` are defined for layout
`'z'` only and raise on `'xz'`. `precursors()` and `uniform_scatter()`
do not check the layout (their data have no spatial index); A3 reads
an `'xz'` cell as one region, and A5 does not depend on the layout.

- **A1** `regions(u)` and `precursors()`. `regions(u)` returns
  `flowing` region dicts `dict(x0, x1, medium)` on `x = z - z_lo`, one
  medium per region (`D`, `v`, `sigma_a`, `nu_sigma_f`, `u`,
  `scatter`, `chi_prompt`, the material YAML's keys, as Python lists
  and floats) with its own (G, G) scatter and `chi_prompt`.
  `precursors()` returns the `flowing` list (`beta` per fissioning
  group, `chi`, `lambda`). `u` is finite and nonnegative.
- **A2** `cell_arrays(m, u)`: each region cut into `m` equal cells
  (`m` a positive integer): a `Mesh1D`, (G, n) `D`, `v`, `sigma_a`,
  `nu_sigma_f`, `chi_prompt`, the scatter as (G, G, n) in the order
  `[to, from, cell]`, and the region of each cell. `uniform_scatter()`
  returns the (G, G) scatter when every region's is bitwise equal and
  raises otherwise.
- **A3** `material_set(r, u=0.0)` and `material_yaml(r, u=0.0)`: one
  region as a `material_set` dict (validated by `config.validate`) or
  YAML text. Refused, naming the schema rule: G > 12, more than 12
  families, any `D`, `v`, `sigma_a` or `nu_sigma_f` of the region not
  positive (the schema asks exclusiveMinimum 0, so a reflector or a
  pure scatterer does not fit). Exponents are written signed with a
  mantissa dot (`1.8e+16`; PyYAML reads `1e-05` and `1.0e5` as
  strings). A header comment carries the D13 labels: the label, the
  generator, the surrogate sha256 (section 7, item 1), the
  normalization, and the approximation list, each as free text on one
  line (unsigned exponents in it written signed).
- **A4** `basis_state(mesh, phi0, u)`: an `mpact.BasisState` on a mesh
  whose cells each lie in one region (faces within 1e-9 L of a region
  edge count as on it; the mesh length must equal the slab length
  within a relative 1e-12),
  with the set's uniform scatter (otherwise `ValueError`),
  `chi_prompt` and `precursors()`; `u` obeys `BasisState`'s rule.
- **A5** `labels(normalization=None)`: the D13 label (section 6).

## 6. The label (D13)

Every artifact `msrnoise` makes from surrogate data carries
`generator`, `model_fidelity` (`'diffusion_surrogate'`), the surrogate
sha256, the normalization and the approximation list. `labels()`
returns exactly these; `write` stores them in the manifest, `read`
requires the stored block to equal `labels()`, and `material_yaml`
writes them in its header.
The default normalization is the set's own: coefficients are
flux-weighted ratios of CE tallies (independent of the source
normalization), and `flux` and `fission_production` are per source
neutron of the CE run.

The approximations (`APPROXIMATIONS`, the card's D13):

1. flux-weighted homogenization over each slice (the radial structure
   averaged);
2. Fick's law with `D = 1/(3 sigma_tr)`, in-scatter P1 transport
   approximation;
3. P0 isotropic scattering with multiplicity, reduced absorption;
4. one precursor set for the whole slab;
5. condensation with the static CE spectrum, held fixed under
   perturbation;
6. the stagnant limit u = 1e-8 cm/s with an open inlet (TRIGA);
7. the slab truncated with zero-flux faces;
8. no transverse-leakage term;
9. zero power, no feedback.

For a set with the `transverse_leakage` member (P4c2, section 10.8),
item 8 is false of its operators, so `labels()` states in its place
`MEMBER_TRANSVERSE_ITEM`: "(8) a transverse-leakage removal per slice
and group (the set's transverse_leakage member, added to sigma_a), the
same in the static and dynamic operators". The set's stored
`approximations` list, its metadata and its sha256 are unchanged (the
stored list is part of the sha256, so it still reads "no
transverse-leakage term"); the manifest's `labels` block, the
`material_yaml` header, the static-state record and the noise kernel's
labels carry the restated item. A set without the member, and a plane
set (`PLANE_APPROXIMATIONS` has no such item), give their list as it is.

Later phases add the labels `'multigroup_transport_random_ray'` for
random-ray products and `'continuous_energy_monte_carlo'` for CE
reference quantities (card D13); P1 accepts only
`'diffusion_surrogate'`.

## 7. Judgment calls of the implementation

These are choices of this implementation where the card is silent
or leaves room. None is a post-results decision (no run exists).

1. **Upper-case sha256 in the YAML header.** `material_yaml` writes
   the surrogate sha256 in upper case, so that no lowercase hex digest
   can contain a match of `[0-9]e[0-9]`, which the card's check reads
   as an unsigned exponent. The manifest keeps lowercase.
2. **`u = 0.0` default** for `material_set` and `material_yaml`: the
   `material_set` schema requires `medium.u`, and a surrogate carries
   no salt speed. The caller passes the speed when it has one.
3. **Deterministic npz bytes.** The npz is a stored (uncompressed) zip
   with fixed member times (1980-01-01) and mode, so its sha256 is a
   function of the content for a given numpy `.npy` writer and Python
   `zipfile` (the zip's `create_system` field differs on Windows). A
   surrogate's sha256 can then be quoted before the files exist, on
   the same software.
4. **Metadata in both places.** The metadata JSON is stored in the
   npz (member `metadata`) and in the manifest; `read` requires them
   to be equal.
5. **`lambda_` attribute.** `lambda` is a Python keyword, so the
   attribute of `SurrogateSet` is `lambda_`, while the npz key and the
   manifest use `lambda`.
6. **Missing `_std` arrays default to zeros.** A set built without
   standard deviations stores zero arrays, so a file always holds
   every `_std` partner. Zeros then mean "not given" as well as
   "exact"; the generator must supply real values.
7. **`axial_current` is optional** in `'z'` and refused in `'xz'`.
8. **`'xz'` region index** `r = iz * Nx + ix`, as above.

## 8. The import tool (`tools/mgxs_surrogate.py`, P2)

Card TASK-20261015-01 P2 adds the generator that P1 lacked:
`tools/mgxs_surrogate.py` (commits `21a9fdd` and `ce74f36`, the
latter the fix of the export manifest rule, `head_copy` and the
replica standard errors, on branch `wp2-p2`, base `63043ee`) imports
a continuous-energy (CE) OpenMC eigenvalue run
into the artifacts of sections 2 to 4 with `openmc.mgxs`. It is a
standalone script like the `tools/tfm_*.py` tools: the package never
imports it, and it imports `tools/tfm_provenance.py` and
`tools/tfm_b.py` (its `run`) unchanged. `openmc` and `h5py` are
imported lazily, by `generate` and `export` only. Everything it
writes is a model (`model_fidelity` `'diffusion_surrogate'`), and
static agreement of a surrogate with the CE run verifies no
frequency response.

### 8.1 Subcommands

| Subcommand | Reads | Writes | Where |
|---|---|---|---|
| `generate` | the deck directory (`geometry.xml`, `materials.xml`, `settings.xml`) | a run directory: the two deck files copied byte for byte, `settings.xml`, `tallies.xml`, `mgxs_spec.json` (last) | owl |
| `run` | the run directory, the pins | `run_info.json` and the OpenMC output through `tools/tfm_b.py run`, then `mgxs_run.json` (last) | tnas |
| `export` | the finished run directories (one per replica) | `surrogate_<layout>_<structure>/` (six artifacts), `replica_<seed>.npz`, `ce_reference.npz`, `ce_reference_replica_se.npz`, `variants.npz`, `export.json`, `manifest.json` (last) | owl |
| `check` | an export directory | `check.json`, `manifest.json` (last) | owl, no transport |

The usage lines of `--help` follow, verbatim, as of P3a (section
8.8 adds `--phase` to every subcommand and `--budget` to `check`).

```text
usage: mgxs_surrogate [-h] {generate,run,export,check} ...
usage: mgxs_surrogate generate [-h] --deck-dir DECK_DIR --out-dir OUT_DIR
                               --seed SEED --particles PARTICLES --batches
                               BATCHES --inactive INACTIVE
                               [--phase {P2,P3a,P3}]
usage: mgxs_surrogate run [-h] --run-dir RUN_DIR --openmc-binary OPENMC_BINARY
                          [--cross-sections CROSS_SECTIONS] --build-record
                          BUILD_RECORD [--threads THREADS]
                          [--preflight-wait-s PREFLIGHT_WAIT_S]
                          [--phase {P2,P3a,P3}]
usage: mgxs_surrogate export [-h] --run-dir RUN_DIR [RUN_DIR ...] --out-dir
                             OUT_DIR --build-record BUILD_RECORD
                             [--phase {P2,P3a,P3}]
usage: mgxs_surrogate check [-h] --export-dir EXPORT_DIR --out-dir OUT_DIR
                            [--budget BUDGET] [--phase {P2,P3a,P3}]
```

Exit codes: 0 on success; 1 when `check` finds a failed criterion (E1 to
E4, E6 to E8 as of P2; E1 to E4, E6, and E8 since P3a, section 8.8;
`check.json` and its manifest are written); 2 for
every other failure (invalid input, a refusal, a failed run or pin,
or a preflight that is not clear). Outputs are append-only: an
existing nonempty output directory is refused, and a record or
manifest is written last, atomically, as the completion marker.

Group order follows `docs/CONVENTIONS.md`: group 0 is the highest
energy. OpenMC `EnergyFilter` bins ascend in energy, so the tool
reverses every raw tally axis (`msrnoise_order`) and calls
`openmc.mgxs` `get_xs` with `order_groups='increasing'`. Scatter is
read with `row_column='outin'`, giving `scatter[r, to, from]`;
`beta[i, h]` is by the fissioning group h and `chi_delayed[i, g]` by
the birth group g. Mesh bins use the OpenMC flat order, x fastest, so
the `'xz'` region index is `r = iz * Nx + ix`.

### 8.2 The deck rule

`generate` copies `geometry.xml` and `materials.xml` byte for byte
and checks the copies by sha256. The deck's `settings.xml` must be an
eigenvalue run. Two kinds of element are treated differently
(`deck_settings_check`, `write_settings`):

1. **Refused.** A deck whose settings already set `<seed>`,
   `<entropy_mesh>`, `<mesh>` or `<secondary_birth_inheritance>`
   raises (exit 2, "refusing to override"), the `tools/tfm_b.py`
   rule. The tool refuses these four elements and overrides
   particles, batches, and inactive, as the next item says.
2. **Overridden and recorded.** `<particles>`, `<batches>`, and
   `<inactive>` take the values of the command line, and the deck's
   own values are written to `mgxs_spec.json` under
   `deck_settings_overridden`.

The tool then adds the seed, an entropy mesh (id 15, 8 x 8 x 4 over
[-90, 90]^2 x [-40, 40] cm, mesh A's box),
`<secondary_birth_inheritance>false</secondary_birth_inheritance>`,
and `<output><tallies>false</tallies></output>` (no `tallies.out`).
Integers only: `--seed`, `--particles`, `--batches`, and `--inactive`
must be positive (`--inactive` may be 0), with inactive below
batches.

### 8.3 Tallies

`tallies.xml` comes from `openmc.mgxs.Library` objects tallied in
CASMO-8; `export` rebuilds the same libraries from the spec (no
pickles) and refuses a state point whose tally table (ids, filters,
scores) differs from the spec's. The domains:

| Key | Domain | Types |
|---|---|---|
| `Z` | `RegularMesh` 1 x 1 x 80 over [-90, 90]^2 x [-80, 80] cm (2 cm slices) | `total`, `nu-diffusion-coefficient`, `diffusion-coefficient` (the variant), `reduced absorption`, `nu-scatter matrix`, `nu-fission`, `chi-prompt`, `inverse-velocity`, `beta`, `decay-rate`, `delayed-nu-fission`, `current` |
| `XZ` | `RegularMesh` 45 x 1 x 40, same box (4 cm cells, y integrated) | as `Z` without `current` |
| `G0` | the root universe | `nu-fission`, `chi-prompt`, `beta`, `chi-delayed`, `decay-rate`, `delayed-nu-fission` |
| `M` | every material of the geometry (183 for the TRIGA deck, all those of `materials.xml`) | `total`, `nu-diffusion-coefficient`, `reduced absorption`, `nu-scatter matrix`, `nu-fission`, `chi-prompt`, `inverse-velocity`, `nu-transport`, `consistent nu-scatter matrix`, `multiplicity matrix`, `absorption`, `chi`; correction `P0` (for the random-ray work of P5) |

Flux and nu-fission tallies by CASMO-8 group on the TFM meshes A
(8 x 8 x 4) and R1 (10 x 10 x 10) are added for P5. The pilot spec
holds 33 tallies. CASMO-4 and CASMO-2 are not tallied: `export`
condenses them with `Library.get_condensed_library` (fine reaction
rates and weighting fluxes summed over the fine groups, the
coefficient their ratio, D flux-weighted).

### 8.4 Pins and the tnas route

`run` refuses (exit 2, a `refused-<time>.json` record in the run
directory) unless all of the following equal the pinned values in
`PINS`: the sha256 of the executable and of `libopenmc`, the printed
commit hash, the sha256 of the cross-section file, and the sha256 of
the build record, whose own entries must agree. The values are those
of the TFM-C build of record (`openmc-p7b/`, branch `tfm-tallies-p7b`
at `refs/p7b2/build`, printed commit `407ddfefce3481d4d01a5942cf485b054f4d7978`)
and of the ENDF/B-VII.1 `cross_sections.xml`; they are in
`mgxs_run.json` of the pilot (section 8.7). The executable is given
by its full path, `OMP_NUM_THREADS` must equal `--threads` (default
12), and the inputs' sha256 must equal the spec's. The preflight
(`preflight`, the rule of the P7c1 phase) requires no `Runner.Worker`
process (a CI job), a 1-minute load below 2, and no process whose
name contains `openmc`; with a busy host it polls every 15 s for up
to `--preflight-wait-s` (default 300 s), and not clear exits 2. A CI
job on the host is not waited for. Then `run` calls `tools/tfm_b.py`
`run` unchanged and records the peak resident memory of the child
processes (`getrusage` over `RUSAGE_CHILDREN`).

OpenMC transport runs on tnas (AGENTS.md, "Environment
Assumptions"): sync with the owner's `rsync` command, put a
`git archive` snapshot of the tool under
`tnas:~/git/noisedt-sim/00runs/...`, run `run` there with the
build-of-record paths, and copy the outputs back to a fresh directory
under owl's `00runs/` with equal sha256 lists. `generate`, `export`,
and `check` run on owl. `export` and `check` need the repo's `.venv`
with the `openmc` python package (`export`) and, for the artifacts,
`msrnoise.surrogate` from the tree being checked (set `PYTHONPATH`
for a worktree).

### 8.5 Export: truncation, statistics, and fallbacks

This is the export of P2. Since P3a the record `scatter` and `D` of
the `'z'` and `'xz'` layouts use the D4' estimators of section 8.8;
the truncation, the statistics, and the fallbacks below are unchanged.

`export` reads one or more replicas and writes, for each of the
layouts `'z'` and `'xz'` and the structures CASMO-8, -4 and -2, one
artifact of section 2 (six in all, `surrogate_z_casmo-8` and so on),
each read back with `surrogate.read` and compared bitwise with the
set it was built from.

1. **Replica mean.** The record surrogate is the mean over replicas
   of each coefficient, a mean of ratios, so it carries a bias of the
   order of the relative variance. The stored `_std` is
   `sqrt(sum_r std_r^2) / n`, where `std_r` is the OpenMC batch
   standard deviation of replica r, propagated through the
   `openmc.mgxs` tally arithmetic, treating the components as
   uncorrelated. With one replica `_std` is that replica's. The
   spread over replicas is not stored beside the coefficients; it is
   stored for the CE reference quantities, as the replica standard
   errors of item 8 (NaN for one replica).
2. **Speed.** `v = 1 / (1/v)` from the `inverse-velocity` type, with
   the delta-method standard deviation `std(1/v) / (1/v)^2`.
3. **Delayed data.** `beta[i, h]` and `chi_delayed[i, g]` are
   collapsed over the root universe (`G0`), one set for the whole
   slab; per-region `beta_region` and `lambda_region` are kept as
   diagnostics. `lambda_i` is the decay-rate type of `G0`, per family:
   the decay rate weighted by the delayed nu-fission, summed over
   groups, divided by the delayed nu-fission, with no energy filter.
4. **The chi fallback.** A region whose analog prompt nu-fission
   (the chi-prompt denominator) is exactly 0 takes `G0`'s chi-prompt,
   per replica, and is flagged in `chi_fallback`; in the mean, a
   region is flagged when any replica used the fallback. It is never
   replaced by a uniform spectrum.
5. **The z truncation (D5).** The kept slices are the contiguous
   range holding every slice with fission (`fission_production`
   above 0), extended downward and upward one slice at a time while
   every CASMO-2 group's replica-pooled flux relative standard error
   in the next slice is at most 0.02. The slab then ends at the outer
   faces of the outermost kept slices (`zero_flux` is the caller's
   choice at the adapter). The record keeps the dropped flux fraction
   per group, the slice at which each extension stopped with its
   errors, and the largest relative error over the kept slices (the
   fission range is kept whatever its error).
6. **The xz truncation.** Not fixed by the card: it was fixed in
   the tool before the pilot ran. The kept rows are the 4 cm
   rows that intersect the kept z slices; the kept columns are the
   contiguous range holding every column with fission in those rows,
   extended outward while every bin of the next column in those rows
   has every CASMO-2 group's flux relative standard error at most
   0.02; a kept bin with no flux in a fine group raises.
7. **CE reference quantities** (`ce_reference.npz`): `k_combined` and its
   standard deviation, the global `leakage` tally, the entropy (per
   batch, and its active-batch mean),
   per-slice fission production (also normalized to unit total),
   per-slice per-group flux and axial net current for each structure,
   and the flux and nu-fission of the meshes A and R1. The axial
   current is the net +z current on each face of the Z mesh, from the
   mesh-surface tally (bin = 12 * i_mesh + 4 * dim + code, code 0
   outgoing min, 1 incoming min, 2 outgoing max, 3 incoming max).
   The arrays hold three kinds of value. `entropy_per_batch`
   (replicas by batches), `entropy_active_mean`,
   `k_combined_per_replica` and `leakage_per_replica` (replicas by
   2: value and OpenMC standard deviation) have one row or entry per
   replica. The replica-mean quantities are `k_combined` and
   `leakage` (two entries: the mean over the replicas of the values,
   and the propagated standard deviation), `z_fission_production`,
   `z_fission_production_unit_total`, and the `z_flux__*`,
   `z_axial_current__*`, `A_*` and `R1_*` arrays, as in item 8. The
   rest are neither: the `_std` arrays (propagated batch standard
   deviations, item 1), `k_combined_replica_sd` and
   `leakage_replica_sd` (the sample standard deviation of the
   per-replica values, `ddof` 1, NaN for one), and `z_edges_cm` (the
   Z mesh edges).

8. **Replica standard errors** (`ce_reference_replica_se.npz`, added
   by `ce74f36`). The file holds `n_replicas` and, under the same key
   as in `ce_reference.npz`, the standard error of every
   replica-mean quantity there: the sample standard deviation over
   the replicas (`ddof` 1) divided by `sqrt(n)`, NaN for one replica.
   `entropy_active_mean` there is 0-d: the standard error of the
   mean of the per-replica `entropy_active_mean` values of
   `ce_reference.npz`. Each replica is taken with its own total
   where the quantity is normalized
   (`z_fission_production_unit_total`), and `k_combined`
   and `leakage` are the estimates, `entropy_active_mean` the mean
   over the active batches. `export.json` records the definition and
   the key list under `statistics.replica_standard_errors`. These
   standard errors hold every correlation within a replica (between
   groups, regions, and batches).
9. **Limit of the batch standard deviations.** Every `_std` array
   propagates the OpenMC batch standard deviations of the tallies
   as uncorrelated, and the tool does not measure the correlation
   (the state point holds no batch-wise values). Hence a sum over
   groups (`fission_production_std`, the coarse-group
   `axial_current_std`, the condensed weighting fluxes, and so the
   CASMO-2 flux standard deviation on which the D5 truncation
   rests) understates its standard deviation when the groups are
   positively correlated. A ratio of positively correlated tallies
   (a coefficient) and a difference of them (the net current from its
   partial currents) overstate it, and a condensed coefficient has
   both, so the sign of its error is unknown. The module
   docstring and `export.json` (`statistics.batch_std_limit`) state
   the same. The replica standard errors are the standard errors of
   the CE reference quantities.
10. **The export record.** `export.json` lists, for each replica
   under `replicas[]`, its run directory, seed, state point name and
   sha256, the sha256 of its `summary.h5` (`summary_sha256`), the sha256
   of its spec, run info, and run record, host,
   `libopenmc_sha256`, `openmc_commit_printed`, and a `meta` block: the
   state point's settings (`seed`, `particles`, `batches`, `inactive`,
   `n_realizations`), `runtime`, `date_and_time`,
   `openmc_version_statepoint`, and `statepoint_version`
   (a plane export adds `plane_moments`, the tally ids of the plane
   set, to `meta`). `statepoint_version` holds the OpenMC version, not the state
   point's format number: it duplicates `openmc_version_statepoint`,
   both read as `[int(x) for x in sp.version]`
   (`tools/mgxs_surrogate.py:3021-3022`), so the two always agree.

The `variants.npz` file holds the 'diffusion-coefficient' variant of
D per layout and structure (open question OQ-13 of the card); no
artifact uses it.

### 8.6 Check

This is the check of P2, as committed at `ce74f36`. Since P3a, E7
is reported and no longer judged (E5 was already reported only in
P2), E7' and three further values are reported, E4(a) and E5 read
both scatter forms, and an export made before P3a is refused
(section 8.8).

`check` takes no transport. It verifies the export manifest, then
reads the replica arrays and evaluates:

| Item | What it tests | Tolerance |
|---|---|---|
| E1 | the recorded pins equal `PINS` (the refusals themselves are unit-tested with stubs) | equal |
| E2 | the run directory's `geometry.xml` and `materials.xml` (and the deck's `settings.xml` as recorded) equal the TRIGA v0 deck's sha256; a deck with `<seed>` is refused | equal |
| E3 | every artifact passes `surrogate.read`, with the recorded sha256 | equal |
| E4a | for each region and coarse group, the CASMO-2 and CASMO-4 rates of `nu_sigma_f`, `sigma_t`, `sigma_a` and `scatter[G, H] phi[H]` equal the sums of the CASMO-8 rates | 1e-12 relative |
| E4b | the Z and XZ layouts, both summed to 4 cm slices, give equal flux and nu-fission rates per slice and group | 1e-10 relative |
| E4c | the sum over Z slices of the nu-fission rate equals `G0`'s, per group | 1e-10 relative |
| E4d | every raw chi_prompt (fissile region) and chi_delayed sums to 1 | 1e-12 |
| E5 | identity B1, `sigma_a + sum_g' scatter[g', g] = sigma_t`, as a pooled z statistic with the Sidak critical value at family level 1e-3 over the m tests; reported only (the criterion is R2 in P3) | reported |
| E6 | each artifact equals a rebuild from the replica arrays, bitwise | equal |
| E7 | cost: `T3 = 5 x 5e4 x 150 / r_p`, with `r_p` the histories per second over inactive plus active batch time | `T3` at most 4 h |
| E8 | peak resident memory of the run | at most 8e9 B |

The manifest check comes first. Since `ce74f36` the export manifest
lists every file below the export directory except itself, the six
nested `surrogate_*/manifest.json` included (the top-level
`manifest.json` is exempt by its path relative to the export, not by
its file name). `check` refuses, with exit 2, a listed file whose
sha256 changed, a file on disk that is not listed, and a listed file
that is missing. Before `ce74f36` the exemption was by file name, so
a changed nested manifest went unnoticed.

The tool record in `export.json` and `check.json` (`tool_record`)
also holds, since `ce74f36`, a `head_copy` block: the running file's
path and sha256; the repository and its `HEAD`; the path of the
blob compared (`head_path`, the running file's own path in the
repository, or the fallback `tools/mgxs_surrogate.py` for a snapshot
such as a `git archive` copy under the ignored `00runs/`, flagged by
`head_path_is_running_path` false); the sha256 of `HEAD`'s blob
(`git cat-file blob`, no filters); and `equal`, the two sha256
compared. `equal` is false, with `head_reason`, when no blob exists
or no repository encloses the file. `run` queries no git (it runs on
a copy under `00runs/` on tnas).

E9 (the deck files and every `tools/tfm_*.py` unchanged) is not
evaluated by the tool: it is a `git diff` of those paths, listed in
`check.json` as `evaluated_by_tool: false`. On the committed tool,
`git diff --stat 63043ee 21a9fdd` lists `tools/mgxs_surrogate.py`
only.

### 8.7 The TRIGA pilot (record)

The pilot ran the whole chain once, with the settings of the card:
seed 2001, 2e4 particles per batch, 40 batches of which 20 inactive,
12 threads on tnas, the build of record, the TRIGA v0 deck
(`reactors/TRIGA-OpenMC_v0/`, whose own settings were 1e4 particles,
150 batches, 50 inactive, overridden). The record is
`00runs/wp2_surrogate/2026-10-16/p2-pilot/` (not committed: it holds
deck-derived numbers). The export and check ran on owl with the tool
file of sha256 `ac626361...7f29c`, which the run on tnas also used
(`tool_snapshot/`) and which equals the committed file at `21a9fdd`.
The `repo_head` field in these records names the base `63043ee`,
because the tool was not yet committed when they were written.

These records are history. The pilot's original export (`export/`)
and check (`check/`) predate the manifest rule of section 8.6: their
manifest leaves out the nested
`surrogate_*/manifest.json` files (it exempted every file named
`manifest.json`), and they carry no `head_copy` block
and no `ce_reference_replica_se.npz`. A fresh export from `ce74f36`,
made from the same state point, is in `p2-pilot/export_ce74f36/`,
and its check in `p2-pilot/check_ce74f36/`; the manifest of that
export has sha256 `8234012f...bb02c`. The values below are those
of the original records. The new export is not quoted here.

Every criterion passes (`check.json`: `pass` true, E1 to E4, E6 to E8 each
true; exit code 0). The values below are from `check/check.json`
unless another file is named.

| Quantity | Value | Source |
|---|---|---|
| E1 pins | all five equal `PINS` | `check.json` E1 |
| E2 deck | `geometry.xml` `b849d8b8...607d2`, `materials.xml` `ede8507b...c23f8` equal; `seed_deck_refused` true | `check.json` E2 |
| E3, E6 | six artifacts read; no unequal array in any | `check.json` E3, E6 |
| E4a, largest | 3.07e-16 relative (tolerance 1e-12) | `check.json` E4 |
| E4b, largest | 1.69e-15 (flux), 1.27e-15 (nu-fission rate); tolerance 1e-10 | E4 `b` |
| E4c, largest | 1.47e-15 (tolerance 1e-10) | E4 `c` |
| E4d, largest | 2.44e-14 (`G0` chi_prompt; tolerance 1e-12) | E4 `d` |
| E7 cost | `r_p` = 2687.76 histories/s; batch time 297.65 s; `T3` = 13952 s = 3.876 h (cap 4 h) | E7 |
| E8 memory | peak 1,072,308,224 B (limit 8e9 B) | E8 |

Run and export facts:

| Quantity | Value | Source |
|---|---|---|
| `k_combined` | 0.995882 +- 0.001190 (one replica, so no replica spread) | `export/export.json`, `ce_reference` |
| leakage (global tally) | 0.0036000 +- 0.0001046 | same |
| entropy, mean of the active batches | 3.3412 | same |
| time, inactive / active batches | 32.56 s / 265.08 s | `export.json`, replica `meta.runtime` |
| wall time of `run` (wrapper) | 306.88 s | `back/.../mgxs_run.json` |
| preflight wait before the run | 1878.6 s in 126 polls, then clear (load 1.72) | `mgxs_run.json`, `preflight` |
| tallies in the state point | 33, equal to the spec's table | `export.json` meta |
| z truncation | slices 20 to 58 (39 slices, z from -40 to 38 cm); fission in slices 20 to 49; below it stopped at slice 19 (relative error 0.0282, 0.0255 in the two CASMO-2 groups), above at slice 59 (0.0178, 0.0203) | `export.json`, `truncation.z` |
| z dropped flux fraction | CASMO-2: 0.0036 and 0.0162; CASMO-8: 0.0030 to 0.0184 | same |
| xz truncation | columns 16 to 28, rows 10 to 29: 260 cells; dropped flux fraction CASMO-2: 0.174 and 0.352 | `truncation.xz` |
| chi fallback | 9 of 39 z regions and 108 of 260 xz cells | `export.json`, `artifacts` |

The largest relative error over the kept z slices is 0.0203, above
the 0.02 bound: it lies in the fission range, which the rule keeps
whatever its error. The dropped flux of the xz layout is large
(0.174 and 0.352 of the CASMO-2 flux): the xz artifact is a
space-time export (P7), used by no solver of this card.

The E5 report (B1, Z layout, CASMO-8, 39 regions x 8 groups, so
m = 312 tests, one replica) is: largest pooled |Z| = 10.30, Sidak
critical value 4.657, 12 of 312 tests above it; the largest |Z| by
group, highest energy first, is 10.30, 2.56, 1.83, 9.24, 8.04, 2.85,
2.01, 2.29; and the largest `|r| / sigma_t` is 0.540. This is a
report, not a verdict: the criterion on B1 is R2 of the P3 campaign, and
nothing is preregistered for this value. The pilot's statistics
(20 active batches of 2e4 particles) are those of a cost probe, not
a campaign of record.

The cost projection puts the P3 campaign (5 replicas of 5e4
particles and 150 batches) at 3.876 h, 3.1 % below the 4 h limit of
E7 (the check passes). The projection is linear in the histories and
uses the rate over all batches, inactive included. That rate hides a
split. The pilot's inactive batches ran at 12284.6 particles/s and
its active batches at 1508.9 particles/s (`run_stdout.log` of the run
directory); their runtimes, 32.56 s and 265.08 s, are the state
point's (`export.json`, `meta.runtime`). At the split P3 plans, 50
inactive and 100 active batches, the same two rates give 4.88 h. That
is a projection, not a measurement. It lies above the 4 h of E7 and
above P3's time stop of 4.84 h. E7 as defined passes (3.876 h). Owner
decision of 2026-10-17: P2 lands first, then an addendum to the card
sets P3's budget, with options, before P3 starts.

Sources in `00runs/wp2_surrogate/2026-10-16/p2-pilot/` (sha256 of the
files read):

| File | sha256 |
|---|---|
| `check/check.json` | `84bfa8332a72198507953d282ab3281b44fc047cabc9a7012170b66379f2b2c0` |
| `export/export.json` | `63c4286ba5b91e8c4a6785a4865ecbd1b432855bb078c6dbaa15f96c414d69cb` |
| `export/manifest.json` | `4a9a6a3c8995239d563f0632ef76b65ade87239091f11de238aa514e7a70fde8` |
| `back/run_seed2001/mgxs_run.json` | `5f2a3ad93436bf46dae9c0692637a084436a3c61628b33dcb8f3e0db6da2ec06` |
| `back/run_seed2001/statepoint.40.h5` | `13b5b9b41dddcd04ff90f1e382dbc2307fdd28110fd85c76cfd57cf3c53e834c` |

### 8.8 P3a: the D4' estimators, the check verdict, and `--budget`

Card TASK-20261015-01, phase P3a (commit `4478096` on branch
`wp2-p3a`, base `de2b245`; the tool's sha256 is `bc986be4...5d09`)
amends `tools/mgxs_surrogate.py` before the campaign of record
(P3). `generate` and `run` are unchanged apart from the new
`--phase` label, so the tallies, the spec, and the pilot's state
point stay valid. The pilot's own checks of
section 8.7 and the P3 addendum ("P3 addendum (2026-10-17): options
before P3", on the card) are the sources.

**Post-results changes.** Every change below was made after the
pilot's numbers were seen (section 8.7). The owner accepted the
recommended set on 2026-10-17 (card, Execution record). Each is a
post-results change, not a preregistered one. The originals stay on
the card, beside the amended text, with the pilot outcome that
motivated the change:

| Item | Original (P2) | As amended (P3a) | Kind |
|---|---|---|---|
| D4, record `scatter` and `D` | openmc.mgxs `nu-scatter matrix` (analog rate over the analog flux) and `nu-diffusion-coefficient` (D = 1/(3 Sigma_tr), Sigma_tr = total/flux (tracklength) minus P1/flux (analog)) | D4' below | estimator change |
| E7 | `T3 = 5 x 5e4 x 150 / r_p` at most 4 h, in the verdict | E7' below; E7 reported only | redefinition |
| verdict | E1, E2, E3, E4, E6, E7, E8 | E1, E2, E3, E4, E6, E8 | E7 reported only (E5 was reported only in P2) |
| R4(a) | dropped flux at most 1e-4 per CASMO-2 group (P3) | at most 1e-3, with R4(a2) reported; judged in P3 | loosening, P3 |
| R4(b) | CE leakage at most 1e-3 per source neutron (P3) | `R4(b)'`: reading of the radial leakage in pcm, stop above 500 | loosening, P3 |
| R7 | relative error at most 2e-3, hard (P3) | `R7'`: read at 2e-3, stop above 5e-3 | loosening, P3 |

The R4(a), R4(b), and R7 rows are judged by P3, not by this tool.
The tool reports the values and their readings.

#### The D4' estimators

For a region r (a Z slice, or an XZ cell) and a CASMO-8 group g,
let phi_TL be the tracklength flux of the `total` MGXS (the
`flux` array), R_an[r, g -> g'] the analog rate of the
`nu-scatter matrix` MGXS (its `nu-scatter` tally, Legendre P0), and
P1[r, g] the analog P1 in-scatter moment of the
`nu-diffusion-coefficient` MGXS (its `scatter-1` tally, Legendre P1;
the EnergyoutFilter bin is read as the group, as `openmc.mgxs`
does). With `sigma_t = total / phi_TL`:

    scatter[r, g', g] = R_an[r, g -> g'] / phi_TL[r, g]
    D[r, g] = 1 / (3 (sigma_t[r, g] - P1[r, g] / phi_TL[r, g]))

A non-finite scatter or D is set to 0 only in a bin without
tracklength flux; where the flux is positive it is refused (fix
`40183a5`). None occurs in the exports of record: a scan of all 289
npz files found none.

Condensation to CASMO-4 and CASMO-2 sums R_an and phi_TL over the
fine groups before the division. A condensed D is the phi_TL-weighted
mean of the fine D, the `openmc.mgxs` rule. The standard deviations
follow the tally arithmetic (uncorrelated, condensed sums in
quadrature), as in section 8.5:

    std(scatter) = sqrt(std(R_an)^2 + (scatter std(phi_TL))^2) / phi_TL
    std(D) = D std(tr) / tr, tr = sigma_t - P1 / phi_TL
    std(tr)^2 = std(sigma_t)^2
                + (std(P1)^2 + (P1 std(phi_TL) / phi_TL)^2) / phi_TL^2

The cause (P3 addendum, R2). The simple `nu-scatter matrix` of
`openmc.mgxs` divides the analog rate by the analog (collision)
flux. In the 11 low-density materials of the deck (air and gas), which
hold 10.9% of the tracklength flux, the collision estimate of the flux
differs from the tracklength one by -100% to +60% per material
(measured on the pilot record of section 8.7), while the `total` and
`absorption` rates are divided by the tracklength flux. D4' keeps the
analog rate (no tracklength `nu-scatter` tally exists in CE mode) and
divides it by the tracklength flux, so that identity B1,
`sigma_a + sum_g' scatter[g', g] = sigma_t`, is not broken by two
different fluxes. It is an export-time change: no new tally, no
transport.

The `openmc.mgxs` values remain, with their meaning unchanged:

- in `variants.npz`, `<layout>__<structure>__scatter_openmc_mgxs` and
  `__D_openmc_mgxs`, each with `_std`, and the existing
  `__D_diffusion_coefficient`; the new
  `__D_diffusion_coefficient_tl` is the D4' rule with the non-nu P1 of
  that MGXS;
- in each `replica_<seed>.npz`, `scatter` and `D` (D4') and
  `scatter_openmc_mgxs` and `D_openmc_mgxs`; `scatter_flux` keeps the
  analog flux.

`export.json` records the rule under `estimators` ("analog rate over
the tracklength flux; card P3 addendum D4'"). G0 and the material
library M are unchanged.

#### The check verdict and the reported values

The verdict is E1, E2, E3, E4, E6, and E8 (`check.json` `verdicts`,
`verdict_rule`); `check` exits 1 only when one of these fails. E4(a)
runs twice: on the record `scatter` with `flux`, and on
`scatter_openmc_mgxs` with `scatter_flux`, each within 1e-12.
Reported, not judged:

1. **E5 (B1).** The pooled statistic of section 8.7 on the record
   scatter, and, under `openmc_mgxs`, on the variant; the replica
   spread statistic when there are two or more replicas. The
   criterion on B1 is R2 in P3.
2. **E7.** The P2 formula, with its P2 meaning.
3. **E7'** (`E7_prime`). The split-aware cost of the P3 addendum,
   from the state point's own runtime: with `t_in`, `t_act`, `t_tot`
   the times of the inactive batches, the active batches, and the
   total, and N_p, I_p, A_p the run's particles, inactive batches,
   and active batches,

       r_in = N_p I_p / t_in, r_act = N_p A_p / t_act,
       t_0 = t_tot - t_in - t_act,
       T' = n (t_0 + N (I / r_in + A / r_act))

   for the budget of n replicas of N particles, I inactive and A
   active batches. The record holds `r_in`, `r_act`, `t_0`, `T'`, the
   cap C = 5.5 h (19800 s), the two time stops of the addendum (1.25 T'
   for the total and 1.25 T' / n for one replica), and the checkpoint
   (after the first replica: stop before the next when n times its
   `t_tot` exceeds C). They are reported; P3 proceeds when T' is at
   most C.
4. **R4(a2).** The CE net outward current through the two truncation
   faces, summed over groups, per source neutron, and
   `delta_rho_T = 1e5 (J_out,k0 + J_out,k1+1) / k_combined` pcm,
   with reading "negligible" at most 50 pcm and "stated" above. Also
   the CASMO-2 absorption fraction outside the kept slices, and the
   dropped flux fraction of R4(a)' (judged in P3).
5. **R4(b)'.** `L_ax = -J[0] + J[Nz]` at the Z-mesh end faces,
   `L_rad = L - L_ax`, and `delta_rho_L = 1e5 L_rad / k_combined` pcm.
   Reading: at most 100 pcm "negligible", at most 500 pcm "stated",
   above 500 pcm stop for the owner (`stop_for_owner`).
6. **R7'.** On the fueled slices (at least 1e-3 of the fission
   production), CASMO-2, every group: x = record `_std` / |value| of
   `nu_sigma_f`, `sigma_a`, `D`, and `scatter[1, 0]`. Reading: x at
   most 2e-3 "precise", at most 5e-3 "stated" (listed), above 5e-3
   stop for the owner. Beside it, x of the `openmc.mgxs` variants of D
   and the scatter, and the replica-spread relative standard error
   (null for one replica).

The reported values of R4(a2), R4(b)', and R7' are computed from
batch statistics, and their uncertainties are batch standard
deviations (the replica standard errors are null for one replica).
Their readings are not verdicts of this tool.

#### `--budget` and `--phase`

`check --budget n,N,I,A` sets the E7' budget (default 5,50000,50,100,
the budget B0 of the P3 addendum: 5 replicas of 5e4 particles, 50
inactive and 100 active batches). `--phase {P2,P3a,P3}` on every
subcommand sets the phase recorded in the records and manifests
(default P3); it changes no value. The usage lines are in section 8.1.

#### Exports made before P3a

`check` refuses, with exit 2, an export whose replica arrays lack
the D4' keys (no `scatter_openmc_mgxs`): "an export made before P3a;
export the state points again with this tool". A pre-P3a export such
as `p2-pilot/export_ce74f36/` is therefore checked by the P2 tool
only; the P3a tool re-exports from the same state points.

#### The pilot re-export (pilot statistics, not P3 results)

The re-export of the pilot state point (seed 2001, 2e4 particles per
batch, 20 inactive and 20 active batches) of record is in
`00runs/wp2_surrogate/2026-10-17/p3a-verifier-r1/` (not committed: it
holds deck-derived numbers). It is a clean re-export from `a4505ef`
(`repo_dirty` false, `head_copy.equal` true, tool sha256
`bc986be4...5d09`); `export` and `check` ran on owl with phase `P3a`
and exit 0. The sha256 prefixes are 856bc776 (export manifest),
20292e34 (check manifest), and 2503439b (`run_record.json`). An
earlier re-export,
`00runs/wp2_surrogate/2026-10-17/p3a-pilot/tool_bc986be4/`, has the
same numbers but a dirty provenance (history, not of record). Every
verdict item passes (`check/check.json`: E1, E2, E3, E4, E6, E8). The values
below are pilot statistics, 1.6% of the active histories P3 plans
(20 x 2e4 against 100 x 5e4 x 5), not P3 results.

| Quantity | Value | Source |
|---|---|---|
| E4(a) largest, record scatter and variant | 3.07e-16 relative (tolerance 1e-12) | `check.json` E4 `max` |
| E5, record scatter (D4') | max abs Z 1.053, 0 of 312 above z_crit 4.657 | E5 |
| E5, `openmc_mgxs` variant | max abs Z 10.30, 12 of 312 above 4.657 | E5 `openmc_mgxs` |
| E7 (P2 formula) | T3 = 13952.1 s (3.876 h) | E7 |
| E7', default budget | `r_in` 12284.589 per s, `r_act` 1508.953 per s, `t_0` 8.880 s, T' = 17629.7 s (4.897 h) against C = 19800 s | `E7_prime` |
| E7' stops | 22037.1 s total, 4407.4 s per replica | `E7_prime` |
| R4(a2), faces at slices 20 and 59 | J_out 4.335e-3 and 7.56e-3 per source neutron; `delta_rho_T` 1194 pcm (batch std 75 pcm), "stated" | `reported.R4a2` |
| R4(a)', dropped flux fraction | 3.602e-3 and 1.620e-2 (CASMO-2), against the bound 1e-3 | `reported.R4a_prime...` |
| R4(b)' | L 3.600e-3, L_ax 2e-5, L_rad 3.58e-3; `delta_rho_L` 359.48 +- 10.53 pcm (batch std), "stated" | `reported.R4b_prime` |
| R7', largest x | `nu_sigma_f` 1.463e-2, `sigma_a` 2.543e-2, `D` 1.606e-2, `scatter[1,0]` 1.403e-2; the `openmc.mgxs` forms 4.127e-2 (D) and 5.533e-2 | `reported.R7_prime` |

Notes on the pilot values:

1. The pilot's R4(a2) faces are those of its own truncation (slices
   20 to 58, so the faces are 20 and 59), not P3's projected faces. The
   pilot's `delta_rho_T` of 1194 pcm is not P3's projection, which the
   addendum puts at 17.8 pcm at slices 8 and 70 (a pre-run probe,
   scratch, not of record).
2. R7' reads "stop" for every coefficient (40, 40, 40, and 20 tests
   above 5e-3) at pilot statistics. The addendum projects P3's
   maxima, with the square root of the active histories (7.906 for
   P3): `nu_sigma_f` 1.85e-3, `sigma_a` 3.22e-3 (7 of 40 in the
   "stated" band), `D` 2.03e-3, and `scatter[1, 0]` 1.78e-3
   (addendum, R7; a projection, not of record). The pilot's
   `nu_sigma_f` 1.463e-2 divided by 7.906 is 1.85e-3, as the
   addendum's. At P3's histories the reading is made by P3.
3. The D4' B1 statistic uses the batch standard deviations, which
   section 8.5 item 9 shows can over- or understate. The
   pilot's value 1.053 is a pilot statistic: its reading against
   R2 is P3's.
4. A1 to A7 of the card's P3a phase (the D4' identity from the raw
   tallies, the unchanged variants and truncation, B1, E7', the
   verdict, E4(a), and the unchanged deck and `generate` outputs) were
   evaluated on the pilot record of record, and are listed under
   `gates` in its `run_record.json` (all pass). The earlier
   directory `tool_bc986be4/` names the tool as uncommitted at the
   time (`head_copy.equal` false); the committed file of `4478096`
   has the same sha256.

The earlier directories `export/`, `check/`, and `generate_a7/` of
the pilot record `00runs/wp2_surrogate/2026-10-17/p3a-pilot/`, from an
intermediate tool, are superseded and not of record (its
`run_record.json`, `superseded`); the record of record is
`p3a-verifier-r1/`.

### 8.9 P3b: the necluster run path

Card TASK-20261015-01, phase P3b (commit `e4c75fe`, merged at
`c11e0f2`, base `f6d041d`; the tool's sha256 is `0a5b9fb4...a88839`)
adds a second run route to `tools/mgxs_surrogate.py`: the campaign of
record runs on a cluster worker, with the cluster's own build of the
same OpenMC source, not on tnas (P3 addendum 2, "the campaign of record
on necluster", on the card). Nothing else changes: `--build p7b2`, and
`--build` absent, behave as in P3a bit for bit. On owl, `export` and
`check` of the P2 pilot's run directory with this tool give files
byte-identical to those of the P3a re-export (16 files: 10 `.npz`
and 6 artifact manifests), and check results equal but for E1's build
fields (`00runs/wp2_surrogate/2026-10-18/p3b-implementer-a2/`,
`b2_compare.json`). The section's pilot values are those of a
development run, not of record (below).

#### The two builds and their pins

`--build {p7b2,necluster}` on `run` and `export` names the build; the
name is never inferred, and a build record of one build under the other's
name is refused, as is an unknown name and `necluster` without its
record. `mgxs_run.json` records `build` and `build_label`; a record
without `build` (made before P3b) reads as `p7b2`. `--phase` accepts
`P3b`.

| Pin | `p7b2` (tnas; P2, P3a) | `necluster` (cluster worker; P3b, P3) |
|---|---|---|
| executable sha256 | `fedd2d93...` | `290fa04a...` |
| `libopenmc` sha256 | `5bf20918...` | `1fa00279...` |
| printed commit | `407ddfefce3481d4d01a5942cf485b054f4d7978` | the same (one source) |
| cross-section index sha256 | `2789cb61...` | `2789cb61...` (the cluster copy) |
| build record sha256 | `8356a9ce...` (the P7b2 record) | `0474211e...` (the redacted cluster record, below) |
| threads, niceness | 12, 10 | 12, 10 |
| preflight | no `Runner.Worker`, 1-minute load below 2, no `openmc` process | the cluster preflight (next) |

Sources: the `necluster` executable, `libopenmc` and commit values
equal those of `tools/tfm_c.py` (`NECLUSTER_BUILD`), the full digests
are in the tool's `BUILDS` (`NECLUSTER_PINS`), and the `p7b2` values are
section 8.4's `PINS`.
The cross-section file is the ENDF/B-VII.1 library; the cluster copy
is judged by its per-file sha256 list, which is compared with owl's
byte for byte (972 files) before a worker's first job.

#### The cluster preflight

For `--build necluster`, `run` polls every 15 s up to
`--preflight-wait-s`. The preflight is clear when both hold:

1. the 1-minute load (`os.getloadavg()[0]`) is at most 32.0; the 5-
   and 15-minute loads are ignored;
2. the running user, by uid, has no process whose command name contains
   `openmc`, `opensn`, `mpirun`, `make`, or `cc1plus`.

The `Runner.Worker` count and other users' `openmc` processes are
recorded, not judged. The rule text is stored in the run record.
The `p7b2` preflight is unchanged.

#### The identity rule: no site strings in a record

A cluster run record names its worker by a label and nothing else.
`run --build necluster` requires three further options, and takes a
fourth, `--job-dir` (default the run directory's parent). `p7b2`
refuses all four:

- `--host-label`, the worker label (for example
  `necluster worker 2`, the worker's index in the site config's order);
  it is refused when it contains the host name;
- `--host-probe`, the environment-probe record of that worker, whose
  sha256 is recorded, and whose host is compared with the running host
  (`host_match`, which must be true);
- `--site-config-sha256`, the site digest of the worker list the label
  indexes (`scripts/necluster_site.py --show`, `site_digest`); records
  before the TASK-20261119-01 P2 merge carry the sha256 of
  `necluster.json`.

A run that ends normally leaves no record with a host name, a user name,
a home directory path, or a repository URL. This is a limit of the tool,
not a refusal.
Paths are written relative to the job directory
(`--job-dir`, default the run directory's parent), and the install
prefix, the cross-section directory, and the build directory by labels
(`cluster.prefix`, `cluster.xs_dir`, `cluster.build_job`). During the
run the tool replaces `tools/tfm_b.py`'s platform lookup by a stand-in
that returns the label, so that `run_info.json` holds the label too,
and after the run it rewrites `run_info.json` and the OpenMC log with
the strings replaced; the raw copies stay in the job directory on the
cluster and are not synced back. Nothing refuses a record that holds a
site string: the tool scrubs the record and the log and counts the
replacements (`record_host_names_scrubbed`, `run_info_host_names_found`).
Since `d4b64c4` this also holds for a run ended by SIGTERM (for example
the `timeout` exit 124), `KeyboardInterrupt`, or `SystemExit`: the tool
scrubs, writes the record, and scrubs its own console output. SIGKILL
(exit 137) cannot be caught: it leaves the raw `run_stdout.log` and no
`mgxs_run.json` in the run directory, and the raw `run_info.json` too
when `tools/tfm_b.py` had written it by then. The P3 procedure therefore scrubs
such a run on the worker, or holds it for the owner, before anything is
synced back. The surrogate artifacts carry the label, never the host, and
the provenance holds the sha256 of the redacted build record.

#### The cluster build record (owner decision, OQ-26)

The build-time record of the cluster build exists only on the cluster
and names its build host and directories, so it cannot be synced as is.
The owner decided on 2026-10-18 to pin a redacted copy, not the
original's sha256. The copy replaces the host, the build job directory
(`cluster.build_job`), the install prefix (`cluster.prefix`), the home
directory, and the user name by labels, changes no other value, and adds
a `redaction` block that names its source: `build-record.json`, sha256
`89368f843d45afe05397b8fc82712419bb0211b5445e710f9eb9f2a790e755eb`.
The copy's sha256 is
`0474211e22f39eb3e2efd28b3e68d29a897e26de23293fd58fcfe843bf07ca84`, the
tool's `NECLUSTER_BUILD_RECORD_SHA256`
(`00runs/wp2_surrogate/2026-10-18/p3b-implementer-a2/build_record_necluster/build_record.json`).
Its `executable_sha256`, `libopenmc_sha256`, and `commit_hash_printed`
equal the three pins above, and `export --build necluster` compares them
(a record of the other build, or one with a differing entry, is refused).
The record shows `-march=native` flags, GCC 11.5.0, CMake 3.31.8, and
30 build jobs.

#### E7c: the cost reading on cluster rates

E7' (section 8.8) guarded one host, which also runs CI, with the cap
C = 5.5 h of tnas time for the campaign. On the cluster the replicas run
on separate workers, so the guard is per job. `check` reports, beside
E7', the reading E7c of an export made with `--build necluster`; it is
reported, not judged (P3 judges the entry, the checkpoint, and the time
stops). With the pilot's state point runtime split into t_in, t_act, and
t_tot, and N_p = 2e4, I_p = 20, A_p = 20:

    r_in = N_p I_p / t_in,   r_act = N_p A_p / t_act,
    t_0 = t_tot - t_in - t_act,
    t_rep = t_0 + N (I / r_in + A / r_act),   T' = n t_rep,

for the budget B0 (n, N, I, A) = (5, 5e4, 50, 100), as for E7'. The
re-derived constants are a post-results loosening of a cost guard, fixed
before any cluster timing was seen (owner decision of 2026-10-18,
"accept all defaults"):

| Constant | Original (E7', P3 addendum) | E7c |
|---|---|---|
| per-job cap H | none (campaign cap C = 19800 s on tnas) | 4 h = 14400 s per job, `timeout --kill-after=60s 14400` around `run` |
| preflight window w | not counted | 900 s (`--preflight-wait-s 900`) |
| time-stop factor f | 1.25 | 1.5 |
| entry | T' <= C | f t_rep + w <= H, i.e. t_rep <= 9000 s |

The factor 1.5 is at least the 1.36 spread of identical OpenSn sets on
workers under the same start rule (a spread of
identical test sets run on workers, not of this tool). The entry admits a worker
up to 2.55 times slower per replica than the tnas pilot (3525.94 s,
`p3a-verifier-r1/check/check.json`). The stops are: a replica with
t_tot above f t_rep (judged when it ends), the sum above f T', a replica
ended by the timeout (exit 124 or 137), and no eligible worker within 2 h.

#### The cluster pilot of record (independent review)

The verifier's pilot, the same inputs on worker 0 (label `necluster
worker 0`), is the pilot of record of this phase. Its run time was
298.6 s. The values are in
`00runs/wp2_surrogate/2026-10-19/p3b-verifier/b8/b8_b9_b10_verifier.json`
(pilot statistics, not P3 results):

| Quantity | Value | Key |
|---|---|---|
| B8, max abs z over 142 tests | 2.4451 at `scatter[31,1,0]`, below 4.4923; 0 of 142 above | `B8_gate` |
| B8, realized sigma of the combined k difference | 263 pcm (0.002629) | `B8_gate.two_sigma_k.sigma` |
| B9, cluster against cluster | `dk` 6.5e-14; final source bank bitwise equal | `B9` |
| `r_in` | 23000.1 per s | `B10.cluster_of_record` |
| `r_act` | 1480.7 per s | the same |
| `t_0` | 11.09 s | the same |
| `t_rep` (E7c, the P3 reference) | 3496.48 s | the same |
| T' (E7c) | 17482 s | `T3c` of the same |

The realized sigma of the k difference is 263 pcm, from the batch
standard deviations 0.00234 (cluster) and 0.00119 (tnas); the "about 170
pcm" of the card was its projection with equal standard deviations. P3's
E7c entry, checkpoint, and stops use this record's `t_rep` = 3496.48 s,
not the development pilot's 3502.1 s below.

#### The development pilot (not of record)

The tool's author ran one cluster pilot, the P2 pilot's inputs (seed 2001,
2e4 particles, 40 batches, 20 inactive) on worker 2, with
`timeout --kill-after=60s 3600 nice -n 10`, 12 threads, and the cluster
preflight, load 0.05 at launch. It is a development run, not of record:
the pilot of record is the phase's independent review's, above.
Its directory is `00runs/wp2_surrogate/2026-10-18/p3b-implementer-a2/`
(an earlier attempt of the same worker left user and home path strings in
its records; its trees were deleted by the owner's decision, and this
attempt is the one whose records scan clean). `run`, `export`, and
`check` exit 0, the verdict E1, E2, E3, E4, E6, E8 holds, and E1 reads the
`necluster` pins. Values (pilot statistics, not P3 results):

| Quantity | Cluster pilot | tnas pilot of record | Source |
|---|---|---|---|
| `k_combined` | 0.99758211 +- 0.00234475 | 0.99588239 +- 0.00118981 | each `export/ce_reference.npz` |
| leakage | 0.003795 +- 0.00010531 | 0.0036 +- 0.00010463 | the same |
| B8: max abs z over 142 tests | 2.445 (`scatter[31,1,0]`), 0 above 4.4923 | | `b8/b8_b10_implementer_reading.json` |
| z of k (two-sigma test) | 0.646 (pass) | | the same |
| D5 kept range | slices 20 to 59 | 20 to 58 | the same |
| `r_in` | 23525.4 per s | 12284.589 per s | `E7_prime.E7c`; `p3a-verifier-r1` |
| `r_act` | 1477.6 per s | 1508.953 per s | the same |
| `t_0` | 12.07 s | 8.880 s | the same |
| `t_rep` | 3502.1 s | 3525.94 s | the same |
| T' (E7c) | 17510.5 s | | `E7_prime.E7c` |
| E5, record scatter (D4') | max abs Z 1.129, 0 of 320 above z_crit | | `check.json` E5 |
| E5, `openmc_mgxs` variant | max abs Z 12.18, 13 of 320 above 4.662 | | `check.json` E5 |
| E8, peak resident memory | 1,238,876,160 B | | `check.json` E8 |
| `t_tot` of the run | 299.78 s | | `E7_prime.E7c`, checkpoint |

Notes:

1. B8 compares the cluster and tnas pilots, each with its batch standard
   deviations: z = (x_c - x_t) / sqrt(s_c^2 + s_t^2) over k, the
   leakage, and `nu_sigma_f`, `sigma_a`, `D`, and `scatter[1, 0]` on Z
   slices 30 to 49, 142 tests in all; the limit is z_crit(142) = 4.4923.
   A pass means no build difference is resolved at the pilot's precision
   (a combined sigma of the k difference of 263 pcm at the pilot of
   record, section above), not that the builds agree. The shared
   seed may correlate the runs, which shrinks |z|.
2. The cluster pilot's standard deviation of k is 1.97 times the tnas
   pilot's (0.00234475 over 0.00118981). The pilot's batch statistics
   were not studied further, so the cause is not known. It widens the
   B8 comparison of k, whose z is 0.646.
3. The cluster `r_in` is 1.92 times the tnas value, `r_act` 0.98 times,
   and `t_rep` 0.99 times. At the pilot's worker load (0.05 at launch)
   the worker was not slower than tnas on this deck, whereas earlier
   TRIGA neutrality legs of the cluster build ran about 2 times slower
   on a worker than on owl (not re-derived here); one run at one load. The entry t_rep <= 9000 s holds.

### 8.10 P4c1: plane moments and radial leakage

Card TASK-20261015-01, P4c addendum, phase P4c1 (merged into master at
`5866cfd`; tool commit `0316df3`, base `18e6be9`; tool only, no `src/` change).
The addendum's route replaces the fitted axial D4' by the plane
integral of the angular moments on the existing Z slices, and tallies
the radial leakage per slice. This section documents the tool and the
pilot. It holds no kernel and no surrogate set; the member that uses
Sigma_L is P4c2.

#### The command

`generate --plane-moments` (default off). Its help text (verbatim):

```text
usage: mgxs_surrogate generate [-h] --deck-dir DECK_DIR --out-dir OUT_DIR
                               --seed SEED --particles PARTICLES --batches
                               BATCHES --inactive INACTIVE [--plane-moments]
                               [--phase {P2,P3a,P3b,P3,P4c1,P4c3}]

  --plane-moments       append the plane-moment tally set (card P4c addendum:
                        the Z-slice angular moments 'flux' and 'total' to
                        spherical-harmonics order 2, the P1 nu-scatter moment
                        and the radial leakage through the r = 90 cm vacuum
                        cylinder on the new LZ mesh, id 16) after the P3
                        tallies; settings.xml is unchanged; export then writes
                        plane/plane.npz and check adds E10 (default off: P3's
                        inputs byte for byte)
```

`run`, `export` and `check` take the same `--phase` choices
(`P4c1`, `P4c3` are new) and no other new option. Without the flag
every file is P3's. With it, `mgxs_spec.json` gains a `plane_moments`
record (tallies, mesh, bins, rules) and `settings.xml` is
byte-identical to the flag-free file.

#### The tallies

Three tallies are appended after P3's 33 (their ids 12924 to 12926 in
the pilot, above the old maximum 12923; `PLANE_RULES` in the tool):

| Tally | Scores | Filters | Estimator |
|---|---|---|---|
| moments | `flux`, `total` | Z mesh (80), CASMO-8 energy, spherical harmonics order 2 (9 bins, cosine `particle`) | tracklength |
| P1 scatter | `nu-scatter` | Z mesh, energy, energy-out, spherical harmonics order 1 (4 bins, cosine `scatter`) | analog |
| radial leakage | `current` | surface 1 (the r = 90 cm vacuum cylinder), LZ mesh (id 16, 80 slices), energy | analog |

A mesh filter bins the leakage by slice. The tool adds the mesh `LZ`
(id 16) for it: the Z slice edges in a box 1 cm wider than the cylinder
(lower left (-91, -91, -80), upper right (91, 91, 80), dims 1 x 1 x 80).
It is not the Z mesh because a leaking particle is scored at r + 1e-8 u
(OpenMC's vacuum crossing), which near the four tangent lines lies
outside the Z box of +-90 cm.
Bins follow OpenMC's real harmonics: bin 0 is 1, bin 2 is Omega_z, bin 6
is 1.5 Omega_z^2 - 0.5.

#### `plane/plane.npz`

Written by `export` for such runs, for the kept slices (D5's
truncation, 40 slices of the pilot). Per structure (`CASMO-8`,
`CASMO-4`, `CASMO-2`; fine groups are summed before any ratio) it holds,
with `_std` where stated:

1. `J_z` (flux bin 2), `L` (radial current) and `phi_TL` (the Z
   tracklength flux), replica means;
2. `Sigma_tr_J = (T_z - S1_z)/J_z` and `D_J = 1/(3 Sigma_tr_J)`, from
   the ratio of replica sums (`T_z` total bin 2, `S1_z[g]` the sum over
   every incoming group, self-scatter included, of the P1 scatter bin 2);
3. `f = (2 M20 + M00)/(3 M00)` and `D_Jf = 3 f D_J`;
4. `Sigma_L = L/phi_TL`;
5. `unresolved` (with `_sigma_tr`, `_J` and `_se` parts) and
   `D_plane`, which is D_J where resolved and the set's D4' where not
   (OQ-43);
6. the variants `*_mean_of_ratios` and the interpolated
   `Sigma_tr_J_interp`, `D_J_interp` (not primary);
7. the per-replica raw arrays `replica_<seed>__{J,T,S1,M00,M20,L,phi}`
   on all 80 slices, CASMO-8, and `z_edges_cm`.

A slice and group is unresolved when `Sigma_tr_J` is not finite or not
positive, or `|J_z| < 0.05 max |J_z|` over the kept slices of that
group, or (n >= 2 replicas) the replica se of `D_J` exceeds 5 % of
`|D_J|`. `_std` is the replica se of the per-replica ratios, NaN for
one replica (a judgment call: the card defines it for n >= 2).

#### E10

`check` adds E10 to the verdict of an export with plane moments only;
other exports keep their verdict keys. Per replica:

| Id | Identity | Tolerance |
|---|---|---|
| I1 | moments `flux` bin 0 equals the Z 'total' MGXS flux per slice and CASMO-8 group | 1e-10 rel. abs-max |
| I2 | moments `total` bin 0 equals that MGXS's total rate | 1e-10 |
| I3 | P1 scatter bin 0 equals the 'nu-scatter matrix' P0 rate per slice and group pair | 1e-10 |
| I4 | `\|sum L - (L_global - L_ax)\|`, `L_ax` the net axial current out | 1e-9 `L_global` |
| I5 | `L >= 0` in every bin; `M00 > 0` in every kept slice and group | exact |

#### The pilots

The development pilot is seed 2001, 2e4 x 40 batches (20 inactive),
on worker 0 (label `necluster worker 0`), with `--phase P4c1`; the
record is `00runs/wp2_surrogate/2026-10-23/p4c1-implementer/` (values
in `readings/p4c1_readings.json`). It ran at tool sha256 `c90b69de`.
That differs from the committed tool only by a helper
(`_build_libraries`, which keeps the flag-free path as P3's); the
committed tool regenerates the pilot's run inputs byte for byte, and
`export` and `check` of the record were made with it. By the owner's
decision of 2026-10-23, as the card says, the pilot of record is a
separate one, made from a `git archive` of the phase tip: seed 2001,
the same budget, necluster worker 0, committed tool `12a53729` at
`f2790ad`; it is `00runs/wp2_surrogate/2026-10-23/p4c1-verifier/`.
On it G3 holds (peak memory 1.238e9 B, run directory 27.06 MB, `check`
E1 to E10 true), G5 holds (the source bank is bitwise equal to the P3b
pilot's, k differs by 1.27e-13 relative, the means by 2.9e-15), and G6
gives rho = 1.032, t_rep = 3604 s (review round 1 addendum,
2026-10-23). The statistics below are the development pilot's. The pilot of
record's `export/plane/plane.npz` has the same 90 arrays, and they
agree with the development pilot's to 3.9e-14 relative abs-max
(`CASMO-4__D_plane_std`), with every mask equal; the statistics
therefore hold for the pilot of record to that level.

1. G2 to G5 pass. `settings.xml` equals P3b's record (`6dd1e6e3`); the
   final source bank sha256 equals the P3b pilot's
   (`ad589536...`); k differs by 2.46e-13 relative; the 167 mean
   arrays common to both agree within 2.46e-13 relative abs-max (the
   standard deviations within 2.59e-12). E10 holds with I1 2.1e-16,
   I2 2.1e-16, I3 0 and I4 2.3e-16 relative (`G4`).
2. Cost (G6): rho = 1.032 (`G6.rho`; prediction 1.0 to 1.3) from
   `r_act` 1435.3 per s against 1480.7 per s of the P3b record;
   `t_rep` 3603.2 s, so the entry t_rep <= 9000 s holds. The run took
   307 s and peaked at 1.238e9 B (E8); the run directory is 27.06 MB.
3. Reported (G7, `G7.structures`): CASMO-2 has 1 of 40 kept slices
   unresolved per group, by the `J_z` rule. The median of D_J/D4' over
   resolved slices is 1.13 (group 1) and 1.35 (group 2), 1.28 and 1.66
   over the fueled slices, defined here as the 20 slices 30-49, each
   holding at least 1e-3 of the fission production (the export's D5
   `fission_slices` is 20-49, another set); D_J exceeds D4' in 37 and 36
   of 39. `f` is reported on the fueled slices, where `|3f - 1|` is at
   most 0.033 and 0.009. Over all kept slices it reaches 0.526
   (CASMO-8, group 0, slice 20, z = -39 cm; the largest CASMO-2 value
   is 0.189, group 0, slice 59). The sum of Sigma_L phi over the kept
   slices is 3.775e-3 per source neutron (3.78e-3 over all slices, the
   radial leakage of R4(b)').
4. The prediction that `J_z/dz` agrees with the mean of the slice's
   two face currents within 2 % of max `|J_CE|` per group is missed:
   4.1 % and 5.7 % on CASMO-2 and 2.5 to 11.5 % on CASMO-8
   (`Jz_over_dz_vs_face_mean_rel_to_max_JCE`). Review round 1
   (2026-10-23, from the development pilot's state point; per-slice differences with sigma from the batch
   standard deviations of both tallies) gives two causes. For the fast
   group (CASMO-8 group 0) the miss is systematic: -6.2 % of max `|J|`
   at -5.5 sigma in slice 30 and +4.7 % at +4.1 sigma in slice 49, the
   two end slices of the fission-bearing range, where the current peaks
   inside the slice and the mean of the two face currents misses that
   extremum; every other kept slice agrees within 1.5 %. For the
   thermal groups 3-7 the deviations are at most 1.8 sigma, but the
   median sigma of the difference is 7 to 11 % of max `|J|` in one
   replica, so the 2 % band cannot be tested at this statistics. The
   prediction was not well posed for 2 cm slices. Bin 2 is confirmed
   as Omega_z (bins 1 and 3 are 94 to 108 % of max `|J|` off).

Limits: one replica, so `_std` is NaN and the se rule of the
unresolved test is inactive; the numbers are not those of P4c3.

### 8.11 P6a: the MSRE deck profile

Card TASK-20261015-01, P6 addendum, phase P6a (branch `wp2-p6a`, base
master `a097df4`; tool commit `1ece7b9`, tests `00f6b4f`; tool only, no
`src/` change). `generate` takes `--deck {triga-v0,msre-c2}`. The default
`triga-v0` is the TRIGA behavior of 8.1-8.10 and writes the same inputs
as the base tool; `msre-c2` sets up the same import for the MSRE c2 deck
(`reactors/MSRE-OpenMC_c2/`). No MSRE surrogate set, kernel, or
campaign is part of P6a: the pilot only fixes what P6b may run.

#### What the profile fixes

1. **Deck.** The three files of `reactors/MSRE-OpenMC_c2/` are pinned
   by sha256 (`KNOWN_DECKS`, entry `MSRE-OpenMC_c2`); E2 checks them.
2. **Z mesh** (id 11): 1 x 1 x 192 cells from z = -89.814 to
   291.18600000000004 cm (the deck's doubles), so dz = 1.984375 cm. The
   box holds the whole geometry and its end faces lie on the axial
   vacuum planes, so L_ax and the E10 identity I4 keep their TRIGA
   meaning. Transverse corners are +-156.21 cm.
3. **LZ mesh** (id 16): the Z slices with transverse corners
   +-157.21 cm; the plane surfaces are `(11,)`, the r = 156.21 cm
   vacuum cylinder.
4. **Entropy mesh** (id 15) with the dimension and box of the MSRE
   TFM mesh D3 of TASK-20261012-04 (`ENTROPY_MESH` in
   `tools/tfm_msre.py`: 16 x 16 x 22 over [-73.66, 73.66]^2 x
   [-25, 195] cm), not a TRIGA mesh (the TRIGA profile's is (8, 8, 4)),
   and `<secondary_birth_inheritance>false`.
5. **Libraries:** Z (the `LAYOUT_TYPES` and 'current'), G0 (the root
   universe), and M (the 14 materials). There is no XZ layout and no A
   or R1 tally, so E4 (b) (Z against XZ) is recorded "not applicable
   (no XZ layout)" and the E4 verdict is (a), (c), and (d).
6. **Approximations.** The sets carry `MSRE_APPROXIMATIONS`, eleven items
   (D13 of the MSRE sets). Items (6s) and (6m) separate the static
   companion (u = 1e-8 cm/s, open inlet) from the flowing state (one
   salt speed for the whole slab, return fraction 1); P6c's labels read
   these prefixes. P6a does not judge them.
7. **Flow map** (the card's OQ-59, reported only). u = 170.027/9.4 cm/s
   = 18.087979 cm/s (the core channel); tau_L = 25.2 s - L/u for the
   kept slab length L, return fraction 1; tau_L <= 0 stops.

#### Inputs checked and refusals

`export` and `check` read the profile from the spec (the record of
`generate`), never from the command line, and refuse a spec, deck, or
state point of the other profile. `--phase` also takes `P6a` and `P6b`.
`generate` exits 2 and writes nothing for each of these (refusals of the
pilot, `00runs/wp2_surrogate/2026-11-10/p6a-implementer/a2/refusals.txt`):

1. `--deck msre-c2` on the TRIGA deck, and the default profile on the
   MSRE deck.
2. A c2 file of another sha256 (tested with one space added to
   `materials.xml`).
3. `--deck msre-c2` without `--plane-moments`.

A2 reads the generated inputs against the PW4 deck: `geometry.xml` and
`materials.xml` are byte copies, and `settings.xml` is the deck's with
particles, batches, inactive, and seed replaced or added, the entropy
mesh, and the birth-inheritance tag; the 26 tallies are the Z, LZ, G0,
and M libraries and the three plane tallies, on meshes 11 and 16 only
(`a2/a2_inputs.json`, every item true).

#### The pilot (necluster worker 0)

Seed 2600, 2e4 particles x 60 batches (20 inactive, 40 active),
`--deck msre-c2 --plane-moments --phase P6a`, `--build necluster`. The
record is `00runs/wp2_surrogate/2026-11-10/p6a-implementer/`; all
numbers below are pilot statistics, not of record for the campaign.

1. **A1, the TRIGA path.** The card required `generate`, `export`, and
   `check` for P3's seed 2101 and the P4c1 pilot to be byte-identical
   to those records. `generate` is: its inputs have the hashes of the
   records (420f7282 and 6234c947 for P3, 6dd1e6e3 and c967ee69 for
   P4c1). `export` and `check` are not: 8 of 22 files of the P3 export
   and 4 of 19 of the P4c1 export are equal, and the other differences
   are confined to the label strings, provenance strings, and the
   hashes that follow, from the D-label fix `e149ea6` landed after
   those records
   (`a1/a1_confine.json`, `confined_to_e149ea6_and_run_fields` true for
   each comparison). Owner's reading, 2026-11-10 (post-results): A1
   holds as "byte-identical to the base tool (`a097df4`) on P3's and
   P4c1's inputs and exports", which the comparisons against the base
   tool show (`a1/cmp_*_p6a_vs_base.json`). The original wording
   (identical to `p3/export_record/` and the P4c1 pilot record) is not
   met at the base tool itself.
2. **A2, A3.** Pass. The worker ran 315.3 s and 63.2 MB
   (`a4/a4_budget.json`: total 315.26 s); `check` exits 0 with
   verdicts E1, E2, E3, E4, E6, E8, and E10 true (`check/check.json`,
   `pass` true, E10 I4 2.6e-16 per the card's entry).
3. **A4, the budget** (below).
4. **A5, reported** (`check/check.json`):
   - k_combined 0.9906940 against MSRE P3's kbar 0.99083;
   - kept slices 32-145 (114 slices, 226.22 cm, the card's entry), of
     which 105 are fueled (36-140, at least 1e-3 of the fission
     production) and 2 are salt-free (144, 145);
   - dropped flux fraction in CASMO-2: 6.55e-2 and 1.68e-2 in the
     two groups, against the bound 1e-3 of R4(a)'; this is a property
     of the kept range, independent of the budget;
   - L = 0.03951, L_ax = 0.0394025, L_rad = 1.075e-4;
   - unresolved counts in CASMO-2 (D4' items, per group): 4 and 5;
   - tau_L of the primary map 12.69 s;
   - D_J/D4' medians in CASMO-2: 1.59 and 1.19 (named by the card's
     A5; read from the review of this phase, which re-derived them,
     `.collab/reviews/2026-11-10-wp2-p6a-claude__claude-opus-5-5-r1.md`).

   The cluster pilot of the tool's author is the pilot of record of
   P6a. An independent re-derivation from its record agrees on I1 to
   I5, A2, A4, and A5. The card's rule that an independent pilot is
   the pilot of record (as in P4c1) was not applied, by the owner's
   decision of 2026-11-11.

#### The A4 budget rule and the owner's ruling

Original rule (fixed before the pilot): for the budgets
L1 = 5 x 5e4 x (50 + 100), L2 = 5 x 1e5 x (50 + 100), and
L3 = 5 x 1e5 x (50 + 200) (replicas x particles x (inactive + active)),
take the first with max x_P <= 1.6e-3 (a 20 % margin under R7'
"precise") and t_rep^c <= 9000 s, else stop for the owner. Here x_P =
x_pilot sqrt(N_p A_p/(5 N A)) per coefficient (nu_sigma_f, sigma_a, D,
scatter[1, 0]) in every CASMO-2 group and fueled slice. The pilot gives
(`a4/a4_budget.json`; r_in 21366/s, r_act 2815/s, start-up 12.3 s):

| Budget | max x_P | t_rep^c (s) | meets the rule |
| --- | --- | --- | --- |
| L1 | 7.82e-3 | 1906 | no |
| L2 | 5.53e-3 | 3799 | no |
| L3 | 3.91e-3 | 7351 | no |

The maximum comes from scatter[1, 0] in every row. No budget meets the
rule, so the phase stopped. Owner's ruling, 2026-11-10 (post-results):
P6b takes L3, with the coefficients judged in the "precise to the
stated error" band of N7 of P6b (max x_P <= 5e-3; projected 3.91e-3, and
t_rep^c = 7351 s <= 9000 s). This is a relaxed criterion adopted after
the pilot, not the preregistered rule; the original rule picks no
budget. The owner also asked for a planner addendum on the dropped
flux before P6b runs.

### 8.12 R4b2a: the msre-c3 profile, raw RZ tallies, and the 'rz' layout

Card TASK-20261201-01, R4b2 addendum (D1-D9), phase R4b2a (branch
`geometry-r4b2a`, base master `e778d14b`; code `7f1143d2`, in
`tools/mgxs_surrogate.py` and `src/msrnoise/surrogate.py` only). The phase
builds the inputs of an r-z MSRE surrogate: a deck-c3 profile, tallies on a
cylindrical mesh, and a set layout with a radial and an axial diffusion
coefficient. It runs no campaign; the campaign is phase R4b2b. The smoke
campaign below is a development run, not of record.

#### The profile and the mesh

1. **Profile `msre-c3`** (`generate --deck msre-c3`, `DECKS` =
   `triga-v0`, `msre-c2`, `msre-c3`). Deck `reactors/MSRE-OpenMC_c3/`, its
   three files pinned by sha256 (`KNOWN_DECKS`, entry `MSRE-OpenMC_c3`).
   `geometry.xml` and `settings.xml` equal c2's; `materials.xml` differs.
   The tables are msre-c2's (8.11: Z, LZ, entropy mesh, libraries Z, G0,
   and M; plane moments required) plus the RZ mesh; the layouts are Z and
   RZ. The records of `triga-v0` and `msre-c2` gain no key (B2a-0 below).
2. **RZ mesh** (id 17, `openmc.CylindricalMesh`, origin 0). The r grid has
   19 edges, 18 rings, in cm: 0, 7, 14, 21, 28, 35, 42, 49, 56, 63, 70.168,
   70.485, 71.12, 73.66, 76.2, 102.87, 118.11, 120.65, 156.21. Rings 0-8 are
   the 7 cm lattice rings, 9 the lattice from 63 to 70.168, 10 the salt gap
   at the lattice edge, 11 the core can, 12 the downcomer, 13 the vessel, 14
   the air, 15 the insulation, 16 the shell, and 17 the thermal shield. The
   split at 70.168 cm was the owner's ruling of 2026-12-08 on OQ-19; the
   original default was 17 rings with C2's edges, which nest in these (C2's
   ring 9 is rings 9 and 10). The phi grid is (0, 2 pi) with 2 pi =
   `2.0 * math.pi`; the z grid is the Z mesh's 193 edges. One azimuthal bin
   gives R = 18 x 192 = 3456 regions, ordered `iz * 18 + ir` (the flat bin
   of the OpenMC mesh is r fastest).

#### Why the RZ tallies are raw

`openmc.mgxs` takes only `openmc.RegularMesh` as a mesh domain (installed
package, `mgxs/mgxs.py` `_DOMAINS` and `mgxs/library.py`), so it refuses a
cylindrical mesh. For each tally the Z library makes, and for the plane
`moments` and `P1 scatter` tallies, `generate` appends one tally with the
same scores, nuclides, estimator, and non-mesh filters and `MeshFilter(RZ)`
in place of the Z mesh filter. Each is named with the prefix of
`RZ_PREFIX` and has an id above every msre-c2 tally, so the msre-c2 part of
`tallies.xml` is that of an msre-c2 run of the same seed and budget. The
spec records them under `rz`.

`export` forms the RZ coefficients itself (`rz_layout_arrays`): the formula
of `openmc.mgxs` for each type (the tool names the lines of the installed
package), evaluated with OpenMC tally arithmetic (relative errors added in
quadrature, `inf` and `NaN` of a binary operation set to 0) and
`openmc.mgxs`'s condensation over the fine groups. The check E4(e) below
compares the result with `openmc.mgxs` on the Z mesh.

#### The two diffusion coefficients

1. **Radial D (D5).** The set's `D` is the in-scatter P1 coefficient D4'
   (8.8), used for the radial and azimuthal terms. In a kept cell and group
   where D4' is not finite and positive, or, with two or more replicas,
   where its replica relative standard error exceeds `PLANE_RSE_MAX`
   (0.05), `D` = 1/(3 sigma_t) with `D_std` = `D` sigma_t_std/sigma_t, and
   the mask `D_fallback` is set (`radial_fallback`). A single replica
   applies only the first test.
2. **Axial D (D6; owner ruling of 2026-12-08 on OQ-18, "Anisotropic D").**
   The new set array `D_z` is D_J,z = 1/(3 Sigma_tr,J), with Sigma_tr,J =
   (T_z - S1_z)/J_z from the RZ moments, condensed and pooled as the plane
   moments of 8.10 (`PLANE_RULES`). A cell is unresolved when Sigma_tr,J is
   not finite or is not positive; when |J_z| is below 0.05 of the maximum of
   |J_z| over the kept slices of the same ring and group (a ring-wise
   maximum, since outer rings carry a small share of the core's axial
   current); or, with two or more replicas, when the replica relative
   standard error of D_J,z exceeds 0.05. J_z changes sign at the axial flux
   peak, so the ratio is 0/0 there and not a failed estimator.
3. **Rule for unresolved axial cells (owner's choice (a) on OQ-23, default
   held).** Sigma_tr,J is interpolated linearly over the slice index within
   the ring and group from the resolved slices, with the nearest resolved
   value at the ends (`axial_d`); the mask is `D_z_interp`, and `D_z_std` is
   `D_z` times the larger relative standard error of the one or two resolved
   values used. A ring and group with no resolved slice, or an interpolated
   value that is not finite and positive, takes 1/(3 sigma_t) and the mask
   `D_z_fallback`. For one replica the relative standard error of a resolved
   value is the batch value by tally arithmetic (`D_J_std_batch`), since no
   replica standard error exists; this is a judgment call of this code,
   open to review. OQ-21 ("1/(3 sigma_t), masked", ruled
   2026-12-08) applies per direction; interpolated cells are not counted in
   the 1e-3 stop of R4b2b (B2b-8), which is why OQ-23 exists.
4. **Kept cells and RZ-3.** (Since R4b2b a slice is also kept only if every
   r-z cell has a positive flux in every replica; 8.13.) The kept rows are the
   Z layout's kept slices,
   all 18 rings (no radial truncation; the wall is the vacuum cylinder at
   156.21 cm). A kept cell without a positive tracklength flux in every
   CASMO-8 group in every replica refuses the export, exit 2, naming the
   ring, slice, group, and seed (RZ-3). `sigma_a` is the reduced absorption;
   there is no `axial_current` and no transverse-leakage term; the chi
   fallback and the precursors are those of the 'z' sets.

`export` writes three 'rz' sets (one per group structure), `rz/rz_plane.npz`
(the uninterpolated D_J,z, its standard errors, the unresolved tests, the
ring-wise maxima, and the masks `D_fallback`, `D_z_interp`, and
`D_z_fallback`; reported, not judged), and the key `rz` of `export.json`
with the mask counts. The approximation list of an 'rz' set is
`MSRE_RZ_APPROXIMATIONS` (twelve items; items 1 and 2 are new: flux-weighted
homogenization over each ring-slice cell, and Fick's law with a diagonal
diffusion tensor; item 11 states that the lateral vacuum surface is the
wall).

#### The 'rz' layout (`msrnoise.surrogate`)

1. `LAYOUTS` gains `'rz'`. The new optional meta array `r_edges_cm` (N_r + 1)
   stands beside `z_edges_cm`; the new optional coefficient `D_z` (R, G)
   with `D_z_std` is for 'rz' only. Both are written only when present, so
   every 'z' and 'xz' file is byte-identical (B2a-0). Region r = `iz * N_r +
   ir`.
2. V1 refuses, with a message: an 'rz' set without `r_edges_cm`;
   `r_edges_cm` on 'z' or 'xz'; `r_edges_cm[0]` other than exactly 0.0, or
   edges that are not finite and strictly increasing; N_r N_z other than R;
   `x_edges_cm`, `axial_current`, or `transverse_leakage` on 'rz'; `D_z` on
   'z' or 'xz'. An 'rz' set with and one without `D_z` both round-trip.
3. `cell_arrays_rz(m_r, m_z)` returns the inputs of
   `fv2d.system_2d(fv2d.grid_rz(r_edges[-1], r_edges=..., z_mesh=...), ...,
   cells=out['cells'], precursors=set.precursors())`: `r_edges` (each ring
   cut into m_r equal widths, first 0.0, last exactly `r_edges_cm[-1]`), a
   `z_mesh` as `cell_arrays` builds it, `cells` (`D`, `v`, `sigma_a`,
   `nu_sigma_f`, `chi_prompt` of shape (G, n_r, n_z); `D_z` of the same shape
   only when the set has it; `scatter` (G, G, n_r, n_z) as [to, from, column,
   axial cell]), `region`, and `groups`. `D_z` is the `cells` key that
   `fv2d` takes since R4b2-0 (`docs/SPACE_TIME_NOISE.md` 78); `surrogate.py`
   still imports no `fv2d`. `cell_arrays` on an 'rz' set refuses and names
   `cell_arrays_rz`; every other 'z'-only method refuses through
   `_require_z` ("is defined for the 'z' layout only (this set is 'rz')"),
   without naming it; `material_set` and
   `material_yaml` take an 'rz' region (the comment names ring and slice)
   and refuse a set with `D_z`, since the material schema has one D.

#### Check

`check` of an msre-c3 export keeps the msre-c2 items (8.11) and adds:

1. E3 and E6 on the three 'rz' sets, and E4(a) and E4(d) on RZ as on Z.
2. E4(b): the RZ values summed over the rings against the Z values, flux
   and nu-fission rate per slice and group, within `E4_TOL['b']` = 1e-10
   relative to the Z values' `np.abs(x).max()`. For msre-c2 E4(b) stays "not
   applicable".
3. E4(e) (new, `E4E_TOL` 1e-10, same denominator): every raw RZ tally summed
   over the rings against its Z tally; `rz_layout_arrays` of the ring-summed
   RZ tallies against `layout_arrays` and `d4_raw_arrays` of the Z library,
   every structure, key, and group over the 192 slices; and D_J,z formed from
   the ring-summed RZ moments against `plane/plane.npz` over every slice where
   both are finite. Non-finite entries must coincide.
4. A msre-c2 or triga-v0 check gains no key. The phases `R4b2a` and `R4b2b`
   (new in `PHASES`) write the task `TASK-20261201-01` into records; every
   other phase keeps `TASK-20261015-01`.

#### Evidence at the commit (development, not of record)

These readings were re-derived in the review
`.collab/reviews/2026-12-09-geometry-r4b2a-claude__claude-opus-5-5-r01.md`
(B2a-0, the smoke numbers, and E4(e)); they are development readings, not of
record.

1. **B2a-0, default paths.** Head against base on owl: every difference of
   13 comparisons of `generate`, `export`, and `check` records lies in the
   fields that name the tool's sha256, its `head_copy`, the generation time,
   and the hashes that follow; the 15 'z', 'xz', and P6d plane artifacts
   read with their recorded sha256 and rewrite to equal bytes; the P6d
   CASMO-2 `state.npz` is equal (sha256 prefix `8ea5c614`);
   `tests/test_surrogate_msre.py` gives 91 passed, 1 failed, and 4 skipped
   on head, the one failure being the expected `CODE_UNDER_TEST_SHA256`
   binding of the changed `surrogate.py` (its new entry is the test
   author's), and 92 passed and 4 skipped on base. The four `run_case`
   cases, the V5 `run_tfm` case, five `run_noise` cases, and `verify_review`
   exit 0 on both trees.
2. **B2a-1, profile and inputs.** On a generated c3 run directory
   (seed 2790) `geometry.xml` and `materials.xml` are byte copies; the mesh
   is the 18-ring cylindrical mesh of id 17 with the grids exactly as
   above; the ten RZ tallies have ids 1045-1054 and mirror the Z tallies;
   five refusals (msre-c3 on the c2 deck, msre-c2 on the c3 deck, the
   default profile on the c3 deck, msre-c3 without `--plane-moments`, a c3
   file of another sha256) exit 2 with nothing written.
3. **Raw arithmetic against `openmc.mgxs`** (development checks
   on c2 Z tallies read as one-ring RZ): means agree to 5.1e-16
   and standard deviations to 3.0e-16 relative.

#### Smoke (development, not of record)

Record `00runs/wp2_surrogate/2026-12-08/r4b2a-smoke/` (`export/export.json`,
`check/check.json`). `generate --deck msre-c3 --plane-moments --phase
R4b2a --seed 2790 --particles 20000 --batches 60 --inactive 20` on owl,
`run --build necluster` on one c01 worker, `export --build necluster` and
`check` on owl. The first submission stopped before transport at the kit's
environment comparison (compiler gcc 11.5.0-17 against -15, system Python
3.12.16 against 3.12.15). The owner accepted both for all runs on
2026-12-09 ("Accept the drift generally").

1. **Run.** Gateway job `20261209T044057Z-e8ac826b` on cluster worker 1
   (c01), 12 threads: exit 0 in 352.4 s, peak RSS 0.92 GB.
2. **Check.** `export` and `check` exit 0. E1, E2, E3 (six sets), E6, E8,
   and E10 are true. E4(b) is 1.5e-15; E4(e) is at worst 5.2e-14, and D_J,z
   against `plane/plane.npz` is 6.2e-13 (bound 1e-10 for each). No RZ-3 or
   V2 refusal.
3. **Kept cells.** Kept Z slices 32-144 (regions 576-2609, 2034 cells).
4. **Masks** (`export.json` `rz.mask_counts_per_group`; cells per group
   of the 2034, a list entry per group). CASMO-2: `D_fallback` 9 and 14,
   `D_z_interp` 170 and 271, `D_z_fallback` 0. CASMO-8: `D_fallback`
   5 to 15, `D_z_interp` 183 to 456, `D_z_fallback` 0.
5. **Share of fission** in the masked cells: not recorded.
6. A single replica gives no replica standard error, so the smoke's
   `D_J_std` is NaN and its resolved cells use the batch value (item 3 of
   the axial rules).

### 8.13 R4b2b: the c3 r-z campaign of record

Placement: the card names a new section 17 for this record; it is 8.13,
beside 8.12, since the section 17 of this file is another card's.

This section records the runs of phase R4b2b of card TASK-20261201-01
(msre-c3 deck, 'rz' and 'z' sets, anisotropic static `fv2d` systems). Every
value is from `00runs/wp2_surrogate/2026-12-10/r4b2b/` (`readings_r2/`
`r4b2b_criteria.json`, `r4b2b_readings.json`, `summary.json`;
`rule_r2/checks.json`; `manifest.json`; `SHA256SUMS_r2`, sha256 prefix
`9fe3682c`), not from the card's summary line. The first attempt (`SHA256SUMS`,
prefix `05f34961`, `readings/stop.json`) is kept as history.

#### Runs

1. **Replicas.** A pilot (seed 2700) and five replicas (seeds 2701-2705),
   each 1e5 particles, 50 inactive and 200 active batches, one exclusive
   job per c01 worker (workers 0, 1, and 3 by index). B2b-1: L3 is taken
   (t_rep^c 8253.3 s, pilot peak RSS 0.92 GB). B2b-2: all five exit 0 within
   the stops (t_tot 7908.4 to 8653.7 s, sum 41414.1 s against the stop of
   61899.7 s; peak RSS at most 1.03 GB; E8 true in each).
2. **Static map.** Run `r4b2b-static-1`: five chunks of 1, 4, 4, 5, and 1
   units on c02 (SkylakeX, workers 12, 13, 12, 14, and 13 by index, jobs
   `20261210T155150Z-cd24b2fa` to `T155321Z-dda0eceb`), driver
   `driver_v2` (sha256 prefix `9012f41f`), inputs sha256 prefix `089278ab`,
   tolerance spec prefix `906ae16b`. The gather record
   (`00runs/r4b2b-static-1-gathered-ov/gather.json`) has sha256 prefix
   `3fb3a70a` and no problems. The overlap repeats chunk 0 (record
   CASMO-2 at mesh (2, 2)) on owl, kernel SkylakeX.

#### The truncation rule (post-results decision)

1. **Original rule.** `truncate_z` keeps axial slices while the pooled
   whole-slice CASMO-2 relative error is at most 0.02, and the 'rz' kept
   rows equal the Z layout's kept slices (D5; 8.12 item 4).
2. **What happened.** The first attempt's record export exited 2 at RZ-3: the
   pooled Z range extended to slice 187, where single replicas were kept to
   slice 183 or 184 and seeds 2701, 2702, and 2704 had cell-groups with zero
   flux (thermal shield, z 281.26 to 283.25 cm). An analysis found no
   transport or index error: the rule keeps a slice on pooled statistics,
   while RZ-3 needs a positive flux in every replica for the ratios.
3. **Ruling.** Owner, 2026-12-10, "Truncation also needs all-positive":
   for profiles with an 'rz' layout, truncation extends only while the
   pooled rel is at most 0.02 and every r-z cell of the slice has a positive
   CASMO-8 flux in every replica and group. The 'z' and 'rz' kept ranges stay
   equal. Declined: cutting only the r-z range, and pooling rates before
   ratios. The fix is commit `e0e9ecea` (`truncate_z(..., slice_ok=None)`,
   `rz_slices_positive`); only 'rz' profiles are affected.
4. **New result.** Record export `export_record_r2` and its check exit 0;
   kept slices 0 to 186; the next slice, 187, stops with `rz_all_positive`
   false (pooled rel 0.0164). The five single exports, re-exported, have
   every numeric array bitwise equal to the first attempt. B2b-3's five
   single checks, B2b-6's single inputs, and the static inputs read those
   first-attempt single exports (`export_2701` to `export_2705`, written by
   the base tool, sha256 prefix `e1cc54a5`) through the `view_r2` link tree; the r2
   re-exports confirm them. Two non-'rz' cases
   (P6b run 2601, P3 run 2101) are byte equal between base and head except
   the tool record and time stamps (`rule_r2/checks.json`).
   The rule is a post-results refinement, not the preregistered one.

#### Criteria B2b-3 to B2b-9 (anisotropic record set, reading mesh (4, 4))

| Item | Value | Word |
| --- | --- | --- |
| B2b-3 | six exports and six checks exit 0; E1, E2, E3, E4, E6, E8, E10 true; E4(e) at most 4.1e-12 | pass |
| B2b-4 | record ring sum against Z: max rel 3.7e-16 (112 positive slices, 75 exact zeros); singles at most 6.7e-16 | pass |
| B2b-5 | Delta rho_FV -938.5 pcm (Richardson -986.8 pcm, observed order 1.34); e_F 3.58 % | "adequate with the stated error" (pcm), "adequate" (e_F) |
| B2b-6 | se_rho 5.22 pcm over the five replica sets (bound 50) | pass |
| B2b-7 | CE share of fission production, ring 12: 3.59 % (FV 3.30 %); ring 10: 0.81 % (FV 0.76 %) | flagged (above 1e-2), reported, not judged a stop |
| B2b-8 | CE fission share of cells with a `D_fallback` or `D_z_fallback` group: 0.0 | pass |
| B2b-9 | overlap of chunk 0: k1, F_ring, F_region, production_total at max rel 0; flags equal | pass |

1. B2b-5 per mesh: Delta rho_FV -428.2, -793.7, and -938.5 pcm at (1, 1),
   (2, 2), and (4, 4); e_F 2.10, 2.97, and 3.58 %; k_CE 1.0231119.
   CASMO-4 and -8 at (4, 4): -808.6 and -797.0 pcm, e_F 3.63 and 3.13 %
   (reported).
2. B2b-8 counts (cells per group, CASMO-2): `D_fallback` 541 and 745,
   `D_z_fallback` 0 and 0, `D_z_interp` 1186 and 1982.
3. B2b-9 tolerances: k1 within 1e-10 relative; production, F_ring, and
   F_region within 1e-8; flags equal.

#### Readings (reported, not judged)

1. **R-1.** k_CE of the record 1.0231119 against 1.023226 +- 6.0e-5 (P12b):
   z = 0.67, consistent (replica se 1.6e-4).
2. **R-2.** The c3 'z' plane set (CASMO-2) at m = 2, 4, and 8 has Delta rho
   -340.9, -341.5, and -341.7 pcm (observed order 1.99; Richardson
   -341.8 pcm); M2 over the five seeds gives se_rho 9.35 pcm. The
   recorded M2 difference from the c2 set (16.3) is -4.4 pcm.
3. **R-3.** (a) D_J,z over D4' on resolved cells: group medians 1.04 and
   1.01, maxima 1.27 and 1.33. (b) The isotropic variant (`D_z` dropped):
   Delta rho_FV -808.8 pcm, e_F 3.71 %, i.e. +129.8 pcm and +0.13 points
   from the record system. (c) D4' in the `D_z_interp` cells: -951.3 pcm,
   e_F 3.61 %, -12.8 pcm from the record system.
4. **R-4.** Precision x of the rz coefficients: maximum 0.050 (`D_z`),
   against the 5e-3 stated bound; "above 5e-3". `D_z` has 1398 of 1783 tests
   above 5e-3; the other coefficients' maxima are at most 0.022
   (`scatter[1,0]`).
5. **R-8.** The CE fission share of the `D_z_interp` cells is 0.262 for
   CASMO-2 (0.390 for CASMO-4, 0.654 for CASMO-8).

The B2b-7 flag is the downcomer's (ring 12) share of production above the
1e-2 level; the FV reproduces it within 0.3 points. The remaining readings
of the record (R-5 to R-7, R-9) are in `r4b2b_readings.json`.

## 9. TRIGA campaign of record (P3)

This section records the runs of phase P3 of card TASK-20261015-01 and
what they were judged against. Every value is from
`00runs/wp2_surrogate/2026-10-20/p3/` (`readings/r_readings.json`,
`ledger.json`, `check_record/check.json`) unless a line names another
file. The criteria are those of the card's P3 section as amended by
its two addenda; the amended items are the post-results changes of
sections 8.8 and 8.9, each with its original value in 9.4.

### 9.1 What ran

1. Tree: master `f76e7c5`, `tools/mgxs_surrogate.py` sha256 `b5ed3bd5`
   (equal to its blob on owl). The run directories were generated on
   owl, geometry `b849d8b8`, materials `ede8507b`, tallies `6234c947`
   (the pilot's); the settings differ by seed only.
2. Build: the necluster build, libopenmc sha256 `1fa00279`, printed
   OpenMC commit `407ddfefc` (`--build necluster`, section 8.9).
3. Budget B0: seeds 2101-2105, 5e4 particles x (50 inactive + 100
   active) batches, 12 threads, niceness 10, one job per worker.
4. Workers, by index only: 2101, 2102, and 2104 on worker 0
   (2.97 h from first launch, 17:53:38Z, to last end, 20:51:49Z, of
   which the three jobs' own spans sum to 2.89 h), 2103 on worker 2
   (1.02 h), 2105 on worker 1 (1.01 h) (`ledger.json`, `utc_start`
   and `utc_end`). 2101 ran alone first (the checkpoint). The
   preflight recorded a load average of 31.2 at the launch of 2103
   and 32.52 to 31.54 over its polls for 2105, with no blocking
   process of the running uid and no `openmc` process of another
   user (`mgxs_run.json`, `preflight`); the records do not say whose
   load it was. The tool's preflight (load at most 32) cleared both,
   2105 after 6 polls.
5. Every worker passed the environment probe of section 8.9 before its
   first job, the cross-section list of 972 files equal to owl's before
   the campaign and, on worker 1 (the last used), after it.
6. Exports and checks ran on owl: five single-replica pairs and one
   five-replica record (`export_record/`, `check_record/`), all exit 0.

Owner decisions of 2026-10-20 that apply (card, Execution record):

1. The cluster workers' gcc `11.5.0-16`, and the whole runtime-library
   update behind it, are accepted as matching E1 (the pins of
   section 8.9 name `-15`). Each worker's probe record notes this as
   `gcc 11.5.0-16 accepted by the owner 2026-10-20`; it is the one
   difference allowed, plus two extra CPU flags (`user_shstk`,
   `xtopology`).
2. A first staging of 2101 left a worker host name in a redacted copy
   of its own environment probe; the sync-back scan caught it before
   the landing was read. It was not used. The owner chose to delete
   that landing (2026-10-20; the declined option was to keep it and
   record the leak); the clean second staging is of record.
   `ledger.json`, `jobs[0].staging`, still names the deleted landing
   as history ("failed
   vscan ...; not used"); the ledger is pinned by its
   sha256, so it is not corrected.

### 9.2 Judged criteria

No stop fired (`readings/r_readings.json`, `stops`).

| Item | Criterion | Value | Verdict |
|---|---|---|---|
| R1 | six exports pass E3, E4, E6, with lists equal | 6 of 6 pass (exit 0, verdict E1-E4, E6, E8); lists worker = owl = record for all five replicas | pass |
| R2 | B1 identity, pooled Z of D12, max abs Z <= z_crit(m) | max abs Z 1.0969 at slice 24, group 0; z_crit(488) = 4.7484; none above | pass |
| R4(a)' | dropped flux <= 1e-3 per CASMO-2 group | 9.34e-5 and 2.59e-4 | pass |
| R5 | beta, chi_delayed, lambda; stop above 5 % | lambda strictly increasing; largest region beta deviation from the global value 0.278 % | pass |
| R9 | max abs z <= z_crit(142) = 4.4923 | 2.912 at `sigma_a[33,0]`; none above | consistent |
| E7c | entry, checkpoint, time stops | every replica 3452.6-3681.3 s <= 5244.71 s; sum 17651.7 s <= 26223.6 s | pass |

Notes on the rows:

1. R2 uses the D4' record scatter (section 8.8) over the 61 kept slices
   (10-70), CASMO-8, so m = 8 x 61 = 488. The tool's own value and an
   independent numpy recomputation agree. Beside it, not judged: the
   `openmc.mgxs` form gives max abs Z 9.81 (1 above z_crit), the
   replica-spread form 6.60 (6 above). The spread form is not judged
   against z_crit: with n = 5 replicas its statistic, the mean over
   sd/sqrt(5), follows t(4), not the normal law. The writer's check
   with scipy, no bias assumed: P(|t4| > 4.7484) = 8.98e-3 (about 4.4
   of 488 tests expected above), and the Sidak t(4) critical value at
   family level 1e-3 is 41.3, so 6.60 is consistent with the identity.
2. R4(a)' takes the CASMO-2 groups of the kept slices; the CASMO-4 and
   CASMO-8 fractions are all at most 2.93e-4 (`truncation_z`).
3. R5: the global delayed fractions are fission weighted; their sum is
   6.4638e-3. Lambda runs from 0.013337 to 2.8552 per second, with a
   largest regional spread of 2.1e-4 relative. The fueled set is the
   20 slices 30-49 (at least 1e-3 of the fission production).
4. R9 compares this record with the tnas pilot of record over the same
   142 quantities as B8, with P3's side taken from the record `_std`
   and the `ce_reference` standard deviation. The reading is "consistent
   across builds at the tnas pilot's precision", which is about 7.9
   times coarser than P3's (section 8.8, projection rule). The
   replica-spread version gives 2.911. For k and the leakage, z is
   -1.16 and 0.72.
5. E7c: the reference is the cluster pilot of record, t_rep = 3496.48 s,
   so the entry t_rep <= 9000 s holds and the per-replica stop is
   f t_rep = 5244.71 s. The five runtimes are the state point
   runtimes: 3452.6, 3452.6, 3681.3, 3503.0 and 3562.3 s.

### 9.3 Reported items

| Item | Reading | Value |
|---|---|---|
| R3 | ratio of the replica standard deviation to the mean batch standard deviation | see the list below |
| R4(a2) | `delta_rho_T` from the net current through faces 10 and 71 | 21.19 pcm (replica se 0.20), "negligible" (<= 50 pcm) |
| R4(b)' | `delta_rho_L` from the radial leakage | L 3.676e-3, L_ax 2.04e-5, L_rad 3.656e-3; 367.6 pcm (replica se 1.5), "stated" (stop above 500) |
| R6 | CE reference quantities | k_combined 0.994483 (batch sd 1.92e-4, replica se 1.74e-4); entropy 3.34547 (se 2.6e-4) |
| R7' | relative standard error, CASMO-2, 20 fueled slices | `sigma_a` 3.61e-3 (6 of 40 stated, all group 0); `D` 2.09e-3 (1 stated, slice 49 group 0); `nu_sigma_f` 1.98e-3; `scatter[1,0]` 1.83e-3; none above 5e-3 |
| R8 | k_combined against TFM-B P3 (0.995484 +- 4.8e-4, 5 replicas; `00runs/tfm_b_p3/2026-10-02/canonical/analysis/analysis.json`) | -101 pcm in reactivity, z = -1.96, no band |

R3 medians, CASMO-8 (n = 488, or 240 for `nu_sigma_f`): `D` 0.229,
`sigma_a` 0.619, `nu_sigma_f` 0.762, record `scatter` 0.736 (n = 2292);
CASMO-2: `D` 0.253, `sigma_a` 0.747, `nu_sigma_f` 0.945, `scatter`
0.650; k_combined 0.909, leakage 1.252. The reading of the card is
0.5 to 2 consistent, and outside it a sign of intercycle correlation.
Read literally, several families lie outside: CASMO-8 `D` (median
0.229, 94 % of the ratios below 0.5), CASMO-8 `sigma_t` (median
0.230, 83 % below 0.5), CASMO-2 `D` (0.253), and CASMO-2
`sigma_t` (median 0.375, 67 % below 0.5); of the CASMO-8
`sigma_a` ratios 39 % fall below 0.5. The following reading is the
writer's, a judgment call: a ratio below 1 means the batch standard
deviation overstates the replica spread, as expected when the
numerator and the flux come from the same tracks, and intercycle
correlation would show as a replica spread above the batch estimate.
No ratio family sits above 2 in median, so that sign does not appear
in the medians. Recorded, no stop. The `openmc.mgxs` forms read 0.325
(`D`) and 0.838 (`scatter`) at CASMO-8.

R6's other quantities (per-slice fission production, flux shapes,
axial currents) are in `readings/r_readings.json`, key `R6`: the
largest relative replica standard error of the unit-total fission
production on the fueled slices is 2.75e-3, and the CASMO-2 end-face
net currents are -7.2e-6 and -2.8e-6 (bottom) and 8.0e-6 and 2.4e-6
(top) per source neutron.

### 9.4 What the amended items would have said

The card's originals (sections 8.7 to 8.9) were changed after the
pilot's numbers were seen (owner, 2026-10-17; the E7 factor,
2026-10-18); the record tree holds the readings, not the original
verdicts. Against the originals:

| Item | Original | As amended | This record |
|---|---|---|---|
| D4' (R2, R7) | `openmc.mgxs` `nu-scatter matrix` (analog rate over the analog flux) and `nu-diffusion-coefficient` (D = 1/(3 Sigma_tr), Sigma_tr = total/flux (tracklength) minus P1/flux (analog)) | record scatter and `D` over the tracklength flux (8.8) | R2: max abs Z 9.8079, 1 of 488 above 4.7484 (fails). R7: `D` x_max 4.95e-3, `scatter[1,0]` 7.21e-3 (above 5e-3) |
| R4(a) | dropped flux <= 1e-4 per CASMO-2 group | <= 1e-3, R4(a2) reported | 2.59e-4 exceeds 1e-4, passes 1e-3 |
| R4(b) | CE leakage <= 1e-3 per source neutron | `R4(b)'` reading, stop above 500 pcm | L 3.676e-3 exceeds 1e-3; 367.6 pcm is "stated" |
| R7 | relative error <= 2e-3 hard | `R7'`: read at 2e-3, stop above 5e-3 | `sigma_a` 3.61e-3 and `D` 2.09e-3 exceed 2e-3 |
| E7 time factor | f = 1.25 | f = 1.5 (section 8.9) | longest runtime 3681.3 s is under 1.25 t_rep = 4370.6 s too |

These are not preregistered passes of the original rules: R2 under the
P2 estimator, R4(a) at 1e-4, R4(b) at 1e-3, and R7 at 2e-3 would have
stopped the phase. The amended readings are the ones recorded here.

## 10. Static state and static comparison (P4a)

Phase P4a of card TASK-20261015-01 (branch `wp2-p4a`, base master
`2ee6378`, code commit `5c61027`) adds a per-cell scatter to the FV
blocks of `msrnoise.flowing`, and to `msrnoise.surrogate` the FV
lambda-mode, the static state of a surrogate set, and its comparison
with the CE run. It is library code; no tool, case or CI step changed.
**S4, the comparison with the CE eigenvalue, stopped the phase at
Delta rho = +2726 pcm; the owner chose a diagnosis before P4b (10.6).**
Every value below is from the run of record
`00runs/wp2_surrogate/2026-10-20/p4a/` (`manifest.json`,
`run_record.json`, `native/` on owl SkylakeX, `haswell/` on the same
host with the Haswell kernel, six threads, `surrogate.py` sha256
`b27d212a` and `flowing.py` `8c853253`, the blobs of `5c61027`) unless a
line names another file. The criteria are the card's P4a section. Every
check ran on both kernels; native and Haswell values agree to the digits
quoted unless stated.

Static agreement is not dynamic agreement (S5). Every state and every
comparison record carries `STATIC_NOTE`: "static agreement with the CE
run verifies no frequency response (a static state and static
comparison, not a noise kernel)". Nothing in this section is a statement
about a noise transfer function.

### 10.1 The per-cell scatter (G, G, n)

`flowing.coupled_block_arrays` and `flowing.solve_coupled_arrays` take
the scatter as

1. `None` (no scattering) or a uniform (G, G) matrix
   `scatter[to, from]`, as before; or
2. a per-cell array (G, G, n), `scatter[to, from, cell]`, each cell's
   matrix in the orientation of the uniform form. Self-scatter is
   excluded from the removal term, per cell.

The out-scatter of group g in cell i is
`sum_g' scatter[g', g, i] - scatter[g, g, i]`
(`flowing._cell_outscatter`). It is evaluated once per distinct cell
matrix with the uniform branch's expression, so a per-cell scatter whose
cells all equal one S gives the uniform block bit for bit, for every G.
Refusals (`flowing._scatter_arg`, `ValueError`): a non-finite or
negative entry; a cell-first (n, G, G) array, named as such; any other
shape. When G equals n every axis has length n, the layout cannot be
checked, and (G, G, n) is assumed. `_group_count` reads a per-cell
n x n x n scatter beside a 1-D D of length n as n groups and raises, as
it does for the (n, n) form. P4a changes only these two block builders:
`coupled_block` (medium dict), the expm and shooting references and
`mpact` are unchanged and keep the uniform (G, G) matrix of each region.

S1 (the shipped behavior is unchanged; `native/s1_blocks_compare.json`,
`native/s1_percell.json`, identical on Haswell):

| Check | Result |
| --- | --- |
| (i) (G, G) scatter, three random media (G = 1, 2, 3; numpy seeds 1, 2, 3), CSC data, indices, indptr and one solution, against the tree at `2ee6378` | 30 arrays, all bitwise equal |
| (ii) (G, G, n) with every cell equal to the (G, G) matrix, G = 1, 2, 3, 5, omega = 0 and 10 rad/s | bitwise equal in all 8 cases |

The card required bitwise equality for G <= 2 and 4 eps max|entry| for
G >= 3 (the reduction order of numpy might differ); the measured
difference is 0 for G = 3 and 5 as well. This is a measurement on these
media, not a guarantee beyond the uniform expression above. The
implementer's scratch comparison of the shipped workflows (4 `run_case`,
3 `run_noise`, the V5 `run_tfm` case and `verify_review`, all exit 0)
found the 9 npz files bitwise equal to the `2ee6378` tree except
`source_sha256` (scratch, `P4a/implementer/1/PROGRESS.md`; not in the
run of record).

### 10.2 `lambda_mode`, `static_state`, `static_comparison`

`surrogate.lambda_mode(mesh, D, v, sigma_a, nu_sigma_f, precursors, u=...)`
is the FV lambda-mode of a per-cell system. With A(f) = A0 + f B the
steady (omega = 0) coupled block with nu_sigma_f scaled by f, A0 holds
no fission and B holds the prompt fission `-chi_p,g (1 - beta_h)
nu_sigma_f,h` and the precursor production `-beta_ih nu_sigma_f,h`.
k_FV is the dominant eigenvalue of `-A0^{-1} B` (ARPACK, `nev = 3`,
`which = 'LM'`, `tol = 0`, `v0` = ones), so every nu_sigma_f, with the
precursor production, is divided by k_FV at the critical system.
`lambda_mode` returns a `StaticState`:

- k_FV, phi0 (G, n) and C0 (C, n) at unit production of the critical
  system, `sum_g int (nu_sigma_f,g / k_FV) phi0_g dx = 1` (the
  convention of the flowing references);
- the left eigenvector psi0 (flux and precursor parts) by the transposed
  solve `splu(A0).solve(r, trans='T')` (never `trans='H'`, AGENTS.md),
  as a density of the dx-weighted adjoint (`y / dx`), normalized
  `<psi0, F x0> = 1` with `F = -B / k_FV`;
- the unscaled production (k_FV) and the ratio of the second to the first
  eigenvalue, recorded.

It raises `ValueError` when the dominant mode is not real (imaginary part
above 1e-12 of its modulus), when phi0 is not positive in every group and
cell, when the adjoint flux is not positive, or when the eigenvalue of
the adjoint problem differs from k_FV by more than 1e-10 relative. The
signs are the computed signs of the states, without a margin. The
zero-flux face-current signs (`J(0) = 2 D phi_0/dx_0 > 0`, `J(L) < 0`)
follow from phi0 > 0 and D > 0, so they are recorded, not tested
separately. `face_current_left/right` hold +2 D phi_b/dx_b and
-2 D phi_b/dx_b over production on a zero-flux face, and `None` on a
reflecting face.

`surrogate.static_state(surrogate, m=8, u=STAGNANT_U)` runs
`lambda_mode` on the 'z' set's `cell_arrays(m, u)`, with zero-flux faces
and an open inlet in the stagnant limit u = 1e-8 cm/s (card D7), and
attaches the D13 labels and `STATIC_NOTE`.
`surrogate.static_comparison(surrogate, states, k_ce)` takes the states
at m = 2, 4, 8 and the CE eigenvalue and returns: Delta rho =
`1e5 (1/k_CE - 1/k_FV)` pcm per m (card D11); the Richardson value
`(1/k)_inf = (4/k(8) - 1/k(4))/3` (order 2 assumed, the observed order
reported); e_F, the per-slice fission production at unit total against
the CE run's; e_phi per group, both at unit production with the set's
nu_sigma_f; e_J per group, the Fick axial current `J = -D_f (flux_r/dz_r -
flux_{r-1}/dz_{r-1}) / c` at the interior faces from the CE slice fluxes
(the harmonic face D of `flowing.leakage`) against the CE axial current;
and the per-slice balance residual of the surrogate's equations with CE
fluxes, currents and k_CE. Each e is `max|x - ref| / max|ref|`. The
FV solves the diffusion surrogate on the slab, so a comparison with the
CE run judges the surrogate, not the solver (10.5, item 1).

#### 10.2.1 `refine=` (card TASK-20261201-01 R4a0)

`lambda_mode(..., refine=0)` takes a keyword-only integer >= 0; `bool`,
negative and non-integer values raise `ValueError`. With `refine=0`, and
with the keyword omitted, no new code runs: every field and the record
equal the earlier ones, so `static_state`, `flowing_state` and the other
callers are unchanged. They gain no keyword.

With `refine >= 1`, each step after the eigensolver and the positivity
check is one bordered Newton step on the pair (x0, f = 1/k_FV), in
residual-correction form (precedent: `tfm.operator.perron(refine=)`,
AGENTS.md NRH 51). With c the production weights (the unscaled
nu_sigma_f dx on the flux rows, 0 on the precursor rows) it solves

    [[A0 + f B, B x], [c^T, 0]] [d; df] = [-(A0 x + f B x); 0]

by `splu` of the (N + 1) matrix, and sets x <- x + d, f <- f + df. The
residual is on the right-hand side; the plain inverse-iteration form
(right-hand side [0; 1]) is not used. Afterwards k_FV = 1/f, x0 is
renormalized to unit critical production with the new k_FV, and
phi0 > 0 is checked again (`ValueError` naming the refinement). The
adjoint is not refined: psi0 is renormalized to `<psi0, F x0> = 1` with
the new pair, and |k_adj - k_FV| <= 1e-10 k_FV is checked against the
new k_FV and against the eigensolver's. A non-finite step raises
`ValueError`.

`record['refine']` exists only for `refine >= 1`. It holds `steps`,
`form`, `k_eigensolver`, `dk_rel`, `dx0_max_rel`, `critical_ratio_before`
and `_after` (the ratio ||A(0) x0|| / ||F x0|| of
`noise_sim.cell_system`), `backward_error_componentwise_before` and
`_after`, and `measures`. The componentwise backward error is
max_i |A(0) x0|_i / (|A(0)| |x0|)_i, with 0/0 counted as 0 and x/0 as
inf, the rule of `tfm.operator._null_residual`. `method` names the
refinement. `k_fv`, the residuals, `production_critical` and
`positivity` describe the refined pair; `eigenvalues` stays the
eigensolver's, so `eigenvalues[0].real` differs from `k_fv`.

Why the ratio alone is not enough: its floor is eps |A(0)| |x0| against
the fission term, which grows with the diffusion terms D/dx^2. At 64
cells per slice of the P6d MSRE set an exact eigenpair rounded to double
sits near the 1e-9 bound of `cell_system`, so no double-precision vector
passes it reliably. The componentwise measure is not limited so; the
step brings it to roundoff. `docs/NOISE_OUTPUT.md` 21.5 states the
second acceptance arm. The probe values behind this are in the card
TASK-20261201-01, R4a0 (planner probe, not of record); this section
quotes none. Runs of record using the keyword are R4a3 and R4a4.

The refined pair is judged against an extended-precision reference in
`tests/test_surrogate_refine.py` (check CR0-2 of card
TASK-20261201-01 R4a0): k within 1e-11 and each flux and precursor
block within 1e-10, and the refined error at most max(10 x the
refine-0 error, 1e-12) for k and max(10 x the refine-0 error, 1e-11)
per block. The floors are an owner decision made after the first
results (2026-12-01, "Add an absolute floor"; declined: "Drop the
clause" and "Keep it as written"). Original: the refined error within
a bare factor 10 of the refine-0 error, which compared two roundoff
floors (a factor 9.13 for k on forced Haswell, S10 at m = 16).

### 10.3 Checks S1 to S3 and S6

Test system TS-1: the F8 three-region slab (reflector 0-20 cm, core
20-60 cm, reflector 60-80 cm), core scatter[1, 0] = 2.0e-2 /cm,
reflector scatter[1, 0] = 3.2e-2 /cm and an upscatter scatter[0, 1] =
1.0e-4 /cm in the reflector, zero-flux faces, open inlet (card, P4a).

| Check | Bound | Measured (native; Haswell agrees to the digits quoted) |
| --- | --- | --- |
| S2 (a) e at dz = 0.25 cm, `point_source_response(regions)`, both source groups, omega = 1, 10, 1e3 rad/s, u = 1e-2 cm/s | <= 2e-3 per group | max 1.014e-3 (thermal group); fast group 1.99e-4 to 2.04e-4 |
| S2 (b) observed order, dz 0.5 to 0.25 | >= 1.7 | minimum 1.864 |
| S3 (a) bare F8 slab against `literature.b5_k`, `\|1/k_FV - 1/k\|` at n = 800 | <= 5e-7 | -2.41e-7 |
| S3 (a) order, n = 200 to 400 | >= 1.9 | 2.000 |
| S3 (b) TS-1, one family (beta = 6.5e-3 in both groups, chi_d = (0.9, 0.1), lambda = 0.08 /s), `\|1/k_FV - s\|` at dz = 0.25 | <= 2e-5 | 1.33e-5 (s = 0.805353055 from `critical_nu_sigma_f` by multiple shooting, chi_tot = (1 - beta) chi_p + beta chi_d) |
| S3 (b) Richardson (0.5, 0.25) against s | <= 1e-6 | 2.07e-7 |
| S3 (b) order, dz 0.5 to 0.25 | >= 1.8 | 1.983 (dz 1 to 0.5: 1.932, reported) |
| S3 (c) positivity, face-current signs, adjoint | hold | hold on every S3 and S4 state |
| S6 CASMO-2, m = 8, five replicas: se of rho_FV, 1e5 sd(1/k) / sqrt(5) | <= 50 pcm | 13.9 pcm (k_FV 1.02179 to 1.02262 over the replicas) |

The S2 errors are in `native/s2.json`; the card quotes 7.6e-4 and
order 1.88 for F8 with a uniform scatter. S3 (c) records the ratio of
the second to the first eigenvalue: 0.6516 for the bare slab at
n = 200, 400 and 800, and 0.6293, 0.6295, 0.6295 for TS-1 at dz = 1, 0.5
and 0.25 (`run_record.json`, `S3 (c)`). On the five CASMO-2 replica
sets at m = 8 it is 0.6506 to 0.6514 (`native/s4.json`).

### 10.4 S4: the static comparison with the CE run (record surrogates)

Inputs: the record surrogate z of the P3 campaign (CASMO-2, -4 and -8;
`00runs/wp2_surrogate/2026-10-20/p3/export_record/`, sha256 of the
CASMO-2 set `c483c2f8`), 61 slices (mesh slices 10 to 70, z from -60 to
62 cm), u = 1e-8 cm/s, an open inlet, zero-flux faces, m = 2, 4, 8
cells per slice. k_CE is `k_combined` of
`export_record/ce_reference.npz`, 0.9944825753093116 (replica
standard error 1.74e-4, batch standard deviation 1.92e-4;
`native/s4.json`). The reading
rule, from the card: at CASMO-2, m = 8, |Delta rho| <= 500 pcm and
e_F <= 5 % read "adequate"; up to 2000 pcm and 15 %, "adequate with the
stated error"; beyond, stop for the owner.

| Structure | k_FV (m = 2, 4, 8) | Delta rho, m = 8 (pcm) | Richardson k, Delta rho (pcm) | e_F, m = 8 |
| --- | --- | --- | --- | --- |
| CASMO-2 | 1.022358, 1.022229, 1.022196 | +2726.2 | 1.02218524, +2725.2 (observed order 1.995) | 1.76 % |
| CASMO-4 | 1.020016, 1.019882, 1.019848 | +2501.0 | 1.01983697, +2499.9 (1.995) | 2.21 % |
| CASMO-8 | 1.018871, 1.018740, 1.018707 | +2391.2 | 1.01869611, +2390.1 (1.997) | 2.12 % |

| Structure | e_phi per group, m = 8 | e_J per group (interior faces) |
| --- | --- | --- |
| CASMO-2 | 2.52 %, 7.80 % | 0.218, 0.350 |
| CASMO-4 | 3.80 %, 3.24 %, 2.96 %, 8.01 % | 0.194, 0.275, 0.295, 0.350 |
| CASMO-8 | 2.76 % to 8.92 % (highest in group 7) | 0.194 to 0.433 (0.433 in group 7) |

Further reported values (`native/s4.json`):

1. **Reading.** At CASMO-2, m = 8, Delta rho = +2726.2 pcm is beyond
   2000 pcm: the reading is "stop for owner" (e_F, 1.76 %, is within
   5 %). Native and Haswell agree (Delta rho 2726.2145 and 2726.2145).
2. **Mesh.** Delta rho changes by 15.5 pcm between m = 2 and 8 and by
   3.1 pcm between m = 4 and 8 (CASMO-2). The statistical spread is
   small beside the gap: replica Delta rho 2687.5 to 2766.5 pcm
   (CASMO-2, m = 8).
3. **Balance.** The residual of the surrogate's neutron balance with CE
   fluxes, currents and k_CE, per slice over its removal rate, has
   maximum magnitude 0.70 % and 5.18 % (CASMO-2). The CE production over
   k_CE is 1.00034. The sum of the residual over slices and groups is
   -3.8385e-3 per source neutron; the surrogate has no transverse-leakage
   term (D13 item 8), so the sum contains the transverse (radial)
   leakage.
4. **Radial leakage beside the stop.** R4(b)' of P3 gave the CE
   transverse leakage as Delta rho_L = +367.6 pcm
   (`p3/readings/r_readings.json`, key `R4b_prime`: 367.588), sign as
   expected.

### 10.5 What the diagnosis showed before the stop

Checks made by the implementer after S4 (`native/diag.json`; not
preregistered criteria):

1. **The solver is right.** The CASMO-2 set at u = 1e-8 cm/s has the
   precursor-free exact k = 1.0221852268 by multiple shooting
   (`critical_nu_sigma_f` with chi_tot, regions, `steady =
   'multiple_shooting'`) against the Richardson value 1.0221852360 of the
   FV (difference 9.2e-9): on this set the FV solver agrees with an
   independent reference to 1e-8.
2. **The D estimator is not the cause.** The 'diffusion-coefficient'
   variants of the record (`D_diffusion_coefficient` and its `_tl` form)
   move Delta rho by -5.0 and +0.0 pcm at CASMO-2, m = 8 (2721.3 and
   2726.2 pcm), and by at most 4.4 pcm at CASMO-4 and CASMO-8 (2496.6 and 2501.0; 2386.9 and
   2391.2).
3. **Fick's law misses the CE axial currents.** The error e_J, the
   largest relative difference over the interior faces, is 0.218 and
   0.350 (CASMO-2) and 0.194 to 0.433 over the three structures: the Fick current with
   the record D misses the CE axial current by 19 to 43 % at the worst
   interior face (22 % and 35 % at CASMO-2). The card's
   addendum (planner readings of `s4.json`, not of record) finds the
   Fick current smaller than the CE one at 58 of 60 faces in the fast
   group and at 53 of 60 in the thermal group, with no sign differing;
   less leakage is the sign of an eigenvalue excess.
4. **The radial leakage is one part.** The CE transverse leakage is
   Delta rho_L = 367.6 pcm, about 13 % of the gap, so a transverse term
   alone does not explain +2726 pcm.

These are readings of the record surrogate and of the P4a code. They are
not an attribution; the attribution is the work of the diagnosis phase.

### 10.6 Diagnosis of the S4 stop (P4a-D, 2026-10-21)

Original definition: S4's reading rule above (stop above 2000 pcm at
CASMO-2, m = 8). Value: +2726.2 pcm. Owner decision, post-results,
2026-10-21: "Diagnose further first" (declined: accept the gap as a
stated model error; stop WP2 at P4a). S4's reading of the record
surrogate stays "stop" and is history. The card added a phase, P4a-D
(runs only, no tracked code), whose criteria, predictions and
decision table were written before it ran (card addendum "P4a addendum
(2026-10-21)"; owner approval of the defaults, same day).

Run of record: `00runs/wp2_surrogate/2026-10-21/p4a-d/` (owl,
SkylakeX, six threads; driver `0509a75f`, recorded before the run;
`surrogate.py` `b27d212a`, `flowing.py` `8c853253`, unchanged). All
values below are from its `p0.json` and `t1.json` to `t5.json`.
Delta rho is `1e5 (1/k_CE - 1/k)` in pcm, `k_CE` = `k_combined[0]`.
These are diagnostics of the P3 data. Every Delta rho here is static:
agreement with the CE run verifies no frequency response. The
fitted quantities, T1's Dh and the zone factors of T3 (b), are
calibrated on the CE axial currents, so an agreement they give is not
an independent verification (k is not fitted). P4a's S4 reading of the
record surrogate stays "stop" (card P4a-D wording).

**P0, the control.** A dense driver (m = 1, one cell per 2-cm slice)
solves the slice balance with the CE currents and a transverse term
read from the balance residual. (a) With neither, its 1/k equals
`static_state(set, 1)` on all three structures (|Delta(1/k)| 4.16e-12
to 4.30e-12; limit 1e-7). (b) With the CE currents and the transverse
term it returns `k_CE` and the CE flux: |Delta rho| at most 1.1e-10 pcm
and a vector error of 1.2e-15 to 1.4e-14 (limits 0.1 pcm and 1e-8) on
CASMO-2, -4 and -8, with
`k_CE` the largest real eigenvalue. P0 passed at its first run on
record data. Of 12 deliberate mutants of the driver, 11 fail P0
(MD1-MD5 included); MD7 (half-cell zero-flux face) survives P0, since
the faces lie in water 40 cm beyond the fuel, and a synthetic test
catches it (`driver/mutants.md` and `driver/mutants_p0.json` of the
run of record).

**T1, currents against transverse leakage (CASMO-2 unless named).**
The gap is split by replacing the surrogate's axial current with the
CE current (s_J) and adding the transverse term (s_L), with the
interaction as the remainder (`t1.json`):

| Quantity | CASMO-2 | CASMO-4 | CASMO-8 | Predicted |
| --- | --- | --- | --- | --- |
| Delta rho, A0 (driver, m = 1; pcm) | 2790.8 | 2568.1 | 2457.0 | about 2790 |
| s_J (pcm) | 2301.2 | 2071.2 | 1957.8 | 2200-2600 (CASMO-2) |
| s_L (pcm) | 489.6 | 496.8 | 499.2 | 250-520 |
| interaction (pcm) | -18.4 | -17.5 | -17.8 | not stated |
| s_J / Delta rho, A0 | 0.825 | 0.807 | 0.797 | |

Reading, CASMO-2: s_J / Delta rho, A0 = 0.825 >= 0.7, "Fick's-law
axial currents" (below 0.3 "not the axial currents"). The standard
errors over the five replicas 2101-2105 are 6.9 pcm (s_J) and 19.8 pcm
(s_L), within the predicted 30. s_L differs by 9.6 pcm across the
structures (predicted 30 or less); s_J by 343.4 pcm.

**T2, the transverse term in the FV solve.** Adding the (clipped)
term to the record set lowers Delta rho by 525.0, 542.3 and 553.7 pcm
(CASMO-2, -4, -8; predicted 300-600), reading "minor, as R4(b)'";
the stop (above 1000 pcm) did not fire. With it, CASMO-2 still sits
at +2201.2 pcm.

**T3, the diffusion coefficient.**

1. (a) Differencing. The Fick current of the FV solution on its own
   slice integrals differs from its cell-face current by e_J,self =
   0.030 and 0.120 per group; the prediction (at most 0.05) is missed,
   so the fit of (b) is read on the m = 1 driver, not on the m = 8
   solve.
2. (b) Fit. One factor per zone (water below, fuel zone in
   [-20, 20] cm, water above) and group is fitted to the CE axial
   currents. The fit converges inside [0.5, 3]. Delta rho with the
   fitted D and the transverse term is 180.5 pcm (driver, m = 1) and
   62.9 pcm (m = 8); the fuel zone carries the effect (alone, it
   removes 1124.5 pcm of the driver's A1 value, 2310.4 pcm; the water
   zones 813.8 pcm; not of the T2 value).
   But the fitted Fick current still misses the CE current by
   e_J,fit = 0.137 and 0.242 per group; the prediction (at most 0.10)
   is missed. Rule: "captures" needs every group at most 0.10 and
   |Delta rho| at most 500 pcm; "partial" at most 0.15 and 2000 pcm.
   The thermal group exceeds 0.15, so the reading is **"fails"**:
   a zone-wise D reaches k_CE but not the current shape. Group
   structure: Delta rho (zone D + L) differs between CASMO-2 and
   CASMO-8 by 139.7 pcm (at most 150), "CASMO-2 adequate after the
   fit" (T5).
3. (c) Plane homogenization. Each 4-cm layer's D is replaced by the
   flux-weighted arithmetic mean over x of the CASMO-8 XZ tallies
   (replicas 2101-2105), condensed to G groups, in place of the
   harmonic mean the Z tally implies. With the transverse term,
   Delta rho falls from 2201.2 to 862.3 pcm, a fraction of 0.608 of
   the T2 value (at least 25 % is "material"; CASMO-4: 0.721;
   CASMO-8 not evaluable, a negative layer D). The reading is
   **"plane homogenization material (lower bound)"** as recorded; the
   bound qualifier does not hold, since 862 pcm is not a lower bound.
   Three near-void XZ bins (x in [30, 42] cm, layers 17-19, z in
   [-12, 0] cm; thermal sigma_t 5.4e-4 /cm, D about 657-694 cm in
   replica 2101) carry 99 % of the flux-weighted mean of layer 18
   and set the layer ratio (135 at the maximum). Without them the
   fraction is 0.33-0.36 (excluding bins with sigma_t < 1e-2 /cm:
   1408 pcm, 0.360; r = 1 in layers 17-19: 1480 pcm, 0.328; the
   verifier's probe, not of record), still at least 25 %. The
   largest layer ratio is 134.7, at
   z in [-8, -4] cm, group 1 (a prediction of r >= 1 everywhere
   failed: two of 62 ratios lie below 1, the smallest 0.964). The
   prediction f > 1 in every zone and group of (b) also failed:
   f_F,0 = 0.957 at CASMO-4 and CASMO-8.
4. (d) Other D estimators. No variant is a candidate: the two
   `diffusion_coefficient` forms and `openmc_mgxs` move Delta rho by
   -5.0, 0.0 and -5.0 pcm; D = 1/(3 sigma_t) (P0) raises it to
   6370.5 pcm (e_J 0.50, 0.49).

**T4, slab range and reflector.** Dropping the lowest or the highest
five slices changes Delta rho by -0.09 and -0.03 pcm, and an 80-slice
slab (z from -80 to 80 cm) by +0.003 pcm (all below the 200 pcm
reading): not a cause.

**T5.** CASMO-2 is adequate after the fit (T3 (b), 139.7 pcm). The
record's Delta rho (2726.2, 2501.0 and 2391.2 pcm; this run's
recomputation 2726.2, 2501.0 and 2391.2) falls with the group count
through s_J (343.4 pcm across structures), not through s_L.

Decomposition of the +2726 pcm at CASMO-2, as of this run (A0 is the
m = 1 driver, so the parts do not sum to the m = 8 value): Fick's-law
axial currents 2301.2, the transverse term 489.6, interaction -18.4
pcm.

**Outcome R-B** (the card's rule: R-C if T1 reads "mixed" or "not the
axial currents", T2 stops or T4 finds a cause; R-A if T1 reads
"Fick's-law" and T3 (b) "captures"; else R-B). T1 reads "Fick's-law
axial currents", T2 and T4 do not stop, and T3 (b) reads "fails", so
the outcome is R-B: a stated model error, not a calibrated D. T3 (c)
reading "material" proposes the unfitted plane-homogenization route
(OQ-37 of the addendum).

**Owner decision (post-results, 2026-10-21): "P4b on R-B; plan the
fix".** Declined: fix first, then P4b; P4b on the calibrated D,
overriding "fails"; pause WP2. P4b builds on the record surrogate with
+2726 pcm and its decomposition stated on every kernel. The fitted D
is not used (its current shape fails), and no D fit enters the record
surrogate.

**Planned fix, P4c** (card addendum "P4c addendum (2026-10-21)",
accepted by the owner the same day with OQ-40 to OQ-49 at their
defaults, "Accept, defaults hold"; declined: the owner decides the
replacement instead of Q8; revise first). The route is an unfitted
plane-homogenized diffusion coefficient `D_J = 1/(3 Sigma_tr,J)` from
plane-integrated angular-moment tallies on the existing Z mesh, plus a
per-slice radial-leakage tally, with no (x, y) mesh. P4c1 builds the
tool and runs one cluster pilot in parallel with P4b, P4c2 adds the
`surrogate.py` support after P4b lands, P4c3 is the cluster campaign,
and P4c4 reruns P4b's kernels on the plane set (P4b's stay as
history). P4b builds operators only through the adapters (OQ-49).
Nothing of P4c is built or run yet.

### 10.7 Judgment calls of the implementation

These were fixed before any criterion was evaluated (implementer's
record, 2026-10-20) unless stated:

1. **Eigenvalue scaling.** Both prompt fission and the precursor
   production are scaled by 1/k_FV (the mutant that scales the prompt
   fission only is among the card's). phi0 is normalized to unit
   production of the critical system, not to unit flux.
2. **Adjoint.** psi0 comes from the transposed solve; its eigenvalue
   must agree with k_FV to 1e-10 relative (the measured relative
   differences are 1.5e-15 to 3.1e-15 at m = 2 on the three
   structures).
3. **Faces and speed.** Zero-flux faces, an open inlet, u = 1e-8 cm/s
   (D7); the stagnant limit of the flowing solver, not a stagnant
   solver.
4. **S2 source cell.** The cell is `flowing.cell_index(mesh, 30.0)`;
   30 cm is a face on every mesh, and the AGENTS.md rule breaks the tie.
   The reference point is `cell_centers[k]` of that cell.
5. **S3 (b) reference.** `critical_nu_sigma_f` with `chi_prompt`
   equal to chi_tot and no precursors (u unused, 20 cm/s by the F8
   script), by multiple shooting.
6. **Richardson.** `(4/k(8) - 1/k(4))/3` with the pair (4, 8); the
   observed order is reported, not used.
7. **e_phi.** The primary measure compares both fluxes at unit
   production with the set's nu_sigma_f; a per-group unit-total shape
   variant is reported beside it (CASMO-2: 3.01 % and 6.59 %).
8. **S1 (ii)** is stricter than the card (bitwise at G = 3 and 5 too).
9. **Both kernels.** The record runs both OpenBLAS kernels; Delta rho
   agrees to 1e-9 pcm.
10. **Suites.** The implementer's full native suite gave 9268 passed,
    138 skipped, 1 xfailed and 6 failed; the 6 are the S021 live-record
    source-hash pins, which fail until the records duty and the retarget
    of `LIVE_DIR` (by design). The trigger (b) cross-run (test
    author's `ta1-p4a-cross`, 662 tests per kernel, at `b934465` with
    the test modules uncommitted) and the verifier's runs at the
    committed SHAs (r1 at `e2ffdb3`: 146 of 146 of the touched
    modules on both kernels; r2 at `fa8590c`: 662 tests per kernel,
    146 of 146 touched; r3 at `748693f`: 155 of 155 touched) are in
    the reviews `.collab/reviews/2026-10-21-wp2-p4a-claude__claude-opus-5-5-r1.md`,
    `-r2.md` and `-r3.md`.
    The implementer's scoped run (1217 tests per kernel) gave the same
    6 failures on each kernel (scratch, not of record).

### 10.8 P4c2: the transverse-leakage member and the FV axial currents

Card TASK-20261015-01, phase P4c2 (branch `wp2-p4c2`, code commit
`f7bc1a3`, base `8645cec`; `src/msrnoise/surrogate.py` only). The P4c
addendum replaces the fitted axial D by the plane-homogenized D_J and
takes the radial leakage as a removal. P4c1 (section 8.10) tallies both;
this phase gives the surrogate set a place for them and the solvers the
removal. It runs no campaign: no plane set of record exists yet (the
campaign is P4c3), and no value below is a result of a plane set.

1. **The member.** `transverse_leakage` (R, G), with
   `transverse_leakage_std`, is optional, for the `'z'` layout only,
   finite and >= 0 (zero is accepted). Refused (review r1, criterion 2):
   the `'xz'` layout, a wrong shape (1-D, (R + 1, G), (R, G + 1)), a
   negative value, NaN, infinity, a complex array, and a `_std` that is
   NaN, negative, of another shape, or given without its mean. `write`
   and `read` round trip bitwise (arrays and sha256). A set without the
   member gives every array as before; its
   `static_comparison` gains two keys (`axial_current_fv` per state and
   `balance.removal_rule`, items 2 and 5) and keeps all others.
2. **What the solvers get.** `regions`, `cell_arrays`, `material_set`,
   `material_yaml` and `basis_state` give the solvers
   `sigma_a + transverse_leakage`, formed as one float64 addition
   (`_solver_sigma_a`). Hence every solver input, and so the static
   state and the kernel, equals that of the set with
   `sigma_a := sigma_a + transverse_leakage` and no member, bit for bit.
   The field itself stays a separate array: `cell_arrays` also returns
   it, (G, n), under `transverse_leakage` (only for a set with the
   member). `material_set` judges the schema's positivity on the folded
   value. The removal is the same in the static and the dynamic
   operators (`PLANE_APPROXIMATIONS`, item 8). `_balance` counts the
   field in the removal, `removal = ((sigma_a + transverse_leakage) +
   out-scatter) flux`, and `static_comparison` states the rule in
   `balance.removal_rule`; the balance residual then holds what Sigma_L
   leaves of the transverse leakage, where for a set without the member
   it holds about -L_rad (section 10.2).
3. **`with_plane_homogenization(surrogate, plane)`.** `plane` is the
   import tool's `plane/plane.npz` (section 8.10) or the directory that
   holds it. The result is the set with `D = D_plane` (and `D_std =
   D_plane_std`), `transverse_leakage = Sigma_L` (and its std), the
   approximations `PLANE_APPROXIMATIONS`, and a provenance key `'plane'`:
   the `plane.npz` sha256, the base set's sha256, the structure, the
   kept range, the replicas, the file's rules and thresholds, and the
   unresolved slices per group (the set's region index and the Z-mesh
   slice index) with their counts. Everything else is the base set's.
   Each of these is refused with a `ValueError` before any set is made:
   a set that is not a `'z'` set, or that already has the member; a file
   that is not the tool's plane npz; a structure not in the file; a file
   made from another set (the file's Z-set sha256 for the structure is
   not the set's sha256); a kept range other than the set's (`k1 - k0 + 1
   = R`, the set's `kept_regions_of_mesh`, and `z_edges_cm` bit for
   bit); other group edges; a member missing, not (R, G), or of the wrong
   dtype; `D_plane` not finite and positive; `Sigma_L`, `Sigma_L_std` or
   `D_plane_std` not finite and nonnegative; and a `D_plane` that is not
   the file's own OQ-43 rule (the set's D4' at the unresolved slices,
   D_J elsewhere). A plane file of one replica has NaN replica standard
   errors and is refused by V8: the P4c1 pilot's file is of this kind
   (all three structures raise that refusal on `D_plane_std`; every
   other consistency check of the reader holds for that file, review r1,
   criterion 4). Only the
   replicas of P4c3 give a usable plane set.
4. **`PLANE_APPROXIMATIONS`** (D13 of the plane sets, fixed by the card
   before any result). Items (3) to (7) and (9) are those of
   `APPROXIMATIONS` (section 6). The other three read:
   - (1) flux-weighted homogenization over each slice (the radial
     structure averaged), except D (item 2);
   - (2) Fick's law with D = 1/(3 sigma_tr,J), the current-weighted
     transport cross section of the slice from the CE z-current moments
     (P1 in-scatter of the z-current, P_zz = phi/3); the flux-weighted D
     of the record on the slices listed as unresolved;
   - (8) a transverse-leakage removal Sigma_L = L_rad / phi per slice and
     group from the CE leakage through the r = 90 cm vacuum cylinder, the
     same in the static and dynamic operators.
5. **`axial_current_fv`.** `static_comparison` adds, per state (`None`
   for a set without CE axial currents), the FV's own net +z current on
   the R - 1 interior slice faces against the CE axial current. With a
   the last cell of a slice, b the first of the next,
   `D_f = 2 D_a D_b/(D_a + D_b)` and `c = (dx_a + dx_b)/2`,
   `J_FV = -D_f (phi_b - phi_a)/c`, at unit production (`phi = phi0/P`
   with the set's nu_sigma_f), against `J_CE = axial_current /
   sum_{r,g} nu_sigma_f flux`, also at unit production. The keys are
   `e_J_fv` (G,), `max|J_FV - J_CE| / max|J_CE|` per group,
   `sum_abs_ratio_fv_over_ce`, `J_fv`, `J_ce_unit_production`,
   `n_faces` and `rule`. A normalization per source neutron, or the
   FV current at the critical system's own normalization, would change
   the number. S4's `e_J`
   (section 10.4) is Fick's law applied to the CE flux and stays as it
   was.

#### Checks at the committed code

The numbers are from the independent reviews of the branch,
`.collab/reviews/2026-11-03-wp2-p4c2-claude__claude-opus-5-5-r1.md` and
`.collab/reviews/2026-11-05-wp2-p4c2-claude__claude-opus-5-5-r2.md`
(owl, native SkylakeX and OpenBLAS Haswell kernels, 6 threads). Code
commit `3546c4e` (after r1) restates D13 item (8) in `labels()` (section
6).

1. **Sets without the member are unchanged** (criterion 1). The
   `static_comparison` of the three P3 record sets at m = 2, 4, 8 and the
   six P4b kernels of record (K and R0) are bitwise equal to the records
   on both kernels, apart from the added keys and the positivity `rule`
   text of the nine state records (that text differs identically at the
   base `8645cec`, so it is not P4c2's). The record sets are written
   byte-identically by the base and the branch. The four `run_case`
   cases, the five `configs/noise/` cases, V5, V9 and `verify_review`
   differ from the base in `source_sha256` only (12 npz files, 378
   arrays). The S021 benchmark reruns (4 files, 386 arrays; r2:
   `00runs/benchmarks/2026-11-05/wp2-p4c2-d2`) differ in `source_sha256`
   only, which is `0de70545...` on the final tree (r1: `191bdc29...`).
2. **Fold equivalence** (criterion 3). For synthetic sets with G = 1, 2,
   4 (`numpy.random.default_rng(20261021)`) and the P3 record CASMO-2 set
   with a synthetic Sigma_L, the adapters, `static_state`, every key of
   `static_comparison` but the labels, the sha256 and `removal_rule`, and
   P4b's `noise_kernel` K and R0 by both routes equal their values for
   the folded set bit for bit, on both kernels. Only the labels differ:
   the `material_yaml` header of the member set differs from the fold's in
   two lines, the sha256 and item (8) (r2).
3. **e_J_fv, record CASMO-2 at m = 8** (criterion 5): 0.180084 and
   0.205248 for the two groups, with `sum |J_FV| / sum |J_CE|` 0.84936
   and 0.74947; the review's own transcription agrees within 6.5e-14
   relative, and on Haswell to 1e-13. CASMO-4 at m = 8 gives 0.0549 to
   0.2814 and CASMO-8 0.0536 to 0.3051. These are on the record sets,
   whose D is not the plane set's: they state what the FV currents are
   before P4c3, not whether a plane set preserves the axial currents.
4. **Suites.** The landing suite of the merged tree passed (r2:
   15556 passed, 1455 skipped without `00runs/`, 2 xfailed; r1 at the
   earlier tree: 15541 passed).

#### Limits

1. The member is verified statically only: no plane set exists until
   P4c3, and no dynamic comparison is made. The kernels of a plane set
   carry the stated model error of its approximations, as in section 11.
2. `tools/femffusion_surrogate.py` reads `s.sigma_a` directly and so
   ignores the member (section 12): a FEMFFUSION cross-check of a plane
   set would run without Sigma_L. It is a later phase.

### 10.9 P4c3: the plane-moment campaign of record

Card TASK-20261015-01, phase P4c3 (branch `wp2-p4c3`, from master
`0b6ce67`; runs only, no source change). Every value is from the record
`00runs/wp2_surrogate/2026-11-06/p4c3/` unless a line names another
file: `readings/q0_q2.json` (sha256 `cc1cbb70`), `readings/q3_q9.json`
(`599f89ed`), `readings/q8b_20_59.json` (`211baa8c`), `readings/exits.json`,
`readings/provenance.json` and `ledger.json`. The manifest
(`manifest.json`, 308 files) has sha256 `fa75f294`; the addendum written
after the owner's ruling (`manifest_addendum_1.json`) has `ba6f9118`
and leaves every file of the base manifest unchanged. The drivers are
`driver/p4c3_driver.py` (sha256 `ac597086`, hashed before any record
was read) and `driver/q8b_20_59.py` (`efb6bcc8`, hashed before its
reading). The criteria are those of the card's P4c3 section (Q0 to Q9),
set before the runs. All readings are static: static agreement with
the CE run verifies no frequency response.

#### What ran

1. **Replicas.** Five replicas, seeds 2101 to 2105 (the same seeds as
   P3, OQ-41), budget B0 of P3 (5e4 particles x 150 batches, 50
   inactive), `generate --plane-moments` on owl and the runs on the
   necluster build (section 8.9) with 12 threads and niceness 10. The
   deck and the tallies are those of the P4c1 pilot (section 8.10).
2. **Workers, by index only.** 2101, 2102 and 2104 ran on worker 0,
   2103 and 2105 on worker 1 (`ledger.json`, `jobs[].worker_index`).
   2101 ran alone first (the checkpoint); then 2102 and 2103 ran at the
   same time, then 2104 and 2105 (K = 2). Each job passed the worker
   preflight of section 8.9; the cross-section list (972 files) was
   equal to owl's before the first job and again after the last
   (`workers/b5after`).
3. **Cost.** The state-point runtimes are 3530.5, 3523.3, 3537.7,
   3591.7 and 3535.3 s (`E7c_time_stops.t_tot_s`); their sum is
   17718.6 s, 4.92 worker-hours against the card's expected 4.9 to 6.4
   (at most 12.5 by the entry rule). The wall time from the first
   launch to the last end was 3.0 h (`ledger.json` gateway start and
   finish). E7c (section 8.9, with f = 1.5): the reference `t_rep` of
   the P4c1 pilot of record is 3604.5 s, the entry bound is 9000 s, the
   checkpoint stop for 2101 is 5406.7 s and the sum stop 27033.6 s;
   no replica and no sum exceeded its stop (`per_replica_over` is empty,
   `sum_over` false). Each run's peak memory was 1.27e9 B (E8).
4. **Exports.** `export --build necluster` and `check` for each seed
   and for the five-replica record ran on owl, all exit 0
   (`readings/exits.json`), at four threads (`provenance.threads` of
   `readings/q0_q2.json` and `readings/q3_q9.json`: `OMP_NUM_THREADS`
   and `OPENBLAS_NUM_THREADS` "4"; the cluster runs used twelve, in
   `ledger.json` `job_command` and each `back/run_<seed>` run JSON; call
   7 below).

#### Results

**Q0, inputs: holds.** Each seed's `settings.xml` is byte-identical to
P3's, and the geometry and materials are P3's (F3.1).

**Q1, exports: holds.** The verdict of every export (E1, E2, E3, E4,
E6, E8 and E10) is true, and the worker, owl and record file lists are
equal for each seed (10 lines per seed). R2: the E5 statistic has
max |Z| = 1.0969 at m = 488 against z_crit = 4.7484 (slice 24, group
0). R4(a)': the dropped flux fraction of CASMO-2 is 9.34e-5 and
2.59e-4 per group (bound 1e-3). R4(b)' (reported): L_rad = 3.6556e-3 per
source neutron, Delta rho_L = +367.6 pcm, reading "stated". R5: the
global delayed fraction is 6.4638e-3, the largest regional deviation
from it is 2.78e-3 relative (stop at 5 %) and the decay constants
increase strictly. R7' (reported): the coefficients D and sigma_a read
"stated", with 1 and 6 of 40 tests between 2e-3 and 5e-3 (largest
3.61e-3, sigma_a, group 0, slice 49); nu_sigma_f and the scatter read
"precise"; none exceeds 5e-3.

**Q2, same histories: all five.** Against P3's replicas, the source
bank (50000 sites) is bitwise equal, k_combined agrees within 1.04e-13
relative at worst (bound 1e-11), and every non-`_std` array agrees
within 1.04e-13 relative abs-max (bound 1e-9; the worst array is
`CE__k_combined` in every replica). The standard-deviation arrays
agree within 1.6e-11. The B8 statistic was not needed.

**Q3, plane quantities (CASMO-2, kept slices 10 to 70, 61 slices).**

1. *D_J/D4'.* Above 1 in 37 of the 39 resolved slices (group 0) and 39
   of 41 (group 1); over the 20 fueled slices 30 to 49 the median is 1.27
   and 1.59, the maximum 1.57 and 3.58 (slice 49, thermal group). The
   prediction (above 1 in most slices, largest in the thermal group of
   the fueled slices) holds.
2. *f.* In the fueled slices |3f - 1| is at most 0.0319 (group 0) and
   0.0086 (group 1), within the prediction 0.05. Over all kept slices it
   reaches 0.284 in group 0.
3. *Sum of L.* The mean over the five replicas of the sum over the 80
   slices and 8 groups is 3.6556e-3, against P3's L_rad
   3.6556e-3: relative difference 8.9e-16 (bound 1e-9).
4. *Unresolved slices.* 22 and 20 of 61 per group. The prediction was at
   most 8, and the card's stop is above 12. See the next subsection.

**Q4, S4 on the plane set (CASMO-2, m = 8).**

| Quantity | Set B (record, no Sigma_L) | Plane set DL |
| --- | --- | --- |
| Delta rho (pcm) | +2726.2 | -395.6 |
| Richardson Delta rho (pcm) | not formed | -397.0 |
| e_F | 0.0176 | 0.00941 |
| e_phi per group | 0.0252, 0.0780 | 0.0185, 0.0245 |
| e_J_fv per group | 0.180, 0.205 | 0.0501, 0.0505 |
| S4 e_J (Fick, CE flux) | 0.218, 0.350 | 0.147, 0.140 |
| sum abs J_FV / sum abs J_CE | 0.849, 0.749 | 1.032, 0.978 |
| balance residual, sum over slices and groups | -3.84e-3 | -1.84e-4 |

Delta rho at m = 2, 4 and 8 is -375.0, -391.4 and -395.6 pcm; the
Richardson value comes from the pair 4, 8 with an observed order of
1.996 (order 2 assumed). k_CE is this export's `k_combined[0]`,
0.9944825753093409 (P3's, 0.9944825753093116, differs by 2.9e-14
relative). Readings: Delta rho "adequate" (|Delta rho| <= 500 pcm); e_J_fv
"axial currents preserved" (<= 0.10). The prediction for Delta rho, [-200,
+800] pcm, is **missed**: the value lies 195.6 pcm below the lower end. The
other Q4 predictions hold (e_J_fv <= 0.10, the ratio within [0.95, 1.05],
the residual sum -1.84e-4 within -1.83e-4 +- 0.5e-4). Set B is the record Z
set of this export (its sha256 `d6fa56bd`, P3's is `c483c2f8`: the bytes
differ), and its Delta rho equals the record's 2726.2145 pcm within 3.4e-9
pcm. The bytes differ for two reasons found in the review (r1,
REV-d5e5928-03). First, 28 of the 33 arrays differ by at most 1.7e-12
relative: the histories are the same and the bank is bitwise equal, but
the tally sums of a 12-thread run are not bitwise between two runs.
Second, the provenance metadata differ (the deck path, the worker list,
the state-point sha256 values). The 3.4e-9 pcm gap is about 3.0e-9 pcm
from the CE k (2.95e-14 relative) and about 4e-10 pcm from the FV k.

At m = 8, CASMO-4 gives Delta rho = -460.7 pcm (Richardson -462.1) and
max e_J_fv 0.116; CASMO-8 gives -352.0 pcm (Richardson -353.4) and max
e_J_fv 0.173 (the "not preserved" band lies above 0.15; the reading is
CASMO-2's and these are reported).

**Q5, attribution (m = 8).** Delta rho of the four sets, CASMO-2: B
+2726.2, D (plane D only) +65.0, L (Sigma_L only) +2270.8, DL -395.6
pcm.

| Quantity (pcm) | CASMO-2 | CASMO-4 | CASMO-8 |
| --- | --- | --- | --- |
| s_D | 2663.8 | 2497.4 | 2275.9 |
| s_Lt | 458.0 | 464.3 | 467.3 |
| interaction (CASMO-2) | -5.2 | | |

Reading (CASMO-2): s_D >= 1800 pcm, "the plane-homogenized D accounts
for the Fick's-law share". The prediction for s_D, [1500, 2500] pcm,
is **missed**: 2663.8 pcm lies 163.8 pcm above the upper end. The
prediction for s_Lt, [350, 600] pcm, holds. The group structure: Delta
rho_DL is -395.6 (CASMO-2) and -352.0 pcm (CASMO-8), a difference of
43.6 pcm, so "CASMO-2 adequate" (<= 150 pcm).

**Q6, variants (CASMO-2, m = 8; difference from DL).** D_Jf (3 f D_J):
-527.2 pcm, -131.7 pcm from DL, "material". Mean of the per-replica
ratios: -397.1 pcm, -1.5 pcm, "immaterial". Interpolated unresolved
slices (D from the interpolated Sigma_tr,J at every slice): -398.2 pcm,
-2.7 pcm, "immaterial".

**Q7, replica spread: holds.** The five per-seed plane sets (each
replica's own ratios and the pooled mask) give Delta rho_DL
-376.9, -456.4, -352.3, -379.1 and -415.4 pcm with the common k_CE;
se = 18.1 pcm (bound 50, prediction <= 30). With each replica's own
k_CE the values are -441.0, -431.1, -325.2, -354.9 and -427.7 pcm and
se = 23.4 pcm.

**Q9, wording.** Stated by the record (`Q9`): every reading is static;
D_J is current-weighted and not fitted (no parameter is chosen against
k or J_CE, but the e_J check shares its histories with the weights);
Sigma_L is tallied (the CE leakage through the r = 90 cm vacuum cylinder
per slice and group); the record surrogate and P4b's kernels stay as
history; the plane set is a "diffusion surrogate".

#### The Q3 stop and the owner's ruling (post-results)

1. **The stop.** The unresolved count of CASMO-2 was 22 and 20 of 61
   against the card's stop above 12, so Q8(b) failed and Q8 read "not
   replaced" (`Q8.reading`, `readings/q3_q9.json`); the other five
   conditions held (a: `read` and `static_state` pass; c: |Delta
   rho_DL| = 395.6 <= 1000 pcm; d: max e_J_fv 0.0505 <= 0.15 and below
   set B's 0.205; e: e_F 0.0094 <= 0.05; f: Q7). The run stopped for
   the owner, as the card says. Nothing was rerun and no rule was
   changed.
2. **Why the count is high.** The unresolved test of section 8.10
   flags a slice and group when `|J_z| < 0.05 max |J_z|` over the kept
   slices, when the replica se of D_J exceeds 5 %, or when Sigma_tr,J is
   not positive. The first of them is relative to the maximum current
   over the whole kept range, so it flags the low-current axial tails.
   The J rule flags 22 and 19 slices, the se rule 4 and 5, and the
   Sigma_tr rule none. The flagged slices are 10 to 19, 38 and 60 to 70
   (group 0) and 10 to 18, 36, 37 and 62 to 70 (group 1). The limit 12
   was set from the P4c1 pilot, which kept the 40 slices 20 to 59 (1
   unresolved per group, section 8.10), not the 61 of the record.
3. **The ruling.** On 2026-11-06 the owner ruled (post-results,
   "approve 20-59"): Q8(b) counts the unresolved slices over the Z-mesh
   slices 20 to 59 (the pilot's scope behind the limit 12), with every
   Q3 sub-rule unchanged; the counts over 10 to 70 (22 and 20) stay
   reported. If the count in both CASMO-2 groups is at most 12, Q8
   reads "fixed"; otherwise the stop stands. No rerun: the count is
   computed from the existing record.
4. **Original and new reading.**

| | Original rule | Rule after the ruling |
| --- | --- | --- |
| Range counted | kept range, slices 10 to 70 (61) | slices 20 to 59 (40) |
| Limit | 12 per group | 12 per group |
| CASMO-2 count | 22 and 20 | 1 and 2 |
| Q8(b) | false | true |
| Q8 reading | not replaced (`q3_q9.json`) | fixed (`q8b_20_59.json`) |

Within 20 to 59 the unresolved slices are 38 (group 0) and 36 and 37
(group 1); by rule, J: 1 and 1, se: 1 and 2, Sigma_tr: 0 and 0. For
CASMO-4 the counts are 0, 2, 1 and 2 and for CASMO-8 0, 2, 1, 3, 5, 5, 3
and 4 (reported). The ruling changes the count, not the set: the plane
set of record still holds D4' at all 22 and 20 flagged slices of its
61, and every value of Q4 to Q7 above is that of the original run. This
is a refined rule fixed after the results; the preregistered reading
was "not replaced", and it stays in `readings/q3_q9.json`.

#### Q8: fixed

Under the ruling, Q8 reads **fixed**: the CASMO-2 plane set replaces the
record surrogate as the input of P4b's kernels, with |Delta rho_DL| =
395.6 pcm (<= 500) and max e_J_fv = 0.0505 (<= 0.10). The set is
`plane_sets/z_casmo-2` (sha256 `6395e95b`; CASMO-4 `6ab4242b`, CASMO-8
`928517af`; the `plane.npz` is `0a21e5b8`). "Replaces" means that
P4c4 runs P4b's `noise_kernel` on this set; P4b's kernels of record,
and the record surrogate, stay as history (Q9). P6d takes its primary D
route from this reading (card OQ-60). The static agreement is a
statement about the discretized diffusion model against the CE run; the
kernels of the plane set carry its stated static model error and
verify no frequency response.

Two predictions of the card were missed and are stated as missed: the
CASMO-2 Delta rho_DL of -395.6 pcm against [-200, +800] pcm, and s_D of
2663.8 pcm against [1500, 2500] pcm. The first lies on the
negative side: the plane set now sits below the CE k by 395.6 pcm (k_FV
0.990586 against 0.994483), where the card expected it between
-200 and +800 pcm. Neither miss changes a reading: Delta rho
is in the "adequate" band and s_D in the band above 1800 pcm.

#### Judgment calls of the run

1. **Gateway client.** The jobs were submitted through the generic
   gateway client (`helpers/noisedt_gw/ssh_client.py`) with the deployed
   copy of the code at `0b6ce67` as its agent command (`--exclusive`,
   `--max-load 32`, `--nice 10`, a 14400 s cap around the whole job,
   workers in config order, eligible indices with no lease), and not
   through a task-specific route.
2. **No cluster clone.** The tool and its four helper scripts went to a
   dispatch directory on the login host by `git archive` of `0b6ce67`
   and rsync, each file checked by sha256 on the worker before the
   run; no repository clone was made on the cluster.
3. **Per-seed sets.** Each replica's plane set for Q7 is built with
   `dataclasses.replace` from the record Z set, the replica's own D_J
   and Sigma_L, and the pooled mask, because
   `with_plane_homogenization` refuses a one-replica file by design
   (section 10.8, item 3). The sets are written to
   `plane_sets/z_casmo-2_<seed>`.
4. **Common k_CE in Q7.** The se uses the record's k_CE for every
   replica (S6's form); the se with each replica's own k_CE is beside it
   (18.1 and 23.4 pcm).
5. **Sum of L, relative.** Q3's check is the relative difference
   against P3's L_rad (bound 1e-9); the absolute difference, 3.0e-18, is
   beside it.
6. **Mean of ratios replaces both.** The variant "mean of the
   per-replica ratios" replaces D_J and Sigma_L together (each by its own
   mean of ratios), with the pooled mask at the flagged slices.
7. **Owl load.** The export of 2101 started at an owl one-minute load of
   23.5, above the rule of 20 (38 s, four threads, niceness 10). The
   later owl steps waited for a load below 20 (2102 and 2103 started at
   18.2 and 17.4). These loads are in the run notes only, not in the
   record's files; the thread count is in `readings/q0_q2.json` and
   `readings/q3_q9.json` (`provenance.threads`). The exports are
   deterministic
   numerics at four threads; the deviation is stated and the record is
   not repeated.

#### Limits

1. Every reading is static, at one structure of record (CASMO-2, m = 8)
   with CASMO-4 and -8 reported; no dynamic comparison with the
   continuous-energy run exists. The kernels of the plane set (P4c4)
   have since run (11.8).
2. D_J is current-weighted and not fitted, but the e_J check shares its
   histories with the weights (Q9): e_J_fv is not an independent
   verification of D_J.
3. The plane set holds D4' at 22 and 20 of its 61 slices (the flagged
   axial tails and a few interior slices). The Q6 interpolation moves
   Delta rho by 2.65 pcm, so the choice is immaterial for Delta rho; it
   was not tested on the kernels.
4. CASMO-8's e_J_fv (0.173) is above the "partly" band of 0.15 and
   CASMO-4's (0.116) is in it; the preserved-currents reading is that of
   CASMO-2.
5. The ruling of 2026-11-06 is a rule refined after the results. A
   count over 10 to 70 would stop the phase.
6. The replica spread rests on five replicas and on k_CE of this export.
7. `tools/femffusion_surrogate.py` still ignores the member
   (section 10.8, limit 2).

## 11. Noise kernels (P4b)

Phase P4b of card TASK-20261015-01 (code `16d8d02`, merged into master
at `d730666`; base master `698c7ea`; run of record
`00runs/wp2_surrogate/2026-10-22/p4b/`, manifest sha256 `b8e57b9f`,
`run_record.json` sha256 `243fc590`, owl, six threads, native
SkylakeX and the Haswell kernel) adds `K[omega, detector, mode]` to
`msrnoise.surrogate`. The orientation is the TFM-C and `noise_sim`
one. Every kernel is a diffusion-surrogate result: the labels (D13,
items 6 and 7 where true of the kernel, 11.3) and the note say that static agreement with the CE run
is not dynamic agreement (section 6). The values below are read from
`run_record.json` and the part files under `native/` and `haswell/`;
where the two kernels differ in the last digits, both are given. The
record runs on the record surrogate with its stated static model
error (section 10.4, 10.6), not on a calibrated one.

### 11.1 API

| Name | Role |
| --- | --- |
| `noise_kernel(surrogate, state, modes, detectors, omegas, route='forward', *, model_error=None)` | `SurrogateKernel` for a `'z'` set and a `StaticState` of it |
| `KernelMode`: `absorption_mode(group, window)`, `fission_mode(window)`, `source_mode(group, window)` | noise source per unit amplitude over a z window (cm, edges on cell faces) |
| `KernelDetector`: `flux_detector(group, window)`, `fission_rate_detector(window)` | detector row over a z window |
| `default_modes(surrogate, windows)`, `default_detectors(surrogate, windows)`, `slab_window(surrogate)` | the card's D9 sets |
| `SurrogateKernel` | `omega_rad_s` (F,), `K` (F, D, M) complex, `R0` (D,), `K_relative = K / R0`, `route`, `labels`, `record`, `sha256` |
| `write_kernel(kernel, directory)`, `read_kernel(directory)` | `kernel.npz` then `manifest.json` (the completion marker); append-only |

Units per unit amplitude (the label `normalization` holds the same
text):

1. absorption: `delta sigma_a = 1 /cm` in one group over the window,
   the source `b_g = -phi0_g` on its cells;
2. fission: `delta nu_sigma_f / nu_sigma_f = 1` in every group over
   the window (`perturbations.fission_forcing` with the critical
   `nu_sigma_f / k_FV`);
3. source: unit total neutron strength in one group, density
   `1/|W|` on the window;
4. flux detector: the window average of one group's flux;
5. fission-rate detector: the window integral of
   `sum_g (nu_sigma_f,g / k_FV) phi_g`;
6. the state `x0 = (phi0, C0)` is used as given. `static_state`
   normalizes to unit production of the critical system. For the
   absorption and fission modes `K` scales with the state and
   `K_relative = K / R_d0` (`R_d0` the detector reading of `phi0`)
   does not. For a `source_mode`, `b = 1/|W|` and both detector rows
   are independent of `phi0`: `K` does not change and `K_relative`
   scales by 1/c.

The default D9 sets on the P4b record windows (ten 6 cm layers from
z = -40 to 20 cm and the whole slab, 11 windows) give 33 modes
(absorption in group 0 and in the last group, and the fission mode,
per window) and 22 detectors (last-group flux and fission rate per
window). The kernels of record have shape (17, 22, 33): 13 frequencies
from 1 to 1000 rad/s in steps of a quarter decade and four below.

### 11.2 Operator and routes

The operator is `flowing.coupled_block_arrays` on `cell_arrays(m, u)`
of the set, with every `nu_sigma_f` divided by the state's `k_FV` (D8),
the state's faces and an open inlet (`loop_time_s=None`); the
precursors are the set's `precursors()`. The state must be the
set's own: its mesh and per-cell arrays must equal `cell_arrays(m, u)`
bit for bit, its `phi0` must be positive in every group and cell, and
`x0` must be critical for the operator, `||A(0) x0|| <= 1e-9 ||F x0||`
in the max norm (`F x0` the fission part). A `ValueError` otherwise.
`omegas` must be finite and positive: the critical operator has the
`1/omega` pole at DC (AGENTS.md).

One `splu` of the full block `A(omega)` is made per frequency.

1. `route='forward'`: one solve per mode, `K[d, j] = r_d^T x_j`.
2. `route='adjoint'`: one transposed solve per detector,
   `y_d = A^{-T} r_d` by `splu(A).solve(r, trans='T')`, and
   `K[d, j] = y_d^T b_j`. `trans='H'` would give `conj(y)` and a
   wrong kernel (AGENTS.md, importance rule).

The record of a kernel holds the componentwise (Oettli-Prager)
backward error of the solves, its maximum per frequency
(`backward_error_max_per_omega`), a diagnostic, with a floor of
`eps^2` of the largest term (the precursor tail downstream of the
fuel at u = 1e-8 cm/s underflows to subnormal numbers).

### 11.3 Labels, files and refusals

A kernel's labels are `generator`, `model_fidelity`
(`'diffusion_surrogate'`), `surrogate_sha256`, `normalization`,
`approximations` (the D13 items in the set's order, less each item
false of the operator: item 6, the stagnant limit with an open inlet,
when u differs from 1e-8 cm/s (`STAGNANT_ITEM`), and item 7, the
zero-flux faces, unless both faces are `zero_flux` (`ZERO_FLUX_ITEM`);
the two drop independently, so a reflecting kernel at 1e-8 cm/s holds
item 6 and not 7, a mixed pair of faces drops 7, and items 1-5, 8 and
9 hold for every kernel), `operator` (u, inlet, faces, m,
`n_cells`, `k_fv`, group structure, the rule) and `note`. With
`model_error=` they also carry the set's stated static model error.
The kernels of record carry, per structure and mesh, the owner's
decision of 2026-10-21 ("P4b on R-B; plan the fix"), `k_ce`, `k_fv`,
`delta_rho_pcm` (CASMO-2, m = 8: +2726.2 pcm, from `p4a/native/s4.json`),
its Richardson value (+2725.2 pcm), `e_F`, `e_J`, and the P4a-D T1
decomposition of the m = 1 driver. For CASMO-2 that is 2790.8 pcm
= `s_J` 2301.2 (0.825, "Fick's-law axial currents") + `s_L` 489.6
- 18.4 (interaction), with replica standard errors; sources and their
sha256 are in the label (`00runs/wp2_surrogate/2026-10-21/p4a-d/t1.json`).
The T1 shares are those of the m = 1 driver, not of the m = 8 state.

`write_kernel` and `read_kernel` share one check,
`_require_kernel_labels` (a `ValueError` each), which tests in this
order:

1. the labels operator has u = 1e-8 cm/s (`STAGNANT_U`) and an open
   inlet;
2. its faces are a pair (left, right) from `zero_flux`/`reflecting`
   (`KERNEL_FACES`);
3. the record states the same u, faces, and inlet as the labels;
4. item 6 (`STAGNANT_ITEM`) is present;
5. item 7 (`ZERO_FLUX_ITEM`) is present exactly when both faces are
   `zero_flux`.

The check covers these five rules only. The other items and their
order, and the other operator keys (`m`, `n_cells`, `k_fv`, ...), are
the set's and are not checked.

A kernel at another speed (the K1 route (a) kernels, 1e-2 cm/s) is
computed but refused by the writer (K5, "write at u = 1e-2"). This is
an implementation choice, not in the card: the labels would state a
limit the kernel does not have. By rule 5, a reflecting kernel at
1e-8 cm/s is written without item 7, and a kernel with item 7 on a reflecting or
mixed pair is refused. `read_kernel` verifies the manifest
(format, version, `model_fidelity`, the npz name and sha256, every
member's sha256, header, shape and dtype, the labels equal to the
metadata's, and the five checks above) and converts
nothing; every refusal is a `ValueError`. The npz is written with stored members and fixed timestamps; across the
two OpenBLAS kernels the arrays differ in the last digits (11.5).

### 11.4 Criteria K1-K7 (record surrogate, CASMO-2, m = 8)

The frequency sets are those of the driver
(`00runs/wp2_surrogate/2026-10-22/p4b/driver/p4b_gates.py`, sha256
`8d0253e9`): Omega_W = 10^(k/4) rad/s, k = 0..12 (1 to 1000);
Omega_G = Omega_W from 10 rad/s (9 points); Omega_P = 10, 100,
1000 rad/s; Omega_DC = 0.01, 0.03, 0.1, 0.3 rad/s. Record
mesh m = 8 is dz = 0.25 cm, n = 488 cells.

| Criterion | Bound | Measured (SkylakeX; Haswell where it differs) |
| --- | --- | --- |
| K1 FV against the exact reference, Omega_G, five sources, both groups, both routes | e <= 5e-3 | route (a) 3.6498e-3, route (b) 3.6490e-3 (both kernels to 4 digits); margin 1.37 |
| K1 order between m = 4 and 8, Omega_P | >= 1.6 | minimum 1.937 |
| K2 stagnant limit, u = 1e-8 against 1e-9 cm/s, Omega_W, absorption modes | e <= 1e-7 | 3.989e-10 |
| K3 forward against adjoint, m = 2, Omega_W and Omega_DC | <= 10 kappa_1 eps max\|K\| | ratio 1.96e-4 (SkylakeX), 2.77e-4 (Haswell) |
| K4 one region, uniform scatter, against `mpact.noise_kernel` | 1e-13 relative | 0 (forward, bitwise equal) |
| K5 labels and refusals | all hold | 13 of 13 refusals hold, round trip bitwise |
| K6 scaling, c = 2 and 0.25, both routes | 1e-14 relative | 0 (bitwise) |

All seven pass on both kernels and no stop condition arose
(`run_record.json`, `stops` empty). K1 uses 600 reference calls
(65.2 s SkylakeX, 69.4 s Haswell).

1. **K1.** One-cell box sources (density 1/dz) in group j in {0, 1}
   at the cell centres nearest z = -30, -15, 0 and 10 cm and at the
   centre of the kept reflector slice 10 cm outside the lowest fueled
   slice (z = -49 cm); responses at every cell centre; e per group
   is `max|K - ref| / max|ref|` over cells. (a) The FV kernel at
   u = 1e-2 cm/s against `point_source_response(regions)` at 1e-2.
   (b) The FV kernel at u = 1e-8 against
   `R = 2 G(1e-2) - G(2e-2)`, the Richardson limit in u (the mutant
   `2 G(2u) - G(u)` has the wrong direction). The worst case of both
   routes is the group-0 response to a group-1 source in the reflector
   at 10 rad/s (route (a)). The order is
   `log2(e(m = 4) / e(m = 8))`, its minimum at 1000 rad/s, group 0,
   a group-1 source at z = -49 cm (route (a)). The bound has a
   margin of 1.37, so a change that moves e by 37 % fails it: the
   criterion is tight on the reflector source.
   Reported, no bound: Omega_W below 10 rad/s, e = 3.90e-3; Omega_DC,
   e = 1.69e-2, 8.73e-3, 5.66e-3 and 4.39e-3 at 0.01, 0.03, 0.1 and
   0.3 rad/s (above the 5e-3 band at the first three frequencies).
   The FV kernel is the critical one here (critical residual 1.05e-12,
   an independent probe, not of record: `omega |K|` constant to 1e-5
   relative from 1e-7 to 1e-5 rad/s, so an exact 1/omega pole). The
   exact reference, built with the FV's `nu_sigma_f / k_FV`, is the one
   off criticality: `k_FV` (m = 8) exceeds the Richardson value by
   1.08e-5 (1.0221961 against 1.0221852, about 1 pcm, O(dz^2), P4a S4
   record). It has no pole, so the relative difference grows toward
   DC. This differs from the flowing cases of AGENTS.md ("At
   criticality G ~ 1/omega"), where the reference holds the critical
   sigma_a.
2. **K2.** The kernels at u = 1e-8 and 1e-9 cm/s, with the D9 modes;
   e per (detector, omega) over the absorption modes. Reported:
   fission modes 4.05e-10, relative kernel `K / R_d0` 5.93e-10.
3. **K3.** The routes differ only by roundoff. kappa_1 =
   `||A||_1 ||A^{-1}||_1` from the dense inverse of `A(omega)`
   ranges from 1.115e5 to 1.039e6 over the frequencies, so the bound
   `10 kappa_1 eps max|K|` (C = 10 fixed before any ratio, AGENTS.md
   "Near the critical 1/omega pole") is exceeded by none: the largest
   ratio is 2.8e-4, a factor of 3.6e4 under 10 (Haswell; 5.1e4 on
   SkylakeX). Reported: fission modes, ratio 1.70e-4 (Haswell) and
   1.97e-4 (SkylakeX). On the record mesh (m = 8) both routes are
   written; their difference is 3.93e-14 (Haswell) and 5.16e-14
   (SkylakeX) relative.
4. **K4.** A synthetic one-region set (two groups, uniform scatter,
   reflecting faces, 40 cells, u = 1e-8 cm/s, Omega_P): the absorption
   cell kernels of `noise_kernel` equal `mpact.noise_kernel` on a
   `BasisState` of the same critical medium. The forward route is
   bitwise equal in all four (perturbation, response) group pairs;
   the adjoint route differs by 3.67e-15 (Haswell), 3.82e-15
   (SkylakeX), reported.
5. **K5.** Refused: a manifest without labels; manifest labels with
   item 6 dropped; a consistent artifact without item 6 (on write and
   on read); a tampered npz; `omega` 0, -1, NaN and inf; a state with
   `k` scaled by 1 + 1e-6; a state with `phi0` alone scaled by 2; a
   state of the CASMO-4 set; a write at u = 1e-2 cm/s (the 13
   refusals of the record). The driver adds a state of the replica-2101 CASMO-2 set only when its
   region count equals the record set's; the record has no such entry.
6. **K6.** `phi0, C0 -> c (phi0, C0)` scales `K` by c and leaves
   `K / R_d0` unchanged (D9's absorption and fission modes; a source
   mode's `K` is independent of `phi0`, 11.1, item 6). Required at c = 2 and 0.25 (powers of two, where
   the scaling of a floating-point solve is exact; this is the
   expected reason they are bitwise): bitwise equal on
   both routes. c = 3 is reported, not required: forward 7.47e-15
   (Haswell) and 5.03e-15 (SkylakeX) relative, adjoint 2.18e-15 and
   1.02e-15, inside the card's 1e-14 although not required to be.
7. **K7 (reported, no band).** See 11.5.

### 11.5 Reported items (K7)

1. **Omega_DC.** CASMO-2, m = 8: the largest |K| is 5.17e4, 2.31e4,
   1.25e4 and 7.87e3 at 0.01, 0.03, 0.1 and 0.3 rad/s: it falls by
   a factor of 6.6 over a factor 30 in frequency, not like
   1/omega. No pole law is claimed: 0.01-0.3 rad/s lies at and above
   the smallest precursor decay constant (lambda_min = 0.0133 /s), where
   the delayed-neutron transition ends the 1/omega rise; the FV kernel
   itself is critical with an exact 1/omega pole (11.4, item 1). The K1
   error at these frequencies is above.
2. **Structure.** For the fission-rate detectors and the absorption
   modes of the lowest group on Omega_W (11 windows each), the largest
   relative difference `max|K - K_C8| / max|K_C8|` is 0.886 for
   CASMO-2 against CASMO-8 (0.871 for `K / R_d0`) and 0.820 for CASMO-4
   against CASMO-8 (0.817). The lowest group of each structure is a
   different energy range, so these modes are not the same
   perturbation: the numbers are a property of the model and need no
   band (card). They say that a per-group absorption kernel is not
   comparable between structures without a condensation of the mode;
   they are not an error of either.
3. **Mesh.** CASMO-2 kernels at m = 2 and 4 against m = 8, Omega_W,
   the 22 absorption modes (both groups) and all 22 detectors: e = 5.25e-3 (m = 2) and 1.06e-3 (m = 4), `K / R_d0`
   1.83e-3 and 3.69e-4; the ratio of the two is 4.95.
4. **Kernels of record.** Six kernels were written per OpenBLAS
   kernel (`native/kernels/`, `haswell/kernels/`; each
   `kernel.npz` and `manifest.json`): CASMO-2 at m = 8 (forward and
   adjoint), CASMO-4 and CASMO-8 at m = 8 (forward), CASMO-2 at m = 4
   and 2 (forward); all read back bitwise. `k_fv` is 1.022196
   (CASMO-2, m = 8), 1.019848 (CASMO-4) and 1.018707 (CASMO-8),
   against `k_CE` 0.994483; delta-rho 2726.2, 2501.0 and 2391.2 pcm.
   The two OpenBLAS kernels give the same kernels to 5.2e-12 relative at
   most (largest `e_max`, CASMO-2 m = 4), not bitwise (CASMO-8 5.98e-16);
   sha256 values are listed per file in the run's `manifest.json`.

### 11.6 Judgment calls

1. Each K1 reference uses its FV state's coefficients: the
   exact-route media carry `nu_sigma_f / k_FV` of that state (route (a):
   the u = 1e-2 state; route (b): the u = 1e-8 state for both
   references, 1e-2 and 2e-2), since the reference must solve
   the same critical operator the kernel does.
2. `write_kernel` and `read_kernel` take stagnant-limit kernels only
   (11.3).
3. K6 is required at the powers of two 2 and 0.25; c = 3 is reported
   (11.4).
4. The kernel labels carry the stated +2726 pcm static model error and
   the T1 shares (11.3), as the owner decided on 2026-10-21 (card
   execution record): every kernel of the record set carries them.

### 11.7 Limits

1. A diffusion surrogate, not a CE kernel: the labels say so, and the
   static model error (+2726.2 pcm on CASMO-2) is not removed. The
   +2726 pcm is not a statement about the kernel's accuracy against a
   CE kernel; no such comparison exists in P4b.
2. The stagnant limit only: no loop, u = 1e-8 cm/s (`write_kernel`).
   Flowing kernels are computable (the K1 route (a) kernel) but not
   stored.
3. 1-D slab, zero-flux faces in the record; no transverse leakage
   term (D13 item 8). The unfitted plane-homogenized D is P4c.
4. Near DC the K1 reference, not the FV kernel, is off criticality
   (about 1 pcm in `k`; 11.4, item 1): the K1 error at Omega_DC grows
   toward DC.
5. K1's margin is 1.37 against 5e-3 on the reflector source.
6. Windows must lie on cell faces and inside the slab; a window with
   an edge inside a cell is refused.
7. Records equal across the two OpenBLAS kernels to the order of
   1e-12 relative, not bitwise (11.5, item 4).

### 11.8 P4b's kernels on the plane set (P4c4)

Phase P4c4 of card TASK-20261015-01 runs P4b's `noise_kernel` and
`write_kernel` unchanged on the plane set that P4c3's Q8 reading
"fixed" selected (CASMO-2, with CASMO-4 and -8 for K7; the set is
`00runs/wp2_surrogate/2026-11-06/p4c3/plane_sets/z_casmo-2`, the
labels' "set" is DL, `D_plane + Sigma_L`). It is a run only: no
tracked source changed. Commit `a097df4` (`surrogate.py` sha256
`824fab4f`), owl, six threads, native SkylakeX and the Haswell kernel
(walls 70.4 s and 69.8 s). Record
`00runs/wp2_surrogate/2026-11-10/p4c4/` (`run_record.json`,
`manifest.json` written last, `walls.txt`, the driver under `driver/`
with `SHA256SUMS`, part files under `native/` and `haswell/`); the
tests are in `tests/test_surrogate_kernels.py` (`4b5572a`). Every
value below is read from `run_record.json`; both kernels are given
where they differ in the digits shown. The frequency sets and the
construction of each check are those of 11.4. No stop condition arose
(`stops` empty). P4b's kernels of record (11.4, 11.5) stay as history.

| Criterion | Bound | Measured (SkylakeX; Haswell where it differs) |
| --- | --- | --- |
| K1 FV against the exact reference, Omega_G | e <= 5e-3 | route (a) 3.9089e-3, route (b) 3.9080e-3 (both kernels to 5 digits); margin 1.279 |
| K1 order between m = 4 and 8, Omega_P | >= 1.6 | minimum 1.8749 |
| K2 stagnant limit, u = 1e-8 against 1e-9 cm/s | e <= 1e-7 | 3.846e-10 (SkylakeX), 3.843e-10 (Haswell) |
| K3 forward against adjoint, m = 2 | <= 10 kappa_1 eps max\|K\| | ratio 7.40e-5 (SkylakeX), 6.84e-5 (Haswell) |
| K4 one region against `mpact.noise_kernel` | 1e-13 relative | 0 (forward, bitwise) |
| K5 labels and refusals | all hold | 13 of 13 refusals hold, round trip bitwise |
| K6 scaling, c = 2 and 0.25, both routes | 1e-14 relative | 0 (bitwise) |

K1 to K6 pass on both kernels. Reported, no bound:

1. **K1.** Omega_W below 10 rad/s, e = 4.237e-3; Omega_DC, e =
   2.145e-2, 1.063e-2, 6.59e-3 and 4.89e-3 at 0.01, 0.03, 0.1 and
   0.3 rad/s (above the 5e-3 band at the first three frequencies, as in
   11.4, item 1).
2. **K3.** kappa_1 ranges from 1.513e5 to 1.469e6; fission modes, ratio
   8.78e-5 (SkylakeX) and 7.50e-5 (Haswell); the two routes differ by
   3.07e-14 (SkylakeX) and 3.06e-14 (Haswell) relative on the record mesh
   (m = 8).
3. **K4, K6.** Adjoint route of K4 differs by 3.82e-15 (SkylakeX) and
   3.67e-15 (Haswell); K6 at c = 3 (not required) is 6.89e-15 (SkylakeX)
   and 6.91e-15 (Haswell) relative forward.
4. **K7.** CASMO-2 against CASMO-8, Omega_W, the same modes and
   detectors as 11.5, item 2: e = 0.889 (0.880 for `K / R_d0`);
   CASMO-4 against CASMO-8, 0.838 (0.824). Mesh m = 2 and 4 against
   m = 8: e = 4.70e-3 and 9.46e-4 (`K / R_d0` 1.49e-3 and 3.04e-4).
   Largest |K| at Omega_DC, CASMO-2 m = 8: 5.24e4, 2.34e4, 1.27e4 and
   7.97e3 at 0.01, 0.03, 0.1 and 0.3 rad/s. As in 11.5, the CASMO-2
   against CASMO-8 numbers compare different energy ranges and are not
   an error of either.
5. **Kernels written.** The same six kernels per BLAS kernel as in
   11.5, item 4. The two BLAS kernels agree to 6.9e-12 at most
   (CASMO-2, m = 4), not bitwise.

**K8 (new, reported): the plane set against P4b's record kernel.**
For each detector d, mode j on Omega_W, e is `max_w |K_plane - K_rec|`
divided by the largest `|K_rec|` at d over all of Omega_W and all modes
of the same kind (absorption or fission), taken from the record kernel
of the same structure, mesh, route and BLAS leg. The denominator is a
choice made before the run, within the card's "abs-max per detector"
(D11); it is not the plane kernel's own maximum. Readings on e:
<= 1e-2 "insensitive to the plane homogenization", <= 1e-1
"sensitive", above that "strongly sensitive". The primary pair is
CASMO-2, m = 8, forward route.

| Pair (forward unless noted) | `K`, e_max (detectors "strongly sensitive") | `K / R_d0`, e_max (reading) |
| --- | --- | --- |
| CASMO-2, m = 8 | 0.2092 (4 of 22) | 1.380e-2 (sensitive, 22 of 22) |
| CASMO-2, m = 8, adjoint | 0.2092 | 1.380e-2 |
| CASMO-2, m = 4 | 0.2090 | 1.380e-2 |
| CASMO-2, m = 2 | 0.2084 | 1.381e-2 |
| CASMO-4, m = 8 | 0.1868 (4 of 22) | 1.280e-2 (sensitive, 22 of 22) |
| CASMO-8, m = 8 | 0.1713 (4 of 22) | 9.21e-3 (insensitive, 22 of 22) |

For the primary pair the `K` e_max is 0.1940 for the fission modes and
0.2092 for the absorption modes, and its worst entry is detector 11,
mode 21. Of the 22 detectors, 4 read "strongly sensitive" in `K`, 18
"sensitive", none "insensitive" (the lowest `K` entry is 0.0104, at
detector 18, 1.04 times the 1e-2 edge); all 22 read "sensitive" in
`K / R_d0` (the lowest per-detector value is 0.0115, also close to the
1e-2 edge), whose worst entry is detector 8, mode 21 (absorption modes
1.380e-2, fission modes 6.79e-3). The readings are the same on both BLAS
kernels. Hence the kernels are strongly sensitive to the plane
homogenization in absolute value for 4 of 22 detectors, and sensitive
(at most 1.4e-2) relative to the detector's own reading. These are
readings, not a bound, and say nothing about agreement with a
continuous-energy dynamic kernel.

Labels (every kernel manifest): `PLANE_APPROXIMATIONS` as `approximations`
(the plane D of `1/(3 Sigma_tr,J)` and the transverse-leakage removal,
items 2 and 8), the note of 11.3, and `model_error` with the
Delta rho_DL of the set (CASMO-2, m = 8: -395.58 pcm, the Richardson
value -396.96 pcm; CASMO-4 -460.73 pcm, CASMO-8 -352.03 pcm), the Q5
block at m = 8 (the block printed here is CASMO-2's; the CASMO-4 and
CASMO-8 manifests store their own s_D and s_Lt, in the 10.9 columns; the
four sets' Delta rho `B` 2726.21, `D` 65.01, `DL`
-395.58, `L` 2270.83 pcm, and the shares computed from them: s_D 2663.81,
s_Lt 457.99, interaction -5.21 pcm), and the Q8 reading "fixed" with the
owner ruling that fixed it (the original reading "not replaced" and the
post-results ruling on slices 20-59 are recorded in the manifest and on
the card, not restated here). The manifest's reading "CASMO-2 adequate"
is the group-structure reading; the s_D reading is "the plane-homogenized
D accounts for the Fick's-law share".

The `model_error.q8` block is the CASMO-2 replacement decision in every
kernel manifest, so its `unresolved_20_59 = [1, 2]` is CASMO-2's count,
also in the CASMO-4 and CASMO-8 manifests. There it sits untagged beside
`structure` casmo-4 or casmo-8, whose own counts over slices 20-59 are
[0, 2, 1, 2] and [0, 2, 1, 3, 5, 5, 3, 4] (P4c3 `readings/q8b_20_59.json`).
No criterion reads the count in those manifests, and the record is
append-only, so it stays as written.

Wording. Static agreement with the CE run is not dynamic agreement:
the plane set's small static model error (Delta rho_DL, above) does not
verify any frequency response, and K1 to K6 test the solver, not the
physics. Under OQ-48 the kernel of record moves from P4b's (11.4, 11.5)
to P4c4's for the later phases that use the surrogate kernel (P5 RR6
and P9); P4b's stay as history. Whether those addenda quote `K` or
`K / R_d0` is open, since K8 reads 0.209 (strongly sensitive in 4 of
22 detectors) for `K` and 0.0138 (sensitive) for `K / R_d0`.

## 12. FEMFFUSION evaluation (P7, F0)

Status: record only. P7 of card TASK-20261015-01 builds and reads an
outside program and commits nothing but this section and the register
entry (merged from branch `wp2-p7` at `888c437`). Record of evidence:
`00runs/femffusion/2026-10-25/f0/record.json` (sha256
`084bdafda718385078b0119a72e1196af362a99ab5bad407f483388c6f4daf83`),
with `logs/`, `example_1d/`, `probe_bc0/`, and `make_record.py` beside
it. Every number and every `file:line` below is read from that
record, except where the addendum below corrects it (12.3, 12.4,
12.5 items 1 and 2, and limit 7); the lines are those of the clone at
the pin. The choice of faces and of
the precursor route for P8 was decided by the owner on 2026-10-25, after
this record (12.6). Review round 1
(`.collab/reviews/2026-10-25-wp2-p7-claude__claude-opus-5-5-r1.md`) corrected the map of the noise `.out`
and added limit 7; the corrections are in the append-only addendum
`00runs/femffusion/2026-10-25/f0-addendum-1/addendum.json` (sha256
`b775f51e63101c33941f8bcfcfea93fe01c9b4200c9dc6b70e09a578d6e803f3`), and
`record.json` is unchanged.

### 12.1 What FEMFFUSION is, and how it is used

FEMFFUSION is a finite-element (deal.II, PETSc, SLEPc) multigroup
diffusion and SPN code with static, time-domain, and frequency-domain
noise solvers (https://github.com/Zonni/FEMFFUSION, default branch
`main`; pin `1611f90fb14f0f1c0119f327234bfefba015e806`, the head on
2026-10-25). Reference: Y. Fontenla, A. Vidal-Ferrandiz, A. Carreno,
D. Ginestar, G. Verdu, Ann. Nucl. Energy 196 (2024) 110239 (the
citation the README requests, lines 54-71 of FEMFFUSION's own README
at the pin). Results that use it cite that paper.

It is a separate program run as a process, by the full path of its
executable in its own clone (`~/git/FEMFFUSION`, outside this
repository). Nothing of it, whether code, inputs, or outputs, enters
the repository; its outputs go under `00runs/` only. The clone has its
push URL disabled and no local tags.

### 12.2 License record

1. The README states GNU GPL version 3: the badge (line 1 of
   FEMFFUSION's own README at the pin), the
   feature list (`:16`) and the License section (`:192-196`).
2. At the pin the root holds no LICENSE file (the root tree is listed in
   the record, `F0.4_license.root_tree_at_pin`), and the GitHub
   `license` field is null (queried 2026-10-25).
3. FEMFFUSION's own sources carry no per-file notice. `src/rom/ihs.cc`
   (`:23-33`) holds third-party functions marked "distributed under the
   GNU LGPL license"; it is the only per-file notice.
4. Whether GPL-3 (stated, with no license text) can sit beside
   msrnoise's MPL-2.0 is not needed while the program is run as a
   process and none of it is vendored. The authors would be asked for a
   LICENSE file only if a patch to FEMFFUSION were ever needed (card
   OQ-5).

### 12.3 Build and tests

| Item | Record |
| --- | --- |
| host | owl, Ubuntu 24.04.5 LTS, kernel 6.8.0-146-generic |
| source | clone at the pin, detached head, in-clone build |
| libraries (apt) | deal.II 9.5.1-2build3, PETSc 3.19.6+dfsg1-2.2ubuntu2, SLEPc 3.19.2+dfsg1-2.1build2 |
| MPI, BLAS | Open MPI 4.1.6-7ubuntu2, OpenBLAS 0.3.26+ds-1ubuntu0.1 |
| toolchain | g++ 13.3.0, CMake 3.28.3, GNU Make 4.3 |
| build type | Release (`make release`; `cmake .` first reports Debug, forced by deal.II's autopilot) |
| MATIO | absent (no `.mat` output) |
| wall time | `cmake .` 2 s, `make release` 1 s, `make -j6` 300 s |
| executable | `femffusion.exe`, 388818072 bytes, sha256 `dbbb58ff...e093` (full value in the record) |

To rebuild, install the packages `libdeal.ii-dev petsc-dev slepc-dev`
(the record lists Open MPI and OpenBLAS among the installed
packages), clone the pin, and run in the clone
`cmake .`, `make release`, and `make -j6`. The build writes into the
clone. The executable embeds the clone path, so a rebuild at another
path gives a different sha256 for the same source. One compiler
warning is recorded (`-Warray-bounds`, `src/io/prob_geom.cc:400`, dim = 1).

Tests. `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 ./femffusion.exe -t`
exits 0 in 63 s with 99 passed lines (Static 53, Output 7, Noise 10,
Trans 28, and one Unit line; the record's split omits the Unit line,
review REV-4a0143c-03), 4 ROM lines, the all-passed line, and no failure
line
(`logs/test.log`). A Debug build exits 0 without running the suite
(`src/test.cc:32-36`), so a pass needs the Release build.

Shipped 1-D example (`run_examples.sh:4-10`; the 2-cm homogeneous slab
of `examples/1D/1D_hom.xsec`: sigma_tr 1, sigma_a 0.1, nuSigma_f 0.25;
`examples/1D/1D_hom.xsec:5-9`), three runs of 0.8 s each:

| Faces | k (first eigenvalue) | List printed (4 values) |
| --- | --- | --- |
| vacuum | 0.587489 | 0.587489, 0.1491351, 0.05837965, 0.0296016 |
| zero current | 2.5 | 2.5, 0.2710124, 0.07374918, 0.03332354 |
| zero flux | 0.2710118 | 0.2710118, 0.07373941, 0.03327777, 0.01861042 |

The k of record is the zero-flux run, 0.2710118, because zero-flux faces
are the faces P8 names for the comparable model (but see 12.5, item 1).
The record's closed-form comparison (not a pass criterion):
k = nuSigma_f/(Sigma_a + D (pi/L)^2) with D = 1/3 cm and L = 2 cm gives
0.2710123950 for the zero-flux slab, so the run differs by
-2.2e-6 relative (4 cubic cells, `N_Refinements 2`); the zero-current
exact value is 2.5. The built-in test values of the same slab are 0.271012
and 0.587489 (`src/test.cc:72-76`).

### 12.4 Model map

All `file:line` refer to the pin. The last column compares with
msrnoise.

| Item | FEMFFUSION | msrnoise |
| --- | --- | --- |
| Frequency unit | One `Frequency` f > 0 per run, in Hz (DYN file `src/noise/noise_diffusion.cc:116-123`, declared `src/femffusion.cc:316-325`; command line `-frequency` overrides when > 1e-10, `noise_diffusion.cc:209-212`); omega = 2 pi f (`src/matrix_operators/matrix_operators_noise_diff.cc:164` and `:1006`); the time unit is the velocities' (cm/s gives s) | one-sided per Hz stored with `omega_rad_s = 2 pi f_hz`; the solvers take omega in rad/s; FEMFFUSION has no f = 0 solve |
| Harmonic sign | exp(+i omega t): the diagonal of A is `+i omega/v_g + Sigma_r,g` (`matrix_operators_noise_diff.cc:171-174`) and the precursor kernel is lambda/(lambda + i omega) (`:53-62`) | the same, exp(+i omega t) |
| Noise operator | A dphi = B phi_crit; A_gh = (-div D_g grad + i omega/v_g + Sigma_r,g) delta_gh - Sigma_s,h->g (h != g) - P_g nuSigma_f,h/k (`:156-184`; the stiffness term `cell_grad`, `:480-500` and `:560`), with P_g = (1 - beta_T,m) chi_p,m,g + sum_i lambda_i beta_i chi_d,i,g/(lambda_i + i omega) per material m (`:53-62`); continuous Galerkin elements, real 2G x 2G block system, FGMRES (`src/noise/complex_solver.cc:393-396`); serial only (`noise_diffusion.cc:74-75`) | FV block with prompt-only fission (1 - beta_T) and the precursor coupling; the same P_g up to the group index of beta (next row) |
| Noise source | first-order cross-section noise: B_gh = -dSigma_r,g delta_gh + dSigma_s,h->g (h != g) + P_g d(nuSigma_f),h/k (`matrix_operators_noise_diff.cc:995-1026`), assembled from mass terms only, so no delta D (`matrix_operators_noise_diff.cc:1065-1092`); the `sigma_f` entry of the dXS input is d(nuSigma_f) (`src/noise/complex_perturbation.cc:182-193`); dSigma_r = dSigma_t - dSigma_s,gg (XSEC, `:488-550`; XS2G `:426-429`); complex absolute amplitudes in 1/cm per material and group, Cell_Wise (XS2G also Borders and BordersHex), so a local source needs its own material (`:52-85`, `matrix_operators_noise_diff.cc:1078`); the right side is `B phi_crit` (`noise_diffusion.cc:266-281`) | absorption, fission, and external-source modes with relative amplitudes primary (`noise_sim`); a window is a set of cells, not a material; no delta D either in the shipped modes |
| Normalization | phi_crit is the static fundamental made critical (nuSigma_f and Sigma_f divided by k, `src/io/materials.cc:1005-1016`, `src/static_diffusion.cc:1391-1396`), scaled so the domain average of |sum_g Sigma_f,g phi_g| (Sigma_f after /k) is 1 (`static_diffusion.cc:1052-1080`, applied `:1188-1190`), the first assembly with |power| > 1e-4 positive (`:1092-1112`); delta_phi is linear in the dXS amplitudes and carries that scale; the noise `.out` is the integral over the last active cell of each assembly divided by the assembly volume (`noise_diffusion.cc:395-425`), an assembly average only with one active cell per assembly (limit 7) | production normalization sum_g int nu_sigma_f,g phi_g = 1 for the static state; kernels are per unit amplitude. One real factor from the static fluxes maps the two (P8) |
| Boundary codes | per face (LEFT RIGHT TOP BOTTOM FRONT BACK): 0 zero flux (static: Dirichlet phi = 0, `static_diffusion.cc:678-686`), 1 zero current (natural), 2 Marshak vacuum (boundary term phi/2, `src/matrix_operators/matrix_operators_petsc.cc:380-386`), >= 3 albedo with `Albedo_Factors[(code - 3) G + g]`; the same boundary term for codes >= 2 in the noise operator (`matrix_operators_noise_diff.cc:522-545`); code 1 adds nothing | `reflecting`, `zero_flux` (half-cell current), `vacuum` (g = 1/0.7105, a toy value, not Marshak), `robin`; see 12.5, item 1 |
| Precursor model | per material m and family i: beta_i,m (no fissioning-group index, `src/io/materials.cc:2204`), lambda_i,m, chi_d,i,m,g, chi_p,m,g, v_m,g reach the noise operator (`matrix_operators_noise_diff.cc:43-65`); three routes, below | beta_ih per fissioning group h (`flowing._neutron_block`); P8 makes beta group-independent per family so that both solve the same model |
| Time-dependent cross-section input | `Transient = true` runs the time-domain solver, not the noise solve: Type_Perturbation (Single_Material, Flux_Distributed, Out_Of_Phase, Mechanical_Vibration, Read_XS_File, Read_XML_File, ...; `src/time_computation.cc:321-366`), Perturbation_Function (Sinus, Constant, Ramp, ...), `XS_Name` sigma_a (Sigma_r) or sigma_f (nuSigma_f, nu fixed; `src/io/materials.cc:1023-1048`) or all, 1-based `Material_Changing` and `Group_Changing` (0 = all groups; `src/io/perturbation.cc:39-52`), `Frequency` in Hz, `Time_Delta`, `Time_End` (`src/femffusion.cc:189-206`) | no time-domain solver (card OQ-11); the harmonic kernel is the linear response |
| Output fields | static `.out`: eigenvalues, Neutron Power, `Group g flux` per assembly (`static_diffusion.cc:1155-1175`); noise `.out`: `Flux Noise Group g`, complex, per assembly (the last active cell's integral over the assembly volume, so an average only at `N_Refinements` 0; limit 7), format `+r.rrrrrre+XX+i.iiiiiie+XXj` with 7 significant digits (`noise_diffusion.cc:427-437`, `src/io/printing.cc:113-132`); VTK with `Output_Flag`: Static_Flux_g, Noise_g_Magnitude, RelNoise_g [%], Noise_g_Phase [deg] at nodes, written under the static VTK's file name (`noise_diffusion.cc:557, 582-594`; `static_diffusion.cc:1203`); `.mat` only with MATIO; detector output disabled (`noise_diffusion.cc:163-164`); time domain: `.time` power per assembly per printed step (`time_computation.cc:1446-1460`) | complex `K[omega, detector, mode]`, full precision, per-cell fields in `noise_field` |

Precursor routes (`src/io/materials.cc`, `src/io/input_mat.cc`):

1. XML material file (tags `Beta`, `Lambda`, `ChiD`, `Velocities` per material,
   `input_mat.cc:134-164`; the parser reads `Velocities` (`:158`), not
   `Velocity`, which the shipped `examples/2D_C5G7-TD/input.mat.xml`
   writes and which is never read, so an adapter modeled on that example
   leaves v = 0; stored `materials.cc:2512-2565`), with an
   optional `PREC_Filename` file (per material and family, `:2084-2385`);
   the route does not depend on `Transient` (`:77-82`). Full per-material
   data. When `ChiD` is absent, chi_d = chi (`input_mat.cc:474-484`),
   but see 12.5, item 2.
2. XSEC inline `Precursors`, `Velocity`, and `Decay_Spectrum`
   (`:1924-2020`): one beta_i, lambda_i, chi_d, and v set for every
   material; chi_p,m = (chi_m - sum_i beta_i chi_d,i)/(1 - beta_T) per
   material (`:2038-2071`). A sibling `.prec` file is read only in
   a transient run without inline `Velocity` (`:2073-2077`, condition at
   `:2076`).
3. No precursor data: one family from the DYN `Beta_eff` and `Lambda_eff`,
   both spectra in group 1, the XS chi ignored (`noise_diffusion.cc:
   126-150`, `materials.cc:326-353`).

The static eigenproblem always uses the total chi_m
(`matrix_operators_petsc.cc:1082`); chi_p is derived. The stop condition
of the card (a noise mode that cannot carry delayed precursors with
per-material spectra) did not occur: routes 1 and 2 carry per-material
data into the noise operator, with the limit of 12.5, item 2.

### 12.5 Findings: limits for later results

1. **Zero-flux faces are not applied in the noise solve.** The
   frequency-domain diffusion noise solve does not apply the zero-flux
   condition (code 0). `NoiseDiffusion` assembles A and B with its own
   `AffineConstraints` object, which nothing fills
   (`include/noise/noise_diffusion.h:121-124`;
   `src/noise/noise_diffusion.cc:68` and `:269`; the SPN noise solver
   `NoiseSPN`, `Transport_Appr = SPN`, has the same pattern,
   `src/noise/noise_spn.cc:69` and `:259`, with its static
   applying phi = 0 at `static_spn.cc:575`; the Full_SPN static applies
   no zero-boundary constraint, so code 0 is natural in both of its
   solves). The static
   problem applies phi = 0 (`src/static_diffusion.cc:678-686`) and the
   time-domain solver uses the static constraints
   (`src/time_computation.cc:92`). For delta phi a code-0 face is
   therefore a zero-current (natural) face, while the critical flux phi
   vanishes there. Probe (reading fixed before the run; the shipped 1-D
   2-group noise test, `test/1D_noise_SPN/1D_noise_diffusion.prm`, with
   faces 0 0, 300 cm, `probe_bc0/probe_result.json`): |delta phi| at
   x = 0 and 300 cm is 0.852 and 0.689 of its maximum in group 1
   (0.848 and 0.685 in group 2), while the static flux there is
   -3.8e-11 and -1.7e-10 against a maximum of 56.27. The control, faces
   1 1, gives 0.496 and 0.244 in group 1. The probe confirms the reading
   and is not a pass criterion. Consequence: the zero-flux faces fixed
   for P8's comparable model are not what FEMFFUSION's noise solve
   applies. The owner decided on 2026-10-25, after this
   record and before any P8 result: reflecting (zero-current) faces in
   both codes for P8's comparable model (original: zero-flux faces,
   fixed in P8's model text), with this finding kept as FEMFFUSION's
   limit (card TASK-20261015-01, P8 addendum 2026-10-25). Declined: vacuum
   (Marshak) faces on both codes, and a local FEMFFUSION patch.
2. **The XML route without an explicit `ChiD` drops fission from the
   noise operator.** chi_p, and chi_d, are stored only when `ChiD` is
   given (`materials.cc:2520-2524` and `:2552-2562`); otherwise both
   spectra stay 0, and the one-sided spectrum identity check
   (`:2567-2576`, no absolute value) passes. This is from reading the
   code; it was not probed. It needs `nprecursors > 0`
   (`input_mat.cc:39`); with 0 the noise solve takes route 3
   (`set_default_spectra`). The owner's route (12.6) requires an explicit
   `ChiD`, and the adapter refuses an all-zero one.
3. **`KSP_Noise_Tolerance` is absolute.** The solve sets relative
   tolerance 0 and the absolute tolerance to the entry
   (`complex_solver.cc:393-396`), so the accuracy of delta phi depends on
   the source scale; the help text says relative (`src/femffusion.cc:
   185-186`, default 1e-8). Non-convergence aborts
   (`complex_solver.cc:505-507`).
4. **Help texts that disagree with the code.** (a) `Boundary_Conditions`
   is documented as 0 zero flow, 1 symmetry, 2 albedo, 3 vacuum
   (`femffusion.cc:91-95`); the code (and the example comment,
   `examples/1D/1D_hom_vacuum.prm:23-25`) has 0 zero flux, 1 zero
   current, 2 vacuum, >= 3 albedo. (b) The time-domain `Amplitude` is
   documented in percent (`femffusion.cc:210-211`) and applied as an
   absolute amount (`perturbation.cc:783-815`).
5. **Time-domain phase rule.** The Sinus perturbation is
   X(t) = X0 + Amplitude sin(2 pi f t + pi nm), nm the position in
   `Material_Changing` (`perturbation.cc:793-794`): a single material
   has phase 0, and each further listed material is shifted by pi.
6. **The 1-D one-group diffusion noise test is disabled upstream**
   (`src/test.cc:361-363`, commented "Not converged"). The ten noise
   tests that pass (12.3) compare the l2 norm of the whole delta phi
   vector against a stored value (`:1115-1149`), not a field.

7. **The noise `.out` is not an assembly average under refinement**
   (review REV-4a0143c-01, post-record; corrects the first map).
   `noise_diffusion.cc:395-399` zeroes the per-cell integral,
   `:417-418` assigns it for every active cell (each refined child
   overwrites the one before, all sharing the assembly's user index,
   `static_diffusion.cc:485`), and `:420-425` divides by the assembly
   volume. The printed value is therefore the last child cell's integral
   over the assembly volume: with `N_Refinements` 1 it is 0.4929-0.5058
   of the `N_Refinements` 0 value in group 1 (0.4917-0.5067 in group 2),
   with 2 it is 0.2447-0.2544 (the addendum's probe, `probe_ref/`,
   faces 1 1; not the record). The review of round 1 (see the status
   paragraph) adds, from its own probe: faces 0 0 at refinement 1 give
   0.4975-0.5012; the VTK nodal field agrees between the meshes to 2.0e-4
   and 2.4e-4, and the static `.out` changes by at most 2.8e-7, so both
   are correct. The static
   outputs, the SPN noise, and the time domain accumulate (`+=`); the
   noise tests compare the l2 norm of the whole vector
   (`src/test.cc:1149`), so the suite cannot see this. P8 reads the
   `.out` only at `N_Refinements` 0, carrying refinement by `FE_Degree`
   and `Mesh_Size`, or integrates the VTK field. Addendum:
   `00runs/femffusion/2026-10-25/f0-addendum-1/addendum.json` (sha256
   `b775f51e...03f3`; full value in the status paragraph).

Further limits read from the code: noise geometries are structured grids
only (`noise_diffusion.cc:99-101`); a detector window must coincide with
input cells; the `.out` carries 7 significant digits.

### 12.6 Decisions after this record

The owner decided on 2026-10-25, before any P8 result (card
TASK-20261015-01, execution record and P8 addendum):

1. Faces: reflecting in both codes (12.5, item 1; original wording:
   zero-flux faces).
2. Precursor route: the XML material file with an explicit `ChiD` (12.4),
   the global precursor set repeated per material; the P8 adapter refuses
   an all-zero `ChiD`. Declined: the inline XSEC route (one shared v).

P8 (`tools/femffusion_surrogate.py`) is not started by this section.
Nothing here is a comparison of FEMFFUSION with msrnoise; no msrnoise
number was computed in P7.

P8 ran after this record; sections 12.7 to 12.14 hold its comparison.

### 12.7 P8: the cross-check of the surrogate against FEMFFUSION (F1)

Status: P8 of card TASK-20261015-01, branch `wp2-p8` (from the head of
`wp2-p7`), tool commits `9aa38ab`, `802484e`, `7a1e966`, and `e83e9d8`
(`tools/femffusion_surrogate.py`, sha256
`e05486b297cc7ad77603828ad15e1971b48c750c35d3ddd0c1c5eef19efc9388` at
the head of the branch when this text was written; the stages of
the record were written by seven versions of
the tool, one of them committed, see 12.8). Record:
`00runs/femffusion/2026-10-25/p8-f1/` (owl; one
directory per stage, each with a `STAGE_MANIFEST.json` written last; the
record manifests `manifest.json`, `manifest-2.json`, and `manifest-3.json`
are one per round, the last one
`fefa4ad6a524a61071d3ed193fa3269eeb5b6a3e19ff8237ad0ebb219e768073`, 2223
files). Every number in 12.7 to 12.13 is read from that record, except
those marked as computed here or as scratch (not of record). FEMFFUSION
ran at the pin of 12.1 (clean clone, executable sha256
`dbbb58ff1752640c1997559739e342cf2048db27e573c1d670030805dae9e093`), one
thread (six thread variables set to 1), at nice 10.

The comparison is solver against solver on identical data: it verifies
the surrogate's solve, not its physics, and static agreement is not
dynamic agreement. F1.4 does not involve msrnoise: it compares FEMFFUSION's
time-domain solver with its own frequency-domain solver.

The comparable model, as amended by the P8 addendum of 2026-10-25 (the
original text of the card stands as written; the addendum holds where they
differ):

1. The CASMO-2 `z` record set as a variant with the delayed fractions
   made group-independent per family (the value differs from the
   record set's per-fissioning-group beta). With `phi0` the reflecting-face
   FV lambda-mode at m = 8 and `w_h = sum_cells nu_sigma_f,h phi0_h dz`,
   `beta_i = sum_h beta_ih w_h / sum_h w_h`, one pass (C1). The record
   gives beta_T = 6.46337e-3 (`variant/variant.json`; it agrees with the
   scratch expectation written before the run, not a criterion).
   Approximation (10) is added
   to the D13 list: "delayed fractions group-independent per family
   (P8 variant, FEMFFUSION has no fissioning-group index)".
2. Reflecting (zero-current) faces in both codes (FEMFFUSION
   `Boundary_Conditions = 1 1`, msrnoise `left = right = 'reflecting'`).
   Original: zero-flux faces. The owner decided on 2026-10-25, before any
   result, because FEMFFUSION's noise solve does not apply zero-flux faces
   (12.5, item 1). Declined: vacuum or Marshak faces on both codes, and
   a local patch of FEMFFUSION.
3. FEMFFUSION reads the XML material route with an explicit `ChiD` and
   the one global precursor set repeated in every material (12.4, route
   1); the tool refuses a `Chi` or `ChiD` that is not C rows (G rows
   for `Chi`) of finite, nonnegative values each summing to 1 within
   1e-12, an all-zero row included (owner, 2026-10-25; the form, card
   OQ-50). Declined: the inline XSEC route, whose single `v` serves all
   materials.
4. The D5 slab of 61 slices (122 cm, z from -60 to 62 cm). msrnoise: FV
   at u = 1e-8 cm/s, open inlet, m = 8 (488 cells), `lambda_mode` and
   `noise_kernel` (forward route), one flux detector per cell and group.
   FEMFFUSION: one material per region, a `Composition` map from input
   cells to regions, `N_Refinements 0` always (12.5, item 7), and the
   ladder (input cells per slice, `FE_Degree`) of (8, 1), (8, 2),
   (8, 3), and (16, 3). Each code is made critical by its own k.
5. Normalization: both static states at unit production of their own
   critical system; FEMFFUSION's by one real factor c (0.008196719 at
   (16, 3)) from its static fluxes, which also multiplies its delta phi.
   c is never fitted to delta phi.

### 12.8 The tool and the stages

`tools/femffusion_surrogate.py` writes FEMFFUSION's input files, runs its
executable by the full path, and parses the printed outputs. It is
standalone: the package never imports it, and nothing of FEMFFUSION is
imported or copied. `--help` of the committed tool, verbatim:

```text
usage: femffusion_surrogate [-h] --record RECORD [--surrogate SURROGATE]
                            [--exe EXE] [--clone CLONE] [--marker MARKER]
                            [--name NAME] [--text-file TEXT_FILE]
                            {control,control-c,cost,f1.0,f13r,f14,f14-small,f140,f140o,f140r,finish,noise,noise-ml,note,static,variant}

FEMFFUSION F1 cross-check of the TRIGA diffusion surrogate (card
TASK-20261015-01 P8 and its 2026-10-25 addendum). Stages write
<record>/<stage>/ once (append-only). Exit 0 pass, 1 a criterion fails (record
written), 2 invalid input / refusal / pin or another error, 3 stop for the
owner (a FEMFFUSION run exiting non-zero included).
```

The stages, in the order of the record:

| Stage | What it does | Verdict in the record |
| --- | --- | --- |
| `variant` | C1: the collapsed beta, the variant set written and read back | recorded |
| `f1.0` | route checks on a uniform 5 cm slab (12.9) | pass |
| `static` | F1.1 and F1.2 on the ladder | pass |
| `noise` | F1.3 with the default noise preconditioner; stopped at (16, 3) (12.10) | no stage manifest (ended early) |
| `control`, `control-c` | the preconditioner control, first form and criterion-implied form (12.10) | stop; pass |
| `noise-ml` | F1.3 and the convention test of record, multilevel preconditioner at (16, 3) | pass |
| `f13r` | F1.3r, the reported FV-against-exact check | reported |
| `f140`, `f140r`, `f140o` | F1.4.0 as preregistered, its exact-digit recomputation, and under the owner's decisions (12.11) | fail; reported; pass |
| `cost` | per-step time and the projected F1.4 time | within (2.03 h projected, against 4 h) |
| `f14`, `f14-small` | F1.4 on the first ladder and on the owner's smaller ladder (12.12) | fail; pass |
| `note`, `finish` | a note into the record; the record manifest | |

Tool version per stage (the `tool.sha256` of each stage file). The
record's stage files carry seven hashes, of which one is a committed
version:

| Tool sha256 (first 8) | Stages |
| --- | --- |
| `1ff05ff5` | `variant`, `f1.0`, `static`, `f13r`, `f140` |
| `028b64d3` | `f140r` |
| `4a021562` | `cost` |
| `15a3c117` | `note-stop` |
| `e55471ed` | `control` |
| `df28d20e` | `f140o`, `f14`, `note-stop-f14`, `note-stop-s1-control` |
| `435eb715` (the `7a1e966` tool, the version of record of the last three stages) | `control-c`, `noise-ml`, `f14-small` |

The verdict-bearing `f140o` and the stage `cost` therefore come from
uncommitted versions. The reruns of the review with the committed tool
(review `.collab/reviews/2026-10-25-wp2-p8-claude__claude-opus-5-5-r1.md`)
reproduce `variant` (the variant sha256 equal), `f1.0`, `static`, `f13r`,
and `f140o` number for number, and `f140` up to its route units in exact
decimal digits (1.0 and 3.0 against the record's binary 1.0000000008 and
3.0000024, the verdict unchanged, as `f140r` already records). `cost` is a
timing and was not rerun. The first-ladder `f14` was not rerun, but a fit
of its 12 `.nos` files in the review gives its gains and verdicts, and the
`f14-small` points rerun there are byte-identical.

Since `e83e9d8` each stage file records the tool's sha256 at the start of
the stage (`tool.sha256`), its sha256 at the close (`tool.sha256_at_close`),
and whether the two differ (`tool.changed_during_stage`); the record
manifest records `tool_sha256`, `tool_sha256_at_close`, and
`tool_changed_during_stage` the same way. The stages of record were written
before that change and carry the closing hash in `tool.sha256`. The
sha256 of the tool at the head of the branch is the one in 12.7; it
differs from `435eb715`, which is the `7a1e966` tool, because `e83e9d8`
changed the file.

A stage writes its directory once, with `<stage>.json`, an `.npz` where
arrays exist, and `STAGE_MANIFEST.json` last. A FEMFFUSION run that exits
non-zero closes its stage with verdict `stop` and exit 3. Usage, one stage
at a time (`--record` is a fresh directory, shared by the stages of one
record; a stage directory is written once):

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python \
    tools/femffusion_surrogate.py variant --record <fresh> \
    --surrogate <CASMO-2 z record set>
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python \
    tools/femffusion_surrogate.py f1.0 --record <same directory>
```

The later stages refuse to run unless the stages they depend on passed
(for instance `static` needs `f1.0`, `f14` needs `f140o` and `cost`).

The `.time`, `.nos`, and `.out` parsers refuse a short input rather than
read it. A `.time` step
whose header, label line, or power line ends the file, a `.time` power
line or `.nos` data line shorter than a requested cell index, a `.nos`
data line that ends the file, and an `.out` block (`The Eigenvalues
are:`, `Neutron Power`, `Group g flux`, `Flux Noise Group g`) whose
payload line is missing all raise `ValueError`, which `main` maps to
exit 2 with `error: <type>: ...`. The `note` stage refuses a body that
is not a JSON object the same way. `f13r` refuses a variant set with no
fueled region, or whose first fueled region is below index 5 (the
`r_f - 5` plane edge would wrap), with exit 2.

The executable and clone are `--exe` and `--clone` (default
`~/git/FEMFFUSION`); the tool refuses any executable whose sha256 is not
the pinned one (a rebuild at another path has another sha256, 12.3) and
any clone that is not clean at the pin. `--marker` names a file written
during the timed time-domain runs, so that other work on the host can
avoid them.

### 12.9 Results: F1.0 to F1.3r

Settings of FEMFFUSION: `EPS_Tolerance` 1e-10 and `KSP_Tolerance` 1e-12
for the static solve; `KSP_Noise_Tolerance` 1e-11 times the right side's
l2 norm, which a first run at the default tolerance prints; a rerun at
1e-13 times the norm agrees to the printed digits (at most one unit in
the last digit, 12.10 and the F1.3 row). Omega_G is nine frequencies from
10 to 1000 rad/s, four per decade.

| Item | Bound | Measured | Record |
| --- | --- | --- | --- |
| F1.0 (a) static, uniform slab | abs(1/k_FF - 1/k_FV) <= 2e-6 | 3.01e-7 | `f1.0/f1.0.json` |
| F1.0 (a) noise, uniform group-2 mode, 10 and 100 rad/s | e <= 2e-6 per group | at most 2.56e-7 | same |
| F1.0 (b) XML and dXS re-parse (`xml.etree`) | bitwise, tag set, `nprecursors`, `Composition` | all five runs, no problems; a re-parse mismatch aborts the stage (exit 2) before this record | same |
| F1.0 (c) refusals | hold | 7 of 7, and the rewritten file with `ChiD` removed is refused | same |
| F1.1 static, (16, 3) | abs(1/k_FF - 1/k_FV,inf) <= 2e-5 | 2.76e-7 | `static/static.json` |
| F1.2 static shape, (16, 3), m = 8 cells | e <= 1e-3 per group | 5.51e-5 and 1.71e-4 | same |
| F1.3, (16, 3) multilevel | e <= 5e-3 per group on Omega_G | 4.66e-4 (layer 9, group 2, 1000 rad/s); layer 6 3.00e-4; slab 1.74e-4 | `noise-ml/noise-ml.json` |
| F1.3 convention, 10 rad/s | exactly one of two readings within 0.05 rad | directly: 5.73e-7 rad; conjugated: 0.459 rad | same |
| F1.3 (8, 3) against (16, 3) | read "converged" below 5e-4 | at most 4.84e-7 | same |
| F1.3r (reported, no bound) | none | 3.65e-3 | `f13r/f13r.json` |

Reading of the rows:

1. F1.0 (a): the uniform test slab is the 5 cm slab of region 30's variant
   data on 20 cells of 0.25 cm, whose fundamental is flat, so both codes
   are exact up to the printed digits. FEMFFUSION prints k and the noise
   fields with 7 significant digits, so 2e-6 is about four times the
   rounding.
2. The F1.0 reported items. (d) `N_Refinements 1` against 0 on (a): the
   noise `.out` is 0.4999999 to 0.5000000 of the unrefined value per
   cell (expected 0.5, 12.5 item 7), the static flux unchanged. (e) `ChiD`
   omitted (12.5, item 2): the noise field falls to 2.4e-5 to 4.4e-5
   (group 1) and 7.0e-3 to 1.3e-2 (group 2) of its value with `ChiD`,
   a factor of 23000 to 42000 and of 77 to 143, so fission
   leaves the noise operator as read from the code.
3. F1.1: the printed k is 1.022185 at (8, 2), (8, 3), and (16, 3), against
   msrnoise's Richardson limit `(1/k)_inf` of `static_comparison`
   at m = 4 and 8 (k_inf = 1.0221853); the difference 2.76e-7 is the 7-digit
   print of k, and the same at the three settings. At (8, 1) it is
   5.06e-6. F1.1 cannot resolve below that print. The rule of C2
   extrapolates 1/k, which gives k_inf = 1.02218528812 (the record); an
   extrapolation of k itself, as a scratch value
   1.0221852877 had it, gives 1.02218528766, 4.6e-10 apart, far below the
   print.
4. F1.2: the shape error is against msrnoise's m = 8 state, so it
   includes the FV discretization error at m = 8. The (8, 3) to (16, 3)
   change is 4.08e-7 and 5.13e-8 per group, and the change of 1/k is
   0 at the printed digits.
5. F1.3: the worst frequency of every window is 1000 rad/s (the slab at
   562 rad/s at (8, 2) and (8, 3)), group 2. FEMFFUSION changes by 4.8e-7
   between (8, 3) and (16, 3), so the 4.7e-4 is not its discretization
   error. msrnoise's FV error at m = 8 is the candidate; this record does
   not separate it. F1.3r is a different quantity (point-source
   responses), not a decomposition of F1.3.
6. The convention test follows the prediction recorded before the run from
   the P7 map (`sign.A_diag`, `sign.prec`): exp(+i omega t), "directly".
7. F1.3r repeats the K1 procedure of 11.4 (five one-cell box sources at
   u = 1e-2 and `R = 2 G(1e-2) - G(2e-2)`, Omega_G) on the reflecting
   variant at m = 8 against `point_source_response`: route (a) 3.65e-3,
   route (b) 3.65e-3, worst at 10 rad/s for the source in group
   index 1 at z = -49 cm (the reflector), read in group index 0. It shows
   how large the FV's own error is against an exact response; it has no
   bound and does not enter F1.3.

### 12.10 The default noise preconditioner and the control (post-results)

The first F1.3 run stopped at the finest setting. The original value of
the setting was C5's: FEMFFUSION's default `PC_Noise` (`gauss_seidel`,
FGMRES restart 30) for every noise run. The record:

1. On the slab mode at 10 rad/s, 976 input cells, `FE_Degree` 3, the
   default solve at the default absolute tolerance 1e-8 (right side norm
   124.728) needed 70410 FGMRES iterations, 1273.45 s
   (`noise/runs/m16_p3/slab/pre`). Projected, F1.3 at that setting needed
   about 19 h or more, and FEMFFUSION aborts a solve at 1e5 iterations
   (`complex_solver.cc:59`, `:395`, `:505-507`). The 90 runs at (8, x)
   were done and not analyzed (`note-stop/note-stop.json`).
2. At (8, 3) the default solve took 149 to 352 iterations (about 1 to 4 s),
   and `PC_Noise multilevel` took 23 to 27 iterations (3.4 to 4.1 s).
   At (16, 3) with multilevel the 27 solves took 50 to 60 iterations,
   12.4 to 15.3 s each (`noise-ml/noise-ml.json`).
3. Scratch probes of the same input, not of record: the default at
   restart 200 converged in 1136 iterations (22.9 s); multilevel in 58
   iterations (16.0 s).

The owner decided on 2026-10-25, before any F1.3 analysis: F1.3 and the
convention test run with `PC_Noise multilevel`, all tolerances and
settings otherwise unchanged. Declined: `-ksp_gmres_restart 200`,
judging F1.3 at (8, 3), and about a day of compute. The decision carries
a control: at (8, 3) the multilevel and default preconditioners must agree
within the tolerance-implied bound before any (16, 3) result is used.
The (8, 1), (8, 2), and (8, 3) noise runs of F1.3 keep the default
preconditioner (reused byte for byte); only (16, 3) uses multilevel.

The control as fixed before its run (stage `control`): per mode, omega,
and group, the multilevel and default fields differ by at most the sum of
each preconditioner's distance to its own solve at 1e-13 times the norm,
plus the printed rounding (square root of 2 units of the last digit).
It stopped: the default solve at 1e-13 times the norm did not converge at
the slab mode and 17.78 rad/s (FEMFFUSION's abort at 1e5 iterations after
918.6 s; the two lower frequencies needed 36809 and 24119 iterations).
No comparison had been written or seen.

The owner then decided, after that result: the criterion-implied bound
(stage `control-c`). The multilevel and default fields of F1.3 at (8, 3),
both after the factor c, agree within 5e-4 (a tenth of F1.3's 5e-3) for
every window, frequency, and group. Original value kept as recorded: the
bound of the stopped control. Declined: a looser default reference, the
bound only where the default reference converges, and no control. Result:
e = 2.89e-8 at most (layer 9, 1000 rad/s, group 2), against 5e-4,
over the 27 window and frequency cases, both groups; the 27 default runs
are the ones of record. Pass. The F1.3 row of 12.9 follows.

The rerun at 1e-13 times the norm of the F1.3 runs differs from the
1e-11 runs by at most 1 unit in the last printed digit
(`rerun_1e13_units_max` of `noise-ml/noise-ml.json`).

### 12.11 F1.4.0: the time route, and the `.nos` decision (post-results)

F1.4.0 as preregistered (the addendum): on the uniform slab at 10 rad/s,
A = 1e-2, dt = T/1024, two periods, the built-in `Single_Material` `Sinus`
and a `Read_XS_File` two-group table with the same forcing agree to the
printed digits at every step (at most one unit in the last digit of each
`.time` value, 6 significant digits, and of the total power, 10 digits),
and R(0) equals the static run's power to the same digits.

Result (`f140/f140.json`, recomputed in exact decimal arithmetic in
`f140r/f140r.json`):

1. The two routes agree: the `.nos` output by 0 units, the `.time` values
   by 1 unit in the 7th significant digit (0.1 unit at 6 digits), and the
   total power by 3 units in the 11th digit (0.3 unit at 10 digits). The
   2049 printed steps equal the replicated clock, and the static k is
   bitwise equal.
2. The reading fixed before the run took the printed
   digits (7 and 11) as the unit; at that reading the total power fails
   (3 units). The addendum's counts (6 and 10) pass.
3. The R(0) check fails by its own reading: the per-cell `.time` power at
   step 0 is 2.0 times the static power in every cell, in both routes.

The cause is a FEMFFUSION property (12.13, item 8): the `.time` power per
assembly accumulates over the steps. The owner decided on 2026-10-25,
after these results (S2): F1.4 reads the layer-6 fission-rate change
from the `.nos` output, `Delta R_W = sum sigma_f nos dz` (the `.nos`
prints the change itself), with `Delta R(0) = 0` as the t = 0 check.
Original: the `.time` per-assembly power and R(0) equal to the static
power. Declined: decoding the cumulative `.time` (the resolution falls
with the step count), and stopping F1.4. The owner also decided that the
total power is judged at the card's 10 digits, which passes at 0.3 unit;
the strict reading stays recorded. Under these decisions F1.4.0 passes
(`f140o/f140o.json`): `.time` 0.1 unit at 6 digits, total power 0.3 unit
at 10 digits, `.nos` `Delta R(0)` = 0 in both routes.

Two judgment calls of the implementation, recorded before any F1.4 run
(`note-stop/note-stop.json`): `Time_End` is written as the periods times
T plus dt/4, because FEMFFUSION's accumulated clock skips the step at
exactly 20 T in 3 of 4 cases; and the `sigma_f` columns of the table
carry nu_sigma_f/k, with k read from a static file of the same model at
15 digits since the printed k has 7. FEMFFUSION does not divide the
`sigma_f` columns, while it divides the `nu_sigma_f` columns, which carry
nu_sigma_f undivided, by its own k (12.13, item 14).

### 12.12 F1.4: the first ladder, the failure, and the smaller ladder

F1.4 as preregistered (C9): `delta sigma_a = A sigma_a sin(omega t)` in
the three regions of layer 6, lowest group, omega 1 and 10 rad/s, A in
{1e-2, 5e-3, 2.5e-3}, dt = T/1024 and T/2048, 20 periods, the complex
gain `G_A` of the layer-6 fission rate by a least-squares fit over the
last 10 periods with a cubic trend, judged at dt/2. K_FF is FEMFFUSION's
frequency-domain response of the same rate (default preconditioner, (8, 3),
its own normalization, no factor c). The time step error is
`eps_dt = abs(G(dt) - G(dt/2))`. Criterion (a): abs(G at the smallest
amplitude - K_FF) <= max(3 eps_dt, 2e-3 abs(K_FF)). Criterion (b): with
N(A) = abs(G_A - G_{A/2}), if N at the largest amplitude is at least 10
times the largest eps_dt of the three amplitudes, then N(A)/N(A/2) is in
[1.6, 2.4] (the card calls it "second order in A", see the observation
below); otherwise "below resolution at A" is recorded, not a failure.

First ladder (stage `f14`, `f14/f14.json`, 12 runs, 6184 s):

| omega (rad/s) | abs(K_FF) | (a) abs(G - K_FF) against bound | (b) N(1e-2), N(5e-3), ratio |
| --- | --- | --- | --- |
| 1 | 833.8 | 27.63 against 1.668: fails | 694.2, 104.9, 6.62: outside [1.6, 2.4] |
| 10 | 716.9 | 5.636 against 1.434: fails | 92.19, 19.86, 4.64: outside [1.6, 2.4] |

Here (a) uses A = 2.5e-3 and (b) is resolved (N(1e-2) is at least 10
times eps_max). `Delta R_6(0)` was 0 in all 12 runs, and
eps_dt / abs(K_FF) is at most 2.0e-3 (1 rad/s, A = 1e-2) and 3.1e-4
(10 rad/s); at A = 2.5e-3, the amplitude of (a), it is 5.0e-4 and 2.2e-4, so
the time step is not the cause. The failure is a result of the
preregistered ladder and stays in the record.

Observation on the preregistered criterion (no verdict changes): the
band [1.6, 2.4] is the ratio of a quantity that grows like A (a halving
gives 2), and the card labels it "second order in A". For a sinusoidal
forcing of a response that is bilinear in reactivity and flux, the first
nonlinear correction to the fundamental-harmonic gain is O(A^2), so
N(A) = abs(G_A - G_{A/2}) is itself O(A^2) and N(A)/N(A/2) tends to 4, not
to a value in the band; the first ladder gave 6.62 and 4.64. The owner
declined restating (b) for an A^2 law (below). Read as written, (b) passes
only through the "below resolution" branch.

Hypothesis, post-results and not a criterion: the forcing is nonlinear
at every amplitude of that ladder. The layer-6 fission-rate swing
`A abs(G)/R_6` (`R_6` = 23.55 in FEMFFUSION's normalization) is 9.1 %,
20.5 %, and 70.5 % at 1 rad/s and 7.7 %, 15.8 %, and 35.4 % at 10 rad/s for
A = 2.5e-3, 5e-3, and 1e-2; abs(G - K_FF) grows like A^2.26 and A^2.64
(1 rad/s) and A^2.18 and A^2.21 (10 rad/s). A response bilinear in the
reactivity and the flux deviates at order A^2 in its fundamental harmonic,
so N(A) would scale like A^2 (a ratio near 4) and not like A.
The A^2 extrapolation `(4 G(2.5e-3) - G(5e-3))/3` is 1.4e-3 (10 rad/s)
and 8.8e-3 (1 rad/s) of abs(K_FF) from K_FF (`note-stop-f14`).

The owner decided on 2026-10-25, after the result, to keep criteria (a)
and (b) as written and to rerun at smaller amplitudes: A in {2.5e-4,
1.25e-4, 6.25e-5}. Original ladder: {1e-2, 5e-3, 2.5e-3}, kept as
recorded with its failing result. Declined: restating (b) for an A^2 law,
and recording F1.4 as failed. The mapping of the criteria onto the new
ladder was fixed before the run: (a) at the smallest amplitude, 6.25e-5,
with its own eps_dt; (b) with N(2.5e-4) against 10 eps_max. The
expectation, written before the run and not a criterion, was that (b)
would read "below resolution" at both frequencies.

Second ladder (stage `f14-small`, `f14-small/f14-small.json`, 12 runs, 5750
s, tool `435eb715`). K_FF is -799.329 + 237.324i at 1 rad/s and
-698.064 + 163.053i at 10 rad/s.

| omega (rad/s) | G at A = 2.5e-4, 1.25e-4, 6.25e-5 | (a) abs(G - K_FF) against bound | eps_dt (A = 2.5e-4) | (b) N(2.5e-4) against 10 eps_max |
| --- | --- | --- | --- | --- |
| 1 | -799.441 + 237.231i; -799.501 + 237.240i; -799.589 + 237.264i | 0.266 against 1.668: pass | 0.387 | 0.0600 against 3.87: below resolution |
| 10 | -697.900 + 162.980i; -697.899 + 162.974i; -697.910 + 162.975i | 0.172 against 1.434: pass | 0.154 | 0.00650 against 1.54: below resolution |

Reading of the rows:

1. The bound of (a) is 2e-3 abs(K_FF) at both frequencies (3 eps_dt is
   1.16 and 0.46); the measured differences are 3.2e-4 and 2.4e-4 of
   abs(K_FF).
2. Criterion (b) is not tested: N is below the time step error at the
   largest amplitude, so no amplitude dependence is resolved. Computed
   here from the record's G values (not of record), abs(G - K_FF) does
   not fall with A over the factor 4 (0.145, 0.191, and 0.266 at 1 rad/s;
   0.179, 0.183, and 0.172 at 10 rad/s for A = 2.5e-4, 1.25e-4, and
   6.25e-5) and is of the order of eps_dt. What remains is at the level of
   the time step and the fit, with no sign of the A^2 growth of the first
   ladder. F1.4 passes without exposing the nonlinearity that (b) asks
   about.
3. `Delta R_6(0)` is 0 in all 12 runs; the printed steps equal the clock
   in all of them (20481 and 40961 steps).

### 12.13 FEMFFUSION limits found by P8

These continue the list of 12.5 (the zero-flux noise defect, 12.5 item 1,
is why the faces are reflecting). Each is at the pin.

8. **The `.time` power per assembly accumulates.** `time_computation.cc`
   resizes the member `power_per_assembly` without resetting it (`:1392`),
   adds the step's power (`:1429`), and normalizes it in place (`:1440`),
   so the printed value is `v_n = (v_{n-1} + P_n)/P_tot,n` from an
   unprinted call before the loop, and `P_a/P_tot` holds for no printed
   step. At step 0 the printed layer-6 power is 1.99999985 times the
   static power in all 12 runs of the second ladder (the "FF5 = 2.0"
   of the addendum). The `.nos` output prints the change itself and is
   used instead (12.11).
9. **The real cell printer writes 0 below 1e-6 in absolute value**
   (`src/io/printing.cc:21-46`): static `.out` fluxes and power, and
   `.nos`. A field of small absolute scale loses its small values.
10. **The default noise preconditioner is slow at `FE_Degree` 3.**
    `gauss_seidel` with restart 30 needed 70410 iterations on 976 input
    cells (12.10), against 50 to 60 for `PC_Noise multilevel`; and the
    1e-13 reference solve did not converge at 17.78 rad/s on 488 cells.
11. **Seven and eleven printed digits.** `.out` k, fields, and `.time`
    print 7 significant digits (scientific precision 6), the total power
    11 (precision 10). A comparison to 1e-6 relative is at the print
    floor (12.9, F1.1).
12. **The accumulated clock.** The step at `Time_End` equal to a whole
    number of periods is skipped in 3 of 4 cases of F1.4 (12.11).

13. **An unforced time run leaves the static state when the delayed
    spectra differ from the prompt one.** With A = 0 (a table whose
    forcing is zero) on the 5 cm test slab at 10 rad/s, the total power at
    step 0 is 1 + 1.03e-4, 1.02e-5, and 7.5e-7 for dt = T/64, T/256, and
    T/1024, and then drifts (T/64 with the test module's synthetic spectra:
    1.0001026, 1.0001548, 1.0001816 at steps 0, 1, 2, upward). The sign
    depends on the spectra: with a prompt spectrum (0.95, 0.05) and `ChiD`
    rows from (0.80, 0.20) to (0.99, 0.01) on the same slab, the total
    power falls, 1 - 2.79e-5, 1 - 2.46e-6, and 1 - 1.72e-7 at T/64, T/256,
    and T/1024 (a probe of the review, not of record). It is exactly 1 (10
    digits) when every family's `ChiD` equals the prompt spectrum, and
    the frequency-domain solve handles distinct `ChiD` correctly (F1.0 and the noise runs).
    The probe (`probe_t0.py`, `probe_t0b.py`; rerun here at
    the pin, one thread; the test
    `test_real_time_route_unforced_stationarity` pins the 1.0e-4 and the
    exact case); not of record: no stage of the P8 record holds it.
    P8's results are not affected, because the CASMO-2 spectra are (1, 0)
    for both the prompt and the delayed neutrons.
14. **`Read_XS_File` tables have three traps** (`perturbation.cc` at the
    pin; the tool writes its tables around them):
    (i) the `sigma_a2` column becomes Sigma_r,2 itself, so it must hold
    the full group-2 removal, the upscatter included (`:1641-1642`);
    (ii) the `nu_sigma_f` columns are divided by FEMFFUSION's k and the
    `sigma_f` columns are not (`:1643-1648`), hence the `sigma_f` columns
    carry nu_sigma_f/k_FF; (iii) the interval search reads
    `perturbed_times[st + 1]` (`:1608-1610`), so the last node must lie
    beyond `Time_End`, otherwise the read passes the end of the vector
    (the tool writes 20 x 2048 + 2 nodes for F1.4). Read in the
    source at the pin and checked there by the review. Traps (i) and (ii)
    are exercised by the agreement of table and `Sinus` in F1.4.0 (12.11);
    (iii) was read in the code only.

Items 8 to 11 were read in the code and confirmed on runs, item 13 on a
probe, and item 14 in the code (12.11 exercises (i) and (ii)); item 8 is
the one that changed a criterion. Nothing was patched or filed upstream
by an agent, and the owner may tell the authors.

### 12.14 Limits of the comparison

1. The comparison is of two discretizations of the same equations on
   identical data; it says nothing on whether the surrogate matches the
   TRIGA, and agreement is static or frequency-domain at this
   slab with reflecting faces.
2. The faces are reflecting, not the zero-flux faces of the card text
   (12.7); the P4b kernel of record (zero-flux) is unchanged, and the
   reflecting states and kernels of P8 replace nothing.
3. The delayed fractions are group-independent per family; the record
   set's per-fissioning-group beta is not compared.
4. F1.1 is at its print floor (12.9). F1.3's 4.7e-4 is below its 5e-3
   but is not decomposed into msrnoise's FV error and FEMFFUSION's.
5. F1.3 at (16, 3) used `PC_Noise multilevel` (12.10); the (8, x) runs used
   the default, and the control bounds their difference by 2.89e-8.
6. F1.4 passes at amplitudes whose nonlinearity is unresolved; the first
   ladder's failure is the evidence that the amplitudes of the card are
   nonlinear for this model (the cause is a hypothesis, 12.12).
7. CI has no FEMFFUSION; the runs and their records are local.

### 12.15 The msrnoise time domain against the F1.4 record (card TASK-20261025-03 P3b)

Branch `td-p3b` (base master `fa13bbf`), code `22eaddb`, docs `efc75d6`,
tests `4d4d6ee`: `tools/femffusion_time_domain.py`. This phase writes the tool and
smoke-tests it; the run of record and its reading are phase P3c
(TIME_DOMAIN.md, section 16). Every
number below is a development value, re-measured by the verifier
(`.collab/reviews/2026-11-19-td-p3b-claude__claude-opus-5-5-r1.md`),
not of record, and is not judged. The criteria F-TD.0 to
F-TD.4 and their numbers are fixed in the card before any run of record.

#### 12.15.1 What the tool does

The tool reads the P8 record of the FEMFFUSION cross-check
(sections 12.7 to 12.14 above) and runs `msrnoise.time_domain` on the same model by the same
protocol as F1.4. It never starts FEMFFUSION; the FEMFFUSION values are
read from the stage files of the record. The sibling tool
`tools/femffusion_surrogate.py` is imported by path for
`load_variant`, `reflecting_state`, `model_from_set`, `parse_static_out`,
`production_factor`, `r1_layer`, `window_cells`, and `fit_gain`.

Before any unit runs, the tool checks the sha256 of `manifest-3.json`
and of each file it reads (the variant files, both stage files, and both
static `run.out` files) against the manifest. It also checks that
`femffusion.pin` and `executable_sha256` in both stage files equal the
tool's constants. A pin that differs exits 2. The stored `eps_dt` of
each ladder amplitude is also compared with the recomputed
`|G(1024) - G(2048)|`. It was bitwise (P3b); since P3c (`7fe1282`) it
is accepted within 1 ulp (`EPS_ULP_MAX = 1.0`), by the owner's ruling of
2026-11-20, because glibc 2.35 replaced `hypot` and `abs(complex)`
differs by 1 ulp on the workers (5 of 12 values; owl 0 of 12). A larger
difference is still refused. The run of record is in
[TIME_DOMAIN.md](TIME_DOMAIN.md), sections 16.1 to 16.5.

#### 12.15.2 Model, mode, detector, and law

- Model: `reflecting_state(variant, 8)` (stagnant fuel, open inlet,
  reflecting faces, 488 cells) through `from_static_state` (section
  15.1). The tool refuses a state whose cell count or layer-6 cells
  differ from the stage files'.
- Mode: an absorption `CellMode` with `values[1, i] = sigma_a,1` of cell
  i in the cells of layer 6, zero elsewhere.
- Detector: a `CellDetector` with `w[g, i] = nu_sigma_f[g, i] dx_i / k`
  in those cells, `k` the state's multiplication factor.
- Law: `Sinusoid(omega, A, start='sin')`, `linear=False`, Crank-Nicolson,
  `dt = T/div`, `t_end = 20 T`, samples at `t_k = k dt`. The gain is
  the sibling's `fit_gain` over [10 T, 20 T] with tolerance `dt/4`.
  The gain is judged at div 2048. Also recorded per run: the gain with
  an added (-1)^k column (reported), `Delta R_6(0)` (read at t = 0; it
  must be exactly 0), and the `diverged` flag by the rule of
  [TIME_DOMAIN.md](TIME_DOMAIN.md), section 12.1 (recorded, never judged).

#### 12.15.3 Normalization

The normalization factor `c` is `production_factor` of the stage's own
`runs/k/run.out` at that stage's `k_sta`. FEMFFUSION's `G`, `K_FF`, and
Richardson values are multiplied by the `c` of their own stage; `c` is
never fitted to a response. The ratio `G/R_6` of each code is reported
beside it. In the development run `c` is the same for both stages,
0.008196721306456786 (PROGRESS.md), so the real record cannot show a
wrong-stage `c`; only a synthetic record can (test mutant MT1).

#### 12.15.4 Units

| Unit id | Count | Content |
| --- | --- | --- |
| `nl__w{1,10}__A<A>__d{1024,2048}` | 24 | nonlinear runs, 6 amplitudes |
| `lin__w{1,10}__d2048` | 2 | linearized runs, reported |
| `fd__w{1,10}` | 2 | frequency-domain solves, reported |

The amplitudes are 1e-2, 5e-3, 2.5e-3 (first ladder) and 2.5e-4,
1.25e-4, 6.25e-5 (small ladder). The frequency-domain solve forms
`K_ms = sum_r sigma_a,1(r) K[R6, absorption_mode(1, region r)]` from
`surrogate.noise_kernel` on the same state, and reports beside it the
direct solve of the time-domain operator at the true omega.

#### 12.15.5 Records and exit codes

`run` writes `femffusion.json` (the pins and the FEMFFUSION values
extracted, before any unit), one directory per unit
(`result.npz`, then `manifest.json`), and `run.json` last. `summary`
writes `summary.json`, then `manifest.json`. Output directories are
fresh and under `00runs/`; `--host-label` is refused when it holds a
host name. When the tool runs as a script, the main process sets the six
thread variables to 1 before it imports numpy; spawned workers inherit
them.

`run` exits 0 when every selected unit is written and its unit checks
(finite, `Delta R_6(0) = 0`) pass, 1 when one fails, and 2 for invalid
input, a pin that differs, an existing output directory, or a unit that
raised (the batch finishes first). `summary` exits 0 when F-TD.0 to
F-TD.4 pass and no planned unit is missing, 1 otherwise (records
written), 2 for invalid input.

#### 12.15.6 Criteria summarized

`summary` judges the criteria for P3c:

1. F-TD.0: all 24 runs finite, `Delta R_6(0) = 0`, and msrnoise's own
   step error `|G(1024) - G(2048)|/|G(2048)| <= 1e-4` on the small
   ladder.
2. F-TD.1: `|K_ms - c K_FF|/|c K_FF| <= 2e-4` at 1 and 10 rad/s, on
   the small-ladder stage's `K_FF` and `c`.
3. F-TD.2: small ladder, `|G_ms(A) - c G_FF(A)|/|c G_FF(A)| <=
   3 eps_FF(A) + 2e-4`, `eps_FF(A) = eps_dt(A)/|G_FF(A)|`.
4. F-TD.3: `|G_ms(6.25e-5) - K_ms|/|K_ms| <= 2e-4`.
5. F-TD.4: the same formula on the first ladder.

On the first ladder (F-TD.4), a run that msrnoise flags `diverged` is
recorded, not judged, as the card says. F-TD.2 judges every small-ladder
point, so a diverged point there fails the criterion. Each ladder
criterion (F-TD.2, F-TD.4) records `n_items`, `n_judged`, and
`n_diverged`. When every run of the first ladder is flagged diverged,
nothing is judged: the criterion records `judged` false and `pass_`
`None`, and `summary` exits 1 rather than reporting a pass
(fix `bd847ad`, review finding REV-bd847ad-01).

Post-results change (restores the card's rule; no bound moved). Original
(P3b, `3ae0255`): "A ladder run that msrnoise flags `diverged` is
recorded, not judged", on both ladders. The card exempts F-TD.4 only.
After the P3c results, review finding REV-3ae0255-01 found the wider
exemption; commit `ad179f8` restored the card's rule, and the summary
of record (`3e88d200`) had run under the earlier one. Section 16.5 of
`docs/TIME_DOMAIN.md` gives the rerun.

Reported, not judged: the exponents of `|G(A) - K|` between
consecutive amplitudes in both codes, the Richardson value
`2 G_FF(dt/2) - G_FF(dt)` and the difference from it, msrnoise's own
`(4 G(2048) - G(1024))/3`, the (-1)^k gains, `G/R_6` per code, and the
linearized gains. The reading rules (what each failing pattern means,
and that no bound is widened by an agent) are in the card, section
P3c.

#### 12.15.7 Development values (not of record)

1. Frequency domain: `|K_ms - c K_FF|/|c K_FF|` is 6.789e-5 and
   6.915e-5 at 1 and 10 rad/s (the card records 6.79e-5 and 6.92e-5
   from the planner's probe, F-7); the direct per-cell solve differs
   from `K_ms` by 5.8e-12 and 8.8e-12.
2. FEMFFUSION's exponents from the stage files are 2.262, 2.641, 2.177,
   and 2.207, as in the card.
3. Smoke run `nl__w10__A6.25e-05__d1024` on the real record, owl, one
   thread: exit 0, unit time 62.9 s (63.2 s on repeat), process wall
   63.5 s, peak RSS 749 MB; `Delta R_6(0) = 0.0`, not diverged; the
   repeat gives a bitwise equal `result.npz`. Not judged (div 1024).
4. Linearized run `lin__w10__d2048`: 9.4 s; its gain differs from the
   discrete kernel by 1.08e-7 (reported).
5. The implementer's projection for P3c, unmeasured beyond the smoke:
   about 63 s per run at div 1024 and 126 s at div 2048, about 2270 s
   serial for the 24 runs and ~1.4 GB per worker at div 2048.

#### 12.15.8 Host of the run of record

A div 2048 run takes about 2 minutes, so under the standing rule of
2026-11-15 (every Python run expected to take 2 minutes or more goes to
the cluster as a gateway job) P3c runs on the cluster. The rule
standing at the P3c run (2026-11-20) is 40 seconds (AGENTS.md,
`b52a172`), and a run of about 2 minutes still exceeds it. The card's
"owl" predates the rule. The P8 record is shipped into the job's `in/`.

#### 12.15.9 Limits

- The tool never starts FEMFFUSION and cannot test a FEMFFUSION other
  than the pinned executable `1611f90`.
- The comparison is solver against solver on identical data at
  amplitudes where the model has no feedback. It verifies neither
  code's physics.
- On the real record both stages give one `c`, so the normalization
  check by mutation needs the synthetic record of the tests.

## 13. Flowing states and kernels with a loop (P6c)

Phase P6c of card TASK-20261015-01 (branch `wp2-p6c`, base master
`a097df4`; code `9c0bc28`, `src/msrnoise/surrogate.py`; tests
`a217629`, `tests/test_surrogate_flow.py`). It extends sections 10 and
11 to a state with flowing fuel and an external loop, for the MSRE
sets only. The phase is on master at merge `a4bfb26`; the register row
is in [CAPABILITIES.md](CAPABILITIES.md). Everything here is a model result
of the diffusion surrogate on a manufactured test system, not a
comparison with the MSRE, and the static or frequency-domain agreement
of the system with its exact reference says nothing on the CE run.

### 13.1 API

| Name | Role |
| --- | --- |
| `flowing_state(surrogate, m=8, *, u, loop_time_s, return_fraction=1.0)` | the FV lambda-mode (D8) of a `'z'` set on `cell_arrays(m, u)`, zero-flux faces, with the external loop |
| `noise_kernel(...)` | accepts such a state for a set whose approximations hold a `(6m)` item |
| `write_kernel`, `read_kernel` | also take a flowing kernel with a loop whose labels and operator record agree |
| `MSRE_PLANE_APPROXIMATIONS` | D13 text of the MSRE plane sets |
| `MSRE_APPROXIMATIONS` | D13 text of the MSRE sets (test L7: the tool's text equals it) |

`static_state` is unchanged. In `flowing_state`, `u` and `loop_time_s`
are real numbers (bool and NaN refused), finite and positive, and
`return_fraction` lies in (0, 1]. The loop returns the fraction `r` of
the outlet precursors, decayed on the way:
`C_in,i = r exp(-(lambda_i + i omega) loop_time_s) C_out,i`
(`flowing.coupled_block_arrays`, `transport.loop_transfer`). The
state's record is `static_state`'s with `inlet` `'loop'`,
`loop_time_s` and `return_fraction`.

### 13.2 Labels, record rules and refusals

The two MSRE fuel items are read by their prefixes, `(6s)` (static
fuel, the stagnant limit with an open inlet) and `(6m)` (flowing fuel,
one salt speed for the slab and a loop delay with no emission). A kernel
states the one true of its operator:

1. with a loop, every `(6s)` item and TRIGA's item (6)
   (`STAGNANT_ITEM`) are dropped;
2. with an open inlet, every `(6m)` item is dropped, and so are
   `STAGNANT_ITEM` and every `(6s)` item when u is not 1e-8 cm/s.

`static_state` is the exception: on an MSRE set it keeps the set's
approximation list as it stands, the `(6m)` item included, although it
takes the stagnant speed and an open inlet. Its record's `inlet` field
names the fuel model's inlet condition, `'open (loop_time_s None)'`
(OQ-10; documented, not dropped).

The labels operator and the record of a loop kernel name `inlet`
`'loop'`, `u_cm_s`, `loop_time_s` and `return_fraction`; an open-inlet
kernel's are as before. `write_kernel` and `read_kernel` share the
check of section 11.3 and send a kernel whose labels operator has inlet
`'loop'` and whose labels hold a `(6m)` item to a second check
(`_require_flowing_kernel_labels`), a `ValueError` on each of, in this
order:

1. u, `loop_time_s` or `return_fraction` of the labels operator not
   valid as above;
2. faces not a pair from `zero_flux`/`reflecting`;
3. the record's `u_cm_s`, faces, inlet, `loop_time_s` or
   `return_fraction` differing from the labels operator's (value and
   type);
4. a `(6s)` item or `STAGNANT_ITEM` in the labels;
5. item 7 absent on two zero-flux faces, or present otherwise.

The set keeps the (6m) text of the MSRE application, with return
fraction 1 (`MSRE_APPROXIMATIONS`, unchanged, as is its sha256). A
loop state and a loop kernel state their own return fraction `r`
(label amendment, owner ruling 2026-11-10, fix `3da4536`, tests
`914e8fa`): in every kept `(6m)` item the phrase "with return fraction
1 and no emission" becomes "with return fraction t and no emission",
`t` being `repr(float(r))` with a trailing `.0` removed (r = 1 gives
`1`, the set's text bit for bit; r = 0.5 gives `0.5`). `flowing_state`
refuses a `(6m)` item that does not hold "with return fraction "
exactly once, followed by "1 and no emission"; `write_kernel` and
`read_kernel` refuse a loop kernel whose `(6m)` item does not hold it
exactly once followed by t(r) and " and no emission", with r the labels
operator's return fraction. Stagnant kernels are unchanged.

A stagnant-limit kernel with a `(6m)` item is refused. Every other
kernel off the stagnant limit is refused as before.

Other refusals: `flowing_state` on a set with no `(6m)` item (every
TRIGA set); `noise_kernel` on a loop state of a set that holds no
`(6m)` item, or whose loop has a `loop_time_s` not finite and positive
or a `return_fraction` outside (0, 1].
`with_plane_homogenization` takes its approximation text and vacuum
cylinder from the deck: a set holding a `(6m)` item and not TRIGA's
item (6) gets `MSRE_PLANE_APPROXIMATIONS` (r = 156.21 cm); a set holding
TRIGA's item (6) and neither MSRE fuel item gets `PLANE_APPROXIMATIONS`
(r = 90 cm); any other set, one holding both decks' items included, is
refused.

### 13.3 Test system and criteria

TS-1-F is TS-1 of P4a (reflector 0-20 cm, core 20-60 cm, reflector
60-80 cm) with u = 170.027/9.4 cm/s, `loop_time_s` = 10 s,
`return_fraction` 1 and zero-flux faces, with the precursor sets P1F (one
family) and P3F (three). The card's L2 text rounds u to 18.087979; L3'
and the tests use 170.027/9.4. The exact reference is
`flowing.critical_nu_sigma_f` and `flowing.point_source_response` with
the loop, zero-flux faces and `steady='multiple_shooting'`; its critical
factor of P3F is s = 0.8069072802628203 (`critical_nu_sigma_f`, 8.9 s; the committed test's
own multiple-shooting reference gives 0.8069072802628259).

Results, all from the card's execution record (2026-11-10), reproduced
by the committed tests (`tests/test_surrogate_flow.py`; L3' runs in the
default suite) and by an independent rerun that
re-derived each value below to the digits quoted:

1. **L2, flowing lambda-mode.** |1/k_FV - s| at dz = 0.25 cm and the
   observed order between 0.5 and 0.25 cm: P1F 1.1447e-5, order 2.103;
   P3F 1.4344e-5, order 1.935. The bounds are 3e-5 and 1.8; both pass,
   and the values agree with the P6 addendum's PW9 to every digit
   quoted there.
2. **L4, routes.** On TS-1-F at dz = 1 cm the forward and adjoint
   kernels agree within 10 kappa_1 eps max|K|
   (`test_l4_forward_and_adjoint_routes`). The quantity is the largest
   abs(K_a - K_f) / (10 kappa_1 eps max|K|) over the test's modes and
   detectors: 3.82e-6 on the frequency set Omega_W and 1.46e-7 on
   Omega_DC (owl, native kernel), 2.26e-6 on both sets with the Haswell
   kernel (the independent rerun). The card's execution record quotes two
   other ratios, 2.77e-6 and 5.55e-6, with no quantity or frequency set
   named; nothing reproduces them, and they are not used.
3. **L5, L6.** `return_fraction` 0, a TRIGA set, a NaN or nonpositive u
   or `loop_time_s` and a mismatched label are refused; a loop of
   1e6 s gives k within 1e-12 relative of the open inlet's `lambda_mode`
   at the same u. Both pass.
4. **L7.** The tool's `MSRE_APPROXIMATIONS` text equals the module's
   item by item; the test passes now that the tool of P6a is on master.
5. **L3 and its history (post-results).** The card's original L3
   compared `noise_kernel` on the critical FV state with
   `point_source_response` (the card names no factor), bound 2e-3 per
   group at dz = 0.25 cm and order >= 1.7, with the bound taken from
   PW9. PW9 had measured, at the raw nu_sigma_f, a non-critical `solve_coupled_arrays` system (s = 0.807,
   k about 1.24), which has no 1/omega pole, so it could not
   calibrate a critical kernel. The two readings that were run both
   failed:
   - Reading 1 (fixed before the run; the reference at nu_sigma_f/k_FV of
     the same mesh, as in P4b K1): e at 0.25 cm 1.72e-2 (1 rad/s), 4.54e-3
     (10) and 1.08e-3 (1e3); smallest order 1.81. After one fitted
     complex amplitude per (side, source, omega) the error is 3.6e-4.
   - Reading 2 (owner's ruling 2026-11-10, "each at own criticality"; the
     reference at the exact system's own critical factor s): e at 0.5 and
     0.25 cm and the order: 1 rad/s 5.59e-3, 2.853e-3, 0.965; 10 rad/s
     4.69e-3, 1.454e-3, 1.120; 1e3 rad/s 3.86e-3, 1.052e-3, 1.873.
     (The card's L3 addendum prints 5.55e-3 for the first value; it is a
     misprint, erratum REV-9c0bc28-02: the run's value is 5.587e-3,
     recorded as 5.59e-3, which is used here.)

   The owner then had L3 rewritten after these results
   (ruling 2026-11-10, "Planner rewrites L3"; the owner accepted OQ-65,
   L3' and L3-I as written, the same day). L3' and L3-I are post-results
   in the following respects: the bound (a) of 5e-3 was chosen after
   reading 2's 2.853e-3 was seen (the card says so); the order in (c)
   is judged at 1e3 rad/s only, where 1.873 had been seen, and the order
   at 1 and 10 rad/s is reported (reasons below).
   Items (b), the m = 16 mesh and L3-I were fixed before any run of them.
   Reading 1 is rejected as the reference: the static eigenvalue offset
   of L2, (1/k_FV - s)/s = 1.78e-5 at 0.25 cm, amplified by the 1/omega
   pole (AGENTS.md, NRH 7), predicts most of its error (1.45e-2 of
   1.72e-2 at 1 rad/s, per the card); the offset's effect grows without
   bound as omega goes to 0. The raw-nu_sigma_f system of PW9 was run
   by neither reading.
6. **L3', flowing kernels against the exact critical reference
   (post-results criterion, passed).** Meshes m = 4, 8, 16 (dz = 0.5,
   0.25, 0.125 cm); `source_mode` in group 0 and 1 on each cell next to
   z = 30 cm; flux detectors on every cell; omega in {1, 10, 1e3}
   rad/s; e per response group, never pooled. Results:
   - (a) e <= 5e-3 at m = 8 for all 24 keys: the largest is 2.853e-3
     (1 rad/s), a margin of 1.75;
   - (b) e(16) < e(8) for every key: the largest ratio is 0.508;
   - (c) at 1e3 rad/s the smallest order is 1.873 (m 4 to 8) and
     1.940 (8 to 16), against 1.7.
   Reported, not judged: orders 0.965 to 0.984 at 1 rad/s and 1.06 to
   1.69 at 10 rad/s; largest e 5.59e-3, 2.85e-3 and 1.45e-3 at m = 4,
   8 and 16. The precursor rows are first-order upwind, so at low
   omega a first-order part mixes with the neutron rows' second-order
   part; this is a reading of the documented scheme and the delayed
   share of the error was not measured. A pass means that the
   flowing kernel with a loop agrees with the exact critical system
   within 5e-3 and converges; it does not mean second-order convergence
   below 1e3 rad/s.
7. **L3-I, the loop's wiring (pre-results).** At m = 2 and r in
   {1, 0.5}, omega in {1, 10, 1e3}, `noise_kernel` equals
   `flowing.solve_coupled_arrays` with the loop bit for bit (difference
   0.0 at every omega and both r; the bounds 10 kappa_1 eps max|K| were
   8.6e-8 to 7.4e-6).

The loop identity is added because r = 1 to 0.5 moves s by only
4.6e-5 relative on TS-1-F, so L3' cannot see a wrong return fraction.

### 13.4 Tests and mutants

`tests/test_surrogate_flow.py`: 146 passed and 2 skipped (the skips are the
opt-in `MSRNOISE_WP2_P6C_FULL` tests, which pass with
`MSRNOISE_WP2_P6C_FULL=1`); L7 passes. The tests include L6a to L6d (the label
rules of the (6m) amendment, fix `3da4536`, tests `914e8fa`), and the card's
mutants A1 to A8 are each killed. Surrogate modules: 1129 passed and 9 skipped
on both OpenBLAS kernels (the test report). The tests use their own
multiple-shooting reference (it matches the card's `point_source_response`
within 1e-10 per response group) and pin L3' (a) 2.8531e-3, (b) 0.5079 and (c)
1.8726 and 1.9403, and reading 1's 1.72e-2 as failing. The mutant list of the
implementation run (M1 to M43; the card's minimum set is a subset) is killed,
except M36 and M1c (not applicable) and the variant of M14 that drops the
record's own `loop_time_s` and `return_fraction`, which is equivalent because
`lambda_mode` already holds both at the same values; the M14 variant with inlet
'open' is killed. M1 and M1b (`transport.loop_transfer`) are killed by an
independent transcription of `H_i = r exp(-(lambda_i + i omega) tau)`.

The implementation run's native `run_suite` gave 19029 passed, 4 failed, 941
skipped, 3 xfailed; the four failures are the S021 live-record source-hash
tests, which pass once the records are regenerated. Shipped outputs are bitwise
unchanged but for `source_sha256` (12 npz, 378 arrays over the four cases, V5,
V9, five `run_noise` cases and `verify_review`; the implementation run's own
set was 11 npz, 342 arrays). The cross-run for new roundoff checks, with
`--touched` the three modules `tests/test_surrogate_flow.py`,
`tests/test_literature_p4c_figures.py` and
`tests/test_literature_p4d_figures.py`, ran 664 tests per kernel (native and
Haswell) with none failing.

### 13.5 Limits

1. TS-1-F is a manufactured test system with the MSRE's loop time; no
   MSRE set was run through `flowing_state` here, and P6d holds the
   comparison with a CE run.
2. One salt speed for the whole slab and a loop delay with no
   emission ((6m)); the downcomer and the head flow are not represented.
3. The loop kernel is verified against the exact critical reference at
   1, 10, and 1e3 rad/s only; below 1 rad/s it is not verified (the
   1/omega pole, NRH 7; item 6 of 13.3 names a second possible cause of
   a low-omega error, the first-order precursor rows, also unmeasured).
4. A kernel is a model result; static agreement is not dynamic
   agreement.

## 14. MSRE campaign of record (P6b)

Card TASK-20261015-01, phase P6b (branch `wp2-p6b`, base master
`d4c8ce4`; runs only, no source change; the runs used the tool at master
`89dfa7a`, `tools/mgxs_surrogate.py` sha256 `cc6fd2b2`). It is the MSRE
counterpart of the TRIGA campaign of section 10.9: five necluster
replicas of the deck `msre-c2` (section 8.11) with plane moments, the
plane set, and its readings N0 to N10. Every value is from the record
`00runs/wp2_surrogate/2026-11-11/p6b/` (manifest sha256 `38d58c96`; run
tree list `tree.sha256`, `aa846d63`) unless a line names another file.
The readings are `readings/n_readings.json` (`290193b6`, N1 to N10),
`readings/n0_b.json` (N0), `readings/exits.json` and `ledger.json`; the
driver is `driver/n_readings.py` (`3412eed6`). The plane file is
`export_record/plane/plane.npz` (`5c8456a8`). All readings are static:
none verifies a frequency response, and the comparison with a CE run in
a flowing state is P6d's.

The phase ended at a stop for the owner on N10, and N10 was then
restated by the owner. Section 14.3 states both readings next to each
other.

### 14.1 Setup

1. **Deck and seeds.** `generate --deck msre-c2 --plane-moments` on owl
   from a clean clone, seeds 2601 to 2605, budget L3 of the card: 5
   replicas x 1e5 particles x (50 inactive + 200 active) batches
   (`readings/n0_b.json`, `c_values`: 100000, 250 batches, 50 inactive).
   The budget is the owner's A4 ruling of 2026-11-10 (the first budget
   with max x <= 1.6e-3 and t_rep^c <= 9000 s did not exist; L3 is the
   largest, and N7 is judged in its "precise to the stated error" band).
2. **Run route.** The necluster build of record (section 8.9), 12
   threads, niceness 10, each job under the worker preflight. Workers by
   index (`ledger.json`, `jobs[].worker_index`): 2601, 2603 and 2605 on
   worker 1; 2602 and 2604 on worker 0. 2601 ran alone first (the
   checkpoint), then 2602 with 2603, then 2604 with 2605 (K = 2). Every
   gateway job ended COMPLETED with exit 0. Exports and checks ran on owl
   (`export --build necluster`, `check`), all exit 0
   (`readings/exits.json`).
3. **Cost (E7c, section 8.9, f = 1.5).** The state-point runtimes are
   7708.2, 7533.2, 7549.5, 7585.2, and 7644.2 s (seeds 2601 to 2605,
   `E7c_time_stops.t_tot_s`); their sum is 38020.3 s, 10.56 worker-hours
   (the card's projection at L3 is 10.2, the entry cap 12.5). The wall
   time from the first start to the last end is 6.5 h (`ledger.json`
   `gateway_started_at`, `gateway_finished_at`). The reference `t_rep^c`
   of the P6a pilot of record is 7351.5 s, the entry bound 9000 s, the
   per-replica stop 11027.2 s and the sum stop 55136.0 s; 2601 passed
   the checkpoint (7708.2 s), and no replica and no sum exceeded its
   stop. The largest peak memory is 9.80e8 B (N1, `E8_peak_rss_max`).

### 14.2 Results N0 to N9

| Reading | Rule | Measured | Reading |
| --- | --- | --- | --- |
| N0 inputs | `settings.xml` of each seed equals `generate`'s, byte for byte; deck is PW4's | equal, five seeds; geometry and materials are PW4's | holds |
| N1 exports | E3, E4, E6, E10 pass for five exports and the record export; the tree list verifies | all true; worker, owl and record lists equal (10 lines per seed) | holds |
| N2 B1 identity | max \|Z\| <= z_crit(m) | 1.976 at m = 1504, z_crit 4.971 (slice 171, group 0) | holds |
| N3 replica consistency | reported | see below | reported |
| N4 truncation and leakage | see below | see below | holds |
| N5 precursors | stop above 5 % | largest regional beta deviation 0.50 % (4.997e-3 as a fraction) | holds |
| N6 CE quantities | recorded | k 0.990895 (replica se 5.28e-5) | recorded |
| N7 precision | <= 2e-3 precise, <= 5e-3 listed | max 3.88e-3; 35 listed, 0 above 5e-3 | precise to the stated error |
| N8 k against MSRE P3 | z <= 2 | z = 0.326 | consistent |
| N9 precursor data | reported | beta 0.947 of MSRE P3's TFM value | reported |

1. **N0.** The first pass of the N0 script (`readings/n0.json`) compared
   `mgxs_spec.json` byte for byte, including a generated field, and read
   false for it; `readings/n0_b.json` compares the spec without the
   generated field and reads pass for all five seeds. `settings.xml` and
   the other deck files are byte-identical in both.
2. **N2.** The tool's E5 statistic agrees with the driver's own
   (`own_equals_tool` true). Two other statistics are recorded and not
   judged: the openmc.mgxs batch-error form (max \|Z\| 4.06, none above)
   and a replica-spread form (13.54, 10 above); the rule's statistic is
   the one above.
3. **N3** (R3, ratio of the replica standard deviation to the mean batch
   standard deviation, CASMO-2, medians): `D` 0.292, `sigma_a` 0.797,
   `nu_sigma_f` 0.608, `sigma_t` 0.315, scatter 0.740; k_combined 0.523,
   leakage 1.313. CASMO-8 medians: `D` 0.317, `sigma_a` 0.669,
   `nu_sigma_f` 0.424, `sigma_t` 0.282, scatter 0.820. The reading in the
   record is "0.5 to 2 consistent; outside a sign of intercycle
   correlation (recorded, no stop)": the medians of `D` and `sigma_t`
   (both structures) and of `nu_sigma_f` (CASMO-8) lie below 0.5, so
   the batch errors there are larger than the replica spread. Nothing
   is stopped.
4. **N4.**
   - **Kept range.** D5 (relative flux error <= 2 %, preregistered by P3
     and kept by the "P6b N4 addendum" of 2026-11-10) keeps slices 0 to
     187, 188 slices (z -89.814 to 283.249 cm, L = 373.0625 cm); it
     stopped above at slice 188 (relative errors 1.50 % and 2.13 %). The
     fission slices are 32 to 143. The lower kept face is the vacuum
     plane itself (Z face 0). The card projected 0 to 188 (189 slices)
     at L3 from the pilot; the run kept one slice fewer.
   - **R4(a)'.** Dropped flux 2.25e-6 and 2.44e-6 per CASMO-2 group
     (bound 1e-3; the card projected about 1e-6).
   - **R4(a2).** Delta rho_T = 3.60 pcm (replica se 0.057) at the upper
     kept face, "negligible" (<= 50 pcm). Delta rho_vac at the lower
     face, the deck's own axial leakage, is 3992 pcm (se 2.8), reported
     with no band (the zero-flux face at the vacuum plane represents
     it); the tool's sum of both faces is 3995.7 pcm.
   - **R4(b)'.** L = 3.9677e-2, L_ax = 3.9569e-2, L_rad = 1.078e-4 per
     source neutron (replica se 9.9e-7); Delta rho_L = 10.9 pcm,
     "negligible" (<= 100 pcm). The mean over replicas of the sum of L
     over all 192 slices and 8 groups equals the record's L_rad within
     6.6e-14 relative.
   - **Salt-free kept slices.** 76 (0 to 31 and 144 to 187), the same
     set as the N10 count below. u = 18.088 cm/s and tau_L = 4.575 s
     (positive) by the flow map of the card.
5. **N5.** The global fission-weighted delayed fraction is 6.514e-3,
   family by family 2.278e-4, 1.176e-3, 1.123e-3, 2.520e-3, 1.034e-3 and
   4.332e-4. The decay constants increase strictly (0.013336, 0.032737,
   0.12078, 0.30282, 0.84968, 2.8536 /s); their largest regional
   deviation is 3.74e-4 relative. The fueled set (at least 1e-3 of
   the total fission production, the unit-total share; slices 36 to
   139, 104 slices) is the set of N5 and N7.
6. **N6.** k_combined = 0.990895 (batch sd 1.01e-4, replica sd 1.18e-4,
   replica se 5.28e-5); leakage 3.9677e-2 per source neutron; mean
   active-batch entropy 11.6845 (replica se 9.9e-5); the largest
   relative replica se of the fission production on the fueled slices
   is 2.59e-3 and of the CASMO-2 flux 2.34e-3.
7. **N7.** Largest x per coefficient on the fueled slices: `D` 3.27e-3
   (9 of 208 tests listed), `sigma_a` 2.49e-3 (4 of 208), `nu_sigma_f`
   2.44e-3 (4 of 208), scatter 1 <- 0 3.88e-3 (18 of 104); every
   listed test is in the thermal group (the scatter in group 1 <- 0)
   at the fueled edges (slices 36 to 44 and 131 to 139) and the maximum
   is at slice 36. None exceeds 5e-3.
8. **N8.** Against MSRE P3 (k 0.990830, se 1.93e-4): the difference is
   Delta k = 6.52e-5 (6.52 pcm) and Delta rho = 6.6 pcm
   (1e5 (1/0.99083 - 1/k)), z = 0.326. With the full-precision values of P3's
   `gates.json` (0.9908304, 1.9309e-4) z is 0.324; with the batch sd
   instead of the replica se it is 0.300. The two runs share no
   histories.
9. **N9.** The surrogate's global beta_i are 0.9467 to 0.9470 of MSRE
   P3's TFM family values (total 6.514e-3 against 6.880e-3), and the
   decay constants agree with P3's means within 5.3e-8 relative. The
   record also lists P3's IFP values (total 6.862e-3); the ratios to IFP
   are 0.893 to 0.967 by family. The reading is reported, not judged.

### 14.3 N10, the post-results change

**The original rule (preregistered, P6b criteria).** "The unresolved
count per group (stop above 20 % of the kept slices in a CASMO-2 group;
Q3's 12 of 61 scaled)". The kept range is 0 to 187, 188 slices, so the
limit is 0.2 x 188 = 37.6.

**The original result: stop.** The CASMO-2 counts are 16 (group 0) and
69 (group 1); 69 > 37.6 (`N10.stop` true, `n_readings.json`; the tool's
own counts agree). The run stopped for the owner.

**Why the rule no longer fit.** The 20 % limit was set when the card
expected a kept range like the pilot's (slices 32 to 145, 2 slices
without salt). The "P6b N4 addendum" kept D5 at 2 %, which widened the
range at L3 to 0 to 187 and added 76 slices without salt. The addendum
listed the effects on P6d but not those on N10; that omission was the
planner's. In 63 of these 76 slices (CASMO-2 group 1; the other 13 are
resolved) the axial current is too small to resolve D_J or the replica
standard error of D_J exceeds its limit, and these slices hold 63 of
the 69 group-1 counts. Of these slices, 14 carry the flag on
the axial current |J| (|J| / max|J| at most 0.046), 51 carry the flag
on the replica standard error of D_J, and 2 carry both. (Source:
the CASMO-2 `unresolved_J` and `unresolved_se` masks of
`export_record/plane/plane.npz`, group index 1.)

**The owner's ruling (2026-11-11, after the results): restate over the
salt slices.** No new run was made. The owner declined three
alternatives: keep the stop and diagnose, record N10 as failed and
proceed, and hold. This is a refined rule, not a preregistered one.

**The restated rule.** In each CASMO-2 group, count the unresolved
slices among the salt slices and stop at 23 or more (0.2 x 112 = 22.4).
A kept slice holds salt when `nu_sigma_f` > 0 in at least one group of
the record export's Z set (`surrogate_z_casmo-8/surrogate.npz`,
field `nu_sigma_f`); the CASMO-2, CASMO-4, and CASMO-8 sets give the same
112 slices, 32 to 143, which are also D5's fission slices and the slices
with fission production > 0 in `ce_reference.npz`. "Fueled" (N5, N7,
section 14.2) is a different set, 36 to 139 (104 slices), because it
requires at least 1e-3 of the total fission production (unit-total
share). The unresolved mask is
`CASMO-2__unresolved` in `plane.npz`. The set is read from the export,
never fixed by hand.

**The restated result: holds.**

| Count | Group 0 | Group 1 | Limit | Reading |
| --- | --- | --- | --- | --- |
| original, over the 188 kept slices | 16 | 69 | 37.6 | stop |
| restated, over the 112 salt slices | 6 | 6 | 22.4 | holds |
| over the 104 fueled slices (reported) | 6 | 6 | none | reported |
| unresolved salt-free slices (reported) | 10 | 63 | none | reported |

- The restated count is 6 of 112 in each group (5.4 %): slices 86 to 91,
  z 80.84 to 92.75 cm, the axial flux peak. The flags are, group 0: J 4,
  se 4, sigma_tr 2; group 1: J 6, se 5, sigma_tr 1 (a slice may carry
  more than one flag).
- The salt-free kept slices are 0 to 31 and 144 to 187 (76).
- Unresolved salt-free slices: group 0, slices 178 to 187; group 1,
  slices 7 to 31, 144 to 152, 154 to 166, 169, 171, 173 to 175, and
  177 to 187.
- The counts per group of the other structures, over the 188 kept slices
  (`tool_counts`): CASMO-4 17, 18, 22, 69; CASMO-8 17, 18, 26, 62, 71, 70,
  78, 89. They are reported and not judged.

The set and counts above were re-derived from the exported files of the
record (`plane.npz`, the CASMO-8 Z set) for this section; they equal the
planner's addendum. Section 14.4 gives the other N10 items.

### 14.4 N10, the other items (reported)

1. **D_J/D4' (CASMO-2), resolved kept slices.** Group 0: 172 resolved,
   171 above 1, median 1.884, maximum 6.555 (slice 150). Group 1: 119
   resolved, 118 above 1, median 1.180, maximum 16.10 (slice 153). On the
   98 resolved fueled slices: median 1.572 and maximum 2.721 (group 0),
   median 1.150 and maximum 1.624 (group 1). The resolved ratios are
   largest in the salt-free end slices (slices 150 and 153 are salt-free);
   the record does not test why.
2. **f.** On the fueled slices max |3f - 1| is 0.0265 (group 0) and
   0.0416 (group 1), and the median of 3f is 0.9911 and 0.9973; over all
   kept slices max |3f - 1| is 0.378 and 0.323.
3. **sum L against L_rad.** The mean over replicas of the sum over all
   192 slices and 8 groups of L is 1.0781e-4 per source neutron, equal
   to the record's L_rad within 6.6e-14 relative (section 14.2, item 4).

### 14.5 Effect on P6d (recorded here, no criterion changes)

At an unresolved slice `with_plane_homogenization` takes D4' instead of
D_J (`src/msrnoise/surrogate.py` 1521-1536 at `d4c8ce4`, the code
that takes D_plane and refuses a file off the OQ-43 rule; the docstring
is 1446-1451). The plane set therefore carries D4' on 69 thermal-group
slices (63 salt-free and the 6 core slices 86 to 91) and on 16 fast-group slices
(from the counts above). P6d's results should say so. No P6d criterion
reads N10.

### 14.6 Limits

1. The readings are static; they verify no frequency response, and a
   static match of k (z = 0.326) says nothing on the noise kernel.
2. The restated N10 is a post-results rule: it judges only the 112
   salt slices, and the 76 salt-free kept slices are reported but
   unjudged. In group 1, 63 of 76 of them are unresolved, so the plane
   set there is mostly D4'.
3. The N3 medians below 0.5 mean the batch errors are larger than the
   replica spread for several coefficients; N8 uses the replica se of k
   (the batch-sd form is listed beside it).
4. The `xz` layout and the XZ-based E4(b) are not exercised
   ("not applicable (no XZ layout)").
5. One deck (`msre-c2`, one salt speed), one budget (L3), and five
   seeds; the cross-section data and build are the cluster's (section
   8.9).

## 15. The surrogate against the TFM-C layer kernels (P9)

Phase P9 of card TASK-20261015-01 (branch `wp2-p9`, base master
`d4c8ce4`). P9a, the tool `tools/surrogate_tfm.py` (commits `751acc3`,
`8be90f4`, and `b650ea0`), is sections 15.1 to 15.7; P9b, the runs of
record and every reading, is sections 15.8 to 15.11. (Section 14, "MSRE
campaign of record", is on master from P6b; this section is numbered 15
after it.) The method was fixed before any kernel was compared, in the
card's "P9 addendum (2026-11-11; planner, pre-results)", with the
owner's acceptance of OQ-70 to OQ-75 at their defaults. CLI and exit
codes: `docs/reference/surrogates.md`, "Surrogate against the TFM-C layer kernels".

The comparison is a common-cause comparison of two reductions of one
CE model. The TFM-B P3 exports and the surrogate's plane tallies share
one deck and one nuclear-data library (ENDF/B-VII.1), run on OpenMC
builds of one code base, with disjoint seeds. It is not a validation,
and static agreement is not dynamic agreement.

### 15.1 Method

The surrogate is P4c4's kernel of record (CASMO-2, m = 8, forward
route), recomputed on the omega array of the TFM run. The TFM side is
a new `run_tfm` case built on R1's ten z-layers (R1 is
`configs/tfm/triga_p3_R1.yaml`, P7c2; its run r2 stays the case of
record and nothing is replaced). Layer i (i = 0..9) is the surrogate
window [-40 + 6i, -34 + 6i] cm and the TFM region `layer_i`, flat
bins [100 i, 100 i + 100) with `d = ix + 10 (iy + 10 iz)`. The TFM
sums over x and y come from the region rows, not from per-bin sums.

| pair | surrogate | TFM |
| --- | --- | --- |
| mode j | `fission_mode`, index 22 + j (slab 32) | `production_scaling` on `layer_j`, types all (`nu_Lj`; whole core `nu`) |
| detector d | `fission_rate_detector`, index 11 + d (slab 21) | `production` on `layer_d` (`production_Ld`; whole core `production`) |

TFM `src` and `births` observables have no surrogate counterpart and
are left out. The surrogate's fission-rate row is `r^T x` with the
unperturbed `nu_sigma_f` and so has no direct term, whereas the TFM
production detector does. The tool therefore adds the direct term
`D_S[d, j]`, the sum over cells in both windows of
`sum_g (nu_sigma_f,g / k_FV) phi0_g dx`. It equals `R0[d]` on a layer
diagonal, 0 between different layers, and `R0[d]` against the slab
mode; both sides then count neutrons produced.

### 15.2 Normalization

Both sides are per unit steady total production (surrogate
`R0[slab] = 1`; TFM `docs/TFM_NORMALIZATION_ORIENTATION.md`, section
on production units). Primary is `K / R_d0` (the TFM's `normalize:
own`), with absolute `K` reported beside it (OQ-70). The reason is
that the plane homogenization alone gives a much larger error in `K`
than in `K / R_d0` in P4c4's K8, so `K` would mostly show the
surrogate's static shape. The grid is the 61 points of
`REPORTING_OMEGA`; the surrogate takes the run's own omega array and
the TFM run must equal `REPORTING_OMEGA` bitwise.

### 15.3 The case and the changes from R1

`case` writes the YAML into the run directory (OQ-71; nothing under
`configs/`). It copies from R1, with sha256 pins and relative paths
rewritten: `source` (replicas, `fixed_source` p7c_ce_R1, `gate_records`),
`frequency`, `threads`, `operator`,
`verification.max_backward_error`, `verification.identity` (the point
kinetics limited to mode `nu` and detector `production`), and
`reporting.statistics`. New: regions `layer_0..9`; modes `nu` and
`nu_L0..9`; detectors `production`, `production_L0..9` (absolute) and
`production_own`, `production_own_L0..9` (`own`); the additivity
`{total: nu, parts: nu_L0..9}`; `static_products: true`. Left out:
variants, systematics, cross_mesh, spatial, wp5, claim_rule, register,
and `reporting.pk` (R1's point-kinetics block, naming `src`, `births`
and `nu_lower/upper`, which this case lacks; a choice made in the tool;
the addendum names neither copying nor dropping it; `case.json`
records it in `left_out`).

One owner decision changed the addendum's case before any
run (owner, 2026-11-11, option C). Original: the case copies R1's
`lambda_conventions` entry (`eigen_variant: two_moment`) without the
variant it names, and `config.load_tfm_case` refuses it (exit 2); the
tool stopped before any run. Decision: drop `lambda_conventions` from the
case. R1 r2 holds that check, and V4 ties the new run to r2. The
alternative, keeping the two_moment variant, was declined. No kernel
had been compared; this is a pre-results change, not a refined rule.
The file loads with `config.load_tfm_case`; `case` checks it and
records its sha256.

### 15.4 What is reported

`theta` is the surrogate value and `ref` the TFM replica mean
(`stats_K_mean`); `h` is the TFM band half-width (`stats_band_half_width`).
`g = ln|theta/ref|` and `phi = angle(theta/ref)` (`complex_error`,
abs-max denominators). Readings are reported, never judged.

The core set is layers 3-9, fixed before any number: each holds at
least 1e-2 of the TFM mean static production. It gives 49 layer pairs
(7 diagonal, 42 off-diagonal) plus the whole-core pair. Pairs on
layers 0-2 are computed and listed but not counted.

| item | content |
| --- | --- |
| R-a | per pair and decade band (`DEFAULT_BANDS`, closed intervals): "within 2 % and 0.02 rad" when max abs g and max abs phi are both <= 2e-2; else "within 10 % and 0.1 rad" when both <= 1e-1; else "differs" with exp(max abs g) and max abs phi; a NaN (ref = 0) is "differs", counted apart |
| R-b | "inside the TFM band" when `abs(theta - ref) <= h` at every point of the band, with the maximum of that ratio |
| R-c | per detector, abs-max over band and core modes of `abs(theta - ref)`, over the abs-max of `ref` |
| R-d | per decade, the core pairs in each R-a class and inside the band, diagonal and off-diagonal apart, for `K / R_d0` and for `K` |
| R-e | R-a and R-b for the 7 diagonal core pairs with the direct term removed on both sides |
| R-f | band flags stated with every reading (below) |
| R-g | Hotelling T2 per core pair at the 13 `GATE_OMEGA`, R = 5 replicas: reported only (`GATE_MIN_REPLICAS` = 10) |
| R-h | R-c and R-d for the CASMO-4 and CASMO-8 plane sets and P4b's record surrogate (history; OQ-74) |

R-f flags: 1e-2 to 1e-1 rad/s is below the surrogate's verified
band; 1e3 to 1e4 rad/s is above the surrogate's K1 band; 1 to 10 rad/s
has a reported K1 error and no bound. A class finer than the
surrogate's own K1 error in that band is so marked.

### 15.5 Validity checks

Only these are judged. A failure writes the record with no readings
and stops for the owner (exit 1 for a failed V1 to V6 or the run
budget; a V0 mismatch is a refusal, exit 2).

1. V0 pins: every input sha256 (P4c4's `k1.json`, the R1 config, R1
   r2's `tfm_kernel.npz`, the TFM run's own manifest hash and case
   hash) matches. `case` pins the R1 config; `compare` does not reopen
   it and checks only the case directory's `case_sha256` against the
   TFM run's and the case manifest's. The plane sets and the record
   kernels are pinned by
   `surrogate`, which refuses a record kernel that is not the forward
   route on the m = 8 mesh with the per-leg sha256. `compare` re-checks
   each surrogate kernel's sha256 against `surrogate.json` and its set
   sha256, requires the forward route and m = 8, and requires each
   set's stored V1 record-kernel sha256 to equal the pin for its leg.
   It does not reopen the plane-set or record-kernel files.
2. V1 (`surrogate`): at the 9 omegas the record grid shares with the
   run grid, the recomputed CASMO-2 block is within 1e-10 of its
   record (abs-max per detector over modes, each leg against its own
   record leg) and R0 within 1e-14 relative.
3. V2 (`surrogate`, again in `compare` from the stored arrays):
   `D_S[d, d] = R0[d]` within 1e-13 relative for layers, off-diagonal
   layer pairs exactly 0, `D_S[d, slab] = R0[d]` within 1e-13.
4. V3: `run_tfm` exit 0. Exit 1 caused only by `kernel_check` on layer
   observables, with (production, nu) inside its bands, proceeds and
   is reported (OQ-73). Any other failure stops.
5. V4: per replica, whole-core (production, nu) within 1e-8 relative
   (abs-max over omega) of R1 r2, and `static_production_per_bin` within
   1e-12 relative. Since `49ce91c` the operator refines the Perron
   vector by default, so a rerun is not bitwise R1 r2.
6. V5: the surrogate's layer production shares agree with the TFM
   mean layer shares within 2e-2 of the largest share.
7. V6: `check_grids` passes, the TFM omega equals `REPORTING_OMEGA`,
   and the surrogate omega equals the TFM's, bitwise.

The tool also judges the run budget (TFM wall time up to 3 h and
peak RSS up to 16 GB, the addendum's stop conditions).

### 15.6 Judgment calls left open by the addendum

The owner accepted three calls (2026-11-11) that the addendum left
open:

1. R-e uses K's band half-width `h` for both parts.
2. R-f takes the surrogate's per-decade K1 error from P4c4's `k1.json`
   (m = 8, the maximum over routes of both error measures); the
   decade 1e3 to 1e4 rad/s has no K1 value.
3. V3 counts `production_own/nu` as a whole-core observable, so
   OQ-73 cannot excuse a `kernel_check` failure on it. The rule the
   tool applies: an observable is a layer observable when its
   detector or its mode id ends in `_L<digit>`, so `production_L3/nu`
   can be excused.

### 15.7 Limits

1. The comparison is static-input common cause: agreement shows the
   two reductions of one model agree, not that either matches a
   reactor.
2. The TFM side has R = 5 replicas, so band widths and the Hotelling
   statistic are reported, not judged.
3. The surrogate's verified frequency band does not cover the full
   grid (R-f), and the case drops the `lambda_conventions` check
   (15.3).
4. The tool needs the pinned private records under `00runs/`; the
   default suite checks it on synthetic arrays, with opt-in tests on
   the records.
5. The runs of record, the validity results, and every reading are
   in sections 15.8 to 15.11 (P9b).

### 15.8 The runs of record (P9b)

The record is `00runs/wp2_surrogate/2026-11-12/p9/` (`manifest.json`
sha256 `1f73f3dd`; `run_record.json` sha256 `33986aef`), written by the
tool at `tools/surrogate_tfm.py` (sha256 `ea40c9cd`) from master
`a26c1ea` with no code change; the record logs a no-fire cross-run
(`logs/p9b-cross.cross.json`, trigger none). It holds `case/`,
`tfm_layers/` (the `run_tfm` output), `surrogate/{native,haswell}/`, and
`compare/{native,haswell}/`. Source of every number below: the files
`compare/native/compare.json` and `compare.npz`, `run_record.json`, and
`logs/walls.txt`, except where a sentence says otherwise.

Judgment calls of the run (items 1 to 3 are the record's
`judgment_calls`; items 4 and 5 are the run choices in `placement` and
`tfm_layers`):

1. The record root is `p9/`, as the card fixes.
2. `compare` ran once per leg, into `compare/native` and
   `compare/haswell`, where the card names one `compare/`. The native
   leg is primary. The two legs give the same R-d class counts, and
   their surrogate values differ by at most 3.0e-12 relative
   (`run_record.json`, `primary`).
3. The Haswell leg ran on owl with `OPENBLAS_CORETYPE=Haswell`; the
   card names no worker leg. V1 ties each leg to P4c4's owl record for
   the same leg.
4. The surrogate legs ran at 6 threads, as in P4c4, and the TFM run at
   12, as in R1 r2.
5. The TFM run took 4309.4 s (`run_record.json`, `tfm_layers`) against
   the addendum's estimate of 0.5 h (1800 s), inside the 3 h stop; its
   peak resident memory was 4.388e9 B, inside 16 GB.

Validity checks V0 to V6 and the run budget pass on both legs
(`validity` in `run_record.json`):

| check | bound | measured (native; Haswell where it differs) |
| --- | --- | --- |
| V0 pins | every sha256 matches | holds |
| V1 recompute against the record | 1e-10 abs-max; R0 1e-14 relative | 1.84e-15 at 9 common omegas; R0 0.0 |
| V2 direct term | 1e-13 relative; off-diagonal exactly 0 | 2.88e-16 (Haswell 3.02e-16); 0.0 |
| V3 `run_tfm` | exit 0 | exit 0, all nine verification items true |
| V4 against R1 r2 | K 1e-8 relative; production per bin 1e-12 | 4.22e-15; 2.52e-15 |
| V5 layer shares | 2e-2 of the largest share | 4.88e-3 |
| V6 grid | `check_grids`; bitwise equal | holds; max relative difference 0.0 |
| run budget | wall time up to 3 h; resident memory up to 16 GB | 4309.4 s; 4.388e9 B |

V5 for the reported sets is 5.69e-3 (CASMO-4), 7.13e-3 (CASMO-8), and
1.72e-2 (P4b's record surrogate), all inside the bound
(`validity.V5.reported`). The TFM mean layer shares of production, the
denominator of V5, are 2.91e-4, 8.25e-4, 2.14e-3, 0.0610, 0.154, 0.192,
0.196, 0.184, 0.133, and 0.0763 for layers 0 to 9 (`compare.npz`,
`P_T_layer_share`), the set the addendum fixed the core set from.

### 15.9 Readings: the primary surrogate (CASMO-2, m = 8)

Everything here is reported, not judged. The wording is fixed: a
common-cause comparison of two reductions of one CE model; not a
validation; static agreement is not dynamic agreement. The class names
are R-a's. Whole-core `K` and `K / R_d0` coincide because the
whole-core steady production is 1 on both sides, so the whole-core
rows serve for both. Bands are the decade bands of `DEFAULT_BANDS`; the
decade edges at 0.1, 1, ... belong to both neighbors, so a point at an
edge counts in both.

The whole-core pair (slab mode 32 against `nu`, detector 21 against
`production`), `K / R_d0`:

| band (rad/s) | R-a class | exp(max abs g) | max abs phi (rad) | max abs diff / h |
| --- | --- | --- | --- | --- |
| 1e-2..1e-1 | differs | 1.108 | 0.00219 | 8.31 |
| 1e-1..1e0 | differs | 1.107 | 0.0133 | 8.26 |
| 1e0..1e1 | differs | 1.105 | 0.117 | 11.6 |
| 1e1..1e2 | differs | 1.581 | 0.467 | 49.6 |
| 1e2..1e3 | differs | 2.531 | 0.463 | 224 |
| 1e3..1e4 | differs | 2.667 | 0.438 | 770 |

At single grid points (`compare.npz`, arrays `casmo-2__theta_own` and
`tfm_mean_own`, element 10, 10), `abs(theta/ref)` is 1.108 at
0.01 rad/s, 1.105 at 1 rad/s, 0.633 at 100 rad/s, and 0.506 at
1e4 rad/s, against a TFM band half-width of 1.30 %, 1.29 %, 1.04 %,
and 0.078 % of `abs(ref)` (`tfm_h_own`). These four values are read
from the arrays and are not tabulated in `compare.json`. The record
does not explain the change from above to below 1; this section does
not.

The 49 core pairs (layers 3 to 9), `K / R_d0`; the counts are
"within 2 % and 0.02 rad" / "within 10 % and 0.1 rad" / "differs" (R-d).
The `K` counts are the same in every band.

| band (rad/s) | diagonal (7 pairs) | off-diagonal (42 pairs) | inside the TFM band |
| --- | --- | --- | --- |
| 1e-2..1e-1 | 0 / 3 / 4 | 0 / 18 / 24 | 0 of 49 |
| 1e-1..1e0 | 0 / 3 / 4 | 0 / 18 / 24 | 0 of 49 |
| 1e0..1e1 | 0 / 0 / 7 | 0 / 0 / 42 | 0 of 49 |
| 1e1..1e2 | 0 / 0 / 7 | 0 / 0 / 42 | 0 of 49 |
| 1e2..1e3 | 0 / 0 / 7 | 0 / 0 / 42 | 0 of 49 |
| 1e3..1e4 | 0 / 0 / 7 | 0 / 0 / 42 | 0 of 49 |

No core pair is inside the TFM band (R-b) in any decade, for `K` or
`K / R_d0`. The pairs that are inside the band (pair keys
detector/mode) have a mode or detector in layers 0 to 2, outside the
core set; for `K / R_d0` they are pairs 2/0 to 9/0, all on the layer-0
mode, and for `K` they include 1/1, 2/1, 2/2, 2/4, and 2/5. There are
15 of 606 pair-band entries for `K / R_d0` and 38 for `K`.

Ranges over all core pairs of each kind, by band (`K / R_d0`; diagonal:
exp(max abs g), max abs phi, max abs diff / h; off-diagonal: the first
two):

| band (rad/s) | diagonal | off-diagonal (exp(max abs g), max abs phi) |
| --- | --- | --- |
| 1e-2..1e-1 | 1.03 to 1.45; 0.0034 to 0.039 rad; 1.8 to 19 | 1.03 to 1.46; 0.0004 to 0.014 rad |
| 1e-1..1e0 | 1.02 to 1.39; 0.014 to 0.043 rad; 1.7 to 18 | 1.03 to 1.47; 0.0087 to 0.022 rad |
| 1e0..1e1 | 1.02 to 1.30; 0.106 to 0.115 rad; 7.0 to 16.6 | 1.02 to 1.48; 0.117 to 0.119 rad |
| 1e1..1e2 | 1.33 to 1.71; 0.37 to 0.44 rad; 23 to 58 | 1.37 to 1.71; 0.46 to 0.49 rad |
| 1e2..1e3 | 1.63 to 2.47; 0.33 to 0.43 rad; 32 to 130 | 1.83 to 2.76; 0.46 to 0.49 rad |
| 1e3..1e4 | 1.43 to 2.41; 0.17 to 0.35 rad; 74 to 137 | 2.37 to 6.93; 0.11 to 0.49 rad |

The ranges include the pairs classed "within 10 % and 0.1 rad", so the
low bands start below 1.1.

R-c, the per-detector abs-max error over the band and the core modes,
on the TFM side's denominator (`K / R_d0`; the range is over the seven
core layers, the slab detector in parentheses): 0.122 (0.108) at
1e-2..1e-1, 0.120 to 0.124 (0.107) at 1e-1..1e0, 0.120 to 0.128 (0.130)
at 1e0..1e1, 0.430 to 0.445 (0.421) at 1e1..1e2, 0.530 to 0.548
(0.518) at 1e2..1e3, and 0.586 to 0.649 (0.608) at 1e3..1e4. For `K`
the largest core value per band is 0.136, 0.138, 0.140, 0.445, 0.548,
and 0.646.

R-e, the diagonal response part (direct term removed on both sides,
`h` of `K` unchanged): all seven diagonal pairs are classed "differs"
at 1e0 and above; in the two lowest decades three are "within 10 % and
0.1 rad" and four "differs", the same split as with the direct term.
None is inside the band. The ranges of exp(max abs g) are 1.03 to
1.45 (1e-2..1e-1), 1.02 to 1.35 (1e0..1e1), 1.31 to 1.71 (1e1..1e2),
1.98 to 2.74 (1e2..1e3), and 2.39 to 3.63 (1e3..1e4).

R-f, the band flags attached to every reading: 1e-2 to 1e-1 rad/s is
"below the surrogate's verified band (K1 at Omega_DC up to 2.15e-2)";
1e0 to 1e1 rad/s carries "K1 reported 4.24e-3, no bound"; 1e3 to
1e4 rad/s is "above the surrogate's K1 band (Omega_G ends at 1e3)". The
surrogate's own K1 error per decade (`k1_per_band`, from P4c4's
`k1.json`) is 2.15e-2, 6.59e-3, 4.24e-3, 3.91e-3, 2.46e-3, and 1.26e-3
for the six decades in order; no core pair of the primary surrogate is
in the 2 % class, so no class is marked finer than K1.

R-g, Hotelling T2 per core pair at the 13 `GATE_OMEGA` points, R = 5
(critical value 471): reported only, as the record states (R < 10; the
replica covariance leaves out shape noise). At the 13
points the per-pair maximum T2 (`gate_T2_max`) runs from 1.26e5 to
1.59e6 (`K / R_d0`, 49 pairs), and the pairs exceed the critical value
at 9 to 13 of the 13 points. The maximum over all 61 grid points
(`T2_max_all`) runs from 1.27e5 to 1.85e7.

The kernel-form spread is reported from R1 r2's `tfm_kernel.npz`
(`00runs/tfm_c/2026-10-09/p7c-r1/r2/R1/tfm_kernel.npz`, sha256
`67a2222c4b6c32b21370506e899311d89e2a1db486023aa6cf0671bce13c0198`),
key `systematic_kernel_form_per_omega_rel_absmax`. `tfm_exports.py:1379-1380`
writes the key as `systematic_<id>_per_omega_rel_absmax` from
`systematic_spread(...)['variants'][v]['per_omega_rel_absmax']`: per
omega, the maximum over detectors and modes of `abs(K_v - K_ref)`,
divided by `max abs(K_ref)` at that omega (an abs-max denominator), for
each variant v against the reference (here the primary kernel). The
array has
shape (4, 61), one row per kernel-form variant in the config's order
`binned`, `binned_shift`, `two_moment`, and `exponential`, over the 61
points of `REPORTING_OMEGA`; the row maxima are 8.033e-3, 5.204e-3,
3.342e-2, and 4.043e-2.

The maximum is attained at detector `production` (the whole-core
detector) at every point, at mode `nu`, `src`, or `nu_upper` depending
on the variant and the point. At the whole-core pair (detector
`production`, mode `nu`) the four variants reach at most 7.981e-3,
5.170e-3, 3.320e-2, and 4.017e-2. The first row (`binned`), 6
significant digits:

| omega (rad/s) | rel absmax | omega (rad/s) | rel absmax |
| --- | --- | --- | --- |
| 0.01 | 6.20195e-06 | 0.0125893 | 6.44591e-06 |
| 0.0158489 | 6.77256e-06 | 0.0199526 | 7.20198e-06 |
| 0.0251189 | 7.76073e-06 | 0.0316228 | 8.48049e-06 |
| 0.0398107 | 9.38739e-06 | 0.0501187 | 1.0496e-05 |
| 0.0630957 | 1.18069e-05 | 0.0794328 | 1.33176e-05 |
| 0.1 | 1.50409e-05 | 0.125893 | 1.70171e-05 |
| 0.158489 | 1.9316e-05 | 0.199526 | 2.20374e-05 |
| 0.251189 | 2.53236e-05 | 0.316228 | 2.9372e-05 |
| 0.398107 | 3.4436e-05 | 0.501187 | 4.08147e-05 |
| 0.630957 | 4.88526e-05 | 0.794328 | 5.89657e-05 |
| 1 | 7.16832e-05 | 1.25893 | 8.76825e-05 |
| 1.58489 | 0.00010781 | 1.99526 | 0.000133109 |
| 2.51189 | 0.000164882 | 3.16228 | 0.0002048 |
| 3.98107 | 0.000255021 | 5.01187 | 0.000318298 |
| 6.30957 | 0.000398082 | 7.94328 | 0.000498645 |
| 10 | 0.00062524 | 12.5893 | 0.000784287 |
| 15.8489 | 0.000983539 | 19.9526 | 0.00123215 |
| 25.1189 | 0.00154051 | 31.6228 | 0.00191957 |
| 39.8107 | 0.00237924 | 50.1187 | 0.00292552 |
| 63.0957 | 0.0035558 | 79.4328 | 0.00425339 |
| 100 | 0.00498371 | 125.893 | 0.00569677 |
| 158.489 | 0.00633833 | 199.526 | 0.00686542 |
| 251.189 | 0.00725683 | 316.228 | 0.00751287 |
| 398.107 | 0.00764848 | 501.187 | 0.00768742 |
| 630.957 | 0.00766165 | 794.328 | 0.00761297 |
| 1000 | 0.00758647 | 1258.93 | 0.00760904 |
| 1584.89 | 0.00769918 | 1995.26 | 0.00782527 |
| 2511.89 | 0.00794638 | 3162.28 | 0.00800861 |
| 3981.07 | 0.00803301 | 5011.87 | 0.00800044 |
| 6309.57 | 0.00787638 | 7943.28 | 0.00766491 |
| 10000 | 0.00740464 | | |

### 15.10 Readings: the other surrogates (R-h)

The sensitivity sets are CASMO-4 and CASMO-8 (P4c3 plane sets), and P4b's
record surrogate (history). `K / R_d0`, summed over the 49 core pairs
and printed as "within 2 %" / "within 10 %" / "differs" (inside the TFM
band) per band; the "within 10 %" count excludes the "within 2 %" one. From
1e0..1e1 upward all 49 pairs are "differs" in every set, with none
inside the band.

| set | 1e-2..1e-1 | 1e-1..1e0 | whole-core class (all bands) |
| --- | --- | --- | --- |
| CASMO-4 | 14 / 14 / 21 (7) | 12 / 14 / 23 (6) | "within 10 % and 0.1 rad" in the two lowest decades, else "differs" |
| CASMO-8 | 14 / 14 / 21 (12) | 14 / 11 / 24 (6) | as CASMO-4 |
| P4b record | 0 / 28 / 21 (0) | 0 / 28 / 21 (0) | "differs" |

In the 1e-2..1e-1 band the primary set's K1 error is 2.15e-2 (R-f), and
K1 was not measured for CASMO-4 and CASMO-8. The 14 core pairs "within
2 %" in that band for each of them are a class finer than the primary
set's K1 error there, and that error is the nearest available estimate;
read them with that flag (R-f).

R-c (core maximum, `K / R_d0`) for the three sets is 0.097 to 0.141 at
1e-2..1e1, 0.436 to 0.445 at 1e1..1e2, 0.538 to 0.550 at 1e2..1e3,
and 0.644 to 0.655 at 1e3..1e4. The primary set gives 0.122 to 0.128,
0.445, 0.548, and 0.649 in the same bands.

### 15.11 What the record does and does not say

1. The layer production shares agree statically (V5, 4.88e-3 of the
   largest share), but static agreement is not dynamic agreement: from
   1e0..1e1 rad/s upward no core pair is within 10 % and 0.1 rad, and
   in each of the two lowest decades 21 of 49 are (3 diagonal, 18
   off-diagonal), none within 2 %.
2. The large differences (whole core 1.108 in the ratio at 0.01 rad/s,
   0.633 at 100 rad/s) lie entirely in the point-kinetics parameters
   beta_eff and Lambda, which are importance-weighted quantities by
   definition. Matching beta_eff alone (the TFM operator's, 0.0071711,
   is 1.1094 times the surrogate's 0.0064639) brings the whole-core
   ratio within 3.704e-3 of 1 on [0.01, 1] rad/s (criterion C-i,
   1.3e-2); it does not do so above that band (at 10 rad/s the
   deviation is 1.72e-2). Matching beta_eff and Lambda (the TFM's is
   51.711 us, the surrogate's 125.058 us, a factor of 2.4184) brings the
   ratio within 1.2132e-2 of 1 on [0.01, 316.2] rad/s (criterion C-ii,
   1.3e-2; largest at 199.5 rad/s, 8.7e-4 below the bound). Three
   readings bear on the cause of the parameter differences; (c) was
   extended by the later records named there. (a) The surrogate's delayed neutrons carry the prompt
   spectrum, and its beta_eff equals its production-weighted beta
   within 2.6e-5 relative. (b) The CASMO-4 and CASMO-8 sets, with a
   distinct delayed spectrum, give beta_eff 0.0066707 and 0.0066734, a
   factor of 1.032 of the 1.109: the delayed spectrum accounts for about
   30 % of the beta gap on a logarithmic scale. (c) The remaining factor
   of about 1.075 (1.070 to 1.078 by family after the CASMO-4 and
   CASMO-8 share; the total gap, `f_i`, is 1.1092 to 1.1096), and the
   factor of 2.418 in Lambda, were not attributed when P9c was
   recorded (owner ruling 2026-11-30, "Narrow reading; attribute
   later"; the original wording is in 15.12, "Outcome rules"). They are
   attributed here from two later records, under the owner ruling of
   2026-12-01 ("Also build the x-z confirming test"); this is a later
   reading, not part of P9c's preregistered rule. The beta gap left
   after the delayed spectrum is mostly radial core-to-reflector
   leakage by birth energy: the radial factor is 1.0571 (se 0.0054)
   of the gap 1.0750 (se 0.0069), 0.767 of its logarithm; the axial
   factor 1.0108 (se 0.0071) and the multigeneration factor 1.0059
   (se 0.0023) carry 0.149 and 0.081; the axial factor lies 1.5 se and
   the multigeneration factor 2.6 se from 1, and the axial share is
   not separated from zero (15.13.5). The Lambda factor of 2.4184 (se 0.0021) is
   mainly F3 = 2.424 (se 0.0053), the fission-free population in the
   reflector counted at plane-average importance, with F3a = 2.487
   (se 0.0073) carrying 1.032 of its logarithm, offset by F1 = 0.899
   (-0.120) and F3b = 0.952 (-0.055) and raised by F4 = 1.108
   (+0.116). Both come from homogenizing
   each plane over the whole slice, which makes the 1-D importance
   radially flat. The x-z surrogate, which resolves x only, recovers
   f_beta = 0.2709 (se 0.0240) and f_Lambda = 0.3985 (se 5.3e-4) of
   the logarithmic gaps, inside the preregistered band [0.25, 0.75]
   for one of two transverse directions (15.14.5). f_beta lies 0.021
   above the lower edge 0.25, less than one se; both f lie below the
   predicted ranges (0.38 to 0.49, 0.42 to 0.63). The y direction's
   share is gamma_T/gamma_xz = 1.0546 and Lambda_xz/Lambda_T = 1.691.
   The axial and multigeneration parts are not isolated from the y
   direction. The
   statement is a common-cause comparison of reductions of one CE
   model, not a validation, and the x-z surrogate is a diagnostic. The
   counterfactuals are diagnostics: the surrogate of record is
   unchanged. Above 316.2 rad/s the residual is
   open (15.12): the ratio with both matched reads 0.937 at 1e3 rad/s
   and has its minimum 0.831 at 5012 rad/s.
3. The lowest decade is below the surrogate's verified band, and the
   1e3..1e4 decade is above its K1 band; the readings there carry the
   flags of 15.9.
4. The TFM side has R = 5 replicas, and the band half-width `h` is
   the TFM's own estimate; the Hotelling statistic is reported only.
5. The comparison does not test either model against a reactor. The two
   share the CE deck and the nuclear data.

### 15.12 Counterfactual kernels: beta_eff and Lambda (P9c)

Card TASK-20261015-01, addendum 2026-11-30 (P9c; `tools/surrogate_tfm.py
counterfactual`, tool commit `405bd327`, branch `wp2-p9c`). Section 15.11,
item 2, leaves the large differences of the whole-core pair without a
cause. The owner ruled on 2026-11-30 that the diagnosis is recorded: two
modified surrogate runs, opt-in, with the default path of the tool
unchanged and the surrogate of record unmodified and independent of them.
Sections up to "What remains open" give the method and the criteria
as fixed before any run; the readings of P9c2 follow them (readings,
below). The comparison stays a common-cause comparison of two reductions of
one continuous-energy model, not a validation.

**Reductions.** For a surrogate state (the base set or a counterfactual),
let `x0 = (phi0, C0)` be the static flux and precursor state, `psi0` and
`psi0_C` the adjoint densities of the state (`StaticState`, normalized so
that `<psi0, F x0> = 1` with `F = -B/k_FV`), `ns` the critical
`nu_sigma_f`, and `<.,.>` the inner product weighted by the cell width and
summed over groups. With `beta_ih` the delayed fraction of family `i`
born from group `h`, `chi_p` the prompt and `chi_d,i` the delayed
spectrum:

1. `N = <psi0, chi_p (1 - B_h) ns phi0> + sum_i <psi0_C,i, beta_i . ns
   phi0>`, with `B_h = sum_i beta_ih`. It is computed and never assumed
   to be 1.
2. `beta_eff,i = <psi0_C,i, sum_h beta_ih ns_h phi0_h> / N`, the
   operator form, the analogue of the TFM operator's
   `psi^T G_f x0 / k` (`tfm/compare.py`, `pk_parameters_tfm_own`). The
   cross-form `beta_eff,i^chi = <psi0, chi_d,i sum_h beta_ih ns_h phi0_h>
   / N` uses the delayed spectrum and the neutron adjoint; the two agree
   when the state is the exact adjoint of the discrete operator.
3. `Lambda = <psi0, phi0 / v> / N`, with the per-cell `v` of the
   plane set; its share by group is reported.

Both are adjoint-weighted (importance) reductions, as the TFM
operator's `beta_f` and `Lambda_c` are, so the two sides are compared in
one definition. The production-weighted beta, `chi_delayed` and the
distinct `chi_prompt` columns are reported beside them.

**Targets.** `beta_T,i` is the mean over the five replicas of the TFM
operator's `beta_by_family[i]`, `Lambda_T` the mean of its `Lambda_c_s`
(both in `tfm_layers/manifest.json`, `operators.primary.per_replica`),
and `lambda_T,i` the mean of the exports' `decay_constant_per_s`. The
IFP estimates of the same five exports (`pk_parameters_ifp`) are
reported with their replica mean and sample standard error, and enter
only the analytic point-kinetics variants (below).

**Counterfactuals.**

1. (i) beta matched: `f_i = beta_T,i / beta_eff,i(base)` and
   `beta -> beta f_i` for family `i` in every fissioning group. The
   prompt part follows as `1 - sum_i beta_ih` inside the operator and is
   not scaled separately; `chi_delayed`, `lambda`, `nu_sigma_f`, and `v`
   are not touched. The beta scale changes only the share of delayed
   births, never their number per fission. It leaves the static state
   unchanged when `chi_delayed` equals `chi_prompt`, since the group
   distribution of the births is then kept: CASMO-2 and the P4b record
   set have both spectra [1, 0] (a scale matching the P4b beta_eff moves
   k by 2.8e-13, review r02 of P9c1, `c4_statics.py`, scratch, not of
   record). Where they differ (CASMO-4 and CASMO-8) the scale moves k by
   1.6e-5 and one step misses the target by -1.7e-5, the same reading.
   The counterfactual kernels are built for CASMO-2 only by the scope
   choice of OQ-86; the other sets, the P4b record set included, are
   reported as reductions without kernels.
2. (ii) beta and Lambda matched: `g = Lambda(i) / Lambda_T` and
   `v -> v g` uniformly over groups and regions, so every `1/v` is
   divided by `g`. The velocity does not enter the steady block, so the
   static state of (ii) equals that of (i).

Each set is a validated `dataclasses.replace` copy; nothing under
`src/` changes. The forward `m = 8` kernel of each state is computed on
the omega grid of the TFM run with the record kernel's `model_error`
labels, as for `surrogate`.

**Readings (definitions).** Per omega, for the whole-core pair in the own
normalization (`K / R_d0`): the modulus ratio `r = |theta|/|ref|` and the
phase `angle(theta/ref)` against the TFM mean `ref`; the seven diagonal
core layer pairs the same way; the fraction of the departure removed,
`(r_rec - r_cf)/(r_rec - 1)`. Table omegas are located on the run grid by
value (relative 1e-12), never by index. Reductions of the CASMO-4,
CASMO-8, and P4b record sets are reported without kernels.

**Point kinetics.** The transfer function is the TFM's form,
`compare.pk_transfer('production_scaling', 'production')`,
`(1 + s Lambda)/D(s)`, never `1 + 1/D`. It is evaluated for the base
and the two counterfactuals (their `beta_eff`, `lambda`, `Lambda`), the
TFM operator (`beta_T`, `lambda_T`, `Lambda_T`), the IFP side, and two
analytic variants of the surrogate with the IFP beta, and with the IFP
beta and Lambda. Each side's self error `|K|/|PK| - 1` and each ratio
`|PK_S|/|PK_T|` are reported. Above 316.2 rad/s every value is reported
with no criterion.

**Checks and criteria (fixed before the runs; edges inclusive).**

| id | item | bound |
| --- | --- | --- |
| V-c0 | pins of the P9 record and its sub-records | sha256, else exit 2 |
| V-c1 | `abs(N - 1)` for base, (i), (ii) | 1e-12 |
| V-c2 | operator and cross forms of beta_eff, relative to the largest | 1e-8 |
| V-c3 | (i), (ii) beta_eff,i against beta_T,i; (ii) Lambda against Lambda_T; (i) Lambda against base | 1e-10 relative |
| V-c4 | statics: (i) against base, k; phi0, psi0 | 1e-10; 1e-9 |
| V-c4 | statics: (ii) against (i), k, phi0, psi0 | 1e-14 |
| V-c5 | Haswell against native leg, r and phi, 61 omegas | 1e-9 |
| C-0a | base kernel, theta, and ref equal P9's of the leg bit for bit | exact |
| C-i | `abs(r_i - 1)`, native leg, 21 grid points in [0.01, 1] rad/s | 1.3e-2 |
| C-ii | `abs(r_ii - 1)`, native leg, 46 points in [0.01, 316.2] rad/s | 1.3e-2 |

The tolerance 1.3e-2 is the TFM's own relative band half-width on this
pair at or below 10 rad/s, applied as a fixed practical tolerance on the
modulus ratio and not as a z-test. It was set with the scratch numbers
of the diagnosis known (not of record); a failure at the upper end of
the C-ii range stops for the owner and the tolerance is not widened.
The phase is reported, not judged. The default-path check C-0b (the
`case`, `surrogate`, and `compare` outputs of the P9c head bitwise equal
to P9's, except the recorded `seconds` and the surrogate path fields)
is run with the records.

**Outcome rules, fixed in advance.** C-i and C-ii both pass: the cause is
stated as the delayed-neutron spectrum and importance in the reduction,
for beta_eff, and the flux-weighted `1/v` of the whole slice, for
Lambda, as adjoint effects of the reduction. C-i passes and C-ii fails:
the beta cause is stated for 0.01 to 1 rad/s and the Lambda part only as
the point-kinetics reading, and the owner decides. C-i fails: no cause
is stated. The counterfactuals are diagnostics; the surrogate of record
is unchanged.

Post-results decision (owner, 2026-11-30, "Narrow reading; attribute
later"). The original rule for the case that C-i and C-ii both pass
named the delayed-neutron spectrum and importance (beta_eff) and the
flux-weighted `1/v` (Lambda) as the cause. After the results, in which
the CASMO-4 and CASMO-8 spectra recover a factor of 1.032 of 1.109 of
the beta gap, the owner narrowed the statement to the sufficiency of the
two parameters, with the delayed spectrum accounting for about 30 % of
the beta gap and the rest unattributed (readings, item 6). The original
rule was preregistered; the narrow reading is not a refinement of it
that the card fixed in advance. Declined: "Narrow, and attribute first"
(holding P9c3 until the attribution) and "Keep the original reading".

**What remains open above 1e3 rad/s.** The record reports r_ii, the
phase, and both sides' self errors there without a criterion. Explaining
that residual would need the surrogate kernel verified above the K1 band
(15.9, R-f), the TFM kernel's departure from its own point-kinetics form
attributed on a mesh series, and, if the spatial shape matters, an
importance-weighted inverse speed per plane.

**Readings (P9c2; runs of record, 2026-11-30).** Every value below is from
the record `00runs/wp2_surrogate/2026-11-30/p9c/` (manifest sha256
`681eadfa`, 73 files; `run_record.json` `5da846e9`), on owl at six threads,
at master `2b27ebc2` (`head`, no tracked change), `tools/surrogate_tfm.py`
sha256 `b520f59c`, driver hashed before the run (`driver/SHA256SUMS`). Keys
are those of `counterfactual/native/counterfactual.json` unless a file is
named; the Haswell leg is `counterfactual/haswell/`
(`OPENBLAS_CORETYPE=Haswell`). Every criterion passes on both legs: C-0b,
V-c0 to V-c5, C-0a, C-i, C-ii (`run_record.json`, `passed`).

1. The reductions (`reductions`, `targets`, `ifp`, `reported_sets`).
   `N` differs from 1 by at most 2.2e-16 (V-c1, 1e-12); the operator
   and cross forms of beta_eff differ by 4.80e-10 relative to the
   largest family (V-c2, 1e-8). The IFP columns are the replica mean of
   the five exports, with the standard error of the mean.

| Set | beta_eff | Lambda (us) |
| --- | --- | --- |
| base (CASMO-2, of record) | 0.0064639 | 125.058 |
| (i) beta matched | 0.0071711 | 125.058 |
| (ii) beta and Lambda matched | 0.0071711 | 51.711 |
| TFM operator (`targets`, five replicas) | 0.0071711 | 51.711 |
| IFP (`ifp`; standard errors 9.89e-5, 0.303 us) | 0.0070704 | 50.699 |
| CASMO-4 (`reported_sets`; no kernel) | 0.0066707 | 125.382 |
| CASMO-8 (`reported_sets`; no kernel) | 0.0066734 | 124.454 |
| P4b record set (`reported_sets`; no kernel) | 0.0064635 | 123.198 |

   The scales are `f_i` = 1.1094, 1.1092, 1.1094, 1.1095, 1.1094, 1.1096 for
   the six families and `g` = 2.4184 (`scale`). The base `beta_eff` agrees
   with its production-weighted value (0.0064637) within 2.6e-5 relative
   (`reductions.base`). Group 2 carries 0.9809 of the base Lambda
   (`Lambda_share_by_group`). V-c3: the matched values agree with the
   targets within 2.6e-13 (beta_eff) and 1.3e-16 (Lambda); (i) keeps the
   base Lambda within 2.9e-14. V-c4: (i) against the base moves `k` by
   2.6e-13 relative (bound 1e-10), `phi0` by 1.1e-11 and `psi0` by 6.4e-12
   (1e-9); (ii) against (i) is 0.0 (1e-14), as the velocity does not enter
   the steady block.

2. The ratios of the whole-core pair (own normalization, `K / R_d0`)
   at the table omegas (`table`). `r_base` is the record's ratio of
   15.9, reproduced bitwise (C-0a). "Removed" is the fraction of the
   departure `(r_base - r_cf)/(r_base - 1)`; where `|r_base - 1|`
   is small (25.12 and 31.62 rad/s, values 8.257, -2.230) the quotient
   is not informative. `h` is the TFM's relative band half-width
   (`h_rel`). The phase is reported, not judged.

| omega (rad/s) | r_base | r_i | r_ii | removed (i) | removed (ii) | phi_ii (rad) | h (TFM) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.01 | 1.1078 | 0.9989 | 0.9998 | 1.011 | 1.002 | -0.0000 | 0.0130 |
| 0.1 | 1.1069 | 0.9981 | 0.9997 | 1.018 | 1.002 | -0.0001 | 0.0129 |
| 1 | 1.1046 | 0.9963 | 0.9996 | 1.035 | 1.004 | -0.0000 | 0.0129 |
| 3.162 | 1.1017 | 0.9942 | 0.9996 | 1.058 | 1.004 | 0.0000 | 0.0129 |
| 10 | 1.0858 | 0.9828 | 0.9997 | 1.200 | 1.004 | 0.0002 | 0.0128 |
| 25.12 | 1.0100 | 0.9276 | 1.0003 | 8.257 | 0.967 | 0.0003 | 0.0127 |
| 31.62 | 0.9677 | 0.8958 | 1.0008 | -2.230 | 1.024 | 0.0003 | 0.0125 |
| 100 | 0.6326 | 0.6177 | 1.0075 | -0.041 | 1.020 | -0.0048 | 0.0104 |
| 316.2 | 0.4498 | 0.4484 | 1.0081 | -0.003 | 1.015 | -0.0428 | 0.0056 |
| 1000 | 0.3952 | 0.3950 | 0.9374 | -0.000 | 0.896 | -0.1004 | 0.0027 |
| 2512 | 0.3750 | 0.3749 | 0.8535 | -0.000 | 0.766 | -0.0684 | 0.0015 |
| 1e+04 | 0.5058 | 0.5057 | 0.8477 | -0.000 | 0.692 | 0.0550 | 0.0008 |

   The same rows per core layer (`r_core_base`, `r_core_beta`,
   `r_core_beta_lambda`, layers 3 to 9) are in the record; at 0.01
   rad/s they run from 1.043 to 1.446 (base) and 0.926 to 1.304 with
   beta matched, so the whole-core agreement of (i) and (ii) does not
   carry to every layer.

3. The criteria (`acceptance`; native leg judged, Haswell reported).

| Criterion | Bound | Native | Haswell |
| --- | --- | --- | --- |
| C-i, 21 points in [0.01, 1] rad/s | 1.3e-2 | 3.704e-3 at 1 rad/s, pass | 3.704e-3 at 1 rad/s, pass |
| C-ii, 46 points in [0.01, 316.2] rad/s | 1.3e-2 | 1.2132e-2 at 199.5 rad/s, pass | 1.2132e-2 at 199.5 rad/s, pass |
| V-c5, r and phi, base, (i), (ii) | 1e-9 | | r 2.2e-12, phi 1.8e-12 (rad), pass |
| C-0b defaults byte-identical | exact | pass (`default-check/c0b.json`) | pass |

   The margin of C-ii is 8.7e-4 below its bound, at 199.5 rad/s; the
   bound was set from the TFM band with the scratch numbers known (see
   above) and is not widened. C-0b: `case.yaml` for the p9/case path
   is byte-equal to P9's (sha256 `72403bfb`), and the kernel
   directories, `surrogate.npz`, and `compare.npz` of both legs are
   bitwise equal; the written `case.yaml` differs from P9's only in the
   path lines (`default-check/c0b.json`, `case`).

4. Point kinetics, the TFM form `(1 + s Lambda)/D` (`table`,
   `pk_self_error`, `pk_ratio_over_tfm`). The surrogate's own self error
   `|K|/|PK| - 1` is at most 1.03e-3 in modulus up to 100 rad/s for the
   base, and the point-kinetics ratio surrogate to TFM tracks the kernel
   ratio there (`r_base` 1.1078 and 0.6326): base 1.1080 at 0.01 rad/s,
   0.6283 at 100 rad/s, 0.9990 and 1.0000 for (i) and (ii) at 0.01 rad/s.
   With (ii) the ratio is 1.0000 at every table omega. The TFM kernel
   departs from its own point-kinetics form, by 1.77e-4 at 0.01 rad/s,
   4.34e-4 at 3.16, -7.96e-3 at 100, and +6.63e-2 at 1e3, +1.77e-1 at 2512,
   and +2.34e-1 at 1e4 rad/s (largest 0.2365 at 7943 rad/s).

| omega (rad/s) | PK ratio base | (i) | (ii) | self error TFM | self error base | self error (ii) |
| --- | --- | --- | --- | --- | --- | --- |
| 0.01 | 1.1080 | 0.9990 | 1.0000 | 1.77e-04 | 1.34e-09 | 1.28e-09 |
| 1 | 1.1051 | 0.9967 | 1.0000 | 4.17e-04 | -4.49e-07 | -1.68e-08 |
| 10 | 1.0862 | 0.9832 | 1.0000 | 3.20e-04 | -4.86e-05 | -7.72e-06 |
| 100 | 0.6283 | 0.6134 | 1.0000 | -7.96e-03 | -1.03e-03 | -5.14e-04 |
| 316.2 | 0.4460 | 0.4447 | 1.0000 | -9.24e-03 | -7.59e-04 | -1.19e-03 |
| 1000 | 0.4196 | 0.4195 | 1.0000 | 6.63e-02 | 4.20e-03 | -5.06e-04 |
| 2512 | 0.4304 | 0.4304 | 1.0000 | 1.77e-01 | 2.54e-02 | 4.46e-03 |
| 1e+04 | 0.5882 | 0.5882 | 1.0000 | 2.34e-01 | 6.11e-02 | 4.61e-02 |

   The IFP side: the point-kinetics ratio of the IFP parameters to the
   TFM operator's is 0.9697 at 0.01 rad/s and 1.016 at 100 rad/s
   (`pk_ratio_over_tfm.ifp`), which shows how far the IFP parameters sit from
   the operator's (`tfm_vs_ifp` 3.15e-2 at 0.01 rad/s and 4.56e-2 at 1e3).

5. Above 316.2 rad/s (`above_316`; reported, no criterion). With beta
   and Lambda matched the ratio is 1.0020 at 398 rad/s, 0.9374 at 1e3,
   0.8313 at 5012 (its minimum) and 0.8477 at 1e4 rad/s; the phase runs
   from -0.055 rad at 398 rad/s through -0.102 at 1259 to +0.055 at
   1e4. The surrogate's point-kinetics self error with (ii) stays within
   +/- 1.21e-3 to 794 rad/s and reaches 4.6e-2 at 1e4, and the TFM's
   own, 2.4e-1 at its largest. From 126 to 316 rad/s the matched ratio
   deviates from 1 by 0.81 % to 1.21 %: above the TFM band `h`
   (0.96 % falling to 0.56 %) but inside the C-ii tolerance of 1.3 %,
   so a resolved residual of up to 1.2 % starts inside the judged range and joins the open one above.
   **The residual above 1e3 rad/s is open**:
   it is not explained by beta_eff or Lambda, and the record contains
   no attribution. The three steps listed above (the surrogate kernel
   verified above the K1 band, the TFM kernel's departure from its own
   point-kinetics form attributed on a mesh series, an importance-weighted
   inverse speed per plane) remain undone. The TFM band is 2.7e-3 at 1e3
   and 7.8e-4 at 1e4 rad/s (`h`), so statistics do not limit it.

6. Reading. C-i and C-ii both pass. The original rule (see "Outcome
   rules") would state the delayed spectrum and importance, and the
   flux-weighted `1/v`, as the cause. The record supports less, and the
   owner narrowed the statement after the results (2026-11-30, "Narrow
   reading; attribute later"): the disagreement lies in the
   point-kinetics parameters beta_eff and Lambda, which are
   importance-weighted quantities by definition. Matching both
   reproduces the TFM within 1.2 % from 0.01 to 316.2 rad/s (C-ii);
   matching beta_eff alone corrects the band 0.01 to 1 rad/s (C-i), not
   10 rad/s, where the deviation is 1.72e-2. The delayed spectrum
   accounts for about 30 % of the beta gap (CASMO-4 and CASMO-8: 1.032
   of 1.109). The rest of the beta gap (about 1.075, 1.070 to 1.078 by
   family) and the Lambda factor of 2.418 were not attributed by the
   P9c record; the later attribution is stated in
   15.11, item 2 (c), from 15.13.5 and 15.14.5 (owner ruling
   2026-12-01, "Also build the x-z confirming test"): the beta
   remainder is mostly radial core-to-reflector leakage by birth
   energy (radial factor 1.0571, se 0.0054, 0.767 of the logarithm of
   1.0750), the Lambda factor is mainly the reflector population
   counted at plane-average importance (F3 = 2.424, se 0.0053), and
   the x-z surrogate recovers f_beta = 0.2709 (se 0.0240) and
   f_Lambda = 0.3985 (se 5.3e-4) of the logarithmic gaps. The P9c
   wording of 2026-11-30 was: "are not attributed by the record; a
   follow-up diagnosis is queued". The statement is
   limited as follows. (a) It concerns this pair of reductions of one
   CE model, not a validation of either. (b) The counterfactuals show
   sufficiency of the two parameters; the mechanism of their
   differences is the later attribution, a decomposition by definition
   tested by a diagnostic x-z surrogate. (c) The point-kinetics
   reading (item 4) reproduces the kernel ratios, so it does not
   discriminate between a change of the point-kinetics parameters and
   a change of the spatial kernel. (d) Above 316.2 rad/s
   nothing is claimed.

### 15.13 Attribution of the beta and Lambda gaps: method (P9d1)

Card TASK-20261015-01, addendum 2026-12-01 (P9d); tool: the
`attribution` subcommand of `tools/surrogate_tfm.py` (branch `wp2-p9d`,
commit `33c408b1`; docs/reference/surrogates.md, "Surrogate against the TFM-C layer
kernels"). 15.12 left two parts open: the beta gap that remains after
the delayed spectrum, and the Lambda factor (items 6 and 15.11, item 2
(c)). The owner ruled on 2026-11-30 ("Narrow reading; attribute
later") that 15.12 state only the sufficiency of beta_eff and Lambda,
and on 2026-12-01 that the attribution becomes a run of record. This
section gives the method and the definitions, fixed before any record
exists. Up to 15.13.4 it states no reading; the readings are in 15.13.5,
written from the record of P9d1r. The comparison stays a common-cause comparison of two
reductions of one continuous-energy model, not a validation.

**Hypothesis.** Each 1-D plane of the surrogate is homogenized over the
whole 180 x 180 cm slice, so the surrogate's importance is radially
flat. The TFM keeps the radial dependence of birth and fate. If this
is the cause, (a) the part of the beta gap not due to the delayed
spectrum is the lower leakage of delayed neutrons from the core into the
reflector than that of prompt neutrons, a function of the birth energy,
so a delayed neutron is more likely to fission than a prompt one, and (b) the
Lambda factor is the fission-free population in the reflector water,
counted by the surrogate at plane-average importance. The method
separates the contributions by definition; the identities it must
satisfy are the checks of 15.13.4. The x-z test of P9d2 is the
confirming one.

Notation. Replica r = 1 to 5 is export seed r. It is paired with the
P9 `tfm_layers` entry by label, never by position. "Mean" and "se" over
r are the sample mean and the sample sd (ddof 1) over sqrt(5). Born
type t = 0 is prompt, t = 1 to 6 the delayed families, and "del" is
their sum. Mesh A is 8 x 8 x 4 over (-90, -90, -40) to (90, 90, 40)
cm; R1 is 10 x 10 x 10 over (-26, -26, -40) to (26, 26, 20) cm, with
destination index d = ix + nx (iy + ny iz); arrays are `[d, b]` =
(destination, birth). core2 is ix, iy in {3, 4} of mesh A (|x|, |y| <
22.5 cm). The 1-D side is the fixed CASMO-2, -4, and -8 z sets of
record (C2, C4, C8), solved at m = 8.

**15.13.1 Beta: definitions (D-a1, D-a4, D-a5).**

1. Three-dimensional yields per replica. With B_t the birth fraction
   of type t (`bt_birth_fraction` summed over births), P_t = sum of
   `bt_nu_fission_mean[t]` over destinations and births, divided by
   B_t, and A_t the same for the zeroth absorption moment
   `bt_absorption_mom_mean[t, 0]`: gamma_P = P_del/P_0, gamma_A =
   A_del/A_0, and Y3 = gamma_P/gamma_A. The same with A summed over the
   core2 destinations only gives A_t^core and the in-core yield
   Y3^core = (P_del/A_del^core)/(P_0/A_0^core); the reflector
   absorption share is 1 - A_t^core/A_t for t = 0 and del. The
   operator's delayed-to-birth ratio is g_op = beta_T,r/s_r, with
   beta_T,r the operator's delayed fraction (the sum of `beta_by_family`
   of replica r) and s_r = B_del the TFM delayed birth share.
2. One-generation fates on the 1-D set (deterministic). A_nn is the
   neutron block of `flowing.coupled_block_arrays` with nu_sigma_f = 0
   at u = `STAGNANT_U`, zero-flux faces, open inlet. With ns =
   nu_sigma_f/k, the prompt source is q_0 = chi_p sum_h (1 - B_h) ns_h
   phi0_h and the delayed one q_del = sum_i chi_d,i sum_h beta_ih ns_h
   phi0_h. The fate of a source is phi_t = A_nn^-1 q_t / <q_t>; from it
   come gamma1_P (from <ns phi_t>, delayed over prompt), gamma1_abs40
   (from the absorption sum over |z| < 40 cm of (sigma_a - Sigma_L)
   phi_t dx), gamma1_psi (from <psi0, q_t>/<q_t>), and Y1 =
   gamma1_P/gamma1_abs40.
3. Factors, per replica with the 1-D values fixed (C4):

   | factor | definition |
   | --- | --- |
   | radial | Y3/Y1 |
   | axial | gamma_A/gamma1_abs40 |
   | multigeneration | (g_op/gamma_P)/(gamma1_psi/gamma1_P) |
   | in-core (reported) | Y3^core/Y1 |
   | product | radial axial multigeneration |
   | gap | beta_T,r/beta_eff(C4) |
   | residual | gap/product |

   The product equals g_op/gamma1_psi(C4) by algebra (V-a2), so the
   residual is gap/product = s_r gamma1_psi(C4)/beta_eff(C4), which
   depends on no 3-D yield and on no split among the three factors. It
   compares the TFM delayed birth share times the 1-D importance ratio
   with the 1-D beta_eff. With beta_eff(C4) = beta_pw gamma1_psi/(1 -
   beta_pw + beta_pw gamma1_psi) (beta_pw the production-weighted
   delayed fraction of the 1-D set; the fraction form holds to the
   order of the stagnation speed `STAGNANT_U`), the residual is
   (s_r/beta_pw)(1 - beta_pw + beta_pw gamma1_psi): it departs from 1
   by the normalization s_r/beta_pw - 1 and by beta_pw (gamma1_psi - 1).
   V-a5 bounds this departure. The shares are ln(factor)/ln(gap).
   The radial factor is the ratio of the delayed-over-prompt yield per
   absorption in 3-D to the plane-averaged 1-D value; the axial factor
   is the delayed-over-prompt probability of absorption within |z| <
   40 cm in mesh A against the 1-D window; the multigeneration factor
   is the part of the 3-D importance ratio beyond the one-generation
   productivity ratio, 3-D over 1-D.
4. R1 signature (D-a3). From `r1_bt_birth_fraction` and
   `r1_bt_nu_fission_mean` summed over destinations,
   (P_del/B_del)/(P_0/B_0) for births in each ring of the birth-bin
   centre radius, [0, 10), [10, 17), [17, 22), [22, 40) cm (centres
   -26 + 5.2 (i + 1/2) cm), and in each z band [-40, -22), [-22, 2),
   [2, 20) cm (centres -40 + 6 (iz + 1/2)). Prompt neutrons, born faster,
   leak from the core into the reflector more than delayed ones, so the
   delayed-over-prompt yield is expected to rise toward the core edge
   if the radial factor is physical; a flat or falling signature would
   argue against the attribution.

**15.13.2 Lambda: the chain F1 to F4 (D-a2, D-a4, D-a5).** With P the sum
of `nu_fission_mom_mean[0]`, L3 = sum `inverse_velocity_mean`/P, t_bf =
sum `nu_fission_mom_mean[1]`/P, NS(d) the sum over t and b of
`bt_absorption_mom_mean[t, 1, d, b]`, NS_all = sum_d NS/P, NS_core =
sum over d in core2 of NS/P, and Lambda_T,r the `Lambda_c_s` of
replica r. Lambda1_flat40 = sum over |z| < 40 cm of phi0/v dx
divided by <ns phi0> (C2); Lambda_surr is `reductions.base.Lambda_s` of
the P9c record. The chain is

| factor | definition | what it compares |
| --- | --- | --- |
| F1 | Lambda_surr/Lambda1_flat40(C2) | surrogate's adjoint-weighted Lambda against its flat window |
| F2 | Lambda1_flat40(C2)/L3 | 1-D flat window against the 3-D inverse-velocity total |
| F3c | L3/NS_all | inverse-velocity population against the time-to-absorption integral of the neutrons absorbed in mesh A (leakage out of the box, two estimators) |
| F3a | NS_all/NS_core | all against core2 destinations |
| F3b | NS_core/t_bf | core2 against the first-moment time |
| F3 | F3c F3a F3b | the fission-free population |
| F4 | t_bf/Lambda_T,r | first moment against the TFM Lambda |

F1 F2 F3c F3a F3b F4 = Lambda_surr/Lambda_T,r by cancellation (V-a2).
The shares are ln(factor)/ln(Lambda_surr/Lambda_T,r). F2 compares one unweighted
population, the 1-D flat window against the 3-D inverse-velocity total in
the same box (the plane homogenization of flux and 1/v). F3a is the
ratio of the time-to-absorption integral over all destinations of mesh A
to that over core2.

**15.13.3 Headlines and uncertainty (D-a6).** The headline of each factor
is formed from five-replica means:
radial = (mean gamma_P/mean gamma_A)/Y1(C4); axial = mean
gamma_A/gamma1_abs40(C4); multigeneration = (g_op/mean
gamma_P)/(gamma1_psi(C4)/gamma1_P(C4)), with g_op = beta_T/mean s;
gap = beta_T/beta_eff(C4); F1 = Lambda_surr/Lambda1_flat40(C2); F2 =
Lambda1_flat40(C2)/mean L3; F3c = mean L3/mean NS_all; F3a = mean
NS_all/mean NS_core; F3b = mean NS_core/mean t_bf; F4 = mean
t_bf/Lambda_T. Here beta_T, Lambda_T, beta_eff(C4), and Lambda_surr are
the P9c native `counterfactual.json` values (`targets.beta_T`,
`targets.Lambda_T_s`, `reported_sets.casmo-4.beta_eff`,
`reductions.base.Lambda_s`). The uncertainty of a factor is the se of its
per-replica values (D-a5). The 1-D side is the fixed surrogate of
record, so its tally uncertainty is not propagated (OQ-98), and the
record says so. Side readings (D-a7): the thermal 1/v of the P4c3 XZ
CASMO-2 arrays, each the mean over the five replicas, within |z| < 40
cm, production-weighted over slice flux-weighted, in the core columns
(|x| < 22 cm) and the reflector columns (|x| > 30 cm) flux-weighted
and their ratio, and the core-block population per production,
sum over core2 of `inverse_velocity_mean`/P.

**Projection proxy (D-p).** For a one-generation importance y(d), per
replica, P(d) = sum_b `nu_fission_mom_mean[0, d, b]`, A(d) = sum_b
`absorption_mean[d, b]`, and y3 = P/A (0 where A = 0). y_x(d) is
sum_iy P/sum_iy A at the (ix, iz) of d (flat in y), y_z(d) the sum over
(ix, iy) at the iz of d (flat in x and y). The two ratios onegen(y)
and Lpop(y) are

- onegen(y) = [sum_d A_del(d) y(d)/B_del]/[sum_d A_0(d) y(d)/B_0], with
  A_t(d) = sum_b `bt_absorption_mom_mean[t, 0, d, b]`;
- Lpop(y) = sum_d y IV/sum_d y P, with IV the `inverse_velocity_mean`.

The recorded ratios are onegen(y_x)/onegen(y_z), onegen(y3)/onegen(y_z),
and the same two for Lpop, per replica, then mean and se. The proxy
estimates what resolving one transverse direction can recover; the P9d2
predictions use its ratios, not its levels.

**15.13.4 Validity checks (V-a0 to V-a6).** V-a0 stops with exit 2; V-a1 to
V-a5 set exit 1 when they fail, with the record written.

| check | statement | bound |
| --- | --- | --- |
| V-a0 | the inputs equal their pins: the P9 record, `tfm_layers` manifest, `case.yaml`, native `compare.npz`, the five exports, the P9c record and its `counterfactual.json`, the P4c3 manifests and replicas, the z sets | sha256 equal |
| V-a1 | A_nn^-1 (q_0 + q_del) reproduces phi0 for each 1-D set | 1e-10 (abs-max relative) |
| V-a2 | per replica, radial axial multigeneration = g_op/gamma1_psi(C4), and F1 F2 F3c F3a F3b F4 = Lambda_surr/Lambda_T,r | 1e-12 relative |
| V-a3 | the 1-D reductions recomputed by `reduction` equal P9c's `reductions.base` and `reported_sets` | 1e-12 relative (abs-max per array) |
| V-a4 | Haswell leg: every per-replica array and every headline against the native leg's | 1e-9 relative |
| V-a5 | headline decomposition residual \|gap/product - 1\| | 1e-3 |
| V-a6 | the other four subcommands are unchanged: their `--help`, and `counterfactual --leg native` at the P9d1 head writes the arrays and kernel directories bitwise equal to the P9c record's | not in the tool; checked at review |

The bounds are in `tools/surrogate_tfm.py` (`V_A1_RTOL` to
`V_A5_MAX`). V-a2 is an identity of the definitions, so it checks the
code and the data layout, not the physics. The same holds for the shares
of the product. A further tie, not in the tool, compares the headlines
with an earlier analysis (scratch, not of record) that the owner read;
a mismatch stops for the owner, since it means a definition differs from
the one that was read.

**Limits.**

1. The factors are a decomposition by definition. Their product is
   g_op/gamma1_psi(C4) by an identity, and the gap differs from it by
   the residual of 15.13.1 item 3. The shares show which of the three
   factors carries the logarithm of the gap, and V-a5 checks the
   residual; neither shows that a factor is a cause.
2. The 1-D side is the surrogate of record; its tally uncertainty is
   not propagated, so the se of a factor covers the TFM replicas only.
3. The se is the replica scatter only; the record states what it
   supports for each factor.
4. The attribution is a diagnostic of one pair of reductions. The
   surrogate of record is unchanged.

### 15.13.5 Readings of record (P9d1r)

Record `00runs/wp2_surrogate/2026-12-01/p9d1/` (manifest sha256
`d9ef96ae`; `run_record.json`; driver `driver/SHA256SUMS` `fda3d5f8`;
tool sha256 `7c8f15e2`). Owl, six threads, from a clean clone of master
`b3ad9745` (tool of P9d1, merge `7804fe9a`); native leg with
`OPENBLAS_CORETYPE` unset (SkylakeX), Haswell leg forced. Walls
(`logs/walls.txt`): 4.46 s native, 3.52 s Haswell. Both legs exit 0.
`run_cross.py --trigger none` is recorded (`logs/wp2-p9d1r.cross.json`,
`f8852c8f`). The values below are the native leg's headlines
(`attribution/native/attribution.json`) with the se of the per-replica
factors (`factors`; five TFM replicas). A headline is formed from means
(15.13.3), so it differs from the mean of the per-replica values in the
fourth or fifth digit; both are in the record. The se covers the TFM
replicas only: the 1-D side is the surrogate of record and its tally
uncertainty is not propagated (OQ-98). The readings are reported; none
is judged here, and the statement of the attribution is left to P9d3.
The wording stays that of the card: a common-cause comparison of two
reductions of one CE model, not a validation.

**Validity.** V-a0 to V-a5 pass on both legs (`attribution`
in `run_record.json`).

| check | bound | measured |
| --- | --- | --- |
| V-a1 | 1e-10 | 6.03e-11 (native and Haswell; CASMO-8, the worst of three sets) |
| V-a2 | 1e-12 | 2.09e-16 |
| V-a3 | 1e-12 | 0.0 native; 1.32e-15 Haswell |
| V-a4 | 1e-9 | 1.13e-13 (headlines), 7.59e-14 (60 arrays) |
| V-a5 | 1e-3 | 2.28e-4 |

The scratch tie (`scratch_tie`, `logs/tie_check.json`) holds: all 43
compared values lie within 3.08e-12 relative on both legs, and the ten
values read by the owner within 0.0 native and 6.6e-16 Haswell. V-a6 is
checked at review.

**Beta factors.** The gap is beta_T/beta_eff(C4) = 1.0750 (se 0.0069;
beta_T 0.0071711, beta_eff(C4) 0.0066707).

| factor | headline | se | ln share (headline) | ln share (mean of replicas, se) |
| --- | --- | --- | --- | --- |
| radial | 1.05705 | 0.00536 | 0.7670 | 0.783 (0.071) |
| axial | 1.01083 | 0.00709 | 0.1490 | 0.136 (0.085) |
| multigeneration | 1.00587 | 0.00226 | 0.0808 | 0.0774 (0.0254) |
| product | 1.07477 | 0.00694 | 1 (by the identity) | |
| residual | 1.000228 | 6.3e-6 | | |

In-core yield ratio (reported): 0.99969 (se 0.00369). The three
factors carry the logarithm of the gap as 0.767, 0.149, and 0.081 of
it; the axial share 0.136 has an se of 0.085, so it is not separated
from zero. The delayed
spectrum is not part of this chain (it is the 1.032 of 15.11, item 2).
Yields from the five replicas: gamma_P 1.0993 (se 0.0062), gamma_A
1.0152 (se 0.0071), Y3 1.0830 (se 0.0055), Y3^core 1.0241 (se 0.0038),
and the reflector absorption share 0.1180 (se 0.0029) of delayed against
0.1659 (se 0.00025) of prompt neutrons. One-generation 1-D values (C4):
gamma1_P 1.0288, gamma1_abs40 1.0043, gamma1_psi 1.0322. The residual
1.000228 is the departure of 15.13.1 item 3, inside V-a5's 1e-3.

**R1 signature** (`r1_signature`; mean over the replicas, se in
parentheses). The delayed-over-prompt yield rises from the center to
the ring [22, 40) cm:

| birth ring (cm) | gamma | prompt productivity | delayed birth fraction |
| --- | --- | --- | --- |
| [0, 10) | 1.0547 (0.0102) | 1.1134 | 1.546e-3 |
| [10, 17) | 1.0841 (0.0175) | 1.0751 | 2.172e-3 |
| [17, 22) | 1.1381 (0.0176) | 0.9586 | 1.596e-3 |
| [22, 40) | 1.1577 (0.0155) | 0.7364 | 1.149e-3 |

| birth z band (cm) | gamma | prompt productivity | delayed birth fraction |
| --- | --- | --- | --- |
| [-40, -22) | 1.386 (0.274) | 0.4343 | 2.12e-5 |
| [-22, 2) | 1.1022 (0.0112) | 1.0363 | 3.900e-3 |
| [2, 20) | 1.0931 (0.0122) | 0.9359 | 2.542e-3 |

The prompt productivity (se at most 1.5e-3 by ring and 7.6e-3 by band)
falls toward the core edge while gamma rises by 0.103 from the first to
the last ring (se 0.0177 of the paired per-replica difference). The signature rises, as the radial
attribution expects (15.13.1 item 4); the lowest z band holds 2.1e-5 of
the delayed births and has an se of 0.27.

**Lambda chain.** Lambda_surr = 125.058 us, Lambda_T = 51.711 us, the
factor 2.4184 (se 0.0021; the headline target and product agree to
1e-15 relative).

| factor | headline | se | ln share (headline) |
| --- | --- | --- | --- |
| F1 | 0.89934 | 0 (fixed 1-D side) | -0.1201 |
| F2 | 1.00111 | 0.00127 | 0.0013 |
| F3c | 1.02343 | 0.00086 | 0.0262 |
| F3a | 2.48723 | 0.00729 | 1.0318 |
| F3b | 0.95227 | 0.00183 | -0.0554 |
| F3 | 2.42401 | 0.00532 | |
| F4 | 1.10812 | 0.00179 | 0.1163 |

The fission-free population F3 = F3c F3a F3b is 2.424, almost all of it
F3a (all against core2 destinations, 2.487): 1.032 of the logarithm of
the factor 2.4184, partly offset by F1 (-0.120) and F3b (-0.055). The se of the
mean-of-replicas ln shares are 1.2e-4 (F1), 1.4e-3 (F2), 2.6e-3 (F3a),
2.2e-3 (F3b), 9.7e-4 (F3c), and 1.8e-3 (F4). Values: L3 1.3890e-4 (se
1.8e-7), NS_all 1.3572e-4 (se 2.7e-7), NS_core 5.4567e-5 (se 7.6e-8),
t_bf 5.730e-5 (se 8.7e-8), Lambda1_flat40(C2) 1.3906e-4.

**Side readings** (`side_readings`; CASMO-2 XZ thermal 1/v, group 1,
within |z| < 40 cm, five-replica means; units as stored in the P4c3
arrays). Core columns 3.5568e-6, reflector columns 3.7971e-6, ratio
1.0676; production-weighted 3.4813e-6, slice flux-weighted 3.6438e-6,
ratio 0.9554; core over slice 0.9761. Core-block population per
production (`IV_core`) 4.6505e-5 (se 4.7e-8). The one-sentence reading:
the inverse speed is 6.8 % higher in the reflector columns than in the
core columns.

**Two formulas (closes REV-8f9ae9e-01).** The headlines `in_core` and
`axial_bound` are, as recomputed from the recorded inputs (both legs;
`nit_readings`, relative difference 0.0):

- in_core = (mean over r of Y3^core,r)/Y1(C4) = 1.0241179/1.0244361 =
  0.99969 (Haswell leg: Y1 1.0244361);
- axial_bound = (1/(mean over r of A_0,r))/gamma1_abs40(C4) =
  (1/0.98779)/1.0042830 = 1.00805, with A_0,r the prompt absorption
  per birth of replica r, as in 15.13.1 item 1.

The axial_bound is the axial factor at A_del = 1, as if every delayed
birth were absorbed in mesh A. It is a reported reference value with no
criterion. The mean A_del of the five replicas is 1.0028 (se 0.0071;
measured in the review of this record, not of record), which accounts for the headline axial
factor 1.01083 lying 2.8e-3 above it, within the replica scatter.

**V-a1 residual (closes REV-cb0e1c4-07).** The V-a1 residual (CASMO-2
4.93e-11, CASMO-4 5.73e-11, CASMO-8 6.03e-11 of the bound 1e-10) is
caused by the advection of the static state's precursors at u =
`STAGNANT_U` = 1e-8 cm/s, which the in-place delayed source q_del
leaves out; it is deterministic, and equal on the two kernels (the
native and Haswell residuals differ by at most 7.9e-16). Residual over
u is 4.9e-3 to 6.0e-3 s/cm (`nit_readings`). The record holds one u;
the scaling was measured in the review of this record, not of
record: residual over u stays constant to four digits for u
from 1e-9 to 1e-6 cm/s (CASMO-2 4.93e-3, CASMO-4 5.73e-3, CASMO-8
6.03e-3 s/cm), and with the state's advected source lambda_i C0_i in
place of q_del the residual falls to at most 9e-15.

**Projection proxy** (D-p; `proxy`; five-replica means, se in
parentheses). Ratios of the x-resolved (y_x) and the 3-D (y3)
importance against the 1-D one (y_z):

| ratio | onegen | Lpop |
| --- | --- | --- |
| y_x over y_z | 1.0175 (0.0011) | 0.7564 (0.00062) |
| y3 over y_z | 1.0276 (0.0019) | 0.6429 (0.00037) |
| log share, ln(y_x/y_z)/ln(y3/y_z) | 0.638 | 0.632 |

Levels for onegen (y3, y_x, y_z): 1.0935, 1.0828, 1.0641; for Lpop
(same order): 6.344e-5, 7.464e-5, 9.868e-5. The proxy estimates what
resolving x recovers of the gap in the one-generation and the
population ratios: 0.64 and 0.63 of the logarithm. The P9d2
predictions use these ratios (15.13.3).

**Limits of these readings.** The factors are a decomposition by
definition (Limits, item 1). The se is the replica scatter of the TFM
side only. The record gives an se for the mean-of-replicas shares,
not for the headline shares. That the signature rises does not
show that radial leakage is the cause; the x-z record of P9d2r tests
it.

### 15.14 The x-z surrogate: method, predictions, criteria (P9d2)

Card TASK-20261015-01, addendum 2026-12-01 (P9d), phase P9d2; tool
`tools/surrogate_xz.py` (branch `wp2-p9d2`, commit `da4d421a`;
docs/reference/surrogates.md, "X-z surrogate"). The owner accepted the defaults of OQ-90 to
OQ-98 on 2026-12-01 ("Accept all defaults"). This section gives the
method, the definitions, the predictions, and the criteria, all fixed
before any run of record. It states no reading and no development
value; the runs of record (P9d2r) and their readings are in
15.14.5. The comparison stays a common-cause comparison of two
reductions of one continuous-energy model, and the x-z surrogate is a
diagnostic; the surrogate of record (15.9) is unchanged.

**Purpose.** 15.13 attributes the beta gap left after the delayed
spectrum and the Lambda factor to homogenizing each plane over the whole
slice. The test is to resolve one transverse direction. The x-z model
below keeps x and homogenizes y, with no y-leakage term (the leakage at
r = 90 cm is 0.36 % of births in the 1-D accounting, OQ-91). If the
attribution holds, resolving x should recover a part of each log gap.
Resolving both directions is not part of P9d; an r-z model of the
cylindrical core would do it (fv2d's `rz` geometry is also
uniform-medium today).

**Model.** The tool assembles the heterogeneous operator itself
(OQ-90); `src/` is unchanged, and fv2d is the uniform-medium oracle
(V-x2) and the 1-D surrogate the x-invariant oracle (V-x3).

1. D-x1, data and domain. Structures CASMO-4 (judged), CASMO-2 (the
   spectrum control, V-x8), and CASMO-8 (statics reported). Native bins
   (ix, iz) with ix 2 to 42 (x in [-82, 82] cm, 41 columns) and iz 5 to
   34 (z in [-60, 60] cm, 30 rows) of the five P4c3 replicas; the XZ
   region index is r = iz 45 + ix.
2. D-x2, pooling. A ratio of sums over the five replicas (and over bins
   for merged regions), weighted by the group's tracklength `flux` (the
   scatter by its source group), for sigma_t, sigma_a, nu_sigma_f,
   scatter, and 1/v. chi_p is weighted by `chi_denominator`; a bin
   without fission takes the pooled G0 chi_p. A (bin, group) with zero
   pooled flux takes every coefficient from the smallest centred window
   (half-width 1, 2, 4, 8 bins, clipped at the domain) with positive
   flux.
3. D-x3, diffusion coefficient. Sigma_tr,b = sum phi/(3 D) / sum phi
   over replicas (terms with phi = 0 dropped), and tau_b =
   Sigma_tr,b/sigma_t,b. The native tau_b is accepted when tau_b > 0
   and its delete-one jackknife relative se is at most 0.05; otherwise
   the first centred window of half-width 1, 2, 4, 8 whose tau_W =
   sum_W sum phi/(3 D) / sum_W sum sigma_t phi passes the same test.
   Then D_b = 1/(3 sigma_t,b tau), per (bin, group). When no window
   passes, the tool stops (exit 2). The chosen levels are recorded and
   held fixed in the jackknife builds. The D-x2 window levels are held
   fixed as well: a (bin, group) value that has flux in the full pool
   but none in a 4-replica pool takes the D-x2 window again, and the
   record counts these. The windowed rule exists because
   the per-bin D of the full XZ set is noisy outside the core, a
   planner finding of 2026-12-01 made before any run.
4. D-x4, precursors. beta, chi_d, and lambda come from the z set of
   record of the same structure, one set for the whole slab, as in the
   1-D surrogate.
5. D-x5, operator. Each bin is cut into m x m equal cells, m in
   {1, 2, 4}, with coefficients constant in a bin. Per column the
   tool takes `flowing.coupled_block_arrays` on the z cells (u =
   `STAGNANT_U`, open inlet, zero-flux z faces). The transverse coupling
   acts on the flux rows only, between adjacent columns in each z cell,
   with D_f = 2 D_i D_(i+1)/(D_i + D_(i+1)) and D_f/(c_(i+1) - c_i)/V_i
   on row i (V_(i+1) on row i + 1; V = dx, per unit length in y and z).
   The x faces are reflecting, and the unknown order is fv2d's.
6. D-x6, control. The same code with one column per row, every
   coefficient merged over the row's 41 columns by D-x2 (D through the
   merged Sigma_tr, no window), x faces reflecting: the 1-D slab of the
   same data.
7. D-x7, statics and reduction. The `lambda_mode` method on the 2-D
   blocks and the reduction of P9c (`surrogate_tfm.reduction`) with V =
   dx dz; gamma = beta_eff/beta_pw (production-weighted over cells and
   groups).
8. D-x9, kernel. The whole-core relative fission mode (every fissile
   cell, `perturbations.fission_forcing` per column with nu_sigma_f/k)
   and the production detector r = nu_sigma_f V on every cell; forward
   route (one `splu` per omega); R0 = r . x0; theta = (K + direct)/R0;
   r_xz(omega) = |theta_xz|/|ref|, ref the P9 TFM mean
   (`compare.npz`, `tfm_mean_own[:, 10, 10]`), on the P9 run's 61
   omegas. The control's kernel is formed the same way. Point kinetics
   is `compare.pk_transfer('production_scaling', 'production', ...)`
   for x-z, control, and TFM. The x-z and control curves use their own
   state's beta_eff_i and Lambda with the set's lambda_i; only the TFM
   curve uses the P9c targets. The self error is |theta|/|PK| - 1.

**Test quantities (D-x8).** With gamma_T = beta_T/mean s_r and
Lambda_T = 51.711 us (the P9c targets):

    f_beta   = ln(gamma_xz/gamma_ctrl) / ln(gamma_T/gamma_ctrl)
    f_Lambda = ln(Lambda_ctrl/Lambda_xz) / ln(Lambda_ctrl/Lambda_T)

Each is the fraction of the control's log gap to the target that the
resolved x direction removes. The uncertainty se_f is the sum in
quadrature of two parts. The jackknife part is the delete-one
jackknife over the five P4c3 replicas of the whole x-z and control
build at m = 2, with the D-x3 levels fixed. The target part is the
delta method on the per-replica se of ln gamma_T,r and ln Lambda_T,r.

**Predictions (fixed before any result).**

1. f_beta. The radial share of the log gap is 0.768 (= ln 1.0571 /
   ln 1.0750, 15.13.5). One resolved direction recovers 0.50 of the
   transverse effect for two equal directions of a centred core, and
   0.638 by the projection proxy (15.13.5). Predicted 0.38 to 0.49,
   central 0.44, so gamma_xz is about 1.033 times gamma_ctrl, near
   1.065.
2. f_Lambda. One direction resolves 0.53 of the x-wing part of the
   reflector population by the populations, which a linear population
   estimate turns into 0.42 of the log gap; 0.632 by the proxy.
   Predicted 0.42 to 0.63, central 0.5, so Lambda_xz is about 80 us.
3. The residual y direction. At the central predictions gamma_T/gamma_xz
   is about 1.04 (1.018 to 1.056 over the band), so the x-z low-band
   kernel ratio is near 1.04, and Lambda_xz/Lambda_T is about 1.56 (1.25
   to 1.94). The earlier expectation of 1.09 and 50 to 60 us was
   replaced by these one-direction predictions before any run (planner
   finding 4, 2026-12-01).

**Bands (practical, preregistered; not z-tests; edges inclusive).**

| outcome | f_beta and f_Lambda |
| --- | --- |
| confirmed | f in [0.25, 0.75] |
| refuted | f <= 0.10, negative values included |
| partial | 0.10 < f < 0.25 or 0.75 < f <= 1.0 |
| overshoot | f > 1.0 |

A verdict needs se_f <= 0.08. If the control equals the 1-D record, the
confirmed band is gamma_xz/gamma_ctrl in [1.0182, 1.0558] (1.0509 to
1.0896 at gamma_ctrl = 1.03203) and Lambda_xz/Lambda_ctrl in [0.5146,
0.8014] (64.5 to 100.5 us at Lambda_ctrl = 125.38 us); the judged
quantity is f against the control.

**Criteria (edges inclusive).**

1. V-x0, pins: the five replicas, the z sets, the P9 `compare.npz`,
   `tfm_layers/manifest.json`, and `tfm_kernel.npz`, P9c's
   `counterfactual.json`, and P9d1r's `attribution.json` (and its
   per-replica arrays) match their sha256; otherwise exit 2.
2. V-x1, layout: per replica and group, the XZ `flux` and
   `nu_fission_rate` summed over the 45 columns of a row equal the sum
   of its two Z slices within 1e-10 relative.
3. V-x2, fv2d oracle: a uniform medium (the pooled CASMO-4
   coefficients of one bin, the set's precursors) on a 6 x 8 grid at
   m = 1, x reflecting, z zero flux. The tool's block at omega = 0 and
   10 rad/s equals `fv2d.system_2d(...).block(omega)` within 1e-14 of
   its abs max, and k agrees within 1e-10 relative.
4. V-x3, 1-D oracle: the CASMO-4 z set of record on its own cells as
   two identical columns, x reflecting. k within 1e-10 relative of
   `S.static_state(set, 8).k`; beta_eff, Lambda, and N within 1e-9
   relative of `reduction`; theta at the 12 table omegas within 1e-8
   relative of P9's `casmo-4__theta_own[:, 10, 10]`.
5. V-x4, forms: |N - 1| <= 1e-12, and the operator and chi_d forms of
   beta_eff within 1e-8, for every x-z and control state.
6. V-x5, states: phi0 and psi0 positive, |k_adj - k| <= 1e-10 k,
   critical residual <= 1e-9.
7. V-x6, control against the 1-D record (CASMO-4, m = 4):
   |gamma_ctrl/1.03203 - 1| <= 5e-3 and |Lambda_ctrl/125.382 us - 1|
   <= 0.05.
8. V-x7, mesh: |f(m = 4) - f(m = 2)| <= 0.03 for f_beta and f_Lambda;
   the judged values are m = 4's.
9. V-x8, spectrum control: for CASMO-2 (chi_d = chi_p = [1, 0]),
   |ln(gamma_xz/gamma_ctrl)| <= 2e-3 at m = 4. Resolving x cannot create
   a delayed advantage without a distinct delayed spectrum.
10. V-x9, overlap: the owl overlap of chunk 0
    (`OPENBLAS_CORETYPE=Haswell`) within 1e-9 relative (abs-max per
    array, every recorded float) of the cluster's chunk 0, and the
    overlap's `chunk0.json` equal to the cluster's when both are parsed
    (the byte equality is recorded for information only; commit
    `04b6847d`). `summary --overlap-runs` takes one directory.
    `summary` also binds the overlap to the cluster run (commit
    `7c98fd97`) and refuses with exit 2 unless the
    `--overlap-chunk-record` is a `pytest_job overlap-run` chunk
    manifest (record `farm-chunk-manifest` with `overlap_of`) that is
    accepted, is for chunk 0, has `overlap_of` equal to the cluster
    chunk 0's job id, and matches the cluster chunk 0 on run, map
    sha256, commit, tree, and inputs sha256; that records the kernel
    forced to Haswell (`kernel_set`, `kernel_probed`, and the driver's
    `OPENBLAS_CORETYPE` all Haswell); that ran on another worker and in
    another directory than the cluster chunk; and whose recorded output
    sha256 equal those of the overlap files. The cluster chunk 0 record
    must itself be a gateway chunk manifest. The spec
    is written by `tolerance-spec` before the first chunk is submitted.
11. C-x1 (judged): f_beta in [0.25, 0.75] (CASMO-4, m = 4).
12. C-x2 (judged): f_Lambda in [0.25, 0.75].
13. C-x3 (judged, m = 2): |(|theta_xz|/|PK_xz|) - 1| <= 1.3e-2 at every
    grid omega in [0.01, 316.2] rad/s (46 points), so that beta_eff and
    Lambda summarize the x-z kernel there.

**Reported, no criterion.** gamma, Lambda, and k of x-z and control at
m = 1, 2, 4 for the three structures; f with its two se parts;
Lambda's share by group; the kernel table at the 12 omegas (r_xz,
r_ctrl, r_1D, phase, point-kinetics ratios, self errors, removed
fractions); the m = 4 kernel against m = 2; the D-x3 level counts.

**Reading the outcome (fixed before any result).**

1. C-x1 and C-x2 confirmed and C-x3 passing: docs and paper state the
   attribution. The beta gap left after the delayed spectrum (1.075) is
   mostly radial core-to-reflector leakage by birth energy, and the
   Lambda factor of 2.42 is the reflector population counted at
   plane-average importance (P9d1r's factors with their se); both come from
   homogenizing each plane over the whole slice. The x-z surrogate,
   which resolves x only, recovers f_beta and f_Lambda (with se) of the
   logarithmic gaps, as predicted for one of two transverse directions;
   gamma_T/gamma_xz and Lambda_xz/Lambda_T are the y direction's share.
   Axial and multigeneration effects stay not separated from 1.
2. A partial result (one or both): the direction is supported. The docs
   give the numbers with the predicted band and state the attribution
   as P9d1r's decomposition, with the x-z magnitude outside its band;
   the work stops for the owner before the paper text of P9d3.
3. A refuted result (f <= 0.10 for either): the homogenization
   attribution is not supported. P9d1r's factors are reported as a
   decomposition only, P9d3 keeps "not attributed", and the work stops
   for the owner.
4. An overshoot (f > 1.0), a failing C-x3, se_f > 0.08, or a failing
   V-x6, V-x7, or V-x8: no verdict, and the work stops for the owner.

**Judgment call before the runs (not result-driven).** V-x2's "z in
[-2, 2] cm" is not a bin of the 4 cm mesh. The implementation takes the
bin ix 22, iz 20 (z from 0 to 4 cm) for the oracle's coefficients. V-x2
is a code oracle on a uniform medium, so the bin only selects the
coefficients; the check is unchanged. Noted for the owner, 2026-12-01.

**Records.** The tool reads the pinned inputs listed in V-x0. The runs
of record are two chunks (chunk 0: oracles, statics, jackknife; chunk 1:
kernels) on the cluster with an owl overlap of chunk 0 (OQ-95).

**Limits.** Items 1 to 3 restate the limits of 15.13.

1. The x-z model homogenizes y and carries no y leakage, so a residual
   gap is expected (prediction 3); it does not show that radial leakage
   is the whole cause.
2. The f values are fractions of the control's gap to the targets; they
   depend on the control matching the 1-D record (V-x6).
3. The 1-D tally uncertainty is not propagated (OQ-98).

### 15.14.5 Readings of record (P9d2r)

Record `00runs/wp2_surrogate/2026-12-01/p9d2/` (`OF_RECORD.json` sha256
`45e9df6b`; `summary/summary.json` `fe629c62`). The tool is
`tools/surrogate_xz.py` (sha256 `5eb0087e`) at commit `bfae02d9`
(P9d2, merge `b9ad198b`), run from a clean clone. Chunk 0 ran on
necluster worker 0 (Haswell, six threads; driver wall 99.5 s) and
chunk 1 on necluster worker 0, second slot (driver wall 272.3 s)
(`OF_RECORD.json`, `chunks`). The owl overlap of chunk 0 ran with
`OPENBLAS_CORETYPE=Haswell` forced (driver wall 145.5 s). The summary
ran on owl in 1.1 s. The comparison is a common-cause comparison of
reductions of one continuous-energy model (the P4c3 XZ tallies and the
TFM-B P3 exports share the deck and the data), not a validation; the
x-z surrogate is a diagnostic, and the surrogate of record is
unchanged. The criteria and bands were fixed before the runs (15.14).

**Outcome.** The summary reports `confirmed: C-x1, C-x2 confirmed and
C-x3 passes`, with no stop for the owner and se_f below 0.08 for both
f (`summary.json`, `outcome`, `se_f_ok`). Several readings follow.

1. f_beta = 0.2709 with se_f = 0.0240 (se_jk 1.29e-4 and se_target
   0.0240, in quadrature; m = 4). It lies 0.021 above the lower edge of
   the confirmed band, 0.25, which is less than one se_f (0.024).
2. f_Lambda = 0.3985 with se_f = 5.3e-4 (se_jk 3.6e-4, se_target
   4.0e-4), inside the band [0.25, 0.75] by 0.149 above the lower edge.
3. Both values lie below the preregistered predictions of 15.14
   (f_beta 0.38 to 0.49, f_Lambda 0.42 to 0.63) and inside the
   confirmed band. The predictions are not judged; only the band is.
4. gamma_xz/gamma_ctrl = 1.01996 (the confirmed band for the ratio,
   given a control equal to the 1-D record, is [1.0182, 1.0558]) and
   Lambda_xz/Lambda_ctrl = 0.7060 (band [0.5146, 0.8014]), both from
   the m = 4 statics below.
5. The y direction's share: gamma_T/gamma_xz = 1.0546 and
   Lambda_xz/Lambda_T = 1.691 (`readings.y_residual`).

The attribution follows the card's reading of a confirmed outcome:
the beta gap left after the delayed spectrum (1.075) is mostly radial
core-to-reflector leakage by birth energy, and the Lambda factor of
2.42 is the reflector population counted at plane-average importance
(P9d1r's factors with their se, 15.13.5); both come from homogenizing
each plane over the whole slice. Resolving x alone recovers the
fractions of the logarithmic gaps given in items 1 and 2: both lie
inside the band preregistered for one of two transverse directions and
below the predicted ranges (item 3). For beta, f_beta is 0.353 of the
radial share of the log gap (0.2709/0.768). The y direction carries
the residual of item 5. Axial and multigeneration effects stay
not separated from 1. These are the words of the reading fixed before
the results (15.14, "Reading the outcome", item 1); in numbers,
the axial factor lies 1.5 se and the multigeneration factor 2.6 se from 1
(15.11, item 2 (c)).

**Checks.** V-x0 to V-x9 pass (`summary.json`, `judged`). Bound and
measured value:

| Check | Bound | Measured |
| --- | --- | --- |
| V-x0 pins | sha256 | holds (P4c3 replicas, sets, P9 `compare.npz`, `tfm_layers`, P9c `counterfactual.json`, P9d1r `attribution`) |
| V-x1 layout | 1e-10 | 1.56e-15 (CASMO-8; CASMO-2 8.5e-16, CASMO-4 1.25e-15) |
| V-x2 fv2d oracle | 1e-14 block, 1e-10 k | block 0.0, k 0.0 (k = 0.590138) |
| V-x3 1-D oracle | 1e-10 k, 1e-9 reductions, 1e-8 theta | k 3.6e-15, beta_eff 3.8e-15, Lambda 4.5e-15, N 1.1e-16, theta 3.5e-11 |
| V-x4 forms | 1e-12 on N - 1, 1e-8 on forms | 4.4e-16, 1.40e-9 (32 states) |
| V-x5 states | 1e-10 k_adj, 1e-9 residual | 4.6e-15, 2.8e-11, all positive |
| V-x6 control | 5e-3 gamma, 0.05 Lambda | 6.3e-4, 0.0120 |
| V-x7 mesh | 0.03 | f_beta 1.9e-4, f_Lambda 3.4e-4 |
| V-x8 spectrum control | 2e-3 | 1.2e-5 |
| V-x9 overlap | 1e-9 | 0.0 (601 keys, chunk 0 bitwise equal) |
| C-x1 f_beta | [0.25, 0.75] | 0.2709 (confirmed) |
| C-x2 f_Lambda | [0.25, 0.75] | 0.3985 (confirmed) |
| C-x3 point kinetics | 1.3e-2 | 4.68e-3 at 158.5 rad/s (46 points, m = 2) |

The V-x2 oracle uses bin ix 22, iz 20, as 15.14 records. The V-x9
overlap is bitwise equal, so its margin is the whole bound. V-x4 and
V-x5 count 32 states in two chunks (29 and 3). The V-x6 control matches
the 1-D record: gamma_ctrl = 1.031376 against 1.03203 and Lambda_ctrl
= 123.873 us against 125.382 us.

**Statics (reported).** The x-z and control statics at three meshes
(`readings.statics`; m cells per bin side). The targets are
gamma_T = 1.109429 and Lambda_T = 51.711 us
(`readings.f_by_m`). The values are reported, not judged beyond V-x6
and V-x7.

| structure | model | m | gamma | Lambda (us) | k |
| --- | --- | --- | --- | --- | --- |
| CASMO-4 | control | 1 | 1.031166 | 124.171 | 1.022280 |
| CASMO-4 | control | 2 | 1.031335 | 123.948 | 1.020270 |
| CASMO-4 | control | 4 | 1.031376 | 123.873 | 1.019741 |
| CASMO-4 | x-z | 1 | 1.051822 | 87.609 | 1.016579 |
| CASMO-4 | x-z | 2 | 1.051917 | 87.512 | 1.013880 |
| CASMO-4 | x-z | 4 | 1.051962 | 87.454 | 1.013221 |
| CASMO-2 | control | 1 | 1.000022 | 123.879 | 1.023688 |
| CASMO-2 | control | 2 | 1.000025 | 123.687 | 1.021732 |
| CASMO-2 | control | 4 | 1.000026 | 123.618 | 1.021221 |
| CASMO-2 | x-z | 1 | 1.000033 | 87.242 | 1.021047 |
| CASMO-2 | x-z | 2 | 1.000037 | 87.184 | 1.018492 |
| CASMO-2 | x-z | 4 | 1.000038 | 87.133 | 1.017887 |
| CASMO-8 | control | 1 | 1.031094 | 123.941 | 1.021212 |
| CASMO-8 | control | 2 | 1.031261 | 123.736 | 1.019236 |
| CASMO-8 | control | 4 | 1.031300 | 123.665 | 1.018721 |
| CASMO-8 | x-z | 1 | 1.051699 | 87.375 | 1.014881 |
| CASMO-8 | x-z | 2 | 1.051803 | 87.314 | 1.012249 |
| CASMO-8 | x-z | 4 | 1.051850 | 87.261 | 1.011647 |

**Judged f by mesh (reported).** f_beta is 0.27112, 0.27071, 0.27090
and f_Lambda 0.39815, 0.39818, 0.39852 at m = 1, 2, 4
(`readings.f_by_m`). The delete-one jackknife of the five replicas
refilled window levels in 2 of the 5 builds (`jackknife_refilled`:
0, 0, 2, 0, 1 bins). The CASMO-4 x-z build has 1 (bin, group) with zero
pooled flux (CASMO-2 0, CASMO-8 5) (`d_x2_zero_flux`). D-x3 levels
(native 0, windows 1 to 4) for CASMO-4: 3770, 740, 221, 150, 39
(CASMO-2: 2077, 244, 47, 64, 28; CASMO-8: 7384, 1622, 512, 287, 35)
(`d_x3_levels`).

**Lambda's share by group at m = 4 (reported).** The fractions of Lambda
carried by each group (`Lambda_share_by_group`).

| group | control | x-z |
| --- | --- | --- |
| CASMO-4 1 | 0.00004 | 0.00005 |
| CASMO-4 2 | 0.00028 | 0.00033 |
| CASMO-4 3 | 0.02022 | 0.02413 |
| CASMO-4 4 | 0.97947 | 0.97549 |
| CASMO-8 1 | 0.00004 | 0.00005 |
| CASMO-8 2 | 0.00028 | 0.00033 |
| CASMO-8 3 | 0.00777 | 0.00933 |
| CASMO-8 4 | 0.01338 | 0.01598 |
| CASMO-8 5 | 0.01292 | 0.01526 |
| CASMO-8 6 | 0.03207 | 0.03541 |
| CASMO-8 7 | 0.22978 | 0.23751 |
| CASMO-8 8 | 0.70377 | 0.68613 |

**Kernel table at the 12 omegas (reported).** The ratio r = |theta|/|ref|
of the production kernel to the P9 TFM mean, for the x-z surrogate and
the control at m = 2 and for the 1-D surrogate of record
(`readings.kernel_table`). "Removed vs ctrl" is
(r_ctrl - r_xz)/(r_ctrl - 1) and "removed vs 1-D" the same against r_1D.
The phase columns are arg(theta/ref), the phase against the P9 TFM
kernel, in rad. The denominator r_ctrl - 1 passes through zero between
10 and 25 rad/s, which gives the values above 1 at 25.12 rad/s.

| omega (rad/s) | r_xz | r_ctrl | r_1D | phase_xz (rad) | phase_ctrl (rad) | removed vs ctrl | removed vs 1-D |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.01 | 1.0518 | 1.0730 | 1.0722 | 0.0001 | -0.0002 | 0.2908 | 0.2827 |
| 0.1 | 1.0518 | 1.0725 | 1.0716 | -0.0003 | -0.0016 | 0.2845 | 0.2759 |
| 1 | 1.0524 | 1.0714 | 1.0705 | -0.0058 | -0.0122 | 0.2660 | 0.2565 |
| 3.162 | 1.0514 | 1.0688 | 1.0679 | -0.0180 | -0.0363 | 0.2539 | 0.2431 |
| 10 | 1.0458 | 1.0548 | 1.0534 | -0.0554 | -0.1102 | 0.1627 | 0.1421 |
| 25.12 | 1.0175 | 0.9869 | 0.9841 | -0.1315 | -0.2531 | 2.3347 | 2.1026 |
| 31.62 | 1.0000 | 0.9485 | 0.9451 | -0.1598 | -0.3018 | 1.0001 | 1.0001 |
| 100 | 0.8010 | 0.6328 | 0.6270 | -0.2821 | -0.4471 | 0.4580 | 0.4664 |
| 316.2 | 0.6310 | 0.4534 | 0.4483 | -0.1859 | -0.2613 | 0.3250 | 0.3312 |
| 1000 | 0.5729 | 0.3985 | 0.3941 | -0.0808 | -0.1046 | 0.2900 | 0.2952 |
| 2512 | 0.5539 | 0.3769 | 0.3740 | 0.0288 | 0.0785 | 0.2840 | 0.2874 |
| 1e+04 | 0.6263 | 0.5018 | 0.5051 | 0.2348 | 0.4349 | 0.2500 | 0.2450 |

The point-kinetics ratios, PK/TFM = |PK_model|/|PK_TFM| (two
point-kinetics transfers, the TFM's from the P9c targets; not
|PK|/|ref|), and the self errors (|theta|/|PK| - 1) at m = 2,
and the m = 4 kernel against m = 2:

| omega (rad/s) | PK/TFM x-z | PK/TFM ctrl | self err x-z | self err ctrl | self err TFM | r_xz(4)/r_xz(2) |
| --- | --- | --- | --- | --- | --- | --- |
| 0.01 | 1.0520 | 1.0732 | 2.77e-06 | 1.05e-06 | 1.77e-04 | 0.999958 |
| 0.1 | 1.0521 | 1.0727 | 2.62e-05 | 8.70e-06 | 2.65e-04 | 0.999960 |
| 1 | 1.0528 | 1.0718 | 5.78e-05 | 1.33e-05 | 4.17e-04 | 0.999963 |
| 3.162 | 1.0518 | 1.0693 | 5.25e-05 | 8.35e-06 | 4.34e-04 | 0.999965 |
| 10 | 1.0462 | 1.0551 | -4.72e-05 | -3.16e-05 | 3.20e-04 | 0.999976 |
| 25.12 | 1.0177 | 0.9867 | -5.85e-04 | -2.24e-04 | -3.80e-04 | 1.000036 |
| 31.62 | 1.0001 | 0.9480 | -9.10e-04 | -3.26e-04 | -8.42e-04 | 1.000072 |
| 100 | 0.7978 | 0.6284 | -3.99e-03 | -9.78e-04 | -7.96e-03 | 1.000431 |
| 316.2 | 0.6269 | 0.4495 | -2.71e-03 | -7.37e-04 | -9.24e-03 | 1.000613 |
| 1000 | 0.5963 | 0.4233 | 2.46e-02 | 3.95e-03 | 6.63e-02 | 1.000236 |
| 2512 | 0.6006 | 0.4339 | 8.54e-02 | 2.25e-02 | 1.77e-01 | 0.999574 |
| 1e+04 | 0.6975 | 0.5902 | 1.08e-01 | 4.92e-02 | 2.34e-01 | 0.999082 |

The self error of the TFM kernel rises to 0.234 at 1e4 rad/s, and that
of the x-z surrogate to 0.108, so the point-kinetics summary is judged
only to 316.2 rad/s (C-x3). At 25.12 and 31.62 rad/s r_xz is 1.0176 and
1.0001 at m = 4, against r_1D of 0.9841 and 0.9451.

**Provenance and limits.** The record holds the two chunk manifests,
the two gathers (`gather/plain`, `gather/overlap`), the owl overlap and
the tolerance spec written before the first chunk
(`tolerance/tolerance.json`, sha256 `c77497ff`). The limits are those
of 15.14: y is homogenized with no y leakage, the f values depend on
the control matching the 1-D record (V-x6 passes), and the 1-D tally
uncertainty is not propagated.

## 16. The MSRE surrogate with flowing fuel (P6d)

The MSRE results of this section are on deck c2, not regenerated on deck
c3, the deck of record since TASK-20261012-04 P12 (`docs/MSRE_OPENMC_TFM.md`,
"Deck c3 and the records of record (P12)").

Phase P6d of card TASK-20261015-01 (branch `wp2-p6d`, base master
`709efce`; runs only, no source change). It reads the MSRE sets of
section 14 through the flowing states and kernels of section 13: the
static readings M1 and M2, the flowing state M3, the circulation loss M4
and its comparison with the TFM M5, the salt-free emission share M6, the
flowing kernels against the exact reference M7 and M7h, the routes M8,
the kernels of record M9, and the ratio of the flowing to the static
kernel M10. Every value is from the record
`00runs/wp2_surrogate/2026-11-12/p6d/` (manifest sha256 `d45272f9`; run
tree list `tree.sha256`, `6216e9fc`) unless a line names another file:
`readings/static.json` (M1, M2), `flow.json` (M3 to M6), `m7.json` (M7,
M7h), `m8_native.json` and `m8_haswell.json` (M8), `kernels.json` (M9,
M10) and `summary.json` (the verdicts, `badd25e3`). The driver is
`driver/p6d_driver.py` (sha256 `6107ae7e`, recorded before the first
value); its settings, fixed before any criterion value was computed, are
`driver/settings.md` (`a8b9c8b0`). The code under test is
`src/msrnoise/surrogate.py` (`5759eda6`) and `src/msrnoise/flowing.py`
(`496a4522`) of `709efce` (`src_dirty` false), on owl at 6 threads, the
native SkylakeX kernel, plus a Haswell leg of M8. The 1-minute load at
the start of the parts was 11.7 to 19.1 (`load_1min_start`), so the
wall times in 16.8 are not timings of the code.

The driver has a `--help`:

```text
usage: p6d_driver.py [-h] --out OUT --part
                     {m0,static,flow,m7,m8,kernels,summary}
                     [--leg {native,haswell}]
```

All eight parts exited 0 (`readings/exits.txt`), and `summary.json` lists
no stop. The static readings (M1, M2) are static agreement with the CE
run and verify no frequency response. The flow model is approximation
(6m), validated against one measured number only. The set is a "diffusion
surrogate" condensed from an OpenMC CE run of the MSRE `c2` deck: it is
not the TFM and not an MPACT result.

### 16.1 Items the reader should see first

Nothing below was tuned after a value was seen. Five readings need the
reader's attention before the passes do:

1. **Salt-free emission, eta = 0.214.** Of the 188 kept slices, 76 hold
   no salt (`nu_sigma_f` = 0 in both groups). In the case of record 0.214
   of the delayed emission is placed in those slices, because the
   precursors are carried through the whole slab at one speed
   (`flow.json`, M6). This is 214 times the bound of 1e-3 that reads
   "negligible" and 21 times the 1e-2 that reads "stated"; the reading is
   "stated, a bias of approximation (6m)". The variants give 0.2127 to
   0.2185, CASMO-4 and CASMO-8 0.2147 and 0.2148, and the record route
   0.2089. The record cannot tell whether this bias is what makes M4 read
   consistent: M4 matches one number, and a bias of this size could be
   compensated by another error of the flow model. No run here separates
   the two.
2. **CASMO-2 against CASMO-8 on the kernels, e = 7.335.** The same K7 form
   as TRIGA's (section 11.8, item 4: e = 0.889 for CASMO-2 against
   CASMO-8, 0.880 for `K / R_d0`) gives 7.335 on the MSRE flowing kernels
   (7.292 for `K / R_d0`), a factor 8.25 above TRIGA's (the quotient of
   the two printed values). As in section 11.8, the two structures cover
   different energy ranges in their lowest group, so this number is not
   the error of either structure. The same record stores the
   group-independent fission-mode pair, e = 0.0757 (0.0669 for
   `K / R_d0`; `M10.e_C2_C8.fission_modes_e_max`, section 16.6), so the
   factor of 8.25 holds only for the unequal-bin K7 pair (fission-rate
   detectors times lowest-group absorption modes). The record does not
   explain why that K7 number grows from TRIGA's 0.889 to 7.335, and the
   reading has no band.
3. **The two D routes differ by 3717.3 pcm in the static reading.** On the
   plane set (D_plane and Sigma_L, the set of record because P4c3's Q8
   read "fixed") Delta rho_FV is -359.61 pcm at m = 8 (Richardson
   -359.66); on the record route (D4', no Sigma_L) it is +3357.7 pcm
   (Richardson +3357.67). The record route lies above the 2000 pcm that
   stops the phase when a route is the case of record; it was not the
   case of record, and the rule of the card makes the plane set primary
   (OQ-60). The difference of 3717.3 pcm is the subtraction of the two
   values just given. P6b's reading of the axial leakage that the
   zero-flux face stands for, Delta rho_vac = 3992.1 pcm, is of the same
   size; it enters Delta rho_FV and has no band, and nothing here
   decomposes the difference of the routes.
4. **M5, -3.48 % against the TFM, from one deck and one library.**
   The circulation loss of the surrogate, 208.570 pcm, is 3.48 % below
   the TFM's 216.0895 pcm (P8, F2, C2). The reading is "the two models
   agree" (within 15 %), and the two share the deck (MSRE `c2`) and the
   nuclear data, so the agreement shows two reductions of one model
   agree: a common cause, not a validation.
5. **M7h is outside the reference's reach.** The harmonic reference
   returned at none of the three frequencies; it raises `ValueError` in
   its own criticality scan on this 373.06 cm slab (16.5). It is read
   "outside the reference's reach", not a failure, and no other route
   stands in for it. The only comparison with an exact reference is
   therefore M7's box sources (16.5).

Two statements that may read as passes are not: the M4 match with 212 pcm
is one measured number, and the static readings M1 and M2 are static
agreement.

### 16.2 Case of record, flow map, and the set

1. **Primary set and route (OQ-60).** P4c3's Q8 read "fixed" (owner
   ruling "approve 20-59", 2026-11-06), so the case of record is the
   plane set of CASMO-2: `with_plane_homogenization` of P6b's record set
   with `plane.npz` (`readings/m0.json`: the three plane sets, written to
   `plane_sets/` and read back, with sha256 equal to the built sets;
   CASMO-2 `7f6f5005`). The record route (the record set of P6b, D4', no
   Sigma_L) is always reported beside it. The mesh of record is m = 8
   (dz = 0.248046875 cm, 1504 cells). k_CE is `k_combined[0]` of the
   record export's `ce_reference.npz`: 0.9908952 (`static.json`).
2. **Inputs (M0).** The P6b manifest sha256 equals `38d58c96`; all 228
   lines of its `tree.sha256` verify (no mismatch); the three plane sets
   and the five single-replica plane sets are evaluable and pass `read`.
3. **The slab.** The kept range is 188 slices, L = 373.0625 cm, deck
   z from -89.814 to 283.2485 cm. The card projected 375.05 cm, 189
   slices and 77 salt-free slices, and tau_L = 4.47 s (item 7 of the
   card's P6b N4 addendum); the record has 373.0625, 188, 76 and
   4.575114 s (item 5), and the record is used throughout.
4. **The unresolved slices.** The plane set takes D4' instead of D_J on
   its unresolved slices (the rule of OQ-43 in
   `with_plane_homogenization`): CASMO-2 thermal on 69 slices (63
   salt-free and the core slices 86 to 91), fast on 16 (P6b's N10
   addendum, section 14.3).
5. **The flow map (OQ-59, card values).** One salt speed for the whole
   slab. Primary: u = 170.027/9.4 = 18.08798 cm/s, tau_L = 25.2 s - L/u =
   4.575114 s, return fraction 1. Variants: V-D, u = 170.027/8.4 =
   20.2413 cm/s with tau_L = 6.769251 s; V-V, u = L/20.7 = 18.0223 cm/s
   with tau_L = 4.5 s; V-L+ and V-L-, the primary u with tau_L x 1.1
   (5.032625 s) and x 0.9 (4.117603 s). The static companion is
   `static_state` of the same set and m (u = 1e-8 cm/s, open inlet).
   tau_L is positive in every case.

### 16.3 Static readings (M1, M2)

M1 reads the static state against the CE run with `static_comparison`
(section 10; P4c2's axial currents). Delta rho_FV = 1e5 (1/k_CE - 1/k_FV),
the Richardson value uses meshes 4 and 8 at order 2 (the observed order
over m = 2, 4, 8 is 1.992 on the case of record), and e_F is the fission
production of the FV state against the CE run per slice at unit total,
`max |F - F_CE| / max |F_CE|`.

Plane route (case of record in bold):

| Structure | Delta rho_FV, m = 2 (pcm) | m = 4 | m = 8 | Richardson | e_F (m = 8) | max e_J,FV (m = 8) |
| --- | --- | --- | --- | --- | --- | --- |
| **CASMO-2** | -358.76 | -359.44 | **-359.61** | -359.66 | 0.0310 | 0.183 |
| CASMO-4 | -331.58 | -332.22 | -332.39 | -332.44 | 0.0380 | 0.275 |
| CASMO-8 | -285.99 | -286.70 | -286.88 | -286.94 | 0.0423 | 0.361 |

Record route:

| Structure | Delta rho_FV, m = 2 (pcm) | m = 4 | m = 8 | Richardson | e_F (m = 8) | max e_J,FV (m = 8) |
| --- | --- | --- | --- | --- | --- | --- |
| CASMO-2 | 3357.91 | 3357.73 | 3357.68 | 3357.67 | 0.0667 | 0.358 |
| CASMO-4 | 3381.97 | 3381.77 | 3381.72 | 3381.71 | 0.0696 | 0.478 |
| CASMO-8 | 3438.16 | 3437.93 | 3437.87 | 3437.85 | 0.0664 | 0.488 |

Readings on the case of record, m = 8 (the bands of the card):
|Delta rho_FV| = 359.61 pcm is at most 500, "adequate"; e_F = 3.10 % is at
most 5 %, "adequate" (`summary.json`, M1). The record route would read
"adequate with the stated error" on e_F (6.67 %, at most 15 %) and, on
Delta rho_FV, above 2000 pcm (16.1, item 3). The slice fluxes e_phi of
the case of record are 3.55 % and 1.66 % per group; Fick's law against
the CE axial current (S4's e_J, a property of the set, not of the mesh)
is 0.868 and 0.195 per group, and the largest per-group balance residual
over the removal rate is 7.85e-3 and 3.93e-2. Reported beside it from
P6b's readings: Delta rho_L = 10.88 pcm (R4(b)'), Delta rho_T = 3.60 pcm,
and Delta rho_vac = 3992.1 pcm (R4(a2)). Nothing is subtracted.

M2 (S6) takes the five single-replica CASMO-2 plane sets (seeds 2601 to
2605, each built as in P4c3's Q7: the seed's Z set, D from the pooled
record mask with the seed's D4' and its own D_J, its own Sigma_L), and
`se_rho = 1e5 sd(1/k_FV,r; ddof 1) / sqrt(5)` at m = 8. The values of
k_FV are 0.98781, 0.98716, 0.98712, 0.98722, and 0.98756 (the five seeds
in order); se_rho = 13.72 pcm against the bound of 50 pcm: passes. The
same five sets on the record route give 10.75 pcm (reported). The static
readings are static agreement with the CE run.

### 16.4 The flowing state, the circulation loss, and the TFM (M3 to M6)

**M3.** `flowing_state` at m = 4 and 8 of the case of record, V-D, V-V,
V-L+, V-L-, CASMO-4 and CASMO-8 (primary map, plane sets) and the record
route passes the dominant-mode checks in every case: no refusal, a real
dominant eigenvalue, positive flux and adjoint in every group, and the
slope signs (`flow.json`, `M3.pass_`). On the case of record at m = 8,
k_flow = 0.985348 and k_static = 0.987377, the second-to-first eigenvalue
ratio is 0.7548 (0.7375 to 0.8014 over all cases and meshes).

**M4.** The circulation loss is
`drho_s = 1e5 (1/k_flow - 1/k_static)` on the same set and m:

| Case | m = 4 (pcm) | m = 8 | Richardson | m = 8 against 212 pcm |
| --- | --- | --- | --- | --- |
| **CASMO-2, primary** | 208.56 | **208.57** | 208.57 | -1.62 % |
| V-D | 229.64 | 229.65 | 229.66 | +8.33 % |
| V-V | 207.87 | 207.88 | 207.88 | -1.94 % |
| V-L+ | 210.13 | 210.13 | 210.14 | -0.88 % |
| V-L- | 206.92 | 206.92 | 206.93 | -2.39 % |
| CASMO-4, primary | 209.17 | 209.18 | 209.18 | -1.33 % |
| CASMO-8, primary | 208.14 | 208.15 | 208.15 | -1.82 % |
| Record route, CASMO-2 | 206.74 | 206.74 | 206.75 | -2.48 % |

The reading uses the m = 8 value of the case of record (a decision of the
settings, 16.7): x = drho_s/212 - 1 = -0.0162, |x| <= 0.15, "consistent"
(the 212 pcm is P8 F2's measured value). Against DALTON's 203 pcm the
ratio is +2.74 %. The replica spread, from the five single-replica plane
sets each with its own kept length (365.125 or 367.109 cm) and its own
tau_L, is se = 0.0169 pcm (bound 10 pcm: passes); with the record's
tau_L for all five it is 0.110 pcm (reported). It is much smaller than
M2's 13.72 pcm, presumably because both states of a difference come from
one set, so most of the replica's static offset cancels (not tested
here). It measures the replica spread of the condensation only, not a
model error.

**M5.** P8's F2 `drho_mean_pcm` for C2 (the primary TFM case) is 216.0895
pcm (`p8_eval.json`, sha256 `9e2488ee`, verified). drho_s/drho_TFM - 1 =
-0.0348; |x| <= 0.15 reads "the two models agree". The two share the deck
and the nuclear data (common cause); the card calls (6m) coarser than P8's
network (OQ-61), so agreement here shows that two reductions of one deck
are consistent on this number, not that either flow model is right.

**M6.** eta is the sum of lambda_i C0_i dx over the cells of the salt-free
slices and the families, over the same sum over every cell, at the flowing
state. Case of record, m = 8: 0.2140 (76 slices, 0 to 31 and 144 to 187
for the CASMO-2 sets). See 16.1, item 1.

### 16.5 Flowing kernels against the exact reference (M7, M7h)

**M7** follows P6c's L3' (OQ-66, fixed on 2026-11-10 before this phase:
the reference at the exact system's own critical factor, the error bound
and the order judged as in L3'). One-cell box sources of density 1/dz in
group 0 and group 1 at the cell centres nearest deck z = -12, 20, 85, 150
and 182 cm (each has at least one slice inside the kept range, so none
was dropped at m = 4 or 8; the source slices are 39, 55, 88, 120, and
136). The FV side is `noise_kernel` on `flowing_state` of the case of
record with flux detectors on every cell; the reference is
`point_source_response` on the critical system at its own factor
s = 1.0148708, found by `critical_nu_sigma_f` with `steady =
'multiple_shooting'` (383.2 s, under the 900 s stop), with the loop
(`loop_time_s` = 4.575114 s, return fraction 1) and zero-flux faces, the
root medium the slice with the largest fission production (slice 88).
The 260 reference calls took 40.5 s. s differs from 1/k_FV by 6.1e-7
(`k_FV` = 0.9853477; the difference is computed here from the two printed
values). e is `max_i |K - R| / max_i |R|` per response group, never
pooled.

| Judged | Bound | Measured |
| --- | --- | --- |
| (a) e at m = 8, source and omega in Omega_G (10 to 1e3 rad/s, 9 values) | <= 5e-3 | largest 5.69e-4 (omega = 1e3, source in group 0, response group 1, z = 182 cm) |
| (b) order log2(e(4)/e(8)) at 1e3 rad/s, every key | >= 1.6 | smallest 1.850 |
| (c) e(8) < e(4), every key and omega in Omega_G | strict | holds; the largest ratio e(8)/e(4) is 0.277 |

M7 passes. Reported: the orders at 10 rad/s lie in 1.860 to 2.013 and at
100 rad/s in 1.854 to 2.027 (not judged; P6c's L3' read 1.06 to 1.69 at
10 rad/s on TS-1-F, a different system); at omega in Omega_W below
10 rad/s (m = 8) the largest e is 1.49e-4; at Omega_DC it is 2.45e-4,
3.14e-4, 5.80e-4, and 7.52e-4 at 0.01, 0.03, 0.1, and 0.3 rad/s; with one
complex amplitude fitted per (m, source, group, omega) over both
response groups the largest e at m = 8 in Omega_G is 5.79e-4. The card
estimated about 130 reference calls on the kept slices; the record has
260, which covers both meshes and both source groups.

**M7h.** `harmonic_reference_cell_averages` with the M7 critical regions,
the slice of the largest fission production as root medium, zero-flux
faces and the default path, at omega = 10, 100 and 1e3 rad/s, against the
FV whole-slab group-0 absorption mode. It raised `ValueError` at all
three frequencies with one message, since the scan does not depend on
omega:

> no positive-fundamental criticality root in [0.25, 4.0]; 515 root(s)
> between 0.356988 and 3.99107 have a numerically undetermined steady
> null state (estimated flux-shape error, worst group relative to its own
> maximum, above 1e-03 against a multiple-shooting solve): L = 373.062 cm
> is beyond the numerically resolvable slab length for this material

Read as "outside the reference's reach" (the P6 addendum's PW3), not a
failure; no frequency returned, so no e is available, and the whole-slab
forcing has no exact reference here. M7's steady route
(`critical_nu_sigma_f`, multiple shooting) does return on the same slab.

### 16.6 Routes, kernels of record, and K_flow/K_static (M8 to M10)

**M8** applies K3's rule to the flowing operator at m = 2 on the case of
record: per (omega, detector), `max |K_f - K_a|` over the absorption
modes against `10 kappa_1 eps max |K_f|`, with kappa_1 the 1-norm
condition number of the dense coupled block with the loop
(2.16e6 to 5.66e8 over Omega_DC and Omega_W). The largest ratio of the
difference to `kappa_1 eps max |K_f|` is 1.588e-4 on the native kernel
(SkylakeX) and 1.515e-4 on Haswell, against the bound 10: passes on both
(`m8_native.json`, `m8_haswell.json`). The fission modes, reported, give
1.966e-4 and 1.948e-4. At m = 8 both routes were written; their
difference is at most 1.08e-11 relative on the absorption modes and
1.47e-11 on the fission modes (`kernels.json`).

**M9.** The kernels were written with `write_kernel` and read back
bitwise, on Omega_DC and Omega_W (17 frequencies, 22 detectors, 33 modes:
the ten core windows of 17.0027 cm and the whole slab, the lowest-group
flux and the fission rate per window, absorption in each group and the
relative fission mode per window):

| Kernel | sha256 (first 8) |
| --- | --- |
| `casmo-2_m8_forward` (case of record) | `42184a6a` |
| `casmo-2_m8_adjoint` | `27a6d403` |
| `casmo-8_m8_forward` | `28d79086` |
| `casmo-2_m8_static_forward` (static companion) | `1e6b1637` |

Their labels carry the ten approximations of `MSRE_PLANE_APPROXIMATIONS`
(item (6m) for the flowing ones). The three CASMO-2 kernels carry as the
model error M1's Delta rho_FV, Richardson value, e_F, and e_J,FV, M1's
reading, M4's drho_s with its reading and replica spread, Delta rho_vac
and Delta rho_L, the Q8 decision, and the D4' note of 16.2. The CASMO-8
kernel of P6d carried only its own Delta rho_FV, e_F, and e_J,FV, with
no `circulation_loss` and no `M1_reading` (REV-d45272f-01). The
supplement `00runs/wp2_surrogate/2026-11-12/p6d-s1/` (manifest
`e6af88d1`, `README.md`, `readings/s1.json`) supersedes only
`kernels/casmo-8_m8_forward` of P6d: K, R0 and the frequencies are
bitwise equal, and its `model_error` now also carries
`circulation_loss`, this kernel's own drho_s = 208.1488 pcm at m = 8
(208.1412 at m = 4, Richardson 208.1514), and `M1_reading`. The M4
reading "consistent" and the replica spread (0.0169 pcm) in it, and the
M1 reading "adequate" (Delta rho_FV and e_F), are those of the case of
record (CASMO-2, m = 8), labeled so. M1's and M4's bands are not applied
to CASMO-8: the card judges only the case of record, and CASMO-4 and
CASMO-8 are reported. K6, the scaling of (phi_0, C_0) by c, holds on both
routes: for c = 2 and 0.25 the kernels equal c K bitwise (difference 0.0);
c = 3, not judged, gives 4.21e-12 relative (forward) and 5.94e-16
(adjoint).

**M10** (reported, no band). K_flow / K_static on omega = 10^(-2 + k/40)
rad/s, k = 0..120 (0.01 to 10 rad/s), per detector and mode, is in
`readings/m10_ratio.npz` (`282ca4b6`). Over every detector and mode
|K_flow / K_static| lies in 1.259 to 2.635. For the whole-slab
fission-rate detector and the whole-slab group-0 absorption mode,
|ratio| is 2.361 at 0.01 rad/s and 1.337 at 10 rad/s, its phase is -0.0057
rad at 0.01 rad/s and -0.160 rad at 10 rad/s, and |ratio| has one local
extremum on the grid, a maximum of 2.568 at 0.2239 rad/s; the nearest
circulation frequency 2 pi n / 25.2 s is 0.2493 rad/s (n = 1). No other
extremum of |ratio| appears at the grid's resolution. The phase has
its own features (`kernels.json`, M10 `primary_pair.arg`): a minimum
of -0.461 rad at 0.2512 rad/s, beside n = 1, and a second feature at
0.4732 to 0.5012 rad/s (-0.2904 and -0.2976 rad), beside n = 2
(0.4987 rad/s). The e(C2, C8) of 16.1, item 2, is the max over Omega_W of
`max |K_2 - K_8| / max |K_8|` over absorption modes per (omega,
fission-rate detector): 7.335 (7.292 for `K / R_d0`), and 0.0757 (0.0669)
for the fission modes.

### 16.7 Judgment calls

The settings were written before any criterion value was computed
(`driver/settings.md`). Where the card left a choice, the implementation
made these calls:

1. M2's construction of the single-replica plane sets follows P4c3's Q7
   (the pooled record mask for D, each seed's own D4', D_J and Sigma_L),
   and `ddof = 1`; a non-evaluable seed would have failed M2.
2. The replica se of M4 uses each seed's own L and tau_L; the record's
   tau_L for all five is reported beside it.
3. The M1 and M4 readings are judged on the m = 8 value of the case of
   record; the Richardson values are reported.
4. M6 calls a slice salt-free when `nu_sigma_f` is zero in every group
   of its region.
5. M7: the source cell is the nearest centre (a tie would raise), a
   source is kept only if its slice has at least one neighbour inside the
   range, the reference's root medium is the slice with the largest
   fission production, and e is per response group. The judged
   frequencies are Omega_G at m = 8, and Omega_G at m = 4 for the orders.
6. M7h runs the default path of the harmonic reference, with its own
   criticality scan on the critical (nu_sigma_f x s) regions.
7. M8's kappa_1 is the 1-norm condition number of the dense coupled block
   with the loop at nu_sigma_f / k_FV; it runs at m = 2 on both BLAS
   kernels.
8. M10's e(C2, C8) takes K7's form: fission-rate detectors against the
   lowest-group absorption modes.
9. The window detectors are the group-1 flux and the fission rate; the
   windows are whole slices whose centres lie in
   [17.0027 j, 17.0027 (j + 1)) cm of deck z.
10. The record route's C2 flowing state is run on the same primary map.
11. The Haswell leg is run for M8 only; the other parts run on the native
    kernel only.

No criterion of this phase was changed after its values were seen. The
bounds of M7 (a) and (b) are P6c's L3' values, fixed for this phase on
2026-11-10 (OQ-66); those values were themselves chosen after P6c's L3
results were seen (section 13.3, item 5). The quotient 8.25 and the
difference 3717.3 pcm in 16.1 are arithmetic on printed values and are
not readings of the record.

### 16.8 Wording, cost, and limits

The record writes four statements (`wording` in `summary.json`): the
static readings are static agreement; the flow model is approximation
(6m), validated against one measured number; the set is a "diffusion
surrogate", not the TFM and not an MPACT result (all three in the
paragraph after the driver's usage line); and the plane set takes D4'
on the unresolved slices of 16.2, item 4.

The parts took 1.3 s (M0), 2.5 s (static), 3.2 s (flow), 1676.9 s (M7),
24.9 s and 42.1 s (M8, native and Haswell), and 50.7 s (kernels), about
30 minutes in all, at a 1-minute load of 12 to 19.

Limits:

1. The flow model is approximation (6m): one salt speed, the core channel
   speed, for the whole slab; the downcomer and the head flow are not
   represented; the rest of the circulation is a pure delay with return
   fraction 1. One measured number (212 pcm) checks it, and eta (16.1,
   item 1) is a bias of the model.
2. The static agreement of M1 and M2, and the agreement of M4 and M5 with
   one number, do not verify a frequency response. The kernels were
   checked against the exact reference in a box-source test at five
   positions and nine frequencies, not against the MSRE or an MPACT run.
3. The kernels are judged against the exact reference only from 10 to
   1e3 rad/s. Below 10 rad/s (1 to 5.6 rad/s and Omega_DC) e is reported
   (1.49e-4, up to 7.52e-4), not judged: the 1/omega pole and the
   first-order precursor rows make a low-frequency error a different
   quantity (section 13.5, item 3).
4. M7h gives no check of the whole-slab forcing (16.5).
5. M5's agreement is common cause.

Pointer (card TASK-20261201-01 R4a1): `noise_sim.cell_system(state, ...)`
builds a per-cell `CellSystem` from a `flowing_state` of this section
for `noise_sim.kernel` and `feedback.kernel` (`docs/NOISE_OUTPUT.md` 21).

### 16.9 Files

| Path (under `00runs/wp2_surrogate/2026-11-12/p6d/`) | Content |
| --- | --- |
| `manifest.json`, `tree.sha256` | completion marker (`d45272f9`), sha256 list (`6216e9fc`) |
| `driver/` | driver, `run.sh`, `settings.md`, `mutants.md`, `SHA256SUMS` |
| `plane_sets/` | the plane sets of the three structures and of the five seeds |
| `kernels/` | the four kernels of M9 (`casmo-8_m8_forward` superseded by `p6d-s1`, 16.6) |
| `readings/` | per-part JSON, logs, `m10_ratio.npz`, `summary.json` |

## 17. Static importance against the TFM (P5s)

Phase P5s of card TASK-20261015-01 (branch `wp2-p5s`, runs only; no
transport and no source change). It compares the axial shape of the
birth importance of the plane-set surrogate with the importance of the
TFM's pooled fission-matrix operator on R1's ten z-layers, and on
mesh A's four. It completes the static record: section 10.9 gives the
forward shape, this section the adjoint shape. The comparison is a
common-cause comparison of two reductions of one CE model (the deck and
the nuclear data are shared; section 15). It is static: it verifies no
frequency response. Every value below is from the record
`00runs/wp2_surrogate/2026-11-12/p5s-3/` (manifest sha256 `2a5e18e2`;
`run_record.json` `cb89c2fa`; driver `driver/p5s.py` `8a166887`,
hashed in `driver/SHA256SUMS` before the run) unless a line names
another file. Readings are reported, not judged.

### 17.1 Definitions (fixed before the run)

Surrogate, per FV cell n, from `st = static_state(set, m)` and
`st.problem`:

- P_n = sum_h nu_sigma_f,h(n) phi0_h(n).
- N_n = [sum_g psi0_g(n) chi_prompt,g(n)] [sum_h (1 - B_h)
  nu_sigma_f,h(n) phi0_h(n)] + sum_i psi0_C,i(n) [sum_h beta_ih
  nu_sigma_f,h(n) phi0_h(n)], with B_h = sum_i beta_ih.
- Layer i holds the cells with centers in [-40 + 6i, -34 + 6i] cm:
  p_S,i = sum dx P_n / k_FV and I_S,i = (sum dx N_n / k_FV) / p_S,i.
  Over the normalization layers (`norm_layers`: R1 all ten layers,
  not the counted 3 to 9; mesh A layers 0 to 2 under ruling 2,
  17.5), p^_S,i = p_S,i / sum_j p_S,j and
  I~_S,i = I_S,i / sum_j p^_S,j I_S,j.

TFM, per replica r (five replicas, the export pins of
`configs/tfm/triga_p3_R1.yaml`): `op = build_operator(open_artifact(
export_r, pin=...), 'R1', grouping='pooled')`; p_T,i is the sum of `x0`
over the states whose `state_bin` lies in layer i, and I_T,i the sum of
`x0 psi` over those states divided by p_T,i. There is no
renormalization on R1 (sum_i p_T,i I_T,i = psi^T x0 = 1). The record
holds the mean and the replica standard error (n = 5) per layer.

The core set is layers 3 to 9 (P9's, section 15); layers 0 to 2 are
computed and listed, not counted. Mesh A has four z layers, [-40, 40] cm
in 20 cm steps, with bins `ix + 8 (iy + 8 iz)`.

### 17.2 Reading classes

1. I-a: e_I is the largest over the counted layers of
   |I~_S,i - mean I_T,i|, divided by the largest counted mean I_T,i.
   Class "within 2 %" when e_I <= 2e-2, "within 10 %" when <= 1e-1,
   else "differs"; edges inclusive, as in P9.
2. I-b: the same for the worth share w_i = p^_i I~_i on both sides,
   with the TFM's denominators.
3. I-c: per counted layer, |I~_S,i - mean I_T,i| / se_T,i; a value of
   at most 2 is "not resolved at the TFM's precision". If the largest
   se_T,i / mean I_T,i exceeds 2e-2 the class "within 2 %" is not
   awarded.
4. I-d: the spread max/min of the importance over the counted layers on
   each side, so that a flat importance is not read as agreement.
5. I-e (sensitivity): the CASMO-4 and CASMO-8 plane sets, m = 4 against
   m = 8, the surrogate of P4b's record, and the TFM with
   `grouping='blind'`.
6. I-f: mesh A, reported with the counted set of 17.5.

### 17.3 Validity checks

Judged before any reading. All pass on both legs (native, and
`OPENBLAS_CORETYPE=Haswell`, six threads, owl; `run_record.json`,
`validity`).

| Check | Rule | Measured |
| --- | --- | --- |
| I0 pins | the plane-set sha256 values, the five export pins, `surrogate.py` | all match; `surrogate.py` `5759eda6` |
| I1 identity | abs(sum dx N_n / k_FV - 1) <= 1e-10, every set and m | 2.22e-16 (both legs) |
| I2 TFM | abs(psi^T x0 - 1) <= 1e-12; abs(sum_i p_T,i - 1) <= 1e-12; Perron residuals <= 1e-10; psi > 0 (17.4) | 3.33e-16; 4.44e-16; left 3.41e-14, right 2.70e-16; holds |
| I3 mapping | e <= 2e-2 on R1 (casmo-2, m = 8, pooled); layers reversed and shifted by one both > 2e-2 | 4.878e-3; reversed 0.926; shifted 0.466 (native) |
| I4 legs | native against Haswell within 1e-9 relative abs-max on I~_S and I_T | 4.78e-15 (`seed1__R1__pooled__I`) |
| I5 order | driver hashed before the run; surrogate side, I0, and I1 written before the first export is opened | holds, both legs |

I3 is P9's layer-share measure (section 15; V5 there read 4.88e-3).
In I4 the layers without production read 0/0 (17.5); the legs agree on
where these entries are, and the finite entries are compared.

### 17.4 Post-results ruling 1: I2 positivity

The card read I2's positivity as: psi > 0 on every state with x0 > 0.
It failed on the first run (record `p5s`, manifest sha256 `0556021e`)
on R1 only: 59 to 69 states per pooled replica, and one state in each
of the blind seeds 1, 4, and 5 (card entry of 2026-11-13). Mesh A
passed. The owner ruled on 2026-11-13, after seeing this, to restate
the positivity over the states whose static fission column K0 is
nonzero, to report the empty-column states with their count and x0
share, and to rerun with the changed driver (record `p5s-2`). The
reasoning is that a state with an empty K0 column (births in a bin with
no tallied production, mostly delayed-born) has psi = 0 as the correct
left Perron component. The rule as first written was fixed before the run; it is the rule
that failed.

In `p5s-3` (`run_record.json`, `validity.I2.per_leg.native`) the
empty-column states are, per pooled R1 replica, 59, 64, 69, 65, and 60
(seeds 1 to 5), with x0 share 2.84e-5, 3.70e-5, 4.76e-5, 5.72e-5, and
3.42e-5. The blind operator has 1 state in seed 1 (2.98e-6), seed 4
(2.78e-6), and seed 5 (9.15e-6), and none in seeds 2 and 3. Mesh A has
none. On all of them psi is exactly 0 (`empty_psi_exactly_zero_all`
true), psi > 0 holds on every other state with x0 > 0
(`psi_positive_all` true), and the original rule still fails
(`original_positivity_all` false). The pooled R1 empty states fall in
every layer (1 to 18 per layer; layer 3 has the most, 11 to 18).

### 17.5 Post-results ruling 2: mesh A's counted layers

The card counted all four layers of mesh A in I-f. R1 ends at
z = 20 cm, so A's layer 3, [20, 40] cm, has no production in either
model: p_S,3 = p_T,3 = 0, the importance is 0/0, and the four-layer
normalization makes all four layers undefined. The first rerun
(`p5s-2`) withheld I-f. The owner ruled on 2026-11-13: mesh A is
normalized over its fissile layers 0 to 2, which are the counted set,
and layer 3 is listed as having no fission in either model. The
original, four layers counted, is undefined and has no value. The
driver refuses the reading for a counted layer that is non-finite
(`p5s-3` holds the refusal unless p_S = p_T = 0 on the layer, as here).
The record has `no_fission_layers`: A `[3]`, R1 none, and
`norm_layers`: A `[0, 1, 2]`, R1 all ten.

One further change is stated plainly. The handling of 0/0 layers (the
non-finite layers are listed, and I4 compares finite entries at equal
non-finite positions) was added to the driver after a scratch smoke
run and before the run of record, and the owner accepted it with
ruling 2. The record `p5s-3` reran both legs and the summary with
the revised driver (`p5s.py` sha256 `8a166887`; I5 ties the legs to
the driver hash). Only the 16 mesh-A arrays of the surrogate side
changed; the R1 arrays and readings are bitwise those of `p5s-2`.
It supersedes `p5s` (I2 as first written failed) and `p5s-2` (I-f
withheld), which are history.

### 17.6 Readings: R1 (layers 3 to 9)

`run_record.json`, `readings.R1`; native leg (the Haswell leg agrees
within I4).

| Reading | Value | Class |
| --- | --- | --- |
| I-a e_I | 0.1195 (worst layer 9; largest ratio S/T 1.299) | "differs" |
| I-b e_w | 0.0728 (worst layer 5) | "within 10 %" |
| I-c | layer 3 not resolved (ratio 0.38); layers 4 to 9: 9.5 to 50.6 | one of seven not resolved |
| I-c largest se/mean | 8.67e-3 (layer 8) | below 2e-2: "within 2 %" not barred |
| I-d spread | surrogate 1.80; TFM 2.50 | reported |

The surrogate-to-TFM importance ratio over layers 3 to 9 reads 1.002,
0.944, 0.931, 0.971, 1.050, 1.128, and 1.299. The surrogate is lower
than the TFM's in layers 4 to 6 and higher at the top (layers 7 to 9); the surrogate's spread is smaller (1.80 against 2.50). The worth
share, which weights the importance by the fission share, is within
10 %: the difference at layer 9 is weighted down by its small share.
The sum over layers 0 to 2 (listed, not counted) carries a TFM
fission share of 3.3e-3 (mean p_T,0 to 2); their ratios over se_T are
1.69, 0.10, and 3.62.

Sensitivity (I-e, R1; `readings.R1.I_e`):

| Variant | e_I | class | e_w | class |
| --- | --- | --- | --- | --- |
| CASMO-2, m = 4 | 0.1194 | "differs" | 0.0727 | "within 10 %" |
| CASMO-4, m = 4 | 0.1333 | "differs" | 0.0826 | "within 10 %" |
| CASMO-4, m = 8 | 0.1333 | "differs" | 0.0827 | "within 10 %" |
| CASMO-8, m = 4 | 0.1282 | "differs" | 0.0794 | "within 10 %" |
| CASMO-8, m = 8 | 0.1283 | "differs" | 0.0795 | "within 10 %" |
| P4b record surrogate, m = 4 | 0.0849 | "within 10 %" | 0.0620 | "within 10 %" |
| P4b record surrogate, m = 8 | 0.0850 | "within 10 %" | 0.0621 | "within 10 %" |
| TFM `grouping='blind'` | 0.1195 | "differs" | 0.0728 | "within 10 %" |

m = 4 against m = 8 differs by 6.4e-5 (relative, primary set). The blind
grouping's I_T differs from the pooled one by 6.9e-7 (relative). The
class of I-a depends on the plane set: the P4b record surrogate
(history, section 11) reads "within 10 %" and the three newer sets read
"differs". The record does not say which is nearer the CE importance.

### 17.7 Readings: mesh A (layers 0 to 2, I-f)

`run_record.json`, `readings.A`; layer 3 listed (17.5).

| Reading | Value | Class |
| --- | --- | --- |
| I-a e_I | 0.0501 (worst layer 0; largest ratio S/T 0.885) | "within 10 %" |
| I-b e_w | 0.0259 (worst layer 2) | "within 10 %" |
| I-c | ratios 11.7, 13.5, 12.6; all resolved | none not resolved |
| I-c largest se/mean | 9.84e-3 (layer 0) | below 2e-2 |
| I-d spread | surrogate 2.52; TFM 2.29 | reported |

Sensitivity: e_I is 0.0396 to 0.0501 over the CASMO sets and 0.0773 for
the P4b record surrogate; e_w is 0.0226 to 0.0339; all are "within
10 %". The blind grouping reads e_I 0.0501, and its I_T differs from
the pooled one by 4.9e-7 (relative). Mesh A's I3 measure reads 7.9e-4
(reversed 0.149, shifted 0.992).

### 17.8 Limits

1. The TFM importance is the left Perron vector of the bin fission
   matrix, so within a bin it is weighted by the CE birth distribution
   of that bin (in-bin weighting). The surrogate importance is a
   plane-averaged (x-y homogenized) diffusion adjoint on 2 cm planes.
   Neither resolves the other's weighting (`run_record.json`,
   `limits`).
2. The comparison is common cause: one deck, one library. It is not a
   validation, and static agreement is not dynamic agreement.
3. The random-ray leg (P5a, P5b) was not run on this card (OQ-77).
4. A layer in which the mean TFM importance is not resolved (R1 layer 3)
   or that holds under 0.3 % of the fission share (R1 layers 0 to 2) says
   little about shape.
5. The I-a class on R1 depends on the plane set (17.6). R1's counted
   layer 9 has the largest ratio and a TFM fission share of 7.6e-2.

### 17.9 Files

| Path (under `00runs/wp2_surrogate/2026-11-12/p5s-3/`) | Content |
| --- | --- |
| `manifest.json`, `run_record.json` | completion marker (`2a5e18e2`), readings and checks (`cb89c2fa`) |
| `driver/` | `p5s.py` (`8a166887`), `run.sh`, `SHA256SUMS` |
| `native/`, `haswell/` | per leg: `surrogate.json` and `.npz`, `tfm.json` and `.npz`, `leg.json`, `provenance.json` |
| `logs/` | leg logs and exit codes |

Superseded, kept as history: `p5s/` (manifest `0556021e`, driver
`71c30fd7`; I2 failed as first written) and `p5s-2/` (manifest
`3aa94cda`, driver `e48af235`; I-f withheld); the hashes are from the
card entries of 2026-11-13.

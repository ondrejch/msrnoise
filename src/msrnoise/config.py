from __future__ import annotations

import hashlib
import json
import math
import re
from functools import lru_cache
from pathlib import Path

import yaml
from jsonschema import Draft202012Validator
from referencing import Registry, Resource

SCHEMA_DIR = Path(__file__).parent / "schemas"


class ConfigError(ValueError):
    pass


@lru_cache(maxsize=None)
def _registry() -> Registry:
    resources = []
    for path in sorted(SCHEMA_DIR.glob("*.schema.json")):
        contents = json.loads(path.read_text())
        resources.append((contents["$id"], Resource.from_contents(contents)))
    return Registry().with_resources(resources)


@lru_cache(maxsize=None)
def _validator(schema_name: str) -> Draft202012Validator:
    schema = json.loads((SCHEMA_DIR / f"{schema_name}.schema.json").read_text())
    return Draft202012Validator(schema, registry=_registry())


def _finite(data, path='$'):
    if isinstance(data, float) and not math.isfinite(data):
        raise ConfigError(f'{path}: non-finite number')
    if isinstance(data, dict):
        for key, value in data.items():
            _finite(value, f'{path}.{key}')
    elif isinstance(data, list):
        for i, value in enumerate(data):
            _finite(value, f'{path}[{i}]')


def validate(data: dict, schema_name: str) -> None:
    _finite(data)
    errors = sorted(_validator(schema_name).iter_errors(data), key=lambda e: e.json_path)
    if errors:
        detail = "; ".join(f"{e.json_path}: {e.message}" for e in errors[:5])
        raise ConfigError(f"{schema_name} validation failed: {detail}")

    if schema_name == 'material_set':
        # The schema's 'integer' type admits a float whose value is integral
        # (1.0); a bool is refused by the schema itself. Downstream the group
        # count is used in len() comparisons and range(), so require a real
        # int here.
        G = data['groups']
        if isinstance(G, bool) or not isinstance(G, int):
            raise ConfigError('groups must be an integer')
        for key in ('D', 'v', 'sigma_a', 'nu_sigma_f'):
            val = data['medium'][key]
            if isinstance(val, list) and len(val) != G:
                raise ConfigError(f'medium {key} must have one value per group ({G})')
        scatter = data['medium'].get('scatter')
        if scatter is not None and (len(scatter) != G
                                    or any(len(row) != G for row in scatter)):
            raise ConfigError('scatter must be a groups x groups matrix')
        # Prompt fission spectrum (flowing._chi_prompt_spectrum): required
        # for G >= 2 (no default spectrum, no in-group mode), optional and
        # exactly [1.0] for one group; one value per group, >= 0 (schema),
        # finite (_finite), summing to 1 within 1e-12.
        chi_p = data['medium'].get('chi_prompt')
        spectrum = (f'chi_prompt is the prompt fission spectrum: one value per '
                    f'group ({G}), nonnegative, summing to 1 within 1e-12, e.g. '
                    '[1.0, 0.0] for two groups with every prompt fission neutron '
                    'born fast')
        if chi_p is None:
            if G > 1:
                raise ConfigError(f'medium chi_prompt is required for a '
                                  f'{G}-group material: add medium.chi_prompt; '
                                  + spectrum)
        elif len(chi_p) != G or abs(sum(chi_p)-1) > 1e-12:
            raise ConfigError(f'medium chi_prompt {chi_p} is invalid: '+spectrum)
        elif G == 1 and chi_p[0] != 1:
            raise ConfigError(f'medium chi_prompt {chi_p}: a one-group prompt '
                              'spectrum is exactly [1.0] (or omit it)')
        for p in data['precursors']:
            beta = p['beta']
            if isinstance(beta, list) and len(beta) != G:
                raise ConfigError('precursor beta must have one value per group')
            if G > 1 or 'chi' in p:
                if 'chi' not in p:
                    raise ConfigError('precursor chi (per group) is required '
                                      'for multi-group materials')
                if len(p['chi']) != G or abs(sum(p['chi'])-1) > 1e-12:
                    raise ConfigError('precursor chi must have one value per '
                                      'group and sum to 1')
        # Delayed fraction per group: sum_i beta_ig < 1 for every group g (a
        # scalar beta applies to every group); not summed over groups.
        for g in range(G):
            beta_g = sum(p['beta'][g] if isinstance(p['beta'], list) else p['beta']
                         for p in data['precursors'])
            if beta_g >= 1:
                raise ConfigError(f'sum(beta) over precursor families must be '
                                  f'less than one in every group (group {g})')
    if schema_name == 'noise_case':
        f = data['frequency']
        if f['min'] >= f['max']:
            raise ConfigError('frequency min must be less than max')


class _UniqueLoader(yaml.SafeLoader):
    pass


def _unique_mapping(loader, node, deep=False):
    loader.flatten_mapping(node)
    result = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in result:
            mark = key_node.start_mark
            # config_path is set by load_yaml; a direct yaml.load with
            # _UniqueLoader reports the line only. The key keeps its old
            # formatting: tests pin the literal 'duplicate YAML key: <key>'.
            source = getattr(loader, 'config_path', None)
            where = (f'{source}:{mark.line + 1}' if source is not None
                     else f'line {mark.line + 1}')
            raise ConfigError(f'duplicate YAML key: {key} at {where}')
        result[key] = loader.construct_object(value_node, deep=deep)
    return result


_UniqueLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _unique_mapping)

# YAML 1.1 (PyYAML) resolves octal (010 -> 8), hexadecimal (0x1A), binary
# (0b101), base-60 (1:30 -> 90) and underscore (1_000) numbers silently.
# Config numbers are decimal: an int must read [-+]?(0|[1-9][0-9]*), a float
# must hold no ':' or '_'; anything else is a ConfigError (CLI exit 2).
# Registered on _UniqueLoader only; yaml.SafeLoader is unchanged.
_DECIMAL_INT = re.compile(r'[-+]?(0|[1-9][0-9]*)')


class _NonDecimalNumber(ConfigError):
    pass


def _refuse_number(node, kind: str):
    raise _NonDecimalNumber(
        f'YAML {kind} {node.value!r} at line {node.start_mark.line + 1}: only decimal '
        f'numbers are accepted (octal, hexadecimal, binary, base-60 and underscore '
        f'forms are refused); quote it to make it a string')


def _decimal_int(loader, node):
    if _DECIMAL_INT.fullmatch(node.value) is None:
        _refuse_number(node, 'integer')
    return yaml.SafeLoader.construct_yaml_int(loader, node)


def _decimal_float(loader, node):
    if ':' in node.value or '_' in node.value:
        _refuse_number(node, 'float')
    return yaml.SafeLoader.construct_yaml_float(loader, node)


_UniqueLoader.add_constructor('tag:yaml.org,2002:int', _decimal_int)
_UniqueLoader.add_constructor('tag:yaml.org,2002:float', _decimal_float)


def load_yaml(path: str | Path) -> dict:
    path = Path(path)
    try:
        # The loader instance carries the file path so that _unique_mapping
        # can name it (yaml.load would build the loader itself from the
        # class, with no way to pass the path through).
        loader = _UniqueLoader(path.read_text())
        loader.config_path = str(path)
        try:
            data = loader.get_single_data()
        finally:
            loader.dispose()
    except (yaml.YAMLError, OSError, _NonDecimalNumber) as exc:
        raise ConfigError(f'{path}: {exc}') from exc
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: expected a YAML mapping")
    return data


def config_hash(data: dict) -> str:
    _finite(data)
    payload = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def _resolve(anchor: Path, value: str) -> Path:
    p = Path(value)
    return p if p.is_absolute() else anchor / p


def _require_stagnant_one_group(material: dict) -> None:
    """The stagnant solver path (operators/reference/noise, analytical check)
    is 1-group with scalar coefficients. The material schema also admits
    multigroup lists, which that path cannot take (numpy truth-testing or
    list arithmetic would fail at run time), so reject them at load."""
    if material["groups"] != 1:
        raise ConfigError(
            f"a stagnant case (no 'flowing' section) is 1-group only: material "
            f"groups = {material['groups']}; multigroup materials need a "
            "'flowing' section (u > 0)")
    for key in ("D", "v", "sigma_a", "nu_sigma_f"):
        if isinstance(material["medium"][key], list):
            raise ConfigError(
                f"a stagnant case (no 'flowing' section) needs scalar medium "
                f"values: medium {key} is a list")
    for i, p in enumerate(material["precursors"]):
        if isinstance(p["beta"], list):
            raise ConfigError(
                f"a stagnant case (no 'flowing' section) needs scalar precursor "
                f"beta: precursors[{i}].beta is a list")


def load_case(path: str | Path) -> dict:
    path = Path(path).resolve()
    case = load_yaml(path)
    validate(case, "case")
    anchor = path.parent.resolve()
    out = {"name": case["name"], "source_path": str(path), "outputs": case["outputs"]}
    for key, schema_name in (
        ("material", "material_set"),
        ("geometry", "geometry_1d"),
        ("detector", "detector"),
    ):
        sub_path = _resolve(anchor, case[key])
        sub = load_yaml(sub_path)
        validate(sub, schema_name)
        out[key] = {"config": sub, "path": str(sub_path), "sha256": config_hash(sub)}
    noise_case_ref = case["noise_case"]
    if isinstance(noise_case_ref, str):
        nc_path = _resolve(anchor, noise_case_ref)
        nc = load_yaml(nc_path)
        validate(nc, "noise_case")
        out["noise_case"] = {"config": nc, "path": str(nc_path), "sha256": config_hash(nc)}
    else:
        validate(noise_case_ref, "noise_case")
        out["noise_case"] = {"config": noise_case_ref, "path": None, "sha256": config_hash(noise_case_ref)}
    merged = {
        "name": out["name"],
        "material": out["material"]["config"],
        "geometry": out["geometry"]["config"],
        "detector": out["detector"]["config"],
        "noise_case": out["noise_case"]["config"],
        "outputs": out["outputs"],
    }
    if case.get("flowing") is not None:
        if merged["material"]["medium"]["u"] <= 0:
            raise ConfigError("a flowing case requires material medium u > 0")
        # The stagnant default tolerances below (rtol 1e-8, backward error
        # 1e-12) cannot be met by a flowing case (FV upwind vs expm, ~5e-3 at
        # the shipped meshes): a flowing case must state its own.
        if case.get("verification") is None:
            raise ConfigError(
                "a flowing case must set an explicit 'verification' block "
                "(rtol, max_backward_error): the stagnant default rtol 1e-8 / "
                "max_backward_error 1e-12 cannot be met by the first-order FV "
                "vs expm comparison of a flowing case")
        out["flowing"] = {"config": case["flowing"], "path": None,
                          "sha256": config_hash(case["flowing"])}
        merged["flowing"] = case["flowing"]
    else:
        if merged["material"]["medium"]["u"] != 0:
            raise ConfigError("a stagnant case requires material medium u = 0; "
                              "add a 'flowing' section for u > 0")
        _require_stagnant_one_group(merged["material"])
        # The stagnant path (operators/reference/noise, the analytical
        # uniform-medium check) is reflecting-only; zero_flux faces exist in
        # the flowing solvers (FV and expm) only.
        if merged["geometry"]["bc"] != "reflecting":
            raise ConfigError(
                f"a stagnant case (no 'flowing' section) needs geometry bc "
                f"reflecting: bc {merged['geometry']['bc']!r} is implemented by "
                "the flowing solvers only (add a 'flowing' section, u > 0)")
    out["resolved_config"] = merged
    physics = {k: v for k, v in merged.items() if k not in ('name', 'outputs', 'verification')}
    physics = {k: {kk: vv for kk, vv in v.items() if kk != 'name'} for k, v in physics.items()}
    out['physics_sha256'] = config_hash(physics)
    out['verification'] = case.get('verification', {'rtol': 1e-8, 'max_backward_error': 1e-12})
    out['resolved_config']['verification'] = out['verification']
    out['sha256'] = config_hash(out['resolved_config'])
    return out


# ------------------------------------------------------------- TFM kernel cases

TFM_OPERATOR_DEFAULTS = {'grouping': 'pooled', 'normalization': 'critical',
                         'delayed_kernel': 'element', 'shape_source': 'own',
                         'absorption_kernel': 'two_moment'}
TFM_KERNEL_FORMS = ('exponential', 'gamma', 'two_moment', 'binned', 'binned_moment')
TFM_DEFAULT_MAX_BACKWARD_ERROR = 1e-12
TFM_DEFAULT_FV_RTOL = 1e-9
# run_tfm's label of the operator block (npz K, backward_error, rel_err_fv;
# the manifest's per-operator records): a variant id may not take it
TFM_PRIMARY_LABEL = 'primary'
# run_tfm's label of the cross-mesh operator's flow network in a flowing exports
# case (flow_volume_records, the manifest's inputs.flow.networks and
# flow.networks): there a variant id may not take it
TFM_CROSS_MESH_LABEL = 'cross_mesh'
# identity checks of an exports case: the defaults
TFM_IDENTITY_DEFAULTS = {'parameters_rtol': 1e-10, 'k_rtol': 1e-12, 'k_over_sum_M_atol': 1e-12,
                         'no_kernel_share_max': 1e-3}
TFM_RESIDUE_DEFAULTS = {'h': 1e-8, 'delay_rtol': 1e-12, 'flight_rtol': 1e-10}
TFM_PK_DEFAULTS = {'omega_max': 10.0, 'rtol': 2e-3}
TFM_ADDITIVITY_RTOL = 1e-13
TFM_EIGEN_FORMS = ('two_moment', 'gamma', 'exponential')   # eigenvalue-moment kernel forms


def _tfm_ids(items, what: str) -> dict:
    """{id: item} of a list of mappings; ConfigError on a duplicate id."""
    out = {}
    for item in items:
        key = item['id']
        if key in out:
            raise ConfigError(f'duplicate {what} id: {key}')
        out[key] = item
    return out


def _tfm_region_ref(item: dict, regions: dict, what: str) -> None:
    ref = item.get('region')
    if ref is not None and ref not in regions:
        raise ConfigError(f'{what} {item["id"]}: unknown region id {ref!r} '
                          f'(known: {sorted(regions)})')


def _tfm_region_cells(region: dict, n_cells: int | None, centers=None) -> list:
    """Sorted bin indices of a region (every spelling: ``bins``,
    ``bin_range``, ``x_range_cm``). n_cells None (exports): the bins are not
    checked against the mesh here (run time). ConfigError on reversed
    bounds, bins outside the mesh or an empty selection."""
    rid = region['id']
    if 'bin_range' in region:
        lo, hi = region['bin_range']
        if lo >= hi:
            raise ConfigError(f'region {rid}: bin_range [{lo}, {hi}) is reversed or empty')
        bins = list(range(lo, hi))
    elif 'x_range_cm' in region:
        lo, hi = region['x_range_cm']
        if lo >= hi:
            raise ConfigError(f'region {rid}: x_range_cm [{lo}, {hi}) is reversed or empty')
        if centers is None:
            raise ConfigError(f'region {rid}: x_range_cm needs a manufactured (FV) source; '
                              'give bins or bin_range')
        bins = [i for i, x in enumerate(centers) if lo <= x < hi]
        if not bins:
            raise ConfigError(f'region {rid}: x_range_cm [{lo}, {hi}) selects no cell')
    else:
        bins = sorted(region['bins'])
    if n_cells is not None and bins[-1] >= n_cells:
        raise ConfigError(f'region {rid}: bin {bins[-1]} outside the {n_cells}-bin mesh')
    return bins


def _strip(d: dict, keys=('id', 'name')) -> dict:
    return {k: v for k, v in d.items() if k not in keys}


def _tfm_physics_policy(policy: str) -> str:
    """A kernel policy for physics_sha256: forms trimmed and repeats dropped
    (the first occurrence kept). Each element takes the first form available
    to it, so a repeated form is never reached: ``exact>exact`` and ``exact``
    are the same physics."""
    forms = []
    for form in policy.split('>'):
        form = form.strip()
        if form and form not in forms:
            forms.append(form)
    return '>'.join(forms)


def _tfm_physics_types(types, n_families: int | None):
    """A production-scaling mode's ``types`` for physics_sha256: indices
    sorted and deduplicated, and on a manufactured source (whose family count
    is known at load) a set equal to a keyword's types written as that
    keyword, so ``all``, ``prompt``, ``delayed`` and their explicit lists
    hash alike. An exports source's family count is known
    only at run time, so there a keyword and a list still differ."""
    if isinstance(types, str):
        return types
    t = sorted({int(x) for x in types})
    if n_families is not None:
        if t == [0]:
            return 'prompt'
        if t == list(range(1, n_families + 1)):
            return 'delayed'
        if t == list(range(n_families + 1)):
            return 'all'
    return t


def _tfm_is_kernel_set(fs: dict | None) -> bool:
    """A fixed-source binding given as a kernel replica set (``replicas``)
    rather than one pinned kernel."""
    return fs is not None and 'replicas' in fs


def _tfm_fs_items(fs: dict | None, where: str) -> tuple:
    """(id items, sha256 items) of a fixed-source binding as given: one
    pinned kernel is both; a kernel set contributes its own id and its
    kernels' ids, and its kernels' sha256. ConfigError on a set with fewer
    than two kernels."""
    if fs is None:
        return [], []
    if not _tfm_is_kernel_set(fs):
        return [fs], [fs]
    kernels = list(fs['replicas'])
    if len(kernels) < 2:
        raise ConfigError(f'{where} {fs["id"]}: a kernel replica set needs at least 2 kernels '
                          f'(got {len(kernels)}); give one kernel as id, path, sha256')
    return [fs] + kernels, kernels


def _tfm_fs_pin(fs: dict, anchor: Path, mesh: str) -> dict:
    """The resolved binding: one pinned kernel, or a kernel set {id, mesh,
    replicas: [pinned kernels]}; paths resolved relative to the case file,
    sha256 lower case, the binding's mesh written in."""
    def pin(item):
        return {'id': item['id'], 'path': item['path'],
                'resolved_path': str(_resolve(anchor, item['path']).resolve()),
                'sha256': item['sha256'].lower()}
    if _tfm_is_kernel_set(fs):
        out = {'id': fs['id'], 'mesh': mesh, 'replicas': [pin(k) for k in fs['replicas']]}
    else:
        out = dict(pin(fs), mesh=mesh)
    for key in TFM_FS_OPTIONS:          # only when given
        if key in fs:
            out[key] = fs[key]
    if 'sources' in fs:                 # only when given
        out['sources'] = fs['sources']
    if 'source_sha256' in fs:
        out['source_sha256'] = {k: v.lower() for k, v in fs['source_sha256'].items()}
    return out


def _tfm_cluster_build_record(item, has_fs: bool, has_cross_fs: bool,
                              anchor: Path) -> dict | None:
    """The resolved ``source.cluster_build_record`` {path,
    resolved_path, sha256} (None when absent). ConfigError when it is given without a
    fixed-source binding (``source.fixed_source`` or ``reporting.cross_mesh.fixed_source``)
    or its sha256 is not the one that the optional module for such records knows
    (:func:`msrnoise.tfm.readers.build_record_pin`; without that module every record is
    refused). The file itself is
    hashed when a kernel opens; run_tfm refuses a record that no opened kernel
    uses."""
    if item is None:
        return None
    from .tfm import readers as tfm_readers
    if not (has_fs or has_cross_fs):
        raise ConfigError('source.cluster_build_record applies to a fixed-source binding '
                          '(source.fixed_source or reporting.cross_mesh.fixed_source); none '
                          'is given')
    sha = item['sha256'].lower()
    pin = tfm_readers.build_record_pin()
    if pin is None:
        raise ConfigError('source.cluster_build_record is read by an optional module that is not '
                          'part of this installation: leave it out')
    if sha != pin:
        raise ConfigError(f'source.cluster_build_record: sha256 {sha} is not the pinned cluster '
                          f'build record {pin}')
    return {'path': item['path'], 'resolved_path': str(_resolve(anchor, item['path']).resolve()),
            'sha256': sha}


# options of a fixed-source binding (born, support, kernel_term)
TFM_FS_OPTIONS = ('born', 'support', 'kernel_term')
TFM_JACKKNIFE_MIN_KERNELS = 3


def _tfm_sources_rules(fs: dict | None, cfs: dict | None) -> None:
    """The loader rules of a kernel set on
    independent sources, each a ConfigError. ``sources: independent`` on
    source.fixed_source needs ``kernel_term: jackknife`` and ``source_sha256``;
    ``source_sha256`` without ``sources: independent`` is refused (either binding).
    On reporting.cross_mesh.fixed_source ``independent`` (with its own
    ``source_sha256``) is accepted only when source.fixed_source is ``independent``
    with jackknife and the same number of kernels (the same runs on another mesh,
    checked at binding)."""
    for where, b in (('source.fixed_source', fs), ('reporting.cross_mesh.fixed_source', cfs)):
        if b is None:
            continue
        indep = b.get('sources') == 'independent'
        if 'source_sha256' in b and not indep:
            raise ConfigError(f'{where} {b["id"]}: source_sha256 applies to sources '
                              'independent only (a shared-source set has one source.h5)')
        if indep and 'source_sha256' not in b:
            raise ConfigError(f'{where} {b["id"]}: sources independent needs source_sha256 '
                              '(one pinned source.h5 sha256 per kernel)')
    if fs is not None and fs.get('sources') == 'independent' \
            and fs.get('kernel_term') != 'jackknife':
        raise ConfigError(f'source.fixed_source {fs["id"]}: sources independent needs '
                          'kernel_term jackknife (the spread term of kernels on different '
                          'sources is not a kernel term)')
    if cfs is not None and cfs.get('sources') == 'independent':
        ok = fs is not None and fs.get('sources') == 'independent' \
            and fs.get('kernel_term') == 'jackknife' \
            and len(fs.get('replicas', [])) == len(cfs.get('replicas', []))
        if not ok:
            raise ConfigError('reporting.cross_mesh.fixed_source: sources independent is '
                              'accepted only when source.fixed_source is sources independent '
                              'with kernel_term jackknife and the same number of kernels (the '
                              'cross-mesh set is the same runs on another mesh)')


def _tfm_born_rules(kind: str, source: dict, operator: dict, variants: list,
                    reporting: dict | None) -> None:
    """The rules the schema cannot state on born groups and the kernel term, each a ConfigError:
    born_kernels on a manufactured source; a resolved operator whose fixed-source binding
    (on its mesh) does not declare born: prompt; born: prompt with grouping blind on an
    operator that takes the binding; kernel_term jackknife with fewer than
    TFM_JACKKNIFE_MIN_KERNELS kernels; kernel_term on reporting.cross_mesh.fixed_source."""
    ops = [('operator', operator)] + [(f'variant {v["id"]}', v) for v in variants]
    cm = (reporting or {}).get('cross_mesh')
    if cm is not None:
        ops.append(('reporting.cross_mesh.operator', cm['operator']))
    if kind == 'manufactured':
        for where, op in ops:
            if 'born_kernels' in op:
                raise ConfigError(f'{where}: born_kernels applies to exports sources only (the '
                                  'born-type moment tallies of an eigenvalue export)')
        return
    fs = source.get('fixed_source')
    cfs = (cm or {}).get('fixed_source')
    if cfs is not None and 'kernel_term' in cfs:
        raise ConfigError('reporting.cross_mesh.fixed_source: kernel_term applies to '
                          'source.fixed_source only (the band of the primary)')
    _tfm_sources_rules(fs, cfs)
    if fs is not None and fs.get('kernel_term') == 'jackknife' \
            and len(fs.get('replicas', [])) < TFM_JACKKNIFE_MIN_KERNELS:
        raise ConfigError(f'source.fixed_source {fs["id"]}: kernel_term jackknife needs at '
                          f'least {TFM_JACKKNIFE_MIN_KERNELS} kernels (got '
                          f'{len(fs.get("replicas", [1]))})')
    for where, op in ops:
        mesh = cm['mesh'] if where.startswith('reporting') else source['mesh']
        binding = cfs if (where.startswith('reporting') and cfs is not None) else \
            (fs if fs is not None and fs['mesh'] == mesh else None)
        if binding is None:
            continue
        if op.get('born_kernels') == 'resolved' and op['grouping'] != 'blind' \
                and binding.get('born') != 'prompt':
            raise ConfigError(f'{where}: born_kernels resolved with the fixed-source binding '
                              f'{binding["id"]!r}, which does not declare born: prompt (a '
                              'fixed-source kernel applies to the prompt-born group only under '
                              'resolved born kernels)')
        if binding.get('born') == 'prompt' and op['grouping'] == 'blind':
            raise ConfigError(f'{where}: grouping blind with the fixed-source binding '
                              f'{binding["id"]!r} declared born: prompt (a blind grouping has no '
                              'prompt-born group)')


def _without_resolved_paths(x):
    """x with every ``resolved_path`` key removed (the resolved config hashes
    the paths as given, not the absolute locations)."""
    if isinstance(x, dict):
        return {k: _without_resolved_paths(v) for k, v in x.items() if k != 'resolved_path'}
    if isinstance(x, list):
        return [_without_resolved_paths(v) for v in x]
    return x


def _tfm_flow_bins(region: dict, where: str) -> list:
    """The bins of an explicit flow-network region in flow order: ``bins``
    as given, or ``bin_range`` [first, stop) ascending."""
    if 'bin_range' in region:
        lo, hi = region['bin_range']
        if lo >= hi:
            raise ConfigError(f'{where}: region {region["id"]}: bin_range [{lo}, {hi}) is reversed '
                              'or empty')
        return list(range(lo, hi))
    return list(region['bins'])


def _tfm_flow(spec: dict, kind: str, where: str) -> dict:
    """The resolved flow block of an operator (``schemas/tfm_case.schema.json``
    ``$defs.flow``). ConfigError on the
    shape of the other source kind and on what the schema cannot state.

    * manufactured: ``{'loop_time_s': tau_L or None}`` plus
      ``return_fraction`` (default 1) with a loop; a return fraction with an
      open inlet is refused.
    * exports: ``{'volume_record': {'path', 'sha256'}, 'network': ...}``, or
      the network alone (the volumes of the exports of tools/tfm_openmc.py;
      :func:`_tfm_flow_without_record`), with
      the network defaults resolved (msre: ``heads`` mixed, ``return_fraction``
      1; explicit: ``bin_range`` written as ``bins``, the loop's
      ``return_fraction`` 1). An explicit network's structure (unique ids,
      no overlap or repeated bin, one transit time per plug or mixed_cells
      bin, split fractions summing to 1 within
      :data:`msrnoise.tfm.flow.FRACTION_TOL`, known nodes, no connection of
      a stagnant region, a loop with an inflow) is checked here by building
      the :class:`msrnoise.tfm.flow.FlowNetwork` on unit volumes; whether
      its bins hold salt is checked at run time against the volumes."""
    if kind == 'manufactured':
        if 'loop_time_s' not in spec:
            raise ConfigError(f'{where}: a manufactured source takes the flow keys loop_time_s '
                              'and return_fraction (the slab\'s own channel), not volume_record '
                              'and network')
        loop = spec['loop_time_s']
        if loop is None:
            if 'return_fraction' in spec:
                raise ConfigError(f'{where}: return_fraction needs a loop (loop_time_s null is '
                                  'an open inlet)')
            return {'loop_time_s': None}
        return {'loop_time_s': float(loop), 'return_fraction': float(spec.get('return_fraction',
                                                                               1.0))}
    if 'network' not in spec:
        raise ConfigError(f'{where}: an exports source takes the flow keys volume_record and '
                          'network (a flow network on the mesh bins), not loop_time_s and '
                          'return_fraction. Leave volume_record out for exports of '
                          'tools/tfm_openmc.py, which carry the salt volumes: only an optional '
                          'module, not part of every installation, reads such a record')
    net = dict(spec['network'])
    if net['kind'] == 'msre':
        net.setdefault('heads', 'mixed')
        net.setdefault('return_fraction', 1.0)
    elif net['kind'] == 'explicit':
        import numpy as np
        from .tfm.flow import FlowNetwork
        from .tfm.layout import TFMDataError
        regions = []
        for r0 in net['regions']:
            r = {k: v for k, v in r0.items() if k != 'bin_range'}
            r['bins'] = _tfm_flow_bins(r0, where)
            regions.append(r)
        net['regions'] = regions
        net['connections'] = [dict(c) for c in net.get('connections', [])]
        if 'loop' in net:
            net['loop'] = dict({'return_fraction': 1.0}, **net['loop'])
        n = 1 + max(max(r['bins']) for r in regions)
        try:
            FlowNetwork(n, regions, net['connections'], net.get('loop'), volumes=np.ones(n))
        except (ValueError, TFMDataError) as exc:
            raise ConfigError(f'{where}: {exc}') from None
    if 'volume_record' not in spec:
        return {'network': net}
    return {'volume_record': {'path': spec['volume_record']['path'],
                              'sha256': spec['volume_record']['sha256'].lower()},
            'network': net}


def _tfm_flow_without_record(case: dict) -> list:
    """The JSON paths of the flow blocks of an exports case that name no
    volume record, in the order of the schema's messages. Only exports that
    carry the volumes themselves can do without one, which the loader cannot
    see: run_tfm refuses the others with the schema's words."""
    blocks = [('$.operator', case['operator'])]
    blocks += [(f'$.variants[{i}]', v) for i, v in enumerate(case.get('variants', []))]
    cross = (case.get('reporting') or {}).get('cross_mesh') or {}
    blocks += [('$.reporting.cross_mesh.operator', cross.get('operator') or {})]
    return sorted(f'{path}.flow' for path, op in blocks
                  if 'flow' in op and 'volume_record' not in op['flow'])


def _tfm_flow_physics(op: dict) -> dict:
    """An operator configuration for physics_sha256: the flow's volume
    record by its sha256 only (paths are not physics); unchanged without
    flow (the same object)."""
    fl = op.get('flow')
    if fl is None or 'volume_record' not in fl:
        return op
    return dict(op, flow=dict(fl, volume_record={'sha256': fl['volume_record']['sha256']}))


def _tfm_dc(spec, mesh: str, where: str):
    """The resolved ``delayed_columns`` key of an operator
    (``schemas/tfm_case.schema.json`` ``$defs.delayed_columns``): None
    stays None (a variant's eigen columns); a set gets its mesh (default the
    operator's ``mesh``; another value is refused) and its kernels' sha256 in
    lower case, paths as given."""
    if spec is None:
        return None
    m = spec.get('mesh', mesh)
    if m != mesh:
        raise ConfigError(f'{where}: mesh {m!r} is not the operator\'s mesh {mesh!r} (a '
                          'delayed-column set binds on its operator\'s mesh)')
    return {'id': spec['id'], 'mesh': m,
            'replicas': [{'id': k['id'], 'path': k['path'], 'sha256': k['sha256'].lower()}
                         for k in spec['replicas']]}


def _tfm_dc_rules(op: dict, where: str) -> None:
    """What an operator with a delayed-column set must be:
    grouping pooled, a kernel policy of eigenvalue-moment forms
    (no binned form) and ``delayed_kernel: element``
    (``instantaneous`` would give the replaced delayed types
    F = 1 instead of their own moment kernels)."""
    if op.get('delayed_columns') is None:
        return
    if op['delayed_kernel'] != 'element':
        raise ConfigError(f'{where}: delayed_kernel {op["delayed_kernel"]!r} is refused with '
                          'delayed_columns (the replaced columns take their own moment '
                          'kernels): set delayed_kernel: element, or give the operator '
                          'delayed_columns: null (a variant) for eigen columns')
    if op['grouping'] != 'pooled':
        raise ConfigError(f'{where}: delayed_columns replace the delayed-born columns of the '
                          f'pooled grouping only; grouping {op["grouping"]!r} is '
                          'refused (give the variant delayed_columns: null for eigen columns)')
    forms = [f.strip() for f in op['kernel_policy'].split('>')]
    from .tfm.kernels import BINNED_FORMS
    if any(f in BINNED_FORMS for f in forms):
        raise ConfigError(f'{where}: a binned kernel policy {op["kernel_policy"]!r} is refused '
                          'with delayed_columns (the replaced columns take their kernels from '
                          'their own moments)')
    if any(f not in TFM_EIGEN_FORMS for f in forms):
        raise ConfigError(f'{where}: with delayed_columns the kernel policy must use the '
                          f'eigenvalue-moment forms {TFM_EIGEN_FORMS} only (got '
                          f'{op["kernel_policy"]!r})')


def _tfm_dc_physics(op: dict) -> dict:
    """An operator configuration for physics_sha256: a delayed-column set as
    its kernels' npz sha256 in set order with the mesh, so the paths do
    not enter; a variant's null stays null; unchanged without the key (the same
    object)."""
    if 'delayed_columns' not in op:
        return op
    dc = op['delayed_columns']
    return dict(op, delayed_columns=None if dc is None else {
        'kernel_set': [k['sha256'] for k in dc['replicas']], 'mesh': dc['mesh']})


def _tfm_physics_operator(op: dict) -> dict:
    """An operator configuration for physics_sha256: the flow's volume
    record by its sha256 only (paths are not physics), a delayed-column set
    by its kernels' sha256 and mesh (:func:`_tfm_dc_physics`) and the kernel
    policy trimmed with repeated forms dropped."""
    op = _tfm_dc_physics(_tfm_flow_physics(op))
    if op.get('born_kernels') == 'independent':     # the default
        op = {k: v for k, v in op.items() if k != 'born_kernels'}
    policy = op.get('kernel_policy')
    if policy is None:
        return op
    return dict(op, kernel_policy=_tfm_physics_policy(policy))


def _tfm_pk_pairs(block: dict, modes: dict, detectors: dict, where: str) -> None:
    """PK-matched modes (the uniform nu mode, the default source mode: no
    region) and total detectors (births or production, no region, absolute,
    no electronics), by id."""
    for mid in block['modes']:
        m = modes.get(mid)
        if m is None:
            raise ConfigError(f'{where}: unknown mode id {mid!r}')
        if 'region' in m or m['kind'] not in ('production_scaling', 'source') or \
                (m['kind'] == 'production_scaling' and m.get('types', 'all') != 'all'):
            raise ConfigError(f'{where}: mode {mid} must be the uniform nu mode '
                              '(production_scaling, types all) or the default source mode, '
                              'without a region (the PK forms)')
    for did in block['detectors']:
        d = detectors.get(did)
        if d is None:
            raise ConfigError(f'{where}: unknown detector id {did!r}')
        if 'region' in d or d['kind'] not in ('births', 'production') or \
                d.get('normalize', 'absolute') != 'absolute' or 'electronics' in d:
            raise ConfigError(f'{where}: detector {did} must be a total births or production '
                              'detector (no region, absolute, no electronics)')


TFM_IDENTITY_ANALYSIS_KIND = 'analysis'


def _tfm_identity_analysis(item: dict, anchor: Path) -> dict:
    """The resolved ``verification.identity.analysis``
    {path, sha256} (sha256 lower case), after checking at load that the file's sha256
    equals the pin and that it is the analysis of an eigenvalue replica set (JSON ``kind``
    'analysis', ``phase`` that of :data:`msrnoise.tfm.readers.IDENTITY_ANALYSIS_PHASE`, a
    ``replicas`` list); ConfigError otherwise. The file is hashed again at run time
    (run_tfm)."""
    from .tfm import readers as tfm_readers
    where = 'verification.identity.analysis'
    path = _resolve(anchor, item['path'])
    sha = item['sha256'].lower()
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise ConfigError(f'{where}: cannot read {item["path"]!r}: {exc}') from exc
    got = hashlib.sha256(data).hexdigest()
    if got != sha:
        raise ConfigError(f'{where}: {item["path"]!r} has sha256 {got}, not the pinned {sha}')
    try:
        doc = json.loads(data)
    except ValueError as exc:
        raise ConfigError(f'{where}: {item["path"]!r} is not JSON: {exc}') from exc
    if not isinstance(doc, dict) or doc.get('kind') != TFM_IDENTITY_ANALYSIS_KIND:
        raise ConfigError(f'{where}: kind {doc.get("kind") if isinstance(doc, dict) else None!r}'
                          f', not {TFM_IDENTITY_ANALYSIS_KIND!r} (the analysis.json of '
                          'an eigenvalue replica set)')
    if doc.get('phase') != tfm_readers.IDENTITY_ANALYSIS_PHASE:
        raise ConfigError(f'{where}: phase {doc.get("phase")!r}, not '
                          f'{tfm_readers.IDENTITY_ANALYSIS_PHASE!r}')
    if not isinstance(doc.get('replicas'), list):
        raise ConfigError(f'{where}: no replicas list')
    return {'path': item['path'], 'sha256': sha}


def _tfm_identity_reporting(case: dict, ver: dict, source: dict, operator: dict, variants: list,
                            mode_list: list, det_list: list, region_bins: dict, anchor: Path):
    """Resolve and check the blocks of exports cases only: ``verification.
    identity`` (the identity checks, with their defaults) and
    ``reporting`` (the reported diagnostics). Returns (verification,
    reporting or None). ConfigError on unknown ids and on combinations the
    run cannot honour. ``reporting.wp5`` (the quantities of the RAPID-slow model,
    reported only) is resolved as given, with no default key inserted; it
    needs a pooled, critical, ``delayed_kernel: element`` primary, known
    mode and detector ids, no absorption mode or detector and no
    ``production_kinetics`` detector among them, and an increasing
    ``overflow_bin_s``. ``verification.identity`` is refused unless an
    optional module that reads its reference files is present."""
    from .tfm import readers as tfm_readers
    modes = {m['id']: m for m in mode_list}
    dets = {d['id']: d for d in det_list}
    labels = {TFM_PRIMARY_LABEL} | {v['id'] for v in variants}
    gate_ids = {g['id'] for g in source['gate_records']}
    fs = source['fixed_source']
    binding_here = fs is not None and fs['mesh'] == source['mesh']
    n_rep = len(source['replicas'])
    ver = dict(ver)
    ident = ver.get('identity')
    if ident is not None:
        if tfm_readers.IDENTITY_ANALYSIS_PHASE is None:
            raise ConfigError('verification.identity: this package cannot run this check; it '
                              'compares with reference files that no tool of this package '
                              'writes, and it is not available for the exports of '
                              'tools/tfm_openmc.py. Remove the key identity from the case')
        ident = dict(TFM_IDENTITY_DEFAULTS, **ident)
        if 'analysis' in ident:
            ident['analysis'] = _tfm_identity_analysis(ident['analysis'], anchor)
        elif ident['gate_record'] not in gate_ids:
            raise ConfigError(f'verification.identity.gate_record: unknown gate record id '
                              f'{ident["gate_record"]!r} (known: {sorted(gate_ids)})')
        ident['residue'] = dict(TFM_RESIDUE_DEFAULTS, **ident.get('residue', {}))
        lc = ident.get('lambda_conventions')
        if lc is not None and lc.get('eigen_variant') is not None:
            ev = lc['eigen_variant']
            if ev not in labels:
                raise ConfigError(f'verification.identity.lambda_conventions.eigen_variant: '
                                  f'unknown operator label {ev!r}')
            evc = operator if ev == TFM_PRIMARY_LABEL else \
                next(v for v in variants if v['id'] == ev)
            if any(f not in TFM_EIGEN_FORMS for f in evc['kernel_policy'].split('>')) \
                    or evc['delayed_kernel'] != 'element':
                raise ConfigError(f'verification.identity.lambda_conventions.eigen_variant: '
                                  f'{ev!r} is not an eigenvalue-moment operator (kernel_policy '
                                  f'{evc["kernel_policy"]!r}, delayed_kernel '
                                  f'{evc["delayed_kernel"]!r}; need forms from '
                                  f'{TFM_EIGEN_FORMS} and delayed_kernel element)')
        if 'pk' in ident:
            ident['pk'] = dict(TFM_PK_DEFAULTS, **ident['pk'])
            _tfm_pk_pairs(ident['pk'], modes, dets, 'verification.identity.pk')
        if 'kernel_check' in ident:
            if not binding_here:
                raise ConfigError('verification.identity.kernel_check needs the fixed-source '
                                  'binding on the source mesh')
            if operator['kernel_policy'].split('>')[0] != 'binned_moment':
                raise ConfigError('verification.identity.kernel_check compares the '
                                  'binned_moment primary: the operator kernel_policy must '
                                  'start with binned_moment')
        add = ident.get('additivity')
        if add is not None:
            add = dict({'rtol': TFM_ADDITIVITY_RTOL}, **add)
            totals = set()
            for part in add['partitions']:
                tot = modes.get(part['total'])
                regional_rule = (f'verification.identity.additivity: total {part["total"]!r} '
                                 'must be a mode without a region or a regional mode whose '
                                 'parts partition its region')
                if tot is None:
                    raise ConfigError(regional_rule)
                # the check records each total once
                if part['total'] in totals:
                    raise ConfigError(f'verification.identity.additivity: total '
                                      f'{part["total"]!r} is given by more than one partition; '
                                      'give each total once')
                totals.add(part['total'])
                seen = set()
                for pid in part['parts']:
                    p = modes.get(pid)
                    if p is None or 'region' not in p or p['kind'] != tot['kind'] or \
                            p.get('types') != tot.get('types'):
                        raise ConfigError(f'verification.identity.additivity: part {pid!r} '
                                          f'must be a regional mode of the kind and types of '
                                          f'{tot["id"]}')
                    cells = set(region_bins[p['region']])
                    if cells & seen:
                        raise ConfigError(f'verification.identity.additivity: the regions of '
                                          f'the parts of {tot["id"]} overlap')
                    seen |= cells
                # one part covering a regional total's region is that
                # region, a vacuous identity (a uniform total's one-part partition is
                # refused at run time, where the bin count is known)
                if 'region' in tot and len(part['parts']) < 2:
                    raise ConfigError(f'verification.identity.additivity: the partition of the '
                                      f'regional total {tot["id"]!r} has one part '
                                      f'({part["parts"][0]!r}); one part partitions its region '
                                      'only as that region itself, a vacuous identity: give at '
                                      'least two parts')
                # a regional total; its parts
                # partition its region (a uniform total's coverage of the mesh is
                # checked at run time, where the bin count is known)
                if 'region' in tot and seen != set(region_bins[tot['region']]):
                    raise ConfigError(f'{regional_rule} (the parts cover {len(seen)} bins, the '
                                      f'region {tot["region"]!r} has '
                                      f'{len(region_bins[tot["region"]])})')
            ident['additivity'] = add
        ver['identity'] = ident
    rep = case.get('reporting')
    if rep is None:
        return ver, None
    rep = dict(rep)
    st = dict({'pooled_estimate': True, 'loo': True}, **rep.get('statistics', {}))
    if 'statistics' in rep:
        if n_rep < 2:
            raise ConfigError('reporting.statistics needs at least two replicas')
        if 'band' in st and not st['pooled_estimate']:
            raise ConfigError('reporting.statistics.band needs pooled_estimate (its systematic '
                              'term is |pooled - mean|)')
        rep['statistics'] = st
    if 'pk' in rep:
        pk = dict({'ifp': True, 'floor': {}}, **rep['pk'])
        _tfm_pk_pairs(pk, modes, dets, 'reporting.pk')
        for mid in pk.get('regional_modes', []):
            m = modes.get(mid)
            if m is None or 'region' not in m or m['kind'] not in ('production_scaling', 'source') \
                    or (m['kind'] == 'production_scaling' and m.get('types', 'all') != 'all'):
                raise ConfigError(f'reporting.pk.regional_modes: {mid!r} must be a regional nu '
                                  '(types all) or source mode')
        rep['pk'] = pk
    sys_ids = set()
    if 'systematics' in rep:               # the reference default resolved
        rep['systematics'] = [dict({'reference': TFM_PRIMARY_LABEL}, **s)
                              for s in rep['systematics']]
    for s in rep.get('systematics', []):
        if s['id'] in sys_ids:
            raise ConfigError(f'duplicate reporting.systematics id: {s["id"]}')
        sys_ids.add(s['id'])
        for v in s['variants'] + [s.get('reference', TFM_PRIMARY_LABEL)]:
            if v not in labels:
                raise ConfigError(f'reporting.systematics {s["id"]}: unknown operator label {v!r}')
    cm = rep.get('cross_mesh')
    if cm is not None:
        cm = dict(cm)
        if n_rep < 2:
            raise ConfigError('reporting.cross_mesh needs at least two replicas (paired replica '
                              'comparison)')
        if cm['mesh'] == source['mesh']:
            raise ConfigError('reporting.cross_mesh.mesh must differ from source.mesh (use a '
                              'variant for the same mesh)')
        from .tfm.operator import DEFAULT_BINNED_POLICY, DEFAULT_POLICY
        cfs = cm.get('fixed_source')
        if cfs is not None:            # the cross binding: the cross mesh only
            if cfs.get('mesh', cm['mesh']) != cm['mesh']:
                raise ConfigError(f'reporting.cross_mesh.fixed_source: mesh {cfs["mesh"]!r} '
                                  f'differs from cross_mesh.mesh {cm["mesh"]!r} (the cross '
                                  'binding is used by the cross-mesh operator only, on its '
                                  'mesh)')
            if fs is not None and fs['mesh'] == cm['mesh']:
                raise ConfigError(f'two fixed-source bindings on mesh {cm["mesh"]!r}: '
                                  'source.fixed_source (mesh '
                                  f'{fs["mesh"]!r}) and reporting.cross_mesh.fixed_source; '
                                  'keep one binding per mesh')
            cm['fixed_source'] = _tfm_fs_pin(cfs, anchor, cm['mesh'])
        on_binding = (fs is not None and fs['mesh'] == cm['mesh']) or cfs is not None
        cop = dict(TFM_OPERATOR_DEFAULTS,
                   kernel_policy=DEFAULT_BINNED_POLICY if on_binding else DEFAULT_POLICY)
        cop.update(cm.get('operator', {}))
        if any(f.startswith('binned') for f in cop['kernel_policy'].split('>')) \
                and not on_binding:
            raise ConfigError('reporting.cross_mesh: a binned kernel policy needs the '
                              'fixed-source binding on that mesh '
                              '(reporting.cross_mesh.fixed_source, or source.fixed_source '
                              f'with mesh {cm["mesh"]!r})')
        if cop['shape_source'] == 'pooled' and n_rep < 2:
            raise ConfigError('reporting.cross_mesh: shape_source pooled needs at least two '
                              'replicas')
        cm['operator'] = cop
        for mid in cm['modes']:
            if mid not in modes or 'region' in modes[mid]:
                raise ConfigError(f'reporting.cross_mesh: mode {mid!r} must exist and have no '
                                  'region (regions are mesh bins)')
        for did in cm['detectors']:
            if did not in dets or 'region' in dets[did]:
                raise ConfigError(f'reporting.cross_mesh: detector {did!r} must exist and have '
                                  'no region (regions are mesh bins)')
        cm.setdefault('floor', {})
        rep['cross_mesh'] = cm
    if 'claim_rule' in rep and cm is None:
        raise ConfigError('reporting.claim_rule needs reporting.cross_mesh')
    for mid in rep.get('spatial', {}).get('modes', []):
        if mid not in modes:
            raise ConfigError(f'reporting.spatial: unknown mode id {mid!r}')
    reg = rep.get('register')
    if reg is not None:
        rep['register'] = {'path': reg['path'],
                           'resolved_path': str(_resolve(anchor, reg['path']).resolve()),
                           'sha256': reg['sha256'].lower(),
                           'require_registered': bool(reg.get('require_registered', False))}
    wp = rep.get('wp5')
    if wp is not None:
        # The quantities of the RAPID-slow model, reported only.
        # Resolved as given (no default key is inserted); the RAPID-slow variant
        # splits the primary's pooled blocks by born group, so the primary must be
        # pooled, critical and delayed_kernel element
        bad = {k: operator[k] for k, want in (('grouping', 'pooled'),
                                              ('normalization', 'critical'),
                                              ('delayed_kernel', 'element'))
               if operator[k] != want}
        if bad:
            raise ConfigError(f'reporting.wp5 needs a pooled, critical, delayed_kernel element '
                              f'primary (operator {bad})')
        for mid in wp['modes']:
            m = modes.get(mid)
            if m is None:
                raise ConfigError(f'reporting.wp5: unknown mode id {mid!r}')
            if m['kind'] == 'absorption':
                raise ConfigError(f'reporting.wp5: mode {mid!r} is an absorption mode (refused: '
                                  'closure B carries the absorption kernel, which the RAPID-slow '
                                  'variant does not define)')
        for did in wp['detectors']:
            d = dets.get(did)
            if d is None:
                raise ConfigError(f'reporting.wp5: unknown detector id {did!r}')
            if d['kind'] == 'absorption':
                raise ConfigError(f'reporting.wp5: detector {did!r} is an absorption detector '
                                  '(refused)')
            if d['kind'] == 'production' and d.get('delayed_production') == 'kinetics':
                raise ConfigError(f'reporting.wp5: detector {did!r} is a production_kinetics '
                                  'detector (refused: the RAPID-slow production is counted at the '
                                  'fission instant)')
        ob = wp.get('overflow_bin_s')
        if ob is not None and not ob[0] < ob[1]:
            raise ConfigError('reporting.wp5.overflow_bin_s must be two increasing positive '
                              f'numbers [lower, upper] s (got {list(ob)})')
        rep['wp5'] = {k: (list(v) if isinstance(v, list) else dict(v) if isinstance(v, dict)
                          else v) for k, v in wp.items()}
    rep.setdefault('static_products', False)
    return ver, rep


def _tfm_binned_policies(kind: str, source_mesh, fs_mesh, operator: dict, variants: list,
                         cross_operator: dict | None = None):
    """Refuse at load the primary and variant kernel policies that run_tfm
    can only refuse at the first operator build: run_tfm
    gives the fixed-source binding to the primary and the variants only when
    it is on the source mesh, and :func:`msrnoise.tfm.operator.parse_policy`
    refuses a policy whose last form is binned. The primary (``operator``) is
    checked first, then each variant in case order, each by the binding rule
    and then by the last-form rule; the first failure raises ConfigError:

    * binding rule (exports only; a manufactured case needs no binding, its
      exact histogram is the fixed source): a binned form
      (:data:`msrnoise.tfm.kernels.BINNED_FORMS`) anywhere in the policy
      without the fixed-source binding on the source mesh (no
      ``source.fixed_source``, or ``fixed_source.mesh`` another mesh);
    * last-form rule (both source kinds, with or without the binding): a
      policy whose last form is binned.

    ``fs_mesh`` is the binding's resolved mesh (None without a binding). The
    cross-mesh operator (``cross_operator``, the resolved
    ``reporting.cross_mesh.operator``; exports only) keeps its own binding
    rule (:func:`_tfm_identity_reporting`, which has run before) and gets the
    last-form rule here, after the primary and the variants, with the prefix
    ``reporting.cross_mesh`` (without it a cross-mesh
    policy ending in a binned form would be refused only when run_tfm built the
    cross-mesh operator)."""
    from .tfm.kernels import BINNED_FORMS
    bound = fs_mesh is not None and fs_mesh == source_mesh
    for where, op in [('operator', operator)] + [(f'variant {v["id"]}', v) for v in variants]:
        policy = op['kernel_policy']
        forms = [p.strip() for p in policy.split('>')]
        if kind == 'exports' and not bound and any(f in BINNED_FORMS for f in forms):
            state = ('no source.fixed_source' if fs_mesh is None
                     else f'source.fixed_source is on mesh {fs_mesh!r}')
            raise ConfigError(f'{where}: a binned kernel policy {policy!r} needs the '
                              f'fixed-source binding on the source mesh {source_mesh!r} '
                              f'({state}; run_tfm binds the fixed-source kernel to the '
                              'primary and the variants only on the source mesh)')
        if forms[-1] in BINNED_FORMS:
            raise ConfigError(f'{where}: kernel policy {policy!r} ends in the binned form '
                              f'{forms[-1]!r}: a kernel policy must end in a form available '
                              'on every element (an eigenvalue-moment form, instantaneous '
                              'or exact)')
    if cross_operator is not None:         # the last-form rule only, as above
        policy = cross_operator['kernel_policy']
        forms = [p.strip() for p in policy.split('>')]
        if forms[-1] in BINNED_FORMS:
            raise ConfigError(f'reporting.cross_mesh: kernel policy {policy!r} ends in the '
                              f'binned form {forms[-1]!r}: a kernel policy must end in a form '
                              'available on every element (an eigenvalue-moment form, '
                              'instantaneous or exact)')


TFM_GATE_WAIVER_KIND = 'msre gate waiver'
TFM_GATE_WAIVABLE = ('R4_lambda',)


def _tfm_gate_waiver(item: dict, anchor: Path) -> dict:
    """The ``waiver`` of an entry of ``source.gate_records``: a JSON file that names the entry's
    record by its sha256 and the one failed check of it that is accepted. Both files are read by
    an optional module; without it :func:`msrnoise.tfm.validate.load_gate_record` refuses every
    entry, with or without this key. Here the file must exist with its sha256, be of kind
    :data:`TFM_GATE_WAIVER_KIND`, name the record's sha256, and list exactly
    :data:`TFM_GATE_WAIVABLE`; anything else is a ConfigError."""
    w = item['waiver']
    where = f'source.gate_records[{item["id"]}].waiver'
    p = _resolve(anchor, w['path']).resolve()
    if not p.is_file():
        raise ConfigError(f'{where}: {p} not found')
    got = hashlib.sha256(p.read_bytes()).hexdigest()
    if got != w['sha256'].lower():
        raise ConfigError(f'{where}: sha256 {got} differs from its pin {w["sha256"].lower()}')
    try:
        rec = json.loads(p.read_text())
    except ValueError as exc:
        raise ConfigError(f'{where}: {p} is not JSON ({exc})') from None
    if not isinstance(rec, dict) or rec.get('kind') != TFM_GATE_WAIVER_KIND:
        raise ConfigError(f'{where}: not a {TFM_GATE_WAIVER_KIND!r} record')
    if str(rec.get('gate_record_sha256', '')).lower() != item['sha256'].lower():
        raise ConfigError(f'{where}: the waiver names the gate record '
                          f'{rec.get("gate_record_sha256")!r}, not this one '
                          f'({item["sha256"].lower()})')
    if rec.get('waives') != list(TFM_GATE_WAIVABLE):
        raise ConfigError(f'{where}: the waiver waives {rec.get("waives")!r}; only '
                          f'{list(TFM_GATE_WAIVABLE)} may be waived')
    return {'path': w['path'], 'resolved_path': str(p), 'sha256': got,
            'gate_record_sha256': item['sha256'].lower(), 'waives': list(TFM_GATE_WAIVABLE),
            'ruling': rec.get('ruling'), 'caveat': rec.get('caveat')}


def load_tfm_case(path: str | Path) -> dict:
    """Load and validate a TFM kernel case (``schemas/tfm_case.schema.json``;
    ``python -m msrnoise.workflows.run_tfm``).

    Beyond the schema (ConfigError, CLI exit 2): duplicate YAML keys and
    non-finite numbers (:func:`load_yaml`, :func:`validate`); reversed bounds
    (frequency min >= max, region ``bin_range`` / ``x_range_cm``, the
    closed-loop rule ratio band); duplicate and unknown ids (regions, modes,
    detectors, variants, pinned inputs; region references of modes and
    detectors; the kernel-form report's mode and detector); a variant id
    ``primary`` (:data:`TFM_PRIMARY_LABEL`, run_tfm's label of the operator
    block: the variant would take over its npz ``K`` and records).

    ``source.kind = 'manufactured'``: the material (1-G, scalar, u = 0) and
    the reflecting slab geometry are loaded and schema-validated like
    :func:`load_case`; regions are resolved to cells (``x_range_cm``: cell
    centers in [lo, hi)); the default kernel policy is ``exact``; the
    absorption detector is refused (its two-moment absorption kernel is not
    exact; use ``flux``); ``shape_source`` must be ``own``; the FV reference
    comparison defaults to rtol 1e-9; absorption modes are labeled exact
    (``one_group``: closure B is exact in 1-G FV). The kernel-form report
    (``verification.kernel_forms``) must name the uniform nu mode
    (production_scaling, all types, no region) and the total births detector
    (no region, absolute, no electronics), and every asserted relation
    needs its forms.

    ``source.kind = 'exports'``: replica, fixed-source and gate-record paths
    are resolved relative to the case file; two pinned inputs with one
    sha256 (the same file twice) are refused, and so are duplicate ids
    across replicas, kernels (a kernel set's id and its kernels' ids, in
    ``source.fixed_source`` and ``reporting.cross_mesh.fixed_source``) and
    gate records; a fixed-source binding is one kernel or a kernel replica
    set (``replicas``, at least two kernels); the default kernel policy is
    resolved here as :func:`msrnoise.tfm.operator.build_operator` resolves
    it (``binned_moment>two_moment`` with a fixed-source binding on the
    source mesh, else ``two_moment``; the binding's mesh is
    ``fixed_source.mesh``, default the source mesh, written into the
    resolved config so that an omitted and an explicit default hash alike);
    the flux detector,
    x_range_cm regions and the manufactured-only verification blocks are
    refused; ``shape_source: pooled`` needs at least two replicas. Bin
    indices are checked against the mesh at run time. A primary or variant
    kernel policy with a binned form needs the fixed-source binding on the
    source mesh (exports only). On both source kinds, a primary or variant
    kernel policy that ends in a binned form is refused, with or without the
    binding (checked after the binding rule, by :func:`_tfm_binned_policies`
    after every other load-time refusal; without it
    run_tfm would refuse both shapes only at the first operator build). So is a
    cross-mesh operator policy (``reporting.cross_mesh.operator``) that ends
    in a binned form, after the primary and the variants (message prefix
    ``reporting.cross_mesh:``). The identity and reporting blocks
    (exports only; refused on a manufactured source) are resolved by
    :func:`_tfm_identity_reporting`: ``verification.identity`` (the identity
    checks, defaults :data:`TFM_IDENTITY_DEFAULTS`, :data:`TFM_RESIDUE_DEFAULTS`,
    :data:`TFM_PK_DEFAULTS`, :data:`TFM_ADDITIVITY_RTOL`; a known gate record;
    PK modes and detectors the matched total forms; the Lambda-conventions
    ``eigen_variant`` an operator with eigenvalue-moment kernels
    (:data:`TFM_EIGEN_FORMS`, delayed_kernel element); the kernel check only
    with the binding on the source mesh and a binned_moment primary;
    additivity parts regional modes of the total's kind and types on
    disjoint regions; the total the uniform mode, or
    a regional mode whose region the parts' regions partition exactly,
    with at least two parts; each total in one partition only)
    and ``reporting`` (known ids; the cross-mesh operator
    resolved with the defaults, a binned policy only on the binding's mesh;
    the cross binding ``reporting.cross_mesh.fixed_source`` on the cross
    mesh only and never beside a ``source.fixed_source`` on that mesh; it is
    reporting, so it enters ``sha256`` and not ``physics_sha256``;
    the systematics ``reference`` default (primary) resolved;
    the claim rule only with a cross mesh; the statistics band only with
    the pooled estimate; the register path resolved relative to the case
    file).

    ``physics_sha256`` hashes the resolved physics: names, ids, paths,
    outputs, verification and reporting excluded; the material and geometry
    contents (manufactured) or the pinned npz / gate-record sha256 values and
    the fixed-source binding's mesh (exports; a kernel set as its kernels'
    sha256 in set order, ``{kernel_set, mesh}``),
    the frequency grid and every model choice (operator and variants with
    the default kernel policy resolved; modes and detectors with their
    regions inlined as the resolved cell set, so ``bins``, ``bin_range`` and
    ``x_range_cm`` spellings of one set of cells hash alike) kept.
    ``sha256`` (case_sha256) covers the full resolved config.

    Flowing fuel (``operator.flow``; :func:`_tfm_flow`;
    a case without it resolves exactly as before, no key added): on a
    manufactured source the flow is the slab's own channel (``loop_time_s``,
    null for an open inlet, and ``return_fraction``), the material must move
    (1-group scalar, medium u > 0), variants may not set flow and
    ``verification.kernel_forms`` is refused. On an exports source the flow
    is a pinned volume record and a network (``msre``, ``stagnant``
    or ``explicit``); a variant may replace the primary's flow but not add
    one to a static primary; the cross-mesh operator
    (``reporting.cross_mesh.operator.flow``) flows exactly when the primary
    does; a fixed-source binding and ``reporting.wp5`` are refused. On both
    kinds grouping ``blind`` is refused with flow. An exports flow without
    ``volume_record`` takes the volumes of the exports; the JSON paths of
    such blocks go to ``flow_without_volume_record`` (no key without any),
    and run_tfm refuses exports that carry no volumes. The volume records'
    absolute paths go to ``flow_volume_records`` (by operator label and
    ``cross_mesh``, :data:`TFM_CROSS_MESH_LABEL`, which a variant id may not
    take in a flowing case with ``reporting.cross_mesh``); physics_sha256
    holds the flow with the volume record by its sha256 only
    (:func:`_tfm_flow_physics`).

    Replaced delayed-born columns (``operator.delayed_columns: {id, mesh,
    replicas}``, :func:`_tfm_dc`; a case without the key resolves exactly as
    before, no key added): exports sources only (a manufactured source is
    refused); the mesh defaults to the operator's (``source.mesh``;
    ``reporting.cross_mesh.mesh`` for the cross-mesh operator) and another mesh
    is refused; a variant inherits the primary's set, replaces it, or sets
    ``null`` for eigen columns, and may not add one to a case whose primary has
    none; the cross-mesh operator binds a set exactly when the primary does; an
    operator with a set must be grouping ``pooled`` with a kernel policy of the
    eigenvalue-moment forms (a binned form is refused) and ``delayed_kernel:
    element`` (:func:`_tfm_dc_rules`);
    a fixed-source binding, ``reporting.wp5`` and absorption modes and
    detectors are refused with the key;
    one set id names one set (given again, e.g. on the cross mesh, it must
    pin the same kernels), and the set ids, kernel ids and kernel sha256
    join the one id namespace and one file per sha256 of the pinned inputs.
    The kernels' absolute paths go to ``delayed_columns_sets`` (by set id);
    physics_sha256 holds a set as its kernels' sha256 in set order with the
    mesh (:func:`_tfm_dc_physics`)."""
    path = Path(path).resolve()
    case = load_yaml(path)
    validate(case, 'tfm_case')
    anchor = path.parent
    f = case['frequency']
    if f['min'] >= f['max']:
        raise ConfigError('frequency min must be less than max')
    src = case['source']
    kind = src['kind']
    regions = _tfm_ids(case.get('regions', []), 'region')
    modes = _tfm_ids(case['modes'], 'mode')
    detectors = _tfm_ids(case['detectors'], 'detector')
    if TFM_PRIMARY_LABEL in _tfm_ids(case.get('variants', []), 'variant'):
        raise ConfigError(f'variant id {TFM_PRIMARY_LABEL!r} is reserved: it labels the '
                          'primary operator (the operator block; npz K) in the outputs; '
                          'choose another variant id')
    for m in case['modes']:
        _tfm_region_ref(m, regions, 'mode')
    for d in case['detectors']:
        _tfm_region_ref(d, regions, 'detector')
    fs_mesh = None
    if kind == 'manufactured':
        default_policy = 'exact'
    else:                                  # as build_operator resolves kernel_policy=None
        from .tfm.operator import DEFAULT_BINNED_POLICY, DEFAULT_POLICY
        if 'fixed_source' in src:          # the binding's mesh (default: the source mesh)
            fs_mesh = src['fixed_source'].get('mesh', src['mesh'])
        default_policy = DEFAULT_BINNED_POLICY if fs_mesh == src['mesh'] else DEFAULT_POLICY
    operator = dict(TFM_OPERATOR_DEFAULTS, kernel_policy=default_policy)
    operator.update(case.get('operator', {}))
    # flowing fuel (operator.flow; no key without flow)
    flowing = 'flow' in operator
    if flowing:
        operator['flow'] = _tfm_flow(operator['flow'], kind, 'operator.flow')
    # replaced delayed-born columns (operator.delayed_columns;
    # no key without them)
    cross_raw = (((case.get('reporting') or {}).get('cross_mesh') or {}).get('operator') or {})
    dcols = 'delayed_columns' in operator
    if kind == 'manufactured' and (dcols or 'delayed_columns' in cross_raw or any(
            'delayed_columns' in v for v in case.get('variants', []))):
        raise ConfigError('delayed_columns applies to exports sources only ('
                          'delayed-column kernels replace the delayed-born columns of eigenvalue '
                          'exports); refused on a manufactured source')
    if dcols:
        operator['delayed_columns'] = _tfm_dc(operator['delayed_columns'], src['mesh'],
                                              'operator.delayed_columns')
    variants = []
    for v in case.get('variants', []):
        vv = dict(operator, **v)
        if 'flow' in v:
            if kind == 'manufactured':
                raise ConfigError(f'variant {v["id"]}: a manufactured case has one flow '
                                  '(operator.flow, one FV reference); a variant may not set it')
            if not flowing:
                raise ConfigError(f'variant {v["id"]}: flow is set on the operator block (the '
                                  'primary); a variant may change it, not add it to a static case')
            vv['flow'] = _tfm_flow(v['flow'], kind, f'variant {v["id"]}.flow')
        if 'delayed_columns' in v:
            if not dcols:
                raise ConfigError(f'variant {v["id"]}: delayed_columns is set on the operator '
                                  'block (the primary); a variant may replace it or set it to '
                                  'null (eigen columns), not add it to a case without it')
            vv['delayed_columns'] = _tfm_dc(v['delayed_columns'], src['mesh'],
                                            f'variant {v["id"]}.delayed_columns')
        variants.append(vv)
    for where, op in [('operator', operator)] + [(f'variant {v["id"]}', v) for v in variants]:
        if 'flow' in op and op['grouping'] == 'blind':
            raise ConfigError(f'{where}: flow with grouping blind is refused: flow needs the '
                              'born-type groups pooled or family (a blind column mixes prompt- '
                              'and delayed-born births in their static proportions)')
        _tfm_dc_rules(op, where)
    ver = dict(case.get('verification', {}))
    ver.setdefault('max_backward_error', TFM_DEFAULT_MAX_BACKWARD_ERROR)
    out = {'name': case['name'], 'source_path': str(path), 'outputs': case['outputs'],
           'source_kind': kind, 'threads': case.get('threads')}
    resolved_source = {'kind': kind}
    if kind == 'manufactured':
        sub = {}
        for key, schema_name in (('material', 'material_set'), ('geometry', 'geometry_1d')):
            sub_path = _resolve(anchor, src[key]).resolve()
            data = load_yaml(sub_path)
            validate(data, schema_name)
            sub[key] = {'config': data, 'path': str(sub_path), 'sha256': config_hash(data),
                        'file_sha256': hashlib.sha256(sub_path.read_bytes()).hexdigest()}
        material, geometry = sub['material']['config'], sub['geometry']['config']
        if flowing:                        # the flowing manufactured slab
            if material['groups'] != 1 or any(
                    isinstance(material['medium'][k], list)
                    for k in ('D', 'v', 'sigma_a', 'nu_sigma_f', 'u')) or any(
                    isinstance(p['beta'], list) for p in material['precursors']):
                raise ConfigError('a flowing manufactured TFM case is 1-group with scalar medium '
                                  'values and scalar precursor beta')
            if not material['medium']['u'] > 0:
                raise ConfigError('a flowing manufactured TFM case (operator.flow) needs a moving '
                                  'salt (medium u > 0)')
            if 'kernel_forms' in ver:
                raise ConfigError('verification.kernel_forms applies to a stagnant manufactured '
                                  'case (no operator.flow)')
        else:
            if material['medium']['u'] != 0:
                raise ConfigError('a manufactured TFM case needs a stagnant material (medium u = '
                                  '0)')
            _require_stagnant_one_group(material)
        if not material['precursors']:
            raise ConfigError('a manufactured TFM case needs at least one precursor family')
        n = geometry['n_cells']
        physics_families = len(material['precursors'])
        dx = geometry['length_cm'] / n
        centers = [(i + 0.5) * dx for i in range(n)]
        for d in case['detectors']:
            if d['kind'] == 'absorption':
                raise ConfigError(f'detector {d["id"]}: the absorption detector uses the '
                                  'two-moment absorption kernel, which is not exact on a '
                                  'manufactured TFM; use kind flux')
        for op in [operator] + variants:
            if op['shape_source'] != 'own':
                raise ConfigError('a manufactured TFM has no replica set: shape_source must be '
                                  'own')
        ver.setdefault('fv_reference', {'rtol': TFM_DEFAULT_FV_RTOL})
        if 'identity' in ver or 'reporting' in case:
            raise ConfigError('verification.identity and reporting apply to exports sources '
                              'only (the identity checks and the reported '
                              'diagnostics)')
        out['source'] = {'kind': kind, **sub, 'n_cells': n}
        resolved_source.update(material=material, geometry=geometry)
        physics_source = {'kind': kind, 'material': _strip(material),
                          'geometry': _strip(geometry)}
    else:
        n, centers = None, None
        physics_families = None
        for d in case['detectors']:
            if d['kind'] == 'flux':
                raise ConfigError(f'detector {d["id"]}: the flux detector needs a manufactured '
                                  'source')
        for key in ('fv_reference', 'kernel_forms'):
            if key in ver:
                raise ConfigError(f'verification.{key} applies to manufactured sources only')
        if flowing:                        # what a flowing exports case cannot carry
            rep_in = case.get('reporting') or {}
            if 'fixed_source' in src or 'fixed_source' in (rep_in.get('cross_mesh') or {}):
                raise ConfigError('operator.flow with a fixed-source binding is not supported '
                                  '(the flowing exports path takes eigenvalue-moment kernels)')
            if 'wp5' in rep_in:
                raise ConfigError('reporting.wp5 is refused with operator.flow: the RAPID-slow '
                                  'model has no flow (its quantities are those of a static case)')
        dc_sets = {}
        if dcols:                          # what a delayed-column case cannot carry
            rep_in = case.get('reporting') or {}
            if 'fixed_source' in src or 'fixed_source' in (rep_in.get('cross_mesh') or {}):
                raise ConfigError('operator.delayed_columns with a fixed-source binding is not '
                                  'supported (the replaced columns take eigenvalue-moment '
                                  'kernels from their own moments; no binned kernel)')
            if 'wp5' in rep_in:
                raise ConfigError('reporting.wp5 is refused with operator.delayed_columns: the '
                                  'quantities of that block use the eigen columns of the static '
                                  'case')
            for item in case['modes'] + case['detectors']:
                if item['kind'] == 'absorption':
                    raise ConfigError(f'{item["id"]}: absorption modes and detectors are refused '
                                      'with operator.delayed_columns (the columns replace '
                                      'production only; the delayed-born absorption per birth '
                                      'is not replaced)')
            # one set per id: a set given again (the cross mesh, a variant) with the
            # same id must be the same kernels
            given = [('operator.delayed_columns', operator['delayed_columns'])] + [
                (f'variant {v["id"]}.delayed_columns', v['delayed_columns'])
                for v in variants if v.get('delayed_columns') is not None]
            if cross_raw.get('delayed_columns') is not None:
                given.append(('reporting.cross_mesh.operator.delayed_columns',
                              _tfm_dc(cross_raw['delayed_columns'],
                                      cross_raw['delayed_columns'].get('mesh', ''),
                                      'reporting.cross_mesh.operator.delayed_columns')))
            for where, dc in given:
                prev = dc_sets.get(dc['id'])
                if prev is not None and prev['replicas'] != dc['replicas']:
                    raise ConfigError(f'{where}: delayed-column set id {dc["id"]!r} is given '
                                      'twice with different kernels; one id names one set')
                dc_sets.setdefault(dc['id'], dc)
        dc_ids = [x for dc in dc_sets.values() for x in [{'id': dc['id']}] + dc['replicas']]
        dc_shas = [k for dc in dc_sets.values() for k in dc['replicas']]
        # every pinned input, kernel-set members and the cross-mesh binding
        # (reporting.cross_mesh.fixed_source) included: one id
        # namespace and one file per sha256
        cross_fs = ((case.get('reporting') or {}).get('cross_mesh') or {}).get('fixed_source')
        fs_ids, fs_shas = _tfm_fs_items(src.get('fixed_source'), 'source.fixed_source')
        cx_ids, cx_shas = _tfm_fs_items(cross_fs, 'reporting.cross_mesh.fixed_source')
        gates = list(src.get('gate_records', []))
        _tfm_ids(list(src['replicas']) + fs_ids + cx_ids + gates + dc_ids, 'input')
        pinned = list(src['replicas']) + fs_shas + cx_shas + gates + dc_shas
        pinned_by_sha = {}
        for item in pinned:
            sha = item['sha256'].lower()
            if sha in pinned_by_sha:
                raise ConfigError(f'inputs {pinned_by_sha[sha]} and {item["id"]} pin the same '
                                  f'sha256 {sha}: each pinned input is a distinct file')
            pinned_by_sha[sha] = item['id']

        def pin(item):
            return {'id': item['id'], 'path': item['path'],
                    'resolved_path': str(_resolve(anchor, item['path']).resolve()),
                    'sha256': item['sha256'].lower()}

        def gate_pin(item):
            out_g = pin(item)
            if 'waiver' in item:           # opt-in waiver of a failed R4_lambda item
                out_g['waiver'] = _tfm_gate_waiver(item, anchor)
            return out_g
        res = {'kind': kind, 'mesh': src['mesh'],
               'replicas': [pin(r) for r in src['replicas']],
               'fixed_source': (_tfm_fs_pin(src['fixed_source'], anchor, fs_mesh)
                                if 'fixed_source' in src else None),
               'gate_records': [gate_pin(g) for g in src.get('gate_records', [])],
               'compare_h5': bool(src.get('compare_h5', False)),
               'allow_typeblind': bool(src.get('allow_typeblind', False))}
        if any(op['shape_source'] == 'pooled' for op in [operator] + variants) \
                and len(res['replicas']) < 2:
            raise ConfigError('shape_source pooled needs at least two replicas')
        cbr = _tfm_cluster_build_record(src.get('cluster_build_record'), 'fixed_source' in src,
                                        cross_fs is not None, anchor)
        if cbr is not None:                # only when given
            res['cluster_build_record'] = cbr
        out['source'] = res
        resolved_source.update({k: v for k, v in src.items() if k != 'kind'})
        if 'fixed_source' in src:          # the resolved binding mesh (spelling-independent)
            resolved_source['fixed_source'] = dict(src['fixed_source'], mesh=fs_mesh)
        resolved_source.setdefault('compare_h5', False)
        resolved_source.setdefault('allow_typeblind', False)
        fs_in = src.get('fixed_source')
        if fs_in is None:
            fs_phys = None
        elif _tfm_is_kernel_set(fs_in):        # the kernels' sha256 in set order
            fs_phys = {'kernel_set': [k['sha256'].lower() for k in fs_in['replicas']],
                       'mesh': fs_mesh}
        else:
            fs_phys = {'sha256': fs_in['sha256'].lower(), 'mesh': fs_mesh}
        if fs_in is not None:              # physics options only
            if fs_in.get('born') is not None:
                fs_phys['born'] = fs_in['born']
            if fs_in.get('support', 'own') != 'own':
                fs_phys['support'] = fs_in['support']
            if fs_in.get('sources') == 'independent':
                fs_phys['sources'] = 'independent'
                fs_phys['source_sha256'] = {k: v.lower()
                                            for k, v in fs_in.get('source_sha256', {}).items()}
        physics_source = {'kind': kind, 'mesh': src['mesh'],
                          'replicas': [r['sha256'].lower() for r in src['replicas']],
                          'fixed_source': fs_phys,
                          'gate_records': [g['sha256'].lower()
                                           for g in src.get('gate_records', [])],
                          'allow_typeblind': res['allow_typeblind']}
        if cbr is not None:                # only when given
            physics_source['cluster_build_record'] = cbr['sha256']
    region_bins = {rid: _tfm_region_cells(r, n, centers) for rid, r in regions.items()}
    mode_list = []
    for m in case['modes']:
        m = dict(m)
        if m['kind'] == 'production_scaling':
            m.setdefault('types', 'all')
        if m['kind'] == 'absorption':
            m.setdefault('closure', 'B')
            m['one_group'] = kind == 'manufactured'
        mode_list.append(m)
    det_list = []
    for d in case['detectors']:
        d = dict(d)
        d.setdefault('normalize', 'absolute')
        if d['kind'] == 'production':
            d.setdefault('delayed_production', 'fission')
        det_list.append(d)
    kf = ver.get('kernel_forms')
    if kf is not None:
        kf = dict(kf)
        if kf['mode'] not in modes:
            raise ConfigError(f'verification.kernel_forms: unknown mode id {kf["mode"]!r}')
        if kf['detector'] not in detectors:
            raise ConfigError(f'verification.kernel_forms: unknown detector id '
                              f'{kf["detector"]!r}')
        km = next(m for m in mode_list if m['id'] == kf['mode'])
        kd = next(d for d in det_list if d['id'] == kf['detector'])
        if km['kind'] != 'production_scaling' or km['types'] != 'all' or 'region' in km:
            raise ConfigError('verification.kernel_forms.mode must be the uniform nu mode '
                              '(production_scaling, types all, no region)')
        if kd['kind'] != 'births' or 'region' in kd or kd['normalize'] != 'absolute' \
                or 'electronics' in kd:
            raise ConfigError('verification.kernel_forms.detector must be the total births '
                              'detector (births, no region, absolute, no electronics)')
        kf.setdefault('forms', list(TFM_KERNEL_FORMS))
        forms = set(kf['forms'])
        need = {'closed_loop_rule': {'exponential'},
                'two_moment_gamma_below_exponential': {'exponential', 'two_moment', 'gamma'},
                'binned_moment_at_or_below_binned': {'binned', 'binned_moment'}}
        for key, req in need.items():
            if key in kf and not req <= forms:
                raise ConfigError(f'verification.kernel_forms.{key} needs the forms '
                                  f'{sorted(req)}; forms = {sorted(forms)}')
        rule = kf.get('closed_loop_rule')
        if rule is not None and rule['ratio_min'] >= rule['ratio_max']:
            raise ConfigError('verification.kernel_forms.closed_loop_rule: ratio_min must be '
                              'less than ratio_max')
        ver['kernel_forms'] = kf
    reporting = None
    if kind == 'exports':
        ver, reporting = _tfm_identity_reporting(case, ver, out['source'], operator, variants,
                                                 mode_list, det_list, region_bins, anchor)
        ia = (ver.get('identity') or {}).get('analysis')
        if ia is not None:                 # only when given
            out['identity_analysis'] = dict(ia, resolved_path=str(_resolve(anchor, ia['path'])
                                                                  .resolve()))
            physics_source['identity_analysis'] = ia['sha256']
        cm = (reporting or {}).get('cross_mesh')
        if cm is not None and ('flow' in cm['operator']) != flowing:
            raise ConfigError('reporting.cross_mesh: the cross-mesh operator flows exactly when '
                              'the primary does (operator.flow and '
                              'reporting.cross_mesh.operator.flow, a network on the cross mesh)')
        if cm is not None and flowing:
            cm['operator']['flow'] = _tfm_flow(cm['operator']['flow'], kind,
                                               'reporting.cross_mesh.operator.flow')
            if cm['operator']['grouping'] == 'blind':
                raise ConfigError('reporting.cross_mesh: flow with grouping blind is refused')
            if any(v['id'] == TFM_CROSS_MESH_LABEL for v in variants):
                raise ConfigError(f'variant id {TFM_CROSS_MESH_LABEL!r} is reserved in a '
                                  'flowing case with reporting.cross_mesh: it labels the '
                                  'cross-mesh operator\'s flow network (its volume record, '
                                  'the manifest\'s inputs.flow.networks and flow.networks); '
                                  'choose another variant id')
        if cm is not None and ('delayed_columns' in cm['operator']) != dcols:
            raise ConfigError('reporting.cross_mesh: the cross-mesh operator binds a '
                              'delayed-column set exactly when the primary does '
                              '(operator.delayed_columns and reporting.cross_mesh.operator.'
                              'delayed_columns)')
        if cm is not None and dcols:
            cm['operator']['delayed_columns'] = _tfm_dc(
                cm['operator']['delayed_columns'], cm['mesh'],
                'reporting.cross_mesh.operator.delayed_columns')
            _tfm_dc_rules(cm['operator'], 'reporting.cross_mesh')
    if dcols:                              # the kernels' paths resolved relative to the case
        out['delayed_columns_sets'] = {
            sid: {'id': sid, 'kernels': [dict(k, resolved_path=str(_resolve(anchor, k['path'])
                                                                     .resolve()))
                                         for k in dc['replicas']]}
            for sid, dc in dc_sets.items()}
    if flowing and kind == 'exports':      # volume records resolved relative to the case file
        out['flow_volume_records'] = {
            label: str(_resolve(anchor, op['flow']['volume_record']['path']).resolve())
            for label, op in [(TFM_PRIMARY_LABEL, operator)] + [(v['id'], v) for v in variants]
            + ([(TFM_CROSS_MESH_LABEL, reporting['cross_mesh']['operator'])]
               if (reporting or {}).get('cross_mesh') is not None else [])
            if 'volume_record' in op['flow']}
        without = _tfm_flow_without_record(case)
        if without:
            out['flow_without_volume_record'] = without
    # after every other load-time refusal, so each keeps its message;
    # the cross-mesh operator last
    cross_operator = ((reporting or {}).get('cross_mesh') or {}).get('operator')
    _tfm_binned_policies(kind, src.get('mesh'), fs_mesh, operator, variants, cross_operator)
    _tfm_born_rules(kind, out['source'], operator, variants, reporting)
    out.update(frequency=f, operator=operator, variants=variants, modes=mode_list,
               detectors=det_list, regions={rid: dict(regions[rid], cells=region_bins[rid])
                                            for rid in regions},
               verification=ver, reporting=reporting)
    resolved = {'name': case['name'], 'source': resolved_source, 'frequency': f,
                'operator': operator, 'variants': variants,
                'regions': case.get('regions', []), 'modes': mode_list,
                'detectors': det_list, 'threads': case.get('threads'),
                'verification': ver, 'outputs': case['outputs']}
    if reporting is not None:          # with the register and cross-binding paths as given
        resolved['reporting'] = _without_resolved_paths(reporting)     # (resolved at run time)
    if 'description' in case:
        resolved['description'] = case['description']
    out['resolved_config'] = resolved

    def inline(item):
        # the region as its resolved (sorted) cell set: bins, bin_range and
        # x_range_cm spellings of the same cells are the same physics; on a
        # manufactured source a region covering the whole mesh is no region,
        # and a production types set matching a keyword is written as that
        # keyword
        x = _strip(item)
        if x.get('kind') == 'production_scaling':
            x['types'] = _tfm_physics_types(x.get('types', 'all'), physics_families)
        if 'region' in x:
            cells = region_bins[x['region']]
            if n is not None and cells == list(range(n)):
                del x['region']
            else:
                x['region'] = {'cells': cells}
        return x
    physics = {'source': physics_source,
               'frequency': dict(f, min=float(f['min']), max=float(f['max'])),
               'operator': _tfm_physics_operator(operator),
               'variants': [_strip(_tfm_physics_operator(v)) for v in variants],
               'modes': [inline(m) for m in mode_list],
               'detectors': [inline(d) for d in det_list]}
    out['physics_sha256'] = config_hash(physics)
    out['sha256'] = config_hash(resolved)
    return out


# ---------------------------------------------- literature benchmarks

BENCHMARK_MAX_ANCHORS = 20      # per figure, so that no figure is copied whole
# the interpretation keys an earlier preregistration record covers (relaxes and
# provenance were declared later; an extends check hashes
# the earlier interpretations restricted to these keys)
BENCHMARK_PREREG_ORIGINAL_KEYS = ('id', 'description', 'settings')


def benchmark_prereg_sha256(figure: dict, part: str) -> str:
    """sha256 of a figure's preregistered content: ``part='interpretations'``
    (the interpretation list) or ``'anchor_positions'`` (panel, curve, kind
    and x of every anchor, without the digitized values, and the figure's
    normalization block when it has one), so a record made before
    digitizing still verifies after the values are filled in."""
    if part == 'interpretations':
        return config_hash({'interpretations': figure['interpretations']})
    if part == 'anchor_positions':
        rec = {'anchor_positions': [
            [a['panel'], a['curve'], a.get('kind', 'value'), a['x']]
            for a in figure.get('anchors', [])]}
        if 'normalization' in figure:      # the scale reference point
            rec['normalization'] = figure['normalization']
        return config_hash(rec)
    raise ValueError(f'unknown preregistration part {part!r}')


def _benchmark_rules(d: dict) -> None:
    main = d['source']
    if 'file' not in main or 'file_sha256' not in main or main.get('on_disk') is False:
        raise ConfigError('source: the transcribed source needs its on-disk file and file_sha256')
    for s in d.get('related_sources', []):
        if s.get('on_disk', True) and ('file' not in s or 'file_sha256' not in s):
            raise ConfigError(f'related source {s["id"]}: on disk needs file and file_sha256 '
                              '(else on_disk: false)')
    sources = {main['id']} | {s['id'] for s in d.get('related_sources', [])}

    def unique(items, what):
        ids = [i['id'] for i in items]
        dup = sorted({i for i in ids if ids.count(i) > 1})
        if dup:
            raise ConfigError(f'duplicate {what} id(s): {dup}')
        return set(ids)

    def walk(node, path):                 # locators and printed values everywhere
        if isinstance(node, dict):
            loc = node.get('locator')
            if isinstance(loc, dict) and loc.get('source', d['source']['id']) not in sources:
                raise ConfigError(f'{path}.locator: unknown source {loc["source"]!r} '
                                  f'(known: {sorted(sources)})')
            if 'printed' in node and 'value' in node:
                try:
                    printed = float(node['printed'])
                except ValueError:
                    raise ConfigError(f'{path}: printed {node["printed"]!r} is not a number') \
                        from None
                if printed != node['value']:
                    raise ConfigError(f'{path}: value {node["value"]!r} differs from the printed '
                                      f'{node["printed"]!r}')
            for k, v in node.items():
                walk(v, f'{path}.{k}')
        elif isinstance(node, list):
            for i, v in enumerate(node):
                walk(v, f'{path}[{i}]')
    walk(d, '$')
    benchmarks = {b['id']: b for b in d['benchmarks']}
    unique(d['benchmarks'], 'benchmark')
    figures = d.get('figures', [])
    unique(figures, 'figure')
    assumptions = list(d.get('assumptions', []))
    for b in d['benchmarks']:
        assumptions += b.get('assumptions', [])
        unique(b['equations'], f'benchmark {b["id"]} equation')
        for c in b.get('checks', []):
            if not c['band']['lo'] < c['band']['hi']:
                raise ConfigError(f'benchmark {b["id"]} check {c["id"]}: band lo must be below hi')
            if 'system' in c and c['system'] not in b['model'].get('systems', []):
                raise ConfigError(f'benchmark {b["id"]} check {c["id"]}: system {c["system"]!r} '
                                  'is not a system of the benchmark')
        for s in b['model'].get('systems', []):
            if s not in d.get('systems', {}):
                raise ConfigError(f'benchmark {b["id"]}: unknown system {s!r}')
    for f in figures:
        fid = f['id']
        assumptions += f.get('assumptions', [])
        for b in f['benchmarks']:
            if b not in benchmarks:
                raise ConfigError(f'figure {fid}: unknown benchmark {b!r}')
        unique(f['interpretations'], f'figure {fid} interpretation')
        panels = {p['id']: p for p in f['panels']}
        unique(f['panels'], f'figure {fid} panel')
        for p in f['panels']:
            unique(p['curves'], f'figure {fid} panel {p["id"]} curve')
            for c in p['curves']:
                if c['benchmark'] not in f['benchmarks']:
                    raise ConfigError(f'figure {fid} panel {p["id"]} curve {c["id"]}: benchmark '
                                      f'{c["benchmark"]!r} is not one of the figure\'s '
                                      f'{f["benchmarks"]}')
                systems = benchmarks[c['benchmark']]['model'].get('systems')
                if 'system' in c and (systems is None or c['system'] not in systems):
                    raise ConfigError(f'figure {fid} curve {c["id"]}: system {c["system"]!r} is '
                                      f'not a system of benchmark {c["benchmark"]}')
        anchors = f.get('anchors', [])
        if len(anchors) > BENCHMARK_MAX_ANCHORS:
            raise ConfigError(f'figure {fid}: {len(anchors)} anchors; at most '
                              f'{BENCHMARK_MAX_ANCHORS} per figure')
        if (f['status'] == 'anchors') != bool(anchors):
            raise ConfigError(f'figure {fid}: status {f["status"]!r} with {len(anchors)} anchors '
                              "(status 'anchors' iff anchors are given)")
        seen = set()
        for a in anchors:
            if a['panel'] not in panels:
                raise ConfigError(f'figure {fid}: anchor on unknown panel {a["panel"]!r}')
            if a['curve'] not in {c['id'] for c in panels[a['panel']]['curves']}:
                raise ConfigError(f'figure {fid}: anchor on unknown curve {a["curve"]!r} of '
                                  f'panel {a["panel"]}')
            key = (a['panel'], a['curve'], a.get('kind', 'value'), a['x'])
            if key in seen:
                raise ConfigError(f'figure {fid}: duplicate anchor {key}')
            seen.add(key)
            if panels[a['panel']]['y_axis']['scale'] == 'log' and a.get('kind', 'value') == 'value' \
                    and a['value'] <= 0:
                raise ConfigError(f'figure {fid}: log-axis anchor value must be positive')
        cm = f.get('curve_maxima')
        if cm is not None:
            for pid in cm['x_calibration']:
                if pid not in panels:
                    raise ConfigError(f'figure {fid}: curve_maxima x_calibration of unknown panel {pid!r}')
            seen_cm = set()
            for v in cm['values']:
                where = f'figure {fid}: curve_maxima {v["panel"]}/{v["curve"]}'
                if v['panel'] not in panels:
                    raise ConfigError(f'{where}: unknown panel')
                if v['curve'] not in {c['id'] for c in panels[v['panel']]['curves']}:
                    raise ConfigError(f'{where}: unknown curve')
                if v['panel'] not in cm['x_calibration']:
                    raise ConfigError(f'{where}: its panel has no x_calibration')
                if (v['panel'], v['curve']) in seen_cm:
                    raise ConfigError(f'{where}: duplicate')
                seen_cm.add((v['panel'], v['curve']))
                prev = -1
                for lo, hi in v['visible_columns']:
                    if not prev < lo <= hi:
                        raise ConfigError(f'{where}: visible_columns must be increasing, '
                                          'non-overlapping [first, last] column runs')
                    prev = hi
        norm = f.get('normalization')
        if norm is not None:
            if norm['panel'] not in panels:
                raise ConfigError(f'figure {fid}: normalization on unknown panel {norm["panel"]!r}')
            if norm.get('per_panel') and norm['panel'] != f['panels'][0]['id']:
                raise ConfigError(f'figure {fid}: a per_panel normalization names the first panel '
                                  f'{f["panels"][0]["id"]!r} (got {norm["panel"]!r})')
            # per_panel applies the reference rule in every panel (one factor per panel)
            for pid in ([p['id'] for p in f['panels']] if norm.get('per_panel')
                        else [norm['panel']]):
                curve_ids = [c['id'] for c in panels[pid]['curves']]
                if 'common_curve' in norm and norm['common_curve'] not in curve_ids:
                    raise ConfigError(f'figure {fid}: normalization common_curve '
                                      f'{norm["common_curve"]!r} is not a curve of panel {pid}')
                if anchors:
                    have = {a['curve'] for a in anchors if a['panel'] == pid
                            and a.get('kind', 'value') == 'value' and a['x'] == norm['reference_x']}
                    missing = [c for c in curve_ids if c not in have]
                    if missing:
                        raise ConfigError(f'figure {fid}: normalization needs a value anchor at x = '
                                          f'{norm["reference_x"]!r} on panel {pid} for every '
                                          f'curve (missing: {missing})')
        prereg = f['preregistration']
        for part in ('interpretations', 'anchor_positions'):
            rec = prereg.get(part)
            if part == 'anchor_positions' and bool(rec) != bool(anchors):
                raise ConfigError(f'figure {fid}: preregistration.anchor_positions is required '
                                  'exactly when anchors are given')
            if rec is not None and rec['sha256'] != benchmark_prereg_sha256(f, part):
                raise ConfigError(f'figure {fid}: the {part} differ from their preregistration '
                                  f'record ({rec["recorded"]}, sha256 {rec["sha256"][:12]}...): '
                                  'preregistered content may not change after the record; '
                                  'record a discrepancy instead')
            ext = None if rec is None else rec.get('extends')
            if ext is not None:
                if part != 'interpretations':
                    raise ConfigError(f'figure {fid}: only the interpretations record may extend '
                                      'an earlier one (interpretations appended before digitizing)')
                for e in (ext if isinstance(ext, list) else [ext]):
                    if not e['count'] <= len(f['interpretations']):
                        raise ConfigError(f'figure {fid}: preregistration.interpretations.extends.'
                                          f'count {e["count"]} exceeds the '
                                          f'{len(f["interpretations"])} interpretations')
                    head = {'interpretations': [
                        {k: i[k] for k in BENCHMARK_PREREG_ORIGINAL_KEYS if k in i}
                        for i in f['interpretations'][:e['count']]]}
                    if e['sha256'] != benchmark_prereg_sha256(head, 'interpretations'):
                        raise ConfigError(f'figure {fid}: the first {e["count"]} interpretations '
                                          f'differ from the earlier record ({e["recorded"]}, sha256 '
                                          f'{e["sha256"][:12]}...): an extension may only append '
                                          'interpretations and declare relaxes / provenance')
        for i in f['interpretations']:
            sc, st = i['scale_class'], i['settings']
            if st.get('scale') in ('common', 'per_curve') and st['scale'] != sc:
                raise ConfigError(f'figure {fid}: interpretation {i["id"]} has settings scale '
                                  f'{st["scale"]!r} but scale_class {sc!r}')
            if (st.get('normalization') == 'per_curve_maximum') != (sc == 'per_curve') \
                    and 'normalization' in st:
                raise ConfigError(f'figure {fid}: interpretation {i["id"]}: normalization '
                                  f'{st["normalization"]!r} with scale_class {sc!r} (a '
                                  'per_curve_maximum normalization is scale_class per_curve, '
                                  'and only it)')
        ids = [i['id'] for i in f['interpretations']]
        relaxes = {i['id']: list(i.get('relaxes', [])) for i in f['interpretations']}
        for iid, targets in relaxes.items():
            for t in targets:
                if t not in ids:
                    raise ConfigError(f'figure {fid}: interpretation {iid} relaxes unknown '
                                      f'interpretation {t!r}')
                if t == iid:
                    raise ConfigError(f'figure {fid}: interpretation {iid} relaxes itself')
            if len(set(targets)) != len(targets):
                raise ConfigError(f'figure {fid}: interpretation {iid} lists a relaxed '
                                  'interpretation twice')
        state = {}

        def visit(iid, path):
            if state.get(iid) == 'done':
                return
            if state.get(iid) == 'open':
                raise ConfigError(f'figure {fid}: the relaxes declarations form a cycle '
                                  f'({" -> ".join(path + [iid])})')
            state[iid] = 'open'
            for t in relaxes[iid]:
                visit(t, path + [iid])
            state[iid] = 'done'
        for iid in ids:
            visit(iid, [])
        qualified = set()
        for q in f.get('qualifiers', []):
            for iid in q['interpretations']:
                if iid not in ids:
                    raise ConfigError(f'figure {fid}: qualifier names unknown interpretation {iid!r}')
                if iid in qualified:
                    raise ConfigError(f'figure {fid}: interpretation {iid} is qualified twice '
                                      '(at most one qualifier per interpretation)')
                qualified.add(iid)
    known_assumptions = unique(assumptions, 'assumption')
    for f in figures:
        for q in f.get('qualifiers', []):
            if q['assumption'] not in known_assumptions:
                raise ConfigError(f'figure {f["id"]}: qualifier cites unknown assumption '
                                  f'{q["assumption"]!r}')
        for q in f.get('verdict_qualifiers', []):
            if q['assumption'] not in known_assumptions:
                raise ConfigError(f'figure {f["id"]}: verdict qualifier cites unknown '
                                  f'assumption {q["assumption"]!r}')
        # history interpretations: kept with their earlier outcome,
        # excluded from every verdict rule
        ids = [i['id'] for i in f['interpretations']]
        hist = {i['id']: i['history'] for i in f['interpretations'] if 'history' in i}
        if hist and len(hist) == len(ids):
            raise ConfigError(f'figure {f["id"]}: every interpretation is history (a figure needs '
                              'at least one candidate)')
        for iid, h in hist.items():
            where = f'figure {f["id"]}: history of interpretation {iid}'
            if h['assumption'] not in known_assumptions:
                raise ConfigError(f'{where} cites unknown assumption {h["assumption"]!r}')
            succ = h.get('successors', [])
            if h['kind'] == 'superseded' and not succ:
                raise ConfigError(f'{where}: a superseded interpretation names its successors')
            if len(set(succ)) != len(succ):
                raise ConfigError(f'{where}: a successor is listed twice')
            for t in succ:
                if t not in ids:
                    raise ConfigError(f'{where}: unknown successor {t!r}')
                if t in hist:
                    raise ConfigError(f'{where}: successor {t!r} is itself history')
    # repository sources and path locators: a file of a git repository
    # is pinned by its commit and blob; a path locator names such a file, a page locator a
    # paginated source
    all_sources = [main] + list(d.get('related_sources', []))
    for s in all_sources:
        where = 'source' if s is main else f'related source {s["id"]}'
        if 'repository' in s:
            missing = [] if 'commit' in s else ['commit']
            if s.get('on_disk', True):
                missing += [k for k in ('file', 'file_sha256', 'blob') if k not in s]
            if missing:
                raise ConfigError(f'{where}: a repository source needs its commit, and on disk '
                                  f'also file, file_sha256 and blob (missing: {missing})')
        else:
            pins = [k for k in ('commit', 'blob') if k in s]
            if pins:
                raise ConfigError(f'{where}: {pins} pin a file of a repository: they need '
                                  'repository')
    by_id = {s['id']: s for s in all_sources}

    def walk_paths(node, path):
        if isinstance(node, dict):
            loc = node.get('locator')
            if isinstance(loc, dict):
                sid = loc.get('source', main['id'])
                s = by_id[sid]
                if 'path' in loc:
                    if 'repository' not in s:
                        raise ConfigError(f'{path}.locator: a path locator names a repository '
                                          f'source ({sid!r} has no repository: give its page)')
                    if loc['path'] != s.get('file'):
                        raise ConfigError(f'{path}.locator: path {loc["path"]!r} is not the '
                                          f'file of source {sid!r} ({s.get("file")!r})')
                if 'page' in loc and 'repository' in s:
                    raise ConfigError(f'{path}.locator: a page locator names a source without '
                                      f'repository ({sid!r} is a repository file: give its '
                                      'path)')
            for k, v in node.items():
                walk_paths(v, f'{path}.{k}')
        elif isinstance(node, list):
            for i, v in enumerate(node):
                walk_paths(v, f'{path}[{i}]')
    walk_paths(d, '$')


def load_benchmark(path: str | Path) -> dict:
    """Load one literature benchmark definition file (a YAML file of the form of
    ``schemas/benchmark.schema.json``). Beyond the schema
    (ConfigError): duplicate YAML keys and non-finite numbers; duplicate
    benchmark, figure, panel, curve, interpretation, equation and
    assumption ids; locators naming an unknown source; a ``printed`` value
    that does not parse to ``value``; check bands with lo >= hi; unknown
    benchmark, system, panel or curve references; more than
    :data:`BENCHMARK_MAX_ANCHORS` anchors per figure; a status that
    disagrees with the anchors; duplicate anchors; nonpositive log-axis
    values; curve_maxima (a figure's digitized stroke maxima for its
    per_curve_maximum interpretations) naming an unknown panel or curve, a
    panel without x_calibration, a duplicate curve or visible_columns
    runs that are not increasing and disjoint; a normalization block
    on an unknown panel, with a common_curve not on
    that panel, or, with anchors, without a value anchor at its reference_x
    for every curve of that panel (with ``per_panel: true``: of every
    panel, and its ``panel`` must be the figure's first); a preregistration record whose sha256
    (:func:`benchmark_prereg_sha256`) no longer matches the
    interpretations or anchor positions; an interpretations record that
    extends earlier ones (one record or a list: interpretations appended
    before digitizing, or relaxes / provenance declared later) whose first
    `count` interpretations, restricted to the keys
    :data:`BENCHMARK_PREREG_ORIGINAL_KEYS`, no longer match an earlier
    sha256, or whose count exceeds the number of interpretations, and an
    extension on the anchor_positions record; a `relaxes` declaration naming
    an unknown interpretation, itself or one interpretation twice, and
    relaxes declarations that form a cycle; an interpretation whose
    scale_class (fixed, common, per_curve) contradicts its settings (a
    settings scale common or per_curve must equal it; a normalization
    per_curve_maximum is per_curve and every other normalization is not);
    a figure qualifier (``qualifiers``, a text every reproduction claim by
    the named interpretations carries) naming an
    unknown interpretation, an interpretation qualified twice, or an
    unknown assumption; a verdict qualifier (``verdict_qualifiers``, a text
    every statement of the figure's main verdict carries, reproduced or
    not) citing an unknown assumption; a check naming a system that
    is not one of its
    benchmark's (``system``); a history interpretation (``history``:
    kept with its earlier outcome and excluded from every verdict) citing an
    unknown assumption, a superseded one without successors, a successor
    listed twice, unknown or itself history, and a figure whose
    interpretations are all history. Repository sources (``repository``,
    ``commit``, ``blob``): a source with a repository
    without its commit, or on disk without its file (the path in the
    repository), file_sha256 or blob; a commit or blob without a
    repository; a ``path`` locator (the schema allows exactly one of
    ``page`` and ``path``) naming a source without a repository, or whose
    path is not that source's file; a ``page`` locator naming a source with
    a repository.
    Returns {'definition', 'path',
    'sha256' (config_hash of the definition), 'file_sha256'}."""
    path = Path(path).resolve()
    data = load_yaml(path)
    validate(data, 'benchmark')
    _benchmark_rules(data)
    return {'definition': data, 'path': str(path), 'sha256': config_hash(data),
            'file_sha256': hashlib.sha256(path.read_bytes()).hexdigest()}


# ------------------------------------ noise-output simulation

NOISE_TERM_DEFAULT_UNIT = {'absorption': 'relative', 'fission': 'relative',
                           'source': 'n/(cm^3 s)'}
NOISE_BAND_DEFAULTS = {'below_band': 'refuse', 'rule': 'trapezoid_log_f'}


def noise_frequency_axes(freq: dict):
    """(f_hz, omega_rad_s) of a noise-sim frequency block: the grid numbers
    of :func:`msrnoise.noise.frequency_grid` (geomspace / linspace of min,
    max, n_points) in the block's unit. Unit rad/s: omega = the grid
    exactly, f = omega/(2 pi). Unit Hz: omega = 2 pi x the grid
    (:func:`msrnoise.spectra.omega_from_hz`) and f = omega/(2 pi)
    (:func:`msrnoise.spectra.frequency_axes`, the one definition of f_hz),
    which equals the stated grid only to within an ulp."""
    from . import spectra
    from .noise import frequency_grid
    grid = frequency_grid(dict(freq, unit='rad/s'))     # the numbers, in freq['unit']
    if freq['unit'] == 'Hz':
        return spectra.frequency_axes(spectra.omega_from_hz(grid))
    return spectra.frequency_axes(grid)


def _noise_unique(items, what: str) -> None:
    seen = set()
    for item in items:
        if item['name'] in seen:
            raise ConfigError(f'duplicate {what} name: {item["name"]}')
        seen.add(item['name'])


def _noise_groups(value, G: int, what: str):
    """A group index in [0, G) or G finite weights not all zero (floats);
    required for G >= 2, index 0 for one group when omitted."""
    if value is None:
        if G > 1:
            raise ConfigError(f'{what}: groups is required for a {G}-group base case '
                              '(a group index, 0 = fast, or one weight per group)')
        return 0
    if isinstance(value, list):
        if len(value) != G:
            raise ConfigError(f'{what}: {len(value)} group weights for a {G}-group base case')
        if not any(v != 0 for v in value):
            raise ConfigError(f'{what}: group weights are all zero')
        return [float(v) for v in value]
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f'{what}: a group index must be an integer, not {value!r}')
    if not 0 <= value < G:
        raise ConfigError(f'{what}: group {value} out of range for a {G}-group base case')
    return value


def _noise_window(item: dict, length: float, what: str) -> None:
    lo, hi = item['x_lo_cm'], item['x_hi_cm']
    if not 0 <= lo < hi <= length:
        raise ConfigError(f'{what}: window [{lo}, {hi}] cm must satisfy 0 <= x_lo < x_hi '
                          f'<= L = {length} cm')


def _noise_matrix(rows, cols_imag, M: int, what: str):
    """A complex (M, M) matrix from real rows and optional imaginary rows."""
    if len(rows) != M or any(len(r) != M for r in rows):
        raise ConfigError(f'{what}: a level matrix must be {M} x {M} (one row and column '
                          'per mode)')
    if cols_imag is not None and (len(cols_imag) != M or any(len(r) != M for r in cols_imag)):
        raise ConfigError(f'{what}: level_imag must have the shape of level ({M} x {M})')
    import numpy as np
    a = np.array(rows, dtype=float)
    return a + 1j*np.array(cols_imag, dtype=float) if cols_imag is not None else a


NOISE_FEEDBACK_DERIVATIVE_KEYS = ('sigma_a_salt_per_cm_K', 'sigma_a_graphite_per_cm_K',
                                  'nu_sigma_f_salt_per_cm_K', 'nu_sigma_f_graphite_per_cm_K')
NOISE_FEEDBACK_THERMAL_DEFAULTS = {'loop_return_fraction_T': 0.0, 'nodes': 1}


NOISE_INLET_KIND = 'inlet_temperature'
# density and void feedback in run_noise
NOISE_PRESSURE_KIND = 'pressure'
NOISE_SHARE_KEYS = ('salt_share_sigma_a', 'salt_share_nu_sigma_f', 'salt_share_D',
                    'salt_share_scatter')
NOISE_VOID_LAW_KEYS = ('mean_void_fraction', 'gas_temperature_K', 'beta_V_per_K')


def _noise_per_group(value, G: int, what: str):
    """A float (every group) or a list of G floats (one per group)."""
    if isinstance(value, list):
        if len(value) != G:
            raise ConfigError(f'{what}: {len(value)} values for a {G}-group base case (a '
                              'scalar for every group or one value per group)')
        return [float(v) for v in value]
    return float(value)


def _noise_shares(item: dict, G: int, what: str) -> dict:
    """The four resolved salt shares of an expansion or void part or a
    pressure mode (salt_share_sigma_a required by the schema; the others
    default 1.0), each a float or one float per group."""
    return {k: _noise_per_group(item.get(k, 1.0), G, f'{what}.{k}') for k in NOISE_SHARE_KEYS}


def noise_share_dict(item: dict) -> dict:
    """The density_void shares mapping (sigma_a, nu_sigma_f, D, scatter) of
    a resolved expansion or void part or pressure mode."""
    return {k[len('salt_share_'):]: item[k] for k in NOISE_SHARE_KEYS}


def noise_void_law(feedback: dict | None):
    """density_void.ideal_gas_void_law of a resolved feedback block's
    void_law, or None without one."""
    if feedback is None or feedback.get('void_law') is None:
        return None
    from . import density_void as dv
    law = feedback['void_law']
    return dv.ideal_gas_void_law(*(law[k] for k in NOISE_VOID_LAW_KEYS))


def _density_stand_in():
    """feedback.DerivativeChannels named 'density' (its form), so a message on a part
    given twice, or beside a mode of the same effect, names it as the YAML does;
    the loader's stand-in only."""
    from . import feedback as fb

    class DensityStandIn(fb.DerivativeChannels):
        form = 'density'
    return DensityStandIn


def noise_channels(ch: dict, law, system=None):
    """The feedback channel object of a resolved ``feedback.channels`` entry
    (one builder for the loader and run_noise):
    production and derivative (salt_effect passed only when given),
    density (feedback.density_channels on the critical system; with system
    None a stand-in DerivativeChannels with the same effects, the loader's
    accounting), expansion (density_void.SaltExpansion), void
    (density_void.VoidChannels with law), set (density_void.ChannelSet of
    its parts in order, no effect given twice). ValueError from the library classes."""
    from . import density_void as dv
    from . import feedback as fb
    form = ch['form']
    effect = {'salt_effect': ch['salt_effect']} if 'salt_effect' in ch else {}
    if form == 'production':
        return fb.ProductionChannels(ch['alpha_salt_per_K'], ch['alpha_graphite_per_K'],
                                     **effect)
    if form == 'derivative':
        return fb.DerivativeChannels(*(ch[k] for k in NOISE_FEEDBACK_DERIVATIVE_KEYS), **effect)
    if form == 'density':
        if system is None:            # stand-in: X > 0 in a material YAML, so the effects agree
            import numpy as np
            bv = ch['beta_V_per_K']
            return _density_stand_in()(
                sigma_a_salt_per_cm_K=-bv*np.asarray(ch['salt_share_sigma_a'], dtype=float),
                nu_sigma_f_salt_per_cm_K=-bv*np.asarray(ch['salt_share_nu_sigma_f'],
                                                        dtype=float))
        return fb.density_channels(ch['beta_V_per_K'],
                                   {'sigma_a': ch['salt_share_sigma_a'],
                                    'nu_sigma_f': ch['salt_share_nu_sigma_f']}, system)
    if form == 'expansion':
        return dv.SaltExpansion(ch['beta_V_per_K'], noise_share_dict(ch))
    if form == 'void':
        return dv.VoidChannels(law, noise_share_dict(ch))
    return dv.ChannelSet(tuple(noise_channels(p, law, system) for p in ch['parts']))


def _noise_channels(ch: dict, G: int, has_law: bool, what: str) -> dict:
    """The resolved ``feedback.channels`` entry (or one part of a set):
    every value a float or one float per group, defaults resolved; a
    salt_effect only when given (absent: the hashes of a case without it
    are unchanged). A void part without feedback.void_law is refused."""
    form = ch['form']
    effect = {'salt_effect': ch['salt_effect']} if 'salt_effect' in ch else {}
    if form == 'production':
        return dict({'form': form, 'alpha_salt_per_K': float(ch['alpha_salt_per_K']),
                     'alpha_graphite_per_K': float(ch['alpha_graphite_per_K'])}, **effect)
    if form == 'derivative':
        out = {'form': form}
        for k in NOISE_FEEDBACK_DERIVATIVE_KEYS:
            out[k] = _noise_per_group(ch.get(k, 0.0), G, f'{what}.{k}')
        return dict(out, **effect)
    if form == 'density':                             # built on the critical system
        out = {'form': form, 'beta_V_per_K': float(ch['beta_V_per_K'])}
        for k, default in (('salt_share_sigma_a', None), ('salt_share_nu_sigma_f', 1.0)):
            out[k] = _noise_per_group(ch.get(k, default), G, f'{what}.{k}')
        return out
    if form == 'expansion':
        return dict({'form': form, 'beta_V_per_K': float(ch['beta_V_per_K'])},
                    **_noise_shares(ch, G, what))
    if form == 'void':
        if not has_law:
            raise ConfigError(f'{what}: a void part needs feedback.void_law (the ideal-gas void '
                              'law: mean_void_fraction, gas_temperature_K, beta_V_per_K)')
        return dict({'form': form}, **_noise_shares(ch, G, what))
    return {'form': form, 'parts': [_noise_channels(p, G, has_law, f'{what}.parts[{i}]')
                                    for i, p in enumerate(ch['parts'])]}


def _noise_accounting(feedback: dict, modes: list) -> None:
    """The accounting rules of density_void.accounting (rules
    A, B, C, D and F there) on the resolved feedback channels
    and modes at load, each refusal a ConfigError. The modes are stand-ins
    that carry what the rules read (name, effect, role, void law): a mode
    with terms is a one-term noise_sim.Mode, attributed when it has an
    effect; the drivers are the library's own objects."""
    from . import density_void as dv
    from . import feedback as fb
    from . import noise_sim as ns
    law = noise_void_law(feedback)
    objs = []
    for m in modes:
        if m.get('kind') == NOISE_INLET_KIND:
            objs.append(fb.inlet_temperature_mode(m['name']))
        elif m.get('kind') == NOISE_PRESSURE_KIND:
            objs.append(dv.PressureMode(m['name'], law, noise_share_dict(m)))
        else:
            stand_in = ns.Mode(m['name'], (ns.Term('absorption'),))
            objs.append(dv.attributed(stand_in, m['effect']) if 'effect' in m else stand_in)
    try:
        dv.accounting(noise_channels(feedback['channels'], law), objs)
    except ValueError as exc:
        raise ConfigError(f'feedback: {exc}') from None


def _noise_feedback(block: dict, G: int, n_cells: int, length: float, flowing: bool) -> dict:
    """The resolved ``feedback`` block of a noise-sim case:
    defaults resolved, every value a float, the
    library's own checks (``feedback.ThermalModel``, the channel classes and
    the node partition of the base case mesh ``mesh.slab_1d(L, n)``) run at
    load, so that each refusal is a ConfigError."""
    from . import feedback as fb
    from .mesh import slab_1d
    th = dict(NOISE_FEEDBACK_THERMAL_DEFAULTS, **block['thermal'])
    if flowing and 'sink_conductance_W_per_K' in th:
        raise ConfigError('feedback.thermal: sink_conductance_W_per_K is for a stagnant base '
                          'case; on a flowing base case the salt flow removes the heat (no sink '
                          'term)')
    if not flowing and 'sink_conductance_W_per_K' not in th:
        raise ConfigError('feedback.thermal: a stagnant base case needs '
                          'sink_conductance_W_per_K > 0 (the sink to a coolant held at its '
                          'steady temperature)')
    nodes = th['nodes']
    if isinstance(nodes, list):
        nodes = [float(v) for v in nodes]
    elif nodes != 'cells':
        nodes = 1                                     # the schema's const 1 (1 or 1.0)
    thermal = {k: float(th[k]) for k in ('power_W', 'salt_heat_capacity_J_per_K',
                                         'graphite_heat_capacity_J_per_K',
                                         'conductance_W_per_K', 'salt_power_fraction',
                                         'loop_return_fraction_T')}
    thermal['sink_conductance_W_per_K'] = (float(th['sink_conductance_W_per_K'])
                                           if 'sink_conductance_W_per_K' in th else None)
    thermal['nodes'] = nodes
    try:
        model = fb.ThermalModel(**dict(thermal, nodes=(tuple(nodes) if isinstance(nodes, list)
                                                       else nodes)))
        fb._partition(slab_1d(length, n_cells), model.nodes)
    except ValueError as exc:
        raise ConfigError(f'feedback.thermal: {exc}') from None
    void_law = None
    if 'void_law' in block:               # absent: not hashed
        void_law = {k: float(block['void_law'][k]) for k in NOISE_VOID_LAW_KEYS}
        try:
            noise_void_law({'void_law': void_law})
        except ValueError as exc:
            raise ConfigError(f'feedback.void_law: {exc}') from None
    channels = _noise_channels(block['channels'], G, void_law is not None, 'feedback.channels')
    # each part checked alone here (density: built on the critical system); the set's
    # rule A is applied with rules B and F in _noise_accounting (one prefix, 'feedback:')
    law = noise_void_law({'void_law': void_law})
    parts = (list(enumerate(channels['parts'])) if channels['form'] == 'set'
             else [(None, channels)])
    for i, part in parts:
        if part['form'] == 'density':
            continue
        try:
            noise_channels(part, law)
        except ValueError as exc:
            where = 'feedback.channels' if i is None else f'feedback.channels.parts[{i}]'
            raise ConfigError(f'{where}: {exc}') from None
    out = {'thermal': thermal, 'channels': channels}
    if void_law is not None:
        out['void_law'] = void_law
    if 'route' in block:                  # absent: the default 'augmented', not hashed
        out['route'] = block['route']
    return out


def load_noise_sim(path: str | Path) -> dict:
    """Load and validate a noise-output simulation case
    (``schemas/noise_sim.schema.json``; ``python -m
    msrnoise.workflows.run_noise``).

    The base case (``base_case``, a run_case case YAML relative to this file)
    is loaded by :func:`load_case` with all its rules. Beyond the schema
    (ConfigError, CLI exit 2): duplicate YAML keys and non-finite numbers;
    frequency min >= max or a non-integer n_points; duplicate mode, detector
    and band-variance names; group indices out of range, weight lists of
    the wrong length or all zero, and ``groups`` omitted on a base case with
    two or more groups (terms and detectors); windows (shapes and detectors)
    outside [0, L] or with x_lo >= x_hi; a point outside [0, L]; an
    advected shape on a stagnant base case; explicit shape values (and
    values_imag) not one per cell, or all zero (values_imag absent or all
    zero too); the terms of one mode in different
    amplitude units; a source level that is a scalar with two or more modes,
    a list of the wrong length, or a matrix of the wrong shape or not
    Hermitian positive semidefinite (``spectra.check_csd``); level_imag
    without a matrix level; explicit source values not one per frequency
    (n_points) or, per frequency, not Hermitian PSD; detector noise naming an
    unknown detector; a band variance with band_hz[0] >= band_hz[1], fewer
    than two grid points, or (below_band refuse) a first grid point below
    the verified band's lower edge (the base case's grid minimum, in Hz).
    An optional ``feedback`` block (``msrnoise.feedback``)
    is refused when: sink_conductance_W_per_K is missing on a stagnant base
    case or given on a flowing one; node edges are not strictly increasing,
    not on a cell face of the base case mesh (within 1e-12 L), or do not
    start at 0 and end at L; a per-group channel value (derivative
    coefficients, density shares) is a list of the wrong length; any check
    of ``feedback.ThermalModel`` or of the channel classes fails (the
    schema already bounds the thermal values and shares). A mode of kind
    inlet_temperature (feedback's inlet-temperature mode, no terms) is
    refused on a stagnant base case and without a feedback block; its
    source_csd entries (the inlet-temperature
    noise source, the density of dT_in in K^2 per frequency unit on the
    diagonal, K x the unit of mode j off it) follow the rules of every
    other mode. ``feedback.route`` (augmented
    or loop) is hashed only when given (absent: augmented).

    An optional ``critical_state`` (own or continuous) names the critical
    state of a flowing base case (``critical_state.own_critical_system``).
    It is refused on a stagnant base case, resolved and hashed only when
    given (absent: continuous); the returned dict's ``critical_state`` is
    then None.

    Density and void feedback: channel forms
    expansion (density_void.SaltExpansion), void (density_void.VoidChannels)
    and set (density_void.ChannelSet of production, derivative, density,
    expansion and void parts), an optional salt_effect on production and
    derivative channels, an optional ``feedback.void_law`` (the ideal-gas
    law), a mode of kind pressure (density_void.PressureMode, no terms) and
    an optional ``effect`` on a mode with terms (density_void.attributed).
    Refused (ConfigError): a void part or a pressure mode without
    feedback.void_law (a pressure mode without a feedback block included);
    an effect key without a feedback block or naming no registry effect;
    an invalid void law; and every refusal of density_void.accounting's
    rules A, B and F on the channels and the modes (stand-ins that carry
    the names, effects, roles and the void law). salt_effect, void_law and
    effect are resolved and hashed only when given; expansion, void and
    pressure shares default to 1.0 (salt_share_sigma_a required).

    Defaults resolved (and hashed): a term's unit (relative for cross
    sections; n/(cm^3 s) for a source), shape (uniform), coefficient
    (1.0) and groups (0 for one group); band-variance below_band (refuse)
    and rule (trapezoid_log_f); detector-noise levels of detectors not
    named (0.0, listed in detector order); verification.max_backward_error
    (the base case's, recorded with its source); with a feedback block,
    loop_return_fraction_T (0.0), nodes (1), sink_conductance_W_per_K (None
    on a flowing base case), the derivative coefficients (0.0) and
    salt_share_nu_sigma_f (1.0). Without a feedback block neither the
    resolved config nor the physics hash has a ``feedback`` key (the
    hashes of a case without the block are unchanged); the returned dict's
    ``feedback`` is then None.

    ``physics_sha256`` hashes the base case's physics_sha256, the frequency
    grid, modes, detectors (names and descriptions excluded), the source
    CSD, the detector-noise levels in detector order and the resolved
    feedback block when given; ``sha256`` (case_sha256) the full resolved
    config, which embeds the base case's resolved config."""
    path = Path(path).resolve()
    case = load_yaml(path)
    validate(case, 'noise_sim')
    base_path = _resolve(path.parent, case['base_case']).resolve()
    base = load_case(base_path)
    material, geometry = base['material']['config'], base['geometry']['config']
    G, n_cells, length = material['groups'], geometry['n_cells'], geometry['length_cm']
    flowing = base.get('flowing') is not None
    if 'critical_state' in case and not flowing:
        raise ConfigError('critical_state: needs a flowing base case (a stagnant system is '
                          'exactly critical on every mesh, so there is no state to choose)')
    freq = case['frequency']
    if isinstance(freq['n_points'], bool) or not isinstance(freq['n_points'], int):
        raise ConfigError(f'frequency n_points must be an integer, not {freq["n_points"]!r}')
    if freq['min'] >= freq['max']:
        raise ConfigError('frequency min must be less than max')
    f_hz, _ = noise_frequency_axes(freq)
    from . import spectra
    from .noise import frequency_grid
    base_grid = frequency_grid(base['noise_case']['config']['frequency'])
    verified_band_rad_s = (float(base_grid[0]), float(base_grid[-1]))
    verified_min_hz = verified_band_rad_s[0]/spectra.TWO_PI

    _noise_unique(case['modes'], 'mode')
    modes = []
    for m in case['modes']:
        if m.get('kind') == NOISE_INLET_KIND:     # feedback's inlet-temperature mode
            what = f'mode {m["name"]}'
            if not flowing:
                raise ConfigError(f'{what}: an inlet-temperature mode needs a flowing base case '
                                  '(a stagnant system has no inlet)')
            if 'feedback' not in case:
                raise ConfigError(f'{what}: an inlet-temperature mode needs a feedback block (the '
                                  'inlet salt temperature acts only through the thermal model '
                                  'and the reactivity channels)')
            modes.append(dict({'name': m['name'], 'kind': NOISE_INLET_KIND},
                              **({'description': m['description']} if 'description' in m
                                 else {})))
            continue
        if m.get('kind') == NOISE_PRESSURE_KIND:
            what = f'mode {m["name"]}'
            if 'feedback' not in case or 'void_law' not in case['feedback']:
                raise ConfigError(f'{what}: a pressure mode needs a feedback block with '
                                  'feedback.void_law (dP/P0 acts through the void law on the '
                                  'salt cross sections; density_void.PressureMode)')
            modes.append(dict({'name': m['name'], 'kind': NOISE_PRESSURE_KIND},
                              **_noise_shares(m, G, what),
                              **({'description': m['description']} if 'description' in m
                                 else {})))
            continue
        if 'effect' in m:                         # rule B of density_void.accounting
            from .density_void import EFFECTS
            what = f'mode {m["name"]}'
            if 'feedback' not in case:
                raise ConfigError(f'{what}: an effect key needs a feedback block (an attributed '
                                  'mode is checked against the feedback channels; '
                                  'noise_sim.kernel does not take it)')
            if m['effect'] not in EFFECTS:
                raise ConfigError(f'{what}: unknown effect {m["effect"]!r}: the registry names '
                                  f'are {", ".join(EFFECTS)}')
        terms = []
        for k, t in enumerate(m['terms']):
            what = f'mode {m["name"]} term {k}'
            shape = dict(t.get('shape', {'kind': 'uniform'}))
            if shape['kind'] == 'window':
                _noise_window(shape, length, what+' shape')
            elif shape['kind'] == 'advected' and not flowing:
                raise ConfigError(f'{what}: an advected shape needs a flowing base case '
                                  '(u > 0); the base case is stagnant')
            elif shape['kind'] == 'explicit':
                if len(shape['values']) != n_cells:
                    raise ConfigError(f'{what}: explicit shape has {len(shape["values"])} '
                                      f'values for {n_cells} cells')
                if 'values_imag' in shape and len(shape['values_imag']) != n_cells:
                    raise ConfigError(f'{what}: explicit shape values_imag has '
                                      f'{len(shape["values_imag"])} values for {n_cells} cells')
                if (all(v == 0.0 for v in shape['values'])
                        and all(v == 0.0 for v in shape.get('values_imag', ()))):
                    raise ConfigError(f'{what}: explicit shape values are all zero (and '
                                      'values_imag absent or all zero): a zero-forcing term')
            terms.append({'kind': t['kind'], 'shape': shape,
                          'groups': _noise_groups(t.get('groups'), G, what),
                          'unit': t.get('unit', NOISE_TERM_DEFAULT_UNIT[t['kind']]),
                          'coefficient': float(t.get('coefficient', 1.0))})
        if len({t['unit'] for t in terms}) != 1:
            raise ConfigError(f'mode {m["name"]}: its terms must share one amplitude unit '
                              f'(one scalar process); units {sorted({t["unit"] for t in terms})}')
        modes.append(dict({'name': m['name'], 'terms': terms},
                          **({'effect': m['effect']} if 'effect' in m else {}),
                          **({'description': m['description']} if 'description' in m else {})))
    M = len(modes)

    _noise_unique(case['detectors'], 'detector')
    detectors = []
    for d in case['detectors']:
        what = f'detector {d["name"]}'
        if d['kind'] == 'window':
            _noise_window(d, length, what)
        if d['kind'] == 'point' and not 0 <= d['x_cm'] <= length:
            raise ConfigError(f'{what}: point x = {d["x_cm"]} cm outside [0, L = {length}]')
        r = {k: d[k] for k in ('name', 'description', 'kind', 'x_lo_cm', 'x_hi_cm', 'x_cm',
                               'normalization') if k in d}
        r['groups'] = _noise_groups(d.get('groups'), G, what)
        if 'electronics' in d:
            r['electronics'] = {k: float(v) for k, v in d['electronics'].items()}
        detectors.append(r)
    names = [d['name'] for d in detectors]

    src = dict(case['source_csd'])
    import numpy as np
    if src['kind'] in ('white', 'lowpass'):
        level = src['level']
        if 'level_imag' in src and not (isinstance(level, list) and level
                                        and isinstance(level[0], list)):
            raise ConfigError('source_csd: level_imag needs a matrix level (correlated modes)')
        if not isinstance(level, list):
            if M != 1:
                raise ConfigError(f'source_csd: a scalar level is for one mode; give one '
                                  f'level per mode ({M}, independent) or a {M} x {M} matrix')
        elif not isinstance(level[0], list):
            if len(level) != M:
                raise ConfigError(f'source_csd: {len(level)} levels for {M} modes')
        else:
            mat = _noise_matrix(level, src.get('level_imag'), M, 'source_csd')
            try:
                spectra.check_csd(mat[None], 'source_csd level matrix')
            except ValueError as exc:
                raise ConfigError(f'source_csd: {exc}') from None
    else:
        vals = src['values']
        if len(vals) != f_hz.size:
            raise ConfigError(f'source_csd: explicit values for {len(vals)} frequencies; the '
                              f'grid has n_points = {f_hz.size}')
        if not isinstance(vals[0], list):
            if M != 1 or 'values_imag' in src:
                raise ConfigError('source_csd: one value per frequency is for one mode (and '
                                  'real); give one modes x modes matrix per frequency')
            arr = np.array(vals, dtype=float)[:, None, None]
        else:
            imag = src.get('values_imag')
            if imag is not None and len(imag) != len(vals):
                raise ConfigError('source_csd: values_imag must have one matrix per frequency')
            arr = np.array([_noise_matrix(v, None if imag is None else imag[k], M,
                                          f'source_csd values[{k}]')
                            for k, v in enumerate(vals)])
        try:
            spectra.check_csd(arr, 'source_csd explicit values')
        except ValueError as exc:
            raise ConfigError(f'source_csd: {exc}') from None

    noise_cfg = None
    if 'detector_noise' in case:
        dn = case['detector_noise']
        unknown = sorted(set(dn['levels']) - set(names))
        if unknown:
            raise ConfigError(f'detector_noise: unknown detector name(s) {unknown} (known: '
                              f'{names})')
        noise_cfg = {'kind': dn['kind'], 'unit': dict(dn['unit']),
                     'levels': {nm: float(dn['levels'].get(nm, 0.0)) for nm in names}}

    bands = []
    _noise_unique(case.get('band_variances', []), 'band variance')
    for b in case.get('band_variances', []):
        b = dict(NOISE_BAND_DEFAULTS, **b)
        lo, hi = b['band_hz']
        if lo >= hi:
            raise ConfigError(f'band variance {b["name"]}: band_hz [{lo}, {hi}] is reversed or '
                              'empty')
        sel = f_hz[(f_hz >= lo) & (f_hz <= hi)]
        if sel.size < 2:
            raise ConfigError(f'band variance {b["name"]}: the band [{lo}, {hi}] Hz holds '
                              f'{sel.size} grid point(s); at least two are needed')
        if b['below_band'] == 'refuse' and sel[0] < verified_min_hz:
            raise ConfigError(f'band variance {b["name"]}: the band from {sel[0]:.6g} Hz '
                              f'reaches below the verified band (from {verified_min_hz:.6g} '
                              'Hz, the base case grid minimum): the critical kernel has a '
                              '1/omega pole; set below_band: flag to integrate and flag')
        bands.append({'name': b['name'], 'band_hz': [float(lo), float(hi)],
                      'below_band': b['below_band'], 'rule': b['rule']})

    if 'verification' in case:
        ver = {'max_backward_error': case['verification']['max_backward_error'],
               'max_backward_error_source': 'noise-sim case'}
    else:
        ver = {'max_backward_error': base['verification']['max_backward_error'],
               'max_backward_error_source': 'base case verification.max_backward_error'}

    feedback = (None if 'feedback' not in case else
                _noise_feedback(case['feedback'], G, n_cells, length, flowing))
    if feedback is not None:                  # rules A, B, C, D, F
        _noise_accounting(feedback, modes)

    resolved = {'name': case['name'],
                'base_case': {'path': case['base_case'], 'name': base['name'],
                              'sha256': base['sha256'],
                              'physics_sha256': base['physics_sha256'],
                              'resolved_config': base['resolved_config']},
                'frequency': dict(freq), 'modes': modes, 'detectors': detectors,
                'source_csd': src, 'detector_noise': noise_cfg, 'band_variances': bands,
                'output_convention': dict(case['output_convention']),
                'verification': ver, 'outputs': case['outputs']}
    if 'description' in case:
        resolved['description'] = case['description']
    physics = {'base_case_physics_sha256': base['physics_sha256'], 'frequency': dict(freq),
               'modes': [(dict({'terms': m['terms']},
                               **({'effect': m['effect']} if 'effect' in m else {}))
                          if 'terms' in m else _strip(m, ('name', 'description')))
                         for m in modes],
               'detectors': [_strip(d, ('name', 'description')) for d in detectors],
               'source_csd': src,
               'detector_noise': (None if noise_cfg is None else
                                  {'kind': noise_cfg['kind'], 'unit': noise_cfg['unit'],
                                   'levels': [noise_cfg['levels'][nm] for nm in names]})}
    if feedback is not None:                  # absent: hashes as before the block existed
        resolved['feedback'] = feedback
        physics['feedback'] = feedback
    if 'critical_state' in case:              # absent: the default 'continuous', not hashed
        resolved['critical_state'] = physics['critical_state'] = case['critical_state']
    return {'name': case['name'], 'source_path': str(path), 'outputs': case['outputs'],
            'base_case': base, 'base_case_path': str(base_path),
            'groups': G, 'n_cells': n_cells, 'length_cm': length,
            'system_kind': 'flowing' if flowing else 'stagnant',
            'frequency': dict(freq), 'modes': modes, 'detectors': detectors,
            'source_csd': src, 'detector_noise': noise_cfg, 'band_variances': bands,
            'output_convention': dict(case['output_convention']), 'verification': ver,
            'feedback': feedback, 'critical_state': case.get('critical_state'),
            'verified_band_rad_s': verified_band_rad_s,
            'resolved_config': resolved, 'physics_sha256': config_hash(physics),
            'sha256': config_hash(resolved)}

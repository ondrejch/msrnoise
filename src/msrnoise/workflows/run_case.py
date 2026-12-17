from __future__ import annotations
import argparse
import hashlib
import importlib.metadata
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from .. import __version__, analytical, config, detector, flowing, mesh as mesh_mod, noise, reference


def run(case_path: str | Path) -> dict:
    case = config.load_case(case_path)
    if case.get('flowing') is not None:
        return _run_flowing(case)
    material, geometry = case['material']['config'], case['geometry']['config']
    medium, precursors = material['medium'], material['precursors']
    m = mesh_mod.slab_1d(geometry['length_cm'], geometry['n_cells'])
    phi0 = reference.static_flux(m, medium)
    sweep = noise.solve_noise_sweep(m, medium, precursors, case['noise_case']['config'], phi0)
    phi0_det = detector.project_static(case['detector']['config'], phi0, m)
    g_num = detector.project(case['detector']['config'], sweep['transfer_phi'], m)
    g_exact = analytical.g_uniform_1g(sweep['omega'], phi0_det, medium['v'], medium['nu_sigma_f'], precursors)
    rel_err = abs(g_num-g_exact)/abs(g_exact)
    phase_error = abs(np.angle(g_num/g_exact))
    return dict(case=case, mesh=m, phi0=phi0, phi0_det=phi0_det,
                g_num=g_num, g_exact=g_exact, relative_error=rel_err,
                phase_error_rad=phase_error, max_rel_err=float(rel_err.max()), **sweep)


def _run_flowing(case: dict) -> dict:
    """Flowing-fuel case: FV sweep vs the independent matrix-exponential
    reference (the advected-precursor exact solution for uniform media).
    The material is driven to criticality by the reference's sigma_a scan;
    the critical value is reported in the manifest. The geometry's bc
    (reflecting or zero_flux, both faces) goes to the FV solve and block
    and to both references."""
    material, geometry = case['material']['config'], case['geometry']['config']
    flow = case['flowing']['config']
    medium, precursors = material['medium'], material['precursors']
    length, n_cells = geometry['length_cm'], geometry['n_cells']
    # both faces; passed only when not reflecting (the reflecting calls are
    # the ones before zero_flux existed, argument for argument)
    faces = {} if geometry['bc'] == 'reflecting' else dict(left=geometry['bc'],
                                                           right=geometry['bc'])
    loop_time_s, r_frac = flow['loop_time_s'], flow['return_fraction']
    if case['noise_case']['config']['perturbation'].get('type', 'sigma_a_modulation') \
            != 'sigma_a_modulation':
        raise ValueError('only sigma_a_modulation is implemented')
    amplitude = case['noise_case']['config']['perturbation']['delta_sigma_a']
    m = mesh_mod.slab_1d(length, n_cells)
    static = flowing.static_reference_cell_averages(medium, precursors, length,
                                                    loop_time_s, r_frac, m, **faces)
    med = dict(medium, sigma_a=static['sigma_a'])
    # The steady expm state is real up to roundoff; drop the imaginary part
    # explicitly instead of warning-casting. phi0: (n,) for 1-G, (G, n) for
    # multi-group.
    phi0 = np.real(np.asarray(static['phi0']))
    G = phi0.shape[0] if phi0.ndim == 2 else 1
    n = m.n_cells
    omega = noise.frequency_grid(case['noise_case']['config']['frequency'])
    # transfer_phi: (omega, n) for 1-G, (omega, G, n) for multi-G
    response = np.empty((omega.size, G, n), dtype=complex)
    g_exact = np.empty(omega.size, dtype=complex)
    g_exact_by_group = np.empty((omega.size, G), dtype=complex)
    backward_error = np.empty(omega.size)
    b = np.zeros(n*(G+len(precursors)), dtype=complex)
    # Absorption forcing lives on the perturbed (fast) group only -- the same
    # perturbed-group pattern harmonic_reference_cell_averages gates against
    # and the case YAML declares. A uniform source over all groups makes the
    # gate compare mismatched operators.
    if G > 1:
        source = np.zeros((G, n), dtype=complex)
        source[0] = np.asarray(-phi0[0], dtype=complex)
    else:
        source = np.asarray(-phi0, dtype=complex)
    b[:n*G] = source.ravel()
    for k, w in enumerate(omega):
        x = flowing.solve_coupled(m, med, precursors, w, loop_time_s, r_frac,
                                  source_n=source, **faces)
        groups = [np.asarray(g_, dtype=complex) for g_ in x[0]] if G > 1 \
            else [np.asarray(x[0], dtype=complex)]
        response[k] = np.array(groups)
        full_x = np.concatenate(groups
                                +[np.asarray(c, dtype=complex) for c in x[1]])
        full_a = flowing.coupled_block(m, med, precursors, w, loop_time_s, r_frac,
                                       **faces)
        denominator = abs(full_a)@abs(full_x)+abs(b)
        residual = abs(full_a@full_x-b)
        backward_error[k] = np.max(np.divide(residual, denominator,
            out=np.zeros_like(residual), where=denominator > 0))
        # The static scan root and its resolved bracket: the harmonic
        # determinacy check then solves at the multiple-shooting root, as on
        # the default path (the scan root's offset counts in its estimate).
        ref = np.asarray(flowing.harmonic_reference_cell_averages(
            medium, precursors, m, w, loop_time_s, r_frac, 1.0,
            sigma_a=static['sigma_a'], root_bracket=static['root_bracket'],
            **faces))
        # Fast-group (perturbed-group) detector response: the case transfer
        # function; harmonic_reference returns a bare (n,) array for 1-G.
        g_exact[k] = detector.project(case['detector']['config'],
                                      ref if ref.ndim == 1 else ref[0], m)
        g_exact_by_group[k, 0] = g_exact[k]
        for g in range(1, G):
            g_exact_by_group[k, g] = detector.project(case['detector']['config'],
                                                      ref[g], m)
    if not np.all(np.isfinite(response)) or not np.all(np.isfinite(backward_error)):
        raise FloatingPointError('non-finite noise solve')
    # Fast-group detector transfer is THE transfer function of the case
    # (g_num, g_exact, relative_error, phase_error_rad); every group's
    # detector transfer is compared too (*_by_group, (omega, G)).
    g_num = detector.project(case['detector']['config'], response[:, 0], m)
    rel_err = abs(g_num-g_exact)/abs(g_exact)
    phase_error = abs(np.angle(g_num/g_exact))
    g_num_by_group = np.empty((omega.size, G), dtype=complex)
    g_num_by_group[:, 0] = g_num
    for g in range(1, G):
        g_num_by_group[:, g] = detector.project(case['detector']['config'],
                                                response[:, g], m)
    rel_by_group = abs(g_num_by_group-g_exact_by_group)/abs(g_exact_by_group)
    phase_by_group = abs(np.angle(g_num_by_group/g_exact_by_group))
    # The gate covers EVERY group (review.g1 M8): the maximum over groups of
    # the per-frequency relative error |G_num,g - G_expm,g|/|G_expm,g| (abs
    # denominators). Measured on t1_flowing_slab_2g (the 0.3.0 medium,
    # f628aa5): fast 5.631e-3, thermal 5.631e-3 (the same with max|G_expm,g|
    # over omega as the denominator), both below the case rtol 2e-2. A phi_g
    # vs J_{g-1} extraction error in group g >= 1 now fails the case.
    delta_phi = amplitude*response
    phi0_det = detector.project(case['detector']['config'], phi0, m)
    return dict(case=case, mesh=m, phi0=phi0,
                phi0_det=float(np.real(phi0_det).ravel()[0]) if G == 1
                else [float(v) for v in np.real(phi0_det)],
                critical_sigma_a=(float(static['sigma_a']) if G == 1
                                  else [float(v) for v in static['sigma_a']]),
                g_num=g_num, g_exact=g_exact, relative_error=rel_err,
                phase_error_rad=phase_error,
                max_rel_err=float(rel_by_group.max()),
                max_phase_error_rad=float(phase_by_group.max()),
                g_num_by_group=g_num_by_group, g_exact_by_group=g_exact_by_group,
                relative_error_by_group=rel_by_group,
                phase_error_rad_by_group=phase_by_group,
                omega=omega, delta_phi=delta_phi, transfer_phi=response,
                delta_sigma_a=amplitude, backward_error=backward_error,
                max_relative_flux_amplitude=float(
                    np.max(abs(delta_phi/(phi0[None] if G == 1 else phi0)))))


def gate_passed(result: dict) -> bool:
    v = result['case']['verification']
    return bool(np.isfinite(result['max_rel_err'])
                and result['max_rel_err'] <= v['rtol']
                and np.all(np.isfinite(result['backward_error']))
                and np.max(result['backward_error']) <= v['max_backward_error'])


def _source_hash() -> str:
    root = Path(__file__).resolve().parents[1]
    h = hashlib.sha256()
    for p in sorted(root.rglob('*')):
        if p.is_file() and p.suffix in ('.py', '.json'):
            h.update(p.relative_to(root).as_posix().encode()+b'\0'+p.read_bytes()+b'\0')
    return h.hexdigest()


def write_outputs(result: dict, output_dir: str | Path | None = None) -> Path:
    case = result['case']
    # Deliberately preserve existing CWD-relative output convention; recorded below.
    out_dir = Path(output_dir or case['outputs']['dir']).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    # Reserve this directory for one run. This avoids silent overwrites and races.
    manifest_path = out_dir/'manifest.json'
    lock_path = out_dir/'.writing'
    with lock_path.open('x'):
        pass
    try:
        names = ('transfer_function.npz', 'resolved_config.json', 'manifest.json')
        if any((out_dir/name).exists() for name in names):
            raise FileExistsError(f'{out_dir}: output exists; choose a fresh --output-dir')
        config_path = out_dir/'resolved_config.json'
        config_path.write_text(json.dumps(case['resolved_config'], indent=2, sort_keys=True, allow_nan=False)+'\n')
        npz_path = out_dir/'transfer_function.npz'
        np.savez(npz_path, **{key: result[key] for key in (
            'omega', 'delta_phi', 'transfer_phi', 'g_num', 'g_exact', 'phi0',
            'relative_error', 'phase_error_rad', 'backward_error',
            'g_num_by_group', 'g_exact_by_group', 'relative_error_by_group',
            'phase_error_rad_by_group') if key in result},
            cell_centers_cm=result['mesh'].cell_centers,
            cell_widths_cm=result['mesh'].cell_widths,
            case_sha256=np.array(case['sha256']),
            physics_sha256=np.array(case['physics_sha256']),
            source_sha256=np.array(_source_hash()))
        versions = {}
        for name in ('numpy', 'scipy', 'PyYAML', 'jsonschema', 'referencing'):
            versions[name] = importlib.metadata.version(name)
        manifest = dict(
            artifact_schema_version=2, case_name=case['name'], case_sha256=case['sha256'],
            physics_sha256=case['physics_sha256'], source_sha256=_source_hash(),
            case_type='flowing' if case.get('flowing') is not None else 'stagnant',
            msrnoise_version=__version__, python_version=platform.python_version(),
            dependency_versions=versions, platform=platform.platform(),
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
            frequency_unit='rad/s', harmonic_convention='exp(+i*omega*t)',
            normalization='integral(nu_sigma_f*phi*dx)=1; unit transverse area; not watts',
            detector='ideal volume average; no ex-core shielding or electronics',
            output_path_convention='relative to invocation CWD unless --output-dir supplied',
            max_rel_err=result['max_rel_err'],
            max_phase_error_rad=result.get('max_phase_error_rad',
                                           float(max(result['phase_error_rad']))),
            max_backward_error=float(max(result['backward_error'])),
            max_relative_flux_amplitude=result['max_relative_flux_amplitude'],
            linear_response_exceeds_one_percent=result['max_relative_flux_amplitude'] > .01,
            verification=case['verification'], verification_passed=gate_passed(result),
            n_omega=int(result['omega'].size), artifact=npz_path.name,
            artifacts_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in (npz_path, config_path)})
        if case.get('flowing') is not None:
            manifest['flowing'] = dict(
                case['flowing']['config'],
                critical_sigma_a=result['critical_sigma_a'],
                max_rel_err_by_group=[float(v) for v in
                                      result['relative_error_by_group'].max(axis=0)],
                max_phase_error_rad_by_group=[float(v) for v in
                                              result['phase_error_rad_by_group'].max(axis=0)],
                gate=('every group: max_rel_err is the maximum over groups of '
                      '|G_num,g - G_expm,g|/|G_expm,g| over omega; g_num, '
                      'g_exact, relative_error and phase_error_rad in the npz '
                      'are the fast (perturbed) group, *_by_group every group'))
        temporary = out_dir/'manifest.json.tmp'
        temporary.write_text(json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False)+'\n')
        temporary.replace(manifest_path)  # Manifest is the completion marker.
    finally:
        lock_path.unlink(missing_ok=True)
    return manifest_path


def _print_summary(result: dict, manifest: Path) -> None:
    """The stdout summary of a run whose outputs are written."""
    print(f"case: {result['case']['name']}\nmax relative error: {result['max_rel_err']:.3e}")
    print(f"max relative flux amplitude: {result['max_relative_flux_amplitude']:.3e}\nmanifest: {manifest}")
    if result['max_relative_flux_amplitude'] > .01:
        print('Amplitude exceeds 1%: derivative verification alone does not establish finite-event accuracy.')


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog='msrnoise.run_case',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=('Case workflow: the noise transfer function of a configs/cases/ case and\n'
                     'its verification gate (FV against the analytical or expm reference).\n'
                     '\n'
                     'exit codes:\n'
                     '  0 pass\n'
                     '  1 verification failure: the gate failed; all outputs written\n'
                     '    (verification_passed: false)\n'
                     '  2 invalid execution: invalid input (ConfigError) or any other error,\n'
                     '    an unexpected exception type included; no manifest written'))
    parser.add_argument('case_yaml')
    parser.add_argument('--output-dir', help='fresh output directory (existing artifacts are never overwritten)')
    args = parser.parse_args(argv)
    try:
        result = run(args.case_yaml)
        manifest = write_outputs(result, args.output_dir)
        code = 0 if gate_passed(result) else 1
    except (config.ConfigError, ValueError, ArithmeticError, OSError, RuntimeError) as exc:
        print(f'case failed: {exc}', file=sys.stderr)
        return 2
    except Exception as exc:              # noqa: BLE001 - exit 1 is reserved for gate failures
        print(f'case failed: {type(exc).__name__}: {exc}', file=sys.stderr)
        return 2
    try:                                  # the outputs are written: the code stays the gate's
        _print_summary(result, manifest)
    except Exception as exc:              # noqa: BLE001
        sys.stderr.write(f'case summary failed: {type(exc).__name__}: {exc}\n')
    return code


if __name__ == '__main__':
    sys.exit(main())

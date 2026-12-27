"""Two-group diffusion model of the TRIGA core, for scripts/tfm_paper_numbers.py.

The cross sections come from the reaction rates of five OpenMC runs (group ``diffusion-cross-sections`` of
configs/tfm/rerun.yaml) on 80 slices of 2 cm. The diffusion coefficient is that of the axial current of each slice, and the
radial leakage is a removal. The response of the diffusion model is compared with that of the transient fission matrices,
first as it is, and then with the delayed fractions and the generation time of the matrices.

Reading a statepoint needs the Python package of OpenMC. This file has no command of its own.
"""
import dataclasses

import numpy as np

from msrnoise import surrogate

EDGES = (0.0, 0.058, 0.14, 0.28, 0.625, 4.0, 5.53e3, 8.21e5, 2.0e7)     # groups of the tallies [eV]
COARSE = ((4, 5, 6, 7), (0, 1, 2, 3))                                   # tally groups of the fast and the thermal group
Z_LOW, Z_STEP = -80.0, 2.0                                              # slices of the tallies [cm]
LAYERS = tuple((-40.0 + 6 * i, -34.0 + 6 * i) for i in range(3, 10))    # layers of mesh R1 inside the fuel [cm]
CELLS = 8                                                               # cells of the diffusion model in a slice
RATES = ('flux', 'total', 'absorption', '(n,2n)', '(n,3n)', '(n,4n)', 'nu-fission', 'inverse-velocity')
TALLIES = {                                      # name here: (id, scores); see reactors/tfm_inputs/tallies/triga_diffusion.xml
    'rates': (49, RATES), 'scatter': (29, ('nu-scatter',)), 'p1': (17, ('nu-scatter', 'scatter')),
    'born': (35, ('prompt-nu-fission',)), 'spectrum': (36, ('prompt-nu-fission',)), 'fission': (117, ('flux', 'nu-fission')),
    'core_born': (105, ('prompt-nu-fission',)), 'core_spectrum': (106, ('prompt-nu-fission',)),
    'delayed': (118, ('delayed-nu-fission',)), 'delayed_born': (110, ('delayed-nu-fission',)),
    'delayed_spectrum': (111, ('delayed-nu-fission',)), 'decay': (114, ('delayed-nu-fission', 'decay-rate')),
    'moments': (12924, ('flux', 'total')), 'axial_order_1': (12925, ('nu-scatter',)), 'radial': (12926, ('current',))}
FLUX_ERROR = 0.02                                # a slice without fission is kept up to this relative error of its fluxes
WEAK_CURRENT, CURRENT_ERROR = 0.05, 0.05         # slices whose current is too small or too uncertain for its coefficient


def read_rates(path):
    """The tallies of one run as {name: array}, each with one axis per filter; the standard deviation of the flux too."""
    try:
        import openmc
    except ImportError as exc:
        raise ValueError('the cross sections need the Python package of OpenMC') from exc
    out = {}
    with openmc.StatePoint(path, autolink=False) as sp:
        for name, (number, scores) in TALLIES.items():
            tally = sp.tallies.get(number)
            if tally is None or tuple(tally.scores) != scores:
                raise ValueError(f'{path}: tally {number} does not hold {", ".join(scores)}')
            shape = [f.num_bins for f in tally.filters]
            for score, x in zip(scores, np.moveaxis(tally.mean[:, 0, :], 1, 0)):
                out[name if len(scores) == 1 else f'{name}.{score}'] = x.reshape(shape)
            if name == 'rates':
                out['flux_sd'] = tally.std_dev[:, 0, 0].reshape(shape)
    return out


def coarse(x, axis=-1):
    """Sums over the tally groups of each of the two groups, fast group first."""
    return np.stack([np.take(x, g, axis=axis).sum(axis=axis) for g in COARSE], axis=axis)


def ratio(a, b):
    """a / b, and 0 where b is 0."""
    return np.divide(a, b, out=np.zeros(np.broadcast(a, b).shape), where=np.broadcast_to(b, np.broadcast(a, b).shape) != 0)


def constants(r):
    """The group constants of one run, by slice."""
    fine = {s: r['rates.' + s] for s in RATES}
    rate = {s: coarse(x) for s, x in fine.items()}
    flux = rate['flux']
    # diffusion coefficient of the flux-weighted transport cross section, for slices where the current cannot give it
    transport = ratio(fine['total'], fine['flux']) - ratio(r['p1.nu-scatter'][:, :, 1], fine['flux'])
    weighted = ratio(coarse(ratio(1.0, 3 * transport) * fine['flux']), flux)
    core = ratio(coarse(r['core_spectrum'][0]), r['core_born'].sum())
    born = r['born'].reshape(-1, 1)
    spectrum = np.where(born == 0, core, ratio(coarse(r['spectrum']), born))
    lost = rate['absorption'] - rate['(n,2n)'] - 2 * rate['(n,3n)'] - 3 * rate['(n,4n)']
    moved = coarse(coarse(r['scatter'][..., 0], 1), 2)                                          # slice, from, to
    delayed = coarse(r['delayed'][0])                                                           # family, group
    return {'flux': flux, 'flux_sd': np.sqrt(coarse(r['flux_sd'] ** 2)), 'fission_production': fine['nu-fission'].sum(axis=1),
            'sigma_t': ratio(rate['total'], flux), 'sigma_a': ratio(lost, flux), 'nu_sigma_f': ratio(rate['nu-fission'], flux),
            'v': ratio(flux, rate['inverse-velocity']), 'D': weighted, 'chi_prompt': spectrum,
            'scatter': np.swapaxes(ratio(moved, flux[:, :, None]), 1, 2),
            'beta': delayed / coarse(r['fission.nu-fission'][0]),
            'chi_delayed': coarse(r['delayed_spectrum'][0]) / r['delayed_born'][0].reshape(-1, 1),
            'lambda_': r['decay.decay-rate'].reshape(-1) / r['decay.delayed-nu-fission'].reshape(-1)}


def currents(r):
    """Moments of one run by slice and group: axial current, its total and scattering rates, radial leakage, and flux."""
    return np.array([coarse(r['moments.flux'][:, :, 2]), coarse(r['moments.total'][:, :, 2]),
                     coarse(r['axial_order_1'][:, :, :, 2].sum(axis=1)), coarse(r['radial'][0]), coarse(r['rates.flux'])])


def kept_slices(sets):
    """The slices with fission, and those next to them as long as both fluxes are known well enough."""
    n = len(sets)
    flux = np.mean([s['flux'] for s in sets], axis=0)
    error = np.sqrt(np.sum([s['flux_sd'] ** 2 for s in sets], axis=0)) / n
    good = np.all((flux > 0) & (error <= FLUX_ERROR * flux), axis=1)
    fissile = np.flatnonzero(np.mean([s['fission_production'] for s in sets], axis=0) > 0)
    low, high = fissile[0], fissile[-1]
    while low > 0 and good[low - 1]:
        low -= 1
    while high < len(good) - 1 and good[high + 1]:
        high += 1
    return np.arange(low, high + 1)


def coefficients(rates, kept=None):
    """The coefficients of the diffusion model from some runs, by name: mean group constants, and the diffusion coefficient
    and the radial leakage from the summed moments. ``kept``: the slices; by default those of kept_slices."""
    sets = [constants(r) for r in rates]
    kept = kept_slices(sets) if kept is None else kept
    by_slice = ('flux', 'fission_production', 'sigma_t', 'sigma_a', 'nu_sigma_f', 'v', 'D', 'chi_prompt', 'scatter')
    data = {k: np.mean([s[k][kept] if k in by_slice else s[k] for s in sets], axis=0) for k in sets[0] if k != 'flux_sd'}
    moments = np.array([currents(r)[:, kept] for r in rates])

    def coefficient(m):
        with np.errstate(divide='ignore', invalid='ignore'):
            return m[0] / (3 * (m[1] - m[2]))
    total = moments.sum(axis=0)
    axial, each = coefficient(total), np.array([coefficient(m) for m in moments])
    error = each.std(axis=0, ddof=1) / np.sqrt(len(each))
    current = np.abs(total[0])
    use = np.isfinite(axial) & (axial > 0) & (current >= WEAK_CURRENT * current.max(axis=0)) & (error <= CURRENT_ERROR * axial)
    return {**data, 'D': np.where(use, axial, data['D']), 'transverse_leakage': total[3] / total[4], 'kept': kept}


def model(data):
    """The diffusion model with these coefficients."""
    data = {k: np.asarray(x) for k, x in data.items()}
    kept = data.pop('kept')
    slices, families = len(kept), len(data['lambda_'])
    unknown = '0' * 64                           # the set stays in memory, so it names no files
    names = {k: unknown if k in surrogate.PROVENANCE_SHA256_KEYS else 'not recorded' for k in surrogate.PROVENANCE_KEYS}
    return surrogate.SurrogateSet(
        **data, beta_region=np.broadcast_to(data['beta'], (slices, families, 2)),
        lambda_region=np.broadcast_to(data['lambda_'], (slices, families)), chi_fallback=np.zeros(slices, dtype=bool),
        group_edges_ev=np.array([EDGES[-1], EDGES[4], EDGES[0]]), group_structure='CASMO-2', layout='z',
        z_edges_cm=Z_LOW + Z_STEP * np.arange(kept[0], kept[-1] + 2),
        provenance={**names, 'statepoint_sha256': [unknown], 'seeds': [0]})


def parameters(s, state):
    """Effective delayed fractions by family and generation time [s] of a diffusion model, weighted by its adjoint flux."""
    cells = s.cell_arrays(CELLS, state.problem['u'])
    dx, made = state.mesh.cell_widths, state.nu_sigma_f_critical() * state.phi0
    prompt = cells['chi_prompt'] * ((1 - s.beta.sum(axis=0))[:, None] * made).sum(axis=0)
    late = (state.psi0_C * (s.beta @ made) * dx).sum(axis=1)
    norm = (state.psi0 * prompt * dx).sum() + late.sum()
    return late / norm, float((state.psi0 * state.phi0 / cells['v'] * dx).sum() / norm)


def response(s, state, omega):
    """Relative response of the production in the core, and in each layer, to a relative change of nu in the same place:
    (frequency, place), the core last. The production that the change makes at once is the added 1."""
    places = [*LAYERS, surrogate.slab_window(s)]
    k = surrogate.noise_kernel(s, state, [surrogate.fission_mode(p) for p in places],
                               [surrogate.fission_rate_detector(p) for p in places], omega)
    return np.diagonal(k.K / np.asarray(k.R0)[None, :, None], axis1=1, axis2=2) + 1


def compare(s, omega, matrices, beta, time):
    """The numbers of the paper from the model ``s`` and the matrices: their response (frequency, place), their delayed
    fractions by family, and their generation time."""
    state = surrogate.static_state(s, CELLS)
    own_beta, own_time = parameters(s, state)
    plain = np.abs(response(s, state, omega)) / np.abs(matrices)
    s = dataclasses.replace(s, beta=s.beta * (beta / own_beta)[:, None])
    s = dataclasses.replace(s, v=s.v * parameters(s, surrogate.static_state(s, CELLS))[1] / time)
    matched = np.abs(response(s, surrogate.static_state(s, CELLS), omega)) / np.abs(matrices)
    core, low = matched[:, -1], omega <= 10 ** 2.5 * (1 + 1e-12)
    return {'low': 100 * (plain[0, -1] - 1), 'high': 100 * (1 - plain[omega >= 1000 * (1 - 1e-12), -1].min()),
            'beta': own_beta.sum(), 'generation_time': 1e6 * own_time, 'target.beta': beta.sum(),
            'target.generation_time': 1e6 * time,
            'matched': 100 * np.abs(core[low] - 1).max(), 'layers.lowest': matched[0, :-1].min(),
            'layers.highest': matched[0, :-1].max(), 'matched.smallest': core[~low].min(),
            'matched.smallest.frequency': omega[~low][np.argmin(core[~low])]}

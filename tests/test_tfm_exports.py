"""From the tables of a run to a kernel: export, reader, check command, and case workflow.

The state points are made up from the exact fission matrices of a two-group
slab of 12 cells (``dense_slab.fission_matrices``), in four batches whose mean
is exact, and exported with ``tools/tfm_openmc.py``. The matrices are not
symmetric and births of each type have their own importance, so an exchange of
axes, types, or families changes the results. Everything a case computes is
compared with a dense solve of the same exact tables.
"""
import json
import runpy
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

import dense_slab as ds
import test_tfm_openmc_export as made
import test_tfm_openmc_reader as reader
from msrnoise import tfm
from msrnoise.tfm import TFMDataError, compare, readers
from msrnoise.workflows import run_tfm

pytestmark = pytest.mark.usefixtures('forms')
forms = reader.forms                                  # the word that marks a file of reference parameters

N, LENGTH = 12, 60.0
HALF = np.arange(N)//2                                # cell of the coarse mesh of each cell
W = np.geomspace(0.1, 1000.0, 5)
LONGER = np.array([1.02, 0.99, 0.97, 1.03])               # times of the runs of a set of fixed-source runs
EDGES = np.concatenate([[0.0], np.geomspace(2e-6, 0.03, 60)])


def lump(a, axes=(-2, -1)):
    """Sum pairs of cells along the given axes."""
    for ax in axes:
        a = np.add.reduceat(a, np.arange(0, N, 2), axis=ax)
    return a


def hand_state(M, x):
    """k, importance, beta of each family, and Lambda of a joint table M
    (moment, i, h, dest, born), by a dense eigenvalue solve."""
    types, n = x.shape
    G = M/x[:, None, :]
    val, left = np.linalg.eig(G[0].transpose(0, 2, 1, 3).reshape(types*n, types*n).T)
    k = val.real.max()
    psi = np.abs(left[:, np.argmax(val.real)].real)
    psi = (psi/(psi@x.ravel())).reshape(types, n)
    share = np.einsum('id,ihdb->i', psi, M[0])/k
    T = M[1].sum(axis=1)/M[0].sum(axis=1)
    Lambda = np.einsum('id,ihdb,idb->', psi, M[0], T)/k
    return SimpleNamespace(M=M, x=x, k=k, psi=psi, beta=share[1:], Lambda=Lambda)


@pytest.fixture(scope='module')
def slab():
    d = ds.two_groups(0.0)
    m = ds.fission_matrices(d, N, LENGTH)
    M = np.einsum('mihdb,hb->mihdb', m['G'], m['x'])
    fine, coarse = hand_state(M, m['x']), hand_state(lump(M), lump(m['x'], (-1,)))
    assert fine.k == pytest.approx(m['k'], rel=1e-12) and coarse.k == pytest.approx(m['k'], rel=1e-12)
    return SimpleNamespace(d=d, fine=fine, coarse=coarse, births=m['x'])


def on_meshes(run, tables, salt):
    """The two meshes of a run and the tables on them, the fine one in the
    order of its bins: boxes of 12 and 6 bins, or cylinders with fuel salt."""
    fine = made.samples_of(*tables)
    if salt:
        run.cylinder(1, made.FINE).cylinder(2, made.COARSE)
        return fine, made.samples_of(*made.coarser(*tables, made.FINE_TO_COARSE))
    run.box(1, 3, 2, 1).box(2, 2, 3, 2)
    return made.samples_of(*made.coarser(*tables, list(HALF))), fine


def salt_volumes(root):
    path = root/'volumes.npz'
    root.mkdir(exist_ok=True)
    if not path.is_file():
        made.volumes_file(path, C2_salt_volume_cm3=0.25*made.FINE_VOLUME, C2_salt_eq_volume_cm3=0.25*made.FINE_VOLUME)
    return ['--volumes', path, *reader.build(root)]


def export(root, slab, seed, noise=0.0, salt=False):
    """One run on both meshes. ``noise`` varies every element of the table by
    its own factor, the same for the three moments of the time."""
    batch = 1+np.array([1, -1, 1, -1])*0.01*seed
    M = slab.fine.M*(1+noise*np.random.default_rng(seed).standard_normal(slab.fine.M.shape[1:]))
    tables = np.einsum('a,mhdb->ahmdb', batch, M[:, 0]), np.einsum('a,mfhdb->ahmdbf', batch, M[:, 1:])
    run = made.Run(root/f'run{seed}', seed=seed)
    first, second = on_meshes(run, tables, salt)
    wanted = made.MAIN | made.BORN | ({} if salt else made.BORN_MOMENTS)
    made.add_all(run, 1, wanted, first, 1)
    made.add_all(run, 31, wanted, second, 2)
    fine = first if salt else second
    run.tally(70, '', {'nu-fission': fine('nu-fission', '')})
    axes, made_by_family = fine('delayed-nu-fission', 'f')
    run.tally(80, 'f', {'delayed-nu-fission': (axes, made_by_family),
                        'decay-rate': ('f', made_by_family*slab.d.lam)})
    # importance by the exact adjoint: numerators and denominator of 7.4
    e, one = slab.fine, np.ones(made.BATCHES)
    run.tally(81, '', {'ifp-time-numerator': ('', 3*e.Lambda*one), 'ifp-denominator': ('', 3*one),
                       'ifp-beta-numerator': ('', 3*e.beta.sum()*one)})
    run.tally(82, 'f', {'ifp-beta-numerator': ('f', 3*np.outer(one, e.beta))})
    run.change.append(lambda f: f.create_group('k_combined').__setattr__('value', np.array([e.k, 1e-3])))
    reader.inputs(run)
    if salt:
        return reader.export(run, 'msre', run.folder/'export', *salt_volumes(root))
    return reader.export(run, 'triga', run.folder/'export', *reader.build(root))


MORE = 1.1                               # production of a delayed birth in the runs for its columns


def column_export(root, slab, seed):
    """A run with a source of delayed neutrons, equally strong in every bin."""
    M, batch = slab.fine.M[:, :, 1:].sum(axis=2), 1+np.array([1, -1, 1, -1])*0.001*seed
    per_birth = MORE*M/slab.births[1:].sum(axis=0)/N
    tables = np.einsum('a,mdb->amdb', batch, per_birth[:, 0])[:, None], \
        np.einsum('a,mfdb->amdbf', batch, per_birth[:, 1:])[:, None]
    run = made.Run(root/f'columns{seed}', 'fixed source', seed=seed)
    fine, coarse = on_meshes(run, tables, True)
    run.root_attrs['secondary_birth_inheritance'] = np.int8(1)
    made.add_all(run, 1, made.COLUMN | made.MAIN, fine, 1)
    made.add_all(run, 31, made.COLUMN, coarse, 2)
    run.tally(70, '', {'nu-fission': fine('nu-fission', '')})
    lost = 1.25*fine('nu-fission', 'mdb')[1]
    run.tally(71, 'bd', {'absorption': ('db', lost[:, 0])}, mesh=1)
    run.tally(72, 'mbd', {'absorption': ('mdb', lost)}, mesh=1)
    reader.inputs(run, rings=[made.ring_xml(b % 3, b//3, 1.0/N) for b in range(N)])
    return reader.export(run, 'msre', run.folder/'export', *salt_volumes(root))


def time_export(root, slab, seed, slower=1.0):
    """A run with a fixed source, the births of the slab, with the exact
    production in each interval of the time since birth; every time is
    longer by the factor ``slower``."""
    d, x = ds.replace(slab.d, v=slab.d.v/slower), slab.births
    A = ds.fv_matrix(ds.replace(d, nsf=0*d.nsf, u=0.0), np.full(N, LENGTH/N), 0.0,
                     faces=('reflecting', 'zero_flux'))[:2*N, :2*N].real
    V = np.repeat(d.v, N)
    births = sum(np.kron(c[:, None], np.diag(x[h])) for h, c in
                 enumerate(np.vstack([d.chi_p, d.chi_d])))
    left = np.kron(d.nsf[None], np.eye(N))
    steady = np.linalg.solve(A, births)
    later = [ds.expm(-V[:, None]*A*t)@(V[:, None]*births) for t in EDGES]
    later = [np.linalg.solve(V[:, None]*A, y) for y in later]
    bins = np.stack([left@(a-b) for a, b in zip(later, later[1:])], axis=-1)
    slow = np.linalg.solve(A, steady/V[:, None])
    second = 2*np.linalg.solve(A, slow/V[:, None])
    powers = np.array([bins.sum(axis=-1), left@slow, left@second])
    assert np.allclose(powers[0], left@steady, rtol=1e-6)            # nothing is left after the last edge
    bins, powers = lump(bins, (0, 1)), lump(powers)
    run = made.Run(root/f'time{seed}', 'fixed source', seed=seed).box(1, 3, 2, 1)
    one = np.ones(made.BATCHES)
    edges, whole = [0.0, 1.0], powers.sum(axis=(1, 2))
    run.tally(1, 'bdj', {'nu-fission': ('dbj', np.einsum('a,dbj->adbj', one, bins))}, mesh=1, edges=list(EDGES))
    run.tally(2, 'bdm', {'nu-fission': ('mdb', np.einsum('a,mdb->amdb', one, powers))}, mesh=1)
    run.tally(3, 'j', {'nu-fission': ('j', np.outer(one, whole[:1]))}, edges=edges)
    run.tally(4, 'm', {'nu-fission': ('m', np.outer(one, whole))})
    run.tally(5, 'jm', {'nu-fission': ('mj', np.einsum('a,m->am', one, whole)[..., None])}, edges=edges)
    reader.inputs(run, b'sites')
    return reader.export(run, 'triga', run.folder/'export', '--mesh', 'A', *reader.build(root))


@pytest.fixture(scope='module')
def runs(tmp_path_factory, slab):
    root = tmp_path_factory.mktemp('runs')
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(sys.modules, 'h5py', reader.H5PY)
        return SimpleNamespace(exact=[export(root, slab, s) for s in (1, 2, 3)],
                               noisy=[export(root, slab, s, 0.02) for s in (4, 5, 6, 7)],
                               time=[time_export(root, slab, 11), *(time_export(root, slab, 12+i, f) for i, f in
                                                                     enumerate(LONGER))],
                               salt=[export(root/'salt', slab, s, salt=True) for s in (1, 2)],
                               columns=[column_export(root/'salt', slab, s) for s in (21, 22)])


def case(folder, replicas, mesh='A', change=None, **operator):
    path = reader.case_file(folder, mesh, replicas, dict(dict(grouping='family', kernel_policy='two_moment'),
                                                         **operator))
    if change:
        body = yaml.safe_load(path.read_text())
        change(body)
        path.write_text(yaml.safe_dump(body, sort_keys=False))
    return path


def run(path, *more):
    out = path.parent/'out'
    code = run_tfm.main([str(path), *more, '--output-dir', str(out)])
    return code, out


def results(out):
    return json.loads((out/'manifest.json').read_text()), reader.kernel_arrays(out)


def response(e, lam, w, resolved=False):
    """Births and production for a scaled yield and for a source of prompt births."""
    types, n = e.x.shape
    s = 1j*w
    K = ds.generation_matrix(e.M, e.x, e.k, lam, s, resolved)
    x = e.x.ravel()
    steady = (e.M[0].sum(axis=(1, 3))/e.k)                                     # by type and cell
    q = np.stack([(ds.decay_factors(lam, s)[:, None]*steady).ravel(),
                  np.concatenate([e.x[0]/e.x[0].sum(), np.zeros((types-1)*n)])], axis=1)
    z = np.linalg.solve(np.eye(types*n)-K, q)
    flight = K.reshape(types, n, types*n)/ds.decay_factors(lam, s)[:, None, None]
    made_now = flight.sum(axis=(0, 1))@z + [steady.sum(), 0]
    assert ds.relative_difference(steady.ravel(), x) < 1e-12
    return np.array([z.sum(axis=0), made_now])


# ------------------------------------------------------------------- reading

def test_arrays_keep_their_axes(runs, slab):
    data = tfm.open_artifact(runs.exact[0])
    for mesh, e in (('A', slab.coarse), ('R1', slab.fine)):
        M = e.M
        assert ds.relative_difference(data.load('nu_fission_mom', mesh), M.sum(axis=(1, 2))) < 1e-14
        assert ds.relative_difference(data.load('prompt_nu_fission_mom', mesh), M[:, 0].sum(axis=1)) < 1e-14
        got = data.load('delayed_nu_fission_mom', mesh)
        assert ds.relative_difference(got, M[:, 1:].sum(axis=2).transpose(0, 2, 3, 1)) < 1e-14
        got = data.load('bt_nu_fission_mom', mesh)                       # birth type first
        assert ds.relative_difference(got, M.sum(axis=1).transpose(1, 0, 2, 3)) < 1e-14
        # neither transposed matrices nor exchanged types would pass
        assert ds.relative_difference(got.swapaxes(-1, -2), got) > 0.05
        assert ds.relative_difference(got[::-1], got) > 0.1
        assert data.dims('nu_fission_mom', mesh) == ('moment', 'dest', 'born')
        assert [a.name for a in data.axes('nu_fission_mom', mesh)] == ['moment', 'dest', 'born']
    assert data.load('decay_constant', None, 'value') == pytest.approx(slab.d.lam, rel=1e-13)
    std = data.load('nu_fission_mom', 'A', 'std')
    assert std == pytest.approx(slab.coarse.M.sum(axis=(1, 2))*0.01/np.sqrt(3), rel=1e-9)
    about = data.describe()
    assert about['producer']['phase'] == 'openmc-tfm' and data.seed == 1
    assert data.has('nu_fission_mom', 'A') and not data.has('nu_fission_mom', 'Z')
    for name, mesh in (('nu_fission_mom', 'Z'), ('no_such_array', 'A')):
        with pytest.raises(KeyError):
            data.load(name, mesh)


def test_parameters_from_the_iterated_fission_probability(runs, slab):
    got = compare.pk_parameters_ifp(tfm.open_artifact(runs.exact[1]))
    assert got.beta_f == pytest.approx(slab.fine.beta, rel=1e-12)
    assert got.Lambda == pytest.approx(slab.fine.Lambda, rel=1e-12)
    assert got.lam == pytest.approx(slab.d.lam, rel=1e-12)


def test_changed_arrays_are_refused(runs, tmp_path):
    """A change that no renewed hash covers, a wrong shape, an unknown
    producer, a missing array, and a negative production."""
    good = runs.exact[0]

    def scale(manifest, arrays):
        arrays['nu_fission_mom_mean'] = arrays['nu_fission_mom_mean']*(1+1e-12)
    path = reader.changed(good, tmp_path/'a', scale, renew=False)
    with pytest.raises(TFMDataError, match='sha256'):
        tfm.open_artifact(path)
    with pytest.raises(TFMDataError):
        tfm.open_artifact(good, pin='0'*64)

    def cut(manifest, arrays):
        arrays['nu_fission_mom_mean'] = arrays['nu_fission_mom_mean'][:, :-1]

    def drop(manifest, arrays):
        del arrays['nu_fission_mom_mean']

    def negative(manifest, arrays):
        arrays['nu_fission_mom_mean'] = -arrays['nu_fission_mom_mean']

    def stranger(manifest, arrays):
        manifest['producer'] = 'some-other-tool'
    for i, edit in enumerate((cut, drop, negative, stranger)):
        with pytest.raises(TFMDataError):
            tfm.open_artifact(reader.changed(good, tmp_path/f'b{i}', edit))
    # a file that changes after it was opened
    copy = reader.changed(good, tmp_path/'c', lambda manifest, arrays: None)
    data = tfm.open_artifact(copy)
    with next(copy.glob('*.npz')).open('ab') as f:
        f.write(b' ')
    with pytest.raises(TFMDataError):
        data.load('nu_fission_mom', 'A')


# ----------------------------------------------------------------- the workflow

@pytest.mark.parametrize('mesh, resolved', [('A', False), ('A', True), ('R1', False)])
def test_case_reproduces_the_dense_solve(runs, slab, tmp_path, mesh, resolved):
    e = slab.coarse if mesh == 'A' else slab.fine
    more = dict(born_kernels='resolved') if resolved else {}
    code, out = run(case(tmp_path, runs.exact, mesh, **more))
    assert code == 0
    manifest, arrays = results(out)
    want = np.array([response(e, slab.d.lam, w, resolved) for w in W])
    assert arrays['omega'] == pytest.approx(W, rel=1e-14)
    # 1e-9: the solution grows as 1/omega near zero, so the rounding of K counts about 1e4 times
    for K in arrays['K']:
        assert ds.relative_difference(K, want) < 1e-9
    values = manifest['reporting']['statistics']['scalars']
    for name, number in (('k', e.k), ('beta_op', e.beta.sum()), ('Lambda_c_op_s', e.Lambda),
                         ('beta_op_family_1', e.beta[0]), ('beta_op_family_2', e.beta[1]),
                         ('residue_s', e.Lambda+np.sum(e.beta/slab.d.lam))):
        if resolved and name in ('Lambda_c_op_s', 'residue_s'):
            continue                                           # the mean time then depends on the birth type
        assert values[name]['pooled'] == pytest.approx(number, rel=1e-9), name
        assert values[name]['replicas']['values'] == pytest.approx([number]*3, rel=1e-9), name


def analysis(folder, runs, e):
    """The parameters of the exact table in the form that a case takes as its reference."""
    rows = dict(beta_by_family=e.beta.tolist(), beta=e.beta.sum(), lambda_s=e.Lambda/e.k, k=e.k,
                k_over_sum_production_minus_1=e.k/e.M[0].sum()-1)
    body = dict(kind='analysis', phase=readers.IDENTITY_ANALYSIS_PHASE, replicas=[
        dict(export_manifest_sha256=reader.hash_of((p/'manifest.json').read_bytes()),
             resolved={'A': {'family': rows}}) for p in runs])
    path = folder/'analysis.json'
    path.write_text(json.dumps(body))
    return dict(path=str(path), sha256=reader.hash_of(path.read_bytes()))


def everything(reference):
    """A case with regions, a second time distribution, point kinetics, and a second mesh."""
    def change(c):
        c['regions'] = [dict(id='left', bins=[0, 1, 2]), dict(id='right', bin_range=[3, 6])]
        c['modes'] += [dict(id='nu_left', kind='production_scaling', region='left'),
                       dict(id='nu_right', kind='production_scaling', region='right')]
        c['detectors'] += [dict(id='low', kind='production', region='left')]
        c['variants'] = [dict(id='one_time', kernel_policy='exponential')]
        c['verification']['identity'] = dict(
            analysis=reference, parameters_rtol=1e-9, k_rtol=1e-10, k_over_sum_M_atol=1e-10,
            lambda_conventions=dict(rtol=1e-8, eigen_variant='one_time'),
            pk=dict(modes=['nu', 'src'], detectors=['births', 'production'], omega_max=1.0, rtol=0.2),
            additivity=dict(partitions=[dict(total='nu', parts=['nu_left', 'nu_right'])], rtol=1e-11))
        c['reporting'].update(
            pk=dict(modes=['nu', 'src'], detectors=['births', 'production'],
                    regional_modes=['nu_left', 'nu_right']),
            systematics=[dict(id='time', variants=['one_time'])],
            cross_mesh=dict(id='fine', mesh='R1', modes=['nu', 'src'], detectors=['births', 'production']),
            claim_rule=dict(gain_max=0.05, phase_max_rad=0.05), spatial=dict(modes=['nu']), static_products=True)
    return change


def test_case_checks_parameters_against_the_exact_ones(runs, slab, tmp_path):
    e, lam = slab.coarse, slab.d.lam
    reference = analysis(tmp_path, runs.exact, e)
    code, out = run(case(tmp_path/'one', runs.exact, change=everything(reference)))
    manifest, arrays = results(out)
    assert code == 0
    # regional modes add up, and the detector of the left half sees the left mode more
    K = arrays['K']
    assert ds.relative_difference(K[..., 2]+K[..., 3], K[..., 0]) < 1e-11
    assert np.all(abs(K[:, -1, 2, 2]) > abs(K[:, -1, 2, 3]))
    # the same case refuses a reference that differs by 1e-6
    wrong = SimpleNamespace(**{**vars(e), 'Lambda': e.Lambda*(1+1e-6)})
    code, _ = run(case(tmp_path/'two', runs.exact, change=everything(analysis(tmp_path, runs.exact, wrong))))
    assert code == 1


def births_by_exact_times(slab, w, longer=1.0):
    """Births for a scaled yield, with the exact transform of the time to
    fission of each pair of cells and types, lumped to the coarse mesh; every
    time longer by the given factor."""
    e, lam, size, s = slab.coarse, slab.d.lam, 3*N//2, 1j*w
    transfer = ds.fission_matrices(slab.d, N, LENGTH)['transfer'](s*longer)
    per_birth = lump(np.einsum('ihdb,hb->ihdb', transfer, slab.births))/e.x[:, None]/e.k
    decay = ds.decay_factors(lam, s)[:, None]
    K = (decay[..., None, None]*per_birth).transpose(0, 2, 1, 3).reshape(size, size)
    return np.linalg.solve(np.eye(size)-K, (decay*e.x).ravel()).sum()


def test_time_bins_reproduce_the_exact_response(runs, slab, tmp_path):
    """The production in 60 time bins, corrected to the exact mean time.

    One distribution for all birth types; the reference is the exact response
    of the slab with each cell of the coarse mesh lumped after the time
    transform, so only the shape inside a bin and the birth types are missing:
    less than 1e-3 at 1000 rad/s."""
    sha = reader.hash_of(next(runs.time[0].glob('*.npz')).read_bytes())

    def change(c):
        c['source']['fixed_source'] = dict(id='time', path=str(runs.time[0]), sha256=sha, mesh='A')
        c['verification']['identity'] = dict(
            analysis=analysis(tmp_path, runs.exact[:2], slab.coarse), parameters_rtol=1e-9, k_rtol=1e-10,
            k_over_sum_M_atol=1e-10, kernel_check=dict(bands=[dict(omega_max=10.0, rtol=1e-4)]))
    code, out = run(case(tmp_path/'case', runs.exact[:2], change=change,
                         kernel_policy='binned_moment>two_moment'))
    _, arrays = results(out)
    assert code == 0
    want = [births_by_exact_times(slab, w) for w in W]
    err = abs(arrays['K'][0, :, 0, 0]/np.array(want)-1)
    assert err[0] < 1e-5 and err.max() < 1e-3


def test_error_from_a_set_of_fixed_source_runs(runs, slab, tmp_path):
    """Four fixed-source runs whose times differ by known factors. The kernel
    depends on them through the time distribution only, so its error is the
    derivative by the factor times the standard error of the factors, up to
    terms of second order."""
    def change(which, **term):
        def edit(c):
            c['source']['fixed_source'] = dict(id='set', mesh='A', replicas=reader.pinned(which, 'time'), **term)
        return edit
    arrays = {}
    for name in ('spread', 'jackknife'):
        edit = change(runs.time[1:], kernel_term=name)
        code, out = run(case(tmp_path/name, runs.exact[:2], change=edit, kernel_policy='binned_moment>two_moment'))
        manifest, arrays[name] = results(out)
        assert code == 0
    slope = (births_by_exact_times(slab, W[-1], 1.01)-births_by_exact_times(slab, W[-1], 0.99))/0.02
    want = abs(slope)*LONGER.std(ddof=1)/2
    for name in ('spread', 'jackknife'):
        got = arrays[name]['stats_band_se_ker'][:, 0, 0]
        assert got[-1] == pytest.approx(want, rel=0.02), name
        assert got[0] < 1e-4*abs(arrays[name]['K'][0, 0, 0, 0])                    # no effect at low frequency


def pooled_types(M_prompt, M_delayed, decay, s):
    """K(s) with one delayed birth type, and the production without decay.

    ``M_*`` (moment, i, dest, born) per birth of either type, ``decay[i]`` the
    matrix that turns precursors into births."""
    P, D = (np.array([m[0, i]*ds.time_transform(*m[:, i], s) for i in range(3)]) for m in (M_prompt, M_delayed))
    K = np.block([[P[0], D[0]], [sum(decay[i]@P[i] for i in (1, 2)), sum(decay[i]@D[i] for i in (1, 2))]])
    return K, np.hstack([P.sum(axis=0), D.sum(axis=0)]).sum(axis=0), P, D


@pytest.mark.parametrize('moving', [False, True])
def test_fuel_salt(runs, slab, tmp_path, moving):
    """At rest with the columns of delayed births from runs of their own, which
    hold 1.1 times the production; and in plug flow through the 12 bins with a loop."""
    M, lam, rng = slab.fine.M, slab.d.lam, range(3)
    x = np.array([slab.births[0], slab.births[1:].sum(axis=0)])
    shape = M.sum(axis=2)                              # one time distribution for both birth types
    per = [M[0, :, 0]/x[0], M[0, :, 1:].sum(axis=1)/x[1]]
    G_prompt = np.array([per[0]*shape[n]/shape[0] for n in rng])
    if moving:
        t, loop, back = np.linspace(0.2, 0.75, N), 3.0, 0.75
        network = dict(kind='explicit', loop=dict(time_s=loop, return_fraction=back),
                       regions=[dict(id='up', kind='plug', bin_range=[0, N], times_s=t.tolist())],
                       connections=[{'from': 'up', 'to': 'loop', 'fraction': 1.0},
                                    {'from': 'loop', 'to': 'up', 'fraction': 1.0}])
        more = dict(flow=dict(network=network))
        G_delayed = np.array([per[1]*shape[n]/shape[0] for n in rng])
    else:
        more = dict(delayed_columns=dict(id='columns', replicas=reader.pinned(runs.columns, 'columns')))
        G_delayed = MORE*M[:, :, 1:].sum(axis=2)/x[1]

    def decay(s):
        if moving:
            return [None, *(ds.plug_emission(t, y, s, loop, back) for y in lam)]
        return [None, *(y/(y+s)*np.eye(N) for y in lam)]
    code, out = run(case(tmp_path, runs.salt, 'C2', grouping='pooled', **more))
    assert code == 0
    _, arrays = results(out)
    K0 = pooled_types(G_prompt, G_delayed, decay(0.0), 0.0)[0].real
    val, right = np.linalg.eig(K0)
    top = np.argmax(val.real)
    k, x0 = val[top].real, abs(right[:, top].real)
    x0 = x0/x0.sum()
    assert arrays['k'] == pytest.approx([k]*2, rel=1e-10)
    for iw, w in enumerate(W):
        s = 1j*w
        K, column, P, D = pooled_types(G_prompt, G_delayed, decay(s), s)
        steady = [(prompt@x0[:N]+late@x0[N:])/k for prompt, late in zip(G_prompt[0], G_delayed[0])]
        q = np.stack([np.concatenate([steady[0], sum(decay(s)[i]@steady[i] for i in (1, 2))]),
                      np.concatenate([x0[:N]/x0[:N].sum(), np.zeros(N)])], axis=1)
        z = np.linalg.solve(np.eye(2*N)-K/k, q)
        want = np.array([z.sum(axis=0), column@z/k+[np.sum(steady), 0]])
        assert ds.relative_difference(arrays['K'][0, iw], want) < 1e-9, w


def test_chunks_merge_to_the_same_bits(runs, tmp_path):
    whole = case(tmp_path, runs.noisy, change=lambda c: c.update(variants=[dict(id='one_time',
                                                                              kernel_policy='exponential')]))
    code, out = run(whole)
    assert code == 0
    parts = []
    for i in range(2):
        parts.append(str(tmp_path/f'part{i}'))
        assert run_tfm.main([str(whole), '--chunk', f'{i}/2', '--output-dir', parts[-1]]) == 0
    merged = tmp_path/'merged'
    assert run_tfm.main([str(whole), '--merge', *parts[::-1], '--output-dir', str(merged)]) == 0
    a, b = reader.kernel_arrays(out), reader.kernel_arrays(merged)
    assert a.keys() == b.keys() and all(a[k].tobytes() == b[k].tobytes() for k in a)
    assert np.ptp(abs(a['K']), axis=0).min() > 0                               # four different runs
    for i, wrong in enumerate((parts[:1], [parts[0], parts[0]], [parts[0], str(out)])):
        assert run_tfm.main([str(whole), '--merge', *wrong, '--output-dir', str(tmp_path/f'no{i}')]) == 2
        assert not (tmp_path/f'no{i}'/'manifest.json').exists()


def test_case_with_a_damaged_export_does_not_run(runs, tmp_path):
    bad = reader.changed(runs.exact[2], tmp_path/'bad', lambda m, a: a['nu_fission_mom_mean'].__imul__(2), renew=False)
    code, out = run(case(tmp_path/'case', [*runs.exact[:2], bad]))
    assert code == 2 and not (out/'manifest.json').exists()


# -------------------------------------------------------------- the check command

def test_check_command(runs, tmp_path, monkeypatch, capsys):
    """``python -m msrnoise.tfm``, run in this process."""
    def check(out, *arguments):
        monkeypatch.setattr(sys, 'argv', ['check', *map(str, arguments), '--output-dir', str(out)])
        with pytest.raises(SystemExit) as end:
            runpy.run_module('msrnoise.tfm', run_name='__main__')
        return end.value.code
    assert check(tmp_path/'good', *runs.exact, '--replica-set') == 0
    record = json.loads((tmp_path/'good'/'check_record.json').read_text())
    assert len(record['artifacts']) == 3 and not record['refused']
    assert check(tmp_path/'bound', *runs.exact, '--replica-set', '--fixed-source', runs.time[0]) == 0
    assert check(tmp_path/'good', runs.exact[0]) == 2                          # the directory is taken
    assert check(tmp_path/'twice', runs.exact[0], runs.exact[0], '--replica-set') == 2
    bad = reader.changed(runs.exact[2], tmp_path/'bad', lambda m, a: a['nu_fission_mom_mean'].__imul__(2), renew=False)
    assert check(tmp_path/'damaged', bad) == 2

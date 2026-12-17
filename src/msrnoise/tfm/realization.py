"""State-space realization of the TFM response (TFM-C P2b).

Exponential and balanced-means H2 kernels are phase-type: a kernel
``F(s) = sum_j p_j/(1 + s T_j)`` is the output of first-order flight states
``y_j' = -y_j/T_j + n_b`` driven by the births n_b of its column, with output
``sum_j (p_j/T_j) y_j``. The TFM response therefore has a finite realization

    x' = A x + B u,   y = C x + D u,   K(s) = C (sI - A)^-1 B + D,

an independent second algorithm for ``K[omega, detector, mode]``: it never
evaluates ``F(s)``, ``H_f(s)`` or ``I - K(s)``.

States x (in this order):

* production flight states, one per (production-type entry e of G_i,
  phase j): ``y' = -y/T_j + n_{col(e)}``;
* precursor states ``c_{f,r}``, one per delayed family f and receiving state
  r of type f: ``c' = -lambda_f c + (1/k) sum_{e of type f, row r} G_e
  sum_j (p_j/T_j) y_{e,j}`` (with ``delayed_kernel='instantaneous'`` the
  delayed production enters directly: ``+ (1/k) G_e n_{col(e)}``);
* absorption flight states (absorption detectors only), one per (absorption
  entry, phase), driven by the births of their column;
* observer flight states of the delayed types (only for a production
  detector with ``delayed_production='fission'``, the default, under
  ``delayed_kernel='instantaneous'``): the delayed production at the
  fission instant, which the kinetics does not use. The opt-in
  ``'kinetics'`` production detector reads the instantaneous delayed
  production directly instead.

The births are algebraic, ``n = C_n x + Q_n u``: the prompt production of
the type-0 flight states, the delayed emission ``lambda_f c_{f,r}`` and the
modes' births inputs (real, or fictitious for closure B). Eliminating n
gives ``A = A0 + B0 C_n`` and ``B = B0 Q_n + Q_c`` (``Q_c``: the modes'
precursor inputs, e.g. the nu mode's extra delayed production). Outputs:
births ``R_b (n - fictitious)``, production (flight-state outputs plus the
instantaneous part) and absorption (absorption flight states), with the
modes' direct terms in D. Detector electronics are applied as a factor
``E(omega)`` at evaluation (the delay is not rational); they are not part
of (A, B, C, D).

Refused (TFMDataError): kernels that are not phase-type (gamma, pure delay,
binned, exact), a prompt type with the instantaneous kernel (an algebraic
loop), and modes without a finite input structure (``kernel_scaled``).

Pure numpy/scipy; no OpenMC, h5py or ``tools/`` imports.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import kernels as kn
from .detectors import DETECTOR_KINDS, Detector
from .frequency import CONVENTION, _replace_column, check_omega
from .layout import TFMDataError
from .modes import SourceMode, bin_mask

DENSE_MAX = 1500            # dense LU of (sI - A) up to this many states, sparse splu above
REFINE_STEPS = 1
DEFLATE_ERR = 1e-14         # deflate where the plain-LU error estimate delta/omega exceeds this
EPS = float(np.finfo(float).eps)


def _phases(kernel):
    """Phase-type parameters per element of a kernel: p (n, 2), T (n, 2),
    nph (n,) and inst (n,) (instantaneous: no flight state). TFMDataError
    for elements that are not phase-type."""
    n = kernel.n
    p = np.zeros((n, 2))
    t = np.ones((n, 2))
    nph = np.zeros(n, dtype=np.int64)
    inst = np.zeros(n, dtype=bool)
    if isinstance(kernel, kn.Composite):
        for k, pos in kernel.parts:
            sub = _phases(k)
            p[pos], t[pos], nph[pos], inst[pos] = sub['p'], sub['T'], sub['nph'], sub['inst']
        return {'p': p, 'T': t, 'nph': nph, 'inst': inst}
    if isinstance(kernel, kn.Instantaneous):
        inst[:] = True
        return {'p': p, 'T': t, 'nph': nph, 'inst': inst}
    if isinstance(kernel, kn.Exponential):
        p[:, 0], t[:, 0], nph[:] = 1.0, kernel.T, 1
        return {'p': p, 'T': t, 'nph': nph, 'inst': inst}
    if isinstance(kernel, kn.TwoMoment):
        bad = kernel.branch != kn.H2
        if bad.any():
            names = sorted({kn.BRANCHES[int(b)] for b in kernel.branch[bad]})
            raise TFMDataError(f'state-space realization: {int(bad.sum())} {kernel.form} '
                               f'elements on the {names} branch are not phase-type (only '
                               'exponential and H2 kernels are)')
        h = kernel._h
        p[h, 0], p[h, 1] = kernel.p1, kernel.p2
        t[h, 0], t[h, 1] = kernel.T1, kernel.T2
        nph[h] = 2
        return {'p': p, 'T': t, 'nph': nph, 'inst': inst}
    raise TFMDataError(f'state-space realization: the {kernel.form} kernel is not phase-type '
                       '(only exponential and H2 kernels are)')


@dataclass
class Realization:
    """``K(s) = C (sI - A)^-1 B + D`` (A sparse csr; B, C, D dense) for the
    given modes (columns) and detectors (rows); ``electronics`` holds, per
    detector, the detector whose electronics factor is applied at evaluation
    (None without electronics).

    Under critical normalization A is singular along the steady state:
    ``x_null`` (the realization's steady state at unit birth rate, built from
    the operator's x0) and ``psi_null`` (its importance, from psi) satisfy
    ``A x_null = 0`` and ``psi_null^T A = 0`` to rounding, with
    ``psi_null^T x_null`` = the low-frequency residue. A plain LU of
    ``sI - A`` errs there by about ``delta/omega``, ``delta = (|psi_null^T A
    x_null| + eps psi_null^T |A| x_null) / psi_null^T x_null`` (1e-10 at
    1e-4 rad/s on 3-bin systems). Where that estimate exceeds DEFLATE_ERR the
    evaluation writes ``X = W + alpha x_null`` (``W_p = 0``, ``p = argmax
    x_null``) and replaces column p of ``sI - A`` by ``s x_null / x_null[p]``,
    i.e. it solves with A made exactly singular along x_null (the dropped
    term is the rounding-level ``A x_null``)."""
    A: object
    B: np.ndarray
    C: np.ndarray
    D: np.ndarray
    modes: list
    detectors: list
    blocks: dict
    units: dict
    electronics: list
    info: dict = field(default_factory=dict)
    x_null: np.ndarray | None = None
    psi_null: np.ndarray | None = None

    @property
    def n_x(self) -> int:
        return int(self.A.shape[0])

    def null_defect(self) -> float:
        """delta [1/s]: the eigenvalue error of the singular direction (class
        docstring); 0 without null vectors."""
        if self.x_null is None:
            return 0.0
        c = self.A.tocoo()
        xl = self.x_null.astype(np.longdouble)
        ax = np.zeros(self.n_x, dtype=np.longdouble)
        np.add.at(ax, c.row, c.data.astype(np.longdouble) * xl[c.col])
        num = float(abs(self.psi_null.astype(np.longdouble) @ ax))
        num += EPS * float(self.psi_null @ (abs(self.A) @ np.abs(self.x_null)))
        return num / float(self.psi_null @ self.x_null)

    def _matrix(self, s, p=None):
        """sI - A (dense up to DENSE_MAX states, else sparse csc), with column
        p replaced by s x_null / x_null[p] when p is given."""
        from scipy import sparse
        m = (s * sparse.identity(self.n_x, format='csr', dtype=complex) - self.A).tocsc()
        col = None if p is None else s * self.x_null / self.x_null[p]
        if self.n_x <= DENSE_MAX:
            md = m.toarray()
            if p is not None:
                md[:, p] = col
            return md
        if p is not None:
            m = _replace_column(m, p, col.astype(complex))
        return m

    @staticmethod
    def _solve(m, b):
        if isinstance(m, np.ndarray):
            import scipy.linalg
            lu = scipy.linalg.lu_factor(m)
            fn = (lambda r: scipy.linalg.lu_solve(lu, r))
        else:
            from scipy.sparse.linalg import splu
            f = splu(m.tocsc())
            fn = (lambda r: f.solve(np.asarray(r, dtype=complex)))
        x = fn(b)
        for _ in range(REFINE_STEPS):
            x = x + fn(b - m @ x)
        return x

    def evaluate(self, omega, deflate=None) -> dict:
        """``{'K': K[omega, detector, mode], 'deflated': bool per omega,
        'plain_error_estimate': delta/omega}``. deflate: None = automatic
        (where delta/omega > DEFLATE_ERR; critical normalization only),
        True / False = at every omega / never."""
        w = check_omega(omega)
        nd, nm = self.C.shape[0], self.B.shape[1]
        out = np.empty((w.size, nd, nm), dtype=complex)
        delta = self.null_defect()
        est = delta / w
        if deflate is None:
            defl = (est > DEFLATE_ERR) if self.x_null is not None else np.zeros(w.size, bool)
        else:
            if deflate and self.x_null is None:
                raise ValueError('deflation needs the null vectors (critical normalization)')
            defl = np.full(w.size, bool(deflate))
        p = int(np.argmax(np.abs(self.x_null))) if self.x_null is not None else None
        bmat = self.B.astype(complex)
        for i, om in enumerate(w):
            s = 1j * float(om)
            if defl[i]:
                u = self._solve(self._matrix(s, p), bmat)
                alpha = u[p] / self.x_null[p]
                u[p] = 0.0
                x = u + self.x_null[:, None] * alpha[None, :]
            else:
                x = self._solve(self._matrix(s), bmat)
            k = self.C @ x + self.D
            for di, e in enumerate(self.electronics):
                if e is not None:
                    k[di] *= e.electronics_factor(s)
            out[i] = k
        return {'K': out, 'omega': w, 'deflated': defl, 'plain_error_estimate': est,
                'null_defect_per_s': delta}

    def frequency_response(self, omega, deflate=None) -> np.ndarray:
        """``K[omega, detector, mode]`` from the realization (omega > 0,
        rad/s), electronics applied (:meth:`evaluate`)."""
        return self.evaluate(omega, deflate)['K']

    def poles(self) -> np.ndarray:
        """Eigenvalues of A (dense; refused above DENSE_MAX states)."""
        if self.n_x > DENSE_MAX:
            raise ValueError(f'poles: {self.n_x} states > DENSE_MAX = {DENSE_MAX}')
        return np.linalg.eigvals(self.A.toarray())

    def record(self) -> dict:
        return {'n_x': self.n_x, 'blocks': dict(self.blocks), 'modes': list(self.modes),
                'detectors': list(self.detectors), 'units': self.units,
                'convention': CONVENTION,
                'definition': 'K(s) = C (sI - A)^-1 B + D; electronics applied at evaluation',
                'null_defect_per_s': self.null_defect(),
                'residue_s': (float(self.psi_null @ self.x_null)
                              if self.x_null is not None else None),
                **self.info}


def realize(op, modes=None, detectors=None) -> Realization:
    """The state-space realization of ``op`` for the given modes and
    detectors (defaults as :func:`msrnoise.tfm.frequency.solve`). Needs
    phase-type kernels (exponential, H2) for every production entry and, for
    absorption detectors, every absorption entry (module docstring).
    Refused (TFMDataError) on an operator built with a flow network (a
    stagnant one included): the realization carries one precursor state per
    family and receiving state with the stagnant H_f, not the emission
    operator E_f(s). Refused (TFMDataError) also for a detector whose kind
    is not in :data:`~msrnoise.tfm.detectors.DETECTOR_KINDS` (births,
    production, absorption), e.g. a manufactured ``FluxDetector``: the
    realization has no output for it; use tfm.solve."""
    if getattr(op, 'flow', None) is not None:
        raise TFMDataError('realize is not defined on a flowing operator: the state-space '
                           'realization carries one precursor state per family and receiving '
                           'state with the stagnant H_f(s), not the emission operator E_f(s) '
                           '(TFM_NORMALIZATION_ORIENTATION 13.7); build the operator with '
                           'flow=None, or use tfm.solve')
    from scipy import sparse
    modes = list(modes) if modes is not None else [SourceMode()]
    detectors = list(detectors) if detectors is not None else \
        [Detector('births'), Detector('production')]
    if not modes or not detectors:
        raise ValueError('need at least one mode and one detector')
    for d in detectors:
        kind = getattr(d, 'kind', None)
        if kind not in DETECTOR_KINDS:
            raise TFMDataError(f'realize: detector {getattr(d, "name", d)!r} has kind {kind!r}, '
                               f'not one of {DETECTOR_KINDS}: the state-space realization has '
                               'no output for it; use tfm.solve')
    for obj in modes + detectors:
        obj.check(op)
    nst, kn_ = op.n_states, op.k_norm
    # ---- production flight states and instantaneous entries -----------------
    f_col, f_T, f_coef, f_row, f_type = [], [], [], [], []
    i_type, i_row, i_col, i_coef = [], [], [], []
    for b in op.blocks:
        if not b.vals.size:
            continue
        ph = _phases(b.kernel)
        e_p, e_T, e_n, e_i = (ph['p'][b.kidx], ph['T'][b.kidx], ph['nph'][b.kidx],
                              ph['inst'][b.kidx])
        if e_i.any():
            if b.i == 0:
                raise TFMDataError('state-space realization: an instantaneous prompt kernel is '
                                   'an algebraic loop (refused)')
            sel = np.flatnonzero(e_i)
            i_type.append(np.full(sel.size, b.i))
            i_row.append(b.rows[sel])
            i_col.append(b.cols[sel])
            i_coef.append(b.vals[sel] / kn_)
        for j in range(2):
            sel = np.flatnonzero((~e_i) & (e_n > j) & (e_p[:, j] > 0))
            f_col.append(b.cols[sel])
            f_T.append(e_T[sel, j])
            f_coef.append(b.vals[sel] * e_p[sel, j] / (e_T[sel, j] * kn_))
            f_row.append(b.rows[sel])
            f_type.append(np.full(sel.size, b.i))
    cat = (lambda xs, dt: np.concatenate(xs).astype(dt) if xs else np.zeros(0, dtype=dt))
    f_col, f_T, f_coef = cat(f_col, np.int64), cat(f_T, float), cat(f_coef, float)
    f_row, f_type = cat(f_row, np.int64), cat(f_type, np.int64)
    i_type, i_row, i_col = cat(i_type, np.int64), cat(i_row, np.int64), cat(i_col, np.int64)
    i_coef = cat(i_coef, float)
    nf = f_col.size
    # ---- precursor states: (family, receiving state) ------------------------
    pairs = []
    if np.any(f_type > 0):
        pairs.append(np.stack([f_type[f_type > 0], f_row[f_type > 0]], axis=1))
    if i_type.size:
        pairs.append(np.stack([i_type, i_row], axis=1))
    keys = (np.unique(np.concatenate(pairs), axis=0) if pairs
            else np.zeros((0, 2), dtype=np.int64))
    nc = int(keys.shape[0])
    pmap = {(int(f), int(r)): nf + k for k, (f, r) in enumerate(keys)}
    # ---- absorption flight states (absorption detectors only) --------------
    want_abs = any(d.kind == 'absorption' for d in detectors)
    a_col, a_T, a_coef, a_row = (np.zeros(0, dtype=np.int64), np.zeros(0), np.zeros(0),
                                 np.zeros(0, dtype=np.int64))
    if want_abs:
        ab = op.absorption
        ph = _phases(ab.kernel)
        cols_, ts_, cs_, rs_ = [], [], [], []
        for j in range(2):
            sel = np.flatnonzero((ph['nph'] > j) & (ph['p'][:, j] > 0))
            cols_.append(ab.cols[sel])
            ts_.append(ph['T'][sel, j])
            cs_.append(ab.vals[sel] * ph['p'][sel, j] / ph['T'][sel, j])
            rs_.append(ab.rows[sel])
        a_col, a_T, a_coef, a_row = (np.concatenate(cols_), np.concatenate(ts_),
                                     np.concatenate(cs_), np.concatenate(rs_))
    na = a_col.size
    # ---- observer flight states: delayed production at the fission instant ----
    o_col, o_T, o_coef, o_row = (np.zeros(0, dtype=np.int64), np.zeros(0), np.zeros(0),
                                 np.zeros(0, dtype=np.int64))
    want_obs = op.delayed_kernel == 'instantaneous' and any(
        d.kind == 'production' and d.delayed_production == 'fission' for d in detectors)
    if want_obs:
        cols_, ts_, cs_, rs_ = [], [], [], []
        for b, ker in zip(op.blocks, op.flight_kernels()):
            if b.i == 0 or not b.vals.size:
                continue
            ph = _phases(ker)
            e_p, e_T, e_n = ph['p'][b.kidx], ph['T'][b.kidx], ph['nph'][b.kidx]
            for j in range(2):
                sel = np.flatnonzero((e_n > j) & (e_p[:, j] > 0))
                cols_.append(b.cols[sel])
                ts_.append(e_T[sel, j])
                cs_.append(b.vals[sel] * e_p[sel, j] / (e_T[sel, j] * kn_))
                rs_.append(b.rows[sel])
        o_col, o_T, o_coef, o_row = (cat(cols_, np.int64), cat(ts_, float), cat(cs_, float),
                                     cat(rs_, np.int64))
    no = o_col.size
    nx = nf + nc + na + no
    if nx == 0:
        raise TFMDataError('state-space realization: no states')
    lam_of = np.concatenate([[0.0], op.lam])
    # ---- A0, B0, C_n --------------------------------------------------------
    diag = np.concatenate([-1.0 / f_T, -lam_of[keys[:, 0]] if nc else np.zeros(0),
                           -1.0 / a_T, -1.0 / o_T])
    ar, ac, av = [np.arange(nx)], [np.arange(nx)], [diag]
    dl = np.flatnonzero(f_type > 0)
    if dl.size:
        ar.append(np.array([pmap[(int(f), int(r))] for f, r in zip(f_type[dl], f_row[dl])]))
        ac.append(dl)
        av.append(f_coef[dl])
    a0 = sparse.coo_matrix((np.concatenate(av), (np.concatenate(ar), np.concatenate(ac))),
                           shape=(nx, nx)).tocsr()
    br = [np.arange(nf), nf + nc + np.arange(na), nf + nc + na + np.arange(no)]
    bc = [f_col, a_col, o_col]
    bv = [np.ones(nf), np.ones(na), np.ones(no)]
    if i_type.size:
        br.append(np.array([pmap[(int(f), int(r))] for f, r in zip(i_type, i_row)]))
        bc.append(i_col)
        bv.append(i_coef)
    b0 = sparse.coo_matrix((np.concatenate(bv), (np.concatenate(br), np.concatenate(bc))),
                           shape=(nx, nst)).tocsr()
    pr = np.flatnonzero(f_type == 0)
    cr = [f_row[pr], keys[:, 1] if nc else np.zeros(0, dtype=np.int64)]
    cc = [pr, nf + np.arange(nc)]
    cv = [f_coef[pr], lam_of[keys[:, 0]] if nc else np.zeros(0)]
    c_n = sparse.coo_matrix((np.concatenate(cv), (np.concatenate(cr), np.concatenate(cc))),
                            shape=(nst, nx)).tocsr()
    a = (a0 + b0 @ c_n).tocsr()
    # ---- mode inputs ----------------------------------------------------------
    nm = len(modes)
    q_n = np.zeros((nst, nm), dtype=complex)
    q_f = np.zeros((nst, nm), dtype=complex)
    q_c = np.zeros((nx, nm), dtype=complex)
    for mi, m in enumerate(modes):
        ri = m.realization_input(op)
        q_n[:, mi] = ri['births']
        if ri.get('fictitious') is not None:
            q_f[:, mi] = ri['fictitious']
        for fam, vec in (ri.get('precursors') or {}).items():
            for r in np.flatnonzero(vec):
                key = (int(fam), int(r))
                if key not in pmap:
                    raise TFMDataError(f'mode {m.name}: precursor input of family {fam} on '
                                       f'state {r}, which receives no family-{fam} production')
                q_c[pmap[key], mi] += vec[r]
    bmat = b0 @ q_n + q_c
    # ---- detector outputs ----------------------------------------------------
    nd = len(detectors)
    cmat = np.zeros((nd, nx), dtype=complex)
    dmat = np.zeros((nd, nm), dtype=complex)
    ext_p = [m.extra_production(op) for m in modes]
    ext_a = [m.extra_absorption(op) for m in modes]
    for di, d in enumerate(detectors):
        mask = bin_mask(op, d.region)
        smask = mask[op.state_bin].astype(float)
        sc = d.scale(op)
        if d.kind == 'births':
            cmat[di] = smask @ c_n
            dmat[di] = smask @ (q_n - q_f)
        elif d.kind == 'production':
            row = np.zeros(nx)
            row[:nf] = f_coef * smask[f_row]
            r_inst = np.zeros(nst)
            if d.delayed_production == 'fission' and op.delayed_kernel == 'instantaneous':
                row[nf + nc + na:] = o_coef * smask[o_row]
            elif i_type.size:
                np.add.at(r_inst, i_col, i_coef * smask[i_row])
            cmat[di] = row + r_inst @ c_n
            dmat[di] = r_inst @ q_n
            for mi, e in enumerate(ext_p):
                if e is not None:
                    dmat[di, mi] += smask @ e
        else:
            row = np.zeros(nx)
            row[nf + nc:nf + nc + na] = a_coef * mask[a_row]
            cmat[di] = row
            for mi, e in enumerate(ext_a):
                if e is not None:
                    dmat[di, mi] += mask.astype(float) @ e
        cmat[di] *= sc
        dmat[di] *= sc
    # ---- null vectors of A (critical normalization) --------------------------
    x_null = psi_null = None
    if op.normalization == 'critical':
        # steady state at unit birth rate: flight states T_j x0[col], precursors
        # (their steady inflow)/lambda_f; importance: (1/k) G_e p_j psi[row] per
        # production flight state, psi[r] per precursor, 0 for output-only states
        x0 = op.x0
        x_null = np.zeros(nx)
        x_null[:nf] = f_T * x0[f_col]
        x_null[nf + nc:nf + nc + na] = a_T * x0[a_col]
        x_null[nf + nc + na:] = o_T * x0[o_col]
        if nc:
            inflow = (a0 @ x_null) + (b0 @ x0)
            x_null[nf:nf + nc] = inflow[nf:nf + nc] / lam_of[keys[:, 0]]
        psi_null = np.zeros(nx)
        psi_null[:nf] = f_coef * f_T * op.psi[f_row]
        if nc:
            psi_null[nf:nf + nc] = op.psi[keys[:, 1]]
    units = {'K': 'detector unit per mode unit', 'modes': {m.name: m.unit for m in modes},
             'detectors': {d.name: d.unit for d in detectors}}
    return Realization(a, bmat, cmat, dmat, [m.name for m in modes], [d.name for d in detectors],
                       {'flight': int(nf), 'precursor': int(nc), 'absorption_flight': int(na),
                        'observer_flight': int(no),
                        'instantaneous_delayed_entries': int(i_type.size)},
                       units, [d if d.electronics is not None else None for d in detectors],
                       {'kernel_policy': op.kernel_policy, 'delayed_kernel': op.delayed_kernel,
                        'normalization': op.normalization, 'k_norm': op.k_norm,
                        'grouping': op.grouping, 'n_states_operator': nst},
                       x_null, psi_null)

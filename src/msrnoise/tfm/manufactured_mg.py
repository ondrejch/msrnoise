"""Exact multigroup manufactured TFM of a stagnant G-group FV slab (card
TASK-20261207-02 E2).

The G-group finite-volume problem at u = 0 (the neutron rows of
:func:`msrnoise.flowing._neutron_block`, the local precursor rows of
:func:`msrnoise.uzero.coupled_block`) is a transient fission matrix whose
columns are known exactly, both per birth (the born-type TFM of
:mod:`msrnoise.tfm.operator`) and per injected neutron (the injection
columns of :mod:`msrnoise.tfm.energy`, continuation E).

Definitions (convention ``exp(+i omega t)``, ``s = i omega``; flux index
``(g, c) -> g n + c``, the block layout of ``flowing``):

* ``L`` is the neutron block at ``s = 0`` without fission (leakage,
  absorption, out-scatter, ``-scatter[to, from]``), ``A(s) = s V^-1 + L``
  and ``R(s) = A(s)^-1`` (dense). A unit injection at the site
  ``j = (c, g)`` (bin c, group g) is the source density ``e_(g, c)/vol_c``.
* Production of type ``t`` in cell ``d`` per unit flux:
  ``P_t[d, (h, d)] = vol_d nu_sigma_f[h, d] f_t[h]``, ``f_0[h] = 1 -
  sum_f beta_fh`` (prompt) and ``f_f[h] = beta_fh`` (family f): the
  delayed fraction of the FISSIONING group h (NRH 2). A type-t birth in
  bin d is born with ``chi_t(. | d)``: ``chi_prompt[:, d]`` for t = 0
  and the family's ``chi`` for t = f.
* Injection columns (not divided by k): ``J_t[d, j](s) = (P_t R(s))[d,
  (g, c)] / vol_c``, with the exact moments ``M_m = m! P_t (L^-1 V^-1)^m
  L^-1 e_j / vol_c`` and the exact element kernel
  ``F = J_t(s)/J_t(0)``; absorption columns ``A[d, j](s) = (Sigma_a vol
  R(s))[d, j] / vol_c`` (absorption is ``sigma_a`` only).
* Born-type columns: ``G_t^(u)[d, b](s) = sum_g chi_u(g | b) J_t[d, (b,
  g)](s)``, the injection columns weighted by the birth spectrum of the
  born type u.
* Criticality: one common factor ``1/k`` on every ``nu_sigma_f``, k the
  Perron root of the dense ``L^-1 F`` (F the fission source density from
  the flux, every type with its spectrum), with one bordered Newton step
  on the flux (:func:`msrnoise.tfm.operator.perron`, ``refine=1``). The
  steady births per type ``x_t[d] = P_t phi0 / k`` sum to 1 (unit steady
  birth rate); ``phi0`` is the steady flux at that rate. The adjoint is
  ``phi+ = L^-T ell``, ``ell`` the left Perron vector of ``L^-1 F``
  (``L^T phi+ = F^T phi+ / k``).

The born-type operator (``grouping='family'`` by default) receives the
born-type production arrays in the joint normalization of the TFM-B
exports (``nu_bt[u, d, b] = sum_t G_t^(u)[d, b](0) x_u[b]``, ``de_bt``
the delayed types), the moment set, the exact kernels per production type
(``kernel_policy='exact'``), and the born-type absorption moments
(``absorption=``) for closure B and the absorption detector. The
operator's exact kernel is one field per production type, the same for
every born type (``born_kernels='independent'``), so the born-type TFM is
exact only when every born type has the same spectrum in a cell with
births: the model refuses (TFMDataError) a fissile cell whose
``chi_prompt`` differs from a family's ``chi`` by more than
:data:`CHI_ATOL` (1e-12, the tolerance of the spectrum sum rule) in a
group; the kernels use ``chi_prompt``, the born-type weights each type's
own spectrum.

Detector counterparts follow :mod:`msrnoise.tfm.manufactured`: births in a
region are the real prompt and delayed births (injected neutrons are not
births); production is ``sum_t P_t phi / k`` at the fission instant;
absorption is ``sum_g sigma_a vol phi`` plus the perturbation's own
absorptions; ``'own'`` divides by the detector's steady value.

Faces: reflecting or zero_flux (each face). Dense matrices throughout; the
model is for verification (tens to a few hundred cells). Pure numpy/scipy
plus the msrnoise FV modules; no OpenMC, h5py or ``tools/`` imports.
"""
from __future__ import annotations

import hashlib
import json
import math

import numpy as np

from . import kernels as kn
from .layout import TFMDataError
from .modes import bin_mask
from .operator import MomentSet, TFMOperator, perron

APPLICABILITY = 'manufactured_code_verification'
FACES = ('reflecting', 'zero_flux')
CLIP_NEGATIVE_MAX = 1e-12      # roundoff negatives of the exact inverses, relative to max
CHI_ATOL = 1e-12               # one birth spectrum per fissile cell, within the spectrum sum rule


def _check_omega(omega) -> np.ndarray:
    from .frequency import check_omega
    return check_omega(omega)


def _clip(a, what):
    """a with roundoff negatives (>= -CLIP_NEGATIVE_MAX x max|a|) set to 0;
    returns (array, clipped total). Larger negatives raise TFMDataError."""
    amax = float(np.max(np.abs(a))) if a.size else 0.0
    neg = a < 0
    if not neg.any():
        return a, 0.0
    if float(a.min()) < -CLIP_NEGATIVE_MAX * amax:
        raise TFMDataError(f'{what}: entry {float(a.min()):.3e} below -{CLIP_NEGATIVE_MAX:g} '
                           f'x max ({amax:.3e}): the FV operator is not an M-matrix')
    clipped = float(-a[neg].sum())
    a = a.copy()
    a[neg] = 0.0
    return a, clipped


def _ratio(num, den):
    """num/den where den > 0, 1 elsewhere (elements without production are
    never used by the operator or the injection kernels)."""
    ok = den > 0
    out = np.ones(np.broadcast(num, den).shape, dtype=np.result_type(num, den, float))
    np.divide(num, den, out=out, where=ok)
    return out


class ManufacturedMG:
    """The exact TFM of a stagnant G-group FV slab (module docstring).

    mesh: :class:`msrnoise.mesh.Mesh1D`. D, v, sigma_a, nu_sigma_f: scalar,
    per group, per cell or ``(G, n)`` (the per-cell rules of
    ``flowing.coupled_block_arrays``, NRH 8; pass ``groups=`` where known).
    precursors: at least one family (``beta`` scalar or per fissioning
    group, ``chi`` per birth group, ``lambda``). scatter: None, ``(G, G)``
    or ``(G, G, n)``, ``scatter[to, from(, cell)]``. chi_prompt: ``(G,)``
    or ``(G, n)``, required for G >= 2. left, right: 'reflecting' or
    'zero_flux'. edges_eV: optional energy edges (G + 1, strictly
    increasing; default the group index 0..G, labeled as such) handed to
    the injection columns.

    Attributes: ``G``, ``n`` (= ``n_bins``), ``n_families``, ``lam``,
    ``betas`` (C, G), ``chis`` (C, G), ``chi_prompt`` (G, n), ``vol``,
    ``k``, ``phi0`` (G, n), ``phi_adjoint`` (G, n), ``x0_by_type`` (T, n),
    ``fissile`` (n,) bool, ``L``, ``Linv``, ``perron_info``,
    ``clipped_negative`` (dict)."""

    def __init__(self, mesh, D, v, sigma_a, nu_sigma_f, precursors, *, scatter=None,
                 chi_prompt=None, left: str = 'reflecting', right: str = 'reflecting',
                 groups=None, edges_eV=None):
        from .. import flowing
        from ..mesh import Mesh1D
        from ..operators import check_precursors
        if not isinstance(mesh, Mesh1D):
            raise ValueError('mesh must be a msrnoise.mesh.Mesh1D')
        for name, face in (('left', left), ('right', right)):
            if face not in FACES:
                raise ValueError(f'{name} face {face!r} not in {FACES}')
        precursors = [dict(p) for p in precursors]
        if not precursors:
            raise ValueError('the manufactured multigroup TFM needs at least one precursor '
                             'family')
        check_precursors(precursors)
        n = mesh.n_cells
        G = flowing._group_count(D, n, groups, scatter, precursors, chi_prompt)
        Da = flowing._per_cell(D, G, n, 'D')
        va = flowing._per_cell(v, G, n, 'v')
        sa = flowing._per_cell(sigma_a, G, n, 'sigma_a')
        ns = flowing._per_cell(nu_sigma_f, G, n, 'nu_sigma_f')
        chi_p = flowing._chi_prompt_cells(chi_prompt, G, n)
        for name, a, positive in (('D', Da, True), ('v', va, True), ('sigma_a', sa, False),
                                  ('nu_sigma_f', ns, False)):
            if not np.all(np.isfinite(a)) or np.any(a <= 0 if positive else a < 0):
                raise ValueError(f'{name} must be finite and '
                                 + ('positive' if positive else 'nonnegative'))
        sc = flowing._scatter_arg(scatter, G, n)
        betas, chis = flowing._precursor_arrays(precursors, G)
        lam = np.array([float(p['lambda']) for p in precursors])
        C = lam.size
        fissile = ns.sum(axis=0) > 0
        if not fissile.any():
            raise TFMDataError('no fissile cell (nu_sigma_f = 0 everywhere): no fundamental')
        for f in range(C):
            bad = np.flatnonzero(fissile & ~np.all(np.abs(chi_p - chis[f][:, None])
                                                   <= CHI_ATOL, axis=0))
            if bad.size:
                raise TFMDataError(
                    f'family {f + 1} chi {chis[f].tolist()} differs from chi_prompt in fissile '
                    f'cells {bad.tolist()[:10]}: the born-type operator takes one exact kernel '
                    "per production type for every born type (born_kernels='independent'), so "
                    'the born-type TFM is exact only with one birth spectrum per cell')
        if edges_eV is None:
            edges = np.arange(G + 1, dtype=float)
            self.edges_label = 'group index 0..G (no energies given)'
        else:
            edges = np.asarray(edges_eV, dtype=float)
            if (edges.shape != (G + 1,) or not np.all(np.isfinite(edges)) or edges[0] < 0
                    or not np.all(np.diff(edges) > 0)):
                raise ValueError(f'edges_eV must hold G + 1 = {G + 1} finite, nonnegative, '
                                 'strictly increasing edges (group 0 the highest energy); '
                                 f'got shape {edges.shape}')
            self.edges_label = 'eV'
        self.edges_eV = edges
        self.mesh, self.left, self.right = mesh, left, right
        self.G, self.n, self.n_bins, self.n_families = G, n, n, C
        self.D, self.v, self.sigma_a, self.nu_sigma_f = Da, va, sa, ns
        self.chi_prompt, self.scatter = chi_p, sc
        self.betas, self.chis, self.lam = betas, chis, lam
        self.precursors = precursors
        self.fissile = fissile
        vol = np.asarray(mesh.cell_volumes, dtype=float)
        self.vol = vol
        N = G * n
        self.N = N
        self._volN = np.tile(vol, G)
        # ---- transport operator without fission (density rows) -------------------
        nb = flowing._neutron_block(mesh, Da, va, sa, np.zeros((G, n)), chi_p, sc, betas, G,
                                    0.0, left, right, None, None)
        lm = np.asarray(nb.todense())
        if np.any(lm.imag != 0):
            raise RuntimeError('the s = 0 neutron block is not real')
        self.L = lm.real.copy()
        self._vinv = 1.0 / va.ravel()                       # (N,) g-major
        linv = np.linalg.solve(self.L, np.eye(N))
        # ---- production, birth spectra, absorption rows -------------------------
        T = C + 1
        self.n_types = T
        frac = np.empty((T, G))
        frac[0] = 1.0 - betas.sum(axis=0)
        frac[1:] = betas
        self.frac = frac
        pm = np.zeros((T, n, N))
        cells = np.arange(n)
        for t in range(T):
            for h in range(G):
                pm[t, cells, h * n + cells] = vol * ns[h] * frac[t, h]
        self._P = pm
        chi_t = np.empty((T, G, n))
        chi_t[0] = chi_p
        chi_t[1:] = chis[:, :, None]
        self.chi_by_type = chi_t
        bt = np.zeros((T, N, n))                        # birth densities: chi_t(. | b)/vol_b
        for t in range(T):
            for g in range(G):
                bt[t, g * n + cells, cells] = chi_t[t, g] / vol
        self._B = bt
        ab = np.zeros((n, N))
        for g in range(G):
            ab[cells, g * n + cells] = vol * sa[g]
        self._Aab = ab
        # ---- criticality (dense flux eigenproblem) ---------------------------------
        fdens = sum(bt[t] @ pm[t] for t in range(T))     # fission source density per flux
        self._Fdens = fdens
        m = linv @ fdens
        m_clip, cl_m = _clip(m, 'L^-1 F')
        k, phi, ell, info = perron(m_clip, refine=1)
        self.k = float(k)
        self.perron_info = info
        births = sum(float((pm[t] @ phi).sum()) for t in range(T)) / self.k
        phi = phi / births
        self._phi0 = phi
        self.phi0 = phi.reshape(G, n)
        self.x0_by_type = np.stack([pm[t] @ phi for t in range(T)]) / self.k
        phip = linv.T @ ell
        self._phip = phip / float(np.max(np.abs(phip)))
        self.phi_adjoint = self._phip.reshape(G, n)
        # ---- exact moment operators -----------------------------------------------
        linv, cl0 = _clip(linv, 'L^-1')
        t1, cl1 = _clip(linv @ (self._vinv[:, None] * linv), 'L^-1 V^-1 L^-1')
        t2, cl2 = _clip(linv @ (self._vinv[:, None] * t1), '(L^-1 V^-1)^2 L^-1')
        self.Linv = linv
        self._T = (linv, t1, t2)
        self.clipped_negative = {'L^-1': cl0, 'L^-1 V^-1 L^-1': cl1,
                                 '(L^-1 V^-1)^2 L^-1': cl2, 'L^-1 F': cl_m}
        self._res = (None, None)
        self._fcache = (None, {})
        payload = json.dumps({'G': G, 'n': n, 'widths': vol.tolist(), 'D': Da.tolist(),
                              'v': va.tolist(), 'sigma_a': sa.tolist(), 'nu_sigma_f': ns.tolist(),
                              'chi_prompt': chi_p.tolist(), 'scatter': sc.tolist(),
                              'betas': betas.tolist(), 'chis': chis.tolist(),
                              'lambda': lam.tolist(), 'faces': [left, right]}, sort_keys=True)
        self.fingerprint = hashlib.sha256(payload.encode()).hexdigest()

    # ------------------------------------------------------------ resolvent
    def flux_index(self, bin_, group) -> int:
        """Flux index of (cell, group): group n + cell."""
        return int(group) * self.n + int(bin_)

    def resolvent(self, s) -> np.ndarray:
        """R(s) = (s V^-1 + L)^-1 (dense complex; cached for the last s)."""
        s = complex(s)
        if self._res[0] != s:
            a = self.L + s * np.diag(self._vinv)
            self._res = (s, np.linalg.solve(a, np.eye(self.N, dtype=complex)))
        return self._res[1]

    def _cached(self, s, key, build):
        s = complex(s)
        if self._fcache[0] != s:
            self._fcache = (s, {})
        c = self._fcache[1]
        if key not in c:
            val = build()
            val.flags.writeable = False
            c[key] = val
        return c[key]

    # ------------------------------------------------------ born-type kernels
    def _born_static(self, t, m):
        """m-th moment of the type-t per-birth production (n, n) with the
        born-type spectrum of born type 0 (equal for every born type in the
        fissile cells), unnormalized: m! P_t (L^-1 V^-1)^m L^-1 B_0."""
        return math.factorial(m) * (self._P[t] @ self._T[m] @ self._B[0])

    def kernel_F(self, t, s) -> np.ndarray:
        """Exact born-type element kernel F_t[d, b](s) of production type t."""
        if complex(s) == 0:
            return np.ones((self.n, self.n), dtype=complex)
        return self._cached(s, ('F', t), lambda: _ratio(
            self._P[t] @ self.resolvent(s) @ self._B[0], self._born_static(t, 0)))

    def kernel_one_minus_F(self, t, s) -> np.ndarray:
        """1 - F_t, cancellation-free: P_t R(s) (s V^-1) L^-1 B_0 / (P_t L^-1 B_0)."""
        s = complex(s)
        if s == 0:
            return np.zeros((self.n, self.n), dtype=complex)

        def build():
            num = self._P[t] @ self.resolvent(s) @ ((s * self._vinv)[:, None]
                                                    * (self._T[0] @ self._B[0]))
            return np.where(self._born_static(t, 0) > 0,
                            _ratio(num, self._born_static(t, 0)), 0.0)
        return self._cached(s, ('1-F', t), build)

    def exact_fields(self) -> dict:
        """{production type: ExactField} of the born-type operator."""
        out = {}
        for t in range(self.n_types):
            m0 = self._born_static(t, 0)
            out[t] = kn.ExactField(lambda s, t=t: self.kernel_F(t, s),
                                   one_minus=lambda s, t=t: self.kernel_one_minus_F(t, s),
                                   mean=_ratio(self._born_static(t, 1), m0).real,
                                   second=_ratio(self._born_static(t, 2), m0).real)
        return out

    # ------------------------------------------------------ TFM ingredients
    def born_arrays(self) -> dict:
        """The born-type inputs in the joint normalization: nu_bt (T, n, n),
        de_bt (T, n, n, C), per-birth moments ``mom[m, t, u, d, b]``
        (production type t, born type u), the moment set and the born-type
        absorption moments (T, 3, n, n)."""
        T, n = self.n_types, self.n
        x = self.x0_by_type
        per = np.empty((3, T, T, n, n))
        for m in range(3):
            for t in range(T):
                core = math.factorial(m) * (self._P[t] @ self._T[m])
                for u in range(T):
                    per[m, t, u] = core @ self._B[u]
        for m in range(3):
            per[m], _ = _clip(per[m], f'born-type production moment {m}')
        joint = per * x[None, None, :, None, :]                # x_u[b]
        nu_bt = joint[0].sum(axis=0)                             # (u, d, b)
        de_bt = np.moveaxis(joint[0, 1:], 0, -1)                 # (u, d, b, C)
        tot = joint.sum(axis=2)                                  # (m, t, d, b) summed over u
        ms = MomentSet(prompt=tot[:, 0].copy(), delayed=np.moveaxis(tot[:, 1:], 1, -1).copy(),
                       total=tot.sum(axis=1), delayed_origin='tallied',
                       label='manufactured multigroup FV')
        absm = np.empty((T, 3, n, n))
        for m in range(3):
            core = math.factorial(m) * (self._Aab @ self._T[m])
            for u in range(T):
                absm[u, m] = (core @ self._B[u]) * x[u][None, :]
        absm, _ = _clip(absm, 'born-type absorption moments')
        return {'nu_bt': nu_bt, 'de_bt': de_bt, 'per_birth_moments': per, 'moment_set': ms,
                'absorption_moments': absm}

    def operator(self, grouping: str = 'family', kernel_policy='exact', *,
                 delayed_kernel: str = 'element', normalization: str = 'critical',
                 absorption_kernel: str = 'two_moment') -> TFMOperator:
        """The born-type TFM operator of the model (exact kernels by default;
        an eigenvalue-moment policy uses the exact moments)."""
        from .operator import parse_policy
        forms = parse_policy(kernel_policy)
        arr = self.born_arrays()
        prov = {'source': 'manufactured multigroup', 'fingerprint': self.fingerprint,
                'groups': self.G, 'mesh_cells': self.n, 'length_cm': float(self.mesh.length),
                'k_dense': self.k, 'faces': [self.left, self.right]}
        return TFMOperator.from_arrays(
            arr['nu_bt'], arr['de_bt'], self.lam, arr['moment_set'], grouping=grouping,
            normalization=normalization, kernel_policy=kernel_policy,
            delayed_kernel=delayed_kernel,
            exact_kernels=self.exact_fields() if 'exact' in forms else None,
            mesh_key='fv_cells', provenance=prov, absorption=arr['absorption_moments'],
            absorption_kernel=absorption_kernel)

    # ----------------------------------------------------- injection columns
    def _site_cols(self, sites):
        out = []
        for st in sites:
            b, g = (int(st[0]), int(st[1]))
            if not (0 <= b < self.n and 0 <= g < self.G):
                raise ValueError(f'site {st!r} outside the {self.n} cells x {self.G} groups')
            out.append(self.flux_index(b, g))
        return np.array(out, dtype=int)

    def all_sites(self) -> list:
        """Every (cell, group) site, group-major."""
        return [(c, g) for g in range(self.G) for c in range(self.n)]

    def injection_columns(self, sites=None):
        """:class:`~msrnoise.tfm.energy.InjectionColumns` at ``sites`` (list
        of (bin, group); default every site) with the exact moments, the
        exact kernels and the exact absorption columns."""
        from .energy import InjectionColumns
        sites = self.all_sites() if sites is None else [(int(a), int(b)) for a, b in sites]
        jj = self._site_cols(sites)
        vj = self.vol[np.array([s[0] for s in sites], dtype=int)]
        T, n = self.n_types, self.n
        mom = np.empty((3, T, n, len(sites)))
        absm = np.empty((3, n, len(sites)))
        for m in range(3):
            tm = math.factorial(m) * self._T[m][:, jj] / vj[None, :]
            for t in range(T):
                mom[m, t] = self._P[t] @ tm
            absm[m] = self._Aab @ tm
        for m in range(3):
            mom[m], _ = _clip(mom[m], f'injection production moment {m}')
            absm[m], _ = _clip(absm[m], f'injection absorption moment {m}')
        p0 = mom[0].copy()

        def field(t):
            def fn(s):
                if complex(s) == 0:
                    return np.ones((n, len(sites)), dtype=complex)
                return self._cached(s, ('inj', t, jj.tobytes()), lambda: _ratio(
                    self._P[t] @ self.resolvent(s)[:, jj] / vj[None, :], p0[t]))
            return kn.ExactField(fn, mean=_ratio(mom[1, t], p0[t]).real,
                                 second=_ratio(mom[2, t], p0[t]).real)

        def afield(s):
            if complex(s) == 0:
                return np.ones((n, len(sites)), dtype=complex)
            return self._cached(s, ('inj_abs', jj.tobytes()), lambda: _ratio(
                self._Aab @ self.resolvent(s)[:, jj] / vj[None, :], absm[0]))
        return InjectionColumns(p0, mom, sites, self.edges_eV, absorption=absm,
                                exact_kernels={t: field(t) for t in range(T)},
                                absorption_exact=kn.ExactField(
                                    afield, mean=_ratio(absm[1], absm[0]).real,
                                    second=_ratio(absm[2], absm[0]).real),
                                label=f'manufactured multigroup ({self.fingerprint[:8]})')

    # ----------------------------------------------------------- steady rates
    def absorption_rates(self, group) -> np.ndarray:
        """Steady group-g absorption per cell per unit birth rate,
        ``sigma_a[g] phi0[g] vol`` (n,)."""
        g = int(group)
        return self.sigma_a[g] * self.phi0[g] * self.vol

    def scatter_rates(self, g_from, g_to) -> np.ndarray:
        """Steady g_from -> g_to scattering per cell per unit birth rate (n,)."""
        s = self.scatter
        ss = s[int(g_to), int(g_from)] if s.ndim == 2 else s[int(g_to), int(g_from), :]
        return ss * self.phi0[int(g_from)] * self.vol

    # ------------------------------------------------------- FV reference
    def _source_arrays(self, src):
        """(a (G, n) signed injections per unit birth rate, absorbed (G, n))."""
        from .energy import InjectionMode
        if isinstance(src, InjectionMode):
            a = np.zeros((self.G, self.n), dtype=complex)
            ab = np.zeros((self.G, self.n), dtype=complex)
            for (b, g), val, absd in zip(src.columns.sites, src.strengths, src.absorbed_array()):
                a[g, b] += val
                ab[g, b] += absd
            return a, ab
        a = np.asarray(src)
        if a.shape != (self.G, self.n) or not np.all(np.isfinite(a)):
            raise ValueError(f'a source must be an InjectionMode or a finite (G, n) = '
                             f'({self.G}, {self.n}) array of signed injections')
        return a.astype(complex), np.zeros((self.G, self.n), dtype=complex)

    def fv_block(self, omega) -> np.ndarray:
        """The dense FV block at omega (critical: nu_sigma_f/k), unknowns
        (phi (G n), C (C n)), rows in density."""
        s = 1j * float(omega)
        G, n, N, C = self.G, self.n, self.N, self.n_families
        blk = np.zeros((N + C * n, N + C * n), dtype=complex)
        blk[:N, :N] = self.L + s * np.diag(self._vinv) - self._B[0] @ self._P[0] / self.k
        cells = np.arange(n)
        for f in range(C):
            for g in range(G):
                blk[g * n + cells, N + f * n + cells] = -self.chis[f, g] * self.lam[f]
            blk[N + f * n:N + (f + 1) * n, :N] = -self._P[f + 1] / (self.vol[:, None] * self.k)
            blk[N + f * n + cells, N + f * n + cells] = self.lam[f] + s
        return blk

    def _observable(self, det, phi, cc, absorbed, s):
        mask = bin_mask(self, det.region)
        k = self.k
        if det.kind == 'births':
            val = (self._P[0] @ phi) / k + self.vol * (self.lam @ cc)
            steady = self.x0_by_type.sum(axis=0)
        elif det.kind == 'production':
            val = sum(self._P[t] @ phi for t in range(self.n_types)) / k
            steady = self.x0_by_type.sum(axis=0)
        elif det.kind == 'absorption':
            val = self._Aab @ phi + absorbed.sum(axis=0)
            steady = self._Aab @ self._phi0
        else:
            raise ValueError(f'detector kind {det.kind!r} has no FV observable')
        out = complex(mask @ val)
        if det.normalize == 'own':
            st = float(mask @ steady)
            if not st > 0:
                raise TFMDataError(f'detector {det.name}: steady value {st} is not positive')
            out /= st
        if det.electronics is not None:
            out *= det.electronics_factor(s)
        return out

    def fv_response(self, omega, sources, detectors) -> dict:
        """K_FV[omega, detector, source] by a dense solve of :meth:`fv_block`
        (sources: InjectionMode or (G, n) signed injections per unit birth
        rate; detectors: tfm Detectors). Records the componentwise backward
        error and the 1-norm condition number of the block per omega."""
        w = _check_omega(omega)
        sources, detectors = list(sources), list(detectors)
        G, n, N, C = self.G, self.n, self.N, self.n_families
        arrs = [self._source_arrays(sv) for sv in sources]
        rhs = np.zeros((N + C * n, len(sources)), dtype=complex)
        for i, (a, _) in enumerate(arrs):
            rhs[:N, i] = (a / self.vol[None, :]).ravel()
        out = np.empty((w.size, len(detectors), len(sources)), dtype=complex)
        be, cond = np.empty(w.size), np.empty(w.size)
        for wi, om in enumerate(w):
            blk = self.fv_block(om)
            x = np.linalg.solve(blk, rhs)
            res = np.abs(blk @ x - rhs)
            den = np.abs(blk) @ np.abs(x) + np.abs(rhs)
            be[wi] = float(np.max(np.divide(res, den, out=np.zeros_like(res), where=den > 0)))
            cond[wi] = float(np.linalg.cond(blk, 1))
            s = 1j * float(om)
            for si, (_, absd) in enumerate(arrs):
                phi = x[:N, si]
                cc = x[N:, si].reshape(C, n)
                for di, det in enumerate(detectors):
                    out[wi, di, si] = self._observable(det, phi, cc, absd, s)
        return {'omega': w, 'K': out, 'backward_error': be, 'cond_1': cond,
                'detectors': [d.name for d in detectors],
                'definition': 'dense G-group FV block at u = 0 with nu_sigma_f/k, source '
                              'density a/vol at each site'}

    def uniform_medium(self) -> dict:
        """The critical medium dict (nu_sigma_f/k, u = 0) of a uniform model
        for :mod:`msrnoise.uzero`; ValueError when a coefficient varies over
        the cells."""
        out = {}
        for key, a in (('D', self.D), ('v', self.v), ('sigma_a', self.sigma_a),
                       ('nu_sigma_f', self.nu_sigma_f), ('chi_prompt', self.chi_prompt)):
            if not np.all(a == a[:, :1]):
                raise ValueError(f'{key} varies over the cells: not a uniform medium')
            out[key] = a[:, 0].copy()
        if self.scatter.ndim == 3:
            if not np.all(self.scatter == self.scatter[:, :, :1]):
                raise ValueError('scatter varies over the cells: not a uniform medium')
            out['scatter'] = self.scatter[:, :, 0].copy()
        else:
            out['scatter'] = self.scatter.copy()
        out['nu_sigma_f'] = out['nu_sigma_f'] / self.k
        out['u'] = 0.0
        return out

    def uzero_response(self, omega, sources, detectors) -> dict:
        """The same responses by :func:`msrnoise.uzero.solve_coupled` (an
        independent sparse route; uniform medium only), with the 1-norm
        condition number of :func:`msrnoise.uzero.coupled_block` per omega."""
        from .. import uzero
        w = _check_omega(omega)
        med = self.uniform_medium()
        sources, detectors = list(sources), list(detectors)
        G, n, C = self.G, self.n, self.n_families
        arrs = [self._source_arrays(sv) for sv in sources]
        out = np.empty((w.size, len(detectors), len(sources)), dtype=complex)
        cond = np.empty(w.size)
        for wi, om in enumerate(w):
            blk = uzero.coupled_block(self.mesh, med, self.precursors, float(om),
                                      left=self.left, right=self.right)
            cond[wi] = float(np.linalg.cond(np.asarray(blk.todense()), 1))
            s = 1j * float(om)
            for si, (a, absd) in enumerate(arrs):
                phi, cl = uzero.solve_coupled(self.mesh, med, self.precursors, float(om),
                                              source_n=a / self.vol[None, :] if G > 1
                                              else (a / self.vol[None, :])[0],
                                              left=self.left, right=self.right)
                ph = np.concatenate([np.asarray(p) for p in (phi if G > 1 else [phi])])
                cc = np.array([np.asarray(c) for c in cl]).reshape(C, n)
                for di, det in enumerate(detectors):
                    out[wi, di, si] = self._observable(det, ph, cc, absd, s)
        return {'omega': w, 'K': out, 'cond_1': cond,
                'detectors': [d.name for d in detectors],
                'definition': 'uzero.solve_coupled on the critical uniform medium, source '
                              'density a/vol'}

    # ---------------------------------------------------------------- worths
    def worth(self, sources) -> np.ndarray:
        """First-order static worth per source, ``<phi+, b> / <phi+, F phi0/k>``
        with ``b = a/vol`` the signed injection density (an absorber:
        ``-delta Sigma phi0``): the relative change of k per unit source,
        from the dense adjoint."""
        den = float(self._phip @ (self._Fdens @ self._phi0)) / self.k
        out = []
        for sv in sources:
            a, _ = self._source_arrays(sv)
            out.append(complex(self._phip @ (a / self.vol[None, :]).ravel()) / den)
        return np.array(out)

    # -------------------------------------------------------------- record
    def record(self) -> dict:
        x = self.x0_by_type
        return {'kind': 'manufactured multigroup FV TFM', 'groups': self.G, 'n_cells': self.n,
                'length_cm': float(self.mesh.length), 'faces': [self.left, self.right],
                'k': self.k, 'k_definition': 'Perron root of the dense L^-1 F (one bordered '
                                             'Newton step on the flux)',
                'beta_by_family_and_group': self.betas.tolist(),
                'lambda_per_s': self.lam.tolist(),
                'steady_births_by_type': x.sum(axis=1).tolist(),
                'fissile_cells': int(self.fissile.sum()),
                'clipped_negative': dict(self.clipped_negative),
                'perron': {k: v for k, v in self.perron_info.items() if k != 'refine'},
                'born_type_independence': 'exact (one birth spectrum per fissile cell)',
                'closure_B': 'approximate for G >= 2 (exact in 1-G)',
                'continuation_E': 'exact (the state (cell, group) is Markov)',
                'fingerprint': self.fingerprint, 'applicability': APPLICABILITY}


def from_surrogate(surrogate, *, m: int = 1, left: str = 'zero_flux',
                   right: str = 'zero_flux') -> 'ManufacturedMG':
    """A ManufacturedMG of a 'z' surrogate set (:class:`msrnoise.surrogate.
    SurrogateSet`): ``cell_arrays(m, 0.0)`` (each slice m equal cells; the
    solver's sigma_a), the set's precursors, zero_flux faces by default, and
    the set's group edges in increasing order."""
    ca = surrogate.cell_arrays(m, 0.0)
    edges = np.asarray(surrogate.group_edges_ev, dtype=float)[::-1].copy()
    return ManufacturedMG(ca['mesh'], ca['D'], ca['v'], ca['sigma_a'], ca['nu_sigma_f'],
                          surrogate.precursors(), scatter=ca['scatter'],
                          chi_prompt=ca['chi_prompt'], left=left, right=right,
                          groups=ca['groups'], edges_eV=edges)


__all__ = ['ManufacturedMG', 'from_surrogate']

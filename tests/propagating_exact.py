"""Independent exact references for the TASK-20261003-01 P3 tests (test
helper, not a test module; written by the test author from the card, the
documented equations and ANE 90; no msrnoise code is imported or
reproduced).

Equations (msrnoise conventions, AGENTS.md / tests/exact_flowing.py:
exp(+i omega t), s = i omega, J = +D phi', state (phi_g, J_g, C_i)):

    phi_g' = J_g/D_g
    J_g'   = (s/v_g + sigma_a,g + out_g) phi_g - sum_h S[g, h] phi_h
             - chi_p,g sum_h (1 - beta_h) nu_sigma_f,h phi_h
             - sum_i chi_ig lambda_i C_i - q_g
    C_i'   = (sum_h beta_ih nu_sigma_f,h phi_h - (lambda_i + s) C_i + S_C,i)/u

q_g the neutron volume source (the source_n of the FV solves), S_C,i the
conservative precursor-row source (their source_c, not divided by u).
The system matrix is tests/exact_flowing.system_matrix (the documented
matrix, written by the TASK-20261004-01 test author). Faces: zero_flux
(phi_g = 0) or reflecting (J_g = 0); inlet C_i(0) = r exp(-(lambda_i + s)
tau) C_i(L) (open inlet tau = None: C_i(0) = 0).

Method (not the augmented-block matrix exponential and multiple shooting
of msrnoise.flowing.propagating_reference_cell_averages): one uniform
region, eigen-modes of the constant matrices. The critical steady state
is z_s(x) = sum_j c_j v_j exp(mu_j x) (A_0 v_j = mu_j v_j, c the null
vector of the steady boundary conditions, scaled to a unit fission
production integral, sum_g int nu_sigma_f,g phi0_g dx = 1, which also
makes it real and positive). A perturbation carried by the fuel,
dX(x) = dX exp(-i k x), forces the noise equations with b(x) =
exp(-i k x) (linear in z_s), a sum of exponentials exp((mu_j - i k) x):
each has the particular solution a_j exp((mu_j - i k) x), (s_j I -
A_omega) a_j = f_j, s_j = mu_j - i k (undetermined coefficients); the
homogeneous modes of A_omega fix the boundary conditions. The derivative
of the steady precursor density, needed by the velocity source S_C =
-du dC0/dx (ANE 90 Eqs. (21), (57)), is the mode derivative mu_j c_j
v_j[C] exp(mu_j x). Every mode is anchored at the end of its interval
toward which it decays (|exp| <= 1), so the boundary systems are well
conditioned in double precision. Point values and exact cell averages
(int exp(s x) over a cell, closed form) are returned. Point sources (the
Green's function): the same modes on [0, x0] and [x0, L] with the jump
[J_g] = -1 (unit neutron source in group g) or [C_i] = +1/u (unit
source on the conservative precursor row of family i).

Forcing (the linearized perturbation of sigma_a, nu_sigma_f and u, each
an absolute amplitude): the source in msrnoise's layout is
    q_g   = -dsa_g phi0_g + chi_p,g sum_h (1 - beta_h) dnsf_h phi0_h,
    S_C,i = sum_h beta_ih dnsf_h phi0_h - du dC0_i/dx,
times exp(-i k x).
"""
from __future__ import annotations

import math

import numpy as np
from scipy import linalg as sla
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

import exact_flowing as ef
import exact_ms_2g as _ms2g        # S021 table and media (no mpmath needed)


def _vec(val, G: int) -> np.ndarray:
    a = np.atleast_1d(np.asarray(val, dtype=float))
    if a.size == 1:
        a = np.full(G, float(a[0]))
    assert a.shape == (G,)
    return a


def _loop_e(kappa: float, ell: float) -> complex:
    """E(kappa) = expm1(i kappa ell)/(i kappa); exactly ell at zero."""
    z = kappa*ell
    if z == 0.:
        return complex(ell)
    return np.expm1(1j*z)/(1j*kappa)


def _loop_quadrature(dC_L: complex, C0_L: complex, du: float, u: float,
                     omega: float, lam: float, tau: float, k: float,
                     L: float, velocity_form: str) -> complex:
    """Lambda_i = dC_loop(ell) - exp(-s tau) dC_loop(0), the modulated-loop
    inlet addition of D5, obtained by integrating the loop ODE itself
    (REV-87fffdd-08 nit 2): u0 dC_loop/dt + s C_loop = S_loop(t) on
    t in [0, ell] with the loop-feed source

        S_loop(t) = du exp(-i k (L + t)) (lam/u + i k_P) C0_L exp(-lam t/u),

    k_P = 0 (advective) or k (conservative), integrated with solve_ivp
    (DOP853, rtol 1e-12, real and imaginary parts) from the source-driven
    initial state C_loop(0) = 0; the difference formula then returns
    C_loop(ell) - exp(-s tau) C_loop(0) with C_loop(0) = 0.  The homogeneous
    transport of the core-outlet response dC_L enters the inlet through the
    operator's own loop transfer H(s) dC_i(L-), never through q_in, so
    dC_L is not used here; it stays in the signature as the interface the
    caller (loop_inlet_quadrature) supplies.  The previous implementation
    integrated only the closed-form source-driven integrand
    coeff * exp(i kappa t); integrating the ODE with a black-box stiff-
    accurate integrator removes the shared-integrand degeneracy that made
    that check a tautology risk.  L is the core length for the exp(-i k L)
    phase factor."""
    ell = u*tau
    if ell == 0.:
        return complex(0)
    s = lam + 1j*omega
    kP = k if velocity_form == 'conservative' else 0.
    amp = du*(lam/u + 1j*kP)*C0_L          # S_loop(t) = amp e^{-i k (L+t)} e^{-lam t/u}

    def rhs(t, y):
        c = y[0] + 1j*y[1]
        src = amp*np.exp(-1j*k*(L + t))*np.exp(-lam*t/u)
        d = (src - s*c)/u
        return [float(np.real(d)), float(np.imag(d))]

    sol = solve_ivp(rhs, (0., ell), [0., 0.], method='DOP853', rtol=1e-12,
                    atol=abs(amp)*np.exp(-np.pi)*1e-30 if amp != 0. else 1e-300)
    if not sol.success:
        raise RuntimeError(f'loop ODE integration failed: {sol.message}')
    C_ell = sol.y[0, -1] + 1j*sol.y[1, -1]
    return complex(C_ell - np.exp(-s*tau)*0.)


def loop_inlet_quadrature(slab: Slab, dC_at_L: np.ndarray, omega: float, k: float,
                          du: float, velocity_form: str) -> np.ndarray:
    """q_in for a modulated loop transit (D5) by direct quadrature of the loop
    ODE, using the core outlet response dC_at_L (C,) and the steady outlet
    C0(L). Returns (C,) complex."""
    if slab.tau is None:
        raise ValueError('modulated loop transit requires a loop')
    C = slab.C
    z0 = slab.steady_points([0., slab.L])
    C0_0 = z0[2*slab.G:2*slab.G+C, 0]
    C0_L = z0[2*slab.G:2*slab.G+C, 1]
    q = np.zeros(C, dtype=complex)
    for i in range(C):
        lam = slab.lam[i]
        Lambda = _loop_quadrature(complex(dC_at_L[i]), complex(C0_L[i]),
                                  du, slab.u, omega, lam, slab.tau, k, slab.L,
                                  velocity_form)
        q[i] = slab.r*Lambda
        if velocity_form == 'conservative':
            q[i] += (du/slab.u)*(np.exp(-1j*k*(slab.L + slab.u*slab.tau)) - 1.)*C0_0[i]
    return q


def _quadrature_1d(f, a: float, b: float, n_panels: int = 64,
                   n_points: int = 16):
    """Composite Gauss-Legendre quadrature of a vectorized complex f."""
    xg, wg = np.polynomial.legendre.leggauss(n_points)
    h = (b-a)/n_panels
    total = 0.0+0.0j
    for p in range(n_panels):
        a0, b0 = a + p*h, a + (p+1)*h
        nodes = 0.5*(b0-a0)*xg + 0.5*(a0+b0)
        total += np.sum(wg*f(nodes))*0.5*(b0-a0)
    return total


def loop_response(slab: Slab, dC_at_L: np.ndarray, omega: float, k: float,
                  du: float, velocity_form: str, loop_transit: str) -> np.ndarray:
    """Loop-ODE response for one family: returns (C, 4) array with columns
    N_loop = int_0^ell dC_loop dt, dC_loop(ell), dF_i(ell), and V_loop =
    -int_loop du C0_loop' dt for (A, mod), else 0."""
    if slab.tau is None:
        raise ValueError('loop_response requires a loop')
    C = slab.C
    z0 = slab.steady_points([0., slab.L])
    C0_0 = z0[2*slab.G:2*slab.G+C, 0]
    C0_L = z0[2*slab.G:2*slab.G+C, 1]
    ell = slab.u*slab.tau
    out = np.zeros((C, 4), dtype=complex)
    for i in range(C):
        lam = slab.lam[i]
        s = lam + 1j*omega
        dC0 = complex(dC_at_L[i])
        if loop_transit == 'unmodulated' and velocity_form == 'conservative':
            dC0 += (du/slab.u)*np.exp(-1j*k*slab.L)*C0_L[i]
        if loop_transit == 'unmodulated':
            def dC_loop(t):
                return np.exp(-s*t/slab.u)*dC0
        else:
            kP = k if velocity_form == 'conservative' else 0.
            kappa = omega/slab.u - k
            coeff = (du/slab.u)*(lam/slab.u + 1j*kP)*C0_L[i]*np.exp(-1j*k*slab.L)
            def _E(t):
                if abs(kappa) < 1e-15:
                    return np.asarray(t, dtype=complex)
                return np.expm1(1j*kappa*np.asarray(t, dtype=float))/(1j*kappa)
            def dC_loop(t):
                E = _E(t)
                return np.exp(-s*t/slab.u)*dC0 + coeff*np.exp(-s*t/slab.u)*E
        N_loop = _quadrature_1d(dC_loop, 0., ell)
        dC_ell = complex(dC_loop(ell))
        du_ell = 0. if loop_transit == 'unmodulated' else \
            du*np.exp(-1j*k*(slab.L+ell))
        C0_ell = C0_L[i]*np.exp(-lam*slab.tau)
        # D9: dF_i(ell) = u0 dC_loop(ell) for (A); includes du C0 for (P).
        if velocity_form == 'advective':
            dF_ell = slab.u*dC_ell
        else:
            dF_ell = slab.u*dC_ell + du_ell*C0_ell
        V_loop = 0.
        if velocity_form == 'advective' and loop_transit == 'modulated':
            a = lam/slab.u + 1j*k
            int_exp = ell if abs(a*ell) < 1e-12 else (1-np.exp(-a*ell))/a
            V_loop = du*np.exp(-1j*k*slab.L)*(lam/slab.u)*C0_L[i]*int_exp
        out[i] = [N_loop, dC_ell, dF_ell, V_loop]
    return out


def advective_velocity_work_core(slab: Slab, du: float, k: float) -> np.ndarray:
    """V_i^A(core) = -int_0^L du exp(-i k x) C0_i'(x) dx per family."""
    st = slab.steady()
    G, C = slab.G, slab.C
    mu, V, ref, c = st['mu'], st['V'], st['ref'], st['c']
    out = np.zeros(C, dtype=complex)
    for i in range(C):
        row = 2*G+i
        for j in range(mu.size):
            amp = c[j]*V[row, j]*mu[j]
            s = mu[j]-1j*k
            # int_0^L exp(-i k x) exp(mu_j (x - ref_j)) dx
            integral = np.exp(-mu[j]*ref[j])*(np.exp(s*slab.L)-1.0)/s
            out[i] -= du*amp*integral
    return out


def groups(med: dict) -> int:
    return np.atleast_1d(np.asarray(med['D'], dtype=float)).size


def _exp_avg(s: np.ndarray, xa: np.ndarray, xb: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Average of exp(s (x - ref)) over [xa, xb]: rows cells, columns modes."""
    xa = np.asarray(xa, dtype=float)[:, None]
    dx = (np.asarray(xb, dtype=float)[:, None]-xa)
    z = s[None, :]*dx
    small = np.abs(z) < 1e-8
    ratio = np.where(small, 1.0+z/2+z*z/6, np.expm1(np.where(small, 1.0, z))/np.where(small, 1.0, z))
    return np.exp(s[None, :]*(xa-ref[None, :]))*ratio


def _int_full(s: np.ndarray, L: float, ref: np.ndarray) -> np.ndarray:
    """int_0^L exp(s (x - ref)) dx per mode."""
    return _exp_avg(s, np.array([0.]), np.array([L]), ref)[0]*L


class Slab:
    """One uniform region [0, L]: medium dict (msrnoise keys D, v, sigma_a,
    nu_sigma_f, u, optional scatter S[g][h] (h into g) and chi_prompt),
    precursor families [{'beta', 'lambda', 'chi'?}], loop time tau (None:
    open inlet), return fraction r, faces bc = (left, right)."""

    def __init__(self, med: dict, pre: list[dict], L: float, tau, r: float = 1.0,
                 bc=('zero_flux', 'zero_flux')):
        self.med, self.pre, self.L, self.tau, self.r = med, pre, float(L), tau, float(r)
        self.bc = tuple(bc)
        self.G = G = groups(med)
        self.C = C = len(pre)
        self.n = 2*G+C
        self.u = float(med['u'])
        self.D = _vec(med['D'], G)
        self.nsf = _vec(med['nu_sigma_f'], G)
        self.chi_p = _vec(med.get('chi_prompt', 1.0), G)
        self.beta = np.array([_vec(p['beta'], G) for p in pre]).reshape(C, G)
        self.lam = np.array([float(p['lambda']) for p in pre])
        self.btot = self.beta.sum(axis=0) if C else np.zeros(G)
        self._steady = None

    # ------------------------------------------------------------ helpers
    def A(self, omega: float) -> np.ndarray:
        return ef.system_matrix(self.med, self.pre, 1.0, omega)

    def h(self, omega: float) -> np.ndarray:
        if self.tau is None:
            return np.zeros(self.C, dtype=complex)
        return self.r*np.exp(-(self.lam+1j*omega)*self.tau)

    def face_comp(self, side: int, g: int) -> int:
        return 2*g if self.bc[side] == 'zero_flux' else 2*g+1

    def _bc_rows(self, y0: np.ndarray, yL: np.ndarray, omega: float) -> np.ndarray:
        """The n boundary rows applied to (columns of) the states at 0 and L."""
        G, C = self.G, self.C
        rows = [y0[self.face_comp(0, g)] for g in range(G)]
        rows += [yL[self.face_comp(1, g)] for g in range(G)]
        hh = self.h(omega)
        rows += [y0[2*G+i]-hh[i]*yL[2*G+i] for i in range(C)]
        return np.array(rows)

    def _inlet_addition(self, omega: float, k: float, du: float,
                        velocity_form: str, loop_transit: str) -> np.ndarray:
        """q_in per family for the four combinations (D4, D5)."""
        C = self.C
        q = np.zeros(C, dtype=complex)
        if du == 0.:
            return q
        # Unmodulated with an open inlet: H_i(omega)=0 and C0_i(0)=0, so q_in=0
        # for both forms. Return exact zeros to avoid roundoff in the comparison.
        if loop_transit == 'unmodulated' and self.tau is None:
            return q
        if velocity_form == 'advective' and loop_transit == 'unmodulated':
            return q
        z0 = self.steady_points([0., self.L])
        G = self.G
        C0_0 = z0[2*G:2*G+C, 0]
        C0_L = z0[2*G:2*G+C, 1]
        last = np.exp(-1j*k*self.L)*C0_L
        u = self.u
        if velocity_form == 'conservative' and loop_transit == 'unmodulated':
            # Use C0(0) = H(0) C0(L) to avoid subtracting two independently
            # computed face values; this is the same D4 formula.
            h0 = self.r*np.exp(-self.lam*self.tau) if self.tau is not None else 0.
            h = self.h(omega)
            q = (du/u)*C0_L*(h*np.exp(-1j*k*self.L) - h0)
            return q
        # modulated: ell = u tau_L, kappa = omega/u - k, E(kappa)
        ell = u*self.tau
        kappa = omega/u - k
        e_loop = _loop_e(kappa, ell)
        dloop = np.exp(-(self.lam+1j*omega)*self.tau)
        h0 = self.r*np.exp(-self.lam*self.tau)
        if velocity_form == 'advective':
            lam_tot = self.lam/u
        else:
            lam_tot = self.lam/u + 1j*k
        q = self.r*(du/u)*lam_tot*last*dloop*e_loop
        if velocity_form == 'conservative':
            # Use C0(0) = H(0) C0(L) to avoid a second steady face value.
            q += (du/u)*(np.exp(-1j*k*(self.L+ell)) - 1.)*h0*C0_L
        return q

    # ------------------------------------------------------------ steady state
    def steady(self) -> dict:
        """Critical steady state (the medium's sigma_a must be critical):
        modes mu (n,), vectors V (n, n), anchors ref, coefficients c scaled
        to unit production."""
        if self._steady is not None:
            return self._steady
        A0 = self.A(0.)
        mu, V = np.linalg.eig(A0.astype(complex))
        ref = np.where(mu.real > 0, self.L, 0.)
        e0 = np.exp(mu*(0.-ref))
        eL = np.exp(mu*(self.L-ref))
        M = self._bc_rows(V*e0[None, :], V*eL[None, :], 0.)
        _, sv, vh = np.linalg.svd(M)
        c = vh[-1].conj()
        ints = _int_full(mu, self.L, ref)
        prod = sum(self.nsf[g]*np.sum(c*V[2*g]*ints) for g in range(self.G))
        c = c/prod
        self._steady = dict(mu=mu, V=V, ref=ref, c=c, sv=sv)
        return self._steady

    def steady_points(self, x) -> np.ndarray:
        """z_s at the points x: (n, nx), complex (imaginary part ~ roundoff)."""
        st = self.steady()
        x = np.atleast_1d(np.asarray(x, dtype=float))
        E = np.exp(st['mu'][None, :]*(x[:, None]-st['ref'][None, :]))
        return (st['V']@(st['c'][:, None]*E.T))

    def steady_cells(self, edges) -> np.ndarray:
        st = self.steady()
        e = np.asarray(edges, dtype=float)
        Av = _exp_avg(st['mu'], e[:-1], e[1:], st['ref'])
        return st['V']@(st['c'][:, None]*Av.T)

    # ------------------------------------------------------------ forcing
    def _mode_forcing(self, dsa, dnsf, du: float, velocity_form: str = 'advective',
                      k: float = 0.) -> np.ndarray:
        """f_j (n, n_modes): the derivative-row forcing amplitude of each
        steady mode (without the exp(-i k ref_j) factor). velocity_form
        and k (rad/cm) implement the conservative interior term of D1."""
        st = self.steady()
        G, C, n = self.G, self.C, self.n
        dsa, dnsf = _vec(dsa, G), _vec(dnsf, G)
        V, mu, c = st['V'], st['mu'], st['c']
        cons = velocity_form == 'conservative'
        F = np.zeros((n, n), dtype=complex)
        for j in range(n):
            phi = V[[2*g for g in range(G)], j]*c[j]
            fis = np.sum((1-self.btot)*dnsf*phi)
            for g in range(G):
                q = -dsa[g]*phi[g]+self.chi_p[g]*fis          # neutron source q_g
                F[2*g+1, j] = -q
            for i in range(C):
                C0ij = V[2*G+i, j]*c[j]                       # mode amplitude of C0_i
                dC0 = mu[j]*C0ij                              # mode derivative of C0_i
                S = np.sum(self.beta[i]*dnsf*phi)-du*dC0      # conservative-row source
                if cons:
                    S += 1j*k*du*C0ij                         # D1: S_C^P = S_C^A + i k du C0
                F[2*G+i, j] = S/self.u
        return F

    def propagating(self, omega: float, forcing: dict, k: float | None = None,
                    velocity_form: str = 'advective',
                    loop_transit: str = 'unmodulated') -> dict:
        """Exact response to dX exp(-i k x) (k default omega/u): returns a dict
        with callables at(x) -> (n, nx) state, cells(edges) -> (n, ncell)
        cell averages, source_cells(edges) -> (q (G, ncell), S_C (C, ncell)).
        velocity_form and loop_transit implement the four combinations of
        TASK-20261025-06 P1 (D1, D4, D5)."""
        st = self.steady()
        k = omega/self.u if k is None else float(k)
        G, C, n = self.G, self.C, self.n
        du = float(forcing.get('u', 0.))
        cons = velocity_form == 'conservative'
        mod = loop_transit == 'modulated'
        if mod and self.tau is None:
            raise ValueError("loop_transit='modulated' requires a loop")
        F = self._mode_forcing(forcing.get('sigma_a', 0.), forcing.get('nu_sigma_f', 0.),
                               du, velocity_form=velocity_form, k=k)
        s = st['mu']-1j*k
        ref_s = st['ref']
        F = F*np.exp(-1j*k*ref_s)[None, :]
        Aw = self.A(omega)
        a = np.empty((n, n), dtype=complex)
        for j in range(n):
            a[:, j] = np.linalg.solve(s[j]*np.eye(n)-Aw, F[:, j])
        kap, W = np.linalg.eig(Aw)
        refw = np.where(kap.real > 0, self.L, 0.)

        def part(x):
            E = np.exp(s[None, :]*(np.atleast_1d(x)[:, None]-ref_s[None, :]))
            return a@E.T
        M = self._bc_rows(W*np.exp(kap*(0.-refw))[None, :],
                          W*np.exp(kap*(self.L-refw))[None, :], omega)
        rhs = -self._bc_rows(part(0.)[:, 0], part(self.L)[:, 0], omega)
        # Inlet addition q_in of D4 (conservative face terms) and D5 (modulated
        # loop transit), from the steady state at the faces.
        q_in = self._inlet_addition(omega, k, du, velocity_form, loop_transit)
        for i in range(C):
            rhs[2*G+i] += q_in[i]
        d = np.linalg.solve(M, rhs)

        def at(x):
            x = np.atleast_1d(np.asarray(x, dtype=float))
            Eh = np.exp(kap[None, :]*(x[:, None]-refw[None, :]))
            return part(x)+W@(d[:, None]*Eh.T)

        def cells(edges):
            e = np.asarray(edges, dtype=float)
            Ap = _exp_avg(s, e[:-1], e[1:], ref_s)
            Ah = _exp_avg(kap, e[:-1], e[1:], refw)
            return a@Ap.T+W@(d[:, None]*Ah.T)

        def source_cells(edges):
            e = np.asarray(edges, dtype=float)
            Ap = _exp_avg(s, e[:-1], e[1:], ref_s)
            f = F@Ap.T                                   # (n, ncell) forcing averages
            q = -f[[2*g+1 for g in range(G)]]
            sc = f[2*G:2*G+C]*self.u
            return q, sc

        def source_points(x):
            x = np.atleast_1d(np.asarray(x, dtype=float))
            E = np.exp(s[None, :]*(x[:, None]-ref_s[None, :]))
            f = F@E.T
            return -f[[2*g+1 for g in range(G)]], f[2*G:2*G+C]*self.u
        return dict(at=at, cells=cells, source_cells=source_cells,
                    source_points=source_points, source_inlet=q_in, k=k)

    # ------------------------------------------------------------ source problems
    def uniform_source(self, omega: float, q=None, sc=None) -> dict:
        """Exact response to a uniform (constant) neutron source q (per group)
        and conservative precursor source sc (per family), any criticality."""
        G, C, n = self.G, self.C, self.n
        f = np.zeros(n, dtype=complex)
        if q is not None:
            f[[2*g+1 for g in range(G)]] = -np.broadcast_to(np.asarray(q, dtype=complex), (G,))
        if sc is not None:
            f[2*G:2*G+C] = np.asarray(sc, dtype=complex)/self.u
        Aw = self.A(omega)
        yp = np.linalg.solve(-Aw, f)                 # constant particular solution
        kap, W = np.linalg.eig(Aw)
        refw = np.where(kap.real > 0, self.L, 0.)
        M = self._bc_rows(W*np.exp(kap*(0.-refw))[None, :],
                          W*np.exp(kap*(self.L-refw))[None, :], omega)
        d = np.linalg.solve(M, -self._bc_rows(yp, yp, omega))

        def cells(edges):
            e = np.asarray(edges, dtype=float)
            Ah = _exp_avg(kap, e[:-1], e[1:], refw)
            return yp[:, None]+W@(d[:, None]*Ah.T)

        def at(x):
            x = np.atleast_1d(np.asarray(x, dtype=float))
            Eh = np.exp(kap[None, :]*(x[:, None]-refw[None, :]))
            return yp[:, None]+W@(d[:, None]*Eh.T)
        return dict(cells=cells, at=at)

    def point_source(self, omega: float, x0: float, *, group=None, family=None,
                     strength: complex = 1.0) -> dict:
        """Exact response to strength * delta(x - x0) in neutron group `group`
        or on the conservative precursor row of `family`, any criticality.
        Returns at(x, side='down') -> (n, nx); at x == x0 side 'down' is the
        state after the jump (x0+), 'up' the state before (x0-)."""
        G, C, n = self.G, self.C, self.n
        jump = np.zeros(n, dtype=complex)
        if group is not None:
            jump[2*group+1] = -strength
        else:
            jump[2*G+family] = strength/self.u
        Aw = self.A(omega)
        kap, W = np.linalg.eig(Aw)
        x0 = float(x0)
        refl = np.where(kap.real > 0, x0, 0.)
        refr = np.where(kap.real > 0, self.L, x0)
        BL = lambda x: W*np.exp(kap*(x-refl))[None, :]
        BR = lambda x: W*np.exp(kap*(x-refr))[None, :]
        Z = np.zeros((n, n), dtype=complex)
        # unknowns [d (left), e (right)]
        rows_bc = self._bc_rows(np.hstack([BL(0.), Z]), np.hstack([Z, BR(self.L)]), omega)
        rows_jump = np.hstack([-BL(x0), BR(x0)])
        M = np.vstack([rows_bc, rows_jump])
        rhs = np.concatenate([np.zeros(n, dtype=complex), jump])
        sol = np.linalg.solve(M, rhs)
        dl, dr = sol[:n], sol[n:]

        def at(x, side='down'):
            x = np.atleast_1d(np.asarray(x, dtype=float))
            out = np.empty((n, x.size), dtype=complex)
            for m, xq in enumerate(x):
                left = xq < x0 or (xq == x0 and side == 'up')
                out[:, m] = (BL(xq)@dl) if left else (BR(xq)@dr)
            return out
        return dict(at=at)


# ---------------------------------------------------------------- criticality

def _real_det(med: dict, pre: list[dict], L: float, tau, r: float, bc, omega=0.) -> float:
    """det of the steady boundary system on the single-shooting transfer
    matrix T = expm(A_0 L) (real at omega = 0)."""
    s = Slab(med, pre, L, tau, r, bc)
    T = sla.expm(s.A(0.).real*L)
    I = np.eye(s.n)
    M = s._bc_rows(I, T, 0.).real
    return float(np.linalg.det(M))


def critical(med: dict, pre: list[dict], L: float, tau, r: float, bc, *,
             key: str = 'sigma_a', guess: float, rel: float = 1e-3) -> float:
    """The critical value of med[key] (sigma_a or nu_sigma_f; one group, or a
    common factor for every group when the value is a list: returns the
    factor) near `guess` (a scalar value for one group, a factor otherwise):
    a sign change of _real_det bracketed in guess*(1 -+ rel), then brentq."""
    base = med[key]
    multi = not np.isscalar(base)

    def f(val):
        m = dict(med)
        m[key] = (list(np.asarray(base, dtype=float)*val) if multi else val)
        return _real_det(m, pre, L, tau, r, bc)
    lo, hi = guess*(1-rel), guess*(1+rel)
    flo, fhi = f(lo), f(hi)
    if flo*fhi > 0:
        raise ValueError('no sign change of the steady det in the bracket')
    return brentq(f, lo, hi, xtol=1e-17*abs(guess), rtol=4*np.finfo(float).eps, maxiter=400)


def wrap(phase: float) -> float:
    """phase mapped into [-2 pi, 0) (the ANE 90 display range)."""
    return -2*math.pi+((phase+2*math.pi) % (2*math.pi))


# ---------------------------------------------------------------- piecewise-uniform slabs
# (TASK-20261003-01 P3 repair, REV-906751b-01: the regions= path)
#
# The same eigen-mode method, region by region: in region r = [a_r, b_r]
# (its own medium; one salt speed u) the steady state is z_s = sum_j c_rj
# v_rj exp(mu_rj (x - ref_rj)) and the forced response is the particular
# solution of each mode plus the homogeneous modes of that region's
# A_omega; the whole state (phi_g, J_g, C_i) is continuous at every
# interface (J = +D phi', so the current, not the slope; C continuous at
# one u). The perturbation amplitudes are the same in every region, and
# exp(-i k x) is one wave over the whole slab (global x). The boundary
# rows are those of Slab, applied to the first region at x = 0 and the
# last at x = L; the unknowns are all regions' coefficients at once.

class Regions:
    """Piecewise-uniform slab: regions [(x0, x1, med)] tiling [0, L] in flow
    order (each med with its own D, v, sigma_a (critical), nu_sigma_f,
    scatter, chi_prompt; one u), precursor families, loop tau (None: open
    inlet), return fraction r, faces bc."""

    def __init__(self, regions: list, pre: list[dict], tau, r: float = 1.0,
                 bc=('zero_flux', 'zero_flux')):
        self.regions = [(float(a), float(b), med) for a, b, med in regions]
        self.parts = [Slab(med, pre, b-a, tau, r, bc) for a, b, med in self.regions]
        p0 = self.parts[0]
        self.G, self.C, self.n, self.u = p0.G, p0.C, p0.n, p0.u
        assert all(p.u == self.u and p.G == self.G for p in self.parts)
        for (a, b, _), (a2, _, _) in zip(self.regions[:-1], self.regions[1:]):
            assert a2 == b
        assert self.regions[0][0] == 0.
        self.tau = tau
        self.r = float(r)
        self.L = self.regions[-1][1]
        self.R = len(self.regions)
        self.bc, self.pre = tuple(bc), pre
        self._steady = None

    def _region_of(self, x: float) -> int:
        for r, (a, b, _) in enumerate(self.regions):
            if a <= x <= b:
                return r
        raise ValueError(x)

    def _inlet_addition(self, omega: float, k: float, du: float,
                        velocity_form: str, loop_transit: str) -> np.ndarray:
        """q_in per family for the whole piecewise slab (D4, D5)."""
        C = self.C
        q = np.zeros(C, dtype=complex)
        if du == 0.:
            return q
        if loop_transit == 'unmodulated' and self.tau is None:
            return q
        if velocity_form == 'advective' and loop_transit == 'unmodulated':
            return q
        z0 = self.steady_points([0., self.L])
        G = self.G
        C0_0 = z0[2*G:2*G+C, 0]
        C0_L = z0[2*G:2*G+C, 1]
        last = np.exp(-1j*k*self.L)*C0_L
        u = self.u
        if velocity_form == 'conservative' and loop_transit == 'unmodulated':
            p0 = self.parts[0]
            h0 = self.r*np.exp(-p0.lam*self.tau) if self.tau is not None else 0.
            h = p0.h(omega)
            q = (du/u)*C0_L*(h*np.exp(-1j*k*self.L) - h0)
            return q
        ell = u*self.tau
        kappa = omega/u - k
        e_loop = _loop_e(kappa, ell)
        dloop = np.exp(-(self.parts[0].lam+1j*omega)*self.tau)
        h0 = self.r*np.exp(-self.parts[0].lam*self.tau)
        if velocity_form == 'advective':
            lam_tot = self.parts[0].lam/u
        else:
            lam_tot = self.parts[0].lam/u + 1j*k
        q = self.r*(du/u)*lam_tot*last*dloop*e_loop
        if velocity_form == 'conservative':
            q += (du/u)*(np.exp(-1j*k*(self.L+ell)) - 1.)*h0*C0_L
        return q

    def _solve_global(self, basis, omega: float, part=None,
                      q_in=None) -> np.ndarray:
        """Rows: G faces at 0, G faces at L, C inlet rows, n continuity rows
        per interface; basis(r, x) (n, n) maps region r's coefficients to the
        state at x, part(r, x) (n,) a known particular state, q_in (C,) the
        D4/D5 inlet addition on the inlet rows. Returns the (n R) coefficients
        (the null vector when part is None)."""
        G, C, n, R = self.G, self.C, self.n, self.R
        p0 = self.parts[0]
        zero = lambda r, x: np.zeros(n, dtype=complex)
        pt = zero if part is None else part
        M = np.zeros((n*R, n*R), dtype=complex)
        rhs = np.zeros(n*R, dtype=complex)
        B0, BL = basis(0, 0.), basis(R-1, self.L)
        P0, PL = pt(0, 0.), pt(R-1, self.L)
        hh = p0.h(omega)
        row = 0
        for g in range(G):
            k = p0.face_comp(0, g)
            M[row, :n] = B0[k]
            rhs[row] = -P0[k]
            row += 1
        for g in range(G):
            k = p0.face_comp(1, g)
            M[row, (R-1)*n:] = BL[k]
            rhs[row] = -PL[k]
            row += 1
        for i in range(C):
            k = 2*G+i
            M[row, :n] += B0[k]
            M[row, (R-1)*n:] -= hh[i]*BL[k]
            rhs[row] = -(P0[k]-hh[i]*PL[k])
            if q_in is not None:
                rhs[row] += q_in[i]
            row += 1
        for r in range(R-1):
            b = self.regions[r][1]
            Br, Bn = basis(r, b), basis(r+1, b)
            Pr, Pn = pt(r, b), pt(r+1, b)
            for k in range(n):
                M[row, r*n:(r+1)*n] = Br[k]
                M[row, (r+1)*n:(r+2)*n] = -Bn[k]
                rhs[row] = -(Pr[k]-Pn[k])
                row += 1
        if part is None:
            _, sv, vh = np.linalg.svd(M)
            self._steady_sv = sv
            return vh[-1].conj()
        return np.linalg.solve(M, rhs)

    def _pieces(self, edges):
        """Per cell, the (region, xa, xb) pieces of that cell."""
        e = np.asarray(edges, dtype=float)
        out = []
        for xa, xb in zip(e[:-1], e[1:]):
            pcs = []
            for r, (a, b, _) in enumerate(self.regions):
                lo, hi = max(xa, a), min(xb, b)
                if hi > lo:
                    pcs.append((r, lo, hi))
            out.append(pcs)
        return out

    def _cell_avg(self, edges, terms) -> np.ndarray:
        """terms(r) -> (Mat (m, nmodes), s (nmodes,), ref (nmodes,)): the
        piecewise sum Mat @ exp(s (x - ref)); its exact cell averages."""
        e = np.asarray(edges, dtype=float)
        cols = []
        for (xa, xb), pcs in zip(zip(e[:-1], e[1:]), self._pieces(e)):
            tot = 0.
            for r, lo, hi in pcs:
                for Mat, s, ref in terms(r):
                    tot = tot+Mat@(_exp_avg(s, np.array([lo]), np.array([hi]), ref)[0]
                                   * (hi-lo))
            cols.append(tot/(xb-xa))
        return np.array(cols).T

    # ------------------------------------------------------------ steady state
    def steady(self) -> dict:
        if self._steady is not None:
            return self._steady
        mus, Vs, refs = [], [], []
        for (a, b, _), part in zip(self.regions, self.parts):
            mu, V = np.linalg.eig(part.A(0.).astype(complex))
            mus.append(mu)
            Vs.append(V)
            refs.append(np.where(mu.real > 0, b, a))
        basis = lambda r, x: Vs[r]*np.exp(mus[r]*(x-refs[r]))[None, :]
        c = self._solve_global(basis, 0.)
        n = self.n
        cs = [c[r*n:(r+1)*n] for r in range(self.R)]
        prod = 0.
        for r, ((a, b, _), part) in enumerate(zip(self.regions, self.parts)):
            ints = _exp_avg(mus[r], np.array([a]), np.array([b]), refs[r])[0]*(b-a)
            prod = prod+sum(part.nsf[g]*np.sum(cs[r]*Vs[r][2*g]*ints) for g in range(self.G))
        cs = [cr/prod for cr in cs]
        self._steady = dict(mu=mus, V=Vs, ref=refs, c=cs, sv=self._steady_sv)
        return self._steady

    def steady_points(self, x) -> np.ndarray:
        st = self.steady()
        x = np.atleast_1d(np.asarray(x, dtype=float))
        out = np.empty((self.n, x.size), dtype=complex)
        for m, xq in enumerate(x):
            r = self._region_of(xq)
            out[:, m] = st['V'][r]@(st['c'][r]*np.exp(st['mu'][r]*(xq-st['ref'][r])))
        return out

    def steady_cells(self, edges) -> np.ndarray:
        st = self.steady()
        return self._cell_avg(edges, lambda r: [(st['V'][r]*st['c'][r][None, :],
                                                 st['mu'][r], st['ref'][r])])

    # ------------------------------------------------------------ forcing
    def propagating(self, omega: float, forcing: dict, k: float | None = None,
                    velocity_form: str = 'advective',
                    loop_transit: str = 'unmodulated') -> dict:
        """As Slab.propagating, on the regions (the amplitudes the same in
        every region; one wave exp(-i k x) in global x)."""
        st = self.steady()
        k = omega/self.u if k is None else float(k)
        G, C, n, R = self.G, self.C, self.n, self.R
        dsa = _vec(forcing.get('sigma_a', 0.), G)
        dnsf = _vec(forcing.get('nu_sigma_f', 0.), G)
        du = float(forcing.get('u', 0.))
        cons = velocity_form == 'conservative'
        mod = loop_transit == 'modulated'
        if mod and self.tau is None:
            raise ValueError("loop_transit='modulated' requires a loop")
        Fs, ss, As, kaps, Ws, refws = [], [], [], [], [], []
        for r, ((a, b, _), part) in enumerate(zip(self.regions, self.parts)):
            V, mu, c = st['V'][r], st['mu'][r], st['c'][r]
            F = np.zeros((n, n), dtype=complex)
            for j in range(n):
                phi = V[[2*g for g in range(G)], j]*c[j]
                fis = np.sum((1-part.btot)*dnsf*phi)       # fissioning group's beta
                for g in range(G):
                    F[2*g+1, j] = -(-dsa[g]*phi[g]+part.chi_p[g]*fis)
                for i in range(C):
                    C0ij = V[2*G+i, j]*c[j]
                    dC0 = mu[j]*C0ij
                    S = np.sum(part.beta[i]*dnsf*phi)-du*dC0
                    if cons:
                        S += 1j*k*du*C0ij
                    F[2*G+i, j] = S/self.u
            F = F*np.exp(-1j*k*st['ref'][r])[None, :]
            s = mu-1j*k
            Aw = part.A(omega)
            Am = np.empty((n, n), dtype=complex)
            for j in range(n):
                Am[:, j] = np.linalg.solve(s[j]*np.eye(n)-Aw, F[:, j])
            kap, W = np.linalg.eig(Aw)
            Fs.append(F)
            ss.append(s)
            As.append(Am)
            kaps.append(kap)
            Ws.append(W)
            refws.append(np.where(kap.real > 0, b, a))
        refs = st['ref']
        part_at = lambda r, x: As[r]@np.exp(ss[r]*(x-refs[r]))
        basis = lambda r, x: Ws[r]*np.exp(kaps[r]*(x-refws[r]))[None, :]
        # Inlet addition q_in for the whole slab from the steady state faces.
        q_in = self._inlet_addition(omega, k, du, velocity_form, loop_transit)
        d = self._solve_global(basis, omega, part_at, q_in=q_in)
        ds = [d[r*n:(r+1)*n] for r in range(R)]

        def at(x):
            x = np.atleast_1d(np.asarray(x, dtype=float))
            out = np.empty((n, x.size), dtype=complex)
            for m, xq in enumerate(x):
                r = self._region_of(xq)
                out[:, m] = part_at(r, xq)+basis(r, xq)@ds[r]
            return out

        def cells(edges):
            return self._cell_avg(edges, lambda r: [(As[r], ss[r], refs[r]),
                                                    (Ws[r]*ds[r][None, :], kaps[r], refws[r])])

        def source_cells(edges):
            f = self._cell_avg(edges, lambda r: [(Fs[r], ss[r], refs[r])])
            return -f[[2*g+1 for g in range(G)]], f[2*G:2*G+C]*self.u
        return dict(at=at, cells=cells, source_cells=source_cells,
                    source_inlet=q_in, k=k)


def _regions_det(regions: list, pre: list[dict], tau, r: float, bc, f: float) -> float:
    """det of the steady boundary system with every region's sigma_a scaled by
    f, on the single-shooting transfer matrix (product of the regions'
    expm(A_0 L_r)); real."""
    T = None
    for a, b, med in regions:
        E = sla.expm(ef.system_matrix(med, pre, f, 0.).real*(float(b)-float(a)))
        T = E if T is None else E@T
    s = Slab(regions[0][2], pre, regions[-1][1], tau, r, bc)
    M = s._bc_rows(np.eye(s.n), T, 0.).real
    return float(np.linalg.det(M))


def critical_regions(regions: list, pre: list[dict], tau, r: float, bc, *,
                     guess: float, rel: float = 1e-3) -> float:
    """The common factor f of every region's (and group's) sigma_a at which
    _regions_det changes sign within guess*(1 -+ rel) (brentq)."""
    fn = lambda f: _regions_det(regions, pre, tau, r, bc, f)
    lo, hi = guess*(1-rel), guess*(1+rel)
    if fn(lo)*fn(hi) > 0:
        raise ValueError('no sign change of the steady det in the bracket')
    return brentq(fn, lo, hi, xtol=1e-17*abs(guess), rtol=4*np.finfo(float).eps,
                  maxiter=400)


def det_roots(det, lo: float, hi: float, n: int = 2000) -> list[float]:
    """Every sign change of det(f) on a uniform grid of n cells in [lo, hi],
    refined by brentq; descending (the largest first)."""
    fs = np.linspace(lo, hi, n+1)
    vals = [det(f) for f in fs]
    roots = []
    for a, b, va, vb in zip(fs[:-1], fs[1:], vals[:-1], vals[1:]):
        if va == 0.:
            roots.append(float(a))
        elif va*vb < 0:
            roots.append(brentq(det, a, b, xtol=1e-17*abs(b), rtol=4*np.finfo(float).eps,
                                maxiter=400))
    return sorted(roots, reverse=True)


# ---------------------------------------------------------------- S021 media (TASK-20261003-01 P4b)
#
# The two-group media of Jonsson & Pazsit, ANE 38:1238 (2011) (S021: thorium,
# BWR, fast; Table 1 and the msrnoise mapping in tests/exact_ms_2g.py, whose
# table and builders need no mpmath). Their zero-flux slabs span e^30, e^142
# and e^220 over the fastest mode, so the single-shooting determinant of
# critical() (expm(A_0 L) in double) is useless on the BWR and the fast
# system. critical_anchored() finds the root on the determinant of the
# ANCHORED steady boundary system instead (the same modes as Slab.steady,
# each anchored at the end toward which it decays): well conditioned in
# double however long the slab. For a sign that is continuous in the
# scanned value the basis is made real and canonical: modes sorted by
# (Re, Im), a real mode's vector scaled to phi_2 = 1, a conjugate pair
# replaced by the real and imaginary parts of the member with Im > 0 (its
# vector scaled to phi_2 = 1). This assumes that phi_2 of every mode is
# nonzero (true of the S021 structure: phi_2 = 1 in the explicit vectors of
# tests/exact_ms_2g.py) and that no two modes swap places in that order
# within the bracket (asserted: a swap would show as a sign flip of the
# reordering parity, so the order of the bracket ends is compared).


def s021_slab(name: str, u: float, nsf: float, *, f: float = 1.0, tau='loop',
              bc=('zero_flux', 'zero_flux')) -> Slab:
    """Slab of S021 system `name` at fuel speed u, thermal nu_sigma_f nsf and
    common sigma_a factor f (loop L/u, r = 1 by default; tau=None open)."""
    t = _ms2g.doubles(name)
    if tau == 'loop':
        tau = _ms2g.loop_time(name, u)
    return Slab(_ms2g.s021_medium(name, u, nsf, f), _ms2g.s021_precursors(name),
                t['H'], tau, 1.0, bc)


def _canonical_modes(A0: np.ndarray) -> tuple:
    """(order key, [(kind, eigenvalue, canonical vector)]) of a real steady
    matrix (kind 'real' or 'pair'): see the comment above."""
    mu, V = np.linalg.eig(A0)
    idx = sorted(range(mu.size), key=lambda j: (round(float(mu[j].real), 12),
                                                float(mu[j].imag)))
    cols, key = [], []
    skip = set()
    for j in idx:
        if j in skip:
            continue
        m = mu[j]
        if abs(m.imag) <= 1e-12*max(1., abs(m)):
            v = V[:, j].real/V[2, j].real
            cols.append(('real', m.real, v))
            key.append('r')
        else:
            if m.imag < 0:
                continue
            k = min((q for q in range(mu.size) if q not in skip and q != j),
                    key=lambda q: abs(mu[q]-np.conj(m)))
            skip.add(k)
            v = V[:, j]/V[2, j]
            cols.append(('pair', m, v))
            key.append('p')
    return tuple(key), cols


def anchored_det(slab: Slab) -> tuple:
    """(det, order key) of the real anchored steady boundary system of a
    Slab (see the comment above)."""
    A0 = slab.A(0.).real
    key, cols = _canonical_modes(A0)
    L, n = slab.L, slab.n
    y0, yL = np.zeros((n, n)), np.zeros((n, n))
    c = 0
    for kind, m, v in cols:
        if kind == 'real':
            ref = L if m > 0 else 0.
            y0[:, c] = v*np.exp(m*(0.-ref))
            yL[:, c] = v*np.exp(m*(L-ref))
            c += 1
        else:
            ref = L if m.real > 0 else 0.
            e0, eL = v*np.exp(m*(0.-ref)), v*np.exp(m*(L-ref))
            y0[:, c], y0[:, c+1] = e0.real, e0.imag
            yL[:, c], yL[:, c+1] = eL.real, eL.imag
            c += 2
    M = slab._bc_rows(y0, yL, 0.).real
    return float(np.linalg.det(M)), key


def critical_anchored(build, guess: float, rel: float = 1e-3) -> float:
    """Root of anchored_det(build(val)) within guess*(1 -+ rel) (brentq);
    build(val) -> Slab. ValueError without a sign change; AssertionError
    when the mode order key differs between the bracket ends."""
    lo, hi = guess*(1-rel), guess*(1+rel)
    (dlo, klo), (dhi, khi) = anchored_det(build(lo)), anchored_det(build(hi))
    assert klo == khi, (klo, khi)
    if dlo*dhi > 0:
        raise ValueError('no sign change of the anchored steady det in the bracket')
    return brentq(lambda v: anchored_det(build(v))[0], lo, hi, xtol=1e-17*abs(guess),
                  rtol=4*np.finfo(float).eps, maxiter=400)

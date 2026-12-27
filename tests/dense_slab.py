"""A small second solver for a slab of flowing fuel, for the tests.

Written from the equations of the manual (chapters 2 to 4) with dense
matrices and explicit loops, and without a solver of the package. State of
the finite-volume form: phi_1..phi_G, C_1..C_I, each over the cells. State of
the differential form: phi_1..phi_G, J_1..J_G, C_1..C_I with J = +D phi'.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.linalg import expm
from scipy.optimize import brentq


@dataclass(frozen=True)
class Data:
    """Group constants of a uniform medium; scatter[to, from], beta[family,
    fissioning group], chi_d[family, group of birth]."""
    D: np.ndarray
    v: np.ndarray
    sa: np.ndarray
    nsf: np.ndarray
    scatter: np.ndarray
    chi_p: np.ndarray
    beta: np.ndarray
    lam: np.ndarray
    chi_d: np.ndarray
    u: float

    @property
    def G(self):
        return self.D.size

    @property
    def C(self):
        return self.lam.size

    def medium(self) -> dict:
        """The same constants as the package's medium."""
        if self.G == 1:
            return dict(D=float(self.D[0]), v=float(self.v[0]), sigma_a=float(self.sa[0]),
                        nu_sigma_f=float(self.nsf[0]), u=self.u)
        return dict(D=self.D.copy(), v=self.v.copy(), sigma_a=self.sa.copy(),
                    nu_sigma_f=self.nsf.copy(), scatter=self.scatter.copy(),
                    chi_prompt=self.chi_p.copy(), u=self.u)

    def precursors(self) -> list:
        if self.G == 1:
            return [{'beta': float(b[0]), 'lambda': float(l)}
                    for b, l in zip(self.beta, self.lam)]
        return [{'beta': b.copy(), 'lambda': float(l), 'chi': c.copy()}
                for b, l, c in zip(self.beta, self.lam, self.chi_d)]


def one_group(u=20.0) -> Data:
    return Data(D=np.array([1.7]), v=np.array([3.0e5]), sa=np.array([0.011]),
                nsf=np.array([0.0115]), scatter=np.zeros((1, 1)), chi_p=np.ones(1),
                beta=np.array([[0.0021], [0.0044]]), lam=np.array([0.05, 0.6]),
                chi_d=np.ones((2, 1)), u=u)


def two_groups(u=20.0) -> Data:
    """Upscatter, prompt births in both groups, delayed spectra unlike the
    prompt one, and delayed fractions that depend on the fissioning group: an
    exchanged index changes every result."""
    return Data(D=np.array([1.4, 0.6]), v=np.array([1.2e7, 4.0e5]),
                sa=np.array([0.004, 0.02]), nsf=np.array([0.003, 0.0225]),
                scatter=np.array([[0.0, 0.0015], [0.012, 0.0]]),
                chi_p=np.array([0.9, 0.1]),
                beta=np.array([[0.0030, 0.0018], [0.0052, 0.0041]]),
                lam=np.array([0.05, 0.6]),
                chi_d=np.array([[0.4, 0.6], [0.75, 0.25]]), u=u)


def loop_factor(lam, s, loop_time, back):
    """Inlet over outlet concentration; an open inlet for loop_time None."""
    return 0.0 if loop_time is None else back*np.exp(-(lam+s)*loop_time)


def local_block(d: Data, s) -> np.ndarray:
    """Loss minus prompt births and in-scattering, without leakage."""
    a = np.zeros((d.G, d.G), dtype=complex)
    for g in range(d.G):
        a[g, g] += s/d.v[g]+d.sa[g]
        for h in range(d.G):
            if h != g:
                a[g, g] += d.scatter[h, g]
                a[g, h] -= d.scatter[g, h]
            a[g, h] -= d.chi_p[g]*(1.0-sum(d.beta[:, h]))*d.nsf[h]
    return a


def fv_matrix(d: Data, dx, omega, loop_time=None, back=1.0,
              faces=('reflecting', 'reflecting')) -> np.ndarray:
    """The dense finite-volume matrix on cells of width dx."""
    dx = np.asarray(dx, dtype=float)
    n, s = dx.size, 1j*omega
    a = np.zeros(((d.G+d.C)*n,)*2, dtype=complex)
    local = local_block(d, s)
    for j in range(n):
        for g in range(d.G):
            for h in range(d.G):
                a[g*n+j, h*n+j] += local[g, h]
            for m in (j-1, j+1):
                if 0 <= m < n:
                    c = 2*d.D[g]/(dx[j]+dx[m])/dx[j]
                    a[g*n+j, g*n+j] += c
                    a[g*n+j, g*n+m] -= c
            for f in range(d.C):
                a[g*n+j, (d.G+f)*n+j] -= d.chi_d[f, g]*d.lam[f]
        for f in range(d.C):
            row = (d.G+f)*n+j
            a[row, row] += d.lam[f]+s+d.u/dx[j]
            if j:
                a[row, row-1] -= d.u/dx[j]
            else:
                a[row, row+n-1] -= d.u/dx[0]*loop_factor(d.lam[f], s, loop_time, back)
            for h in range(d.G):
                a[row, h*n+j] -= d.beta[f, h]*d.nsf[h]
    for face, j in zip(faces, (0, n-1)):
        if face == 'zero_flux':
            for g in range(d.G):
                a[g*n+j, g*n+j] += 2*d.D[g]/dx[j]**2
    return a


def ode_matrix(d: Data, omega) -> np.ndarray:
    """y' = A y for y = (phi, J, C)."""
    G, C, s = d.G, d.C, 1j*omega
    a = np.zeros((2*G+C,)*2, dtype=complex)
    a[:G, G:2*G] = np.diag(1/d.D)
    a[G:2*G, :G] = local_block(d, s)
    a[G:2*G, 2*G:] = -(d.chi_d*d.lam[:, None]).T
    a[2*G:, :G] = d.beta*d.nsf/d.u
    a[2*G:, 2*G:] = -np.diag(d.lam+s)/d.u
    return a


def face_rows(d: Data, omega, loop_time, back, faces):
    """(P, Q) of the conditions P y(0) + Q y(L) = 0."""
    G, C = d.G, d.C
    N = 2*G+C
    P, Q = np.zeros((N, N), dtype=complex), np.zeros((N, N), dtype=complex)
    for g in range(G):
        P[g, g+(G if faces[0] == 'reflecting' else 0)] = 1
        Q[G+g, g+(G if faces[1] == 'reflecting' else 0)] = 1
    for f in range(C):
        P[2*G+f, 2*G+f] = 1
        Q[2*G+f, 2*G+f] = -loop_factor(d.lam[f], 1j*omega, loop_time, back)
    return P, Q


def critical(d: Data, length, loop_time=None, back=1.0,
             faces=('reflecting', 'reflecting'), bracket=(0.7, 1.3), change='sa') -> Data:
    """The medium with its absorption (change='sa') multiplied by the largest
    factor in the bracket that gives a steady state, or with its production
    ('nsf') multiplied by the smallest one."""
    P, Q = face_rows(d, 0.0, loop_time, back, faces)

    def det(c):
        return np.linalg.det(P+Q@expm(ode_matrix(replace(d, **{change: c*getattr(d, change)}), 0.0)
                                    *length)).real
    lo, hi = bracket if change == 'nsf' else bracket[::-1]
    grid = np.linspace(lo, hi, 241)
    val = [det(c) for c in grid]
    for a, b, va, vb in zip(grid[:-1], grid[1:], val[:-1], val[1:]):
        if va*vb < 0:
            c = brentq(det, min(a, b), max(a, b), xtol=1e-15, rtol=1e-14)
            return replace(d, **{change: c*getattr(d, change)})
    raise ValueError('no critical factor in the bracket')


def steady_start(d: Data, length, loop_time=None, back=1.0,
                 faces=('reflecting', 'reflecting')) -> np.ndarray:
    """y(0) of the steady state, scaled to unit production over the slab.

    One matrix exponential spans the slab, so its growing solutions multiply
    the roundoff: the conditions at the faces hold to 2e-12 of the state for
    ``two_groups`` at 50 cm, to 6e-10 at 80 cm, and to 2e-4 at 150 cm. A state
    that misses them by more than 1e-9 is refused, as is a medium that is not
    critical."""
    P, Q = face_rows(d, 0.0, loop_time, back, faces)
    A = ode_matrix(d, 0.0)
    across = expm(A*length)
    y0 = np.linalg.svd(P+Q@across)[2][-1].conj()
    missed = np.max(np.abs(P@y0+Q@(across@y0)))/max(np.max(np.abs(y0)), np.max(np.abs(across@y0)))
    if missed > 1e-9:
        raise ValueError(f'the steady state misses its face conditions by {missed:.1e}: slab too long, or not critical')
    phi = cell_averages(A, y0, np.array([length]))[:d.G, 0]
    return (y0/np.sum(d.nsf*phi)/length).real


def cell_averages(A, y0, dx) -> np.ndarray:
    """Averages over consecutive cells of the solution of y' = A y."""
    N = A.shape[0]
    big = np.zeros((2*N, 2*N), dtype=complex)
    big[:N, :N] = A
    big[N:, :N] = np.eye(N)
    out, y = np.empty((N, len(dx)), dtype=complex), np.asarray(y0, dtype=complex)
    step = {h: expm(big*h) for h in set(np.asarray(dx, dtype=float).tolist())}
    for j, h in enumerate(dx):
        e = step[float(h)]
        out[:, j] = e[N:, :N]@y/h
        y = e[:N, :N]@y
    return out


def forced_averages(d: Data, B, y_static, omega, k, length, dx, loop_time=None, back=1.0,
                    faces=('reflecting', 'reflecting')) -> np.ndarray:
    """Cell averages of the response to the forcing exp(-i k x) B y_static(x),
    B in the rows of y' = A y + B exp(-i k x) y_static."""
    N = 2*d.G+d.C
    big = np.zeros((2*N, 2*N), dtype=complex)
    big[:N, :N] = ode_matrix(d, omega)
    big[:N, N:] = B
    big[N:, N:] = ode_matrix(d, 0.0)-1j*k*np.eye(N)
    P, Q = face_rows(d, omega, loop_time, back, faces)
    e = expm(big*length)
    start = np.linalg.solve(P+Q@e[:N, :N], -Q@(e[:N, N:]@y_static))
    return cell_averages(big, np.concatenate([start, y_static]), dx)[:N]


def green_at_rest(d: Data, length, x, x0, omega, faces) -> np.ndarray:
    """Flux [group, source group] at x from unit point sources at x0 with fuel
    at rest, from the square root of D^-1 (loss - births); the same face at
    both ends."""
    s = 1j*omega
    M = local_block(d, s)
    for f in range(d.C):
        M -= d.lam[f]/(d.lam[f]+s)*np.outer(d.chi_d[f], d.beta[f]*d.nsf)
    square, vec = np.linalg.eig(M/d.D[:, None])
    k = np.sqrt(square.astype(complex))
    lo, hi = min(x, x0), max(x, x0)
    sign = -1 if faces == 'zero_flux' else 1        # sinh or cosh, without overflow
    g = (np.exp(-k*(hi-lo))*(1+sign*np.exp(-2*k*lo))*(1+sign*np.exp(-2*k*(length-hi)))
         / (2*k*(1-np.exp(-2*k*length))))
    return vec@np.diag(g)@np.linalg.inv(vec)/d.D[None, :]


def fission_matrices(d: Data, n: int, length: float, faces=('reflecting', 'zero_flux')) -> dict:
    """The exact fission matrices of a slab at rest, on the n cells themselves.

    Births of type h (0 prompt, f delayed) in cell b have the spectrum chi_h.
    With R(s) = (s/v + A)^-1, A the loss without births, the production of
    type i in cell b' per birth is sum_g nu_i,g R[(g, b'), (chi_h, b)].
    Returns G (moment, i, h, dest, born) for the moments 0 to 2 of the time,
    ``absorbed`` (moment, h, dest, born), ``transfer(s)`` (i, h, dest, born),
    the steady births x (type, cell), k, and the importance psi, with
    sum x = 1 and sum psi x = 1."""
    quiet = replace(d, nsf=0*d.nsf, u=0.0)
    loss = fv_matrix(quiet, np.full(n, length/n), 0.0, faces=faces)[:d.G*n, :d.G*n].real
    inv_v = np.repeat(1/d.v, n)
    spectra = np.vstack([d.chi_p, d.chi_d])
    births = np.array([np.kron(c[:, None], np.eye(n)) for c in spectra])
    share = np.vstack([1-d.beta.sum(axis=0), d.beta])*d.nsf
    yields = np.array([np.kron(y, np.eye(n)) for y in share])
    absorb = np.kron(d.sa, np.eye(n))

    def fold(left, resolvent):
        return np.einsum('...dx,xy,hyb->...hdb', left, resolvent, births)

    R = np.linalg.inv(loss)
    powers = [R, R@(inv_v[:, None]*R), 2*R@(inv_v[:, None]*R)@(inv_v[:, None]*R)]
    G = np.array([fold(yields, p) for p in powers])
    types = d.C+1
    full = G[0].transpose(0, 2, 1, 3).reshape(types*n, types*n)
    val, right = np.linalg.eig(full)
    top = np.argmax(val.real)
    x = np.abs(right[:, top].real)
    val2, left = np.linalg.eig(full.T)
    psi = np.abs(left[:, np.argmax(val2.real)].real)
    x = x/x.sum()
    return dict(G=G, absorbed=np.array([fold(absorb, p) for p in powers]), k=val[top].real,
                x=x.reshape(types, n), psi=(psi/(psi@x)).reshape(types, n),
                transfer=lambda s: fold(yields, np.linalg.inv(np.diag(s*inv_v)+loss)))


def time_transform(m0, m1, m2, s) -> np.ndarray:
    """The transform of the time from birth to fission with the given moments,
    element by element: two exponentials for a relative variance of 1 or more,
    a gamma law below."""
    T, c2 = m1/m0, m0*m2/m1**2-1
    out = np.empty(np.shape(T), dtype=complex)
    for i in np.ndindex(out.shape):
        t, c = T[i], c2[i]
        if c >= 1:
            root = np.sqrt((c-1)/(c+1))
            out[i] = sum(p/(1+s*t/(2*p)) for p in ((1+root)/2, (1-root)/2))
        else:
            out[i] = np.exp(-np.log(1+s*t*c)/c)
    return out


def decay_factors(lam, s) -> np.ndarray:
    """1 for prompt births, lambda/(lambda + s) for each family."""
    return np.concatenate([[1.0], lam/(lam+s)])


def plug_emission(t, lam, s, loop_time, back) -> np.ndarray:
    """Decays in cell ``out`` per precursor made evenly in cell ``made`` of a
    channel, E[out, made](s): t the transit time of each cell, ``back`` the
    share that returns after the loop time. Decays after the transit from cell
    to cell, and after any number of passes through the loop."""
    a, n = lam+s, len(t)

    def phi1(z):
        return (1-np.exp(-z))/z

    turn = back*np.exp(-a*(t.sum()+loop_time))
    out_of = np.empty((n, n), dtype=complex)
    for made in range(n):
        for out in range(n):
            between = t[made+1:out].sum() if out > made else t[made+1:].sum()+loop_time+t[:out].sum()
            one = phi1(a*t[made])*np.exp(-a*between)*lam*t[out]*phi1(a*t[out])
            out_of[out, made] = (one if out > made else back*one)/(1-turn)
            if made == out:
                out_of[out, made] += lam*t[out]*(a*t[out]-1+np.exp(-a*t[out]))/(a*t[out])**2
    return out_of


def generation_matrix(M, x, k, lam, s, resolved=False) -> np.ndarray:
    """K[(i, dest), (h, born)](s) from M (moment, i, h, dest, born) per source
    neutron and the births x (type, cell): the matrix per birth over k, the
    decay factor of the type produced, and the time distribution of that type
    (of the birth type as well, if resolved)."""
    types, n = x.shape
    out = np.empty((types, n, types, n), dtype=complex)
    for i in range(types):
        shared = time_transform(*M[:, i].sum(axis=1), s)
        for h in range(types):
            F = time_transform(*M[:, i, h], s) if resolved else shared
            out[i, :, h] = decay_factors(lam, s)[i]/k*M[0, i, h]/x[h]*F
    return out.reshape(types*n, types*n)


def relative_difference(a, b) -> float:
    """Largest difference over the largest absolute value of the reference b."""
    a, b = np.asarray(a), np.asarray(b)
    assert a.shape == b.shape
    return float(np.max(np.abs(a-b))/np.max(np.abs(b)))

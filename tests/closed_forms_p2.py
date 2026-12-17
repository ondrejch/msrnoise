"""Independent closed-form Green's functions for the TASK-20261003-01 P2
tests (test helper, not a test module; written by the test author from the
sources, no msrnoise code imported or reproduced).

Coordinates are msrnoise's: x in [0, H] (the literature's centred x_lit =
x - H/2), zero flux at x = 0 and x = H, exp(+i omega t), s = i omega.

Every Green's function here is built from one scalar kernel, the solution
of

    g'' - mu g = delta(x - x0),  g(0) = g(H) = 0,
    g = -sinh(k x<) sinh(k (H - x>)) / (k sinh(k H)),  k = sqrt(mu),

evaluated in the overflow-free form
    g = -exp(-k |x - x0|) (1 - e^{-2 k x<}) (1 - e^{-2 k (H - x>)})
        / (2 k (1 - e^{-2 k H})),   Re k >= 0
(its jump [g'] = 1 at x0 follows from sinh(a) cosh(b) + cosh(a) sinh(b) =
sinh(a + b)). And from W, the response to a unit uniform source,
    W'' - mu W = 1,  W(0) = W(H) = 0,
    W = (cosh(k (x - H/2)) / cosh(k H/2) - 1) / mu,
    int_0^H W dx = (2 tanh(k H/2)/k - H) / mu.

* B1 (lecture Eq. (8.85), static fuel, one delayed group eliminated):
  G'' + B^2 G = delta, D B^2 = nu_sigma_f - Sigma_a - s/v
  - s beta nu_sigma_f/(lambda + s): the grad2 form; mu = -B^2.
* B2 (lecture Eq. (8.80), u = infinity): G'' + B^2 G + (eta/T) int G dx'
  = delta, B^2 = ((1 - beta) nu_sigma_f - Sigma_a - s/v)/D (8.78), eta =
  lambda beta nu_sigma_f/(D (lambda + s)) (8.79), T = L + H. With I(x0) =
  int G dx', G = g + c W and c = -(eta/T) I; int g dx' = W(x0) (the kernel
  applied to the unit source, g symmetric), so I = W(x0)/(1 + (eta/T) I_W):
      G = g(x, x0) - (eta/T) W(x) W(x0) / (1 + (eta/T) int W).
  (The test author's own solution of (8.80); P1's fixture evaluates the
  printed (8.81)-(8.83) and a quadrature solution at 40 digits, which
  this agrees with.)
* B2 with a precursor point source (u = infinity): a source S delta(x -
  x0) on the conservative precursor row u C' + (lambda + s) C = beta
  nu_sigma_f phi + S delta raises the circulating (uniform) precursor
  density by S/((lambda + s) T), independent of x0, so the neutron
  balance D phi'' + D B^2 phi + (lambda/(lambda + s)) C = 0 gives, in the
  msrnoise sign (response phi to the source),
      phi = c W(x) / (1 + (eta/T) int W),  c = -lambda S/((lambda + s) T D).
* B5 (SSM 2013:04 ch. 2, two groups, static fuel, all fission into the
  fast group, precursors eliminated: nu_sigma_f,i(omega) = nu_sigma_f,i red,
  red = 1 - beta s/(lambda + s)): the D-form Green's matrix, columns j,
      D1 G1'' - S1 G1 + n2 G2 = delta_1j delta,
      D2 G2'' + Sigma_R G1 - S2 G2 = delta_2j delta,
  S1 = Sigma_a1 + Sigma_R + s/v1 - nu_sigma_f1 red, S2 = Sigma_a2 + s/v2,
  n2 = nu_sigma_f2 red, i.e. G'' = K G + diag(1/D) e_j delta with K =
  [[S1/D1, -n2/D1], [-Sigma_R/D2, S2/D2]]; diagonalizing K = V diag(mu)
  V^-1, G = V diag(g_mu(x, x0)) V^-1 diag(1/D1, 1/D2). (Not the
  factorized (34)-(40) of msrnoise.literature; P1's fixture holds the same
  matrix by 300-digit shooting, which this agrees with.)

Normalizations: grad2 (each neutron row divided by its D) and D (the
equation multiplied by D): G_grad2[i, j] = G_D[i, j] D_j; the msrnoise
response to a unit point-source density in group j is -G_D[:, j].
"""
from __future__ import annotations

import numpy as np


def _k(mu):
    k = np.sqrt(np.asarray(mu, dtype=complex))
    return np.where(k.real < 0, -k, k)


def kernel(x, x0, mu, H: float):
    """g'' - mu g = delta(x - x0), g(0) = g(H) = 0 (broadcasts)."""
    x, x0 = np.asarray(x, dtype=float), np.asarray(x0, dtype=float)
    k = _k(mu)
    lo, hi = np.minimum(x, x0), np.maximum(x, x0)
    return (-np.exp(-k*(hi-lo))*(1-np.exp(-2*k*lo))*(1-np.exp(-2*k*(H-hi)))
            / (2*k*(1-np.exp(-2*k*H))))


def unit_response(x, mu, H: float):
    """W'' - mu W = 1, W(0) = W(H) = 0."""
    x = np.asarray(x, dtype=float)
    k = _k(mu)
    d = np.abs(x-H/2)
    ratio = (np.exp(k*(d-H/2))+np.exp(-k*(d+H/2)))/(1+np.exp(-k*H))
    return (ratio-1)/mu


def unit_response_integral(mu, H: float):
    k = _k(mu)
    tanh = (1-np.exp(-k*H))/(1+np.exp(-k*H))
    return (2*tanh/k-H)/mu


def b1_buckling2(omega, *, D, sigma_a, nu_sigma_f, beta, lam, v):
    s = 1j*omega
    return (nu_sigma_f-sigma_a-s/v-s*beta*nu_sigma_f/(lam+s))/D


def b1_green_grad2(x, x0, omega, *, H, D, sigma_a, nu_sigma_f, beta, lam, v):
    return kernel(x, x0, -b1_buckling2(omega, D=D, sigma_a=sigma_a,
                                       nu_sigma_f=nu_sigma_f, beta=beta,
                                       lam=lam, v=v), H)


def _b2_parts(omega, *, D, sigma_a, nu_sigma_f, beta, lam, v):
    s = 1j*omega
    B2 = ((1-beta)*nu_sigma_f-sigma_a-s/v)/D
    eta = lam*beta*nu_sigma_f/(D*(lam+s))
    return -B2, eta


def b2_green_grad2(x, x0, omega, *, H, L, D, sigma_a, nu_sigma_f, beta, lam, v):
    mu, eta = _b2_parts(omega, D=D, sigma_a=sigma_a, nu_sigma_f=nu_sigma_f,
                        beta=beta, lam=lam, v=v)
    T = L+H
    e = eta/T
    return (kernel(x, x0, mu, H)
            - e*unit_response(x, mu, H)*unit_response(x0, mu, H)
            / (1+e*unit_response_integral(mu, H)))


def b2_precursor_source_response(x, omega, *, H, L, D, sigma_a, nu_sigma_f, beta,
                                 lam, v, strength=1.0):
    """msrnoise response phi(x) to strength * delta(x - x0) on the
    conservative precursor row, u = infinity (independent of x0)."""
    mu, eta = _b2_parts(omega, D=D, sigma_a=sigma_a, nu_sigma_f=nu_sigma_f,
                        beta=beta, lam=lam, v=v)
    T = L+H
    s = 1j*omega
    c = -lam*strength/((lam+s)*T*D)
    return c*unit_response(x, mu, H)/(1+eta/T*unit_response_integral(mu, H))


def b5_matrix(omega, p: dict):
    """K and diag(1/D) of the B5 system (p: SSM Table 9 keys H, D1, D2,
    nsf1, nsf2, sa1, sa2, sr, lam, beta, v1, v2)."""
    s = 1j*omega
    red = 1-p['beta']*s/(p['lam']+s)
    S1 = p['sa1']+p['sr']+s/p['v1']-p['nsf1']*red
    S2 = p['sa2']+s/p['v2']
    n2 = p['nsf2']*red
    K = np.array([[S1/p['D1'], -n2/p['D1']], [-p['sr']/p['D2'], S2/p['D2']]],
                 dtype=complex)
    return K, np.diag([1/p['D1'], 1/p['D2']])


def b5_green_D(x, x0, omega, p: dict) -> np.ndarray:
    """D-form Green's matrix, shape x.shape + (2, 2): [..., i, j] the
    response component i to a column-j source."""
    K, Dinv = b5_matrix(omega, p)
    mu, V = np.linalg.eig(K)
    Vi = np.linalg.inv(V)
    x = np.asarray(x, dtype=float)
    g = np.stack([kernel(x, x0, mu[k], p['H']) for k in range(2)], axis=-1)
    return np.einsum('ik,...k,kj->...ij', V, g, Vi@Dinv)


# SSM 2013:04 Table 9 (report p. 31, PDF p. 37), the P1 test author's reading
# (tests/fixtures/make_literature_p1_references.py), as doubles
T9 = {
    'MOX': dict(H=367.0, D1=1.4719, D2=0.5364, nsf1=0.0189, nsf2=0.2839,
                sa1=0.0168, sa2=0.2818, sr=0.0083, lam=0.0860, beta=0.0040,
                v1=5.0806e7, v2=2.8216e5),
    'PWR': dict(H=365.8, D1=1.4375, D2=0.3723, nsf1=0.0056, nsf2=0.1405,
                sa1=0.0112, sa2=0.1022, sr=0.0151, lam=0.0881, beta=0.0054,
                v1=1.8222e7, v2=4.1388e5),
    'BWR': dict(H=368.0, D1=1.7986, D2=0.4342, nsf1=0.0039, nsf2=0.0740,
                sa1=0.0074, sa2=0.0581, sr=0.0131, lam=0.0848, beta=0.0058,
                v1=1.7549e7, v2=3.9040e5),
    'CANDU': dict(H=594.0, D1=1.4068, D2=0.8696, nsf1=0.0007, nsf2=0.0084,
                  sa1=0.0011, sa2=0.0057, sr=0.0100, lam=0.0848, beta=0.0058,
                  v1=4.3740e9, v2=2.4190e6),
}


def b5_k(p: dict) -> float:
    """SSM k of the bare slab with buckling (pi/H)^2 (the P1 fixture's
    formula): [nsf1 + nsf2 Sigma_R/(Sigma_a2 + D2 B0^2)] /
    (Sigma_a1 + Sigma_R + D1 B0^2)."""
    B2 = (np.pi/p['H'])**2
    return ((p['nsf1']+p['nsf2']*p['sr']/(p['sa2']+p['D2']*B2))
            / (p['sa1']+p['sr']+p['D1']*B2))


def msr_medium_2g(p: dict, u: float, k: float = 1.0) -> tuple[dict, list[dict]]:
    """The msrnoise medium and precursors of a B5 system (fission divided by
    k): chi_prompt = chi = (1, 0), removal 0 -> 1 = Sigma_R."""
    med = dict(D=[p['D1'], p['D2']], v=[p['v1'], p['v2']],
               sigma_a=[p['sa1'], p['sa2']],
               nu_sigma_f=[p['nsf1']/k, p['nsf2']/k], u=u,
               scatter=[[0., 0.], [p['sr'], 0.]], chi_prompt=[1., 0.])
    pre = [{'beta': [p['beta'], p['beta']], 'chi': [1., 0.], 'lambda': p['lam']}]
    return med, pre

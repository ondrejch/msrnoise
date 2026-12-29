# Methods manual

msrnoise computes neutron noise in critical reactors, with liquid fuel that
may flow and return through an external loop. This manual gives the
equations that the package solves, with their signs, units, and limits, and
names the module that computes each quantity. It is written so that a reader
who knows reactor noise can write a second code from it and compare.

Names are `module.function`, below `src/msrnoise/`; the docstrings hold the
argument lists. Where manual and code differ, the code is what was run; please
report it.

## Contents

1. [Scope and conventions](#1-scope-and-conventions)
2. [Neutron and precursor equations](#2-neutron-and-precursor-equations)
3. [Solvers and references](#3-solvers-and-references)
4. [Noise sources, detectors, and spectra](#4-noise-sources-detectors-and-spectra)
5. [Temperature, power, decay heat, density, and void](#5-temperature-power-decay-heat-density-and-void)
6. [Time domain](#6-time-domain)
7. [Transient fission matrix](#7-transient-fission-matrix)
8. [Group constants from OpenMC](#8-group-constants-from-openmc)
9. [Running and checking](#9-running-and-checking)

[Appendix A. Exported arrays](#appendix-a-exported-arrays)

## 1. Scope and conventions

### 1.1 What is solved

The package treats small fluctuations about a critical steady state: the response
of flux, precursors, and detectors to a perturbation of a cross section, the salt
speed, an external source, or an inlet temperature. The linear problem in the
frequency domain is the main path; a time-domain solver keeps the product of
perturbation and response (chapter 6).

Two descriptions of the neutrons are available. The first is multigroup
diffusion on a slab, an x-z rectangle, or an r-z cylinder (chapters 2 to 6).
The second is the transient fission matrix, whose elements are tallied by a
Monte Carlo transport code (chapter 7). Not modeled anywhere: burnup, xenon,
counting statistics of single neutrons, detector transport outside the core,
and the computation of the flow field. The salt speed is always an input.

### 1.2 Harmonic convention

Every real signal is $`y(t) = \mathrm{Re}[Y \exp(+i\omega t)]`$ with
$`s = i\omega`$. A time derivative is a multiplication by $`s`$, and a pure delay
by $`\tau`$ is the factor $`\exp(-s\tau)`$. A pattern carried by salt of speed $`u`$
from $`x=0`$ is $`\exp(-i\omega x/u)`$. The complex noise kernels of this package
are therefore the conjugates of those of authors who use $`\exp(-i\omega t)`$.

Frequency grids are in rad/s or Hz, with $`\omega = 2\pi f`$. The noise
kernels take $`\omega > 0`$ only.

### 1.3 Units

| Quantity | Unit |
|---|---|
| length; diffusion coefficient $`D`$ | cm |
| time; frequency; angular frequency | s; Hz; rad/s |
| speeds $`v`$ (neutron) and $`u`$ (salt) | cm/s |
| macroscopic cross sections | 1/cm |
| delayed fraction $`\beta`$ | dimensionless |
| decay constant $`\lambda`$ | 1/s |
| temperature, relative to a reference | K |
| power; heat capacity; conductance | W; J/K; W/K |

One-dimensional systems have unit transverse area and cell-average unknowns
on a mesh of `mesh.Mesh1D`; `mesh.slab_1d(length, n)` makes a uniform one.

### 1.4 Order of groups, cells, and unknowns

Groups are counted from 0 in order of decreasing energy, so group 0 is the
fastest. A coefficient per group and cell has the shape `(G, n)`. The
scattering matrix is `scatter[to, from]`, or `scatter[to, from, cell]` when it
varies in space. A one-dimensional array whose length fits both the group count
and the cell count is refused as ambiguous.

The finite-volume state is $`\phi_1,\dots,\phi_G`$, $`C_1,\dots,C_I`$, each block
over the $`n`$ cells, with $`C_i`$ the concentration of precursor family $`i`$. The
state of the exact references (chapter 3) interleaves flux and current:
$`\phi_1, J_1, \dots, \phi_G, J_G, C_1, \dots, C_I`$.

### 1.5 Kernels and spectra

A noise kernel is an array $`K`$ in the order
**[frequency, detector, perturbation mode]**: the response of a detector per
unit amplitude of a mode. With the cross spectral density $`S_q`$ of the mode
amplitudes and $`S_e`$ of the detector noise, the detector spectra are

```math
S_y(\omega) = K(\omega)\, S_q(\omega)\, K(\omega)^{H} + S_e(\omega),
\qquad
S_{y,ij} = E\left[ Y_i\, Y_j^{*} \right].
```

Densities are **one-sided and per Hz**: the variance is
$`\int_0^\infty S(f)\,df`$. If detector 2 sees the signal of detector 1 later by
$`\tau`$, then $`\arg S_{12} = +\omega\tau`$. The SciPy function
`scipy.signal.csd(x, y)` estimates the conjugate, $`E[X^{*}Y]`$.

`spectra` holds these rules. `spectra.to_one_sided_per_hz` converts an input:
a density per rad/s is multiplied by $`2\pi`$, a two-sided density by 2, and one
that is both by $`4\pi`$. `spectra.propagate_csd` computes $`S_y`$;
`spectra.coherence` is $`|S_{ij}|^2/(S_{ii}S_{jj})`$, not a number where an
auto-spectrum vanishes; `spectra.band_variance` integrates over a band by the
trapezoidal rule in $`\ln f`$. Every matrix is checked to be Hermitian and
positive semidefinite with a relative tolerance of 1e-12.

A critical zero-power reactor has $`K \sim 1/\omega`$ at low frequency, so white
reactivity noise gives a variance that grows without limit as the lower band edge
goes to zero. Give `spectra.band_variance` the lower edge of the verified range as
`verified_min_hz`. It then refuses a band that reaches below that edge, or marks
the result with `below_band='flag'`. Without `verified_min_hz` nothing is checked.

### 1.6 Input files

`config` reads the YAML cases, checks them against the JSON schemas in
`src/msrnoise/schemas/`, and refuses unknown and repeated keys. The three
loaders are `config.load_case`, `config.load_noise_sim`, and
`config.load_tfm_case`. YAML numbers need a signed exponent (`1.0e+3`): the
parser reads `1.0e3` as text.

## 2. Neutron and precursor equations

### 2.1 The coupled system

For groups $`g`$, precursor families $`i`$, salt speed $`u`$, and
$`\beta_h = \sum_i \beta_{ih}`$, the delayed fraction of fission **caused in
group** $`h`$, the package solves

```math
\left(\frac{s}{v_g} + \Sigma_{a,g} + \sum_{h\ne g}\Sigma_{s,g\to h}\right)\phi_g
- \sum_{h\ne g}\Sigma_{s,h\to g}\,\phi_h
- \nabla\cdot D_g\nabla\phi_g
- \chi_{p,g}\sum_h (1-\beta_h)\,\nu\Sigma_{f,h}\,\phi_h
- \sum_i \chi_{ig}\lambda_i C_i = q_g ,
```

```math
(\lambda_i + s)\,C_i + u\,\frac{\partial C_i}{\partial x}
= \sum_h \beta_{ih}\,\nu\Sigma_{f,h}\,\phi_h + q_{C,i} .
```

The steady state is the system at $`s=0`$. A second code must get three points
right:

1. The prompt term carries $`1-\beta_h`$, never the full $`\nu\Sigma_f`$. All
   delayed neutrons come from the precursor equation. Full fission in the
   neutron equation together with precursors counts delayed neutrons twice.
2. Prompt neutrons are born with the spectrum $`\chi_{p,g}`$, not in the group
   of the fission. For two or more groups `chi_prompt` has no default and must
   sum to 1 within 1e-12. For one group it is 1.
3. Delayed neutrons of family $`i`$ are born with the family's own $`\chi_{ig}`$.

`flowing.coupled_block` and `flowing.coupled_block_arrays` (values per cell)
assemble the matrix; `flowing.solve_coupled` and `flowing.solve_coupled_arrays`
solve it. The precursor source $`q_{C,i}`$ is per unit volume and is not divided
by $`u`$.

The data must satisfy $`D, v > 0`$, $`\Sigma_a, \nu\Sigma_f \ge 0`$, and
$`\sum_i\beta_{ig} < 1`$ in each group (`operators.check_precursors`). A system
has one salt speed; regions with different speeds are refused in one dimension.

### 2.2 The external loop

Salt that leaves the core at $`x=L`$ returns to $`x=0`$ after the time $`\tau_L`$,
as a plug, with a fraction $`r`$ of its precursors:

```math
C_i(0) = H_i(s)\,C_i(L), \qquad H_i(s) = r\,e^{-(\lambda_i+s)\tau_L},
\qquad 0 \le r \le 1 .
```

This is `transport.loop_transfer`. `loop_time_s=None` is an open inlet,
$`H_i=0`$: fresh salt enters without precursors. It differs from
`loop_time_s=0`, which returns the salt at once.

On the mesh the transport term is first-order upwind
(`transport.precursor_operator`). For cell $`j`$ of width $`\Delta x_j`$,

```math
\left(\lambda_i+s+\frac{u}{\Delta x_j}\right) C_{i,j}
- \frac{u}{\Delta x_j}\,C_{i,j-1}
= \sum_h\beta_{ih}\,\nu\Sigma_{f,h}\,\phi_{h,j} + q_{C,i,j},
\qquad C_{i,-1} = H_i\,C_{i,n-1} + q_{\mathrm{in},i} ,
```

where the optional inlet concentration $`q_{\mathrm{in},i}`$ (`source_inlet`) is
used by the speed perturbations of section 4.3.
`transport.uniform_source_exact` gives the exact cell averages for a uniform
source without neutron feedback.

### 2.3 Faces

The flowing solvers carry the variable $`J_g = +D_g\,\phi_g'`$, the negative of
the physical net current. Leakage out of the slab reads $`J(0)>0`$ and $`J(L)<0`$.

| Face | Condition | Matrix term on the edge cell $`b`$ | Order |
|---|---|---|---|
| `reflecting` | $`J = 0`$ | none | exact |
| `zero_flux` | $`\phi = 0`$ | loss $`2D_b/\Delta x_b^2`$ | second |
| `vacuum` | $`J(0)=g\,\phi(0)`$, $`J(L)=-g\,\phi(L)`$, $`g = 1/0.7105`$ | loss $`g/\Delta x_b`$ | first |
| `robin` | the same form, with $`g \ge 0`$ given | loss $`g/\Delta x_b`$ | first |

The vacuum $`g`$ is the same for every $`D`$, so the extrapolated zero lies
$`0.7105\,D`$ outside the face. This simple rule is not the transport value
$`0.7104\,\lambda_{tr} = 2.131\,D`$. For the latter give
`robin` with $`g = 0.469`$, or add the extrapolation length to the slab and use
`zero_flux`. An albedo $`\alpha`$ is a `robin` face
with $`g = (1-\alpha)/(2(1+\alpha))`$.

Between cells $`j`$ and $`j+1`$ the two half cells are resistances in series
(`flowing.leakage`),

```math
\kappa_{j+1/2} = \frac{2 D_j D_{j+1}}{\Delta x_j D_{j+1} + \Delta x_{j+1} D_j},
\qquad
(\nabla\cdot D\nabla\phi)_j =
\frac{\kappa_{j+1/2}(\phi_{j+1}-\phi_j) - \kappa_{j-1/2}(\phi_j-\phi_{j-1})}{\Delta x_j} .
```

This keeps the current continuous when both the width and $`D`$ change at a face.

### 2.4 The critical state

A steady state needs a critical system. `flowing.critical_sigma_a` multiplies
$`\Sigma_{a,g}`$ of every group and region by one common factor until the
homogeneous system has a solution. `flowing.critical_nu_sigma_f` multiplies
$`\nu\Sigma_f`$ instead and keeps $`\Sigma_a`$. Several factors can solve the
equation. The fundamental mode is the one with the **largest** $`\Sigma_a`$ whose
flux is positive in every group and at every point. A test of one group or of
one component alone can select a higher mode. For two or more groups the factor
is searched between 0.25 and 4, and a system outside this range is refused.

The flux has unit production per unit transverse area,

```math
\sum_g \int_0^L \nu\Sigma_{f,g}\,\phi_{0,g}\,dx = 1 ,
```

which is not a power in watts.

### 2.5 Limits of the salt speed

`flowing` needs $`u>0`$. The two limits have their own modules; do not approach
them with an extreme $`u`$.

**Fuel at rest.** In `uzero` precursors stay where they are created, and the
delayed births in group $`g`$ from fission in group $`h`$ are

```math
\sum_i \chi_{ig}\,\beta_{ih}\,\nu\Sigma_{f,h}\,\frac{\lambda_i}{\lambda_i+s} .
```

There is no loop. `operators` holds the one-group form for a uniform slab with
reflecting faces, `operators.noise_block`; with the precursors eliminated it is
`operators.noise_operator_reduced`,

```math
\left[ s\left(\frac1v + \nu\Sigma_f\sum_i\frac{\beta_i}{\lambda_i+s}\right)
+ \Sigma_a - \nu\Sigma_f - D\nabla^2 \right]\delta\phi = q .
```

`reference.static_flux` gives its flat steady flux
$`\phi_0 = 1/(\nu\Sigma_f L)`$ for $`\Sigma_a=\nu\Sigma_f`$, and
`noise.solve_noise_sweep` solves it on a frequency grid.

**Infinite speed.** In `uinf` the precursors are uniform over the circuit of
length $`T = L + L_{loop}`$, both measured in centimeters of core cross section:

```math
(\lambda_i+s)\,T\,C_i = \int_0^L \sum_h \beta_{ih}\,\nu\Sigma_{f,h}\,\phi_h\,dx .
```

An open inlet gives $`C_i=0`$. This limit takes no return fraction below 1, no
regions, and no speed perturbation. A point-source response that is too close
to the critical pole for double precision is refused.

### 2.6 An external static solution

`mpact.BasisState` holds another code's static multigroup solution: flux,
precursors, and group constants per cell, from `.npz` or HDF5.
`mpact.noise_kernel` uses it to compute the response at every cell to a unit
absorption in each cell. Its order is [frequency, perturbed cell, response
cell], not that of section 1.5, and `pert_group` and `response_group` choose the
groups (default 0). The state is taken as given; the module does not make it
critical.

## 3. Solvers and references

### 3.1 Finite volumes

The finite-volume system of chapter 2 is the working solver: any mesh,
coefficients per cell, and all four faces. Diffusion is second order in the cell
width with reflecting and zero-flux faces; the upwind precursor transport is
first order, so flowing cases converge at first order overall. Every solve
reports the componentwise backward error

```math
\eta = \max_j \frac{|A x - b|_j}{(|A|\,|x| + |b|)_j} .
```

`flowing.eliminated_neutron_operator` gives the neutron block after the
precursors are eliminated.

### 3.2 The exact one-dimensional references

In a uniform region the equations are a linear system of ordinary differential
equations, $`dy/dx = \mathcal{A}(\omega)\,y`$ with
$`y = (\phi_1, J_1, \dots, C_I)`$. `flowing` integrates it with matrix
exponentials and closes it with the face conditions and the loop. Sources and
cell averages come from the same exponential, with additional rows for the
running integral and for the source constant.

| Function | Result |
|---|---|
| `flowing.static_reference_cell_averages` | critical steady state |
| `flowing.steady_source_cell_averages` | response to sources constant in each cell |
| `flowing.harmonic_reference_cell_averages` | response to unit absorption in group 0 |
| `flowing.propagating_reference_cell_averages` | response to a perturbation $`\propto e^{-ikx}`$ |
| `flowing.point_source_response`, `flowing.state_at_points` | point values |

For a carried perturbation the forcing is $`e^{-ikx}`$ times the static state. The
two are integrated together, per region, with the block matrix

```math
\begin{pmatrix} \mathcal{A}(\omega) & \mathcal{B} \\ 0 & \mathcal{A}(0) - ik \end{pmatrix},
```

without sampling the wave at cell centers. Here $`\phi_g'=J_g/D_g`$, $`J_g'`$ is
the loss minus the births of section 2.1, and

```math
C_i'=\frac1u\left[\sum_h\beta_{ih}\,\nu\Sigma_{f,h}\,\phi_h-(\lambda_i+s)\,C_i\right].
```

$`\mathcal{B}`$ holds the perturbation: minus the neutron source of section 4.2 on
the rows $`J_g`$, and the precursor source divided by $`u`$ on the rows $`C_i`$. The
lower half starts from the static state at $`x=0`$.

**Domain.** The references take regions of constant data, one speed $`u>0`$, and
`reflecting` or `zero_flux` faces. Vacuum and `robin` faces are finite-volume
only, checked against analytic solutions.

`shooting.harmonic_source_cell_averages` is a second, separately written
harmonic response: one sparse system for the states at all segment ends, with
$`J=-D\phi'`$ and neutron sources only.

### 3.3 When a reference refuses

A matrix exponential over a long slab loses digits, and a wrong state can still
satisfy its equations. So the references refuse doubtful results.

1. A given critical $`\Sigma_a`$ is accepted only if the determinant of the
   boundary system changes sign when every $`\Sigma_{a,g}`$ is changed by
   $`\mp10^{-5}`$ of its value, and if the flux is positive.
2. The state is computed again by multiple shooting, over segments of at most
   10 cm and at most six e-foldings of the stiffest solution. Each group is
   compared on its own scale. The estimated error is 1.25 times the difference.
   Above 1e-3 the result is refused as numerically undetermined. The harmonic
   response has the same check.
3. For two or more groups and long slabs, `steady='multiple_shooting'` returns
   the multiple-shooting state itself. It is refused where almost no precursor
   is lost in one circuit. With $`\epsilon`$ the double-precision spacing and
   $`\ell_i = 1-r\exp[-\lambda_i(\tau_L+L/u)]`$, the limit is
   $`\epsilon/\min_i \ell_i \le`$ 1e-9. The static and the propagating reference
   also refuse if
   $`\epsilon\,(u\tau_L+L)/(\beta_T L\,\min_i\ell_i)>`$ 1e-5, with $`\beta_T`$ the
   smallest total delayed fraction of a fissile group. The harmonic reference
   does not have this option.

The accepted length depends on data, inlet, and frequency.

### 3.4 Low frequencies and the critical offset

The steady references give the $`\Sigma_a`$ that is critical for the continuous
equations. On the mesh, the same $`\Sigma_a`$ is off critical by an amount of
order $`\Delta x`$. Since the response of a critical system grows as
$`1/\omega`$, the relative error of the finite-volume kernel becomes of order one
when $`\omega`$ goes to zero. The shipped flowing cases are verified from 0.1 to
1000 rad/s against the exact reference. Results below 0.1 rad/s carry a flag,
and with the default state they should not be used as they are.

**The option `critical_state: own`.** A `run_noise` case on a flowing base case
may set `critical_state: own`; `continuous` is the default, and without the key
nothing changes. `critical_state.own_critical_system` then divides
$`\nu\Sigma_f`$ by the multiplication factor $`k`$ of the mesh problem, keeps
$`\Sigma_a`$, and takes the fundamental mode of the mesh as the steady flux, so
the discrete system is critical to roundoff. On the included one-group slab of
512 cells, $`k-1`$ is 8.85e-7 by default and 2.2e-14 with `own`. Without
feedback the response of a critical reactor grows as $`1/\omega`$: `own` keeps
this growth, and the default levels off. In the example case
`configs/noise/flowing_slab_1g_own_critical.yaml`, the default response is 28.6
times smaller at 1e-6 rad/s, and the two differ by 0.29 % at 1e-2 rad/s. The
manifest of such a run records the state (`critical_record`). In the library,
`critical_state.critical_offset` estimates what the offset does to a response of
the default system.

The limits of the option are these.

1. Use it at low frequency. Without feedback, `own` is the closer one below about
   0.2 rad/s. From 0.25 to 0.5 rad/s upward (it depends on the loop) the default
   is usually closer. The difference between the two states there grows with the
   cell width. From 0.25 to 32 rad/s, on slabs 100 cm long with window detectors
   over 0 to 25 cm and 75 to 100 cm, relative to the default, it is as follows.

   | Slabs | 512 cells | 16 cells |
   |---|---|---|
   | reflecting faces, 20 cm/s | at most 0.33 % | 2.1 to 9.3 % |
   | reflecting faces, 100 cm/s, 40 s loop | 0.36 % | 11 % |
   | zero-flux faces | up to 0.75 % | 40 to 168 % |

   The table is not a bound for every slab: a reflecting slab 300 cm long
   (100 cm/s, 40 s loop, 512 cells, the same windows) gives 0.48 %.

   In a comparison with the exact reference (seven slabs, a uniform absorption
   perturbation, 71 frequencies, 256 to 2048 cells), `own` was the more accurate
   state below 0.1 rad/s on every slab and mesh.
2. With feedback the difference between the two states grows as the power falls.
   On the 512-cell slab with the feedback data of
   `configs/noise/flowing_slab_1g_feedback.yaml`, the largest difference from
   1e-6 to 10 rad/s, of the detector responses, relative to the default, is as
   follows.

   | Power | 8 MW | 0.8 MW | 80 kW | 8 kW |
   |---|---|---|---|---|
   | largest difference | 0.078 % | 0.44 % | 3.3 % | 33 % |

   These are differences between the two states, not errors, and each holds at
   its power only. In a spot check at 80 kW and 1e-6 to 1e-4 rad/s against an
   independent exact solution, the default was 3.3 % off and `own` 0.12 %.
3. It removes only the offset. The upwind error of the precursors and other mesh
   errors remain. The reference checks and the verified band of the run are still
   those of the default state, so results below 0.1 rad/s keep their flag.
4. A stagnant base case is refused, since it is exactly critical on every mesh.
   The exact routes of `noise_field` for fluctuating fields
   (`exact_propagating_csd`, `exact_local_white_csd`) compare with the default
   state; do not give them a converted system.

msrnoise also makes its own discrete system critical in `surrogate.lambda_mode`,
`at_power`, and the option `base='fv_critical'` of `time_domain`.

### 3.5 Two dimensions

`fv2d` solves the static and the noise problem on an x-z rectangle
(`fv2d.grid_xz`) or on a cylinder (`fv2d.grid_rz`). The flow is along $`z`$, with
its own salt speed in each transverse column. `fv2d.system_2d` makes the
system. Its critical state is the discrete one: $`\nu\Sigma_f`$ is divided by the
largest eigenvalue $`k_1`$ of the mesh problem, and $`\Sigma_a`$ is kept. Outer
faces are `zero_flux` or `reflecting`.

On the cylinder a source and a response are expanded in $`\cos m\theta`$ and
$`\sin m\theta`$. An axisymmetric medium does not couple the orders. Order $`m`$ adds
$`D\,m^2/r_c^2`$ to the removal in a ring of center radius $`r_c`$.

The returned salt enters by one of four rules, with
$`w_j = u_jA_j/\sum_k u_kA_k`$ the flow share of column $`j`$:

- `open`: no return.
- `channel`: each column returns to itself after its own loop time.
- `mixed`: every column receives $`H_i\sum_j w_jC_{i,j}(L)`$.
- `plenum`: a fraction $`f_b`$ returns to its own column after a further delay
  $`\tau_b`$, and the rest passes an ideal mixer of time constant $`\tau_m`$. With
  $`a=\lambda_i+s`$,

```math
C_{i,j}(0) = r\,e^{-a\tau_L}\left[ f_b\,e^{-a\tau_b}\,C_{i,j}(L)
+ \frac{1-f_b}{1+a\tau_m}\sum_k w_k\,C_{i,k}(L)\right] .
```

A mixed inlet acts on order $`m=0`$ only. The module also takes media per cell, a
separate axial diffusion coefficient, columns at rest, and on the cylinder a
prescribed recirculating flow and precursor diffusion. `fv2d.kernel` and
`fv2d.rz_kernel` return noise kernels.

### 3.6 Closed forms

`analytical.g_uniform_1g` is the response of a uniform, critical, one-group
medium at rest to a uniform change of $`\Sigma_a`$, per unit change:

```math
\frac{\delta\phi}{\delta\Sigma_a} =
-\frac{\phi_0}{s\left(\dfrac1v+\nu\Sigma_f\sum_i\dfrac{\beta_i}{\lambda_i+s}\right)} .
```

`analytical` also has cosine-series solutions of the reflected one-speed slab,
in transport (isotropic scattering) or diffusion.
`analytical.slab_element_transfer` gives the exact fission-matrix elements as
functions of $`s`$; `analytical.slab_element_moments` gives their time moments.
They are the exact answers for the one-speed Monte Carlo runs of chapter 9.

`literature` holds published bare-slab Green's functions, each with its source:
one group with $`u=0`$ or $`\infty`$, two groups with $`u=0`$, finite, or
$`\infty`$. It also gives the circulation frequencies $`\omega_k = 2\pi k
u/(L+L_{loop})`$.

### 3.7 Two normalizations of the Green's function

Published Green's functions differ by a factor $`D`$ between two forms. The
argument `form` has no default.

- `form='D'`: the operator is written as production minus loss with
  $`\nabla\cdot D\nabla`$, and the right side is $`\delta(x-x_0)`$. Then $`G_D`$ is
  **minus** the response of the package to a unit point source.
- `form='grad2'`: each neutron equation is divided by its $`D`$, so the operator
  starts with the bare Laplacian. The source $`\delta`$ is not divided.

```math
G_{\mathrm{grad2}}[g,h] = D_h\,G_D[g,h] ,
```

with $`h`$ the source group. A column for a precursor source is the same in both
forms. With $`G_D`$ the noise is
$`\delta\phi(x) = -\int G_D(x,x')\,Q(x')\,dx'`$, where $`Q`$ is a source in the sense
of section 2.1; for one group and a change of absorption
$`\delta\phi = \int G_D\,\delta\Sigma_a\,\phi_0\,dx'`$.

`flowing.green_function` and `flowing.fv_green_function` give both forms. On the
mesh, a source of density $`1/\Delta x`$ in one cell is the discrete form of a
point source at the cell **center**. Compare it with the point-source
value there, not with the source-cell average, which differs by
$`\Delta x/(6D)`$.

## 4. Noise sources, detectors, and spectra

### 4.1 The linear response

A parameter $`p`$ of the system fluctuates with the amplitude $`\delta p`$ and a
given shape. To first order the response $`\delta x = (\delta\phi, \delta C)`$
about the steady state $`x_0`$ obeys

```math
A(\omega)\,\delta x = b, \qquad b = -\frac{\partial A}{\partial p}\,\delta p\;x_0 ,
```

with $`A`$ the matrix of chapter 2. `noise_sim.stagnant_system` and
`noise_sim.flowing_system` make the critical system, `noise_sim.cell_system`
makes one with coefficients per cell, and `noise_sim.kernel` returns
$`K`$[frequency, detector, mode].

A **mode** is one random amplitude and may contain several **terms**, such as the
absorption and fission changes of one density fluctuation. Independent processes
are separate modes.

### 4.2 Forcing of cross-section changes

`perturbations` holds these sources, with $`\delta_h = \delta(\nu\Sigma_{f,h})`$:

| Change | Neutron equation $`g`$ | Precursor equation $`i`$ |
|---|---|---|
| absorption, $`\delta\Sigma_{a,g}`$ | $`-\delta\Sigma_{a,g}\,\phi_{0,g}`$ | 0 |
| fission, $`\delta_h`$ | $`+\chi_{p,g}\sum_h(1-\beta_h)\,\delta_h\,\phi_{0,h}`$ | $`+\sum_h\beta_{ih}\,\delta_h\,\phi_{0,h}`$ |
| scattering $`h\to g`$, $`\delta\Sigma_s`$ | $`+\delta\Sigma_s\,\phi_{0,h}`$ in $`g`$; $`-\delta\Sigma_s\,\phi_{0,h}`$ in $`h`$ | 0 |
| external source $`q_g`$ | $`+q_g`$ | 0 |

Amplitudes are relative ($`\delta\Sigma/\Sigma`$) or in 1/cm. A fission term needs
both columns. `perturbations.fission_forcing` returns the pair;
`perturbations.fission_source` puts all of it on the neutron equation, which is
exact only without delayed neutrons.

`noise_sim.kernel` takes absorption, fission, and source terms. The scattering
term, `noise_field.RemovalTerm`, works in the element kernels and field spectra
of section 4.6 and in the modal and 2-D solvers. There is no general source for a
fluctuation of $`D`$ beyond sections 5.5 and 5.6.

### 4.3 A fluctuation of the salt speed

For $`u \to u + \delta u\,e^{-ikx}`$ the default source acts on the precursor
equation only (`perturbations.velocity_forcing`):

```math
b_{C,i} = -\delta u\,e^{-ikx}\,\frac{dC_{0,i}}{dx},
\qquad
\frac{dC_{0,i}}{dx} = \frac1u\left(\sum_h\beta_{ih}\,\nu\Sigma_{f,h}\,\phi_{0,h}
- \lambda_iC_{0,i}\right).
```

This is the `advective` form with an unchanged loop time. Two options of
`perturbations.velocity_forcing_fv` change the model:

- `velocity_form='conservative'` uses $`b_{C,i} = -\,d(\delta u\,e^{-ikx}\,C_{0,i})/dx`$
  and, with $`\delta u(x)=\delta u\,e^{-ikx}`$, an inlet source
  $`u\,q_{\mathrm{in},i} = H_i(\omega)\,\delta u(L)\,C_{0,i}(L) - \delta u(0)\,C_{0,i}(0)`$.
  With $`k\ne0`$ it implies a change of the salt density that the package does not
  carry into the other equations, so it is an option for sensitivity only.
- `loop_transit='modulated'` lets the loop time follow the flow. The decay on
  the way through the loop then changes. In the advective form

```math
q_{\mathrm{in},i} = r\,\frac{\delta u}{u}\,\frac{\lambda_i}{u}\,e^{-ikL}\,C_{0,i}(L)\,
e^{-(\lambda_i+i\omega)\tau_L}\,\frac{e^{i\kappa\ell}-1}{i\kappa},
\qquad \kappa = \frac{\omega}{u}-k, \quad \ell = u\,\tau_L .
```

A change of the pump speed is $`k=0`$ with the modulated loop.

### 4.4 Shapes, and the limit for carried patterns

Shapes are `uniform`, `window`, `gaussian`, `advected`, and `explicit`. The
`advected` shape is $`e^{-i\omega x/u}`$: a pattern frozen in the salt. It is
complex. A real $`\cos(\omega x/u)`$ is a standing wave and gives another answer.

First-order upwind transport damps a carried wave, with a relative precursor
error of $`\omega^2\Delta x/(2\lambda u)`$. Setting it to $`\varepsilon`$ gives the
highest accepted frequency,

```math
\omega_{res} = \sqrt{\frac{2\,\lambda\,u\,\varepsilon}{\Delta x}},
\qquad \varepsilon = 0.02 ,
```

with the smallest $`\lambda`$ and the widest cell
(`noise_sim.advected_omega_res`). Results above it carry the flag
`advected_above_omega_res` and are not verified. With $`\lambda=0.0784`$ 1/s,
$`u=20`$ cm/s, and $`\Delta x=0.2`$ cm, $`\omega_{res}`$ is 0.56 rad/s.

### 4.5 Detectors and the importance function

A detector is a row $`r_d`$ over the flux cells: the average over the slab, over a
window, or the value of one cell, with a weight per group. The kernel is

```math
K_{dm} = E_d(\omega)\,N_d\;r_d^{T}A^{-1}b_m
= E_d\,N_d\;y_d^{T}\,b_m, \qquad A^{T}y_d = r_d .
```

$`N_d=1`$ (`absolute`) or $`1/(r_d^T\phi_0)`$ (`own`, the relative signal). The
vector $`y_d`$ is the importance of a neutron or precursor source to the detector.
It comes from the **transposed** system, without complex conjugation; a
conjugate-transposed solve gives $`y_d^{*}`$ and a wrong kernel if it is used in
this formula. `noise_field.importance` computes it, and `noise_field.kernel`
gives the same kernel by either route.

The electronics factor (`detector.electronics_response`) with gain $`c`$, time
constant $`\tau_e`$, and delay $`t_d`$ is

```math
E_d(\omega) = c\,\frac{e^{-i\omega t_d}}{1+i\omega\tau_e} .
```

`noise_field.FaceCurrent` reads the leakage current through a `zero_flux` face,
$`\sum_g w_g\,2D_g\phi_{g,b}/\Delta x_b`$, as a simple stand-in for a detector
outside the core, without vessel or shield transport.

### 4.6 Fluctuating fields

When the perturbation is a random field $`p(x)`$, the element kernel
$`K_T[d,j]`$ is the response to a unit perturbation in cell $`j`$ alone
(`noise_field.element_kernel`). With $`\Sigma_p`$ the covariance of the cell
averages (`noise_field.field_csd`),

```math
S_y = K_T\,\Sigma_p\,K_T^{H} + S_e .
```

Three covariances are built in, for a density $`S_p`$ per Hz:

- uncorrelated in space: $`\Sigma_{p,jj} = \sigma_j^2/\Delta x_j`$, with
  $`\sigma_j^2`$ the strength of the white field in cell $`j`$, a density per Hz
  times cm;
- carried with the speed $`u_p`$ and correlation length $`\ell_c`$:
  $`S_p\,e^{-ik(x_1-x_2)}\,e^{-|x_1-x_2|/\ell_c}`$ with $`k=\omega/u_p`$, averaged
  exactly over each pair of cells;
- any explicit matrix.

For $`\ell_c=\infty`$ the covariance has rank one, and the spectrum is formed from
its factor, $`S_y = S_p\,m\,m^H`$ with $`m=K_Tw`$ and

```math
w_j = e^{-ikx_j}\,\frac{\sin(k\Delta x_j/2)}{k\Delta x_j/2} .
```

`noise_field.void_terms` is the term set of a void fluctuation $`\delta\alpha`$ in
the salt: absorption, fission, and scattering all fall in proportion to the salt
density. Section 5.6 discusses its limits.

**Exact-route checks.** `field_csd` carries `exact_route_checked`, true at a
frequency where the call lies in a domain that one row of
`noise_field.EXACT_ROUTE_DOMAINS` covers (rows R1 to R9, for rank-1 carried
covariances, finite correlation lengths, local white, and the `fissile0.6` term
class). The `field_csd` result carries `exact_route_verification` (built by
`noise_field.exact_route_record`), which holds the row, the basis
(`EXACT_ROUTE_BASIS`), and the cases not checked (`EXACT_ROUTE_NOT_CHECKED`).
The rows are backed by comparisons against exact references:
`noise_field.exact_local_white_csd` integrates the exact responses over the
source position for a local-white covariance; the rank-1 and `fissile0.6` rows
compare the rank-1 factor with `flowing.propagating_reference_cell_averages`
(for R9, through `noise_field.exact_propagating_csd`); and the finite-length
rows use an exact quadrature in the correlation wavenumber over the reference
responses. A row fixes the system (the eight common configurations C8: the
1-group and 2-group shipped flowing media, each with reflecting or zero-flux
faces and loop or open inlet), the mesh, the detector set `D_1D` (windows
$`[z-1,z+1]`$ cm at $`z\in\{15,30,45,60,75,90\}`$ cm, or the face currents), a
covariance class, a term class, and an interval of $`\omega`$. The term classes
are `abs` (absorption), `void0` (absorption and fission, without the removal
term), `void` (absorption, fission, and removal), and `fissile0.6` for row R9
(a relative absorption of weight 0.6 and a relative fission of weight 1). The
checks compare FV with exact to a relative error of at most 2e-2, per detector
$`e_d = |y_{\mathrm{FV},d}-y_{\mathrm{ex},d}|/|y_{\mathrm{ex},d}|`$, on a full
matrix $`e_{\mathrm{pair}} = \max_{ij}|S_{ij}-R_{ij}|/\sqrt{R_{ii}R_{jj}}`$,
or by the rank-1 norm
$`\|m_{\mathrm{FV}}-y_{\mathrm{ex}}\|/\|y_{\mathrm{ex}}\|`$ for R9. The
checks behind R3 to R5, R8, and R9 had a second requirement: the error on the
finest mesh compared must be smaller than on the coarsest. The
frequency sets, in rad/s, are
$`\Omega_P = \{0.1, 0.3, 0.8, 3, 30\}`$,
$`\Omega_{P+} = \Omega_P \cup \{1, 10\}`$, and
$`\Omega_Q = \Omega_P \cup \{10^{-1+k/4},\,k=0,\ldots,9\}`$.

Four limits on these rows were set after the results, not fixed beforehand:

1. **R8** (local white against `exact_local_white_csd` on $`\Omega_{P+}`$ at 512,
   1024, and 2048 cells). Its limit was narrowed after the results: the
   fission-void term classes (`void0`, `void`) are claimed only on the
   zero-flux slabs, while `abs` remains on all of C8. Originally R8 claimed all
   three term classes on all of C8. On the reflecting slabs the check failed:
   2.29e-2 and 2.35e-2 at 512 cells against the 2e-2 bound (reflecting open
   inlet, zone $`[20,40]`$ cm, 3 rad/s), and
   $`e_{\mathrm{pair}}(2048) \ge e_{\mathrm{pair}}(512)`$ at 6 of 840 values on
   reflecting loop slabs at 10 and 30 rad/s.
2. **R3, R4, and R5.** These three limits were also narrowed once the errors
   had been seen. For a configuration with failed points, a frequency of
   $`\Omega_Q`$ is claimed only when it passed for every detector, and an interval
   between two consecutive frequencies of $`\Omega_Q`$ only when both endpoints
   passed. The failed points are those where $`e_d(1024) < e_d(256)`$ failed for
   some detector: 56 of 5712 values, at 10, $`10^{1.25}`$, and 30 rad/s; the bound
   $`e_d(1024) \le`$ 2e-2 held, with largest value 8.52e-3. Originally each row
   claimed its whole closed interval: R3 $`[0.1,30]`$ rad/s (rank 1 at $`u_p=40`$
   cm/s, `abs`, C8), R4 $`[0.1,10]`$ rad/s (rank 1 at $`u_p=10`$ cm/s, `abs`, C8),
   and R5 $`[0.1,30]`$ rad/s (rank 1 at $`u_p=40`$ cm/s, `void0`, the zero-flux
   slabs).

### 4.7 Modal sums on a rectangle and a cylinder

For a uniform salt speed the transverse dependence separates. `modal` expands in

```math
\psi_p(x) = \sqrt{\tfrac2W}\,\sin\frac{p\pi x}{W}, \qquad B_p = \frac{p\pi}{W},
```

on a rectangle of width $`W`$, and on a disk of radius $`R`$ in

```math
\psi_{mn}(r,\theta) = N_{mn}\,J_m\!\left(\frac{j_{mn}r}{R}\right)
\{\cos m\theta,\ \sin m\theta\}, \qquad B_{mn} = \frac{j_{mn}}{R},
```

with $`j_{mn}`$ the $`n`$-th zero of $`J_m`$,
$`N_{0n} = 1/(\sqrt\pi\,R\,|J_1(j_{0n})|)`$, and
$`N_{mn} = \sqrt{2/\pi}/(R\,|J_{m+1}(j_{mn})|)`$. Each mode is a one-dimensional
problem along $`z`$ with $`\Sigma_{a,g}+D_gB_p^2`$. Only the first mode is critical;
the state is made critical by a factor on $`\nu\Sigma_f`$.

High modes are local: $`\delta\phi_{g,p}\approx b_{g,p}/(D_gB_p^2)`$. The sum of
these local terms is known in closed form, $`K^{(0)}`$, so

```math
K = \sum_{p\le M}\left(K_p - K_p^{(0)}\right) + K^{(0)}
```

converges faster than the plain sum. The local term does not hold where a point
source in $`z`$ is read in its own axial cell; such entries are flagged.
Detectors are points and windows in the core, and lateral surface patches that
read the outward current; on the cylinder also detectors at a distance.

On the cylinder, `modal.DiskZone` defines a zone (radial range, sector, and
axial range); `modal.disk_zone_kernels` forms its kernel
$`A_z=\sum_q w_q\sum_k K_{q,k}K_{q,k}^H/\Delta z_k`$ from element kernels at
transverse Gauss-Legendre nodes, and `modal.disk_map_csd` forms
$`S_y=\sum_z s_zA_z+S_e`$. The default zone rule sets 8 Gauss-Legendre nodes per
panel and direction and caps radial panels at 7.5 cm, splitting wider panels
equally (`modal.DISK_ZONE_NODES = 8`, `modal.DISK_ZONE_PANEL_MAX_CM = 7.5`
cm). This default was chosen after the results. The earlier rule used no cap on
radial panels and 4 nodes per panel and direction; its quadrature error was
9.14e-3 in one group (failing the 1e-3 bound) and 9.38e-4 in two groups. Each
quadrature error here compares a rule of N nodes with one of 2N nodes, and
those of this paragraph are for detectors on the wall. Four settings of the cap
and the nodes were tested, in one group: 7.5 cm with 4 nodes, 1.91e-3; no cap
with 8 nodes, 1.52e-3; 7.5 cm with 8 nodes, 4.06e-4; and 3.75 cm with 8 nodes,
1.04e-5. The third was adopted; in two groups it gives 4.19e-6.

A further setting was also chosen after the results. In a zone that touches the
wall, azimuthal cuts are added at the foot point of each detector that stands
off the wall, and at doubling distances from it
(`modal.DISK_ZONE_FOOT_GRADING = 1.0`). Without these cuts the error for
detectors 5 cm off the wall was 2.63e-2 in one group and 4.95e-3 in two groups;
with them it is 3.65e-5 and 5.41e-6.

### 4.8 Records in time from a spectrum

`synthesis.synthesize_csd` makes Gaussian records with a given spectrum. For $`N`$
samples (even) at the rate $`f_s`$ and $`f_j = jf_s/N`$,

```math
X_j = \sqrt{\tfrac{Nf_s}{2}}\;L_j\,\xi_j, \qquad S_j = L_jL_j^{H},
\qquad x = \mathrm{irfft}(X, N) ,
```

where the real and imaginary parts of $`\xi_j`$ are independent normal numbers of
variance 1/2. The mean and the Nyquist term are zero, and bins outside the
chosen band are zero. The factor belongs to a one-sided density per Hz; a
two-sided density needs $`\sqrt{Nf_s}`$. The records are periodic. $`L_j`$ comes from
an eigenvalue decomposition by default, or from a Cholesky factorization.

`synthesis.poisson_void_train` superposes the responses of bubbles that arrive
at random times with the rate $`\nu`$ and random sizes $`a`$. Its expected spectrum
is $`2\nu\,E[a^2]\,h\,h^H`$, with $`h`$ the response to one bubble of unit size.

`synthesis.welch_csd` estimates $`S_{ij}`$ from records with Hann windows and half
overlap. Compare the estimate with `synthesis.expected_welch`, its exact
expectation with window leakage, not with $`S`$.

## 5. Temperature, power, decay heat, density, and void

### 5.1 Heat balance of salt and graphite

`feedback.ThermalModel` divides the core along the flow into nodes $`j`$ with
length fractions $`w_j`$. $`T_j`$ and $`\Gamma_j`$ are the deviations of the salt and
graphite temperatures, $`M_f`$ and $`M_g`$ the total heat capacities (J/K), $`hA`$ the
total heat transfer coefficient (W/K), $`\gamma`$ the share of the heat born in the
salt, and $`W_c = M_fu/L`$. With $`s=i\omega`$,

```math
\begin{aligned}
w_jM_f\,s\,T_j &= \gamma\,\delta P_j - W_c\,(T_j-T_{j-1}) - w_j\,hA\,(T_j-\Gamma_j),\\
w_jM_g\,s\,\Gamma_j &= (1-\gamma)\,\delta P_j + w_j\,hA\,(T_j-\Gamma_j),\\
T_{-1} &= r_T\,e^{-s\tau_L}\,T_{\mathrm{last}} + \delta T_{\mathrm{in}} .
\end{aligned}
```

For fuel at rest the flow term is replaced by $`-w_jK_sT_j`$, a heat loss to a
fixed temperature. The return factor $`r_T`$ stands for the external loop; a plant
model with a heat exchanger can replace it (`feedback.PlantReturn`). The power
of node $`j`$ is

```math
\delta P_j = \frac{P_0}{\Pi_0}\sum_{i\in j}\Delta x_i\sum_g
\left(\nu\Sigma_{f,g}\,\delta\phi_{g,i}+\delta(\nu\Sigma_{f,g})_i\,\phi_{0,g,i}\right),
```

with $`\Pi_0`$ the same integral over the steady state. The salt nodes are
first-order upwind, so carried temperature waves are damped above
$`\omega_T=\sqrt{2\varepsilon u^2/(\Delta x_{\max}L)}`$, $`\varepsilon=0.02`$
(`feedback.thermal_omega_res`).

### 5.2 Feedback on the neutrons

By default (`feedback.ProductionChannels`) temperature changes the production,

```math
\delta(\nu\Sigma_f)_j = \nu\Sigma_f\,(\alpha_s\,T_j+\alpha_g\,\Gamma_j) ,
```

with $`\alpha_s`$ and $`\alpha_g`$ the reactivity coefficients of salt and graphite
(1/K). For a uniform change of temperature this is exactly $`d\rho/dT`$, in any
geometry and for any number of groups. For a temperature that varies in space the
reactivity also carries the weighting by flux and importance.
`feedback.reactivity_coefficients` gives the value for a uniform change, also with
the other forms.
`feedback.DerivativeChannels` takes $`d\Sigma/dT`$ for each cross section instead.

With $`\theta=(T,\Gamma)`$ the closed-loop system is

```math
\begin{pmatrix} A & B_T\\ -P & \mathcal{T}\end{pmatrix}
\begin{pmatrix}\delta x\\ \theta\end{pmatrix}
=\begin{pmatrix} b\\ b_T\end{pmatrix}.
```

$`B_T`$ holds the changes of the cross sections as in section 4.2, with prompt
births on the neutron rows and $`\beta_{ih}`$ on the precursor rows; $`P`$ is the
power, and $`\mathcal T`$ the heat balance. $`b_T`$ holds the direct effect of the
perturbation on the power, or a fluctuation of the inlet temperature
(`feedback.InletTemperatureMode`). `feedback.kernel` solves the whole system
(`route='augmented'`) or eliminates $`\delta x`$ (`route='loop'`); the two give the
same answer. With all coefficients zero it returns the kernel of chapter 4.

This kernel takes the medium as given: it must already describe the reactor at
power.

**Estimated error of the answers.** The backward error says by how much each
equation of the system is missed, which is not the error of a reported number.
Near the pole at zero frequency an answer can be far less accurate than that
measure suggests. `feedback.kernel` and `at_power.kernel` therefore also return
`answer_error` (by frequency and mode, the largest over the answers) and
`answer_errors` (by answer): an estimate of the error of the power, every
detector response, the outlet temperature, with decay heat the deposited power,
and the salt and graphite temperatures, relative to their size. An answer below
2.2e-308, the smallest normal double, has fewer digits than usual and is judged
by its absolute error over its steady value per unit amplitude. The estimate
covers the solution of the discrete system only, not mesh or model error, and
says nothing about `K_open`, the flux shape, or a temperature far below the
largest one. `inf` means that there is no estimate, not that the answer is
wrong.

`run_noise` stores `answer_error` in `spectra.npz`, reports it in the manifest,
and uses it in its `backward_error` check, mode by mode:

1. A frequency whose backward errors are within `max_backward_error` passes, as
   before.
2. A frequency with a larger backward error also passes when the estimate is at
   most the smaller of `max_backward_error` and 1e-10.
3. Otherwise the check fails (exit code 1).

If the backward errors pass and the estimate is above 1e-6 (or there is none),
a warning is printed; the verdict and the values are unchanged. In the library
the keyword `backward_limit` of the two kernels sets the limit against which the
record lists the entries. For example, the inlet case
`configs/noise/flowing_slab_1g_feedback_inlet.yaml` with both temperature
coefficients set to 0.0 has an outlet oscillation that dies out below the
smallest normal double. Its thermal backward error reaches 1.41, five
frequencies are accepted by the estimate, and the run exits 0.

The kernels and states themselves are unchanged. The estimate costs time.
Without salt-carried decay-heat families it adds a few milliseconds per
frequency on 512 cells (at most 15 ms on the systems timed). With them the
added time grows with the number of families. With the 37 families of
`configs/feedback/decay_heat_u235.yaml` carried by the salt it is about as long
as the kernel itself: on one of our machines 1.3 s against 0.7 s per frequency
without the estimate (512 cells as thermal nodes, two modes, 150 rad/s, one
BLAS thread). It grows with the number of cells too: with two salt-carried
families and 4096 cells it was 236 ms. On the route `'loop'` with one thermal
node and two salt-carried families it depends strongly on the families' data:
13 to 121 ms on 512 cells and 0.23 to 2.1 s on 4096 cells, over our machines and
family pairs, at 150 rad/s.

### 5.3 The steady state at power

`at_power.solve` computes that state for a flowing slab. Temperatures follow from
the power shape $`p_j`$ (sum 1), and cross sections from the temperatures:

```math
\begin{aligned}
T_j &= T_{j-1}+\frac{P_0\,p_j}{W_c}, \qquad
\Gamma_j = T_j+\frac{(1-\gamma)\,P_0\,p_j}{w_j\,hA},\\
X_{g,i} &= X_{\mathrm{ref},g}+\left(\frac{dX_g}{dT}\right)_{\!s}T_j
+\left(\frac{dX_g}{dT}\right)_{\!g}\Gamma_j ,
\end{aligned}
```

with $`T`$ and $`\Gamma`$ relative to the reference temperature, and the inlet at
$`T_{\mathrm{in}} = (r_TP_0/W_c+\Delta T_{\mathrm{offset}})/(1-r_T)`$. The flux and
the temperatures are iterated until the largest change is below $`10^{-10}`$ K. The
state is made critical by one factor on all production cross sections,

```math
\nu\Sigma_f^{\mathrm{crit}} = \frac{\nu\Sigma_f}{k_{\mathrm{hot}}},
```

with $`k_{\mathrm{hot}}`$ the eigenvalue of the hot system. This stands for a rod
or a change of the fuel concentration. With `control='power'` the power is found at
which $`k_{\mathrm{hot}}`$ reaches a given value `k_target`, within the bracket
`power_bracket_W`. The reference system is critical, so a `k_target` below 1 stands
for the reactivity that the rise of the temperatures takes away. There is no
steady state for $`r_T\ge1`$ at power, nor for $`hA=0`$ with heat born in the
graphite; both raise an error.

`at_power.kernel` is the closed-loop kernel about this state. The derivatives of
$`\nu\Sigma_f`$ are divided by $`k_{\mathrm{hot}}`$ too.

### 5.4 Decay heat

A family $`k`$ holds the share $`f_k`$ of the fission energy and decays with
$`\lambda_k`$. The prompt share is $`1-f_d`$, with $`f_d=\sum_kf_k<1`$, so no heat is
counted twice. With $`\pi(x)`$ the power density by fission, families in the salt
and in the solid obey

```math
(s+\lambda_k)\,h_k+u\,\frac{dh_k}{dx}=f_k\,\pi, \qquad
h_k(0)=r_k\,e^{-(\lambda_k+s)\tau_L}\,h_k(L), \qquad\text{and}\qquad
(s+\lambda_k)\,h_k=f_k\,\pi .
```

The heat of node $`j`$ is $`(1-f_d)\,\pi_j+\sum_k\lambda_k\int_jh_k\,dx`$. The
steady shares released in the core, the loop, and salt that does not return add
to one. Heat released in the loop is recorded but does not warm
the returning salt. The results keep `power` (fission) apart from
`deposited_power`.

`decay_heat.from_yaml` reads a table of families; `configs/feedback/` has
`decay_heat_u235.yaml` and `decay_heat_u233.yaml` for thermal fission.
`emitter_transport` carries the salt families: by default exactly along the
salt, with production linear in each cell and no upwind damping.

### 5.5 Salt expansion

`density_void.SaltExpansion` adds the loss of salt density. For $`\beta_V`$ (1/K)
the volume expansion coefficient and $`s_X`$ the salt's share of a cross section,

```math
\frac{d\Sigma_a}{dT}=-\beta_Vs_a\Sigma_a,\qquad
\frac{d\nu\Sigma_f}{dT}=-\beta_Vs_f\,\nu\Sigma_f,\qquad
\frac{d\Sigma_{s}}{dT}=-\beta_Vs_s\Sigma_{s},\qquad
\frac{dD}{dT}=+\beta_Vs_DD .
```

A change of $`D`$ changes the leakage. For the face between cells $`i`$ and $`j`$ with
$`S=\Delta x_iD_j+\Delta x_jD_i`$ the conductance changes by

```math
\delta K=\frac{2\,\Delta x_i\,D_j^2}{S^2}\,\delta D_i
+\frac{2\,\Delta x_j\,D_i^2}{S^2}\,\delta D_j ,
```

and at a `zero_flux` face the loss changes by $`2\,\delta D_b/\Delta x_b^2`$. At
vacuum and `robin` faces $`D`$ does not enter the boundary condition, so the
derivative there is zero. The salt speed is held, and the graphite does not
expand.

### 5.6 Void

**Void feedback.** A void law, `density_void.VoidLaw`, gives the change of the
mean void $`\alpha_0`$ with the salt temperature of the node and the core
pressure, $`\delta\alpha_j=c_TT_j+c_P\,\delta P/P_0`$, where $`P`$ is the
pressure, not the power. `density_void.VoidChannels` takes the temperature
part as feedback. The pressure is not computed: its fluctuation is prescribed,
as a perturbation mode, `density_void.PressureMode`, of `feedback.kernel` or
`at_power.kernel`. For an ideal gas that moves with the salt
(`density_void.ideal_gas_void_law`),

```math
c_T=\alpha_0(1-\alpha_0)\left(\frac{1}{T_K}-\beta_V\right),\qquad
c_P=-\alpha_0(1-\alpha_0),
```

with $`T_K`$ the absolute temperature. The cross sections change as in section
5.5 with $`\beta_V\,dT`$ replaced by $`\delta\alpha/(1-\alpha_0)`$. A model that
contains the same effect twice, for example a measured salt coefficient that
already includes expansion, is refused.

**Void noise.** `void_noise` treats a small void, $`\alpha_0<0.01`$, with two
independent sources:

```math
\delta\alpha=-\alpha_0\,\frac{\delta P}{P_0}\quad\text{(compression)},\qquad
\delta\alpha=\alpha_0\,\theta\,\Lambda_L(\omega)\,e^{-i\omega x/u_g}
\quad\text{(carried)},
```

where $`\theta`$ is the relative fluctuation of the gas content at the inlet and
$`u_g`$ the gas speed. $`\Lambda_L=\varphi/(1-r\varphi e^{-i\omega L/u_g})`$ sums the
passes, with $`\varphi=(1+i\omega\tau_L/n)^{-n}`$ for a loop of $`n`$ equal mixed
volumes or $`e^{-i\omega\tau_L}`$ for plug flow, which is refused with $`r=1`$. The
spectra of the two sources add. The gas
speed is $`u_g=u\,(1-\alpha_0)/(K_B-\alpha_0)`$ with $`K_B=1`$ by default.

`void_noise` also holds local sources of temperature or void with a white,
Lorentzian, or flat band spectrum. A warm plume carried by the salt from $`x_s`$
cools to the graphite as

```math
T(x)=T_s\,e^{-\kappa(x-x_s)},\qquad
\kappa=\frac{i\omega}{u}\left(1+\frac{a_f}{i\omega+a_g}\right),\qquad
a_f=\frac{hA}{M_f},\quad a_g=\frac{hA}{M_g},
```

for one pass, with $`T=0`$ upstream. The graphite follows with
$`\Gamma=T\,a_g/(i\omega+a_g)`$. A Poisson stream of bubbles has chosen sizes,
rate, and rise speed, and bubbles may return through the loop with a given
probability. It is synthetic: no measured size, rate, or rise speed stands
behind it.

**Channel flow.** `void_noise.flow_source` describes a fluctuation $`\delta u_c`$ of
the speed in some columns of an x-z core, and `void_noise.channel_flow_forcing`
gives its source, $`b=-\sum_c\delta u_c\,(\partial A/\partial u_c)\,x_0`$ with
$`\partial A/\partial u_c`$ taken at $`\omega=0`$. The total flow is either free
(`none`) or held by an opposite change in the other columns (`conserved`). With a
`mixed` inlet the flow shares $`w_j`$ change by $`\delta w_j`$ too, and this change
reaches the inlet one loop time later. The inlet row of column $`c`$ and family $`i`$
then has the additional term

```math
\frac{u_c}{\Delta z_0}\left[H_i(\omega)-H_i(0)\right]\sum_j\delta w_j\,C_{0,i,j}(L),
\qquad \delta w_j=\frac{A_j\,\delta u_j-w_j\sum_kA_k\,\delta u_k}{\sum_ku_kA_k} .
```

The loop time is held. `void_noise.disk_flow_source` is the source on the cylinder.

No measurement has verified these source models. The bubbles do not act on the
flow, and there is no two-phase model of the loop.

## 6. Time domain

### 6.1 Equations

`time_domain` steps the deviation $`\delta x(t)`$ from the steady state. With
$`A_0`$ the matrix of chapter 2 at $`\omega=0`$ without the loop entry, and
$`M=\mathrm{diag}(1/v_g;\,1)`$,

```math
M\,\frac{d\,\delta x}{dt} + A_0\,\delta x + \mathcal{L}[\delta x]
= -\delta A(t)\,(x_0+\delta x) + q(t) .
```

The loop term acts on the first cell of each precursor family,

```math
\mathcal{L}[\delta x]_{i,0}(t) = -\frac{u}{\Delta x_0}\,r\,e^{-\lambda_i\tau_L}\,
\delta C_{i,n-1}(t-\tau_L) .
```

The product $`\delta A\,\delta x`$ is kept, so large perturbations can be studied;
`linear=True` drops it. The run starts from $`\delta x=0`$ with an unperturbed
loop.

The base state is either the system as given (`base='system'`) or the same system
with $`\nu\Sigma_f`$ divided by its discrete eigenvalue (`base='fv_critical'`). The
first keeps the critical offset of section 3.4 and can drift slowly; the second
is an exact steady state of the mesh equations.

### 6.2 Time steps

The scheme is Crank-Nicolson. Backward Euler is available as a check of first
order. The step divides the loop time exactly, $`\Delta t = \tau_L/m`$, so the
returning salt is read from a stored value and never interpolated. With $`T`$ the
period of the perturbation, $`\Delta t \le T/256`$ by default
(`time_domain.step_size`). Before a gain is measured the run settles for

```math
t_s = \max(10\,T,\; 20\,T_c), \qquad
T_c = \max\left(\tau_L + \frac Lu,\; \frac{1}{\lambda_{\min}}\right),
```

with $`T_c = 1/\lambda_{\min}`$ for fuel at rest. With temperature feedback the
limit $`10\max[M_g/hA,\;M_f/(W_c+hA)]`$ is added (symbols in section 5.1; at rest
$`K_s`$ replaces $`W_c`$).

### 6.3 Link to the frequency domain

A run with $`a(t)=a_0\cos\omega t`$ is fitted over ten periods by
$`c_1\cos\omega t + c_2\sin\omega t`$ and a cubic drift. The gain is
$`K = (c_1 - ic_2)/a_0`$. For a small amplitude it tends to the kernel of
the time-stepped system, which `time_domain.discrete_kernel` gives directly:

```math
K = R\left[A_0 + i\omega' M + \mathcal{L}(\omega)\right]^{-1} b,
\qquad \omega' = \frac{2}{\Delta t}\tan\frac{\omega\Delta t}{2} .
```

$`R`$ is the detector row. The loop keeps the true $`\omega`$, since its delay is
exact. The difference
between this kernel and that of chapter 4 is the error of the time step.

### 6.4 Perturbations and limits

Absorption, fission, and source modes take a sinusoid, any function of time, or
a sampled record. A speed fluctuation is a linear source, except for a change of
the flow in the whole circuit, which can be stepped with the full nonlinearity
for a relative amplitude below 1. That run uses steps of equal salt volume, so
that the delay stays exact while the loop time changes. Temperature feedback is
stepped together with the neutrons, with the products of temperature and flux
kept. Systems with coefficients per cell are accepted for cross-section modes.

Not available in time: decay heat, a heat exchanger in the loop, a separate heat
speed, salt expansion, void, detector electronics, and temperature feedback
with a speed fluctuation. The spatial errors are those of the finite-volume
system.

## 7. Transient fission matrix

### 7.1 Matrices and orientation

A Monte Carlo eigenvalue run tallies, per source neutron, the fission neutrons
produced in spatial bin $`d`$ by neutrons born in bin $`b`$: $`M[d,b]`$, destination
first. Each fission site carries the bin of its birth. With $`s_b`$ the share of
source neutrons born in $`b`$,

```math
M[d,b]=s_b\,G[d,b], \qquad G = M\,\mathrm{diag}(1/s),
```

and $`G[d,b]`$ is the number of neutrons produced in $`d`$ per neutron born in $`b`$.
At a converged source $`\sum_bM[d,b]=k\,s_d`$, so $`s`$ comes from the row sums of
$`M`$. The largest eigenvalue of $`G`$ is then $`k`$ by construction, which makes it a
check of the arithmetic and not of the physics.

The matrices are separate for the type $`h`$ of the birth (0 prompt, $`f`$ delayed
family) and for the type $`i`$ of the neutron produced. They are written
$`M_i^{(h)}`$ and $`G_i^{(h)}`$. Prompt production is the total production less the
delayed families.

Each neutron is also scored with the power $`\tau^n`$ of its time from birth to
fission, $`n=1,2`$, in seconds:

```math
T[d,b]=\frac{M_1[d,b]}{M_0[d,b]},\qquad
c_2[d,b]=\frac{M_0M_2}{M_1^2}-1 .
```

$`T`$ is the mean time, $`c_2`$ the relative variance. `tfm.dataset.TFMDataset`
loads exports, `tfm.readers` and `tfm.validate` check them, and `tfm.layout`
holds the bin order.

### 7.2 Time distribution

Each entry needs the transform $`F[d,b](s)`$ of the distribution of the time from
birth to fission. `tfm.kernels` offers:

- `two_moment` (default), which has the correct $`T`$ and $`c_2`$. For $`c_2\ge1`$ it
  is a sum of two exponentials,

```math
F(s)=\frac{p_1}{1+sT_1}+\frac{p_2}{1+sT_2},\quad
p_{1,2}=\frac{1\pm\sqrt{\rho}}{2},\quad \rho=\frac{c_2-1}{c_2+1},\quad
T_{1,2}=\frac{T}{2p_{1,2}} ,
```

  for $`0<c_2<1`$ a gamma distribution, $`F(s)=(1+sTc_2)^{-1/c_2}`$, and for $`c_2=0`$
  a fixed delay, $`F(s)=e^{-sT}`$. Values of $`c_2`$ below zero by more than roundoff
  are refused.
- `binned`, from a tally in time bins of a fixed-source run. With the share $`w_j`$
  in bin $`j`$ of center $`t_j`$ and width $`\Delta t_j`$,

```math
F(s)=\sum_jw_j\,e^{-st_j}\,\frac{\sinh x_j}{x_j},\qquad
x_j=\tfrac12s\,\Delta t_j .
```

- `binned_moment`, the same with a linear slope inside each bin, chosen so that
  the mean equals $`T`$. The second moment is not matched. A slope that would make
  the density negative is cut, and the mean is then not matched; such elements are
  flagged.
- `exponential`, `instantaneous`, and exact transforms for test problems.

### 7.3 The kernel and the critical state

A birth of family $`f`$ follows the fission that made it after the precursor decay,

```math
H_0=1,\qquad H_f(s)=\frac{\lambda_f}{\lambda_f+s} .
```

The state $`x`$ is the birth rate by type and bin. The one-generation kernel is

```math
K(s)[(i,d),(h,b)]=\frac{H_i(s)}{k}\,G_i^{(h)}[d,b]\,F_i[d,b](s) .
```

By default $`F_i`$ comes from the moments summed over the birth types and is the
same for every $`h`$ (`born_kernels='independent'`). With
`born_kernels='resolved'`, as in the cases of section 9.4, each birth type has
its own $`F_i^{(h)}`$. Where the delayed production has no moments, those of the
total less the prompt production are used for all families.

By default the delayed families share one birth type (`pooled`), so that the
state has a prompt and a delayed part and $`H_i`$ enters as a sum over families;
`family` keeps them apart, and `blind` drops the birth type.
`tfm.operator.TFMOperator` builds $`K`$. The factor $`1/k`$, with $`k`$ the largest
eigenvalue of the assembled matrix at $`s=0`$, makes the state critical,

```math
K(0)\,x_0=x_0,\qquad \psi^TK(0)=\psi^T,\qquad \sum x_0=1,\qquad \psi^Tx_0=1 .
```

$`\psi`$ is the importance of a birth. For energy-dependent births, `tfm.energy`
adds columns for source neutrons with the spectrum of the neutrons removed by a
perturbation.

### 7.4 Kinetic parameters

With $`G_i`$ the full block matrix of births of type $`i`$ and $`\circ`$ the product
of elements,

```math
\beta_f=\frac1k\,\psi^TG_f\,x_0,\qquad
\Lambda=\frac1k\,\psi^T\Big(\sum_iG_i\circ T_i\Big)x_0 .
```

$`\Lambda`$ is the mean time from birth to the fission that makes the next birth,
weighted by importance. Close to $`s=0`$ the response has a pole with the residue

```math
\rho_1=-\psi^T\frac{dK}{ds}(0)\,x_0=\Lambda+\sum_f\frac{\beta_f}{\lambda_f} .
```

**Birth types matter for $`\beta`$.** Delayed neutrons are born with lower energy
than prompt neutrons, so their chance to cause a fission differs. A type-blind
matrix gives all neutrons born in a bin the same importance, and its $`\beta`$ is
not the effective delayed fraction. The born-type matrix gives delayed births
their own columns and importance. Compare it with the value by iterated
fission probability, which the exports carry: $`\beta_{\mathrm{eff}}=N_\beta/N_0`$
with $`N`$ the exported numerators and denominator. The time that compares with
$`\Lambda`$ above is $`N_t/N_0`$; OpenMC's generation time is
$`\Lambda_{\mathrm{eff}}=N_t/(kN_0)`$.

### 7.5 Response

With a source $`q`$ of births, a detector row $`R`$, and direct terms that reach the
detector without a further generation,

```math
Y(\omega)=R(i\omega)\,[I-K(i\omega)]^{-1}\,q(i\omega)+\text{direct} .
```

Near $`\omega=0`$ the matrix is almost singular. `tfm.frequency.solve` splits off
the fundamental mode and forms $`I-K(s)`$ as $`[I-K(0)]+[K(0)-K(s)]`$, the second
part without subtraction of nearly equal numbers. In an adjoint solve a state
that no path of couplings joins to the detector has the exact value 0; where
the componentwise backward error of the solve exceeds $`10^{-13}`$, these
states, found from the nonzero pattern alone, are set to 0, and the kernel and
the error are formed again. Modes (`tfm.modes`) are:

- a source of births;
- production, $`\nu\Sigma_f(1+\varepsilon w_d)`$ in bin $`d`$:
  $`q=\varepsilon\sum_iH_i\,w\circ P_i`$ with $`P_i=G_ix_0/k`$, and the direct term
  $`\varepsilon\sum_dw_dP_d`$ in a production detector. With flow, $`H_i`$ in this
  source is the operator $`E_i(s)`$ of 7.7, applied to $`w\circ P_i`$ ($`i=0`$,
  prompt, is unchanged);
- absorption, $`\Sigma_a(1+\varepsilon w_d)`$: each neutron removed counts as a
  negative birth in its place and of its own birth type,
  $`q_B[(h,d)]=-\varepsilon w_dA_0^{(h)}[d]`$ with $`A_0`$ the steady absorption.
  The births are $`(I-K)^{-1}Kq_B`$. Production and absorption detectors also read
  $`q_B`$, absorption detectors the extra absorptions $`\varepsilon w_dA_0[d]`$ too,
  and the births detector neither. This is exact with one energy group only.

Detectors (`tfm.detectors`) read births, production at the instant of fission,
or absorption, absolute per unit steady birth rate or relative to their own
steady value.

### 7.6 Comparison with point kinetics

With $`D(s)=s\Lambda+\sum_f\beta_fs/(\lambda_f+s)`$ and
$`N(s)=1-\sum_f\beta_fs/(\lambda_f+s)`$, the point-kinetics responses of the total
birth and production rates per unit steady birth rate are:

| Mode | Births | Production |
|---|---|---|
| source | $`(1+s\Lambda)/D`$ | $`1/D`$ |
| production | $`N\,(1+s\Lambda)/D`$ | $`(1+s\Lambda)/D`$ |
| absorption | $`-N/D`$ | $`-1/D`$ |

The table is for a core-uniform change of production or absorption and a source
of shape $`x_0`$; `tfm.compare` weights a local perturbation by its importance and
forms the ratio of matrix to point kinetics. The forms are exact for an infinite
one-group medium with exponential times, a good first test of a new code. In a
real core a difference mixes space, energy, and time-distribution effects.

### 7.7 Flowing fuel

Precursors made in bin $`d`$ decay in bin $`d'`$ with

```math
E_f(s)[d',d]=\int_0^\infty\lambda_f\,e^{-(\lambda_f+s)t}\,P(t;\,d'\,|\,d)\,dt ,
```

$`P`$ the probability that salt from $`d`$ is in $`d'`$ after the time $`t`$. At rest
$`E_f=H_f\,I`$. The kernel becomes

```math
K_{\mathrm{flow}}(s)=\frac1k\Big[G_0\circ F_0+\sum_fE_f(s)\,(G_f\circ F_f)\Big].
```

For plug flow with residence time $`\tau_j`$ in bin $`j`$ and $`a=\lambda_f+s`$, the
share that decays in its own bin is $`\lambda_f\tau_d\,\varphi_2(a\tau_d)`$ and in a
bin downstream

```math
\varphi_1(a\tau_d)\,e^{-a\sum\tau}\,\lambda_f\tau_{d'}\,\varphi_1(a\tau_{d'}),
\quad \varphi_1(z)=\frac{1-e^{-z}}{z},\quad
\varphi_2(z)=\frac{z-1+e^{-z}}{z^2} ,
```

the sum over the bins between. Salt that comes back through the loop gains
$`r\,e^{-a\tau_L}`$ per pass. `tfm.flow` builds $`E_f`$ for channels and for networks
with mixed volumes, for which the share is $`\lambda_f\tau/(1+a\tau)`$. The
reactivity lost by circulation is $`1/k_{\mathrm{flow}}-1/k_{\mathrm{static}}`$.

Approximations: neutron transfer from fuel at rest, a fixed birth shape and even
precursor production inside a bin, one delayed spectrum for pooled families, a
prescribed flow, and no temperature feedback. The flowing kernel was checked
against exact one-group problems, not against Monte Carlo with moving fuel.

The flow is given in the case file, under `operator`. For example,

```yaml
operator:
  flow:
    network: {kind: msre, tau_core_s: 8.4, tau_circuit_s: 25.2}
```

gives the core transit and the whole circuit times in seconds. The kinds `msre`,
`stagnant`, and `explicit` and their keys are defined in
`src/msrnoise/schemas/tfm_case.schema.json`.

A case with `operator.flow` takes salt volumes from MSRE exports of
`tools/tfm_openmc.py`, without a volume record. The `--volumes` file must hold
`C2_salt_eq_volume_cm3` (`C1_` on mesh `C1`), the salt volume with the sample
basket counted at its salt fraction. `tools/tfm_rerun.py volumes` writes such a
file, and `export` passes it on. Replicas must hold equal volumes.

### 7.8 Statistics

Uncertainties come from independent runs with different seeds, never from
element tally errors, which are correlated. For $`R`$ runs the standard error of the mean is $`\mathrm{sd}/\sqrt R`$, with a
$`2\times2`$ covariance for a complex value.

A result such as $`\beta`$ or $`Y`$ is a nonlinear function of the matrices and has a
bias proportional to $`1/N`$, $`N`$ the number of histories. Form the result from the
**pooled** matrices of all runs and use the jackknife. With $`\theta`$ from all runs
and $`\theta_{(-j)}`$ without run $`j`$,

```math
\text{bias}=(R-1)\left(\overline{\theta_{(-j)}}-\theta\right),\quad
\mathrm{se}^2=\frac{R-1}{R}\sum_j\left(\theta_{(-j)}-\overline{\theta_{(-j)}}\right)^2 ,
```

and the corrected estimate is $`\theta-\text{bias}`$. The mean of the results of
single runs has a bias about $`R`$ times larger. A kernel from fixed-source runs
adds its own error, found from its replicas in the same way
(`tfm.uncertainty`).

With a set of $`n`$ independent fixed-source kernels, `tfm.uncertainty` adds the
kernel term $`\mathrm{se}_{\mathrm{ker}}`$ from the spread of the per-kernel
replica means, or from the jackknife over the leave-one-out pooled kernels
(`kernel_term: jackknife`). The comparison of half pools splits the $`n`$
kernels into two halves of $`n/2`$ (`half_splits`; three splits at $`n=4`$),
forms $`K_{H}`$ for each half as the replica-mean primary with the pooled
kernel of the half, and reports, for each observable, the fraction of grid
points strictly above 100 rad/s where
$`|K_{H1}-K_{H2}| \le 4\,\mathrm{se}_{\mathrm{ker}}`$, with the whole set's
$`\mathrm{se}_{\mathrm{ker}}`$.

The comparison of half pools was first planned as a test: a split passed, for
an observable, when at least 90% of its grid points above 100 rad/s satisfied
$`|K_{H1}-K_{H2}| \le 4\,\mathrm{se}_{\mathrm{ker}}`$. After the results it was
made a reported value, not a test.

The reason is a ceiling. Suppose the response $`K`$ of a pool is linear in the
kernels: a term common to pools of one size plus the mean of one term per
kernel. The half difference then follows from the leave-one-out responses
$`K_{(-j)}`$ (the response with every kernel but $`j`$ pooled),

```math
K_{H1}-K_{H2} = -\frac{2(n-1)}{n}\sum_j e_j K_{(-j)},
```

with $`e_j=+1`$ for a kernel in the first half and $`-1`$ in the second. This
linear form limits the ratio
$`|K_{H1}-K_{H2}|/\mathrm{se}_{\mathrm{ker}}`$ to at most $`2\sqrt{n-1}`$: 3.46
at $`n=4`$, 4.47 at $`n=6`$, and 5.29 at $`n=8`$. With four kernels the ceiling
lies below 4, so the comparison cannot fail unless $`K`$ is far from linear in
the kernels. In a run the linear form holds only approximately. It was checked
on four stored TRIGA results with $`n=4`$ (meshes A and R1, each with 20 and
with 60 replicas), above 100 rad/s. There the computed half difference differs
from the one the linear form gives by at most
0.02 $`\mathrm{se}_{\mathrm{ker}}`$ on mesh A and
0.39 $`\mathrm{se}_{\mathrm{ker}}`$ on mesh R1, and the largest ratio found is
3.18, below the ceiling of 3.46.

### 7.9 Further modules

`tfm.manufactured` and `tfm.manufactured_mg` build exact matrices from the
finite-volume equations and one-speed slab transport.
`tfm.verification` compares derivatives and residues with independent formulas.
`tfm.realization` writes the kernel as a linear system in time for exponential
and two-exponential distributions. `tfm.wp5` computes the scalars used in other
published forms of the method, [Laureau et al., *Nucl. Eng. Des.* 316 (2017) 112](https://doi.org/10.1016/j.nucengdes.2017.02.022)
and [Mascolino and Haghighat, *Nucl. Sci. Eng.* 198 (2024) 592](https://doi.org/10.1080/00295639.2023.2197844).
`workflows.run_tfm` runs a case, with `workflows.tfm_exports` for cases on
exports.

## 8. Group constants from OpenMC

`surrogate.SurrogateSet` holds few-group constants condensed from a Monte Carlo
run of a real geometry, stored as `surrogate.npz` with a `manifest.json`. The
package reads, checks, and uses such a set. Section 9.4 has the Monte Carlo runs
for two-group TRIGA constants; there is no general import program.

### 8.1 Contents and layouts

With $`r`$ the region and $`g`$ the group (0 the fastest), the arrays are `D`, `v`,
`sigma_a`, `sigma_t`, `nu_sigma_f`, `chi_prompt`, and `flux` with axes $`(r,g)`$;
`scatter` with axes (region, to, from); `beta` and `chi_delayed` with axes
(family, group), where the group of `beta` is that of the neutron that causes the
fission; and `lambda` by family, increasing. Units are cm, s, and 1/cm. Each
array may carry a standard error with the suffix `_std`.

Regions follow one of three layouts: `z` for slices, `xz` with
$`r=i_zN_x+i_x`$, and `rz` with $`r=i_zN_r+i_r`$. Methods convert a set to the inputs
of the solvers: `regions` and `cell_arrays` for a slab, `cell_arrays_rz` for the
cylinder of `fv2d`, `material_set` for a YAML material, and `basis_state` for
`mpact`.

A set of one's own is made as a `surrogate.SurrogateSet`, and its `write` makes
both files. The docstring of `surrogate` describes them and the manifest.

### 8.2 Diffusion coefficients

There are two definitions. The first is $`D=1/(3\Sigma_{tr})`$ with the transport cross
section of the P1 in-scatter approximation, averaged over the region with the
flux. The second is made from quantities averaged over planes, with the axial
current $`J_z`$ as weight,

```math
D_z=\frac{1}{3\,\Sigma_{tr,J}},\qquad
\Sigma_{tr,J,g}=\frac{\mathcal T_{z,g}-\sum_{g'}S_{1,g'\to g}}{J_{z,g}},
```

with $`\mathcal T_{z,g}`$ the total reaction rate weighted by the direction cosine
and $`S_{1,g'\to g}`$ the P1 scattering into the group. The second suits a slab
made from a core with voided or streaming channels.
`surrogate.with_plane_homogenization` puts it into a set in the `z` layout, from a
file `plane.npz`, for which this release has no program. The docstring of the
function lists the contents. The function takes only sets of the two reactors of
this release, TRIGA and MSRE. Slices where the
current is too small to resolve keep the first definition. The transverse leakage
per flux is stored as `transverse_leakage`; the methods of section 8.1 add it to
$`\Sigma_a`$. In the `rz` layout `D_z` acts
along the axis and `D` along the radius.

### 8.3 Critical state

`surrogate.lambda_mode` solves for the eigenvalue $`k_{FV}`$ of the largest mode,
fuel at rest or flowing with a loop, divides $`\nu\Sigma_f`$ by it, and returns the
flux, the precursors, and the adjoint. With `refine=1` (the default is 0) a Newton
step brings the state to roundoff; use it for a state that goes to
`noise_sim.cell_system`, which makes a noise system from it.
`surrogate.static_state` and `surrogate.flowing_state` solve for a set in the `z`
layout without that step (`flowing_state` takes only sets marked as flowing fuel).
Such a state is critical on its own mesh, so the low-frequency limit of section
3.4 does not apply.

### 8.4 Limits

A diffusion set condensed from a Monte Carlo run is a model. Agreement of the
eigenvalue or flux does not verify a frequency response. Few groups, one $`D`$
per direction, and frequency-independent constants are its main approximations.

## 9. Running and checking

### 9.1 Install and run a case

In a clone, with Python 3.12 or later:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -c constraints.txt -e '.[test,io]'
```

Three commands run a case file and write a fresh output directory:

```sh
.venv/bin/python -m msrnoise.workflows.run_case configs/cases/t1_flowing_slab_1g.yaml --output-dir out/transfer
.venv/bin/python -m msrnoise.workflows.run_noise configs/noise/flowing_slab_1g_windows.yaml --output-dir out/noise
.venv/bin/python -m msrnoise.workflows.run_tfm configs/tfm/v5_fv_manufactured_1g.yaml --output-dir out/matrix
```

- `workflows.run_case` compares the finite-volume response with a reference
  solution (sections 3.2 and 3.6).
- `workflows.run_noise` computes the kernel, detector spectra, coherence, phase,
  and band variances, with temperature feedback if the case has it.
- `workflows.run_tfm` evaluates a fission matrix, here a manufactured one with an
  exact answer.

**Exit codes.** 0: all checks pass. 1: a check fails; all outputs are written.
2: invalid input or another error; no `manifest.json`.

**Outputs.** Each run writes `resolved_config.json`, one `npz` file
(`transfer_function.npz`, `spectra.npz`, or `tfm_kernel.npz`), and last
`manifest.json` with checks, versions, and hashes, which marks a complete run.
Files are never overwritten.

### 9.2 Tests

```sh
.venv/bin/python -m pytest tests/ -q -rs
```

runs the test suite and names the reason of each skipped test. Compare two machines with a tolerance: the last digits
depend on the linear-algebra library and the thread count.

No test runs `tfm.wp5.summarize`, `tfm.operator._pool_born_types`, or
the adjoint rows `row_e` and `row_x` of `emitter_transport`. The
`manufactured` source kind of `run_tfm` is run only by the workflow's case
steps, not by the tests.

### 9.3 Known limits

1. Below 0.1 rad/s the included flowing cases are outside the verified band.
   With the default critical state their results are not usable there;
   `critical_state: own` removes the offset of that state, not the other mesh
   errors (section 3.4).
2. Upwind transport damps carried patterns and temperature waves at high
   frequency (sections 4.4 and 5.1).
3. A slab has one salt speed; `fv2d` takes one per column. The flow is
   prescribed, without momentum, turbulence, or cross flow.
4. The absorption mode of the fission matrix is exact with one group only.
5. Counting statistics (Feynman-alpha, Rossi-alpha) and transport to detectors
   outside the vessel are not included.
6. Exact solutions verify equations and code, not the models against a reactor.

### 9.4 Rerunning the matrix paper

The release holds inputs and programs of the paper on transient fission
matrices. The paper is not yet published. No run outputs are attached, only
summary values to compare with.

`reactors/` holds the models, tallies, and salt volumes, `configs/tfm/rerun.yaml`
the run groups, `configs/tfm/rerun_*.yaml` the settings of the kernel cases, and
`configs/tfm/paper_numbers.json` the printed numbers with their run group and
class, and `configs/tfm/expected_values.json` the values that our runs gave, with
their errors. `tools/tfm_rerun.py` runs the steps below; `tools/tfm_openmc.py`
writes the matrices (appendix A). `scripts/tfm_paper_numbers.py` compares a
rerun with the paper, with the diffusion model of
`scripts/tfm_paper_diffusion.py`.

**OpenMC.** The tallies need filters of a public fork (birth bin and family,
powers of time since birth). One build, of commit 407ddfefc, runs every
group. The commits in `rerun.yaml` say what made our runs: 93628b560 for the
groups marked * below, and 407ddfefc for all others. It
needs a C++17 compiler, CMake 3.22 or later, and HDF5. In msrnoise, the
steps need `h5py`, which the install of section 9.1 includes. The diffusion
numbers of the last step also need OpenMC's Python package. On Debian or
Ubuntu, the
[OpenMC installation guide](https://docs.openmc.org/en/stable/usersguide/install.html)
names the packages `g++`, `cmake`, `libhdf5-dev`, and `git`.

```sh
git clone https://github.com/ondrejch/openmc.git
cd openmc
git checkout 407ddfefc
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=$HOME/openmc-tfm
cmake --build build -j 4
cmake --install build
/path/to/msrnoise/.venv/bin/python -m pip install .   # for volumes --recompute and numbers
export OPENMC_CROSS_SECTIONS=/path/to/endfb-vii.1-hdf5/cross_sections.xml
```

This build warns "No git tags found" and its executable prints version 0.0.0.
That is expected; the commit hash is what counts.

**Nuclear data.** [openmc.org/data](https://openmc.org/data/) offers ENDF/B-VII.1
twice. Ours is the one under "Official Data Libraries", which the page says was
processed with NJOY 2016.68: the archive `endfb71.tar.xz` (1.7 GB). It unpacks
to `endfb-vii.1-hdf5` with the subdirectories `neutron`, `photon`, and `wmp`.
Our unpacked directory takes 6.2 GB.
The one under "LANL-Based Data Libraries", `mcnp_endfb71.tar.xz`, is another
library; it unpacks to `mcnp_endfb71` with the files of the nuclides directly in
it. The sha256 of our `cross_sections.xml` is
`2789cb61537a56a14b555ca97f439ed14896bd6db9bfe6460e066db3c96843db`; `run`
prints a note, and goes on, when yours differs. The TRIGA and MSRE decks use
`C0`, natural carbon, which this library holds. One-speed groups need no nuclear
data.

**Steps.** A step is run from the msrnoise directory, for example

```sh
.venv/bin/python tools/tfm_rerun.py run --work DIR --groups triga --seeds 1-4 \
    --openmc $HOME/openmc-tfm/bin/openmc --threads 12
```

This needs `generate` with the same `--groups` and `--seeds` first. Here
`--openmc` names the executable of the build above. The work directory
holds one directory per group, set, and seed. `--groups` takes `group` or
`group/set`, `--seeds` numbers and ranges (`1-4,801`). Finished work is
skipped.

- `plan` prints runs, time, memory, and disk; it writes nothing (no `--work`).
- `generate` copies models and tallies and writes settings. `--scale 0.1`
  makes every batch ten times smaller.
- `run --openmc PATH --threads N` runs one directory after another on this
  computer and stops at the first run that fails. It deletes what an unfinished
  run left before starting it again. A run that is still going is not started
  twice (`run.lock`; on a file system without locks, a note says that you must
  see to this).
- `source` writes fixed-source sources from the sites of finished runs: `run`
  those, then `source`, then `run` again.
- `export` writes the matrices. `--delete-statepoint` removes the
  statepoint of each exported run and keeps the source sites that a later run
  needs; the group `diffusion-cross-sections` has no export and keeps its
  statepoints. An export that is already
  there must be complete and made from the statepoint beside it, if that is
  still there; otherwise the run fails, and nothing is deleted or overwritten.
- `volumes` writes the MSRE salt volumes from a shipped table (as `export`
  does). `--recompute` ray traces them (limits: all salt 0.3 %, a bin 1 % of its
  volume; 99 s for us) and needs OpenMC's Python package, whose `libopenmc`
  finds its HDF5 library.
- `evaluate` computes $`K(\omega)`$ for the cases `triga_A`, `triga_R1`,
  `msre_C1`, and `msre_C2`. It writes
  `evaluate/CASE-N-seeds/case.yaml` in the work directory, with your exports and
  their sha256, and runs `run_tfm`. It needs at least three eigenvalue seeds of
  one kind: the same histories, commit, library, nuclear data, geometry,
  materials, and tallies. The TRIGA cases take time-binned kernels from the group
  `triga-fixed-source`: three or more runs, whose spread gives their error; with
  one or two runs, the first alone; with none, the moments of the eigenvalue runs.

Call `export` before `evaluate`, which does not notice an export older than its
run. If the exports or `--threads` change but the number of seeds does not,
delete the old `evaluate/CASE-N-seeds` directory; `evaluate` refuses to
overwrite it.

**To repeat a finished run,** delete `run.json` and every `export*` directory in
its directory, then call `run` and `export`. For a fixed-source run with
another source, delete its directory and start from `generate`.

**Comparing with the paper.** Make your runs as long as ours, that is without
`--scale`, which is only for trying the steps: nothing from shorter runs is
judged. Any number of runs can be compared, with two exceptions: the group
`one-speed` needs all its runs, and the MSRE kernel values above 100 rad/s need
exactly our 60. Times are under **Cost** below. After `run`, `export`, and
`evaluate`,

```sh
.venv/bin/python tools/tfm_rerun.py numbers --work DIR --out DIR/comparison
```

calls `scripts/tfm_paper_numbers.py`, which recomputes the printed numbers and
the kernels of the cases at 13 frequencies. `table.txt` and `table.json` in
`--out`, which must be new, give each number as printed, expected, and computed,
with its limit and verdict; `numbers --help` lists the options.

| Class | How it is compared |
|---|---|
| exact | gives the printed digits, or stays within a printed bound |
| statistical | within the limit below |
| full only (standard errors, bands) | only after all runs of its groups with full histories: within a factor of 1.5, and a count of frequencies within 3; does not decide |
| reported ($`z`$ and counts made from it) | printed, never judged |
| not rerun | not compared |

It *passes* if all of the following hold. The kernel values, counted by
themselves, meet rule 2 as well.

1. Every exact number agrees.
2. Of the statistical numbers, no more than one or 2 %, whichever is more, are
   outside their limits, and none is beyond twice its limit.
3. At least one statistical number is judged. Otherwise the last line is
   "nothing was judged".
4. No kernel result of `evaluate` failed a check.

A calculation that ends with an error also prevents a pass, and so does a
statistical number or a kernel that is not finite.

Exit status 0: passed. 1: not passed, or nothing judged; the table is written.
2: invalid input, an existing `--out`, or another error. Read the line `judged` of the
summary beside `passed`: it says how many statistical numbers were compared.

**Not judged** means that a value stands in the table but does not count. The
table or a note gives the reason:

- A set that the number rests on has runs that are shorter or longer than ours.
  The table still gives both values, their difference, and both standard errors.
  Other sets are judged.
- The MSRE kernel values above 100 rad/s (316, 1000, 3162, and 10,000 rad/s),
  the gains and angles between the meshes in the two decades above 100 rad/s,
  and the largest gain and phase spread over the grid are judged only with
  exactly 60 runs ("fewer runs than ours" or "more"). The shape of an MSRE
  element kernel is taken from all eigenvalue runs together, so it depends
  slightly on how many there are. The scatter between runs does not show this.
- A set that is needed was not run, the number rests on one run on both sides,
  its error does not come from the scatter between runs, or your runs do not
  have the value (for example, no frequency above a band).

**Limit of a statistical number.** With $`n`$ runs of ours and $`m`$ of yours,
and standard deviations $`s`$ and $`s'`$ for one run,

```math
S^2=\frac{(n-1)\,s^2+(m-1)\,s'^2}{n+m-2},\qquad
|x-x_{\mathrm{exp}}|\le\max\Bigl(t\,S\sqrt{\frac1n+\frac1m},\ \mathrm{tol}\Bigr).
```

Student's $`t`$ with $`n+m-2`$ degrees of freedom exceeds $`t`$, on either
side, with a probability of 0.27 %. The least limit tol is 2e-4 for $`k`$
(0.02 % for a relative difference of $`k`$), 0.1 % of the value for delayed
fractions, times, and decay constants, 0.1 % of the expected modulus for a
kernel value, and otherwise half of the last printed digit. A number that rests
on several sets of runs adds their variances. With few runs the limit is wide,
and only large differences show. For a number outside, check the build and
settings, then add runs. A rerun that is right still fails as a whole in about
2 to 5 % of cases.

**Fewer fixed-source runs** than our four shift some values on the finer TRIGA
mesh (R1): late, slow neutrons are rare, so the mean time of a matrix element
comes out low where few histories are counted. With $`n`$ full runs, your value
is compared with $`x_{\mathrm{exp}}+s\,(4/n-1)`$, where $`s`$, the shift that
half of our runs leave, is stored with the expected values. One or two runs
give $`3s`$ (the evaluation then uses the first alone), and three give
$`s/3`$. The table shows the shift. It belongs to the source of our
fixed-source runs: in another source that we tried, the shift of the generation
time was 1.29 times smaller.

Edges of the time bins on R1 that are wrong by up to 2 % are mostly not found.
Where the paper prints a value corrected for the finite number of histories,
the value without the correction is compared, and the table shows both. The
default seeds are those of the paper, so on a like machine agreement shows that
the setup is right, not that independent runs agree.

**Partial sets of runs** can be compared. Missing runs are listed under
"left out", and numbers that need them read "not computed". Full-only numbers
read "only for the full set". Without the result of `evaluate` for a case, its
kernels are not compared, and without the fixed-source runs the TRIGA kernels
are not judged. The diffusion numbers need the statepoints of
`diffusion-cross-sections`, the exports of `triga-mesh-series/birth-types` and
of seeds 701 and 702 (`triga-earlier-fixed-source`), and OpenMC's Python package;
without the package they are left out and named. Run the mesh series and seeds
701 and 702 with one build, since their exports are used together. The numbers
on delayed-born columns and on prescribed salt flow come from
`msre-second-salt` and `msre-columns-and-time-bins`.

56 printed numbers have no script here (class *not rerun*): 26 statements about
our own runs, such as run times and memory, and 1 about how they were made; 16
that need runs with and without the new tallies, or an unmodified OpenMC; 9
from cited work; 2 tests of the OpenMC code; and 2 from an earlier fixed-source
run that is in no group. `paper_numbers.json` names each with its reason.

**Exit status.** 0: everything asked for is written or was there. 1: a run or a
check failed. 2: invalid input or a refusal. 3 (`run`, `source`, `export`,
`evaluate`, and `example`): something asked for is missing; the rest is done,
and the last line names it. A case that msrnoise refuses gives `evaluate` the
status 1, and the cases after it go on. The statuses of `numbers` are given
above. Asked for
are the generated runs and, with `--seeds`, each of these seeds. With `--groups`
alone, a group of which only some seeds are generated is enough.

**A small set** with the TRIGA kernels. Run these commands from the msrnoise
directory after the build, with `OPENMC_CROSS_SECTIONS` set as above:

```sh
.venv/bin/python tools/tfm_rerun.py generate --work out/rerun \
    --groups triga triga-fixed-source --seeds 1-5,801
.venv/bin/python tools/tfm_rerun.py run --work out/rerun --groups triga \
    --openmc $HOME/openmc-tfm/bin/openmc --threads 12
.venv/bin/python tools/tfm_rerun.py source --work out/rerun
.venv/bin/python tools/tfm_rerun.py run --work out/rerun --groups triga-fixed-source \
    --openmc $HOME/openmc-tfm/bin/openmc --threads 12
.venv/bin/python tools/tfm_rerun.py export --work out/rerun --delete-statepoint
.venv/bin/python tools/tfm_rerun.py evaluate --work out/rerun \
    --cases triga_A triga_R1 --threads 12
.venv/bin/python tools/tfm_rerun.py numbers --work out/rerun \
    --out out/rerun/comparison
```

`plan` with the same `--groups` and `--seeds` gives 10.8 hours of runs on 12
threads and 12.5 GB of disk with all statepoints. The evaluation comes on top;
its cost is given under **Cost** below.

The fixed-source run 801 takes its source from the eigenvalue seeds 1 to 5.
`source` waits for all of them, unless `--partial` is given. With
`--seeds 1-4,801`, give `source --partial`. A source made with `--partial`
stays partial even if the other seeds run later. Later steps name the missing
seeds, and `partial_source.json` beside the manifest of an export holds them.
`numbers` still compares such kernels and notes the partial source. Without
`--cases`, `evaluate` computes all four cases, and one without three seeds
ends the step with status 2. Use a new directory for another `--scale`.

For the TRIGA kernels, write the fixed-source sources from at least four full
eigenvalue runs; one full fixed-source run is then enough. msrnoise refuses
these kernels if more than 0.1 % of the production is without a fixed-source
kernel, as can happen with shorter sources.

**Example.** `example --work DIR --openmc PATH` runs `generate`, `run`, `export`,
and `evaluate` on a small set (`--part box` or `triga` runs one half).
Kernels are in `evaluate/CASE-N-seeds/result/tfm_kernel.npz`.

1. A one-speed box, three seeds of $`10^6`$ active histories, without nuclear
   data. Production, mean time, second moment, and delayed-born share must agree
   with the exact values within 0.25 %, 0.25 %, 0.7 %, and 3.5 %.
2. TRIGA on mesh A, three seeds of $`10^5`$ active histories, then `evaluate`.
   Its $`k`$, delayed fraction, and generation time are printed beside those of
   our long runs, with the standard error of the mean of the three runs. They
   are not checked, since the runs are too short for that.

On 12 threads the box took 73 s, and the TRIGA runs with their export took 274 s
and 1.5 GB.

**Cost.** Hours are those of all runs of a group one after another, on 12 threads
of an AMD EPYC 7543P unless noted:

| Group of `rerun.yaml` | Runs | Hours |
|---|---|---|
| `triga` (1e7 active histories each) | 60 | 125 |
| `msre` (1e7 active histories each) | 60 | 57 |
| `triga-fixed-source` | 4 | 1.3 |
| `triga-random-sites` | 8 | 1.5 |
| `triga-mesh-series` * (36 threads, i9-10980XE) | 10 | 1.6 |
| `triga-five-generations` | 12 | 2.3 |
| `msre-second-salt` | 5 | 5.7 |
| `msre-columns-and-time-bins` | 6 | 1.3 |
| `one-speed` * (i7-8700K) | 20 | 1.7 |
| `diffusion-cross-sections` | 5 | 4.9 |
| `triga-single-replica` * (36 threads, i9-10980XE) | 1 | 0.2 |
| `triga-earlier-fixed-source` (i7-8700K) | 2 | 3.0 |

The groups timed on 36 threads are overstated for a smaller computer. On a
processor with 6 cores and 12 threads, using 6 threads, a run of
`triga-mesh-series/mesh-r2` at a tenth of the histories took 87 s (the mean of
three runs), where the table scaled to that size and thread count gives
346 s.

All: 193 runs, 2,512 thread-hours, or 209 h (8.7 days) on 12
threads, if a thread is as fast as ours. `evaluate` adds up to about 1,390
thread-hours (wall time times 12 threads, from our own runs):

| Case | `triga_R1` (fine mesh) | `triga_A` (coarse) | `msre_C2` | `msre_C1` |
|---|---|---|---|---|
| Thread-hours | 1,304 | 38.5 | 39.1 | 4.6 |

The evaluation parts of `numbers` take about 36 thread-hours (an estimate); the
command works for about half a minute even on an empty directory. Runs,
evaluation, and comparison together are up to about 3,900 thread-hours, or two
weeks on 12 threads. The OpenMC runs need at most 4.5 GB of memory and 209 GB of disk; one
evaluation job of ours on the fine TRIGA mesh needed up to 16.2 GB. After
`export --delete-statepoint` 23 GB remain, so export after every few runs; a
TRIGA run holds 2.2 GB until then. Smaller sets, with the estimated standard
error of the type-blind $`\beta`$ relative to the value by iterated fission
probability:

| Set | Hours, 12 threads | Error |
|---|---|---|
| `triga-mesh-series/mesh-r2` | 2.4 | 2 % |
| `triga`, `--seeds 1-4` | 8.3 | 0.7 % |
| `msre`, `--seeds 1-4` | 3.8 | 0.7 % |

The hours are those of the runs. `evaluate` on the four `triga` seeds was not
measured. If its cost is proportional to the number of runs, it is about 90
thread-hours, nearly all for `triga_R1` (an estimate).

**Repeatability.** On another processor type the random histories can differ, so
agreement is statistical, not bit for bit. A TRIGA run repeated with the same
build on the same processor type gave the same final source bank; its means
agreed with ours to about 3e-14 relative, and its standard deviations to about
3e-10.

### 9.5 Rerunning the void-fraction calculations

Two scripts repeat the calculations of the paper on the helium void fraction
in the MSRE (in preparation). `scripts/msre_void_model.py` calculates the
model; `scripts/msre_void_numbers.py` does the arithmetic and writes each
number of the paper beside its recomputed value (`--help`: all options).

**Model.** A slab with one neutron group, six delayed families that leave with
the salt and return from the loop, and salt and graphite temperatures. With
`K(f) = (dP/P)/rho` the response of the power to reactivity, a mean void
fraction `V` at pressure `p` turns a pressure change `dp` into the flux
response `G(f) = (a V/p) K(f)`, `a` the magnitude of the void coefficient.
The sign convention is `exp(+i omega t)`. Here `a` is in dk/k per unit void
fraction, `V` is a fraction, although the paper and the table give it in vol%,
and `p` is absolute. The gas is compressed uniformly and isothermally.

- `r_T` is the part of an outlet temperature change of the salt that returns to
  the inlet: 0, 0.5, or 1. None is preferred; the records use 0.5.
- *baseline* takes 8.46 s as the core transit time of the salt. *calibrated*
  takes the residence time of the precursors in the core that gives the measured
  loss of reactivity by circulation, 2.12e-3 dk/k, which is 13.145 s. The time
  of the whole circuit stays.
- The estimators of the records: E1 is the line power of the flux, less that of
  the record without the test, over that of the pressure; E2 is the cross
  spectrum over the pressure spectrum, averaged over windows; E3 is the ratio of
  the Fourier coefficients. The signal-to-noise ratio, 10 or 1, is the line
  power of the flux at the fundamental over its noise power in 0.0125 Hz.

The inputs, each with its source, are in `configs/void/msre_slab.yaml`. Six
values there are for information and enter no calculation:
`loss.measured_uncertainty`, `loss.circulating_fraction_report`,
`void_coefficient_runs.basket_salt_fraction`, and the three `..._uncertainty`
keys of `test_8MW`. `geometry.cells_coarse` is only compared with the paper.
In `calibration_draws`, the void bounds and limit are in vol%;
`test_8MW.gain_uncertainty_floor` is relative.

The salt removes 8 MW at a core temperature rise of 40 degF, as Kerlin, Ball,
and Steffy state on p. 119 of Nucl. Technol. 10. With `--model`, `numbers` also
solves the response with two other rates: that of the flow, density, and heat
capacity in the design report ORNL-TM-728, and that implied by the core heat
capacity in Table I of the same article.

**Without further input**, in a clone:

```sh
.venv/bin/python scripts/msre_void_model.py run --out out/model --checks
.venv/bin/python scripts/msre_void_model.py records --model out/model \
    --out out/records
.venv/bin/python scripts/msre_void_numbers.py --out out/numbers \
    --model out/model --records out/records
```

- `run`: the reactivity lost by circulation, the residence time that gives the
  measured loss, and the responses `K(f)`, in `model.json`. `--checks` also
  compares with half the cells and with the exact solution without feedback.
  `model.json` holds `cells`, `loss`, `residence_s`, `checks`, and `curves`,
  the real and imaginary parts of `K` at the frequencies `f_hz` for each case.
  With `--checks` and `--release-041`, one process of ours took 785 s on the
  default 4096 cells; `--jobs N` uses N.
- A quick trial on a coarse mesh takes about half a minute:

  ```sh
  .venv/bin/python scripts/msre_void_model.py run --cells 256 --jobs 4 \
      --out out/trial
  ```

  Its numbers are not judged. `--checks` allows differences of 2 %, which coarse
  meshes can exceed, with exit 1: 128 cells gave 3.2 %, and 256 cells 4.6 % with
  `--release-041` but 1.4 % without it. The mesh check always uses half of
  `--cells`.
- `records`: synthetic records of pressure and flux with a known void
  fraction and three estimators, `records.json`. On a 4096-cell model the
  1024 replicates cost about 45 CPU-seconds, 11 s with `--jobs 4`.
  `--replicates` takes fewer: from 32 up, means and standard deviations are
  compared with a statistical allowance; below 32, nothing from the records is
  judged. Medians, largest values, and t statistics
  are judged only with exactly 1024. With one or two replicates, `numbers`
  stops with exit 2, since they give no standard error.
  The file holds the cell count of its model, `model_cells`, and the response
  `K` that it used, `response`. Records from a model not on 4096 cells, or
  without these two entries, are not judged. `numbers` refuses a `--model` whose
  cell count differs, or whose response differs by more than 1e-9, relative.
  Records of `out/model` therefore also go with `out/model-041`.
- `numbers`: takes seconds (`--model` adds about 3 s) and can also run first,
  without `--model` and `--records`.

The model script uses one linear-algebra thread per process unless
`OPENBLAS_NUM_THREADS` or `OMP_NUM_THREADS` is set. With `--jobs`, leave them
unset or set them to 1.

**Digitized figures.** Part of the paper rests on values read from figures of
the two ORNL reports and of the article of Kerlin, Ball, Steffy, and Buckner in
Nucl. Technol. 10, 103. Our readings are files of the tag v0.4.1. Give the same
option to `run`, so that the model is calculated at their frequencies, and to
`numbers`:

```sh
git worktree add ../msrnoise-0.4.1 v0.4.1
.venv/bin/python scripts/msre_void_model.py run --out out/model-041 --checks \
    --release-041 ../msrnoise-0.4.1
.venv/bin/python scripts/msre_void_numbers.py --out out/numbers-041 \
    --model out/model-041 --records out/records \
    --release-041 ../msrnoise-0.4.1
```

**Your own readings** replace ours with `--readings FILE` in both commands.
`configs/void/readings_example.yaml` shows the form: per figure, curves as
pairs of abscissa and ordinate, abscissa ascending. Leave out figures that you
did not read, but give every curve of a figure that you keep, and delete
`example: true`. The values are printed beside those of the paper and never
judged. All numbers of the example are invented; with it, nothing is compared.
`run` checks the file as `numbers` does: every curve of a figure, ascending
abscissas, and positive ordinates except for Fig. 10 of ORNL-TM-2315.

**Void coefficient.** The void fractions that the paper infers from the 1968
tests with its model, and the records, use `a = 0.18` from p. 4 of
ORNL-TM-2315, unless their entry names our own value. The 8 MW test uses
0.447, which ORNL calculated for the 233U salt. The recomputed Table 5 of
ORNL-TM-2318 and the fits to the figures of ORNL-TM-2315 need no `a`.

Our own value, 0.244, is a sensitivity in the paper. It comes from `k` of
`reactors/MSRE-OpenMC_c3` as built, a mean of 20 runs, and of one run with
thinned salt, 850 batches of 200,000 particles. Where `msre_slab.yaml` says our
two OpenMC runs, it means these two cases. The numbers that use our value are
computed from these `k`, stored in that file. You can check the value with two
runs of your own. `--coefficient` then adds the judgment of one line,
`coefficient.ours`, and changes no other.

The two inputs use only standard OpenMC input, readable from version 0.15.0,
which brought the source constraints that they use. We ran them only with the
build of section 9.4, commit 407ddfefc, and its ENDF/B-VII.1 library. With the
defaults, 250 batches of 100,000 particles, each run takes about 7 core-hours,
and one pair of runs has a statistical uncertainty of about 0.006 in `a`.

```sh
.venv/bin/python scripts/msre_void_model.py coefficient decks --out out/decks
export OPENMC_CROSS_SECTIONS=/path/to/endfb-vii.1-hdf5/cross_sections.xml
(cd out/decks/full && $HOME/openmc-tfm/bin/openmc)
(cd out/decks/thin && $HOME/openmc-tfm/bin/openmc)
.venv/bin/python scripts/msre_void_model.py coefficient read \
    --full out/decks/full/statepoint.250.h5 \
    --thin out/decks/thin/statepoint.250.h5 --out out/coefficient.json
```

`read` needs `h5py` and prints the magnitude of `a`, in dk/k per unit void
fraction. Give its result to `numbers` as `--coefficient`.

**The later test at 8 MW with 233U fuel** needs seven measured moduli from
Table I of J. C. Robinson and D. N. Fry, Nucl. Sci. Eng. 42, 397, 1970. They
are in `msre_slab.yaml` with that citation. The gains of its figure are read
with `--release-041` or `--readings`.

**The table.** `numbers` writes `table.txt`, `table.json`, and the values of
the paper's figures in `figure-1.csv` to `figure-4.csv`, as far as the inputs
allow. The list of numbers, with the rule for each, is
`configs/void/paper_numbers.json`. The CSV files hold:

- `figure-1.csv`: for each void fraction of the two models, the printed value
  in vol%, the ends of its rounding interval and of the recomputed one, all four
  divided by the printed value, and whether the intervals overlap.
- `figure-2.csv`: the modulus of a response at each harmonic over that at the
  fundamental, for the report's curves, calculated and measured, and the model.
- `figure-3.csv`: the modulus of `K` against frequency in Hz, model and points.
- `figure-4.csv`: estimated over true void fraction by signal-to-noise ratio,
  estimator, and harmonic, from the closed form and the records, with the
  standard deviation.

Results:

- `agrees` or `disagrees`: compared with the printed digits, or with the
  stated rule. Values transcribed from the reports, which are compared with the
  paper's copy, and settings, chosen or copied values, are not calculated.
- `input missing`: an option above is needed; never counted as agreeing.
- `not judged`: for example your own readings, too few replicates, or a model,
  also that of the records, not on 4096 cells.
- `not rerun`: with the reason, for example a value read by eye or quoted from
  a source. Numbers that need the whole curves of Fig. 4 of ORNL-TM-2318 are
  not rerun, because our reading of these curves is not released. Two of its
  points, for Model A at 0.025 and 0.050 Hz, are in the script, since one
  number of the paper needs them before rounding. The report is public, and
  the eight values that the paper prints from that figure are in
  `msre_slab.yaml` as `printed_responses`.

Of the 983 numbers, 123 are not rerun. In our runs none disagrees: 408 agree
without options, 513 with `--release-041` alone, and 860 with it, the model,
the records, and the coefficient. Of those 860, 663 are calculated, 75 are
transcribed, and 122 are settings. The value of `residence.precision` is
roundoff and depends on the processor: we saw 4.5e-15 to 1.3e-14, against the
limit of 1.5e-14. The two calculated spectra of Fig. 4 of
ORNL-TM-2315 are compared from 0.2 to 1 Hz; points read up to 0.01 decade above
1 Hz count, that being the reading uncertainty of a frequency.

**Exit codes.** `run`: 0 written, 1 written but a check above its limit, 2
invalid input. `records` and `coefficient`: 0 or 2. `numbers`: 0 every judged
number agrees, 1 one does not (the table is written), 2 invalid input.
Outputs are never overwritten. After a change of `msre_slab.yaml`, repeat `run`
and `records`.

### 9.6 Rerunning the salt-speed intervals

Two scripts repeat the calculations of the paper "Coverage of salt-speed
intervals inferred from bubble-induced neutron noise in a molten salt reactor
model" (in preparation): `scripts/salt_speed_model.py` simulates and fits the
records, and `scripts/salt_speed_numbers.py` writes the paper's numbers beside
yours (`--help`: all options).

**Model.** A bare cylinder of flowing fuel holds one vertical channel with
bubbles, which disturb the absorption as they rise, and 48 detectors outside
the wall record the noise. A data set is one or two neutron groups (`1g`,
`2g`) and one of three channel positions (`C1` to `C3`). Each simulated
record is 524 s long. The analyst assumes one bubble speed, the salt's, and
finds a central and a conformal 90 % interval. In further records a second
class of larger bubbles moves faster than the salt by a slip of 1 to 20 cm/s.
A check for a second speed raises 5 % false alarms on records with one speed.

**Read every result with these four statements.**

1. All records are simulated and Gaussian, from the same linear model as the
   fit: those of the sets fixed and averaged on its mesh, all others on one
   twice as fine. The analyst knows the noise, the detectors, and the reactor
   exactly, and the source is white.
2. The fitted speed is limited to 10 to 40 cm/s and the level to 0.1 to 10,
   by choice, while the second bubble class moves at up to 60 cm/s. At the end
   of the range an interval is narrow because the range ends.
3. On a plant the check would also respond to every other misfit, and an alarm
   does not name its cause.
4. The two studies use different random records. A row inside the allowance
   does not show that they are equal.

**Commands.** They need Linux and the install of section 9.1. Each output
directory must be new. The model script runs one linear-algebra thread per
process unless `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`, or
`MKL_NUM_THREADS` is already set: unset them, or set them to 1.

```sh
.venv/bin/python scripts/salt_speed_model.py run --out out/speed --quick --jobs 4
.venv/bin/python scripts/salt_speed_model.py run --out out/speed-1g-C3 \
    --only 1g-C3 --jobs 16
.venv/bin/python scripts/salt_speed_numbers.py --out out/speed-table \
    --model out/speed-1g-C1 out/speed-1g-C2 out/speed-1g-C3 \
            out/speed-2g-C1 out/speed-2g-C2 out/speed-2g-C3
```

Without `--model`, the last script compares only the settings.

**Two modes and their cost,** as measured on our machines:

| Run | Processor time | Elapsed | Memory, all processes |
|---|---|---|---|
| `--quick` | about 20 min | 5 min, 4 processes | 2.4 GB |
| full, one data set | 7.1 to 7.9 h | 27 to 30 min, 16 processes | 13 to 14 GB |
| full, all six in one run | about 27 h | 1 h 45 min, 16 processes | 13 to 14 GB |

The last row is summed from measured parts, not measured as one run. One data
set took about twice the processor time on a second, slower class of machine.
`largest_process_gb` in `settings.json` (2.3 to 2.8 in the full mode)
includes memory that the processes share, so do not multiply it by their
number. The default `--jobs` is one per processor, or fewer if the upper bound
of the script's help exceeds the free memory.

The quick mode runs `1g-C2` with two slips, fewer records, and a coarse model
(`--help` states how coarse); its numbers are not judged. The full mode has
the paper's meshes, mode sums, and record counts. Its random numbers differ
from the paper's but are the same at every run of the script.

**Stopping a run.** Ctrl-C reaches all processes. A signal to the main process
alone, such as `kill <pid>` or a batch system's termination, leaves the worker
processes waiting for good, with their memory. End the whole process group:
`ps -o pgid= -p <pid>` prints its number, and `kill -- -<pgid>` ends it. In a
batch script the group includes the script and all that it started. Without
the number, list your runs with `pgrep -af 'salt_speed_model\.py run'`, and if
all of them may end, use `pkill -f 'salt_speed_model\.py run'`. A stopped run
has no `settings.json`, and the comparison refuses it; run it again into a new
directory. Separate `--only` runs keep the finished data sets.

**Output of the model script.** One `<data set>.json` for each data set, and
`settings.json`, written last.

| Member of `<data set>.json` | Content |
|---|---|
| `dataset`, `mode`, `seed`, `sentences` | what was run, and statements 1 to 3 with a fourth on the random records |
| `thresholds` | `conformal` and `check`, set on the calibration records |
| `sets.<name>` | `calibration`, `control` (one speed), `fixed` (20 cm/s, level 1), `slip-1` to `slip-20`, and `averaged` (C3: spectrum averaged over 20 bands) |
| `sets.<name>.counts` | records, covered, found by the check, at a limit of the range, and others |
| `sets.<name>.values` | per record: true speed and level, fit, `v` (probability below the true speed), and others |
| `sets.<name>.limit` | in `control` and the slips, for every fifth record: an upper bound on the probability of an alarm on such a record for any test that keeps 5 % false alarms at every speed and level, from the likelihood ratio against the closest one-speed law |
| `precision`, `signal_over_noise`, `signal_of_all_channels` | standard errors of the speed, and signal levels |

`settings.json` holds the mode, seed, data sets, record counts, processes,
times, `largest_process_gb`, and versions. The comparison script writes
`table.txt`, `table.json`, and `figure-1.csv` to `figure-6.csv`, the values of
the figures (no plots).

**The comparison rule.** The list of numbers, with the class of each, is
`configs/salt_speed/paper_numbers.json`.

| Class | Inside the allowance if |
|---|---|
| setting, curve (no random record) | within half of the last printed digit |
| count, sum | Fisher's exact test does not separate the two counts (level 0.004/194 for a count, 0.004/8 for a sum), or the shares differ by at most 1 point (less near 0 and 100 %) |
| count, sum that depends on a threshold | the same, at level 1e-6 and 1e-5 |
| mean or median | within 3.84 standard errors of the difference (4.37 for a limit for any test), plus half of the last printed digit |
| reading | not judged |

Counts of the conformal interval and of the check are judged more widely: each
side sets its thresholds on its own calibration records, which adds scatter
that Fisher's test does not know. By our estimate, about 1.4 % of correct
repeats of the whole table show at least one row outside; the estimate
includes the scatter of the two thresholds set anew. A row inside the
allowance leaves room for a difference: a single count of 500 finds with 90 %
probability only a true difference of 11 to 20 points, as the table states.
Its words are `inside the allowance`, `outside the allowance`, `beside, not
judged`, and `input missing`.

**Left out,** with the reason beside each in the table: results of other
authors and reports; a test of the axial solver against another calculation;
readings of a measured spectrum; the joint fit of three channels, which needs
a second fitting method and about 58 processor hours; and the paper's numbers
on the uncertainty of the check's threshold.

**Exit codes.** Model: 0 written, 2 invalid input or an error. Comparison:
0 every judged row inside, 1 a row outside (table written), 2 unusable input.

**Our one full run,** with random numbers other than the paper's: 277 rows
inside the allowance, 0 outside, and 61 shown and not judged. In relation to
its allowance, the largest departure of a drawn count is the check in `1g-C3`
at a slip of 1 cm/s: 32 of 500 records found, against 64 printed. In points of
share, the two largest are in the same data set, 8.2 points each: the check at
a slip of 10 cm/s, and at 20 cm/s on the records whose second class lies
within the fitted range. The check found fewer records than printed at all
five slips of that data set. Its threshold, set on other calibration records,
came out higher, which explains a part of this. The paper's 95 % intervals of
the shares found hold for the threshold that was set, not for a new one.

## Appendix A. Exported arrays

`tools/tfm_openmc.py export` turns the statepoint of one run into one `npz` file
and `manifest.json`:

```sh
.venv/bin/python tools/tfm_openmc.py export --model triga \
    --statepoint RUN/statepoint.N.h5 --summary RUN/summary.h5 --out DIR
```

`--model` is `triga`, `msre`, `one-speed-box`, or `one-speed-slab`. MSRE
eigenvalue and column runs also need `--volumes FILE.npz` (bin and salt volumes),
and fixed-source runs with time bins need `--mesh NAME`. The input files are
looked for beside the statepoint, or in `--inputs DIR`. The program exits with 0,
or with 2 on any refusal; then it leaves no output. It overwrites nothing.

### A.1 Indices

- `dest`: bin where the neutrons are produced. `born`: bin where the neutron that
  caused the fission was born. In all matrices `dest` comes before `born`; do not
  transpose.
- Bins are numbered from 0. On a box mesh $`d=i_x+n_x(i_y+n_yi_z)`$; on a
  cylindrical mesh $`d=i_r+n_r(i_\varphi+n_\varphi i_z)`$.
- `born_type`: how the causing neutron was born, 0 prompt, 1 to $`C`$ from delayed
  family 1 to $`C`$.
- `family`: family of the delayed neutrons produced, index 0 to $`C-1`$ for family 1
  to $`C`$. With ENDF/B-VII.1, $`C=6`$.
- `moment`: $`n=0,1,2`$, the score times the $`n`$-th power of the time since birth.

A birth is a neutron emitted by fission. With the option
`secondary_birth_inheritance`, (n,xn) neutrons are not births: they keep the
birth bin, type, and clock of the neutron that made them. Without it they count
as born at the reaction.

### A.2 Names and normalization

Tallied arrays come in pairs, `NAME_mean` and `NAME_std`, the standard deviation
of the mean over batches. Everything is **per source neutron** and joint over the
birth bins, $`M[d,b]=s_bG[d,b]`$ (section 7.1). Moment $`n`$ has the unit of the score
times $`\mathrm{s}^n`$.

In a fixed-source run OpenMC multiplies the tallies by the total strength of the
sources. The exporter divides by it, and the manifest records it in
`source_strength`. A variance that comes out negative by roundoff counts as
zero; a more negative one is refused.

A prefix names the mesh. TRIGA: none for mesh `A` (8 x 8 x 4, core and
reflector), `r1_` for mesh `R1` (10 x 10 x 10, core), and `r2_`, `ap_`, and `r3_`
for the core meshes `R2` (14 x 14 x 14), `Ap` (12 x 12 x 6), and `R3`
(20 x 20 x 20). MSRE: `C1_` and `C2_` for the cylindrical meshes `C1`
(7 x 1 x 14) and `C2` (12 x 1 x 28). One-speed problems: `B1_`, `B4_`, `X20_`,
and `X50_`. `--mesh` takes the mesh names. A mesh with other bins or extent
than these is named by its number in the run. A mesh of a reactor that differs
from the paper's in bins, edges, or origin is exported with `as_defined` false
in the manifest.

In a TRIGA run that uses mesh number 4 or 5 (a series of meshes), the arrays
`nu_fission`, `nu_fission_rowmom`, `prompt_nu_fission_rowmom`, `bt_nu_fission`,
`bt_prompt_nu_fission`, and their two `bt_` row moments have the prefix `ms_` and
the mesh (`ms_a_`, `ms_r1_`, `ms_ap_`, and so on), as have the arrays derived
from them. All other arrays keep the prefix of their mesh.

### A.3 Eigenvalue runs, `tfm_matrices.npz`

| Array | Axes | Content |
|---|---|---|
| `nu_fission_mom`, `prompt_nu_fission_mom` | moment, dest, born | all and prompt neutrons produced |
| `delayed_nu_fission_mom` | moment, dest, born, family | delayed neutrons produced |
| `nu_fission` | dest, born | the same without moments, on meshes tallied that way |
| `delayed_nu_fission` | dest, born, family | the same, delayed |
| `nu_fission_tl` | dest, born | production, track-length estimator |
| `absorption` | dest, born | absorptions |
| `nu_fission_rowmom`, `prompt_nu_fission_rowmom` | moment, dest | moments summed over born |
| `delayed_nu_fission_rowmom` | moment, dest, family | the same, delayed |
| `inverse_velocity` | dest | flux times $`1/v`$, s per source neutron |
| `bt_nu_fission`, `bt_prompt_nu_fission` | born_type, dest, born | production by birth type |
| `bt_delayed_nu_fission` | born_type, dest, born, family | the same, delayed |
| `bt_nu_fission_mom`, `bt_prompt_nu_fission_mom`, `bt_absorption_mom` | born_type, moment, dest, born | moments by birth type |
| `bt_delayed_nu_fission_mom` | born_type, moment, dest, born, family | the same, delayed |
| `bt_nu_fission_rowmom`, `bt_prompt_nu_fission_rowmom` | born_type, moment, dest | summed over born |
| `nu_fission_global` | none | production in the whole model |
| `delayed_nu_fission_global`, `decay_rate` | family | delayed production; the same times $`\lambda`$ (1/s) |
| `ifp_time_num`, `ifp_beta_num`, `ifp_denom` | none | sums of the iterated fission probability |
| `ifp_beta_num_by_family` | family | the same by family |

A run holds only the arrays it tallied.

Derived arrays, without `_std`:

| Array | Axes | Content |
|---|---|---|
| `birth_fraction` | dest | $`s`$, row sums of moment 0 over their total |
| `bt_birth_fraction` | born_type, dest | births of each type over all births |
| `bt_transfer_nu_fission` | born_type, dest, born | $`G`$: neutrons per birth of that type |
| `bt_column_status` | born_type, born | 0 no births and no production; 1 both; 2 births only; 3 production only |
| `bt_column_rel_error` | born_type, born | relative error of the column sum; −1 where empty |
| `decay_constant_per_s` | family | $`\lambda=`$ `decay_rate` / `delayed_nu_fission_global` |
| `mesh_dims` | 3 | number of bins per direction |
| `mesh_lower_left`, `mesh_upper_right`, or `mesh_origin` | 3 | position, cm |
| `bin_volume_cm3`, `salt_volume_cm3`, `salt_eq_volume_cm3`, `fueled_bins` | dest | MSRE: volumes (the third, if given, counts the salt in the sample basket), and 1 where the bin holds salt |

`k_combined_mean` and `k_combined_std` are OpenMC's estimate of $`k`$. Where
this estimate has no variance, as without leakage, its standard deviation can be
NaN. The array keeps the NaN; the manifest has null in
`statepoint_metadata.k_combined`, and `k_combined_note` there says why. In
`bt_birth_fraction` \[i, d] holds the births of type i in bin d over all births:
type 0 from nu-fission minus the delayed production (negative values set to 0),
type i from the delayed production of family i, each summed over the birth types
and birth bins of the parent. All births are the total after that step. The
manifest records the most negative value of the difference in
`born_type_statistics`, as `most_negative_prompt_production`.

### A.4 Fixed-source runs

`tfm_time_kernel.npz` holds the time from birth to fission on one mesh:

| Array | Axes | Content |
|---|---|---|
| `A` | dest, born, time_bin | production by time since birth |
| `M` | moment, dest, born | its moments |
| `hist_B` | time_bin | production in the whole model, on its own time bins |
| `time_bin_moments_B` | moment, time_bin | moments inside these bins |
| `global_moments` | moment | moments in the whole model |
| `edges_A_s`, `edges_B_s` | bins + 1 | time edges, s |

`tfm_columns.npz` holds matrices for a source spread evenly in chosen bins:
`nu_fission`, `prompt_nu_fission`, `delayed_nu_fission`, and `absorption` as
above, with and without `_mom`, and by born bin `column_nu_fission`,
`source_share` ($`s_b`$), `born_histories`, `source_bins`, and
`column_rel_error`. Here $`G[d,b]=M[d,b]/s_b`$ with `source_share`, not with the
row sums.

For a time kernel, $`s_b`$ is the share of the source particles born in bin $`b`$.
It is not stored. The row sums of $`M`$ divided by their total give it only if
the source is the converged fission source; the reader's orientation check
(section A.6) takes them for it. The time distribution and the moments are read
element by element, and $`s_b`$ cancels in them.

Run time kernels with `secondary_birth_inheritance`. Without it, neutrons from
(n,xn) reactions count as born at the reaction, at time 0, while the time bins
hold the time since the source. The moments of an element can then be smaller
than its time bins allow. The exporter prints a note, and such an export is
refused on opening when the contradiction shows.

### A.5 Sums that must hold

The export stops if one of these sums, exact event by event, differs by more
than 1e-9 relative:

- arrays by birth type, summed over `born_type`, equal those without it;
- all bins of a mesh together do not exceed the production without a mesh;
- `A` summed over time equals moment 0 of `M`;
- `hist_B` summed over time equals moment 0 of `global_moments`;
- `nu_fission` in `tfm_columns.npz`, summed over the bins of its mesh, does not
  exceed `column_nu_fission` in any born bin (one-sided, see below).

Two tallies are compared only if they have the same estimator. The manifest
names the pairs left out in `sum_checks_not_compared`. The tallies of a time
kernel must have one estimator. Where the manifest does not name both
estimators, the reader skips the comparisons that depend on knowing them and
notes them as not compared.

A sum over the bins of a mesh may be smaller than the tally without a mesh,
since what happens outside the mesh is in no bin. A larger sum is refused. The
missing share is recorded in `production_outside_mesh`, with a note above the
limit, and a fission matrix on that mesh leaves it out. Without
`secondary_birth_inheritance` the share includes (n,xn) neutrons from reactions
outside the mesh, which count as born there. A mesh with no production by
birth bin is marked "not judged" by the checks that need it.

One check is an exception. An eigenvalue run with delayed families needs a mesh
around the whole core. The share of the delayed production inside a smaller
mesh depends on the family, and the reader refuses a spread of these shares
above 1e-3, since it cannot tell it from a wrong order of the families. The
sums above accept production outside the mesh.

By definition each birth fraction sums to 1 over all its bins and types.
Prompt plus delayed production equals the total only as far as the nuclear data
agree on the yields.

### A.6 The manifest

`manifest.json`, written last, describes the run:

- `producer` (`openmc-tfm`), `version` (1), `model`, and `kind`: `eigenvalue`,
  `fixed-source`, or `fixed-source-columns`, with `multigroup-` in front for
  multigroup data;
- the run: `statepoint_metadata` (seed, particles, batches), `histories`, and
  `openmc` (commit and the sha256 of executable, library, and nuclear data, as far
  as you name them with `--openmc`, `--library`, and `--cross-sections`);
- the sha256 of the statepoint, summary, input files, and `npz` file, and
  `model_parts_sha256`, that of the geometry and materials elements of the input;
- `meshes`, `tallies`, `axes`, `arrays`, `units`, `normalization_basis`, and
  `derived`, which define every array in the file;
- `sum_checks_max_rel`, `sum_checks_not_compared`, and
  `production_outside_mesh`: the results of section A.5;
- for fixed-source runs, `source_strength`: the total strength, the number of
  sources, and the value the tallies were divided by.

The exporter refuses, among other things:

- a mesh that a tally filter shifts or rotates;
- a tally whose number of batches is not that of the run;
- time edges that do not start at 0, since earlier fissions would be lost;
- a fixed-source run without its settings (`settings.xml` or `model.xml`), and
  any run with both `model.xml` and separate XML files;
- a fixed-source run with random ray, a surface source, or
  `create_fission_neutrons` true (the default of OpenMC), or with a source that
  is not of the type `independent` or `file`, emits another particle, or has
  entries that the exporter does not read, such as a time distribution or
  constraints;
- for columns, `uniform_source_sampling`, a source that is not a uniform
  cylindrical ring inside one bin, or production from a bin without a source.

One constraint is accepted in a column run: a source confined to materials
whose rejected sites are drawn again (`rejection_strategy` `resample`, the
default); the manifest lists the materials. The source energies, angles, and
sites inside a source file are not examined.

An eigenvalue run is exported also without its XML files. Its `inputs_sha256`
and `model_parts_sha256` are then empty, the export opens without a warning,
and a set of such exports only warns that geometry and materials are
unverified. Keep the XML files beside the statepoint.

An export is refused on opening if `salt_eq_volume_cm3` is below the salt volume
or above the bin volume (1e-6 relative), or if `sum_checks_max_rel` is empty
although the arrays hold sums that the exporter compares.

The build is recorded and never compared with ours. The runs of one set must
have the same recorded build (name it with `--openmc` or `--library`;
`tfm_rerun.py` does), nuclear data, geometry, and materials; replicas also have
the same OpenMC version, tallies, and volume file. For runs from a single
`model.xml` the geometry and materials are compared by `model_parts_sha256`, and
its tallies are not compared. Keep `model.xml` or the separate XML files beside
a run, not both: OpenMC runs `model.xml`, and the exporter refuses such a
folder; put the files that ran in their own directory and name it with
`--inputs`. Delayed-column kernels also need the volumes of kernels and exports
to agree within $`10^{-12}`$ relative. A single
export without a recorded build only gives a warning. `verification.identity` of
a case is not available for these exports. Delayed-column kernels on a mesh
coarser than their source mesh need `salt_eq_volume_cm3`. They also need
`secondary_birth_inheritance` and the same recorded model, deck, cross-section
index, and volume file as the exports. To check exports without computing a
kernel, run

```sh
.venv/bin/python -m msrnoise.tfm EXPORT_DIR [EXPORT_DIR ...] --output-dir out/check
```

It exits with 0 if they are valid and with 2 if not. Among other things it
refuses moments that no distribution of times has, such as $`M_1^2>M_0M_2`$, and
a born type that produces more than 3 neutrons per neutron born of it, which
shows exchanged labels (judged from 30 expected births). It also checks the
orientation of each matrix through the neutrons produced and absorbed per birth
in its columns. For a time kernel a failure is only a warning, since it can also
mean that the source is far from the converged fission source; other exports are
refused.

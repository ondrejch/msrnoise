"""msrnoise.tfm -- TFM-C: transient fission matrix inputs and kinetics
(BLUEPRINT T4 slot; docs/TRIGA_OPENMC_TFM.md).

Phase P1: validated, provenance-carrying readers of the TFM-A/B exports,
the canonical dataset with named axes, and the refusal checks
(:mod:`.layout`, :mod:`.readers`, :mod:`.dataset`, :mod:`.validate`).

Phase P2a: the born-type kinetics operator (:mod:`.operator`), the element
time kernels (:mod:`.kernels`) and the frequency-domain solver
(:mod:`.frequency`), ``K[omega, detector, mode]`` in the
``spectra.propagate_csd`` layout.

Phase P2b: the perturbation modes (:mod:`.modes`: ``source``, the nu mode
``production_scaling``, ``absorption`` with closure B, and the flagged
negative-test variants ``births_scaling_tfmb_step`` and ``kernel_scaled``),
the detectors (:mod:`.detectors`: ``births``, ``production``,
``absorption``, optional electronics) with their direct terms, and the
state-space realization of phase-type (exponential, H2) TFMs
(:mod:`.realization`), an independent second algorithm for the response.

Phase P3: the manufactured deterministic TFM of the stagnant 1-G FV slab
(:mod:`.manufactured`: exact kernels, moments and histograms, the FV
reference with the stacked ``[b_n; b_C]`` forcing, the flux detector and the
V5 kernel-form report) and the case CLI ``python -m
msrnoise.workflows.run_tfm CASE.yaml --output-dir DIR``
(:func:`msrnoise.config.load_tfm_case`, ``schemas/tfm_case.schema.json``).

Phase P4: replica statistics and uncertainty (:mod:`.uncertainty`: replica
mean as the point estimate, sd/se, the 2 x 2 (Re, Im) covariance of the
mean, gain and phase sd, the pooled-matrix estimate with its bias flag, the
leave-one-out jackknife, the excluded systematic terms) and comparison
(:mod:`.compare`: complex error, declared floors, abs-max band summaries,
the Hotelling band rule and the Sidak scalar rules, unpaired and paired
MC-vs-MC statistics, point-kinetics and other reference adapters, the
discrepancy register).

Phase P5: the verification primitives of the TRIGA cases
(:mod:`.verification`: the V6 identity gates -- parameters and k against the
TFM-B gates_v2 record, the split complex-step residue, the Lambda
conventions, the mesh-A kernel check operator, pointwise relative errors and
regional-mode additivity -- and the OD-3 claim rule), evaluated by
``run_tfm`` on exports cases (``msrnoise.workflows.tfm_exports``).

Phase P6b: the Holm-Sidak step-down of a gate family (:func:`.compare.holm_sidak`,
``hotelling_band(..., procedure='holm_sidak')``), the public replica pool
(:class:`.uncertainty.ReplicaPool`) and the one-speed reflecting-slab series
TFM (:class:`.manufactured.SlabSeriesTFM`), used by the V7/V8 gates of the
multigroup campaign (``tools/tfm_c.py mg-gates``).

Phase P8 (P8a): WP5 comparability, reported only (:mod:`.wp5`): the
RAPID-comparable scalars (k_p, k_d with its resolution flag, the
prompt-method beta, l_eff, l_eff/k_p, -beta/Lambda) beside ours and IFP's,
the RAPID-slow variant of a primary operator (prompt-born columns lagged by
1/(1 + s l_eff), delayed-born columns instantaneous, and two partial
flavors) with its identities W1-W5, the informative band and the
overflow-bin sensitivity of l_eff (``reporting.wp5`` of an exports case).

Flowing fuel (card TASK-20261012-04 P5, library): precursor transport on
the TFM bins (:mod:`.flow`: the emission operator ``E_f(s)[d', d]`` of a
prescribed network of ``plug``, ``plug_compartment``, ``mixed``,
``mixed_cells`` and ``stagnant`` regions with split connections and an
external loop; the default MSRE network N0 :func:`.flow.msre_network`), the
flowing operator (``build_operator(..., flow=)``, ``TFMOperator.from_arrays(
..., flow=)``: ``E_f(s)`` replaces ``H_f(s)``; k_flow, k_static and the
circulation reactivity loss) and the manufactured flowing 1-G FV TFM
(:class:`.manufactured.ManufacturedFlowTFM`, against
``flowing.coupled_block`` and ``flowing.harmonic_reference_cell_averages``).
A flowing operator is a model (static-fuel neutronics plus a prescribed
precursor flow, ``applicability msr_flowing_fuel_model``).

MSRE exports (card TASK-20261012-04 P2): the producer ``('TFM-MSRE P2', 'ce
eigenvalue export', 1)`` of ``tools/tfm_msre.py eigen export`` on
cylindrical meshes (:class:`.layout.CylindricalMesh`, flat index
:data:`.layout.CYL_FLAT_INDEX`), with its own checks (``cylindrical_mesh``,
``msre_identities``) and the gate record kind ``msre_gates_v1``
(:func:`.validate.load_gate_record`).

Bounded role: independent verification and a fast surrogate, never the
primary workflow. Every TRIGA result is solid-fuel, zero-flow workflow
verification; no MSR claim is made.

Factorized gamma kernels (card TASK-20261022-01 P3d, :mod:`.gamma`): gamma
detectors on the TFM states (prompt photons per birth from born-type photon
tallies by the ratio rule, emitter families on the flow network, rule GF,
the nu-mode readings and the closure-B direct terms), run through
:func:`.frequency.solve` unchanged.

Ex-core detector (card TASK-20261202-03 X7, :mod:`.excore`): a detector
whose row over the birth states is the X6 per-birth chamber response with
its flight-time transform (:class:`.excore.ExcoreDetector`), bound to the
pinned X6 kernel (:class:`.excore.ExcoreKernel`,
:func:`.readers.read_excore_kernel`), run through :func:`.frequency.solve`
unchanged.

Package boundaries: imports numpy and scipy only; h5py is imported lazily
inside the HDF5 readers (the ``[io]`` extra); the P4 discrepancy register
YAML is read lazily through :mod:`msrnoise.config` (as the case loader);
nothing imports ``openmc`` or the repository's ``tools/``.

Typical use::

    from msrnoise import tfm
    ds = tfm.open_artifact('00runs/tfm_b_p3/2026-10-02/reprov/eig_seed1/export',
                           pin='<npz sha256>')
    m0 = ds.load('nu_fission_mom', 'R1')[0]          # (dest, born), as exported
    tfm.require_kinetics(ds)                          # P3: ok; TFM-A / P2 refused
    op = tfm.build_operator(ds, 'A', grouping='pooled')           # two_moment kernels
    resp = tfm.solve(op, tfm.REPORTING_OMEGA)         # source mode, births + production
    resp.K                                            # [omega, detector, mode]
    tfm.to_mpact_layout(resp)['kernel']               # [omega, j, r]
    modes = [tfm.ProductionScalingMode(), tfm.SourceMode()]          # nu mode, source
    dets = [tfm.Detector('births'), tfm.Detector('production'), tfm.Detector('absorption')]
    resp = tfm.solve(op, tfm.REPORTING_OMEGA, modes, dets)
    rk = tfm.replica_kernels(replicas, 'A', tfm.REPORTING_OMEGA, modes, dets[:2],
                             shape_source='own')                 # P4: K_r, pooled, LOO
    unc = tfm.kernel_uncertainty(rk)                  # mean/se/cov, bias flag, jackknife
    pk = tfm.pk_reference(tfm.pk_parameters_tfm_own(op), rk.omega, modes, dets[:2])
    band = tfm.hotelling_band(rk.K, pk.K, rk.omega, pk.omega, shape_source='own')

Command line (P1 check records into a fresh directory; exit 0, or 2 on refusal)::

    python -m msrnoise.tfm EXPORT... --output-dir DIR [--compare-h5] [--replica-set]
        [--fixed-source CHECK_DIR] [--gate-record MANIFEST=SHA256] [--pin EXPORT=SHA256]
"""
from .compare import (DEFAULT_BANDS, FAMILY_LEVEL, FAMILY_SCOPES, GATE_MIN_REPLICAS,
                      GATE_OMEGA, PK_FORMS, PROCEDURES, Floor, OmegaGridMismatch, PKParameters,
                      Reference, Register, band_summary, check_grids, compare_mc_fields,
                      complex_error, discrepancy_candidates, gate_indices, holm_sidak,
                      hotelling_band, hotelling_critical, hotelling_t2, load_register,
                      locate_gate_omega,
                      mode_weights, pk_parameters_gate_record,
                      pk_parameters_ifp, pk_parameters_tfm_own, pk_reference, pk_transfer,
                      reconcile, reference_from_mpact_layout, reference_from_response,
                      reference_from_transfer_function, register_from_dict, scalar_candidate,
                      scalar_mc_vs_exact, scalar_mc_vs_mc, sidak_alpha, sidak_t,
                      t2_beyond_floor)
from .dataset import TFMDataset
from .flow import (DULLA_2004, FLOW_APPROXIMATIONS, MSRE_LAYOUTS, NO_COLUMN_SHARE_MAX,
                   FlowNetwork, channel_network, msre_network, stagnant_network)
from .detectors import DETECTOR_KINDS, Detector, per_bin_detectors
try:        # the factorized gamma kernels are optional: absent from a release without them
    from .gamma import (NU_READINGS, EmitterSet, GammaChannels, GammaDetector, GammaDirect,
                        PhotonProduction, cylindrical_embedding, identity_embedding,
                        region_weights, with_return_fraction)
    _GAMMA_ALL = ['PhotonProduction', 'EmitterSet', 'GammaDirect', 'GammaChannels',
                  'GammaDetector', 'NU_READINGS', 'cylindrical_embedding', 'identity_embedding',
                  'region_weights', 'with_return_fraction']
except ModuleNotFoundError as _exc:
    if _exc.name != 'msrnoise.tfm.gamma':
        raise
    _GAMMA_ALL = []
try:        # the energy-resolved continuation is optional: absent from a release without it
    from .energy import (InjectionColumns, InjectionMode, absorber_strengths, closure_b_shape,
                         injection_importance, scatter_strengths)
    from .manufactured_mg import ManufacturedMG
    _ENERGY_ALL = ['InjectionColumns', 'InjectionMode', 'absorber_strengths',
                   'scatter_strengths', 'closure_b_shape', 'injection_importance',
                   'ManufacturedMG']
except ModuleNotFoundError as _exc:
    if _exc.name not in ('msrnoise.tfm.energy', 'msrnoise.tfm.manufactured_mg'):
        raise
    # energy may have loaded before manufactured_mg failed: unbind its names, so the package
    # exports all seven or none and __all__ agrees with dir() (REV-9fbd704-04)
    for _name in ('InjectionColumns', 'InjectionMode', 'absorber_strengths', 'scatter_strengths',
                  'closure_b_shape', 'injection_importance'):
        globals().pop(_name, None)
    del _name
    _ENERGY_ALL = []
try:        # the ex-core detector is optional: absent from a release without it
    from .excore import ExcoreDetector, ExcoreKernel
    _EXCORE_ALL = ['ExcoreDetector', 'ExcoreKernel']
except ModuleNotFoundError as _exc:
    if _exc.name != 'msrnoise.tfm.excore':
        raise
    _EXCORE_ALL = []
from .frequency import (CONVENTION, REPORTING_OMEGA, Response, backward_error, check_omega,
                        fallback_sensitivity, k_change, record_fallback_sensitivity, solve,
                        to_mpact_layout)
from .kernels import (FORMS, Binned, ElementKernel, Exact, ExactField, Exponential,
                      Instantaneous, TwoMoment, binned, binned_moment, binned_shift, exponential,
                      gamma, two_moment)
from .layout import (BORN_TYPE, CYL_FLAT_INDEX, FAMILY, FLAT_INDEX, MOMENT, Axis,
                     CylindricalMesh, FieldSpec, Mesh, TFMDataError)
from .manufactured import (FluxDetector, ManufacturedFlowTFM, ManufacturedTFM, SlabSeriesTFM,
                           kernel_form_report, manufactured_flow_from_config,
                           manufactured_from_config)
from .modes import (FLAGGED_MODE_KINDS, MODE_KINDS, AbsorptionMode, BirthsScalingTFMBStep,
                    KernelScaledMode, Mode, ProductionScalingMode, SourceMode, make_mode,
                    per_bin_modes, per_bin_sources)
from .operator import (BORN_KERNELS, BORN_KERNELS_DEFINITION, BORN_TYPE_ASSUMPTION,
                       DENSE_MAX_STATES, AbsorptionData, MomentSet, TFMOperator,
                       born_type_moments, build_operator, derive_delayed_moments,
                       grouped_operator, groupings, moment_rows, moment_set, operator_inputs,
                       parse_policy, pool_moment_sets, production_by_type)
from .realization import Realization, realize
from .readers import (PRODUCERS, REFUSED_PRODUCERS, Producer, lookup_producer, producer_key)
from .uncertainty import (EXCLUDED, KERNEL_TERM_JACKKNIFE, KERNEL_TERMS, FieldStats,
                          ReplicaKernels, ReplicaPool, field_stats, half_splits, jackknife,
                          kernel_jackknife_se, kernel_uncertainty, kt2_halves, moment_z,
                          replica_kernels, scalar_stats, systematic_spread)
from .validate import (CHECK_ORDER, CheckRecord, GateRecord, KernelBinding, bind_fixed_source,
                       check_replicas, load_gate_record, open_artifact, require_kinetics)
from .verification import (COMPLEX_STEP_H, additivity, claim_band, complex_step_residue,
                           fixed_source_moments, gate_record_analysis, is_eigenvalue_policy,
                           kernel_check_operator, parameter_identity, record_replica,
                           relative_error)
from .wp5 import (RAPID_SLOW_FLAVORS, WP5_DEFINITIONS, RapidSlowOperator, evaluate_replica,
                  informative_band, operator_blocks, overflow_sensitivity, rapid_scalars,
                  rapid_slow_operator)

__all__ = [
    # P1
    'TFMDataError', 'TFMDataset', 'Axis', 'Mesh', 'FieldSpec', 'FAMILY', 'BORN_TYPE', 'MOMENT',
    'FLAT_INDEX', 'Producer', 'PRODUCERS', 'REFUSED_PRODUCERS', 'producer_key',
    'lookup_producer', 'CHECK_ORDER', 'CheckRecord', 'GateRecord', 'KernelBinding',
    'open_artifact', 'check_replicas', 'load_gate_record', 'bind_fixed_source',
    'require_kinetics',
    # P2a operator
    'TFMOperator', 'build_operator', 'MomentSet', 'moment_set', 'pool_moment_sets',
    'derive_delayed_moments', 'production_by_type', 'grouped_operator', 'moment_rows',
    'groupings', 'parse_policy', 'BORN_TYPE_ASSUMPTION', 'DENSE_MAX_STATES',
    # P2a kernels
    'FORMS', 'ElementKernel', 'Exponential', 'TwoMoment', 'Binned', 'Instantaneous', 'Exact',
    'ExactField', 'exponential', 'gamma', 'two_moment', 'binned', 'binned_moment',
    'binned_shift',
    # P2a frequency domain
    'solve', 'Response', 'SourceMode', 'Detector', 'to_mpact_layout', 'per_bin_detectors',
    'per_bin_sources', 'check_omega', 'backward_error', 'REPORTING_OMEGA', 'CONVENTION',
    'k_change', 'fallback_sensitivity', 'record_fallback_sensitivity',
    # P2b modes, detectors, realization
    'Mode', 'ProductionScalingMode', 'AbsorptionMode', 'BirthsScalingTFMBStep',
    'KernelScaledMode', 'make_mode', 'per_bin_modes', 'MODE_KINDS', 'FLAGGED_MODE_KINDS',
    'DETECTOR_KINDS', 'AbsorptionData', 'Realization', 'realize',
    # P3 manufactured TFM
    'ManufacturedTFM', 'FluxDetector', 'kernel_form_report', 'manufactured_from_config',
    'SlabSeriesTFM',
    'operator_inputs',
    # P4 uncertainty
    'EXCLUDED', 'FieldStats', 'ReplicaKernels', 'ReplicaPool', 'field_stats', 'scalar_stats',
    'jackknife', 'replica_kernels', 'kernel_uncertainty', 'systematic_spread', 'moment_z',
    # P4 comparison
    'FAMILY_LEVEL', 'FAMILY_SCOPES', 'PROCEDURES', 'GATE_MIN_REPLICAS', 'GATE_OMEGA',
    'DEFAULT_BANDS', 'PK_FORMS', 'OmegaGridMismatch', 'Floor', 'Reference', 'PKParameters',
    'Register', 'check_grids', 'complex_error', 'band_summary', 'gate_indices',
    'locate_gate_omega', 'sidak_alpha', 'sidak_t', 'holm_sidak', 'scalar_mc_vs_exact',
    'scalar_mc_vs_mc', 'hotelling_critical', 'hotelling_t2', 'hotelling_band',
    'compare_mc_fields', 'pk_parameters_tfm_own', 'pk_parameters_ifp',
    'pk_parameters_gate_record', 'pk_transfer', 'pk_reference', 'mode_weights',
    'reference_from_response', 'reference_from_mpact_layout',
    'reference_from_transfer_function', 'load_register', 'register_from_dict',
    'discrepancy_candidates', 't2_beyond_floor', 'scalar_candidate', 'reconcile',
    # P5 verification primitives
    'COMPLEX_STEP_H', 'complex_step_residue', 'gate_record_analysis', 'record_replica',
    'parameter_identity', 'is_eigenvalue_policy', 'fixed_source_moments',
    'kernel_check_operator', 'relative_error', 'additivity', 'claim_band',
    # P8a WP5 comparability (reported only)
    'RAPID_SLOW_FLAVORS', 'WP5_DEFINITIONS', 'RapidSlowOperator', 'rapid_scalars',
    'rapid_slow_operator', 'informative_band', 'overflow_sensitivity', 'operator_blocks',
    'evaluate_replica',
    # TASK-20261012-04 P5 flowing fuel (library)
    'FlowNetwork', 'channel_network', 'stagnant_network', 'msre_network', 'MSRE_LAYOUTS',
    'DULLA_2004', 'FLOW_APPROXIMATIONS', 'NO_COLUMN_SHARE_MAX', 'ManufacturedFlowTFM',
    'manufactured_flow_from_config',
    # TASK-20261012-04 P2 cylindrical meshes (the TFM-MSRE exports)
    'CylindricalMesh', 'CYL_FLAT_INDEX',
    # TASK-20261022-01 P3d factorized gamma kernels (only when msrnoise.tfm.gamma is present)
    *_GAMMA_ALL,
    # TASK-20261121-03 P1c born-group kernels and the jackknife kernel term
    'BORN_KERNELS', 'BORN_KERNELS_DEFINITION', 'born_type_moments', 'KERNEL_TERMS',
    'KERNEL_TERM_JACKKNIFE', 'kernel_jackknife_se', 'half_splits', 'kt2_halves',
    # TASK-20261207-02 E2 energy-resolved continuation (only when msrnoise.tfm.energy is present)
    *_ENERGY_ALL,
    # TASK-20261202-03 X7 ex-core detector (only when msrnoise.tfm.excore is present)
    *_EXCORE_ALL,
]
del _GAMMA_ALL, _ENERGY_ALL, _EXCORE_ALL

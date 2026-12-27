"""Media, detectors, and sources that several tests of the noise solvers share.

``material`` reads a one-group or two-group medium of ``configs/materials``; ``det_set`` and
``src_set`` are the detectors and sources on the cylinder of radius ``R`` and height ``H`` (cm),
and ``d1d`` the detectors on a slab. No expected value stands here.
"""
from __future__ import annotations

import functools
from pathlib import Path

import numpy as np

from msrnoise import config, modal, noise_field, noise_sim

REPO = Path(__file__).resolve().parents[1]

R = 75.0
H = 100.0
ZK = tuple(100.0*(2*k-1)/12 for k in range(1, 7))
Z0 = 50.1


@functools.lru_cache(maxsize=None)
def _material(name):
    d = config.load_yaml(REPO/'configs'/'materials'/f'{name}.yaml')
    return d['medium'], d['precursors']


def material(name, variant='shipped'):
    med, pre = _material(name)
    med = dict(med)
    pre = [dict(p) for p in pre]
    if variant == 'd13':                  # 1-G with D != 1
        assert name == 'msr_1g_flowing'
        med['D'] = 1.3
    elif variant == 'chi':                # 2-G with a split prompt spectrum
        assert name == 'msr_2g_flowing'
        med['chi_prompt'] = [0.8, 0.2]
    else:
        assert variant == 'shipped', variant
    return med, pre


def groups(med):
    D = np.atleast_1d(np.asarray(med['D'], dtype=float))
    G = D.size
    a = lambda k: np.atleast_1d(np.asarray(med[k], dtype=float))  # noqa: E731
    sc = np.asarray(med.get('scatter', np.zeros((G, G))), dtype=float).reshape(G, G)
    chi = np.atleast_1d(np.asarray(med.get('chi_prompt', [1.0]), dtype=float))
    return dict(G=G, D=D, v=a('v'), sigma_a=a('sigma_a'), nu_sigma_f=a('nu_sigma_f'),
                scatter=sc, chi=chi)


def det_set(G, nz_ok=True):
    """Patches at three azimuths (one wide, one across theta = 0), standoff
    points at three azimuths, in-core points off every face of the meshes
    used; 'absolute'."""
    gw = None if G == 1 else [1.0, 0.5]
    dets = [modal.DiskPatchDetector('pa', 0.0, 15.0, ZK[1]-2.5, ZK[1]+2.5, groups=gw),
            modal.DiskPatchDetector('pb', 135.0, 40.0, ZK[3]-2.5, ZK[3]+2.5, groups=gw),
            modal.DiskPatchDetector('pc', 250.0, 15.0, ZK[4]-2.5, ZK[4]+2.5, groups=gw),
            modal.DiskStandoffDetector('sa', 45.0, ZK[2], 30.0, groups=gw),
            modal.DiskStandoffDetector('sb', 200.0, ZK[4], 5.0, groups=gw),
            modal.DiskStandoffDetector('sc', 300.0, ZK[0], 30.0, groups=gw),
            modal.DiskInCoreDetector('ia', 20.0, 45.0, ZK[2]-2.5, ZK[2]+2.5, groups=gw),
            modal.DiskInCoreDetector('ib', 37.3, 135.0, ZK[3]-2.5, ZK[3]+2.5, groups=gw),
            modal.DiskInCoreDetector('ic', 61.0, 270.0, ZK[1]-2.5, ZK[1]+2.5, groups=gw)]
    return dets


def src_set():
    """External point-in-z sources (group 0) on two channels and a point,
    and a relative absorption on a channel over [45, 55] cm."""
    return [modal.disk_external_source('x1', modal.disk_channel(37.5, 30.0, 1.0), groups=0,
                                       z0_cm=Z0),
            modal.disk_external_source('x2', modal.disk_channel(60.0, 135.0, 1.0), groups=0,
                                       z0_cm=Z0),
            modal.disk_external_source('x3', modal.disk_point(21.0, 100.0), groups=0,
                                       z0_cm=Z0),
            modal.DiskSource('ab', modal.disk_channel(67.5, 300.0, 1.0),
                             (noise_sim.Term('absorption', noise_sim.window(45.0, 55.0), 0,
                                             'relative', 1.0),))]


def d1d(G, zero_flux):
    """D_1D: windows [z - 1, z + 1] cm, z = 15..90 cm, both face currents on
    zero-flux systems; group weights (1) for 1-G, (1, 1) and (1, 0) for 2-G;
    absolute and own."""
    weights = [(1.0,)] if G == 1 else [(1.0, 1.0), (1.0, 0.0)]
    dets = []
    for norm in ('absolute', 'own'):
        for wi, w in enumerate(weights):
            for z in (15, 30, 45, 60, 75, 90):
                dets.append(noise_sim.Detector(f'w{z}_{wi}_{norm}', 'window', x_lo_cm=z-1.0,
                                               x_hi_cm=z+1.0, groups=w, normalization=norm))
            if zero_flux:
                for face in ('left', 'right'):
                    dets.append(noise_field.FaceCurrent(f'{face}_{wi}_{norm}', face, groups=w,
                                                        normalization=norm))
    return dets

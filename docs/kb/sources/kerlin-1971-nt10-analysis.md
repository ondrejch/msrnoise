---
key: kerlin-1971-nt10-analysis
citation: T. W. Kerlin, S. J. Ball, R. C. Steffy, Theoretical Dynamics Analysis of the Molten-Salt Reactor Experiment, Nuclear Technology 10 (February 1971) 118-132 (received May 23, 1970; revised September 14, 1970)
kind: journal
file: "https://media.githubusercontent.com/media/openmsr/msr-archive/master/docs/NAT_MSREdynamicsAnalysis.pdf (public copy in the openmsr msr-archive; fetched 2026-11-08; sha256 9fddba9dd713481bcd1541b1d2410ea86e7c1570a6acec90b9155bf302d7a471; not distributed)"
pages: 16
relevance: medium
topics: [msr-kinetics, point-kinetics, delayed-neutrons, transfer-function, experiments]
msrnoise: [feedback, FEEDBACK section 14, card TASK-20261027-03 P5, scripts/msre_digitize.py, configs/feedback/msre_digitized/e1_fig08.yaml, e1_fig09.yaml, e1_fig14.yaml]
---
## Scope

The theory paper on the dynamics of the Molten-Salt Reactor Experiment
(MSRE) with 235U and 233U fuel: transient, frequency-response, stability,
and sensitivity calculations for a circulating-fuel reactor with
temperature feedback (Introduction, p. 118). The journal pages are the
PDF pages plus 117. This card was written from the page images of pages
119, 122, 126, 128, and 129 (the pages that the digitization of card
TASK-20261027-03 P5b reads and the parameters of the P5 addendum come
from) and from the text layer of the first page; the text layer is
garbled, so no number here comes from it. Pages 123-125 and 127, 130-132
(the reference model's delays, stability, and sensitivity results, and
the reference list) were **not read** for this card, and the card makes
no claim on them. `docs/FEEDBACK.md` cites two of those pages: the loop
delays and mixing time of Fig. 6 on p. 123 (16.1), and the statement on
p. 125 that the natural period may be obtained from the transient or from
the frequency response (15.5). A public copy was read; README rule 5 and
the folder aliases do not apply. The companion paper is
[kerlin-1971-nt10-testing](kerlin-1971-nt10-testing.md).

## Model and assumptions

- Point kinetics for circulating fuel with six precursor groups
  (Eqs. (1)-(2), p. 119); the reactivity is the sum of a rod or
  external term and the temperature terms,
  `delta rho = delta rho_r + sum_i alpha_i delta T_i` (p. 119).
- Heat: 8 MW of heat raises the fuel from 1170 to 1210 degF between
  inlet and outlet; at low power the flow is the same (p. 119). A core
  section is two salt lumps and one graphite lump (Fig. 2, p. 120);
  about 7 % of the heat is generated in the graphite (p. 120). The full
  loop has 9 sections and 27 lumps (Fig. 3, p. 121); heat-exchanger and
  radiator sections are Eqs. (9)-(16).
- Salt in the piping: a pure delay, or a Pade approximation of it for
  eigenvalue work. Since experiments on the 235U system showed "significant
  mixing" in headers and piping, some 235U calculations put a mixing
  chamber at the core outlet, a first-order lag `d(dT)/dt = (dT_in -
  dT)/tau` (Eq. (17), p. 122).
- The reference model (233U study) is a 44th-order system with 4 time
  delays for heat convection and 6 for precursor circulation (p. 122,
  continuing p. 123).

## Key equations

Only those the P5 comparison uses; notation of `docs/CONVENTIONS.md`.

- Reactivity (p. 119): `delta rho(t) = delta rho_r(t) + sum_i alpha_i
  delta T_i(t)`, `alpha_i` in 1/degF.
- Mixing lag (Eq. (17), p. 122): `tau d(dT)/dt = dT_in - dT`.
- The frequency response is the ratio `delta n/(N0 delta rho)` of the
  neutron power deviation to the reactivity deviation, plotted as gain
  and phase against `omega` in rad/s (Figs. 8 and 14, pp. 126 and 128).
  The ordinate label is the page's own; the text states no transform.

## Parameters and data

Table I (p. 122), "Parameters Used in MSRE Dynamics Studies":

| Quantity | 235U | 233U |
| --- | --- | --- |
| Fuel reactivity coefficient (1/degF) | -4.84e-5 | -6.13e-5 |
| Graphite reactivity coefficient (1/degF) | -3.70e-5 | -3.23e-5 |
| Neutron generation time (s) | 2.4e-4 | 4.0e-4 |
| Effective delayed fraction, fuel stationary | 0.00666 | 0.0029 |
| Effective delayed fraction, fuel circulating | 0.00362 | 0.0019 |

Common to both: fuel heat capacity in the core 4.19 MW s/degF; fuel-to-
graphite heat transfer 0.02 MW/degF; fraction of power generated in the
fuel 0.934; delayed power fraction 0.0564; core transit time 8.46 s;
graphite heat capacity 3.58 MW s/degF; fuel transit time in the external
primary circuit 16.73 s; secondary loop transit time 21.48 s. The page
prints no precursor-group set.

## Results

1. Fig. 8 (p. 126): gain `delta n/(N0 delta rho)` (log, 1e1 to 1e4) and
   phase (-90 to +90 deg) against frequency (log, 1e-3 to 1e1 rad/s),
   235U, curves for zero power, 1, 5, and 8 MW.
2. Fig. 9 (p. 126): period of oscillation (min, 1 to 100, log) against
   power (MW, 0.05 to 20, log), 235U.
3. Fig. 14 (p. 128): the same as Fig. 8 for 233U.
4. The dip of the gain near 0.24 rad/s is "due to the fuel recirculation
   effect": the total loop time is 16.73 + 8.46 = 25.19 s and
   6.28/25.19 = 0.24 rad/s (p. 129; the division is the paper's, the
   rounding is the printed one). Fig. 15 (233U, 8 MW; mixing pots of 5 s
   and 2 s against a pure delay) is on the same page; it was not
   digitized.
5. The curves are plotted, not tabulated. They are digitized in
   `configs/feedback/msre_digitized/e1_fig08.yaml`, `e1_fig09.yaml`, and
   `e1_fig14.yaml` ([FEEDBACK.md](../../FEEDBACK.md), section 14).

## Conventions

- Time and frequency: `omega` in rad/s. The page states no transform
  sign; the msrnoise convention is `exp(+i omega t)`
  (`docs/CONVENTIONS.md`), and a phase comparison must state which sign
  it assumes (not stated in the paper; inference).
- Reactivity: coefficients per degF (Table I); 1/degF = 1.8/K (our
  arithmetic). The gain is power per reactivity, normalized to the steady
  power `N0`; its unit (reactivity in absolute units or in dk/k) is not
  printed on the axis label read.

## Relevance to msrnoise

The only published theoretical at-power frequency responses of the MSRE
in this knowledge base, and the source of the thermal data (Table I) for
the 1-D model of card TASK-20261027-03 P5. The figures are digitized
with their reading uncertainty and the nodes where two curves are
within three line widths flagged. No msrnoise value was seen by the
digitizer.

## Cautions

- Table I's core heat capacity over the core transit time gives
  `W c_p` = 0.495 MW/degF, a 16.2 degF rise at 8 MW, against the 40 degF
  of p. 119 (our arithmetic; the card TASK-20261027-03 P5a addendum
  records it as unresolved).
- Fig. 8 and Fig. 14 curves lie within three line widths of each other
  above about 0.4 rad/s, so few of their nodes are unambiguous
  ([FEEDBACK.md](../../FEEDBACK.md), section 14.5).
- The text layer of the PDF is garbled; read the page images.

## Addition for card TASK-20261027-03 P6a (2026-11-13)

Also read as page images for the plant parameters of
`configs/feedback/msre_plant.yaml` (FEEDBACK section 16.1): PDF 3-6 (Fig. 4
and Eqs. (9)-(13), the heat exchanger; Eqs. (14)-(16), the radiator with
negligible air heat capacity; Eq. (17), the mixing pot), PDF 5 (Table I:
16.73 s primary transit, 21.48 s total secondary loop transit) and PDF 6
(Fig. 6: 2 s mixing pot and delays 3.77, 8.67, 4.71, 8.24 s). Taken: those
delays and the two sums. Not printed here: any heat-transfer coefficient,
heat capacity, or lump residence time of the exchanger or radiator (these
come from [ball-kerlin-1965-ornltm1070](ball-kerlin-1965-ornltm1070.md)).

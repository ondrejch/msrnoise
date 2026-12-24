---
key: kerlin-1971-nt10-testing
citation: T. W. Kerlin, S. J. Ball, R. C. Steffy, M. R. Buckner, Experiences with Dynamic Testing Methods at the Molten-Salt Reactor Experiment, Nuclear Technology 10 (February 1971) 103-117
kind: journal
file: "https://media.githubusercontent.com/media/openmsr/msr-archive/master/docs/NAT_MSREdynamicsTesting.pdf (public copy in the openmsr msr-archive; fetched 2026-11-08; sha256 bce9fb798f4283f7239685a0d49529e9f8e7c8f0a23e331cd54a31c9ad75fff2; not distributed)"
pages: 15
relevance: medium
topics: [msr-kinetics, transfer-function, spectra, experiments]
msrnoise: [feedback, FEEDBACK section 14, card TASK-20261027-03 P5, scripts/msre_digitize.py, configs/feedback/msre_digitized/e2_fig07.yaml, e2_fig12.yaml, e2_fig13.yaml, e2_fig14.yaml]
---
## Scope

The experimental companion of [kerlin-1971-nt10-analysis](kerlin-1971-nt10-analysis.md):
dynamic tests of the MSRE (zero-power pulse tests, rod-jog, pseudorandom
binary and ternary sequences) with 235U and 233U fuel, compared with the
theoretical curves. The journal pages are the PDF pages plus 102. This
card was written from the page images of pp. 109, 110, 113, and 114 (the
pages the digitization of card TASK-20261027-03 P5b reads) and the
P5a addendum's pins; the text layer is garbled and is not a source. The
rest of the paper (the test descriptions, Figs. 1-6, 8-11, 15-19, the
conclusions) was **not read** for this card. A public copy was read;
README rule 5 and the folder aliases do not apply.

## Model and assumptions

Not a model paper. The "theory" curves are those of
[kerlin-1971-nt10-analysis](kerlin-1971-nt10-analysis.md) (Fig. 12 is
compared with "Fig. 9 of Ref. 1", p. 109-110, and the figure captions
name "theory"). The measured points carry per-test legends (test type and
number, signal, fuel, power).

## Key equations

None used. Frequency response is gain and phase of power or flux against
reactivity or demand, in rad/s.

## Parameters and data

Figure inventory read (axes as printed):

| Figure | Page | Content | Axes |
| --- | --- | --- | --- |
| Fig. 7 | 109-110 | "Frequency response at zero power; fuel static", 235U, measured points (7-s pulse tests, other symbols) and theory | gain 1e1 to 1e4 over 1e-3 to 1e2 rad/s; phase -100 to +20 deg over 1e-3 to 1e1 rad/s |
| Fig. 12 | 113 | natural periods of oscillation against power, experimental points and theoretical line (235U) | period 1 to 50 min (log); power 0.02 to 10 MW (log; the printed axis ends at 10, not 100) |
| Fig. 13 | 113 | 235U, 8 MW, flux-demand PRTS, gain and phase against theory | gain 1e1 to 1e3; phase -100 to +140 deg; 1e-3 to 1 rad/s |
| Fig. 14 | 114 | 233U, 8 MW, 127-bit PRBS | gain 1e2 to 1e3; phase labels -30 to +90 deg; 1e-3 to 1 rad/s |

Text: the sentence that the theory "still shows too large a dip at
0.24 rad/sec, indicating too little mixing" is about Fig. 14 (233U), and
Figs. 14-15 belong to the section on 233U fuel, initial operation (pp. 110
and 113). The same is said of 235U: on p. 109 (continued on p. 110), the dip
at about 0.24 rad/sec of Fig. 11 (7.5 MW) is too large in the theoretical
predictions, so that more mixing seems needed. Fig. 15 is a 233U 8 MW rod-demand PRTS whose "scatter is
excessive" (p. 113). Figs. 8 and 11 (235U, 2.5 and 7.5 MW) and Figs. 15-19
were not digitized.

## Results

The figures are plotted, not tabulated. They are digitized in
`configs/feedback/msre_digitized/e2_fig07.yaml`, `e2_fig12.yaml`,
`e2_fig13.yaml`, and `e2_fig14.yaml` ([FEEDBACK.md](../../FEEDBACK.md),
section 14); the scans of Figs. 7 and 14 are poor, so about half of the
measured points are flagged ambiguous (section 14.5).

## Conventions

As in [kerlin-1971-nt10-analysis](kerlin-1971-nt10-analysis.md): rad/s,
no transform sign printed. The normalization of the measured gains (a
common factor applied in some tests) is described in
[steffy-1970-ornltm2823](steffy-1970-ornltm2823.md), not in this paper's
figures as read; whether a figure's gains carry such a factor was not
established here.

## Relevance to msrnoise

Measured at-power MSRE responses and natural periods, for the reported
(not judged) comparison of card TASK-20261027-03 P5. Fig. 12's period
against power is the one experimental curve over the whole power range of
the 235U fuel.

## Cautions

- The "too large a dip" sentence is on p. 113 and refers to Fig. 14 (233U),
  not Fig. 13 (this corrects the reading of the P5 outline, card P5a
  addendum PF10). It is not the only such remark: p. 109 makes it for 235U
  (Fig. 11, 7.5 MW).
- Fig. 12's abscissa ends at 10 MW.
- Poor scan quality of Figs. 7 and 14: overlapping symbols and thin lines
  (FEEDBACK.md, section 14.5).

## Addition (card TASK-20261027-03 P7a2): rod position indications, p. 109

**Read** as a page image: journal p. 109 (PDF 7). The passage before
the closed-loop item, on the open-loop rod positioning procedure: the loose coupling in the rod drive
mechanism "caused an error in every indicated rod position change". If
each change was preceded by one in the opposite direction, each reading
was in error "by a multiplicative factor"; with arbitrary directions the
indicated position error "was not a simple factor and it was impossible
to obtain reliable rod position indications". The flux-demand procedure
was replaced by closed-loop rod positioning (the rod position signal
replaces the flux signal), which was "satisfactory in all tests". Section IV.a, on
the 2.5 MW response: differences in the absolute value of the
magnitude "are not completely understood, but it is suspected that the
problems with accurate rod position indications and with establishing the
true power level by heat balances are largely responsible". The page
states a suspicion, not a measured bias.

---
key: steffy-1970-ornltm2823
citation: R. C. Steffy, Jr., Frequency-Response Testing of the Molten-Salt Reactor Experiment, ORNL-TM-2823, Oak Ridge National Laboratory, Reactor Division (March 1970; thesis submitted to the University of Tennessee for the degree of Master of Science)
kind: report
file: "https://media.githubusercontent.com/media/openmsr/msr-archive/master/docs/ORNL-TM-2823.pdf (public copy in the openmsr msr-archive; fetched 2026-11-08; sha256 058b16ababca2b1773be851ac00e7b291e1e3df354f4c0430d04dbdea48f392a; not distributed)"
pages: 129
relevance: medium
topics: [transfer-function, spectra, experiments, msr-kinetics]
msrnoise: [feedback, FEEDBACK section 14, card TASK-20261027-03 P5, scripts/msre_digitize.py, configs/feedback/msre_digitized/e3_tables_3_5.yaml]
---
## Scope

Steffy's thesis on the neutron flux-to-reactivity frequency-response
tests of the MSRE at powers between zero and full power with 235U and
233U fuel, with pseudorandom binary (PRBS) and ternary (PRTS) sequences,
flux-demand and rod-demand signal generation, and several analysis
schemes (abstract, p. ix). **Read** for this card: the title page,
table of contents, abstract, and the pages the digitization reads (PDF
pp. 49-53, 105, 108-110, 112-113, 125-126, as page images). Printed page
= PDF page - 11. The chapters on signal generation, data acquisition, and
the 235U tests, and the appendix beyond Table VIII's test 27341 row, were
**not read**. A public copy was read; README rule 5 and the folder aliases
do not apply.

## Model and assumptions

The theoretical predictions compared with are those of
[kerlin-1971-nt10-analysis](kerlin-1971-nt10-analysis.md) (Figs. 4 and 5
of the thesis, "Theoretical Frequency Response" at several power levels,
list of figures p. v). The analysis schemes are CABS, CPSD, and FOURCO,
applied to the same record (pp. 38-39).

## Key equations

None used.

## Parameters and data

1. Table II, "Neutronic Characteristics of MSRE with 233U and 235U Fuel
   Salt at 1200 degF" (PDF p. 17, printed p. 6): 235U fuel coefficient
   -4.1e-5/degF, graphite -4.0e-5, total -8.1e-5; 233U -6.13e-5, -3.23e-5,
   -9.36e-5; generation time 2.4e-4 s (235U) and 4.0e-4 s (233U);
   stationary `beta_eff` 6.66e-3 and 2.64e-3; circulating 4.44e-3 and
   1.71e-3; reactivity change due to circulation -0.222 and -0.093 % dk/k
   (as pinned in the P5a addendum, PF10; not re-read for this card). The
   235U fuel coefficient differs from E1's Table I.
2. Tables III-V (PDF pp. 51-53, printed 40-42): magnitude ratio, phase,
   and coherence at 0.016491, 0.49474, and 0.98947 rad/s, from eight
   periods of a 127 x 3 PRBS analyzed by CABS and FOURCO, as 8 periods
   as one, 4 as one (two analyses, their average and standard deviation),
   2 as one (four analyses), and 1 (eight analyses, FOURCO only). The
   values are transcribed in `configs/feedback/msre_digitized/
   e3_tables_3_5.yaml` as printed strings.
3. Table VIII (appendix, PDF p. 122 on; the test 27341 row on PDF
   pp. 125-126, printed 114-115): Tables III-VII belong to tape 27341,
   233U, 8 MW, rod-demand, 127 x 3 PRBS, 8 periods; results in the
   thesis's own Figs. 13 and 26(c).

## Results

Normalization statements, quoted in the digitized file with locators:
the rod-demand PRBS magnitude ratios were "usually" multiplied by a
factor to agree with theory (p. 94, factor 1.75 for the zero-power 127 x 5
test of Fig. 26a; p. 97, caption of Fig. 26(c): 8 periods of 127 x 3 at
8 MW, factor 1.30; p. 98, caption of Fig. 26(d): 5 periods of 127 x 5 at
8 MW, factor 1.36; p. 99 text: factors 1.30 and 1.36 "to agree with the
theoretical curve at 0.4 rad/sec", with the signals of Figs. 26c and 26d
assigned the other way round from the captions; pp. 101-102: normalization
factors "often necessary", shapes in accord). **No statement read says
whether the magnitude ratios of Tables III-V are normalized.**

## Conventions

Magnitude ratio is power per reactivity as in the theory curves (units
and normalization as plotted in the thesis's figures, not re-read);
phase in degrees; the phase sign convention is not stated in the pages
read.

## Relevance to msrnoise

Tables III-V are the only tabulated measured 233U 8 MW responses (three
frequencies) in the sources of card TASK-20261027-03 P5. Whether to apply
a normalization factor to them is the comparison's rule (P5c), not the
data's.

## Cautions

- The text layer garbles the tables: Table IV prints "- 9" for -9;
  Table III's coherence header reads "COH" where the others read "Coh."
  (transcribed as printed).
- The p. 99 text and the Fig. 26 captions disagree on which figure has
  which factor (above).
- E3's `printed_page` offset is -11; an earlier record had +11 (fixed in
  the digitization, commit `9dbd875`).

## Addition (card TASK-20261027-03 P7a2): the stated cause of the normalization

**Read** as page images: PDF 112-113, printed pp. 101-102 (Discussion of
the rod-demand tests). The text states that with the PRBS pattern the
rod-demand results were "very encouraging" and that "normalization factors
were often necessary to get the experimental results to agree with the
theoretical predictions, but the shapes of the two were in accord" (p.
101). The postulated cause (p. 102): "if the bottom end of the rod did
not actually move the distance the gear train indicated, as might be the
case if any of the several possible high-friction conditions mentioned on
pages 92 and 93 actually existed, then the waveform would still be well
represented, but the indicated magnitude of the perturbations would be in
error"; this "explains the necessity of use of a normalization factor".
The author adds that these explanations "have not been proven but are
offered as reasonable explanations which fit the experimental
observations". For the PRTS pattern the scatter is explained by an
inaccurate rod-position indicator over part of the movements. The top of
p. 101 says of results whose test the page read does not identify that
"normalization of the results was not necessary". The
"pp. 105-113" cited in some notes are PDF pages, printed pp. 94-102.

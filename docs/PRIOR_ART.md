# Prior art and what is (and is not) new

Not new:
* Paired comparisons only move on disagreements (McNemar's test, 1947).
* Labelling only disagreements in an anytime-valid model-update audit, with
  matching label-complexity bounds: "Pay Only for Disagreement" (DISCERN),
  arXiv:2609.17560, 2026. **Cite it first.**
* Betting confidence sequences, with and without replacement: Waudby-Smith &
  Ramdas, JRSS-B 2023 (arXiv:2010.09686; arXiv:2006.04347).
* Cascades with calibrated or guaranteed error: e.g. Learn-then-Test
  (Angelopoulos et al.) and LLM-cascade calibration work.
* Costly feature acquisition and selective prediction as research areas.

Candidate contributions (to be confirmed by a proper literature review):
1. Certified *acquisition* cascades: the deferral decision controls which features
   are bought, and the certificate is paired non-inferiority to the full model.
2. One priority labelling order certifying a whole fixed-sequence ladder
   (Theorem 3), with exact finite-pool tests rather than i.i.d. sampling.
3. A class-conditional certificate with unknown class sizes (Theorem 4) and a
   demonstration that overall-only certification hides large minority-class harm.
Item 3's empirical finding is probably the most useful to practitioners.
None of these is a deep new statistical theory; say so in the paper.
The search behind this list was short (December 2026) and not systematic.

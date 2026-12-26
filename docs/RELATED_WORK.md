# Related work

This package builds on established methods.

* Paired comparisons depend only on disagreements (McNemar, 1947).
* Anytime-valid audits of model updates that label only disagreements, with
  label-complexity bounds: "Pay Only for Disagreement", arXiv:2609.17560.
* Betting tests with and without replacement: Waudby-Smith and Ramdas, JRSS-B
  2023 (arXiv:2010.09686; arXiv:2006.04347).
* Betting-based certification of model cascades on a finite population:
  CascadeFilter, arXiv:2611.08367.
* Risk-controlled thresholds, for example Learn then Test (Angelopoulos et al.).
* Costly feature acquisition and selective prediction.

What this package combines: certification of cascades that decide which features
to acquire, one labelling order shared by a fixed sequence of candidates, and a
class-conditional certificate when class sizes are unknown. The statistical tools
themselves are not new. This list is not a systematic review.

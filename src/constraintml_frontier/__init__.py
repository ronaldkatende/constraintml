"""ConstraintML Frontier: certify a cheaper model before it replaces a trusted one."""
__version__ = "1.1.0"
from .certify import exact_binary_pvalue, FinitePoolBet, BoundedBet
from .disagreement import audit_pair, audit_ladder, priority_order, LabelStore
from .cascade import plan_ladder, cascade_predictions
from .engine import search
from .audit import paired_audit
from .lazy import audit_lazy_ladder

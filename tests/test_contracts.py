import numpy as np
import pytest
from constraintml_frontier.disagreement import audit_pair, LabelStore


@pytest.mark.parametrize('order', [np.array([0,0]),np.array([1]),np.array([0,2])])
def test_repeated_or_missing_indices_not_valid_sampling(order):
    with pytest.raises(ValueError):
        audit_pair([0,1],[1,1],LabelStore(lambda i:0),order)


def test_missing_prediction_invalid_and_binary_assumption_explicit():
    with pytest.raises(ValueError):
        audit_pair([np.nan,1],[0,1],LabelStore(lambda i:0),np.arange(2))
    with pytest.raises(ValueError):
        audit_pair([0,1],[1,1],LabelStore(lambda i:0),np.arange(2),method='exact')

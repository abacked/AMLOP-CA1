from pathlib import Path
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from amlop_ca1.skew_experiment import LogOrderMeasurements, make_model


def test_log_preserves_weekday_indicators_and_input():
    values = np.array([[0, 2, 100, 6, 1], [10, 0, 0, 0, 0]], dtype=float)
    before = values.copy()
    transformed = LogOrderMeasurements().fit_transform(values)
    np.testing.assert_allclose(transformed[:, :3], np.log1p(before[:, :3]))
    np.testing.assert_array_equal(transformed[:, 3:], before[:, 3:])
    np.testing.assert_array_equal(values, before)


def test_log_candidate_keeps_training_statistics_and_excludes_leakage():
    n = 60
    frame = pd.DataFrame({
        'order_value': np.arange(1, n+1, dtype=float), 'num_items_ordered': np.ones(n),
        'country_code': ['MY']*n, 'collect_type': ['pickup']*n,
        'payment_method': ['cash']*n, 'order_date': ['2023-01-02']*n,
        'refund_value': np.arange(n)*100, 'is_fraud': np.arange(n)%2,
    })
    model = make_model(True).fit(frame, frame.is_fraud)
    numeric = model['preprocessing']['preprocess'].named_transformers_['numeric']
    before = numeric['impute'].statistics_.copy()
    inferred = frame.iloc[[0]].assign(order_value=np.nan, refund_value=1e12, is_fraud=1)
    assert np.isfinite(model.predict_proba(inferred)).all()
    np.testing.assert_array_equal(before, numeric['impute'].statistics_)
    assert not any('refund' in str(name) or 'fraud' in str(name)
                   for name in model['preprocessing'].get_feature_names_out())

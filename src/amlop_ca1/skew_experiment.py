"""Training-only raw/log comparison for eligible order measurements (#18)."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_score, recall_score
from sklearn.pipeline import Pipeline

from amlop_ca1 import cleaning
from amlop_ca1.features import REQUIRED_COLUMNS, make_feature_pipeline
from amlop_ca1.train_rz23 import split_by_date


class LogOrderMeasurements(TransformerMixin, BaseEstimator):
    """Apply log1p to amount, item count and value/item after train-only imputation.

    Numeric preprocessing orders these three measurements first. Weekday and
    any appended missing indicators are intentionally unchanged.
    """
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        result = np.array(X, dtype=float, copy=True)
        result[:, :3] = np.log1p(result[:, :3])
        return result

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


def make_model(log_numeric=False):
    preprocessing = make_feature_pipeline(scale_numeric=True)
    if log_numeric:
        numeric = preprocessing['preprocess'].transformers[0][1]
        numeric.steps.insert(1, ('log_measurements', LogOrderMeasurements()))
    return Pipeline([
        ('preprocessing', preprocessing),
        ('model', LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42)),
    ])


def compare_skew(frame):
    """Fit two candidates on training rows; report validation only, never test scores."""
    dated = frame.dropna(subset=['order_date'])
    train, valid, test, train_end, valid_end = split_by_date(dated)
    if train.empty or valid.empty or train.is_fraud.nunique() != 2 or valid.is_fraud.nunique() != 2:
        raise ValueError('Need nonempty temporal train/validation sets with both classes')
    columns = list(REQUIRED_COLUMNS)
    results = []
    for log_numeric in (False, True):
        model = make_model(log_numeric).fit(train[columns], train.is_fraud)
        probability = model.predict_proba(valid[columns])[:, 1]
        prediction = probability >= .5
        results.append({
            'candidate': 'log1p' if log_numeric else 'raw',
            'valid_pr_auc': float(average_precision_score(valid.is_fraud, probability)),
            'valid_precision': float(precision_score(valid.is_fraud, prediction, zero_division=0)),
            'valid_recall': float(recall_score(valid.is_fraud, prediction, zero_division=0)),
        })
    return {
        'train_rows': len(train), 'validation_rows': len(valid), 'held_out_test_rows': len(test),
        'unknown_dates_excluded': len(frame)-len(dated),
        'train_end_exclusive': str(train_end.date()), 'validation_end_exclusive': str(valid_end.date()),
        'results': results, 'selection_metric': 'validation PR-AUC',
        'test_evaluated': False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', default='data')
    parser.add_argument('--batch', default='base')
    parser.add_argument('--out', default='reports/generated/skew-comparison.json')
    args = parser.parse_args()
    frame = cleaning.clean_and_merge(*cleaning.load_batch(args.data_dir, args.batch))
    result = compare_skew(frame)
    target = Path(args.out)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()

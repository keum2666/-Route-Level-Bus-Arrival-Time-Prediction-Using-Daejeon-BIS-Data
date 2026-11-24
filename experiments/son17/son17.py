"""Generate the local SON17 prediction CSV from the supplied data and frozen SON16."""
import argparse
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent
for directory in (EXPERIMENTS, EXPERIMENTS / 'son14', EXPERIMENTS / 'son15'):
    sys.path.insert(0, str(directory))

from common import CONTEST_ZIP, SUBMISSIONS, as_category, base_features, load_contest
from son14_minute2 import expected_seconds, minute2_features
from son15_oof import expected_oof


CUTS = np.array([.55, .70, .82, .92, 1., 1.08, 1.20, 1.35, 1.60, 2.0])
THRESHOLD = 240
WEIGHT = .25
DEFAULT_OUTPUT = SUBMISSIONS / 'SON17_submission.csv'


def feature_frame(learn, target, reference):
    timing = minute2_features(learn, target, expected=reference)['frac_mid2']
    return base_features(target).join(timing).assign(reference_sec=reference)


def median_ratios(cdf):
    sorted_cdf = np.sort(cdf, axis=1)
    right = (sorted_cdf < .5).sum(axis=1)
    bracketed = (right > 0) & (right < len(CUTS))
    median = np.full(len(cdf), np.nan)
    index = np.flatnonzero(bracketed)
    upper = right[bracketed]
    lower = upper - 1
    a, b = sorted_cdf[index, lower], sorted_cdf[index, upper]
    median[bracketed] = CUTS[lower] + (.5 - a) / (b - a) * (CUTS[upper] - CUTS[lower])
    return median, bracketed


def ordinal_prediction(learn, valid, baseline, jobs):
    reference_train = expected_oof(learn, learn)
    reference_hold = expected_seconds(learn, valid).to_numpy()
    x, z = as_category(feature_frame(learn, learn, reference_train),
                       feature_frame(learn, valid, reference_hold))
    ratio = learn.tt_sec.to_numpy() / np.maximum(reference_train, 1.)
    cdf = []
    for cut in CUTS:
        model = LGBMClassifier(n_estimators=125, learning_rate=.10, num_leaves=31,
                               min_child_samples=20, random_state=0, n_jobs=jobs, verbosity=-1)
        cdf.append(model.fit(x, ratio <= cut).predict_proba(z)[:, 1])
    median, bracketed = median_ratios(np.column_stack(cdf))
    return np.where(bracketed, median * np.maximum(reference_hold, 1.), baseline), bracketed


def load_sample():
    with ZipFile(CONTEST_ZIP) as archive:
        members = [name for name in archive.namelist()
                   if Path(name).name == 'sample_submission.csv' and not name.startswith('__MACOSX/')]
        if len(members) != 1:
            raise ValueError('Expected one sample_submission.csv in the contest archive')
        with archive.open(members[0]) as sample:
            return pd.read_csv(sample, dtype={'row_id': str})


def generate(jobs):
    learn, test = load_contest()
    sample = load_sample()
    baseline = pd.read_csv(SUBMISSIONS / 'SON16_submission.csv', dtype={'row_id': str})
    columns = ['row_id', 'tt_sec']
    if list(sample.columns) != columns or list(baseline.columns) != columns:
        raise ValueError('Unexpected submission columns')
    if len(sample) != 111563 or not sample.row_id.is_unique or not test.row_id.is_unique:
        raise ValueError('Unexpected competition row count or duplicate IDs')
    np.testing.assert_array_equal(sample.row_id, baseline.row_id)
    if set(sample.row_id) != set(test.row_id):
        raise ValueError('Test and sample IDs differ')
    test = test.set_index('row_id').loc[sample.row_id].reset_index()

    original = baseline.tt_sec.to_numpy()
    weekday = test.date.isin(['2024-09-26', '2024-09-27']).to_numpy()
    sunday = test.date.eq('2024-09-29').to_numpy()
    if not np.array_equal(weekday, ~sunday) or (weekday.sum(), sunday.sum()) != (80715, 30848):
        raise ValueError('Unexpected test date counts')

    # Reconstruct timing from complete weekday trips before applying the cutoff.
    weekday_baseline = original[weekday]
    medians, bracketed = ordinal_prediction(learn, test.loc[weekday], weekday_baseline, jobs)
    mix = (weekday_baseline <= THRESHOLD) & bracketed
    weekday_baseline[mix] = np.round(
        (1 - WEIGHT) * weekday_baseline[mix] + WEIGHT * medians[mix], 1)
    prediction = original.copy()
    prediction[weekday] = weekday_baseline

    unchanged = sunday | (original > THRESHOLD)
    np.testing.assert_array_equal(prediction[unchanged], original[unchanged])
    if not np.isfinite(prediction).all() or (prediction < 0).any():
        raise ValueError('Invalid travel-time prediction')
    print(f'Rows: {len(prediction)}, mixed: {mix.sum()}, changed: {(prediction != original).sum()}, '
          f'Sunday unchanged: {sunday.sum()}', file=sys.stderr)
    return baseline.assign(tt_sec=prediction)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jobs', type=int, default=2)
    output = parser.add_mutually_exclusive_group()
    output.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    output.add_argument('--stdout', action='store_true', help='Emit the UTF-8 CSV to standard output.')
    args = parser.parse_args()
    csv = generate(args.jobs).to_csv(index=False, lineterminator='\r\n').encode('ascii')
    if args.stdout:
        sys.stdout.buffer.write(csv)
        return
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        if args.output.read_bytes() != csv:
            parser.error(f'{args.output} already exists with different bytes; choose a new --output')
    else:
        with args.output.open('xb') as file:
            file.write(csv)
    print(args.output)


if __name__ == '__main__':
    main()

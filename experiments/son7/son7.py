"""본선 SON7 제출 CSV 생성."""

from argparse import ArgumentParser
from pathlib import Path
from unicodedata import normalize

import lightgbm as lgb
import numpy as np
import pandas as pd

EXPERIMENT_DIR = Path(__file__).resolve().parents[2] / 'submissions'
TRAIN_DATES = ('2024-09-23', '2024-09-24', '2024-09-25', '2024-09-28')
TEST_DATES = ('2024-09-26', '2024-09-27', '2024-09-29')
ROUTES = {'2', '211', '311', '704', 'B1'}
SUNDAY = '2024-09-29'
SON7_WEIGHT = 0.5



RAW = [
    'row_id', 'route_nm', 'route_id', 'route_type', 'direction', 'interval_wd',
    'interval_sat', 'interval_sun', 'first_time', 'last_time', 'from_stop', 'to_stop',
    'from_lat', 'from_lon', 'to_lat', 'to_lon', 'stop_seq', 'dist_m', 'arrive_hour', 'date',
]

def normalize_frame(data):
    return data.assign(date=pd.to_datetime(data['date']).dt.strftime('%Y-%m-%d'))


SEGMENT = ['route_id', 'direction', 'from_stop', 'to_stop']

def statistical_prediction(fit, target):
    """Predict directly from median travel times at the same segment and hour."""
    assert set(fit['date']).isdisjoint(target['date'])
    def estimates(ref):
        split = ref.assign(arrive_hour=ref['arrive_hour'].astype('int64'))
        g_seg = split.groupby(SEGMENT, observed=True)['tt_sec'].median().rename('any_hour')
        nearby = pd.concat(
            [split[SEGMENT + ['arrive_hour', 'tt_sec']].assign(arrive_hour=split['arrive_hour'] + d)
             for d in (-1, 0, 1)],
            ignore_index=True,
        )
        keys = SEGMENT + ['arrive_hour']
        near_stats = nearby.groupby(keys, observed=True)['tt_sec'].agg(['median', 'size'])
        exact = split.groupby(keys, observed=True)['tt_sec'].agg(exact='median', exact_n='size')
        x = target[keys].join(g_seg, on=SEGMENT).join(near_stats, on=keys).join(exact, on=keys)
        multi = x['size'].fillna(0.0)
        exact_count = x['exact_n'].fillna(0.0)
        broad_segment = x['any_hour'].fillna(split['tt_sec'].median())
        time_segment = (multi * x['median'].fillna(0) + 6 * broad_segment) / (multi + 6)
        return (exact_count * x['exact'].fillna(0) + 8 * time_segment) / (exact_count + 8)

    estimate = estimates(fit)
    fit_weekend = pd.to_datetime(fit['date']).dt.day_of_week.ge(5)
    target_weekend = pd.to_datetime(target['date']).dt.day_of_week.ge(5)
    if target_weekend.all() and fit_weekend.any():
        matching_weekend = estimates(fit.loc[fit_weekend])
        estimate = 0.8 * matching_weekend + 0.2 * estimate
    elif not target_weekend.any() and (~fit_weekend).any():
        estimate = estimates(fit.loc[~fit_weekend])
    return estimate.to_numpy()


CATEGORIES = ['route_id', 'route_type', 'direction', 'from_stop', 'to_stop']
FEATURES = [
    'route_id', 'route_type', 'direction', 'from_stop', 'to_stop', 'stop_seq', 'dist_m',
    'from_lat', 'from_lon', 'to_lat', 'to_lon', 'dlat', 'dlon', 'arrive_hour',
    'interval', 'interval_wd', 'interval_sat', 'interval_sun',
    'is_weekend', 'is_peak', 'from_first_hour', 'until_last_hour',
]

def build_input(data):
    x = data.copy()
    day = pd.to_datetime(x['date']).dt.day_of_week
    x['interval'] = np.select([day.eq(5), day.eq(6)], [x['interval_sat'], x['interval_sun']], x['interval_wd'])
    x['is_weekend'] = day.ge(5).astype(int)
    x['is_peak'] = x['arrive_hour'].isin([7, 8, 9, 17, 18, 19]).astype(int)
    x['dlat'] = x['to_lat'] - x['from_lat']
    x['dlon'] = x['to_lon'] - x['from_lon']
    first = x['first_time'] // 100 + (x['first_time'] % 100) / 60
    last = x['last_time'] // 100 + (x['last_time'] % 100) / 60
    x['from_first_hour'] = x['arrive_hour'] - first
    x['until_last_hour'] = last - x['arrive_hour']
    for name in CATEGORIES:
        x[name] = x[name].astype('string').fillna('missing').astype(str)
    return x[FEATURES]


def residual_prediction(fit, target, selected_rounds=(200, 500)):
    """Fit only the deviation from a history-based estimate."""
    train_prior = pd.Series(index=fit.index, dtype=float)
    for day in sorted(fit['date'].unique()):
        same = fit['date'].eq(day)
        train_prior.loc[same] = statistical_prediction(fit.loc[~same], fit.loc[same])
    assert np.isfinite(train_prior).all()
    target_prior = statistical_prediction(fit, target)
    x = build_input(fit)
    z = build_input(target)
    for c in CATEGORIES:
        categories = pd.CategoricalDtype(categories=sorted(x[c].unique()))
        x[c] = pd.Categorical(x[c], dtype=categories)
        z[c] = pd.Categorical(z[c].where(z[c].isin(categories.categories)), dtype=categories)
    est = lgb.LGBMRegressor(
        objective='regression_l1', learning_rate=.08, num_leaves=63, min_child_samples=100,
        n_estimators=max(selected_rounds), subsample=.85, subsample_freq=1,
        colsample_bytree=.85, verbosity=-1, n_jobs=2, random_state=0,
    )
    labels = np.log1p(fit['tt_sec'].to_numpy()) - np.log1p(train_prior.to_numpy())
    est.fit(x, labels, categorical_feature=CATEGORIES)
    return {
        f'residual_{rounds}':np.maximum(0.0, np.expm1(np.log1p(target_prior) + est.predict(z, num_iteration=rounds)))
        for rounds in selected_rounds
    }
def selected_prediction(fit, target):
    return residual_prediction(fit, target, selected_rounds=(500,))['residual_500']


def metrics(target, pred):
    error = np.asarray(pred) - np.asarray(target)
    return float(np.abs(error).mean()), float(np.sqrt(np.square(error).mean()))


def find_data_dir(path, experiment_dir=EXPERIMENT_DIR):
    """본선 파일 폴더를 찾습니다. 별도 위치라면 --data-dir로 지정합니다."""
    if path is not None:
        return path.expanduser().resolve()

    candidates = []
    directory = experiment_dir.resolve()
    for parent in (directory, *directory.parents):
        candidates.extend((parent / 'data' / 'final', parent))
        if parent == directory.parent:
            for child in parent.iterdir():
                name = normalize('NFC', child.name).replace(' ', '')
                if child.is_dir() and name == '대회용데이터':
                    candidates.extend(sorted(file.parent for file in child.rglob('train.parquet')))
    required = ('train.parquet', 'test.parquet', 'sample_submission.csv')
    for directory in candidates:
        if all((directory / name).is_file() for name in required):
            return directory
    raise FileNotFoundError('본선 train.parquet, test.parquet, sample_submission.csv 폴더를 --data-dir로 지정하세요.')


def read_data_frame(path, expected_dates, expected_rows, extra=()):
    frame = normalize_frame(pd.read_parquet(path, columns=RAW + list(extra)))
    frame['row_id'] = frame['row_id'].astype('string')
    if (len(frame) != expected_rows or set(frame['date']) != set(expected_dates)
            or set(frame['route_nm']) != ROUTES or frame['row_id'].isna().any()
            or not frame['row_id'].is_unique):
        raise ValueError(f'본선 데이터의 날짜, 노선, 행 ID를 확인하세요. {path}')
    return frame


def read_train(directory, extra=()):
    train = read_data_frame(directory / 'train.parquet', TRAIN_DATES, 154_327, ('tt_sec', *extra))
    if not (np.isfinite(train['tt_sec']).all() and train['tt_sec'].ge(0).all()):
        raise ValueError('본선 학습 데이터의 통행시간을 확인하세요.')
    return train


def read_submission(path, test_ids):
    result = pd.read_csv(path, dtype={'row_id': 'string'}, float_precision='round_trip')
    if (list(result) != ['row_id', 'tt_sec'] or len(result) != len(test_ids)
            or not result['row_id'].is_unique or set(result['row_id']) != test_ids
            or not np.isfinite(result['tt_sec']).all() or not result['tt_sec'].ge(0).all()):
        raise ValueError(f'제출 파일의 행 ID와 통행시간을 확인하세요. {path}')
    return result.set_index('row_id')['tt_sec']


def shorter_blend(base, candidate, weight):
    return base + weight * np.minimum(candidate - base, 0.0)


def make_submission(data_dir, experiment_dir):
    train = read_train(data_dir)
    test = read_data_frame(data_dir / 'test.parquet', TEST_DATES, 111_563)
    test_ids = set(test['row_id'])
    sample = read_submission(data_dir / 'sample_submission.csv', test_ids)
    son2 = read_submission(experiment_dir / 'SON2_submission.csv', test_ids).reindex(sample.index)
    son5 = read_submission(experiment_dir / 'SON5_submission.csv', test_ids).reindex(sample.index)
    target = test.loc[test['date'].eq(SUNDAY)]
    if len(target) != 30_848:
        raise ValueError('일요일 평가 행 수를 확인하세요.')

    new = selected_prediction(train, target)
    if len(new) != len(target) or not np.isfinite(new).all():
        raise ValueError('새 일요일 예측에 유효하지 않은 값이 있습니다.')
    previous = son5.loc[target['row_id']].to_numpy()
    combined = np.round(shorter_blend(previous, new, SON7_WEIGHT), decimals=1)
    result = son2.copy()
    result.loc[target['row_id']] = combined
    return result.rename('tt_sec').reset_index(), int(np.count_nonzero(combined != previous))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, help='본선 parquet 및 sample_submission.csv 폴더')
    parser.add_argument('--experiment-dir', type=Path, default=EXPERIMENT_DIR,
                        help='SON2·SON5 제출 CSV 폴더')
    parser.add_argument('--output', type=Path, help='저장할 CSV 경로')
    args = parser.parse_args()

    directory = args.experiment_dir.expanduser().resolve()
    data = find_data_dir(args.data_dir, directory)
    output = args.output or directory / 'SON7_submission.csv'
    output = output.expanduser().resolve()
    submission, changed = make_submission(data, directory)
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_suffix('.csv.tmp')
    submission.to_csv(temp, index=False)
    reopened = pd.read_csv(temp, dtype={'row_id': 'string'}, float_precision='round_trip')
    pd.testing.assert_frame_equal(submission, reopened, check_exact=True)
    temp.replace(output)
    print(f'{output} 저장 / {len(submission):,}행 / 일요일 SON5 대비 변경 {changed:,}행')


if __name__ == '__main__':
    main()

"""본선 SON6 제출 CSV 생성."""

from argparse import ArgumentParser
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

SUBMISSIONS = Path(__file__).resolve().parents[2] / 'submissions'

ROUTES = {'2', '211', '311', '704', 'B1'}
TRAIN_DATES = {'2024-09-23', '2024-09-24', '2024-09-25', '2024-09-28'}
TEST_DATES = {'2024-09-26', '2024-09-27', '2024-09-29'}
SON6_WEIGHT = 0.10
SON6_ROUNDS = {'전체': 145, '2': 50, '211': 46, '311': 44, '704': 33, 'B1': 49}

RAW = [
    'row_id', 'route_nm', 'route_id', 'route_type', 'direction', 'interval_wd',
    'interval_sat', 'interval_sun', 'from_lat', 'from_lon', 'to_lat', 'to_lon',
    'stop_seq', 'dist_m', 'arrive_hour', 'date',
]


BASE = ['route_id', 'route_type', 'direction', 'interval', 'from_lat', 'from_lon', 'to_lat', 'to_lon', 'dlat', 'dlon', 'stop_seq', 'dist_m', 'arrive_hour', 'is_weekend', 'is_peak']
PEAK = {17, 18, 19, 7, 8, 9}

def base_features(frame):
    x = frame.copy()
    day = pd.to_datetime(x['date']).dt.day_of_week
    x['is_weekend'] = (day >= 5).astype(int)
    x['interval'] = np.select([day == 5, day == 6], [x['interval_sat'], x['interval_sun']], default=x['interval_wd'])
    x['is_peak'] = x['arrive_hour'].isin(PEAK).astype(int)
    x['dlat'] = x['to_lat'] - x['from_lat']
    x['dlon'] = x['to_lon'] - x['from_lon']
    return x

def fit_columns(fit, val, columns):
    x_fit, x_val = fit[columns].copy(), val[columns].copy()
    for col in ('route_id', 'from_stop', 'to_stop'):
        if col in columns:
            dtype = pd.CategoricalDtype(sorted(x_fit[col].dropna().unique()))
            x_fit[col] = pd.Categorical(x_fit[col], dtype=dtype)
            x_val[col] = pd.Categorical(x_val[col], dtype=dtype)
    return x_fit, x_val

def prepare_inputs(fit, other, spec):
    return fit_columns(base_features(fit), base_features(other), BASE)


BASELINE_PARAMS = {'objective': 'regression_l1', 'learning_rate': 0.1, 'num_leaves': 127, 'min_child_samples': 50, 'subsample': 0.8, 'subsample_freq': 1, 'colsample_bytree': 0.8, 'n_estimators': 1000, 'random_state': 0, 'verbose': -1, 'n_jobs': 2}
def training_labels(frame, transform):
    y = frame['tt_sec'].to_numpy()
    return np.log1p(y) if transform == 'log' else y

def as_seconds(values, transform):
    return np.expm1(values) if transform == 'log' else values

def fit_model(fit, target, spec, rounds=None):
    x_fit, x_target = prepare_inputs(fit, target, spec)
    transform = spec['transform']
    y_fit = training_labels(fit, transform)
    params = BASELINE_PARAMS | spec['params'] | {'metric': 'None'}
    if rounds is not None:
        params['n_estimators'] = rounds
    model = lgb.LGBMRegressor(**params)

    if rounds is None:
        y_val = training_labels(target, transform)

        def score_seconds(_y_true, y_pred):
            absolute_error = np.abs(as_seconds(y_pred, transform) - target['tt_sec'].to_numpy())
            return 'mae_seconds', float(absolute_error.mean()), False

        model.fit(
            x_fit, y_fit, eval_set=[(x_target, y_val)],
            eval_metric=score_seconds, callbacks=[lgb.early_stopping(60, verbose=False)],
        )
    else:
        model.fit(x_fit, y_fit)

    prediction = as_seconds(model.predict(x_target), transform)
    return prediction, model.best_iteration_ or model.n_estimators_


SPEC = {'extra': [], 'transform': 'log', 'params': {}}

def lightgbm_pair(fit, target, rounds=None):
    pooled_rounds = None if rounds is None else rounds['전체']
    pooled, pooled_count = fit_model(fit, target, SPEC, rounds=pooled_rounds)
    by_route = np.empty(len(target))
    counts = {'전체': int(pooled_count)}
    for route, indices in target.groupby('route_nm', observed=True).indices.items():
        target_route = target.iloc[indices]
        fit_route = fit.loc[fit['route_nm'].eq(route)]
        route_rounds = None if rounds is None else rounds[route]
        pred, count = fit_model(fit_route, target_route, SPEC, rounds=route_rounds)
        by_route[indices] = pred
        counts[route] = int(count)
    return pooled, by_route, counts


def load_data(directory, *, train_only=False):
    train = pd.read_parquet(directory / 'train.parquet',
                            columns=RAW + ['tt_sec', 'vehicle_id', 'first_time', 'last_time'])
    train['date'] = pd.to_datetime(train['date'], errors='raise').dt.strftime('%Y-%m-%d')
    train['route_nm'] = train['route_nm'].astype('string')
    if (len(train) != 154_327 or set(train['route_nm']) != ROUTES
            or set(train['date']) != TRAIN_DATES or not train['row_id'].is_unique
            or not np.isfinite(train['tt_sec']).all() or not train['tt_sec'].ge(0).all()):
        raise ValueError('본선 학습 파일의 행, 노선, 날짜와 정답을 확인하세요.')
    if train_only:
        return train
    test = pd.read_parquet(directory / 'test.parquet', columns=RAW)
    test['row_id'] = test['row_id'].astype('string')
    test['date'] = pd.to_datetime(test['date'], errors='raise').dt.strftime('%Y-%m-%d')
    test['route_nm'] = test['route_nm'].astype('string')
    if (len(test) != 111_563 or set(test['route_nm']) != ROUTES
            or set(test['date']) != TEST_DATES or not test['row_id'].is_unique):
        raise ValueError('본선 테스트 파일의 행, 노선과 날짜를 확인하세요.')
    return train, test


def read_submission(path, test_ids):
    result = pd.read_csv(path, dtype={'row_id': 'string'}, float_precision='round_trip')
    if (list(result) != ['row_id', 'tt_sec'] or len(result) != len(test_ids)
            or not result['row_id'].is_unique or set(result['row_id']) != test_ids
            or not np.isfinite(result['tt_sec']).all() or not result['tt_sec'].ge(0).all()):
        raise ValueError(f'제출 파일의 행 ID와 통행시간을 확인하세요. {path}')
    return result.set_index('row_id')['tt_sec']


def make_submission(directory, son5_path):
    train, test = load_data(directory)
    test_ids = set(test['row_id'])
    sample = read_submission(directory / 'sample_submission.csv', test_ids)
    son5 = read_submission(son5_path, test_ids).reindex(sample.index)
    sunday = test.loc[test['date'].eq('2024-09-29')]
    if len(sunday) != 30_848:
        raise ValueError('일요일 평가 행 수를 확인하세요.')
    full, by_route, _ = lightgbm_pair(train, sunday, rounds=SON6_ROUNDS)
    candidate = (full + by_route) / 2
    if not np.isfinite(candidate).all() or (candidate < 0).any():
        raise ValueError('일요일 예측에 유효하지 않은 값이 있습니다.')
    result = son5.copy()
    original = son5.loc[sunday['row_id']].to_numpy()
    blended = np.round((1 - SON6_WEIGHT) * original + SON6_WEIGHT * candidate, decimals=1)
    result.loc[sunday['row_id']] = blended
    return result.rename('tt_sec').reset_index(), int(np.count_nonzero(blended != original))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, required=True, help='본선 parquet 및 sample_submission.csv 폴더')
    parser.add_argument('--son5', type=Path, default=SUBMISSIONS / 'SON5_submission.csv',
                        help='SON5 제출 CSV 경로')
    parser.add_argument('--output', type=Path, default=SUBMISSIONS / 'SON6_submission.csv')
    args = parser.parse_args()
    submission, changed = make_submission(args.data_dir, args.son5)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_suffix('.csv.tmp')
    submission.to_csv(temp, index=False)
    saved = pd.read_csv(temp, dtype={'row_id': 'string'}, float_precision='round_trip')
    pd.testing.assert_frame_equal(saved, submission, check_exact=True)
    temp.replace(args.output)
    print(f'{args.output} / {len(submission):,}행 / 일요일 변경 {changed:,}행')


if __name__ == '__main__':
    main()

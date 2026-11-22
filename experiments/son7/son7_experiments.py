"""본선 날짜별 검증과 SON7 일요일 혼합 비교."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from catboost import CatBoostRegressor
import lightgbm as lgb
import numpy as np
import pandas as pd

from son7 import (
    CATEGORIES, EXPERIMENT_DIR, TRAIN_DATES, build_input, find_data_dir, metrics,
    read_train, residual_prediction, shorter_blend, statistical_prediction,
)

SATURDAY = TRAIN_DATES[-1]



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


def reference_lightgbm(fit, target):
    xf, xv = (base_features(frame)[BASE].copy() for frame in (fit, target))
    categories = pd.CategoricalDtype(sorted(xf['route_id'].dropna().unique()))
    xf['route_id'] = pd.Categorical(xf['route_id'], dtype=categories)
    xv['route_id'] = pd.Categorical(xv['route_id'], dtype=categories)
    model = lgb.LGBMRegressor(
        objective='regression_l1', learning_rate=0.1, num_leaves=127, min_child_samples=50,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.8, n_estimators=145,
        random_state=0, verbose=-1, n_jobs=2, metric='None',
    )
    model.fit(xf, np.log1p(fit['tt_sec'].to_numpy()))
    return np.expm1(model.predict(xv))



def reference_catboost(fit, target, use_vehicle):
    # SON5 기록에 나온 피처를 참고해 만든 토요일 비교용 모델입니다.
    def make_inputs(frame):
        x = base_features(frame)
        columns = BASE + ['first_time', 'last_time', 'interval_wd', 'interval_sat', 'interval_sun']
        if use_vehicle:
            for hour in ('first_time', 'last_time'):
                x[hour + '_minutes'] = (x[hour] // 100) * 60 + x[hour] % 100
            x['since_first'] = x['arrive_hour'] * 60 - x['first_time_minutes']
            x['to_last'] = x['last_time_minutes'] - x['arrive_hour'] * 60
            columns += ['since_first', 'to_last', 'vehicle_id']
        cat = [c for c in ('route_id', 'route_type', 'direction', 'vehicle_id') if c in columns]
        for c in cat:
            x[c] = x[c].astype('string').fillna('missing').astype(str)
        return x[columns], cat

    xf, categorical = make_inputs(fit)
    xv, _ = make_inputs(target)
    model = CatBoostRegressor(
        iterations=1400, depth=7, learning_rate=0.1, loss_function='MAE',
        random_seed=0, verbose=False, allow_writing_files=False, thread_count=3,
    )
    model.fit(xf, fit['tt_sec'], cat_features=categorical)
    return np.maximum(0.0, model.predict(xv))


def cat_prediction(fit, target, *, transform, rounds):
    model = CatBoostRegressor(
        iterations=rounds, depth=8, learning_rate=0.10, loss_function='MAE',
        random_seed=0, verbose=False, allow_writing_files=False, thread_count=2,
    )
    labels = fit['tt_sec'].to_numpy()
    if transform == 'log':
        labels = np.log1p(labels)
    model.fit(build_input(fit), labels, cat_features=CATEGORIES)
    pred = model.predict(build_input(target))
    return np.maximum(0.0, np.expm1(pred) if transform == 'log' else pred)


def validate_date(data_dir, date):
    train = read_train(data_dir, extra=('vehicle_id',))
    fit = train.loc[train['date'].ne(date)]
    target = train.loc[train['date'].eq(date)]
    history = statistical_prediction(fit, target)
    raw = cat_prediction(fit, target, transform='raw', rounds=850)
    log = cat_prediction(fit, target, transform='log', rounds=850)
    average = (raw + log) / 2

    predictions = {
        'history': history,
        'raw': raw,
        'log': log,
        'cat_min': np.minimum(raw, log),
        'cat_average': average,
        'min_history_15': np.minimum(average, 0.85 * average + 0.15 * history),
        **residual_prediction(fit, target),
    }
    for weight in (0.15, 0.30, 0.50):
        predictions[f'history_{weight:.2f}'] = (1 - weight) * average + weight * history
    result = pd.DataFrame({'row_id': target['row_id'], 'tt_sec': target['tt_sec'], **predictions})
    print(f'{date} 검증 완료', flush=True)
    return result


def saturday_references(data_dir):
    train = read_train(data_dir, extra=('vehicle_id',))
    fit = train.loc[train['date'].ne(SATURDAY)]
    target = train.loc[train['date'].eq(SATURDAY)]
    pooled = reference_lightgbm(fit, target)
    vehicle = reference_catboost(fit, target, use_vehicle=True)
    schedule = reference_catboost(fit, target, use_vehicle=False)
    print('토요일 SON2·SON5 방식 참고 모델 학습 완료', flush=True)
    return pd.DataFrame({
        'row_id': target['row_id'],
        'ref_son2': vehicle,
        'ref_son5': np.minimum.reduce([pooled, vehicle, schedule]),
    })


def summarize(frame, candidates):
    result = []
    for name in candidates:
        mae, rmse = metrics(frame['tt_sec'], frame[name])
        result.append({'방법': name, 'MAE': mae, 'RMSE': rmse})
    return pd.DataFrame(result).sort_values(['MAE', 'RMSE'])


def compare_mixes(frame):
    candidates = (
        'cat_average', 'cat_min', 'history_0.15', 'history_0.30',
        'min_history_15', 'history', 'residual_200', 'residual_500',
    )
    results = []
    base = frame['ref_son5']
    for name in ('ref_son2', 'ref_son5'):
        mae, rmse = metrics(frame['tt_sec'], frame[name])
        results.append({'방법': name, 'MAE': mae, 'RMSE': rmse})
    for name in candidates:
        for weight in (0.25, 0.50, 0.75):
            new = frame[name]
            blends = {
                '평균': base + weight * (new - base),
                '짧은 값만': shorter_blend(base, new, weight),
            }
            for operation, prediction in blends.items():
                mae, rmse = metrics(frame['tt_sec'], prediction)
                results.append({'방법': f'{name} / {operation} / {weight:.0%}', 'MAE':mae, 'RMSE':rmse})
    return pd.DataFrame(results).sort_values(['MAE', 'RMSE'])


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, help='본선 parquet 및 sample_submission.csv 폴더')
    parser.add_argument('--jobs', type=int, default=1, help='날짜 및 비교 모델 학습에 사용할 병렬 작업 수')
    parser.add_argument('--weekend-only', action='store_true', help='토요일 검증과 혼합 비교만 실행')
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error('--jobs는 1 이상이어야 합니다.')

    data = find_data_dir(args.data_dir)
    dates = (SATURDAY,) if args.weekend_only else TRAIN_DATES
    with ProcessPoolExecutor(max_workers=min(args.jobs, len(dates) + 1)) as pool:
        validations = {date: pool.submit(validate_date, data, date) for date in dates}
        reference_job = pool.submit(saturday_references, data)
        predictions = {date: job.result() for date, job in validations.items()}
        references = reference_job.result()

    saturday = predictions[SATURDAY].merge(references, on='row_id', validate='one_to_one')
    if len(saturday) != 33_558:
        raise ValueError('토요일 검증 행 수를 확인하세요.')
    columns = [column for column in predictions[SATURDAY] if column not in ('row_id', 'tt_sec')]
    if not args.weekend_only:
        print('본선 날짜별 홀드아웃을 합친 검증')
        print(summarize(pd.concat(predictions.values()), columns).to_string(index=False, float_format='%.5f'))
    print('토요일 단독 예측')
    print(summarize(saturday, columns).to_string(index=False, float_format='%.5f'))
    print('토요일 참고 모델과 혼합 비교')
    print(compare_mixes(saturday).to_string(index=False, float_format='%.5f'))


if __name__ == '__main__':
    main()

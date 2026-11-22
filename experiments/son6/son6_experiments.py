"""본선 토요일에서 SON6 LightGBM과 혼합 비율 검증."""

from argparse import ArgumentParser
from pathlib import Path

from catboost import CatBoostRegressor
import numpy as np
import pandas as pd

from son6 import BASE, base_features, lightgbm_pair, load_data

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

def metrics(actual, pred):
    error = actual - pred
    return {'MAE': float(np.abs(error).mean()), 'RMSE': float(np.sqrt(np.square(error).mean()))}


def evaluate(train):
    sat = train['date'].eq('2024-09-28')
    fit, val = train.loc[~sat], train.loc[sat]
    actual = val['tt_sec'].to_numpy()
    pooled, by_route, selected_rounds = lightgbm_pair(fit, val)
    candidate = (pooled + by_route) / 2

    # SON5 토요일 예측 파일이 없으므로 별도로 학습한 세 모델의 최솟값을 참조합니다.
    cat_base = reference_catboost(fit, val, use_vehicle=False)
    cat_vehicle = reference_catboost(fit, val, use_vehicle=True)
    reference = np.minimum.reduce([pooled, cat_base, cat_vehicle])
    rows = [{'방법': name, **metrics(actual, pred)}
            for name, pred in [('v19 기본', pooled), ('노선별 LightGBM', by_route),
                               ('전체 + 노선별 LightGBM 1:1', candidate),
                               ('SON5 방식 참고 모형', reference)]]
    mixes = []
    for weight in (0.10, 0.20, 0.30):
        prediction = (1 - weight) * reference + weight * candidate
        mixes.append({'방법': f'참고 모형에 LightGBM 혼합 {weight:.0%}',
                      '비율': weight, **metrics(actual, prediction)})
    best_mix = min(mixes, key=lambda r: (r['MAE'], r['RMSE']))
    # 비교에서도 개선이 없으면 실험 제출의 변경 폭을 10%로 제한합니다.
    weight = best_mix['비율'] if best_mix['MAE'] < rows[-1]['MAE'] else 0.10
    print(pd.DataFrame(rows + mixes).drop(columns='비율').to_string(index=False, float_format='%.5f'))
    print(f'일요일 새 예측 비중 {weight:.0%} / 새 예측 내부 전체 모델 50%, 노선별 모델 50%')
    print('토요일 검증에서 고른 반복 횟수', selected_rounds)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, required=True, help='본선 train.parquet 폴더')
    args = parser.parse_args()
    evaluate(load_data(args.data_dir, train_only=True))


if __name__ == '__main__':
    main()

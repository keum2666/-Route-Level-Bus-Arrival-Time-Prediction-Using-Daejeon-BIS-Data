"""SON5 재현 — 목·금은 SON1과 새 앙상블 반반, 일요일은 세 예측 중 가장 작은 값.

팀원이 만든 SON5의 설명(son5.md)을 보고 다시 짠 코드임. 팀원의 원본 코드가 아니며,
새 모델의 하이퍼파라미터는 설명에 없어서 SON1(LightGBM)·SON2(CatBoost)와 같은 값을 씀.
그래서 실제 제출한 SON5 파일과 예측값이 다름. 결과는 SON5_reproduced_submission.csv로 저장함.

연습용 데이터는 쓰지 않음. 모델 학습과 검증 모두 대회 학습 데이터(월·화·수·토)로만 함.

실행:  python experiments/son5/son5.py   (4-fold 검증 표 출력 후 CSV 저장, 약 15분)
설명:  experiments/son5/son5.md
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import (N_JOBS, PEAK_HOURS, SUBMISSIONS, SUNDAY, TRAIN_DAYS, as_category, day_of_week,
                    load_contest, mae, make_lgbm, predict_catboost, predict_son1, write_submission)

STOP_CATEGORICAL = ['route_id', 'segment_id', 'from_stop', 'to_stop']


# ---------------------------------------------------------------- 피처
def base_time(frame):
    """노선·구간·시간·배차 정보 20개."""
    dow = day_of_week(frame)
    r = pd.DataFrame(index=frame.index)
    r['route_id'] = frame.route_id.astype(str)
    for col in ['route_type', 'direction', 'stop_seq', 'dist_m', 'from_lat', 'from_lon', 'to_lat',
                'to_lon', 'arrive_hour', 'interval_wd', 'interval_sat', 'interval_sun']:
        r[col] = frame[col]
    for col in ['first_time', 'last_time']:
        r[col] = frame[col] // 100 * 60 + frame[col] % 100
    r['is_weekend'] = (dow >= 5).astype(int)
    r['is_sunday'] = (dow == 6).astype(int)
    r['is_peak'] = frame.arrive_hour.isin(PEAK_HOURS).astype(int)
    r['interval'] = np.select([dow == 5, dow == 6], [frame.interval_sat, frame.interval_sun],
                              default=frame.interval_wd)
    return r


def safe_stops(frame):
    """base_time + 구간 모양(방위각, 직선거리, 우회율)과 구간·정류장 ID."""
    r = base_time(frame)
    lat1, lon1, lat2, lon2 = (np.radians(frame[c]) for c in ['from_lat', 'from_lon', 'to_lat', 'to_lon'])
    half = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    r['straight_m'] = 2 * 6371000 * np.arcsin(np.sqrt(half))
    r['bearing'] = np.degrees(np.arctan2(
        np.sin(lon2 - lon1) * np.cos(lat2),
        np.cos(lat1) * np.sin(lat2) - np.sin(lat1) * np.cos(lat2) * np.cos(lon2 - lon1))) % 360
    r['detour'] = frame.dist_m / r.straight_m.clip(lower=1)
    r['from_stop'] = frame.from_stop.astype(str)
    r['to_stop'] = frame.to_stop.astype(str)
    r['segment_id'] = frame.direction.astype(str) + '|' + r.from_stop + '|' + r.to_stop
    return r


def safe_stoptype(frame, network):
    """safe_stops + 정류장 성격. network는 노선 구조를 세는 데만 쓰는 행 전체(정답은 보지 않음)."""
    r = safe_stops(frame)
    stops = pd.concat([network[['route_id', 'from_stop']].set_axis(['route_id', 'stop'], axis=1),
                       network[['route_id', 'to_stop']].set_axis(['route_id', 'stop'], axis=1)])
    routes_per_stop = stops.drop_duplicates().groupby('stop').size()
    r['from_routes'] = frame.from_stop.map(routes_per_stop)        # 여러 노선이 서는 환승 거점인지
    r['to_routes'] = frame.to_stop.map(routes_per_stop)
    span = network.groupby(['route_id', 'direction']).stop_seq.agg(['min', 'max'])
    span = frame[['route_id', 'direction']].join(span, on=['route_id', 'direction'])
    r['is_first'] = (frame.stop_seq == span['min']).astype(int)    # 기점에서 출발하는 구간
    r['is_last'] = (frame.stop_seq == span['max']).astype(int)     # 종점으로 들어가는 구간
    r['relative_pos'] = (frame.stop_seq - span['min']) / (span['max'] - span['min']).clip(lower=1)
    return r


# ---------------------------------------------------------------- 새 모델 3개
def predict_new(learn, rows, network):
    """LightGBM(safe_stoptype), LightGBM(safe_stops), CatBoost(base_time)의 예측."""
    from catboost import CatBoostRegressor
    out = {}
    for name, x_learn, x_rows in [
            ('lgbm_stoptype', safe_stoptype(learn, network), safe_stoptype(rows, network)),
            ('lgbm_stops', safe_stops(learn), safe_stops(rows))]:
        x, z = as_category(x_learn, x_rows, columns=STOP_CATEGORICAL)
        out[name] = make_lgbm().fit(x, learn.tt_sec).predict(z)
    cat = CatBoostRegressor(loss_function='MAE', iterations=1400, depth=8, learning_rate=.1,
                            random_seed=0, thread_count=N_JOBS, verbose=False,
                            allow_writing_files=False, cat_features=['route_id'])
    out['cat_base'] = cat.fit(base_time(learn), learn.tt_sec).predict(base_time(rows))
    out['ensemble'] = np.mean([out['lgbm_stoptype'], out['lgbm_stops'], out['cat_base']], axis=0)
    return out


# ---------------------------------------------------------------- 검증
def validate(train, network):
    """대회 학습 4일을 하루씩 빼서 검증. 목·금 방식은 평일 fold, 일요일 방식은 토요일 fold로 봄."""
    scores = {}
    for date, day in TRAIN_DAYS.items():
        held, learn = train.loc[train.date.eq(date)], train.loc[train.date.ne(date)]
        son1 = predict_son1(learn, held)
        new = predict_new(learn, held, network)
        fold = {'SON1': son1, '새 LightGBM(safe_stoptype)': new['lgbm_stoptype'],
                '새 LightGBM(safe_stops)': new['lgbm_stops'], '새 CatBoost(base_time)': new['cat_base'],
                '새 앙상블': new['ensemble'], 'SON5 목·금: SON1 0.5 + 새 앙상블 0.5': (son1 + new['ensemble']) / 2}
        if day == '토':
            son2_cat = predict_catboost(learn, held)
            fold.update({'SON2 CatBoost': son2_cat,
                         'SON4 일요일 방식: min(SON1, SON2 CatBoost)': np.minimum(son1, son2_cat),
                         'SON5 일요일: min(SON1, SON2 CatBoost, 새 CatBoost)':
                             np.minimum(np.minimum(son1, son2_cat), new['cat_base'])})
        for name, prediction in fold.items():
            scores.setdefault(name, {})[day] = mae(held.tt_sec, prediction)
        print(f'  {day} fold 완료', flush=True)
    table = pd.DataFrame(scores).T
    table['평일 평균'] = table[['월', '화', '수']].mean(axis=1)
    print('\n[검증] 대회 4-fold 날짜 검증 MAE(초). 일요일 방식은 토요일 fold에서만 계산함')
    print(table[['월', '화', '수', '평일 평균', '토']].round(3).to_string())
    weekday = table.loc['SON5 목·금: SON1 0.5 + 새 앙상블 0.5', '평일 평균']
    for name in ['SON4 일요일 방식: min(SON1, SON2 CatBoost)',
                 'SON5 일요일: min(SON1, SON2 CatBoost, 새 CatBoost)']:
        print(f'  가중 점수(평일 2/3 + 토 1/3), 목·금 SON5 + {name}: '
              f'{weekday * 2 / 3 + table.loc[name, "토"] / 3:.3f}')


def stored(name, test):
    """이미 제출한 CSV의 값을 test 행 순서로 읽음."""
    values = pd.read_csv(SUBMISSIONS / f'{name}_submission.csv', dtype={'row_id': str})
    out = pd.Series(values.set_index('row_id').tt_sec.reindex(test.row_id).to_numpy(), index=test.index)
    assert out.notna().all()
    return out


def main():
    train, test = load_contest()
    network = pd.concat([train, test])          # 노선 구조(정류장을 지나는 노선 수, 기점·종점)만 셈
    validate(train, network)

    son1, son2 = stored('SON1', test), stored('SON2', test)     # 실제 제출값. SON2의 일요일 = CatBoost
    new = predict_new(train, test, network)
    sunday = test.date.eq(SUNDAY)
    prediction = (son1 + new['ensemble']) / 2
    three = np.c_[son1[sunday], son2[sunday], new['cat_base'][sunday.to_numpy()]]
    prediction[sunday] = three.min(axis=1)

    chosen = pd.Series(three.argmin(axis=1)).map({0: 'SON1', 1: 'SON2 CatBoost', 2: '새 CatBoost'})
    print('\n[적용 확인] 대회 일요일에서 선택된 예측의 비율')
    print(chosen.value_counts(normalize=True).round(3).to_string())
    print(f'목·금 반반 평균: {(~sunday).sum():,}행 / 일요일 셋 중 작은 값: {sunday.sum():,}행')
    for other in ['SON4', 'SON5']:
        if (SUBMISSIONS / f'{other}_submission.csv').is_file():
            diff = (prediction.round(1) - stored(other, test)).abs()
            print(f'{other} 제출값과의 평균 차이: 목·금 {diff[~sunday].mean():.2f}초, 일요일 {diff[sunday].mean():.2f}초')
    write_submission(test, prediction, 'SON5_reproduced', overwrite=True)


if __name__ == '__main__':
    main()

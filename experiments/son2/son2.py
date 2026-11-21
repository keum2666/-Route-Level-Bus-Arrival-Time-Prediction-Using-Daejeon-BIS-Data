"""SON2 — 목·금은 SON1, 일요일만 CatBoost 단독(피처 24개).

실행:  python experiments/son2/son2.py            (제출 파일 생성·기존 파일과 비교)
       python experiments/son2/son2.py --validate (검증 실험 전체, 약 10분 추가)
설명:  experiments/son2/son2.md, 원본 노트북은 notebooks/son2_validation.ipynb
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import (SEGMENT, SUNDAY, TRAIN_DAYS, as_category, base_features, day_of_week,
                    leave_one_day_out, load_contest, make_lgbm, make_xgb, predict_catboost,
                    predict_son1, write_submission)

# ---- 채택하지 않은 실험: 좌표·순번을 빼고 과거 통행시간 통계 11개를 넣은 LightGBM·XGBoost
HOUR = SEGMENT + ['arrive_hour']
DAYTYPE = SEGMENT + ['is_weekend']
DROP = ['from_lat', 'from_lon', 'to_lat', 'to_lon', 'dlat', 'dlon', 'stop_seq']


def past_features(reference, rows):
    """reference(정답 있는 다른 날짜)로 계산한 구간별 통행시간 통계를 rows에 붙임."""
    ref = reference.assign(is_weekend=day_of_week(reference).ge(5))
    keys = rows.assign(is_weekend=day_of_week(rows).ge(5))
    by_segment = ref.groupby(SEGMENT).tt_sec
    segment = by_segment.agg(seg_median='median', seg_mean='mean', seg_count='size')
    segment['seg_p25'] = by_segment.quantile(.25)
    segment['seg_p75'] = by_segment.quantile(.75)
    segment = keys[SEGMENT].join(segment, on=SEGMENT)
    fallback = keys.route_id.map(ref.groupby('route_id').tt_sec.median()).fillna(ref.tt_sec.median())
    segment['seg_count'] = segment.seg_count.fillna(0)
    segment = segment.fillna({c: fallback for c in segment.columns if c != 'seg_count'})

    out = segment[['seg_median', 'seg_mean', 'seg_count', 'seg_p25', 'seg_p75']].copy()
    for label, columns in [('hour', HOUR), ('daytype', DAYTYPE)]:
        stats = ref.groupby(columns).tt_sec.agg(['median', 'mean', 'size'])
        matched = keys[columns].join(stats, on=columns)
        count = matched['size'].fillna(0)
        weight = count / (count + 12)              # 표본이 적으면 구간 전체 통계 쪽으로 당김
        out[f'{label}_median'] = (matched['median'].fillna(out.seg_median) * weight
                                  + out.seg_median * (1 - weight))
        out[f'{label}_mean'] = (matched['mean'].fillna(out.seg_mean) * weight
                                + out.seg_mean * (1 - weight))
        out[f'{label}_count'] = count
    return out


def predict_history(learning, rows):
    # 학습 행의 통계는 그 행의 날짜를 뺀 나머지 날짜로 계산(자기 정답이 섞이지 않게)
    folds = [past_features(learning.loc[learning.date.ne(date)], part)
             for date, part in learning.groupby('date', sort=False)]
    hist_learn = pd.concat(folds).reindex(learning.index)
    hist_rows = past_features(learning, rows)
    x, z = as_category(base_features(learning), base_features(rows))
    x = x.drop(columns=DROP).join(hist_learn)
    z = z.drop(columns=DROP).join(hist_rows)
    return np.mean([m.fit(x, learning.tt_sec).predict(z) for m in (make_lgbm(), make_xgb())], axis=0)


def validate(train):
    table = pd.DataFrame({
        'SON1 앙상블': leave_one_day_out(train, predict_son1),
        '과거 통행시간 피처(미채택)': leave_one_day_out(train, predict_history),
        'CatBoost 단독': leave_one_day_out(train, predict_catboost),
    }).T
    son2 = table.loc['SON1 앙상블'].copy()
    son2['토'] = table.loc['CatBoost 단독', '토']
    son2['비교 점수'] = son2[['월', '화', '수']].mean() * 2 / 3 + son2['토'] / 3
    table.loc['SON2 (평일 SON1 / 주말 CatBoost)'] = son2
    print('하루씩 빼서 검증한 MAE(초). 비교 점수 = 평일 평균 2/3 + 토요일 1/3')
    print(table.round(4).to_string())


def main():
    train, test = load_contest()
    assert set(train.date) == set(TRAIN_DAYS)
    if '--validate' in sys.argv:
        validate(train)
    prediction = pd.Series(predict_son1(train, test), index=test.index).round(1)   # 목·금: SON1
    sunday = test.date.eq(SUNDAY)
    prediction[sunday] = predict_catboost(train, test.loc[sunday])                 # 일: CatBoost
    print(f'목·금 SON1: {(~sunday).sum():,}행 / 일요일 CatBoost: {sunday.sum():,}행')
    write_submission(test, prediction, 'SON2', overwrite='--overwrite' in sys.argv)


if __name__ == '__main__':
    main()

"""SON13 — 목·금은 새 앙상블, 일요일은 SON12 제출값을 그대로 씀.

목·금: 0.85 × (LightGBM min_child_samples=10 + XGBoost 1:1, SON1 피처 19개) + 0.15 × SON8 CatBoost.
       회차 구간(출발·도착 정류장 이름이 같은 구간)은 학습일의 구간·시간대 중앙값과 반반 섞음.
일요일: SON12 제출값(팀원 일요일 보정).

검증(목·금 변경은 두 검증에서 모두 좋아져야 채택):
  대회 수요일   대회 월·화·토로 학습 → 수요일 채점
  연습용 목·금  연습용 월·화·수·토로 학습 → 목·금 채점

실행:  python experiments/son13/son13.py   (검증 표 출력 후 submissions/SON13_submission.csv 저장, 약 40분)
설명:  experiments/son13/son13.md
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
for folder in ('', 'son5', 'son7', 'son8'):
    sys.path.insert(0, str(HERE / folder))
from common import (SUBMISSIONS, SUNDAY, as_category, base_features, load_contest, load_practice, mae,
                    make_lgbm, make_xgb, predict_son1, write_submission)
from son5 import predict_new
from son8 import RAW, train_predict

CAT_WEIGHT = 0.15
TURN_WEIGHT = 0.5
TURN_KEY = ['route_id', 'direction', 'from_stop', 'to_stop', 'arrive_hour']


def ensemble(train, rows):
    """SON1과 같은 LightGBM + XGBoost. LightGBM의 min_child_samples만 50 → 10."""
    x_learn, x_rows = as_category(base_features(train), base_features(rows))
    models = [make_lgbm(min_child_samples=10), make_xgb()]
    return np.mean([m.fit(x_learn, train.tt_sec).predict(x_rows) for m in models], axis=0)


def turnaround_median(train, rows):
    """회차 구간 행은 학습일 구간·시간대 중앙값(없으면 구간 중앙값), 그 외는 NaN."""
    turn = train.loc[train.from_name.eq(train.to_name)]
    hour = turn.groupby(TURN_KEY).tt_sec.median().rename('hour')
    seg = turn.groupby(TURN_KEY[:-1]).tt_sec.median().rename('seg')
    j = rows[TURN_KEY].join(hour, on=TURN_KEY).join(seg, on=TURN_KEY[:-1])
    return j.hour.fillna(j.seg).where(rows.from_name.eq(rows.to_name)).to_numpy()


def combine(train, rows, ens, cat):
    pred = (1 - CAT_WEIGHT) * ens + CAT_WEIGHT * cat
    med = turnaround_median(train, rows)
    has = ~np.isnan(med)
    pred[has] = (1 - TURN_WEIGHT) * pred[has] + TURN_WEIGHT * med[has]
    return pred


def predict_thu_fri(train, rows):
    rows = rows.reset_index(drop=True)
    cat = train_predict(train[RAW + ['tt_sec']], rows[RAW])
    return combine(train, rows, ensemble(train, rows), cat)


def validate():
    """SON9(SON1)·SON10(SON8식)의 목·금 방식과 SON13을 같은 행에서 비교."""
    c_train, _ = load_contest()
    p_train, p_test = load_practice()
    checks = {'대회 수요일': (c_train.loc[c_train.date.ne('2024-09-25')], c_train.loc[c_train.date.eq('2024-09-25')]),
              '연습용 목·금': (p_train, p_test.loc[p_test.date.ne(SUNDAY)])}
    table = {}
    for name, (train, held) in checks.items():
        print(f'{name} 학습 ...', flush=True)
        train, held = train.reset_index(drop=True), held.reset_index(drop=True)
        rows = held.drop(columns='tt_sec')
        son1 = predict_son1(train, rows)
        topology = pd.concat([train.drop(columns='tt_sec'), rows], ignore_index=True)
        son5 = (son1 + predict_new(train, rows, topology)['ensemble']) / 2
        cat = train_predict(train[RAW + ['tt_sec']], rows[RAW])
        ens = ensemble(train, rows)
        turn = rows.from_name.eq(rows.to_name).to_numpy()
        preds = {'SON9 목·금 (SON1)': son1,
                 'SON10·12 목·금 (SON8식)': .75 * son5 + .25 * cat,
                 'min_child_samples 10': ens,
                 '+ CatBoost 15%': (1 - CAT_WEIGHT) * ens + CAT_WEIGHT * cat,
                 'SON13 (+ 회차 구간 중앙값 50%)': combine(train, rows, ens, cat)}
        table[name] = {k: mae(held.tt_sec, v) for k, v in preds.items()}
        table[f'{name} 회차'] = {k: mae(held.tt_sec[turn], v[turn]) for k, v in preds.items()}
    print('\n[검증] 목·금 방식별 MAE(초)')
    print(pd.DataFrame(table).round(3).to_string())


def main():
    validate()
    train, test = load_contest()
    sunday_file = pd.read_csv(SUBMISSIONS / 'SON12_submission.csv', dtype={'row_id': str})
    prediction = test[['row_id']].merge(sunday_file, on='row_id', how='left').tt_sec.to_numpy(copy=True)
    weekday = test.date.ne(SUNDAY).to_numpy()
    prediction[weekday] = predict_thu_fri(train, test.loc[weekday])
    print(f'목·금 새 예측: {weekday.sum():,}행 / 일요일 SON12: {(~weekday).sum():,}행')
    write_submission(test, prediction, 'SON13')


if __name__ == '__main__':
    main()

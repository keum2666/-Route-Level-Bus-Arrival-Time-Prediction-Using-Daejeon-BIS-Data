"""SON14-1 — SON13(퍼블릭 24.421)에서 목·금 LightGBM + XGBoost에 운행 피처 12개만 더함. 일요일은 SON12 그대로.

목·금: 0.85 × (LightGBM mcs10 + XGBoost, SON1 피처 19개 + 운행 피처 12개) + 0.15 × SON8 CatBoost,
       회차 구간은 학습일 구간·시간대 중앙값과 반반 (SON13과 같은 섞기)
일요일: SON12 제출값 (SON13과 같음)

검증: 대회 수요일(월·화·토 학습) / 연습용 목·금(월·화·수·토 학습, 실제 제출과 같은 4일 조건)
실행: python experiments/son14/son14.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
for folder in (EXP, EXP / 'son5', EXP / 'son7', EXP / 'son8', EXP / 'son13', HERE):
    sys.path.insert(0, str(folder))
from common import SUBMISSIONS, SUNDAY, as_category, base_features, load_contest, load_practice, mae, \
    make_lgbm, make_xgb, write_submission
from son8 import RAW, train_predict
from son13 import combine, ensemble
from son14_features import trip_features


def ensemble_trip(train, rows):
    """SON13의 LightGBM + XGBoost와 같은 설정에 운행 피처 12개를 더함."""
    a, b = as_category(base_features(train).join(trip_features(train)),
                       base_features(rows).join(trip_features(rows)))
    models = [make_lgbm(min_child_samples=10), make_xgb()]
    return np.mean([m.fit(a, train.tt_sec).predict(b) for m in models], axis=0)


def predict_thu_fri(train, rows):
    rows = rows.reset_index(drop=True)
    cat = train_predict(train[RAW + ['tt_sec']], rows[RAW])
    return combine(train, rows, ensemble_trip(train, rows), cat)


def validate():
    c_train, _ = load_contest()
    p_train, p_test = load_practice()
    wed = c_train.date.eq('2024-09-25')
    checks = {'대회 수요일': (c_train[~wed], c_train[wed]),
              '연습용 목·금': (p_train, p_test[p_test.date.ne(SUNDAY)])}
    table = {}
    for name, (train, held) in checks.items():
        print(f'{name} 학습 ...', flush=True)
        train, held = train.reset_index(drop=True), held.reset_index(drop=True)
        rows = held.drop(columns='tt_sec')
        cat = train_predict(train[RAW + ['tt_sec']], rows[RAW])
        dow = pd.to_datetime(held.date).dt.day_of_week
        for label, ens in [('SON13', ensemble(train, rows)), ('SON14', ensemble_trip(train, rows))]:
            pred = combine(train, rows, ens, cat)
            row = {'전체': mae(held.tt_sec, pred)}
            for d, nm in [(2, '수'), (3, '목'), (4, '금')]:
                m = dow.eq(d).to_numpy()
                if m.any():
                    row[nm] = mae(held.tt_sec[m], pred[m])
            table[(name, label)] = row
    print('\n[검증] 목·금 MAE(초)')
    print(pd.DataFrame(table).T.round(3).to_string(), flush=True)


def main():
    validate()
    train, test = load_contest()
    sunday_file = pd.read_csv(SUBMISSIONS / 'SON12_submission.csv', dtype={'row_id': str})
    prediction = test[['row_id']].merge(sunday_file, on='row_id', how='left').tt_sec.to_numpy(copy=True)
    weekday = test.date.ne(SUNDAY).to_numpy()
    prediction[weekday] = predict_thu_fri(train, test.loc[weekday])
    print(f'목·금 새 예측: {weekday.sum():,}행 / 일요일 SON12: {(~weekday).sum():,}행')
    write_submission(test, prediction, 'SON14-1')


if __name__ == '__main__':
    main()

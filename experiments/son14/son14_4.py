"""SON14-4 — SON13(퍼블릭 24.421)에서 목·금 LightGBM + XGBoost에 frac_hour2 1개만 더함. 일요일은 SON12.

frac_hour2: 도착 '시' + 그 시간대 안에서 몇 분쯤인지(÷60). son14_minute2.py:
  시가 바뀐 지점부터 학습일 구간·시간대 통행시간 중앙값을 누적. 꽉 찬 1시간은 60분으로 정규화.
그리드 검증(LGB+XGB만, son14_grid7.py): 대회 평일 3-fold 23.422 → 23.165, 연습용 목·금 26.532 → 26.074
실행: python experiments/son14/son14_4.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
for folder in (EXP, EXP / 'son5', EXP / 'son7', EXP / 'son8', EXP / 'son13', HERE):
    sys.path.insert(0, str(folder))
from common import SUBMISSIONS, SUNDAY, as_category, base_features, load_contest, make_lgbm, make_xgb, \
    write_submission
from son8 import RAW, train_predict
from son13 import combine
from son14_minute2 import minute2_features


def feats(learn, f):
    return base_features(f).join(minute2_features(learn, f)[['frac_hour2']])


def ensemble_frac(train, rows):
    a, b = as_category(feats(train, train), feats(train, rows))
    models = [make_lgbm(min_child_samples=10), make_xgb()]
    return np.mean([m.fit(a, train.tt_sec).predict(b) for m in models], axis=0)


def main():
    train, test = load_contest()
    sunday_file = pd.read_csv(SUBMISSIONS / 'SON12_submission.csv', dtype={'row_id': str})
    prediction = test[['row_id']].merge(sunday_file, on='row_id', how='left').tt_sec.to_numpy(copy=True)
    weekday = test.date.ne(SUNDAY).to_numpy()
    rows = test.loc[weekday].reset_index(drop=True)
    cat = train_predict(train[RAW + ['tt_sec']], rows[RAW])
    prediction[weekday] = combine(train, rows, ensemble_frac(train, rows), cat)
    print(f'목·금 새 예측: {weekday.sum():,}행 / 일요일 SON12: {(~weekday).sum():,}행')
    write_submission(test, prediction, 'SON14-4')


if __name__ == '__main__':
    main()

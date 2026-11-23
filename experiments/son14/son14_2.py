"""SON14-2 — SON13(퍼블릭 24.421)에서 목·금 LightGBM + XGBoost에 '시간대 안 위치' 피처 3개만 더함. 일요일은 SON12.

피처 3개(정답 없이 그날 입력만으로 계산, son14_grid.py):
  th_cum_dist  같은 운행에서 이번 도착 '시'에 들어선 뒤 지금 구간 전까지 지난 거리
  th_rev_dist  이번 구간 뒤로 같은 시간대가 끝날 때까지 남은 거리
  th_kind      운행의 첫 시간대 / 꽉 찬 1시간 / 마지막 시간대 / 한 시간대로 끝난 운행
그리드 검증(LGB+XGB만): 대회 평일 3-fold 23.422 → 23.435, 대회 4-fold 25.317 → 25.257, 연습용 목·금 26.532 → 26.230
실행: python experiments/son14/son14_2.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
for folder in (EXP, EXP / 'son5', EXP / 'son7', EXP / 'son8', EXP / 'son13', HERE):
    sys.path.insert(0, str(folder))
from common import SUBMISSIONS, SUNDAY, as_category, load_contest, make_lgbm, make_xgb, write_submission
from son8 import RAW, train_predict
from son13 import combine
from son14_grid import FINE, feats

COLS = FINE + ['th_kind']


def ensemble_fine(train, rows):
    a, b = as_category(feats(train, COLS), feats(rows, COLS))
    models = [make_lgbm(min_child_samples=10), make_xgb()]
    return np.mean([m.fit(a, train.tt_sec).predict(b) for m in models], axis=0)


def main():
    train, test = load_contest()
    sunday_file = pd.read_csv(SUBMISSIONS / 'SON12_submission.csv', dtype={'row_id': str})
    prediction = test[['row_id']].merge(sunday_file, on='row_id', how='left').tt_sec.to_numpy(copy=True)
    weekday = test.date.ne(SUNDAY).to_numpy()
    rows = test.loc[weekday].reset_index(drop=True)
    cat = train_predict(train[RAW + ['tt_sec']], rows[RAW])
    prediction[weekday] = combine(train, rows, ensemble_fine(train, rows), cat)
    print(f'목·금 새 예측: {weekday.sum():,}행 / 일요일 SON12: {(~weekday).sum():,}행')
    write_submission(test, prediction, 'SON14-2')


if __name__ == '__main__':
    main()

"""SON18 — 목·금: SON16의 7개 + 같은 7개를 분 채우기(son16_minute3.py) 버전으로 바꾼 7개, 총 14개를 같은 비중으로 평균. 일요일은 SON15 그대로.

분 채우기: 한 시간대로 끝난 운행(시 경계 없음, 행 약 6%)의 분을 같은 차량 앞·뒤 운행으로 추정.
대회 평일 3-fold: SON16 23.073 → SON18 23.044, 연습용 목·금 25.987 → 25.922 (세 fold 모두 개선).
분 채우기 7개(이름 끝 3)는 아래 7개와 같고 frac_mid2/frac_hour2 대신 frac_mid3/frac_hour3를 씀.
  son15      SON15 그대로 (frac_mid2, LGB mcs 5, XGB 깊이 8)
  cross      + 시 경계를 넘는 구간 / 시간대 첫 행 표시
  plus_prac  연습용 데이터(월·화·수·토 + 목·금 정답, 일요일 제외)를 학습에 더함
  h2         frac_mid2 대신 frac_hour2
  cross_prac cross + plus_prac
  seed1      시드 1, 피처 샘플링 0.7
  distmin    + 거리로 추정한 frac_hour (SON14-3)
실행: python experiments/son18/son18.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (ROOT / 'experiments' / 'son12', ROOT / 'experiments' / 'son14', ROOT / 'experiments' / 'son15',
          ROOT / 'experiments' / 'son16',
          ROOT / 'experiments', HERE):
    sys.path.insert(0, str(p))
import son12  # noqa: E402
from common import load_contest, write_submission  # noqa: E402
from son15 import sunday  # noqa: E402
from son16_grid import CONFIGS  # noqa: E402

MEMBERS = ['son15', 'cross', 'plus_prac', 'h2', 'cross_prac', 'seed1', 'distmin',
           'fill3', 'cross3', 'plus_prac3', 'h3', 'cross_prac3', 'seed13', 'distmin3']


def thu_fri(train, rows):
    preds = []
    for name in MEMBERS:
        preds.append(np.asarray(CONFIGS[name](train, rows)))
        print(name, 'done', flush=True)
    return np.mean(preds, axis=0)


def main():
    _, _, train, test, sample, prior = son12.read_inputs(ROOT / 'data' / 'practice', ROOT / 'data' / 'final',
                                                          ROOT / 'submissions')
    pred = pd.Series(np.nan, index=test.index)
    sun_pred, sun = sunday(train, test, prior)
    pred.loc[sun] = sun_pred
    weekday = ~sun
    pred.loc[weekday] = thu_fri(train, test.loc[weekday])
    assert pred.notna().all()
    print(f'목·금 {weekday.sum():,}행 / 일요일 {sun.sum():,}행')
    contest_train, contest_test = load_contest()
    order = contest_test.row_id.map(dict(zip(test.row_id, pred.to_numpy())))
    write_submission(contest_test, order.to_numpy(), 'SON18')


if __name__ == '__main__':
    main()

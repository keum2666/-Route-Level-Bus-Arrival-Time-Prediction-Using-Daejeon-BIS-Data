"""SON4 — 연습용 데이터를 학습에 쓰지 않는 일요일 예측. 목·금은 SON1 그대로.

연습용에서 얻은 것은 "토요일로 배운 모델은 일요일을 길게 예측한다"는 사실 하나임.
그래서 일요일은 대회 데이터로만 학습한 두 예측(SON1 앙상블, SON2 CatBoost) 중 작은 값을 씀.
연습용 데이터는 이 방법이 일요일에 맞는지 채점하는 데만 쓰고, 대회 예측 모델의 학습에는 넣지 않음.

실행:  python experiments/son4/son4.py   (검증 표 출력 후 submissions/SON4_submission.csv 저장, 약 5분)
설명:  experiments/son4/son4.md
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import (SUBMISSIONS, SUNDAY, TEST_DAYS, load_contest, load_practice, mae,
                    predict_catboost, predict_son1, write_submission)


def sunday_rule(son1, catboost):
    """일요일 예측 = 두 예측 중 작은 값."""
    return np.minimum(son1, catboost)


def validate_on_practice():
    """연습용 노선에서 같은 방법을 채점. 모델은 연습용 학습일(월·화·수·토)로만 학습함."""
    train, test = load_practice()
    son1 = pd.Series(predict_son1(train, test), index=test.index)
    sun = test.loc[test.date.eq(SUNDAY)]
    catboost = pd.Series(predict_catboost(train, sun), index=sun.index)
    candidates = {'SON1 방식(LGBM+XGB)': son1[sun.index], 'SON2 방식(CatBoost)': catboost,
                  'SON4(둘 중 작은 값)': sunday_rule(son1[sun.index], catboost)}
    routes = sorted(sun.route_nm.unique())
    table = pd.DataFrame({name: {**{f'{r}번': mae(sun.tt_sec[sun.route_nm.eq(r)], p[sun.route_nm.eq(r)])
                                    for r in routes}, '일요일 전체': mae(sun.tt_sec, p)}
                          for name, p in candidates.items()}).T
    print('[검증 1] 연습용 일요일 MAE(초)')
    print(table.round(3).to_string())

    full = {}
    for name, sunday_pred in candidates.items():
        pred = son1.copy()
        pred[sun.index] = sunday_pred
        full[name] = {**{TEST_DAYS[d]: mae(test.tt_sec[test.date.eq(d)], pred[test.date.eq(d)])
                         for d in TEST_DAYS}, '목·금·일 전체': mae(test.tt_sec, pred)}
    print('\n[검증 2] 연습용 목·금·일 전체 MAE(초)')
    print(pd.DataFrame(full).T.round(3).to_string())


def stored(name, test):
    """이미 제출한 CSV의 값을 test 행 순서로 읽음. 파일이 없으면 None."""
    path = SUBMISSIONS / f'{name}_submission.csv'
    if not path.is_file():
        return None
    values = pd.read_csv(path, dtype={'row_id': str}).set_index('row_id').tt_sec
    out = pd.Series(values.reindex(test.row_id).to_numpy(), index=test.index)
    assert out.notna().all()
    return out


def main():
    validate_on_practice()

    train, test = load_contest()
    sunday = test.date.eq(SUNDAY)
    # 실제로 제출했던 SON1(전체), SON2(일요일 = CatBoost) 파일의 값을 씀. 없으면 대회 학습 데이터로 다시 계산
    son1, son2 = stored('SON1', test), stored('SON2', test)
    if son1 is None:
        son1 = pd.Series(predict_son1(train, test), index=test.index).round(1)
    catboost = son2[sunday] if son2 is not None else \
        pd.Series(predict_catboost(train, test.loc[sunday]), index=test.index[sunday])

    prediction = son1.copy()
    prediction[sunday] = sunday_rule(son1[sunday], catboost)

    check = pd.DataFrame({
        '토요일 실제 평균': train.loc[train.date.eq('2024-09-28')].groupby('route_nm').tt_sec.mean(),
        '일요일 SON1 평균': son1[sunday].groupby(test.route_nm[sunday]).mean(),
        '일요일 CatBoost 평균': catboost.groupby(test.route_nm[sunday]).mean(),
        '일요일 SON4 평균': prediction[sunday].groupby(test.route_nm[sunday]).mean(),
        'CatBoost를 고른 비율': (catboost < son1[sunday]).groupby(test.route_nm[sunday]).mean(),
    })
    print('\n[적용 확인] 대회 노선 일요일(초)')
    print(check.round(3).to_string())
    print(f'목·금 SON1 유지: {(~sunday).sum():,}행 / 일요일 둘 중 작은 값: {sunday.sum():,}행')
    write_submission(test, prediction, 'SON4', overwrite=True)


if __name__ == '__main__':
    main()

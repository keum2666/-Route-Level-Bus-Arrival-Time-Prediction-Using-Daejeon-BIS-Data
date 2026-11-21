"""SON4를 정하기까지 비교한 일요일 예측 방법(채택하지 않은 것 포함).

모든 모델은 연습용 학습일(월·화·수·토)로만 학습하고, 연습용 일요일 정답은 채점에만 씀.
같은 방법을 대회 데이터에 쓰면 대회 학습 데이터만으로 학습할 수 있는 방법만 비교함.

실행:  python experiments/son4/son4_experiments.py   (약 10분)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import (N_JOBS, PEAK_HOURS, SUNDAY, as_category, base_features, catboost_features,
                    day_of_week, load_practice, make_lgbm, make_xgb)


def main():
    from catboost import CatBoostRegressor
    train, test = load_practice()
    sun = test.loc[test.date.eq(SUNDAY)]

    def lgbm_xgb(learn, lgbm=None, xgb=None, weight=None):
        x, z = as_category(base_features(learn), base_features(sun))
        w = None if weight is None else weight(learn)
        return (make_lgbm(**(lgbm or {})).fit(x, learn.tt_sec, sample_weight=w).predict(z),
                make_xgb(**(xgb or {})).fit(x, learn.tt_sec, sample_weight=w).predict(z))

    def catboost(learn, loss='MAE'):
        model = CatBoostRegressor(loss_function=loss, iterations=1400, depth=8, learning_rate=.1,
                                  random_seed=0, thread_count=N_JOBS, verbose=False,
                                  allow_writing_files=False,
                                  cat_features=['route_id', 'segment_id', 'vehicle_id'])
        return model.fit(catboost_features(learn), learn.tt_sec).predict(catboost_features(sun))

    table = {}

    def score(name, prediction):
        error = (sun.tt_sec - prediction).abs()
        table[name] = {**error.groupby(sun.route_nm).mean().to_dict(), '전체': error.mean()}
        print(f'  {name}: {error.mean():.3f}', flush=True)

    lg, xg = lgbm_xgb(train)
    son1, cat = (lg + xg) / 2, catboost(train)
    score('SON1 방식', son1)
    score('SON2 방식(CatBoost)', cat)
    score('둘 중 작은 값 (채택)', np.minimum(son1, cat))

    three = np.sort(np.c_[lg, xg, cat], axis=1)
    score('LGBM·XGB·CatBoost 중 최솟값', three[:, 0])
    score('셋 중 아래 둘 평균', three[:, :2].mean(axis=1))

    for alpha in (.45, .40):      # 중앙값보다 낮은 분위를 목표로 학습
        ql, qx = lgbm_xgb(train, dict(objective='quantile', alpha=alpha),
                          dict(objective='reg:quantileerror', quantile_alpha=alpha))
        q1, qc = (ql + qx) / 2, catboost(train, f'Quantile:alpha={alpha}')
        score(f'분위 {alpha} LGBM+XGB', q1)
        score(f'분위 {alpha} CatBoost', qc)
        score(f'분위 {alpha} 둘 중 작은 값', np.minimum(q1, qc))

    dow = day_of_week(train)      # 토요일 + 평일 비첨두 시간대만으로 학습
    offpeak = train.loc[(dow == 5) | ~train.arrive_hour.isin(PEAK_HOURS)]
    ol, ox = lgbm_xgb(offpeak)
    o1, oc = (ol + ox) / 2, catboost(offpeak)
    score('토 + 평일 비첨두 LGBM+XGB', o1)
    score('토 + 평일 비첨두 CatBoost', oc)
    score('토 + 평일 비첨두 둘 중 작은 값', np.minimum(o1, oc))

    sl, sx = lgbm_xgb(train, weight=lambda f: np.where(day_of_week(f) == 5, 3., 1.))
    score('토요일 가중치 3배 LGBM+XGB', (sl + sx) / 2)

    print('\n연습용 일요일 MAE(초), 노선별')
    print(pd.DataFrame(table).T.round(2).to_string())


if __name__ == '__main__':
    main()

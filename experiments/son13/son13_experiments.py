"""SON13을 정하기 전에 해 본 목·금 실험. 채택한 것 외에는 모두 버렸음(son13.md 참고).

두 검증(대회 수요일, 연습용 목·금)에서 같은 행으로 비교함.
1. history     LightGBM·XGBoost에 SON8 구간·시간대 통계 + 노선 위치 피처 15개 추가(+ log1p 목표)
2. cyclic      시간 sin·cos 인코딩 (웹서치: 순환 피처)
3. turnaround  회차 구간 전용 LightGBM vs 구간·시간대 중앙값 (웹서치: 정차·대기 시간 분리)
4. forests     RandomForest·ExtraTrees 혼합 (웹서치: 앙상블 다양화)
5. lgbm        학습률, 토요일 가중치, num_leaves, min_child_samples

실행:  python experiments/son13/son13_experiments.py   (약 40분)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor

HERE = Path(__file__).resolve().parents[1]
for folder in ('', 'son7', 'son8', 'son13'):
    sys.path.insert(0, str(HERE / folder))
from common import (CATEGORICAL, SUNDAY, as_category, base_features, load_contest, load_practice, mae,
                    make_lgbm, make_xgb)
import son8
from son13 import turnaround_median


def history_inputs(fit, rows, cyclic=False):
    a, b = son8.inputs(fit, rows)
    extra = son8.HIST + son8.GEO
    xa = pd.concat([base_features(fit), a[extra]], axis=1)
    xb = pd.concat([base_features(rows), b[extra]], axis=1)
    if cyclic:
        for x in (xa, xb):
            x['hour_sin'] = np.sin(2 * np.pi * x.arrive_hour / 24)
            x['hour_cos'] = np.cos(2 * np.pi * x.arrive_hour / 24)
    return as_category(xa, xb)


def run(fit, held):
    fit, held = fit.reset_index(drop=True), held.reset_index(drop=True)
    y, actual = fit.tt_sec, held.tt_sec.to_numpy()
    xa, xb = as_category(base_features(fit), base_features(held))
    lgb, xgb = make_lgbm().fit(xa, y).predict(xb), make_xgb().fit(xa, y).predict(xb)
    son1 = (lgb + xgb) / 2
    out = {'SON1': mae(actual, son1)}

    ha, hb = history_inputs(fit, held)
    out['1 LightGBM + 통계 피처'] = mae(actual, make_lgbm().fit(ha, y).predict(hb))
    out['1 XGBoost + 통계 피처'] = mae(actual, make_xgb().fit(ha, y).predict(hb))
    out['1 LightGBM + 통계 피처, log1p'] = mae(actual, np.expm1(make_lgbm().fit(ha, np.log1p(y)).predict(hb)))
    ca, cb = history_inputs(fit, held, cyclic=True)
    out['2 위 LightGBM + sin·cos'] = mae(actual, make_lgbm().fit(ca, y).predict(cb))

    turn_f = fit.from_name.eq(fit.to_name).to_numpy()
    turn = held.from_name.eq(held.to_name).to_numpy()
    model = make_lgbm(300, num_leaves=15, min_child_samples=20).fit(xa[turn_f], y[turn_f])
    out['3 회차 구간 SON1'] = mae(actual[turn], son1[turn])
    out['3 회차 구간 전용 LightGBM'] = mae(actual[turn], model.predict(xb[turn]))
    out['3 회차 구간 중앙값'] = mae(actual[turn], turnaround_median(fit, held)[turn])

    na, nb = xa.copy(), xb.copy()
    for c in CATEGORICAL:
        na[c], nb[c] = na[c].cat.codes, nb[c].cat.codes
    for name, forest in [('RandomForest', RandomForestRegressor), ('ExtraTrees', ExtraTreesRegressor)]:
        p = forest(300, min_samples_leaf=5, max_features=.6, n_jobs=-1, random_state=0).fit(na, y).predict(nb)
        out[f'4 SON1 90% + {name} 10%'] = mae(actual, .9 * son1 + .1 * p)

    out['5 LightGBM 단독 (기본)'] = mae(actual, lgb)
    out['5 학습률 0.03, 2,400트리'] = mae(actual, make_lgbm(2400, learning_rate=.03).fit(xa, y).predict(xb))
    weight = np.where(fit.date.eq('2024-09-28'), .5, 1.)
    out['5 토요일 가중치 0.5'] = mae(actual, make_lgbm().fit(xa, y, sample_weight=weight).predict(xb))
    for leaves in (63, 255):
        out[f'5 num_leaves {leaves}'] = mae(actual, make_lgbm(num_leaves=leaves).fit(xa, y).predict(xb))
    for m in (5, 10, 20, 30):
        p = make_lgbm(min_child_samples=m).fit(xa, y).predict(xb)
        out[f'5 min_child_samples {m} 단독'] = mae(actual, p)
        out[f'5 min_child_samples {m} + XGBoost'] = mae(actual, (p + xgb) / 2)
    return out


def main():
    c_train, _ = load_contest()
    p_train, p_test = load_practice()
    table = {}
    for name, fit, held in [('대회 수요일', c_train.loc[c_train.date.ne('2024-09-25')], c_train.loc[c_train.date.eq('2024-09-25')]),
                            ('연습용 목·금', p_train, p_test.loc[p_test.date.ne(SUNDAY)])]:
        print(f'{name} ...', flush=True)
        table[name] = run(fit, held)
    print('\n[버린 실험] 목·금 MAE(초). 3번은 회차 구간 행만')
    print(pd.DataFrame(table).round(3).to_string())


if __name__ == '__main__':
    main()

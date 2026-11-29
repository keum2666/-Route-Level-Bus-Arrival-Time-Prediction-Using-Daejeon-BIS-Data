"""SON34 후보 1단계: 그날 혼잡 정보를 메타가 아니라 1단계 모델에 바로 넣기.
1단계 기본 gbm(LightGBM + XGBoost, SON1 피처 + frac_mid2)에 son29 혼잡 지수(jam_*)와 차량 하루 비율(jam_vd)을 더함.
혼잡 지수의 '예상 초'는 학습일 구간·시간대 중앙값(expected_seconds), 정답은 안 씀.
실행: python experiments/son34/son34_stage1.py [base jam]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
E = HERE.parent
sys.path[:0] = [str(E / 'son15'), str(E / 'son14'), str(E / 'son29'), str(E / 'son22'), str(E / 'son19'), str(E)]
from son15_grid import folds, gbm, score  # noqa: E402
from son14_minute2 import expected_seconds  # noqa: E402
from son29_dayjam import dayjam  # noqa: E402

OUT = HERE / 'preds'


def jam1(learn, f):
    e = expected_seconds(learn, f).to_numpy()
    r = dayjam(f, e)
    d = f.reset_index(drop=True)
    vd = d.vehicle_id.astype(str) + '|' + d.date.astype(str) + '|' + d.route_id.astype(str)
    lr = r.jam_self + r.jam_rdh
    r['jam_vd'] = lr.groupby(vd).transform('mean')
    r['jam_vd_n'] = lr.groupby(vd).transform('count')
    r.index = f.index
    return r


def jam_loo(learn, f):
    """학습 행은 자기 날짜를 뺀 학습일로 예상 초를 만들어 정답이 섞이지 않게 함(검증 행은 학습일 전체)."""
    if f is not learn:
        return jam1(learn, f)
    parts = [jam1(learn[learn.date.ne(d)], learn[learn.date.eq(d)]) for d in learn.date.unique()]
    return pd.concat(parts).reindex(f.index)


CONFIGS = {
    'base': lambda l, r: gbm(l, r),
    'jam': lambda l, r: gbm(l, r, extra=(lambda f: jam1(l, f),)),   # 학습 쪽 누수 있음(23.716로 나빠짐)
    'jamloo': lambda l, r: gbm(l, r, extra=(lambda f: jam_loo(l, f),)),
}

if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    vals = folds()
    for name in sys.argv[1:] or CONFIGS:
        preds = {}
        for k, (l, r) in vals.items():
            preds[k] = CONFIGS[name](l, r)
            np.save(OUT / f'{name}_{k}.npy', preds[k])
            print(name, k, round(float(np.abs(preds[k] - r.tt_sec.to_numpy()).mean()), 3), flush=True)
        print(name, score(preds, vals), flush=True)

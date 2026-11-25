"""SON18 목·금 1단계 추가 후보. SON17에서 차량 ID 모델(veh)이 혼자는 나빠도 메타에 가장 도움(−0.035)이 돼
차량 쪽과 정답 형태를 바꾼 모델을 더 찾음. fold 예측은 preds/{이름}_{fold}.npy.
  pace       정답을 '1m당 초'(tt_sec ÷ 거리)로 학습하고 거리를 곱해 되돌림
  vehdir     + 차량 ID, 차량×방향 범주
  noseg_veh  구간 ID 없이 + 차량 ID
  veh_seed   veh를 시드 1·피처 샘플링 0.7로
  rdir       노선×방향마다 따로 학습
  et_veh     ExtraTrees(로그 정답) + 차량 ID 정수 코드
실행: python experiments/son18/son18_grid.py [이름 ...]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / 'son14'), str(HERE.parent / 'son15'), str(HERE.parent / 'son17'),
                str(HERE)]
from common import as_category, make_lgbm, make_xgb  # noqa: E402
from son15_grid import SEED, folds, gbm, score  # noqa: E402
from son17_grid import feats, fit2  # noqa: E402

OUT = HERE / 'preds'
VCOLS = ['route_id', 'segment_id', 'vehicle_id']


def vid(f):
    return f.vehicle_id.fillna('__missing__').astype(str)


def pace(learn, rows):
    dl, dr = learn.dist_m.clip(lower=30), rows.dist_m.clip(lower=30).to_numpy()
    a, b = as_category(feats(learn, learn), feats(learn, rows))
    return fit2(a, b, learn.tt_sec / dl) * dr


def vehdir(learn, rows):
    x = lambda f: feats(learn, f).assign(vehicle_id=vid(f), veh_dir=vid(f) + '|' + f.direction.astype(str))
    a, b = as_category(x(learn), x(rows), columns=VCOLS + ['veh_dir'])
    return fit2(a, b, learn.tt_sec)


def noseg_veh(learn, rows):
    x = lambda f: feats(learn, f).drop(columns='segment_id').assign(vehicle_id=vid(f))
    a, b = as_category(x(learn), x(rows), columns=VCOLS)
    return fit2(a, b, learn.tt_sec)


def veh_seed(learn, rows):
    x = lambda f: feats(learn, f).assign(vehicle_id=vid(f))
    a, b = as_category(x(learn), x(rows), columns=VCOLS)
    return fit2(a, b, learn.tt_sec, lgb_kw=SEED, xgb_kw=SEED)


def rdir(learn, rows):
    out = pd.Series(np.nan, index=rows.index)
    for (rid, d), r in rows.groupby(['route_id', 'direction']):
        out[r.index] = gbm(learn[learn.route_id.eq(rid) & learn.direction.eq(d)], r)
    return out.to_numpy()


def et_veh(learn, rows):
    from sklearn.ensemble import ExtraTreesRegressor

    def x(f):
        r = feats(learn, f).assign(vehicle_id=vid(f))
        r['frac_mid2'] = r.frac_mid2.fillna(f.arrive_hour + .5)
        return r
    a, b = as_category(x(learn), x(rows), columns=VCOLS)
    for c in VCOLS:
        a[c], b[c] = a[c].cat.codes, b[c].cat.codes
    m = ExtraTreesRegressor(n_estimators=300, min_samples_leaf=3, max_features=.5, n_jobs=16, random_state=0)
    return np.expm1(m.fit(a, np.log1p(learn.tt_sec)).predict(b))


NEW = {'pace': pace, 'vehdir': vehdir, 'noseg_veh': noseg_veh, 'veh_seed': veh_seed, 'rdir': rdir, 'et_veh': et_veh}

if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    vals = folds()
    for name in sys.argv[1:] or NEW:
        preds = {}
        for k, (l, r) in vals.items():
            preds[k] = NEW[name](l, r)
            np.save(OUT / f'{name}_{k}.npy', preds[k])
        print(name, score(preds, vals), flush=True)

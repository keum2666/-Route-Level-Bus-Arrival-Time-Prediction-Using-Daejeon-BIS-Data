"""SON17 목·금 1단계 추가 후보. SON16의 38개와 성격이 다른 모델을 찾아 메타 모델 입력을 늘림.
fold 예측은 preds/{이름}_{fold}.npy (fold: mon·tue·wed·prac, son15_grid와 같음).
  noseg   segment_id 없이(좌표·거리·순번만으로 구간을 구분)
  veh     + vehicle_id 범주(LGB+XGB에는 처음)
  nbr     + 같은 운행 앞·뒤 구간의 구간·20분 칸 중앙값(학습 행은 그 날짜 빼고)
  shallow 얕은 나무 많이(LGB 잎 15·3000트리, XGB 깊이 4·3000트리)
  lgb_et  LightGBM extra_trees(분기점을 무작위로)
  route   노선마다 따로 학습
  xdom    다른 데이터로만 학습(대회 fold는 연습용으로, 연습 fold는 대회로) — 구간을 모르는 모델
실행: python experiments/son17/son17_grid.py [이름 ...]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / 'son14'), str(HERE.parent / 'son15'), str(HERE)]
from common import as_category, base_features, load_contest, make_lgbm, make_xgb  # noqa: E402
from son14_features import add_trips  # noqa: E402
from son14_minute2 import minute2_features  # noqa: E402
from son15_grid import folds, gbm, practice_all, score, single, te_feature  # noqa: E402

OUT = HERE / 'preds'


def fit2(a, b, y, lgb_kw=None, xgb_kw=None):
    lgb_kw = {'min_child_samples': 5, **(lgb_kw or {})}
    xgb_kw = {'max_depth': 8, **(xgb_kw or {})}
    return np.mean([make_lgbm(**lgb_kw).fit(a, y).predict(b), make_xgb(**xgb_kw).fit(a, y).predict(b)], axis=0)


def feats(learn, f):
    return base_features(f).join(minute2_features(learn, f)[['frac_mid2']])


def noseg(learn, rows):
    x = lambda f: feats(learn, f).drop(columns='segment_id')
    a, b = as_category(x(learn), x(rows))
    return fit2(a, b, learn.tt_sec)


def veh(learn, rows):
    x = lambda f: feats(learn, f).assign(vehicle_id=f.vehicle_id.fillna('__missing__').astype(str))
    a, b = as_category(x(learn), x(rows), columns=['route_id', 'segment_id', 'vehicle_id'])
    return fit2(a, b, learn.tt_sec)


def veh3(learn, rows):
    """veh와 같고 분 추정만 frac_mid3(한 시간대 운행까지 채움)."""
    from son15_minute3 import minute3_features
    x = lambda f: (base_features(f).join(minute3_features(learn, f)[['frac_mid3']])
                   .assign(vehicle_id=f.vehicle_id.fillna('__missing__').astype(str)))
    a, b = as_category(x(learn), x(rows), columns=['route_id', 'segment_id', 'vehicle_id'])
    return fit2(a, b, learn.tt_sec)


SEGH = ['route_id', 'direction', 'from_stop', 'to_stop', 'arrive_hour']


def veh_ratio_table(src):
    """차량별 '구간·시 중앙값 대비 배율'의 중앙값과 행 수(src 정답으로)."""
    med = src.groupby(SEGH).tt_sec.transform('median')
    r = (src.tt_sec / med.clip(lower=1)).groupby(src.vehicle_id).agg(['median', 'size'])
    return r.rename(columns={'median': 'veh_ratio', 'size': 'veh_n'})


def veh_feature(learn):
    def fn(f):
        if f is learn:   # 학습 행은 그 날짜를 뺀 날들로
            out = pd.DataFrame(index=f.index, columns=['veh_ratio', 'veh_n'], dtype=float)
            for d in f.date.unique():
                m = f.date.eq(d)
                out.loc[m] = f.loc[m, ['vehicle_id']].join(veh_ratio_table(f[~m]), on='vehicle_id')[
                    ['veh_ratio', 'veh_n']].to_numpy()
            return out.astype(float)
        return f[['vehicle_id']].join(veh_ratio_table(learn), on='vehicle_id')[['veh_ratio', 'veh_n']]
    return fn


def vehte(learn, rows):
    """차량 번호 대신 '이 차량이 다른 날 평소보다 몇 배 걸렸나'를 숫자로."""
    fn = veh_feature(learn)
    x = lambda f: feats(learn, f).join(fn(f))
    a, b = as_category(x(learn), x(rows))
    return fit2(a, b, learn.tt_sec)


def veh_lgb(learn, rows):
    """vehicle_id 범주 LightGBM만, 범주 과적합을 줄이게 mcs 50·cat_smooth 크게."""
    x = lambda f: feats(learn, f).assign(vehicle_id=f.vehicle_id.fillna('__missing__').astype(str))
    a, b = as_category(x(learn), x(rows), columns=['route_id', 'segment_id', 'vehicle_id'])
    return make_lgbm(min_child_samples=50, cat_smooth=50, cat_l2=50).fit(a, learn.tt_sec).predict(b)


def nbr(learn, rows):
    te = te_feature(learn, 20)

    def x(f):
        t = te(f).te20
        d = add_trips(f.assign(_te=t))
        same_prev = d.trip.eq(d.trip.shift()); same_next = d.trip.eq(d.trip.shift(-1))
        r = pd.DataFrame(index=d.index)
        r['te_self'] = d._te
        r['te_prev'] = d._te.shift().where(same_prev)
        r['te_next'] = d._te.shift(-1).where(same_next)
        return feats(learn, f).join(r.reindex(f.index))
    a, b = as_category(x(learn), x(rows))
    return fit2(a, b, learn.tt_sec)


SHALLOW_LGB = dict(num_leaves=15, n_estimators=3000, learning_rate=.05)
SHALLOW_XGB = dict(max_depth=4, n_estimators=3000, learning_rate=.05)


def route(learn, rows):
    out = pd.Series(np.nan, index=rows.index)
    for rid in rows.route_id.unique():
        m = rows.route_id.eq(rid)
        out[m] = gbm(learn[learn.route_id.eq(rid)], rows[m])
    return out.to_numpy()


def xdom(learn, rows):
    if learn.route_id.isin(practice_all().route_id).any():   # 연습 fold → 대회 학습 데이터로
        other, _ = load_contest()
    else:
        other = practice_all()
    return gbm(other.reset_index(drop=True), rows)


NEW = {
    'noseg': noseg,
    'veh': veh,
    'veh3': veh3,
    'vehte': vehte,
    'veh_lgb': veh_lgb,
    'nbr': nbr,
    'shallow': lambda l, r: gbm(l, r, lgb_kw=SHALLOW_LGB, xgb_kw=SHALLOW_XGB),
    'lgb_et': lambda l, r: single(l, r, make_lgbm(min_child_samples=5, extra_trees=True, n_estimators=2000)),
    'route': route,
    'xdom': xdom,
}

if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    vals = folds()
    for name in sys.argv[1:] or NEW:
        preds = {}
        for k, (l, r) in vals.items():
            preds[k] = NEW[name](l, r)
            np.save(OUT / f'{name}_{k}.npy', preds[k])
        print(name, score(preds, vals), flush=True)

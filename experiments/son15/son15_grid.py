"""1단계 모델 모음. 이름 → (학습 데이터, 예측 행) → 예측. 날짜 fold 예측을 preds/{이름}_{fold}.npy로 저장.
fold: mon·tue·wed = 대회 월·화·수 하루씩 빼고 학습(대회 평일 3-fold), prac = 연습용으로 학습해 연습 목·금 평가.
실행: python experiments/son15/son15_grid.py [이름 ...]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / 'son14'), str(HERE)]
from common import SUNDAY, as_category, base_features, catboost_features, load_contest, load_practice, mae, \
    make_catboost, make_lgbm, make_xgb  # noqa: E402
from son14_features import add_trips  # noqa: E402
from son14_minute2 import minute2_features  # noqa: E402

OUT = HERE / 'preds'


def boundary(f):
    d = add_trips(f)
    same_next = d.trip.eq(d.trip.shift(-1)); same_prev = d.trip.eq(d.trip.shift())
    r = pd.DataFrame(index=d.index)
    r['cross_next'] = np.where(same_next, (d.arrive_hour.shift(-1) > d.arrive_hour).astype(float), np.nan)
    r['first_in_hour'] = np.where(same_prev, (d.arrive_hour.shift() < d.arrive_hour).astype(float), np.nan)
    return r.reindex(f.index)


def gbm(learn, rows, extra=(), cols=('frac_mid2',), lgb_kw=None, xgb_kw=None):
    lgb_kw = {'min_child_samples': 5, **(lgb_kw or {})}
    xgb_kw = {'max_depth': 8, **(xgb_kw or {})}

    def x(f):
        if any(c.endswith('5') for c in cols):   # son15_minute5: 운행 사이 시간을 학습해 채운 분
            from son15_minute5 import minute5_features
            r = base_features(f).join(minute5_features(learn, f)[list(cols)])
        elif any(c.endswith('3') for c in cols):   # son15_minute3: 한 시간대 운행까지 채운 분
            from son15_minute3 import minute3_features
            r = base_features(f).join(minute3_features(learn, f)[list(cols)])
        else:
            r = base_features(f).join(minute2_features(learn, f)[list(cols)])
        for fn in extra:
            r = r.join(fn(f))
        return r
    a, b = as_category(x(learn), x(rows))
    return np.mean([make_lgbm(**lgb_kw).fit(a, learn.tt_sec).predict(b),
                    make_xgb(**xgb_kw).fit(a, learn.tt_sec).predict(b)], axis=0)


def dist_minute(f):
    from son14_minute import minute_features
    return minute_features(f)[['frac_hour']]


def cat_frac(learn, rows):
    x = lambda f: catboost_features(f).join(minute2_features(learn, f)[['frac_mid2']])
    return make_catboost().fit(x(learn), learn.tt_sec).predict(x(rows))


_PRAC = None


def practice_all():
    global _PRAC
    if _PRAC is None:
        pt, ps = load_practice()
        _PRAC = pd.concat([pt, ps[ps.date.ne(SUNDAY)]], ignore_index=True)
        _PRAC['row_id'] = 'P' + _PRAC.row_id.astype(str)
    return _PRAC


def plus_prac(learn, rows, **kw):
    """연습용 데이터(목·금 정답 포함, 일요일 제외)를 학습에 더함. 대회 fold에서만 의미 있음."""
    if learn.route_id.isin(practice_all().route_id).any():
        return gbm(learn, rows, **kw)
    big = pd.concat([learn, practice_all()], ignore_index=True)
    return gbm(big, rows.reset_index(drop=True), **kw)


SEG = ['route_id', 'direction', 'from_stop', 'to_stop']


def te_table(src, f, mins):
    """src의 구간·시각 칸(mins분) 중앙값을 f에 붙임. 없으면 구간·시 중앙값."""
    s = src.assign(_b=(minute2_features(src, src).frac_mid2 * 60 // mins))
    x = f.assign(_b=(minute2_features(src, f).frac_mid2 * 60 // mins))
    a = s.groupby(SEG + ['_b']).tt_sec.median().rename('a')
    h = s.groupby(SEG + ['arrive_hour']).tt_sec.median().rename('h')
    r = x.join(a, on=SEG + ['_b']).join(h, on=SEG + ['arrive_hour'])
    return r.a.fillna(r.h)


def te_feature(learn, mins):
    def fn(f):
        if f is learn:   # 학습 행: 그 날짜를 뺀 날들로만 (자기 정답 섞임 방지)
            out = pd.Series(np.nan, index=f.index)
            for d in f.date.unique():
                m = f.date.eq(d)
                out[m] = te_table(f[~m], f[m], mins)
        else:
            out = te_table(learn, f, mins)
        return out.rename(f'te{mins}').to_frame()
    return fn


def gbm_te(learn, rows, mins=20):
    fn = te_feature(learn, mins)
    def x(f):
        return base_features(f).join(minute2_features(learn, f)[['frac_mid2']]).join(fn(f))
    a, b = as_category(x(learn), x(rows))
    return np.mean([make_lgbm(min_child_samples=5).fit(a, learn.tt_sec).predict(b),
                    make_xgb(max_depth=8).fit(a, learn.tt_sec).predict(b)], axis=0)


def combo_fn(learn, which):
    """SON1 peak_distance(거리 × 출퇴근)를 분 단위 시각으로 확장한 조합 피처."""
    def fn(f):
        t = minute2_features(learn, f).frac_mid2.fillna(f.arrive_hour + .5)
        r = pd.DataFrame(index=f.index)
        close = np.minimum(np.abs(t - 8.0), np.abs(t - 18.0))
        if 'peak' in which:
            r['peak_close'] = close
            r['peak_dist2'] = f.dist_m * np.exp(-close)
        if 'service' in which:
            first = f.first_time // 100 + f.first_time % 100 / 60
            last = f.last_time // 100 + f.last_time % 100 / 60
            r['since_first'] = t - first
            r['until_last'] = last - t
        if 'interval' in which:
            r['interval_peak'] = f.interval_wd * np.exp(-close)
        return r
    return fn


def single(learn, rows, model):
    """모델 하나만(SON15 피처: SON1 19개 + frac_mid2)."""
    def x(f):
        return base_features(f).join(minute2_features(learn, f)[['frac_mid2']])
    a, b = as_category(x(learn), x(rows))
    return model.fit(a, learn.tt_sec).predict(b)


BIG_LGB = dict(n_estimators=2000, learning_rate=.05, num_leaves=255, min_child_samples=5)
DART = dict(boosting_type='dart', n_estimators=800, learning_rate=.1, drop_rate=.1, min_child_samples=5)
DEEP_XGB = dict(n_estimators=2000, learning_rate=.04, max_depth=10, min_child_weight=3)
HUBER = dict(objective='huber', alpha=30.0, min_child_samples=5)


def sk_forest(learn, rows, kind):
    """RandomForest / ExtraTrees(허용 모델). 범주는 정수 코드, 결측 시각은 시 + 0.5분. 로그 정답으로 학습해
    평균 대신 기하평균 쪽(중앙값에 더 가까움)을 예측."""
    from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor

    def x(f):
        r = base_features(f).join(minute2_features(learn, f)[['frac_mid2']])
        r['frac_mid2'] = r.frac_mid2.fillna(f.arrive_hour + .5)
        return r
    a, b = as_category(x(learn), x(rows))
    for c in a.columns:
        if str(a[c].dtype) == 'category':
            a[c], b[c] = a[c].cat.codes, b[c].cat.codes
    cls = RandomForestRegressor if kind == 'rf' else ExtraTreesRegressor
    m = cls(n_estimators=300, min_samples_leaf=3, max_features=.5, n_jobs=16, random_state=0)
    return np.expm1(m.fit(a, np.log1p(learn.tt_sec)).predict(b))


def gbm3(learn, rows, col='frac_mid3'):
    """frac_mid2 대신 한 시간대 운행까지 채운 분 추정(son15_minute3.py)."""
    from son15_minute3 import minute3_features

    def x(f):
        return base_features(f).join(minute3_features(learn, f)[[col]])
    a, b = as_category(x(learn), x(rows))
    return np.mean([make_lgbm(min_child_samples=5).fit(a, learn.tt_sec).predict(b),
                    make_xgb(max_depth=8).fit(a, learn.tt_sec).predict(b)], axis=0)


# 14개 평균(스태킹의 avg18): 피처 구성이 다른 LGB+XGB 14개
MEMBERS = ['son15', 'cross', 'plus_prac', 'h2', 'cross_prac', 'seed1', 'distmin',
           'fill3', 'cross3', 'plus_prac3', 'h3', 'cross_prac3', 'seed13', 'distmin3']
SEED = {'random_state': 1, 'colsample_bytree': .7}
M3 = ('frac_mid3',)
M5 = ('frac_mid5',)
def quant(a):
    return dict(lgb_kw={'objective': 'quantile', 'alpha': a},
                xgb_kw={'objective': 'reg:quantileerror', 'quantile_alpha': a})


CONFIGS = {
    'q10': lambda l, r: gbm(l, r, **quant(.1)),
    'q25': lambda l, r: gbm(l, r, **quant(.25)),
    'q75': lambda l, r: gbm(l, r, **quant(.75)),
    'q90': lambda l, r: gbm(l, r, **quant(.9)),
    'l2': lambda l, r: gbm(l, r, lgb_kw={'objective': 'regression'}, xgb_kw={'objective': 'reg:squarederror'}),
    'fill5': lambda l, r: gbm(l, r, cols=M5),
    'cross5': lambda l, r: gbm(l, r, [boundary], cols=M5),
    'cross3': lambda l, r: gbm(l, r, [boundary], cols=M3),
    'plus_prac3': lambda l, r: plus_prac(l, r, cols=M3),
    'h3': lambda l, r: gbm(l, r, cols=('frac_hour3',)),
    'cross_prac3': lambda l, r: plus_prac(l, r, extra=[boundary], cols=M3),
    'seed13': lambda l, r: gbm(l, r, cols=M3, lgb_kw=SEED, xgb_kw=SEED),
    'distmin3': lambda l, r: gbm(l, r, extra=[dist_minute], cols=M3),
    'fill3': gbm3,
    'rf': lambda l, r: sk_forest(l, r, 'rf'),
    'et': lambda l, r: sk_forest(l, r, 'et'),
    'big_lgb': lambda l, r: single(l, r, make_lgbm(**BIG_LGB)),
    'deep_xgb': lambda l, r: single(l, r, make_xgb(**DEEP_XGB)),
    'dart': lambda l, r: single(l, r, make_lgbm(**DART)),
    'huber': lambda l, r: single(l, r, make_lgbm(**HUBER)),
    'c_peak': lambda l, r: gbm(l, r, extra=[combo_fn(l, ['peak'])]),
    'c_service': lambda l, r: gbm(l, r, extra=[combo_fn(l, ['service'])]),
    'c_all': lambda l, r: gbm(l, r, extra=[combo_fn(l, ['peak', 'service', 'interval'])]),
    'h2': lambda l, r: gbm(l, r, cols=('frac_hour2',)),
    'cross_prac': lambda l, r: plus_prac(l, r, extra=[boundary]),
    'seed1': lambda l, r: gbm(l, r, lgb_kw=SEED, xgb_kw=SEED),
    'distmin': lambda l, r: gbm(l, r, extra=[dist_minute]),
    'te20': lambda l, r: gbm_te(l, r, 20),
    'te10': lambda l, r: gbm_te(l, r, 10),
    'plus_prac': plus_prac,
    'son15': lambda l, r: gbm(l, r),
    'cross': lambda l, r: gbm(l, r, [boundary]),
    'cat_frac': cat_frac,
}


def folds():
    c_train, _ = load_contest(); p_train, p_test = load_practice()
    v = {nm: (c_train[c_train.date.ne(d)], c_train[c_train.date.eq(d)]) for d, nm in
         {'2024-09-23': 'mon', '2024-09-24': 'tue', '2024-09-25': 'wed'}.items()}
    v['prac'] = (p_train, p_test[p_test.date.ne(SUNDAY)])
    return v


def score(preds, vals):
    s = {k: mae(vals[k][1].tt_sec, p) for k, p in preds.items()}
    s['contest'] = np.mean([s['mon'], s['tue'], s['wed']])
    return {k: round(float(v), 3) for k, v in s.items()}


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    vals = folds()
    for name in sys.argv[1:] or CONFIGS:
        preds = {}
        for k, (l, r) in vals.items():
            preds[k] = CONFIGS[name](l, r)
            np.save(OUT / f'{name}_{k}.npy', preds[k])
        print(name, score(preds, vals), flush=True)

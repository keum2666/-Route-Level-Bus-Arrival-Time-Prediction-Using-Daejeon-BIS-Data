"""피처 조합 탐색. 기준 = SON15 피처(SON1 19개 + frac_mid2) LightGBM 하나(mcs 5). 피처 묶음을 하나씩 더해 fold MAE 차이를 봄.
fold: 대회 월·화·수 하루씩 빼고 + 연습 목·금. 좋은 묶음은 조합(둘·셋)으로 다시 확인.
실행: python experiments/son18/son18_featsearch.py [묶음 ...]  (묶음 이름을 +로 이으면 조합, 예: vehday+names)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / 'son14'), str(HERE.parent / 'son15'), str(HERE.parent / 'son17'),
                str(HERE)]
from common import as_category, make_lgbm, mae  # noqa: E402
from son14_features import add_trips, trip_features  # noqa: E402
from son15_grid import boundary, combo_fn, dist_minute, folds, te_feature  # noqa: E402
from son17_grid import feats, veh_feature  # noqa: E402
from son18_sunday import name_features  # noqa: E402

SEG = ['route_id', 'direction', 'from_stop', 'to_stop']


def vehday(f):
    """그날 그 차량의 몇 번째 운행·몇 번째 행인지, 첫 행 이후 몇 시간(시 단위)인지. 행 자신만 씀."""
    d = add_trips(f)
    g = d.groupby(['vehicle_id', 'date'])
    r = pd.DataFrame(index=d.index)
    r['veh_trip_no'] = d.trip - g.trip.transform('min')
    r['veh_row_no'] = g.cumcount()
    r['veh_hours'] = d.arrive_hour - g.arrive_hour.transform('min')
    r['veh_rows_day'] = g.trip.transform('size')
    return r.reindex(f.index)


def headway(f):
    """같은 구간·같은 시에 지나간 버스 수(그날 행 자신으로 셈)와 그 구간 그날 시간대별 버스 수 대비."""
    d = f
    n = d.groupby(SEG + ['date', 'arrive_hour']).row_id.transform('size')
    m = d.groupby(SEG + ['date']).row_id.transform('size') / d.groupby(SEG + ['date']).arrive_hour.transform('nunique')
    return pd.DataFrame({'seg_hour_n': n, 'seg_hour_rel': n / m.clip(lower=1)}, index=f.index)


def nbr_te(learn):
    te = te_feature(learn, 20)

    def fn(f):
        t = te(f).te20
        d = add_trips(f.assign(_te=t))
        same_prev = d.trip.eq(d.trip.shift()); same_next = d.trip.eq(d.trip.shift(-1))
        r = pd.DataFrame(index=d.index)
        r['te_prev'] = d._te.shift().where(same_prev)
        r['te_next'] = d._te.shift(-1).where(same_next)
        r['te_self'] = d._te
        return r.reindex(f.index)
    return fn


def seg_order(f):
    """노선 안 위치: 순번 ÷ 그 방향 최대 순번, 종점까지 남은 정류장 수."""
    mx = f.groupby(['route_id', 'direction']).stop_seq.transform('max')
    return pd.DataFrame({'seq_frac': f.stop_seq / mx, 'to_end': mx - f.stop_seq}, index=f.index)


GROUPS = {
    'boundary': lambda l: boundary,
    'trip': lambda l: trip_features,
    'combo': lambda l: combo_fn(l, ['peak', 'service', 'interval']),
    'te20': lambda l: te_feature(l, 20),
    'te60': lambda l: te_feature(l, 60),
    'nbr': nbr_te,
    'vehte': veh_feature,
    'names': lambda l: name_features,
    'vehday': lambda l: vehday,
    'headway': lambda l: headway,
    'order': lambda l: seg_order,
    'distmin': lambda l: dist_minute,
}


def run(groups, vals):
    out = {}
    for k, (learn, rows) in vals.items():
        fns = [GROUPS[g](learn) for g in groups]

        def x(f):
            r = feats(learn, f)
            for fn in fns:
                r = r.join(fn(f))
            return r
        a, b = as_category(x(learn), x(rows))
        out[k] = mae(rows.tt_sec, make_lgbm(min_child_samples=5).fit(a, learn.tt_sec).predict(b))
    out['contest'] = np.mean([out[k] for k in ('mon', 'tue', 'wed')])
    return out


if __name__ == '__main__':
    vals = folds()
    base = run([], vals)
    print('기준(LGB, SON15 피처)', {k: round(v, 3) for k, v in base.items()}, flush=True)
    for spec in sys.argv[1:] or GROUPS:
        r = run(spec.split('+'), vals)
        print(f'+ {spec:20s} 대회 {r["contest"] - base["contest"]:+.3f}  연습 {r["prac"] - base["prac"]:+.3f}',
              {k: round(v, 3) for k, v in r.items()}, flush=True)

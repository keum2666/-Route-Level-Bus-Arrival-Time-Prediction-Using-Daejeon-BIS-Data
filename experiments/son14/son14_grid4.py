"""SON14 그리드 4: '오늘 이 노선·시간대가 평소보다 빠른가' 속도 지수(정답 없이) + 몇 분쯤 추정 + 위치 2 조합.

속도 지수: 꽉 찬 1시간(시가 두 번 바뀐 사이)에 버스가 지난 거리를 (노선, 방향, 날짜, 시)로 모아 중앙값을 내고,
           같은 (노선, 방향, 시)의 전체 날짜 중앙값으로 나눔. 학습+평가 입력을 함께 써서 계산(정답 불필요).
검증: 대회 하루씩 빼기 4-fold(평일 3-fold 평균이 주 지표) + 연습용 목·금(참고)
"""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
import numpy as np, pandas as pd
from common import SUNDAY, as_category, base_features, load_contest, load_practice, mae, make_lgbm, make_xgb
from son14_features import add_trips
from son14_grid import fine_features
from son14_minute import minute_features

KEY = ['route_id', 'direction', 'date', 'arrive_hour']


def hour_dist_table(df):
    """꽉 찬 1시간 그룹마다 지난 거리(누락 정류장 비율 보정)."""
    d = add_trips(df)
    g = d.groupby('trip')
    first_h, last_h = g.arrive_hour.transform('min'), g.arrive_hour.transform('max')
    full = ~d.arrive_hour.isin([]) & d.arrive_hour.ne(first_h) & d.arrive_hour.ne(last_h)
    th = d[full].groupby(['trip'] + KEY)
    t = th.agg(dist=('dist_m', 'sum'), n=('stop_seq', 'size'), lo=('stop_seq', 'min'), hi=('stop_seq', 'max'))
    t['dist'] = t.dist * (t.hi - t.lo + 1) / t.n
    return t.reset_index()[KEY + ['dist']]


def speed_index(learn, rows):
    """두 프레임 입력(정답 제외)을 합쳐 날짜·시간대 속도 지수를 만들고 각 프레임에 붙임."""
    t = pd.concat([hour_dist_table(learn), hour_dist_table(rows)])
    dh = t.groupby(KEY).dist.agg(['median', 'size']).rename(columns={'median': 'dh', 'size': 'dh_n'})
    typ_h = t.groupby(KEY[:2] + ['arrive_hour']).dist.median().rename('typ_h')
    dd = t.groupby(KEY[:3]).dist.median().rename('dd')
    typ_d = t.groupby(KEY[:2]).dist.median().rename('typ_d')
    def attach(f):
        x = f[KEY].join(dh, on=KEY).join(typ_h, on=KEY[:2] + ['arrive_hour']) \
                  .join(dd, on=KEY[:3]).join(typ_d, on=KEY[:2])
        r = pd.DataFrame(index=f.index)
        r['day_hour_speed'] = x.dh / x.typ_h          # >1: 오늘 이 시간대 평소보다 빠름
        r['day_hour_n'] = x.dh_n.fillna(0)
        r['day_speed'] = x.dd / x.typ_d               # 오늘 하루 전체
        return r
    return attach(learn), attach(rows)


def build(learn, rows, groups):
    xl, xr = base_features(learn), base_features(rows)
    if 'fine' in groups:
        xl, xr = xl.join(fine_features(learn)), xr.join(fine_features(rows))
    if 'minute' in groups:
        xl, xr = xl.join(minute_features(learn)), xr.join(minute_features(rows))
    if 'speed' in groups:
        sl, sr = speed_index(learn, rows)
        xl, xr = xl.join(sl), xr.join(sr)
    return xl, xr


def fit(learn, rows, groups):
    a, b = as_category(*build(learn, rows, groups))
    return np.mean([make_lgbm(min_child_samples=10).fit(a, learn.tt_sec).predict(b),
                    make_xgb().fit(a, learn.tt_sec).predict(b)], axis=0)


CONFIGS = [('기준', ()), ('속도 지수', ('speed',)), ('몇 분쯤', ('minute',)), ('위치 2', ('fine',)),
           ('위치 2 + 속도 지수', ('fine', 'speed')), ('몇 분쯤 + 속도 지수', ('minute', 'speed')),
           ('위치 2 + 몇 분쯤 + 속도 지수', ('fine', 'minute', 'speed'))]

if __name__ == '__main__':
    c_train, _ = load_contest(); p_train, p_test = load_practice()
    vals = {nm: (c_train[c_train.date.ne(d)], c_train[c_train.date.eq(d)]) for d, nm in
            {'2024-09-23': '월', '2024-09-24': '화', '2024-09-25': '수', '2024-09-28': '토'}.items()}
    vals['연습목금'] = (p_train, p_test[p_test.date.ne(SUNDAY)])
    rows = []
    for name, groups in CONFIGS:
        s = {k: mae(r.tt_sec, fit(l, r, groups)) for k, (l, r) in vals.items()}
        s['대회평일'] = np.mean([s['월'], s['화'], s['수']])
        rows.append(pd.Series(s, name=name)); print(name, {k: round(float(v), 3) for k, v in s.items()}, flush=True)
    print('\n' + pd.DataFrame(rows).round(3).to_string())

"""'몇 분쯤' 개선판: 거리 대신 학습일의 구간·시간대 통행시간 중앙값(예상 소요 초)을 누적해 분을 추정.
꽉 찬 1시간(시가 두 번 바뀐 사이)은 누적값을 60분으로 정규화함(그 사이 실제 합이 약 3600초라서).
learn(정답 있는 학습일)에서 중앙값을 만들고, learn·rows 모두에 같은 방식으로 적용함.
"""
import numpy as np
import pandas as pd
from son14_features import add_trips

SEG = ['route_id', 'direction', 'from_stop', 'to_stop']


def expected_seconds(learn, f):
    h = learn.groupby(SEG + ['arrive_hour']).tt_sec.median().rename('eh')
    s = learn.groupby(SEG).tt_sec.median().rename('es')
    sp = (learn.groupby('route_id').tt_sec.sum() / learn.groupby('route_id').dist_m.sum()).rename('spm')  # 초/m
    x = f[SEG + ['arrive_hour', 'dist_m']].join(h, on=SEG + ['arrive_hour']).join(s, on=SEG).join(sp, on='route_id')
    return x.eh.fillna(x.es).fillna(x.dist_m * x.spm).fillna(x.dist_m / 5)


def minute2_features(learn, f, expected=None):
    """expected: 행마다 예상 소요 초를 직접 줄 때(SON15 2단계 추정). 없으면 학습일 구간·시간대 중앙값."""
    e = expected_seconds(learn, f).to_numpy() if expected is None else np.asarray(expected, float)
    d = add_trips(f.assign(_e=e))
    g = d.groupby('trip')
    th = d.groupby(['trip', 'arrive_hour'])._e
    cum = th.cumsum() - d._e                 # 시간대 첫 행 도착부터 이 행 도착까지 예상 초
    tot = th.transform('sum')
    first_h, last_h = g.arrive_hour.transform('min'), g.arrive_hour.transform('max')
    kind = np.select([first_h.eq(last_h), d.arrive_hour.eq(first_h), d.arrive_hour.eq(last_h)], [3, 0, 2], 1)
    fwd = cum / 60
    back = 60 - (tot - cum) / 60
    full = 60 * cum / tot                    # 꽉 찬 1시간: 60분으로 정규화
    est = np.select([kind == 2, kind == 0, kind == 1], [fwd, back, full], np.nan)
    r = pd.DataFrame(index=d.index)
    r['est_minute2'] = np.clip(est, 0, 59.9)
    r['frac_hour2'] = d.arrive_hour + r.est_minute2 / 60
    # SON15 후보: 가장 가까운 시 경계로부터 예상 경과 초(작을수록 분 추정이 정확), 구간 중간 시각
    r['sec_from_boundary'] = np.select([kind == 2, kind == 0, kind == 1],
                                       [cum, tot - cum, np.minimum(cum, tot - cum)], np.nan)
    r['frac_mid2'] = r.frac_hour2 + d._e / 7200
    return r.reindex(f.index)

"""'몇 시 몇 분쯤' 추정 피처. 정답 없이 계산: 꽉 찬 1시간에 지난 거리로 노선·방향의 평소 속도(m/분)를 구하고,
시가 바뀐 지점부터 누적 거리 ÷ 속도 = 그 시간대 안에서 지난 분.
"""
import numpy as np
import pandas as pd
from son14_features import add_trips


def minute_features(df, by_hour=False):
    d = add_trips(df)
    g = d.groupby('trip')
    th = d.groupby(['trip', 'arrive_hour']).dist_m
    cum = th.cumsum() - d.dist_m                      # 이 구간 출발 전까지 이번 시간대에 지난 거리
    rev = th.transform('sum') - cum                   # 이 구간 포함 시간대 끝까지 남은 거리
    first_h, last_h = g.arrive_hour.transform('min'), g.arrive_hour.transform('max')
    kind = np.select([first_h.eq(last_h), d.arrive_hour.eq(first_h), d.arrive_hour.eq(last_h)], [3, 0, 2], 1)
    full = pd.Series(kind == 1, index=d.index)
    hour_dist = th.transform('sum')
    per_min = hour_dist.where(full) / 60
    speed = per_min.groupby([d.route_id, d.direction]).transform('median')  # m/분
    if by_hour:  # 시간대별 속도(출퇴근엔 느림). 꽉 찬 1시간이 없는 시간대는 노선·방향 전체 속도로 채움
        speed = per_min.groupby([d.route_id, d.direction, d.arrive_hour]).transform('median').fillna(speed)
    fwd = cum / speed                                  # 시간대 시작부터 지난 분 (시작이 경계일 때만 의미)
    back = 60 - rev / speed                            # 시간대 끝에서 거꾸로 잰 분
    est = np.select([kind == 2, kind == 0, kind == 1], [fwd, back, (fwd + back) / 2], np.nan)
    r = pd.DataFrame(index=d.index)
    r['est_minute'] = np.clip(est, 0, 59.9)
    r['frac_hour'] = d.arrive_hour + r.est_minute / 60
    return r.reindex(df.index)

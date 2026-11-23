"""SON14 운행 피처: 정답 없이 그날 입력만으로 계산하는 '이 버스가 이 시간대에 얼마나 갔나'.

테스트에는 정답이 없지만 row_id 순서대로 같은 버스의 한 운행이 이어져 있고, 각 행에 도착 '시'가 있음.
그래서 같은 운행·같은 시간대에 지난 정류장 수와 거리를 셀 수 있음(많이 지났으면 빠른 버스).
교안 근거: week03_ch02 '최근 3개 구간의 평균 통행시간'·'구간 길이당 통행시간', CURRICULUM '시퀀스 특성'.
"""
import numpy as np
import pandas as pd


def add_trips(df):
    """row_id 순서로 운행 번호를 붙임. stop_seq가 줄거나 버스·날짜·방향·노선이 바뀌면 새 운행."""
    d = df.sort_values('row_id').copy()
    new = ((d.stop_seq.diff() <= 0) | (d.vehicle_id != d.vehicle_id.shift())
           | (d.date != d.date.shift()) | (d.direction != d.direction.shift())
           | (d.route_id != d.route_id.shift()) | (d.arrive_hour.diff() < 0))
    d['trip'] = new.cumsum()
    return d


TRIP_COLS = ['trip_len', 'trip_pos', 'trip_seq_span', 'trip_hours', 'th_n', 'th_pos', 'th_from_end',
             'th_dist', 'th_seq_span', 'th_kind', 'th_full_speed', 'seg_hour_buses']


def trip_features(df):
    """df 자신의 행만 사용. 학습 데이터와 테스트 데이터에서 똑같이 계산됨."""
    d = add_trips(df)
    g = d.groupby('trip')
    r = pd.DataFrame(index=d.index)
    r['trip_len'] = g.stop_seq.transform('size')
    r['trip_pos'] = g.cumcount()
    r['trip_seq_span'] = g.stop_seq.transform('max') - g.stop_seq.transform('min') + 1
    r['trip_hours'] = g.arrive_hour.transform('max') - g.arrive_hour.transform('min') + 1
    th = d.groupby(['trip', 'arrive_hour'])
    r['th_n'] = th.stop_seq.transform('size')
    r['th_pos'] = th.cumcount()
    r['th_from_end'] = r.th_n - 1 - r.th_pos
    r['th_dist'] = th.dist_m.transform('sum')
    r['th_seq_span'] = th.stop_seq.transform('max') - th.stop_seq.transform('min') + 1
    first_h, last_h = g.arrive_hour.transform('min'), g.arrive_hour.transform('max')
    # 0: 운행 첫 시간대, 1: 꽉 찬 1시간(시가 두 번 바뀐 사이), 2: 운행 마지막 시간대, 3: 한 시간대로 끝난 운행
    r['th_kind'] = np.select([first_h.eq(last_h), d.arrive_hour.eq(first_h), d.arrive_hour.eq(last_h)],
                             [3, 0, 2], default=1)
    r['th_full_speed'] = np.where(r.th_kind.eq(1), r.th_dist / 3600, np.nan)
    seg = d.direction.astype(str) + '|' + d.from_stop.astype(str) + '|' + d.to_stop.astype(str)
    r['seg_hour_buses'] = d.groupby([d.date, d.route_id, seg, d.arrive_hour]).stop_seq.transform('size')
    return r.reindex(df.index)[TRIP_COLS]

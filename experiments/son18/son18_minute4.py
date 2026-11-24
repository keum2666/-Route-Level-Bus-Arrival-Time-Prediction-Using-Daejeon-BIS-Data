"""분 추정 강화 2: 자기 운행의 시 경계 기준 추정(frac_hour2)과 같은 차량 앞·뒤 운행에서 이어 온 추정을
불확실성 가중 평균. 경계에서 멀수록(예상 경과 초가 클수록) 자기 운행 추정이 부정확해지는 점을 보완함.

불확실성(초) = REL × 기준점부터 예상 경과 초 (+ 차량 이어 붙이기는 GAP 추가). 가중치 = 1 / 불확실성².
결과는 그 행의 시간대 [h, h+1) 안으로 자름. 한 시간대 운행은 son16_minute3처럼 이어 온 추정만 씀.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / 'son14')]
from son14_features import add_trips  # noqa: E402
from son14_minute2 import expected_seconds, minute2_features  # noqa: E402

REL, GAP, MIN_SD = .15, 240., 30.


def minute4_features(learn, f, rel=REL, gap=GAP):
    m = minute2_features(learn, f)
    d = add_trips(f.assign(_e=expected_seconds(learn, f).to_numpy(), _fh=m.frac_hour2,
                           _sb=m.sec_from_boundary))
    g = d.groupby('trip')
    cum = g._e.cumsum() - d._e
    tot = g._e.transform('sum')
    t = g.agg(veh=('vehicle_id', 'first'), date=('date', 'first'), first_fh=('_fh', 'first'),
              last_fh=('_fh', 'last'), last_e=('_e', 'last'), first_sb=('_sb', 'first'), last_sb=('_sb', 'last'))
    t['end'] = t.last_fh + t.last_e / 3600
    sp = t.veh.eq(t.veh.shift()) & t.date.eq(t.date.shift())
    sn = t.veh.eq(t.veh.shift(-1)) & t.date.eq(t.date.shift(-1))
    prev_end = t.end.shift().where(sp)
    prev_sd = (rel * t.last_sb.shift()).where(sp)          # 앞 운행 끝 시각 자체의 불확실성
    next_start = t.first_fh.shift(-1).where(sn)
    next_sd = (rel * t.first_sb.shift(-1)).where(sn)
    pe, ps = d.trip.map(prev_end), d.trip.map(prev_sd)
    ne, ns = d.trip.map(next_start), d.trip.map(next_sd)
    est = {
        'own': (d._fh, np.maximum(rel * d._sb, MIN_SD)),
        'prev': (pe + cum / 3600, np.sqrt(ps ** 2 + gap ** 2 + (rel * cum) ** 2)),
        'next': (ne - (tot - cum) / 3600, np.sqrt(ns ** 2 + gap ** 2 + (rel * (tot - cum)) ** 2)),
    }
    num = pd.Series(0., index=d.index); den = pd.Series(0., index=d.index)
    for v, sd in est.values():
        w = (1 / sd.clip(lower=MIN_SD) ** 2).where(v.notna(), 0)
        num += v.fillna(0) * w; den += w
    fh4 = (num / den).where(den > 0)
    fh4 = fh4.clip(lower=d.arrive_hour, upper=d.arrive_hour + .999)
    r = pd.DataFrame(index=d.index)
    r['frac_hour4'] = fh4
    r['frac_mid4'] = fh4 + d._e / 7200
    return r.reindex(f.index)


def boundary_rows(f):
    """시 경계까지 남은 행 수 / 경계 이후 행 수 (같은 운행·시간대 안)."""
    d = add_trips(f)
    th = d.groupby(['trip', 'arrive_hour'])
    r = pd.DataFrame(index=d.index)
    r['th_pos'] = th.cumcount()
    r['th_from_end'] = th.stop_seq.transform('size') - 1 - r.th_pos
    return r.reindex(f.index)


if __name__ == '__main__':
    # 정확도 확인: 꽉 찬 1시간이 있는 운행에서 정답 통행시간으로 계산한 시각과 비교(대회 수요일)
    sys.path.insert(0, str(HERE.parent / 'son16'))
    from common import load_contest
    from son16_headway_oracle import true_clock
    tr, _ = load_contest()
    L, V = tr[tr.date.ne('2024-09-25')], tr[tr.date.eq('2024-09-25')]
    tc = true_clock(V, V.tt_sec) / 3600
    m2 = minute2_features(L, V).frac_hour2
    for rel in (.1, .15, .25):
        for gap in (120., 240., 480.):
            m4 = minute4_features(L, V, rel, gap).frac_hour4
            ok = tc.notna() & m2.notna()
            print(rel, gap, 'frac_hour2 분 오차', round(float((m2 - tc)[ok].abs().mean() * 60), 3),
                  '→ frac_hour4', round(float((m4 - tc)[ok].abs().mean() * 60), 3), flush=True)

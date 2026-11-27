"""SON22: 회차 구간(from_name == to_name) 전용 모델. 정답 있는 모든 날의 회차 행으로 학습(대회 월·화·수·토 + 연습 월~금·토),
차량 하루 순서 피처(같은 시 행 수·거리 합, 앞뒤 행 시 차이, 그날 첫·마지막 시까지)로 쉼/안 쉼을 구분.
검증: 연습 일요일 회차 행(학습에 연습 일요일은 안 씀), 연습 목·금 회차 행(그 날짜 빼고 학습).
실행: python experiments/son22/son22_layover.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common import load_contest, load_practice, SUNDAY  # noqa: E402
from lightgbm import LGBMRegressor  # noqa: E402


def seq_features(d):
    d = d.copy()
    vd = d.vehicle_id.astype(str) + '|' + d.date.astype(str) + '|' + d.route_id.astype(str)
    key = vd + '|' + d.arrive_hour.astype(str)
    dow = pd.to_datetime(d.date).dt.day_of_week
    r = pd.DataFrame(index=d.index)
    r['dow_type'] = np.select([dow == 5, dow == 6], [1, 2], 0)
    r['interval'] = np.select([dow == 5, dow == 6], [d.interval_sat, d.interval_sun], d.interval_wd)
    r['interval_wd'] = d.interval_wd
    r['hour'] = d.arrive_hour
    r['dist_m'] = d.dist_m
    r['stop_seq'] = d.stop_seq
    r['direction'] = d.direction
    r['vd_n'] = d.groupby(key).dist_m.transform('size')
    r['vd_dist'] = d.groupby(key).dist_m.transform('sum')
    r['vd_lay_n'] = d.lay.groupby(key).transform('sum')
    sn, sp = vd.eq(vd.shift(-1)), vd.eq(vd.shift())
    r['next_gap'] = (d.arrive_hour.shift(-1) - d.arrive_hour).where(sn)
    r['prev_gap'] = (d.arrive_hour - d.arrive_hour.shift()).where(sp)
    r['prev2_gap'] = (d.arrive_hour - d.arrive_hour.shift(2)).where(sp & vd.eq(vd.shift(2)))
    r['next2_gap'] = (d.arrive_hour.shift(-2) - d.arrive_hour).where(sn & vd.eq(vd.shift(-2)))
    h = d.groupby(vd).arrive_hour
    r['to_first'] = d.arrive_hour - h.transform('min')
    r['to_last'] = h.transform('max') - d.arrive_hour
    r['vd_rows'] = d.groupby(vd).dist_m.transform('size')
    r['vd_hours'] = h.transform('max') - h.transform('min') + 1
    # 직전 시·다음 시 같은 차량 행 수 (그 시가 꽉 차 있었나)
    cnt = d.groupby(key).dist_m.size()
    for k, s in (('prev_hour_n', -1), ('next_hour_n', 1)):
        kk = vd + '|' + (d.arrive_hour + s).astype(str)
        r[k] = kk.map(cnt).fillna(0).to_numpy()
    r['first_min'] = d.first_time // 100 * 60 + d.first_time % 100
    r['last_min'] = d.last_time // 100 * 60 + d.last_time % 100
    # 같은 노선·방향·정류장의 회차 시간 평일 중앙값은 학습 데이터에서 따로 붙임
    return r


def frames():
    ct, _ = load_contest(); pt, ps = load_practice()
    ct['src'], pt['src'], ps['src'] = 'c', 'p', 'p'
    allf = pd.concat([ct, pt, ps], ignore_index=True)
    allf['lay'] = allf.from_name.eq(allf.to_name)
    return allf


def stop_median(learn, rows):
    k = ['route_id', 'from_stop', 'to_stop']
    med = learn.groupby(k).tt_sec.median().rename('stop_med')
    q = learn.groupby(k).tt_sec.quantile(0.25).rename('stop_q25')
    q3 = learn.groupby(k).tt_sec.quantile(0.75).rename('stop_q75')
    return rows[k].join(med, on=k).join(q, on=k).join(q3, on=k)[['stop_med', 'stop_q25', 'stop_q75']]


def fit_pred(learn, hold, X, cols, seeds=(0, 1, 2)):
    ps = []
    for s in seeds:
        m = LGBMRegressor(objective='regression_l1', learning_rate=0.03, n_estimators=500, num_leaves=15,
                          min_child_samples=40, colsample_bytree=0.8, verbosity=-1, n_jobs=8, random_state=s)
        m.fit(X.loc[learn, cols], X.loc[learn, 'y'])
        ps.append(m.predict(X.loc[hold, cols]))
    return np.mean(ps, axis=0)


if __name__ == '__main__':
    allf = frames()
    X = seq_features(allf)
    X['y'] = allf.tt_sec
    lay = allf.lay
    print('회차 행 수: 대회', int((lay & allf.src.eq('c')).sum()), '연습', int((lay & allf.src.eq('p')).sum()), flush=True)
    base_cols = [c for c in X.columns if c != 'y']
    for hold_name, hold in [('연습 일요일', lay & allf.src.eq('p') & allf.date.eq(SUNDAY)),
                            ('연습 목', lay & allf.src.eq('p') & allf.date.eq('2024-09-26')),
                            ('연습 금', lay & allf.src.eq('p') & allf.date.eq('2024-09-27'))]:
        learn = lay & ~hold & ~(allf.src.eq('p') & allf.date.eq(SUNDAY)) if hold_name != '연습 일요일' else lay & ~hold & ~(allf.src.eq('p') & allf.date.eq(SUNDAY))
        learn = learn & ~(allf.src.eq('p') & allf.date.isin(['2024-09-26', '2024-09-27']) & allf.date.eq(allf.date[hold].iloc[0]))
        y = X.loc[hold, 'y'].to_numpy()
        sm = stop_median(allf[learn & allf.date.ne(SUNDAY)], allf[hold])
        X.loc[hold, ['stop_med', 'stop_q25', 'stop_q75']] = sm.to_numpy()
        # 학습행의 stop 통계는 자기 날짜 빼고 계산 (누수 방지)
        for dte in allf.loc[learn, 'date'].unique():
            r = learn & allf.date.eq(dte)
            X.loc[r, ['stop_med', 'stop_q25', 'stop_q75']] = stop_median(allf[learn & allf.date.ne(dte)], allf[r]).to_numpy()
        print(f'[{hold_name}] {hold.sum()}행  정류장 중앙값 MAE', round(np.nanmean(np.abs(X.loc[hold, 'stop_med'] - y)), 1), flush=True)
        for name, cols in [('순서 피처 없음', ['dow_type', 'interval', 'interval_wd', 'hour', 'dist_m', 'stop_seq', 'direction',
                                         'first_min', 'last_min', 'stop_med', 'stop_q25', 'stop_q75']),
                           ('순서 피처 포함', base_cols + ['stop_med', 'stop_q25', 'stop_q75'])]:
            p = fit_pred(learn, hold, X, cols)
            print(f'   {name}: MAE', round(np.abs(p - y).mean(), 1), flush=True)

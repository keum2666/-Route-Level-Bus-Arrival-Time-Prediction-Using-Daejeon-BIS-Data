"""SON10을 정하기 전에 해 본 실험. 모두 버렸거나 차이가 작았음(son10.md 참고).

1. thu_fri_base      연습용 목·금에서 기본 모델 후보 비교(SON1, SON5·6식, SON8식 등)
2. thu_fri_correction 연습용 노선을 하나씩 숨기고 목·금에도 보정 배율이 통하는지
3. floor             같은 날 구간·시간대 정답 중앙값으로 찍었을 때 남는 오차(줄일 수 없는 부분)
4. merged_training   대회 평일 하루를 숨기고, 연습용 기록을 기본 모델 학습에 합쳤을 때
5. overlap           연습용과 겹치는 정류장 쌍에 연습용 노선의 같은 날 기록을 반영했을 때
6. sunday_features   일요일 보정 모델에 피처 후보를 하나씩 더했을 때(여기서 seg_base를 고름)

실행:  python experiments/son10/son10_experiments.py   (약 1시간)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
for folder in ('', 'son3', 'son5', 'son7', 'son8', 'son9'):
    sys.path.insert(0, str(HERE / folder))
from common import (SEGMENT, SUNDAY, as_category, base_features, day_of_week, load_contest,
                    load_practice, mae, make_lgbm)
from son3 import stage1
from son5 import predict_new
from son8 import RAW, train_predict
from son9 import FEATURES as SON9_FEATURES
from son9 import apply, features, fit_factor, son4_base

DAYS = {'2024-09-26': '목', '2024-09-27': '금', '2024-09-29': '일'}


def thu_fri_base(train, held, s1):
    test = held.drop(columns='tt_sec')
    son1, cat = s1.p_act.to_numpy(), s1.p_cat.to_numpy()
    topology = pd.concat([train.drop(columns='tt_sec'), test], ignore_index=True)
    son5 = (son1 + predict_new(train, test, topology)['ensemble']) / 2
    new = train_predict(train[RAW + ['tt_sec']], test[RAW])
    candidates = {'SON1': son1, 'SON5·6식': son5, 'SON8식': .75 * son5 + .25 * new,
                  '새 CatBoost 단독': new, 'SON1 75% + 새 25%': .75 * son1 + .25 * new,
                  'SON1 + SON2 CatBoost + 새 3등분': (son1 + cat + new) / 3}
    table = {name: {label: mae(held.tt_sec[held.date.eq(d)], p[held.date.eq(d).to_numpy()])
                    for d, label in list(DAYS.items())[:2]} for name, p in candidates.items()}
    print('\n[1] 연습용 목·금 MAE(초)')
    print(pd.DataFrame(table).T.round(3).to_string())


def thu_fri_correction(train, held, s1):
    rows = []
    for date, label in DAYS.items():
        day = held.loc[held.date.eq(date)]
        x = features(day, s1.loc[day.index], train, s1.p_act[day.index])
        factor = pd.Series(index=day.index, dtype=float)
        for route in sorted(day.route_nm.unique()):
            hold = day.route_nm.eq(route).to_numpy()
            factor[hold] = fit_factor(x[~hold], day.tt_sec[~hold], x[hold])
        rows.append({'요일': label, '보정 전': mae(day.tt_sec, x.base),
                     **{f'보정 {s:.0%}': mae(day.tt_sec, apply(x, factor, s)) for s in (.5, .7, 1.)}})
    print('\n[2] SON1 예측에 요일별 보정 배율을 곱했을 때 연습용 MAE(초), 노선 하나씩 숨김')
    print(pd.DataFrame(rows).round(3).to_string(index=False))


def floor(held, s1):
    keys = SEGMENT + ['arrive_hour']
    print('\n[3] 같은 날·같은 구간·같은 시간대 정답 중앙값으로 찍었을 때 MAE(초)')
    for date, label in DAYS.items():
        day = held.loc[held.date.eq(date)]
        print(f'  {label}  SON1 {mae(day.tt_sec, s1.p_act[day.index]):.2f}'
              f' / 정답 중앙값 {mae(day.tt_sec, day.groupby(keys).tt_sec.transform("median")):.2f}')


def merged_training(c_train, p_train, p_held):
    practice = pd.concat([p_train, p_held], ignore_index=True)
    out = {}
    for day in ['2024-09-23', '2024-09-24', '2024-09-25']:
        fit, hold = c_train.loc[c_train.date.ne(day)], c_train.loc[c_train.date.eq(day)]
        sets = {'대회만': fit,
                '+ 연습용 월·화·수·토(숨긴 날 제외)': pd.concat(
                    [fit, p_train.loc[p_train.date.ne(day)]], ignore_index=True),
                '+ 연습용 7일(숨긴 날 제외)': pd.concat(
                    [fit, practice.loc[practice.date.ne(day)]], ignore_index=True)}
        for name, data in sets.items():
            x, z = as_category(base_features(data), base_features(hold))
            pred = make_lgbm().fit(x, data.tt_sec).predict(z)
            out.setdefault(name, {})[day] = mae(hold.tt_sec, pred)
    table = pd.DataFrame(out).T
    table['평균'] = table.mean(axis=1)
    print('\n[4] 대회 평일 하루를 숨겼을 때 LightGBM MAE(초)')
    print(table.round(3).to_string())


def overlap(c_train, p_train, p_held):
    practice = pd.concat([p_train, p_held], ignore_index=True)
    keys = ['from_stop', 'to_stop', 'arrive_hour']
    weekdays = ['2024-09-23', '2024-09-24', '2024-09-25']
    rows = []
    for day in weekdays:
        fit, hold = c_train.loc[c_train.date.ne(day)], c_train.loc[c_train.date.eq(day)]
        x, z = as_category(base_features(fit), base_features(hold))
        pred = pd.Series(make_lgbm().fit(x, fit.tt_sec).predict(z), index=hold.index)
        same = practice.loc[practice.date.eq(day)].groupby(keys).tt_sec.agg(d_med='median', d_n='size')
        usual = practice.loc[practice.date.isin([d for d in weekdays if d != day])].groupby(keys).tt_sec
        j = hold[keys].join(same, on=keys).join(usual.median().rename('r_med'), on=keys)
        has = j.d_med.notna() & j.r_med.notna()
        ratio = (j.d_med / j.r_med).clip(.5, 2)            # 연습용 버스가 그날 평소보다 얼마나 느렸나
        row = {'숨긴 날': day, '겹치는 행 비율': has.mean(), '반영 전': (pred - hold.tt_sec).abs()[has].mean()}
        for k in (3, 10, 30):                              # k가 클수록 약하게 반영
            weight = (j.d_n / (j.d_n + k)).fillna(0)
            adjusted = pred.where(~has, pred * (1 + weight * (ratio - 1)))
            row[f'반영 후(k={k})'] = (adjusted - hold.tt_sec).abs()[has].mean()
        rows.append(row)
    print('\n[5] 겹치는 정류장 쌍의 대회 평일 MAE(초)')
    print(pd.DataFrame(rows).round(3).to_string(index=False))


def sunday_features(train, held, s1):
    sun = held.loc[held.date.eq(SUNDAY)]
    sd = s1.loc[sun.index]
    x = features(sun, sd, train, son4_base(sd))
    dow, keys = day_of_week(train), SEGMENT + ['arrive_hour']

    def nearby(frame, name):                               # 같은 시각과 앞뒤 한 시간의 중앙값
        wide = pd.concat([frame[keys + ['tt_sec']].assign(arrive_hour=frame.arrive_hour.astype(int) + s)
                          for s in (-1, 0, 1)])
        return wide.groupby(keys).tt_sec.agg(**{name: 'median', name + '_n': 'size'})

    weekday, saturday = train.loc[dow < 5], train.loc[dow == 5]
    h = sun[keys].join(nearby(weekday, 'wdh'), on=keys).join(nearby(saturday, 'sath'), on=keys)
    h = h.join(weekday.groupby(SEGMENT).tt_sec.agg(
        wd='median', wd_n='size', wd_mean='mean', q90=lambda v: v.quantile(.9), q10=lambda v: v.quantile(.1)),
        on=SEGMENT)
    first = sun.first_time // 100 + sun.first_time % 100 / 60
    last = sun.last_time // 100 + sun.last_time % 100 / 60
    extra = {
        'seg_base': h.wd / x.base, 'wdh_base': h.wdh / x.base, 'sath_base': h.sath / x.base,
        'hour_ratio': h.wdh / h.wd, 'sat_hour_ratio': h.sath / h.wdh, 'wd_n': h.wd_n,
        'sath_n': h.sath_n.fillna(0), 'tail_ratio': (h.q90 - h.wd) / h.wd, 'mean_med': h.wd_mean / h.wd,
        'q10_ratio': h.q10 / h.wd, 'interval_ratio': sun.interval_sun / sun.interval_wd.clip(lower=1),
        'interval_sun': sun.interval_sun, 'from_first': sun.arrive_hour - first,
        'until_last': last - sun.arrive_hour,
        'progress': sun.stop_seq / sun.groupby(['route_id', 'direction']).stop_seq.transform('max'),
        'layover_f': x.layover.astype(int), 'base_speed': sun.dist_m / x.base,
    }
    x = x.assign(**extra)
    routes = sorted(sun.route_nm.unique())

    def score(columns, strength=.7):
        factor = pd.Series(index=sun.index, dtype=float)
        for route in routes:
            hold = sun.route_nm.eq(route).to_numpy()
            factor[hold] = fit_factor(x[~hold], sun.tt_sec[~hold], x[hold], columns=columns)
        p = apply(x, factor, strength)
        return {**{f'{r}번': mae(sun.tt_sec[sun.route_nm.eq(r)], p[sun.route_nm.eq(r)]) for r in routes},
                '전체': mae(sun.tt_sec, p)}

    table = {'SON9(10개)': score(SON9_FEATURES)}
    for name in [*extra, 'satp_ratio', 'wd_ratio']:
        table['+ ' + name] = score(SON9_FEATURES + [name])
    chosen = SON9_FEATURES + ['seg_base']
    for name in ['wdh_base', 'mean_med', 'wd_n', 'q10_ratio', 'progress', 'tail_ratio']:
        table['+ seg_base + ' + name] = score(chosen + [name])
    for strength in (.5, .85, 1.):
        table[f'+ seg_base, 강도 {strength:.0%}'] = score(chosen, strength)
    print('\n[6] 일요일 보정 모델 피처 후보별 연습용 일요일 MAE(초), 노선 하나씩 숨김')
    print(pd.DataFrame(table).T.round(3).to_string())


if __name__ == '__main__':
    p_train, p_held = load_practice()
    c_train, _ = load_contest()
    s1 = stage1(p_train, p_held)
    thu_fri_base(p_train, p_held, s1)
    thu_fri_correction(p_train, p_held, s1)
    floor(p_held, s1)
    merged_training(c_train, p_train, p_held)
    overlap(c_train, p_train, p_held)
    sunday_features(p_train, p_held, s1)

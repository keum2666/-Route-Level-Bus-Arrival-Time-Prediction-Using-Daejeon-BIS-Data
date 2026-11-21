"""SON3를 정하기까지 해 본 실험 모음(채택하지 않은 것 포함). 결과 해석은 son3.md 4절.

실행:  python experiments/son3/son3_experiments.py   (약 15분)

0. 연습용 노선의 요일·시간대 패턴 — 일요일이 토요일과 다르다는 근거
A. 1단계(평일) 모델 튜닝 — 하이퍼파라미터·피처·학습 범위를 바꿔도 거의 그대로임
B. 대회 노선별 피처 묶음 제거 실험 — son1.md 2절의 노선별 피처 가설 확인
C. 목·금에도 2단계 보정 적용 — 효과 없음
D. 일요일 2단계의 다른 설계 — 목표 정의, 학습 범위, 모델 종류, 크기
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (SUNDAY, TRAIN_DAYS, as_category, base_features, day_of_week, load_contest,
                    load_practice, mae, make_lgbm, make_xgb)
from son3 import STAGE2_FEATURES, STAGE2_PARAMS, stage1, stage2_features

WEEKDAYS = ['2024-09-23', '2024-09-24', '2024-09-25']


def fitter(models, feature_fn=base_features, categorical=('route_id', 'segment_id'),
           keep=None, weight=None):
    def fit_predict(learning, rows):
        if keep is not None:
            learning = learning.loc[keep(learning)]
        x, z = as_category(feature_fn(learning), feature_fn(rows), columns=list(categorical))
        w = None if weight is None else weight(learning)
        return np.mean([m.fit(x, learning.tt_sec, sample_weight=w).predict(z) for m in models()], axis=0)
    return fit_predict


def experiment_a(c_train, p_train, p_test):
    print('\n[A] 1단계 모델 변형 — 연습용 목·금 MAE / 대회 평일 하루씩 빼기 MAE (초)')
    thu_fri = p_test.loc[p_test.date.ne(SUNDAY)]

    def with_vehicle(frame):
        return base_features(frame).assign(vehicle_id=frame.vehicle_id)

    def no_coords(frame):
        return base_features(frame).drop(columns=['from_lat', 'from_lon', 'to_lat', 'to_lon', 'dlat', 'dlon'])

    weekday_only = lambda f: day_of_week(f) < 5
    variants = {
        'SON1: LGBM + XGB (기준)': fitter(lambda: [make_lgbm(), make_xgb()]),
        'LGBM 단독': fitter(lambda: [make_lgbm()]),
        'XGB 단독': fitter(lambda: [make_xgb()]),
        'LGBM+XGB, 평일만 학습': fitter(lambda: [make_lgbm(), make_xgb()], keep=weekday_only),
        'LGBM, 토요일 가중치 0.3': fitter(lambda: [make_lgbm()],
                                    weight=lambda f: np.where(day_of_week(f) < 5, 1, .3)),
        'LGBM + 차량 ID': fitter(lambda: [make_lgbm()], with_vehicle, ('route_id', 'segment_id', 'vehicle_id')),
        'LGBM, 좌표 6개 제거': fitter(lambda: [make_lgbm()], no_coords),
        'LGBM 학습률 0.03 · 2500트리': fitter(lambda: [make_lgbm(2500, learning_rate=.03)]),
        'LGBM 잎 63개': fitter(lambda: [make_lgbm(num_leaves=63)]),
        'LGBM 잎 255개': fitter(lambda: [make_lgbm(num_leaves=255)]),
        'LGBM 잎 최소 20행': fitter(lambda: [make_lgbm(min_child_samples=20)]),
        'LGBM 잎 최소 100행': fitter(lambda: [make_lgbm(min_child_samples=100)]),
        'LGBM 1500트리': fitter(lambda: [make_lgbm(1500)]),
        'LGBM 시드 5개 평균': fitter(lambda: [make_lgbm(random_state=s) for s in range(5)]),
    }
    for name, fit_predict in variants.items():
        practice = mae(thu_fri.tt_sec, fit_predict(p_train, thu_fri))
        contest = np.mean([mae(c_train.tt_sec[c_train.date.eq(d)],
                               fit_predict(c_train.loc[c_train.date.ne(d)], c_train.loc[c_train.date.eq(d)]))
                           for d in WEEKDAYS])
        print(f'  {name:28s} {practice:7.3f} / {contest:7.3f}', flush=True)


def experiment_b(c_train):
    print('\n[B] 대회 노선별: 피처 묶음을 뺐을 때 MAE 변화(초, +면 그 피처가 도움이 됐다는 뜻). LGBM, 하루씩 빼기')
    groups = {'구간 ID': ['segment_id'], '거리': ['dist_m', 'peak_distance'],
              '시간대': ['arrive_hour', 'is_peak', 'peak_period', 'peak_distance'],
              '배차·주말': ['interval', 'interval_delta', 'is_weekend'],
              '좌표': ['from_lat', 'from_lon', 'to_lat', 'to_lon', 'dlat', 'dlon'], '순번': ['stop_seq']}

    def errors(fit_predict, per_route=False):
        out = pd.Series(index=c_train.index, dtype=float)
        for date in TRAIN_DAYS:
            learn, held = c_train.loc[c_train.date.ne(date)], c_train.loc[c_train.date.eq(date)]
            if per_route:
                for route in held.route_nm.unique():
                    part = held.loc[held.route_nm.eq(route)]
                    out[part.index] = fit_predict(learn.loc[learn.route_nm.eq(route)], part)
            else:
                out[held.index] = fit_predict(learn, held)
        return (c_train.tt_sec - out).abs()

    def summary(abs_error):
        s = abs_error.groupby(c_train.route_nm).mean()
        s['전체'] = abs_error.mean()
        return s

    base = summary(errors(fitter(lambda: [make_lgbm()])))
    rows = {'19개 전체(MAE)': base}
    for name, columns in groups.items():
        drop = lambda f, c=columns: base_features(f).drop(columns=c)
        rows[f'− {name}'] = summary(errors(fitter(lambda: [make_lgbm()], drop))) - base
        print(f'  {name} 완료', flush=True)
    rows['노선별 개별 모델'] = summary(errors(fitter(lambda: [make_lgbm()]), per_route=True)) - base
    print(pd.DataFrame(rows).T.round(3).to_string())


def stage2_cv(rows, x, y_fn, back_fn, weight_fn, models, features=STAGE2_FEATURES):
    pred = pd.Series(index=rows.index, dtype=float)
    for route in sorted(rows.route_nm.unique()):
        hold = rows.route_nm.eq(route).to_numpy()
        target = y_fn(rows.tt_sec[~hold], x.p1[~hold])
        w = None if weight_fn is None else weight_fn(x.p1[~hold])
        out = np.mean([m.fit(x.loc[~hold, features], target, sample_weight=w)
                       .predict(x.loc[hold, features]) for m in models()], axis=0)
        pred[hold] = back_fn(out, x.p1[hold].to_numpy())
    return pred


RATIO = dict(y_fn=lambda y, p: y / p, back_fn=lambda out, p: out * p, weight_fn=lambda p: p)
RESIDUAL = dict(y_fn=lambda y, p: y - p, back_fn=lambda out, p: out + p, weight_fn=None)


def experiment_c(p_train, p_test, s1):
    print('\n[C] 목·금에 같은 2단계 보정을 적용하면? 연습용 노선 하나씩 숨겨 검증한 MAE(초)')
    lgbm = lambda: [make_lgbm(**STAGE2_PARAMS)]
    for date, name in [('2024-09-26', '목'), ('2024-09-27', '금'), (SUNDAY, '일')]:
        rows = p_test.loc[p_test.date.eq(date)]
        x = stage2_features(rows, s1.loc[rows.index], p_train)
        corrected = stage2_cv(rows, x, models=lgbm, **RATIO)
        print(f'  {name}: 1단계 {mae(rows.tt_sec, x.p1):.3f} → 보정 {mae(rows.tt_sec, corrected):.3f}', flush=True)


def experiment_d(p_train, p_test, s1):
    print('\n[D] 일요일 2단계 설계 비교 — 연습용 노선 하나씩 숨겨 검증한 일요일 MAE(초)')
    sun = p_test.loc[p_test.date.eq(SUNDAY)]
    x = stage2_features(sun, s1.loc[sun.index], p_train)
    lgbm = lambda **kw: (lambda: [make_lgbm(**{**STAGE2_PARAMS, **kw})])
    from sklearn.ensemble import ExtraTreesRegressor
    variants = {
        '비율 목표 · LGBM (채택, 시드 1개)': dict(models=lgbm(), **RATIO),
        '차이(초) 목표 · LGBM': dict(models=lgbm(), **RESIDUAL),
        '비율 · XGB(깊이 4)': dict(models=lambda: [make_xgb(300, max_depth=4, learning_rate=.03,
                                                         min_child_weight=50)], **RATIO),
        '비율 · LGBM 150트리': dict(models=lgbm(n_estimators=150), **RATIO),
        '비율 · LGBM 600트리': dict(models=lgbm(n_estimators=600), **RATIO),
        '비율 · LGBM 잎 7개': dict(models=lgbm(num_leaves=7), **RATIO),
        '비율 · LGBM 잎 31개': dict(models=lgbm(num_leaves=31), **RATIO),
        '비율 · LGBM 잎 최소 500행': dict(models=lgbm(min_child_samples=500), **RATIO),
    }
    for name, options in variants.items():
        print(f'  {name:30s} {mae(sun.tt_sec, stage2_cv(sun, x, **options)):.3f}', flush=True)
    filled = x.fillna(-1)
    extra = stage2_cv(sun, filled, models=lambda: [ExtraTreesRegressor(
        300, min_samples_leaf=40, max_features=.5, n_jobs=4, random_state=0)], **RATIO)
    print(f'  {"비율 · ExtraTrees":30s} {mae(sun.tt_sec, extra):.3f}')

    # 2단계 없이, 연습용 목·금·일까지 한 모델에 넣고 요일 피처로 직접 배우게 하면?
    def with_dow(frame):
        dow = day_of_week(frame)
        return base_features(frame).assign(dow=dow, is_sat=(dow == 5) * 1, is_sun=(dow == 6) * 1)
    direct = pd.Series(index=sun.index, dtype=float)
    for route in sorted(sun.route_nm.unique()):
        learn = pd.concat([p_train, p_test.loc[p_test.route_nm.ne(route)]])
        part = sun.loc[sun.route_nm.eq(route)]
        direct[part.index] = fitter(lambda: [make_lgbm(), make_xgb()], with_dow)(learn, part)
    print(f'  {"요일 피처 넣은 단일 모델(2단계 없음)":30s} {mae(sun.tt_sec, direct):.3f}')


def day_pattern(p_train, p_test):
    print('\n[0] 연습용 4개 노선: 구간의 월~수 평균을 1로 놓았을 때 요일·시간대별 통행시간 비율')
    week = pd.concat([p_train, p_test])
    segment = ['route_id', 'direction', 'from_stop', 'to_stop']
    base = week.loc[week.date.isin(WEEKDAYS)].groupby(segment).tt_sec.mean().rename('base')
    ratio = week.tt_sec / week.join(base, on=segment).base
    kind = np.select([week.date.isin(WEEKDAYS), week.date.eq('2024-09-28'), week.date.eq(SUNDAY)],
                     ['평일(월~수)', '토', '일'], default='목·금')
    print(ratio.groupby([week.arrive_hour, kind]).mean().unstack().round(2).T.to_string())


def main():
    c_train, _ = load_contest()
    p_train, p_test = load_practice()
    day_pattern(p_train, p_test)
    print('1단계 예측 계산 중 ...', flush=True)
    s1 = stage1(p_train, p_test)
    experiment_c(p_train, p_test, s1)
    experiment_d(p_train, p_test, s1)
    experiment_a(c_train, p_train, p_test)
    experiment_b(c_train)


if __name__ == '__main__':
    main()

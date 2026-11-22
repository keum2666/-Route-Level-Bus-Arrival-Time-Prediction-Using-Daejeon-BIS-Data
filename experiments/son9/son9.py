"""SON9 — SON4 예측에 연습용 일요일로 배운 보정 배율을 70%만 곱함. 목·금은 SON1 그대로.

SON3와 같은 2단계 방식이고 세 가지가 다름.
1. 보정을 곱할 1단계 예측이 SON1이 아니라 SON4(SON1과 CatBoost 예측 중 작은 값)임.
2. 보정 모델의 피처가 16개에서 10개로 줄었음(기본 5개 + 구간 성격 5개).
3. 배율을 전부 적용하지 않고 70%만 적용함(배율 0.90이면 0.93으로).
   단, 회차 구간(출발·도착 정류장 이름이 같은 종점 대기 구간)은 100% 적용함.

연습용 4개 노선의 일요일 정답을 보정 모델 학습에 씀. 노선·정류장 ID는 넣지 않음.

실행:  python experiments/son9/son9.py   (검증 표 출력 후 CSV 2개 저장, 약 6분)
       submissions/SON9_submission.csv       배율 70% 적용 (제출용)
       submissions/SON9_full_submission.csv  배율 100% 적용 (비교용)
설명:  experiments/son9/son9.md
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'son3'))
from common import (SUBMISSIONS, SUNDAY, TEST_DAYS, load_contest, load_practice, mae, make_lgbm,
                    write_submission)
from son3 import MAX_CORRECT_DIST, STAGE2_PARAMS, STAGE2_SEEDS, segment_profile, stage1

STRENGTH = 0.7
BASIC = ['base', 'hour', 'dist_m', 'direction', 'stop_seq']
PROFILE = ['seg_wd_med', 'sat_ratio', 'free_ratio', 'iqr_ratio', 'speed_wd']
FEATURES = BASIC + PROFILE


def son4_base(s1):
    """1단계 예측: SON1 앙상블과 CatBoost 예측 중 작은 값(SON4 방식)."""
    return np.minimum(s1.p_act, s1.p_cat)


def features(rows, s1, train, base):
    """보정 모델 입력. base는 보정을 곱할 1단계 예측. 실험용 컬럼도 함께 만듦."""
    seg = segment_profile(train, rows)
    x = pd.DataFrame(index=rows.index)
    x['base'] = base                                   # 1단계 예측(초)
    x['hour'], x['dist_m'] = rows.arrive_hour, rows.dist_m
    x['direction'], x['stop_seq'] = rows.direction, rows.stop_seq
    x['seg_wd_med'] = seg.wd                           # 구간의 평일 중앙값
    x['sat_ratio'] = seg.sat / seg.wd                  # 토요일에 평일보다 얼마나 막히는 구간인가
    x['free_ratio'] = seg.free / seg.wd                # 한산할 때 얼마나 빨라지는 구간인가
    x['iqr_ratio'] = (seg.q75 - seg.q25) / seg.wd      # 통행시간이 얼마나 들쭉날쭉한가
    x['speed_wd'] = rows.dist_m / seg.wd               # 평일 속도(m/s)
    x['p_wd'], x['p_sat'], x['p_cat'] = s1.p_wd, s1.p_sat, s1.p_cat
    x['wd_ratio'], x['satp_ratio'] = s1.p_wd / base, s1.p_sat / base
    x['layover'] = rows.from_name.eq(rows.to_name)     # 회차 구간. 피처로는 쓰지 않고 적용 강도에만 씀
    x['son1_ratio'], x['cat_ratio'] = s1.p_act / base, s1.p_cat / base
    return x


def fit_factor(x_learn, y_learn, x_rows, columns=FEATURES, params=None, seeds=STAGE2_SEEDS):
    """목표 = 실제 ÷ 1단계 예측. 가중치를 1단계 예측으로 주면 비율의 절대오차가 초 단위 MAE와 같아짐."""
    ratio, weight = y_learn / x_learn.base, x_learn.base
    return np.mean([make_lgbm(random_state=seed, **{**STAGE2_PARAMS, **(params or {})})
                    .fit(x_learn[columns], ratio, sample_weight=weight).predict(x_rows[columns])
                    for seed in seeds], axis=0)


def apply(x, factor, strength=STRENGTH, long_fallback=None):
    """배율을 strength만큼만 적용(회차 구간은 100%). 1,500m 초과 구간은 보정하지 않음.

    회차 구간은 일요일에 대기 시간이 크게 늘어나는 것이 연습용 3개 노선에서 모두 보여 줄이지 않음.
    """
    corrected = x.base * (1 + np.where(x.layover, 1.0, strength) * (factor - 1))
    fallback = x.base if long_fallback is None else long_fallback
    return corrected.where(x.dist_m <= MAX_CORRECT_DIST, fallback)


def validate_on_practice(p_train, p_test, s1):
    """연습용 노선 하나를 숨기고 나머지 3개 노선의 일요일로 보정을 배워 숨긴 노선을 채점."""
    sun = p_test.loc[p_test.date.eq(SUNDAY)]
    s1_sun = s1.loc[sun.index]
    x = features(sun, s1_sun, p_train, son4_base(s1_sun))
    factor = pd.Series(index=sun.index, dtype=float)
    for route in sorted(sun.route_nm.unique()):
        hold = sun.route_nm.eq(route).to_numpy()
        factor[hold] = fit_factor(x[~hold], sun.tt_sec[~hold], x[hold])
    print(f'회차 구간: 연습용 일요일 {x.layover.sum():,}행')
    candidates = {'SON1 방식': s1_sun.p_act, 'SON2 방식(CatBoost)': s1_sun.p_cat,
                  'SON4 방식(둘 중 작은 값)': x.base,
                  'SON9 배율 100%': apply(x, factor, 1.0), f'SON9 배율 {STRENGTH:.0%}': apply(x, factor)}
    routes = sorted(sun.route_nm.unique())
    table = pd.DataFrame({name: {**{f'{r}번': mae(sun.tt_sec[sun.route_nm.eq(r)], p[sun.route_nm.eq(r)])
                                    for r in routes}, '일요일 전체': mae(sun.tt_sec, p)}
                          for name, p in candidates.items()}).T
    print('\n[검증 1] 연습용 일요일 MAE(초) — 평가 노선의 일요일 정답은 보정 학습에서 제외')
    print(table.round(3).to_string())

    full = {}
    for name, sunday_pred in candidates.items():
        pred = s1.p_act.copy()
        pred[sun.index] = sunday_pred
        full[name] = {**{TEST_DAYS[d]: mae(p_test.tt_sec[p_test.date.eq(d)], pred[p_test.date.eq(d)])
                         for d in TEST_DAYS}, '목·금·일 전체': mae(p_test.tt_sec, pred)}
    print('\n[검증 2] 연습용 목·금·일 전체 MAE(초)')
    print(pd.DataFrame(full).T.round(3).to_string())
    return x, sun


def stored(name, test):
    values = pd.read_csv(SUBMISSIONS / f'{name}_submission.csv', dtype={'row_id': str})
    out = pd.Series(values.set_index('row_id').tt_sec.reindex(test.row_id).to_numpy(), index=test.index)
    assert out.notna().all()
    return out


def main():
    c_train, c_test = load_contest()
    p_train, p_test = load_practice()

    print('1단계 학습: 연습용 4개 노선 ...', flush=True)
    x_practice, p_sun = validate_on_practice(p_train, p_test, stage1(p_train, p_test))

    print('\n1단계 학습: 대회 5개 노선 ...', flush=True)
    s1 = stage1(c_train, c_test)
    c_sun = c_test.loc[c_test.date.eq(SUNDAY)]
    s1_sun = s1.loc[c_sun.index]
    x_contest = features(c_sun, s1_sun, c_train, son4_base(s1_sun))

    # 최종 보정 모델: 연습용 4개 노선의 일요일 전부로 학습해 대회 일요일에 적용
    factor = pd.Series(fit_factor(x_practice, p_sun.tt_sec, x_contest), index=c_sun.index)
    son1 = stored('SON1', c_test)                 # 목·금: 실제로 제출했던 SON1 값
    outputs = {}
    for name, strength in [('SON9', STRENGTH), ('SON9_full', 1.0)]:
        prediction = son1.copy()
        prediction[c_sun.index] = apply(x_contest, factor, strength)
        outputs[name] = prediction

    route = c_sun.route_nm
    check = pd.DataFrame({
        '일요일 SON1 평균': s1_sun.p_act.groupby(route).mean(),
        '일요일 SON4식 평균': x_contest.base.groupby(route).mean(),
        'SON9 평균': outputs['SON9'][c_sun.index].groupby(route).mean(),
        'SON9 100% 평균': outputs['SON9_full'][c_sun.index].groupby(route).mean(),
        '배율 중앙값(100%)': factor.groupby(route).median(),
    })
    print('\n[적용 확인] 대회 노선 일요일(초)')
    print(check.round(3).to_string())
    print(f'배율 분포(100% 기준): 1% {factor.quantile(.01):.3f} / 중앙값 {factor.median():.3f} '
          f'/ 99% {factor.quantile(.99):.3f}')
    long_rows = x_contest.dist_m.gt(MAX_CORRECT_DIST)
    print(f'{MAX_CORRECT_DIST}m 초과라 보정하지 않은 일요일 행: {long_rows.sum():,}행 / '
          f'회차 구간(배율 100%): {x_contest.layover.sum():,}행')
    sunday = c_test.date.eq(SUNDAY)
    for other in ['SON3', 'SON4']:
        diff = (outputs['SON9'] - stored(other, c_test)).abs()[sunday]
        print(f'{other} 제출값과 SON9의 일요일 평균 차이: {diff.mean():.2f}초')
    print(f'목·금 SON1 유지: {(~sunday).sum():,}행 / 일요일 보정: {sunday.sum():,}행')
    for name, prediction in outputs.items():
        write_submission(c_test, prediction, name, overwrite=True)


if __name__ == '__main__':
    main()

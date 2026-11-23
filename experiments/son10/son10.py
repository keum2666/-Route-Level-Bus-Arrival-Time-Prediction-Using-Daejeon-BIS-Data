"""SON10 — 목·금은 SON8 예측, 일요일은 SON9 보정 모델에 피처 1개(seg_base)를 더해 다시 학습.

일요일: SON9와 같은 2단계 방식. 보정 모델 피처가 10개에서 11개로 늘었음.
        seg_base = 구간의 평일 중앙값 ÷ 1단계 예측. "1단계 예측이 그 구간의 평소 시간보다
        얼마나 길게/짧게 나왔는지"를 보정 모델에 알려 줌.
목·금:  SON8 제출값(SON6 75% + 구간·시간대 통계 피처를 넣은 CatBoost 25%)을 그대로 씀.

연습용 4개 노선의 일요일 정답을 보정 모델 학습에 씀. 노선·정류장 ID는 넣지 않음.

실행:  python experiments/son10/son10.py   (검증 표 출력 후 submissions/SON10_submission.csv 저장, 약 6분)
설명:  experiments/son10/son10.md
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'son3'))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'son9'))
from common import SUNDAY, load_contest, load_practice, mae, write_submission
from son3 import MAX_CORRECT_DIST, stage1
from son9 import FEATURES as SON9_FEATURES
from son9 import STRENGTH, apply, fit_factor, son4_base, stored
from son9 import features as son9_features

FEATURES = SON9_FEATURES + ['seg_base']
FACTOR_RANGE = (0.3, 3.0)   # 배율이 이 범위를 벗어나면 잘라 냄(음수·극단값 방지)


def features(rows, s1, train):
    x = son9_features(rows, s1, train, son4_base(s1))
    x['seg_base'] = x.seg_wd_med / x.base      # 구간의 평일 중앙값 ÷ 1단계 예측
    return x


def validate_on_practice(p_train, p_test, s1):
    """연습용 노선 하나를 숨기고 나머지 3개 노선의 일요일로 보정을 배워 숨긴 노선을 채점."""
    sun = p_test.loc[p_test.date.eq(SUNDAY)]
    x = features(sun, s1.loc[sun.index], p_train)
    routes = sorted(sun.route_nm.unique())
    predictions = {'SON4 방식(보정 없음)': x.base}
    for name, columns in [('SON9(10개)', SON9_FEATURES), ('SON10(11개)', FEATURES)]:
        factor = pd.Series(index=sun.index, dtype=float)
        for route in routes:
            hold = sun.route_nm.eq(route).to_numpy()
            factor[hold] = fit_factor(x[~hold], sun.tt_sec[~hold], x[hold], columns=columns)
        predictions[name] = apply(x, factor.clip(*FACTOR_RANGE))
    table = pd.DataFrame({name: {**{f'{r}번': mae(sun.tt_sec[sun.route_nm.eq(r)], p[sun.route_nm.eq(r)])
                                    for r in routes}, '일요일 전체': mae(sun.tt_sec, p)}
                          for name, p in predictions.items()}).T
    print('\n[검증] 연습용 일요일 MAE(초) — 평가 노선의 일요일 정답은 보정 학습에서 제외')
    print(table.round(3).to_string())
    return x, sun


def main():
    c_train, c_test = load_contest()
    p_train, p_test = load_practice()

    print('1단계 학습: 연습용 4개 노선 ...', flush=True)
    x_practice, p_sun = validate_on_practice(p_train, p_test, stage1(p_train, p_test))

    print('\n1단계 학습: 대회 5개 노선 ...', flush=True)
    s1 = stage1(c_train, c_test)
    c_sun = c_test.loc[c_test.date.eq(SUNDAY)]
    x_contest = features(c_sun, s1.loc[c_sun.index], c_train)

    # 최종 보정 모델: 연습용 4개 노선의 일요일 전부로 학습해 대회 일요일에 적용
    factor = pd.Series(fit_factor(x_practice, p_sun.tt_sec, x_contest, columns=FEATURES), index=c_sun.index)
    outside = (factor.lt(FACTOR_RANGE[0]) | factor.gt(FACTOR_RANGE[1]))
    print(f'배율이 범위 밖이라 잘라 낸 행: {outside.sum():,}행')
    factor = factor.clip(*FACTOR_RANGE)
    sunday_pred = apply(x_contest, factor)
    prediction = stored('SON8', c_test)            # 목·금: SON8 제출값
    prediction[c_sun.index] = sunday_pred

    son9 = stored('SON9', c_test)[c_sun.index]
    check = pd.DataFrame({'SON4식 평균': x_contest.base.groupby(c_sun.route_nm).mean(),
                          'SON9 평균': son9.groupby(c_sun.route_nm).mean(),
                          'SON10 평균': sunday_pred.groupby(c_sun.route_nm).mean(),
                          '배율 중앙값': factor.groupby(c_sun.route_nm).median()})
    print('\n[적용 확인] 대회 노선 일요일(초)')
    print(check.round(3).to_string())
    print(f'배율 분포: 1% {factor.quantile(.01):.3f} / 중앙값 {factor.median():.3f} / 99% {factor.quantile(.99):.3f}')
    print(f'SON9 제출값과 일요일 평균 차이: {(sunday_pred - son9).abs().mean():.2f}초')
    lay = x_contest.layover
    print(f'회차 구간 {lay.sum():,}행 평균: SON9 {son9[lay].mean():.1f}초 / SON10 {sunday_pred[lay].mean():.1f}초')
    print(f'{MAX_CORRECT_DIST}m 초과라 보정하지 않은 일요일 행: {x_contest.dist_m.gt(MAX_CORRECT_DIST).sum():,}행 '
          f'/ 보정 강도 {STRENGTH:.0%}(회차 구간 100%)')
    print(f'목·금 SON8: {len(c_test) - len(c_sun):,}행 / 일요일 보정: {len(c_sun):,}행')
    write_submission(c_test, prediction, 'SON10', overwrite=True)


if __name__ == '__main__':
    main()

"""SON3 — 일요일 보정 모델. 목·금은 SON1 그대로, 일요일은 2단계로 예측.

1단계: 노선 안에서 배우는 모델(SON1 앙상블, SON2 CatBoost). 학습일에 일요일이 없어
       일요일 행도 '주말=토요일'처럼 예측함.
2단계: 연습용 4개 노선의 일요일(정답 있음)에서 "1단계 예측 대비 실제가 몇 배였는지"를
       LightGBM으로 학습해, 대회 노선 일요일의 1단계 예측에 곱함.
       노선·정류장 ID는 넣지 않고 구간의 성격을 나타내는 숫자만 넣어 다른 노선에 옮겨 쓸 수 있게 함.

실행:  python experiments/son3/son3.py   (검증 표 출력 후 submissions/SON3_submission.csv 저장, 약 5분)
설명:  experiments/son3/son3.md
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import (SEGMENT, SUBMISSIONS, SUNDAY, TEST_DAYS, day_of_week, fit_son1, load_contest,
                    load_practice, mae, make_lgbm, predict_catboost, write_submission)

STAGE2_SEEDS = range(5)
STAGE2_PARAMS = dict(n_estimators=300, learning_rate=.03, num_leaves=15, min_child_samples=200)
FREE_FLOW_HOURS = [5, 6, 21, 22, 23]
# 연습용 노선은 정류장 간 거리가 최대 2.2km이고 1.5km 초과 구간은 일요일 행의 0.7%뿐임.
# 그보다 긴 구간(대회 B1의 10km대 고속 구간 등)은 보정을 검증할 수 없어 1단계 예측을 그대로 씀.
MAX_CORRECT_DIST = 1500

# 2단계 피처 묶음. 뒤로 갈수록 누적해서 넣으며 효과를 확인함(son3.md 3절)
FEATURE_GROUPS = {
    '기본': ['p1', 'hour', 'dist_m', 'direction', 'stop_seq'],
    '구간 성격': ['seg_wd_med', 'sat_ratio', 'free_ratio', 'iqr_ratio', 'speed_wd'],
    '평일·토요일 가정 예측': ['p_wd', 'p_sat', 'wd_ratio', 'satp_ratio'],
    'CatBoost 예측': ['p_cat', 'cat_ratio'],
}
STAGE2_FEATURES = [f for group in FEATURE_GROUPS.values() for f in group]


# ---------------------------------------------------------------- 1단계
def stage1(train, test):
    """test 각 행의 1단계 예측 4종. 모두 train(월·화·수·토)만으로 학습함."""
    predict = fit_son1(train)
    return pd.DataFrame({
        'p_act': predict(test),                 # SON1 그대로(일요일은 주말=1, 일요일 배차)
        'p_wd': predict(test, 'weekday'),       # 같은 구간·시간대가 평일이었다면
        'p_sat': predict(test, 'saturday'),     # 토요일이었다면
        'p_cat': predict_catboost(train, test),  # SON2의 CatBoost
    }, index=test.index)


# ---------------------------------------------------------------- 2단계
def segment_profile(train, rows):
    """학습일(월·화·수·토) 정답으로 계산한 구간별 성격. rows와 같은 순서로 돌려줌."""
    dow = day_of_week(train)
    weekday, saturday = train.loc[dow < 5], train.loc[dow == 5]
    free = train.loc[train.arrive_hour.isin(FREE_FLOW_HOURS)]
    stats = {
        'wd': weekday.groupby(SEGMENT).tt_sec.median(),      # 평일 중앙값
        'sat': saturday.groupby(SEGMENT).tt_sec.median(),    # 토요일 중앙값
        'free': free.groupby(SEGMENT).tt_sec.median(),       # 한산한 시간대(새벽·심야) 중앙값
        'q25': weekday.groupby(SEGMENT).tt_sec.quantile(.25),
        'q75': weekday.groupby(SEGMENT).tt_sec.quantile(.75),
    }
    out = rows[SEGMENT]
    for name, series in stats.items():
        out = out.join(series.rename(name), on=SEGMENT)
    return out.drop(columns=SEGMENT)


def stage2_features(rows, s1, train):
    seg = segment_profile(train, rows)
    x = pd.DataFrame(index=rows.index)
    x['p1'] = s1.p_act
    x['hour'] = rows.arrive_hour
    x['dist_m'] = rows.dist_m
    x['direction'] = rows.direction
    x['stop_seq'] = rows.stop_seq
    x['seg_wd_med'] = seg.wd
    x['sat_ratio'] = seg.sat / seg.wd             # 토요일에 평일보다 얼마나 느린 구간인가
    x['free_ratio'] = seg.free / seg.wd           # 한산할 때 얼마나 빨라지는 구간인가(혼잡 여지)
    x['iqr_ratio'] = (seg.q75 - seg.q25) / seg.wd  # 통행시간이 얼마나 들쭉날쭉한가
    x['speed_wd'] = rows.dist_m / seg.wd          # 평일 평균 속도(m/s)
    x['p_wd'] = s1.p_wd
    x['p_sat'] = s1.p_sat
    x['wd_ratio'] = s1.p_wd / s1.p_act
    x['satp_ratio'] = s1.p_sat / s1.p_act
    x['p_cat'] = s1.p_cat
    x['cat_ratio'] = s1.p_cat / s1.p_act
    return x[STAGE2_FEATURES]


def fit_predict_stage2(x_learn, y_learn, x_rows, features=STAGE2_FEATURES):
    """목표 = 실제 / 1단계 예측. 가중치를 1단계 예측으로 주면 비율의 절대오차가 초 단위 MAE와 같아짐."""
    ratio, weight = y_learn / x_learn.p1, x_learn.p1
    factors = [make_lgbm(random_state=seed, **STAGE2_PARAMS)
               .fit(x_learn[features], ratio, sample_weight=weight).predict(x_rows[features])
               for seed in STAGE2_SEEDS]
    return x_rows.p1.to_numpy() * np.mean(factors, axis=0)


def apply_guard(corrected, x_rows):
    """긴 구간은 보정하지 않고 1단계 예측(p1)을 유지."""
    return np.where(x_rows.dist_m.to_numpy() > MAX_CORRECT_DIST, x_rows.p1.to_numpy(), corrected)


# ---------------------------------------------------------------- 검증
def validate_on_practice(p_train, p_test, s1):
    """연습용 노선 하나를 '일요일 정답이 없는 대회 노선'처럼 숨기고 나머지 3개 노선으로 보정을 배움."""
    sun = p_test.loc[p_test.date.eq(SUNDAY)]
    x = stage2_features(sun, s1.loc[sun.index], p_train)
    routes = sorted(sun.route_nm.unique())

    def held_out(features):
        pred = pd.Series(index=sun.index, dtype=float)
        for route in routes:
            hold = sun.route_nm.eq(route)
            pred[hold] = fit_predict_stage2(x[~hold], sun.tt_sec[~hold], x[hold], features)
        return pred

    unguarded = held_out(STAGE2_FEATURES)
    son3 = pd.Series(apply_guard(unguarded, x), index=sun.index)
    candidates = {'SON1 방식(LGBM+XGB)': s1.p_act[sun.index],
                  'SON2 방식(CatBoost)': s1.p_cat[sun.index],
                  'SON3(2단계 보정)': son3}
    table = pd.DataFrame({name: {**{f'{r}번': mae(sun.tt_sec[sun.route_nm.eq(r)], p[sun.route_nm.eq(r)])
                                    for r in routes}, '일요일 전체': mae(sun.tt_sec, p)}
                          for name, p in candidates.items()}).T
    print('\n[검증 1] 연습용 일요일 MAE(초) — 평가 노선의 일요일 정답은 2단계 학습에서 제외')
    print(table.round(3).to_string())

    print('\n[검증 2] 연습용 목·금·일 전체 MAE(초) — 대회 test와 같은 요일 구성')
    full = {}
    for name, sunday_pred in candidates.items():
        pred = s1.p_act.copy()
        pred[sun.index] = sunday_pred
        full[name] = {**{TEST_DAYS[d]: mae(p_test.tt_sec[p_test.date.eq(d)], pred[p_test.date.eq(d)])
                         for d in TEST_DAYS}, '목·금·일 전체': mae(p_test.tt_sec, pred)}
    print(pd.DataFrame(full).T.round(3).to_string())

    print('\n[검증 3] 2단계 피처 묶음을 하나씩 더했을 때 연습용 일요일 MAE(초)')
    used = []
    for group, columns in FEATURE_GROUPS.items():
        used += columns
        print(f'  + {group:14s} (누적 {len(used):2d}개) {mae(sun.tt_sec, held_out(list(used))):.3f}')

    hourly = pd.DataFrame({'1단계': s1.p_act[sun.index] - sun.tt_sec, 'SON3': son3 - sun.tt_sec})
    hourly = hourly.groupby(sun.arrive_hour).median()
    print('\n[검증 4] 연습용 일요일 시간대별 치우침(예측−실제의 중앙값, 초). 0에 가까울수록 좋음')
    print(hourly.round(1).T.to_string())

    bins = pd.cut(sun.dist_m, [0, 300, 600, 1000, MAX_CORRECT_DIST, 2200])
    by_dist = pd.DataFrame({
        '행 수': sun.groupby(bins).size(),
        '1단계 MAE': (s1.p_act[sun.index] - sun.tt_sec).abs().groupby(bins).mean(),
        '보정 MAE': (unguarded - sun.tt_sec).abs().groupby(bins).mean(),
    })
    print(f'\n[검증 5] 구간 거리(m)별 연습용 일요일 MAE — {MAX_CORRECT_DIST}m 초과는 보정하지 않는 근거')
    print(by_dist.round(3).to_string())
    return x, sun


def main():
    c_train, c_test = load_contest()
    p_train, p_test = load_practice()

    print('1단계 학습: 연습용 4개 노선 ...', flush=True)
    s1_practice = stage1(p_train, p_test)
    x_practice, p_sun = validate_on_practice(p_train, p_test, s1_practice)

    print('\n1단계 학습: 대회 5개 노선 ...', flush=True)
    s1_contest = stage1(c_train, c_test)
    c_sun = c_test.loc[c_test.date.eq(SUNDAY)]
    x_contest = stage2_features(c_sun, s1_contest.loc[c_sun.index], c_train)

    # 최종 2단계: 연습용 4개 노선의 일요일 전부로 학습해 대회 일요일에 적용
    sunday_pred = apply_guard(fit_predict_stage2(x_practice, p_sun.tt_sec, x_contest), x_contest)
    # 목·금: 실제로 제출했던 SON1 파일의 값을 그대로 씀(SON2와 같은 방식). 파일이 없으면 다시 계산한 값
    son1_path = SUBMISSIONS / 'SON1_submission.csv'
    if son1_path.is_file():
        son1 = pd.read_csv(son1_path, dtype={'row_id': str}).set_index('row_id').tt_sec
        prediction = pd.Series(son1.reindex(c_test.row_id).to_numpy(), index=c_test.index)
        assert prediction.notna().all()
    else:
        prediction = s1_contest.p_act.round(1)
    prediction[c_sun.index] = sunday_pred

    factor = pd.Series(sunday_pred / x_contest.p1.to_numpy(), index=c_sun.index)
    check = pd.DataFrame({
        '토요일 실제 평균': c_train.loc[c_train.date.eq('2024-09-28')].groupby('route_nm').tt_sec.mean(),
        '일요일 1단계 평균': x_contest.p1.groupby(c_sun.route_nm).mean(),
        '일요일 SON3 평균': pd.Series(sunday_pred, index=c_sun.index).groupby(c_sun.route_nm).mean(),
        '보정 배율 중앙값': factor.groupby(c_sun.route_nm).median(),
    })
    print('\n[적용 확인] 대회 노선 일요일 보정 결과(초)')
    print(check.round(3).to_string())
    print(f'보정 배율 분포: 1% {factor.quantile(.01):.3f} / 중앙값 {factor.median():.3f} '
          f'/ 99% {factor.quantile(.99):.3f}')
    long_rows = x_contest.dist_m.gt(MAX_CORRECT_DIST)
    print(f'{MAX_CORRECT_DIST}m 초과라 보정하지 않은 일요일 행: {long_rows.sum():,}행 '
          f'({long_rows.groupby(c_sun.route_nm).sum().to_dict()})')
    print(f'목·금 SON1 유지: {len(c_test) - len(c_sun):,}행 / 일요일 2단계 보정: {len(c_sun):,}행')
    write_submission(c_test, prediction, 'SON3', overwrite=True)


if __name__ == '__main__':
    main()

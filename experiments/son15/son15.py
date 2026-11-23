"""SON15 — SON14-4(퍼블릭 24.219)에서 목·금 섞기를 단순화하고, 일요일 1단계에도 '몇 분쯤'을 넣음.

목·금: LightGBM + XGBoost 평균만(SON1 피처 19개 + TIME_COL). SON14-4의 CatBoost 15%와 회차 구간 중앙값 50%는 뺌.
       frac_hour2가 들어간 LightGBM·XGBoost가 시간 정보 없는 CatBoost보다 훨씬 좋아져, 섞으면 오히려 나빠짐
       (son15_blend.py). 회차 구간도 '몇 분에 도착했나'로 대기시간을 모델이 직접 맞춤.
일요일: SON12 방식 그대로이되, 1단계 SON1(LightGBM 788 + XGBoost 881)에 frac_hour2를 더함
       (1단계 = min(SON1, CatBoost)). 보정 모델은 연습용 일요일로 다시 학습(son15_sunday2.py).
실행: python experiments/son15/son15.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (ROOT / 'experiments' / 'son12', ROOT / 'experiments' / 'son14', ROOT / 'experiments', HERE):
    sys.path.insert(0, str(p))
import son12  # noqa: E402
from son11 import SUNDAY, read_frames  # noqa: E402
from common import as_category, base_features, make_lgbm, make_xgb, write_submission, load_contest  # noqa: E402
from son14_minute2 import minute2_features  # noqa: E402
from son15_sunday2 import son1_frac  # noqa: E402

# son15_final_check.py: 대회 평일 3-fold 23.137 (SON14-4 제출 구성 23.210), 연습용 목·금 26.061 (26.096)
TIME_COL = 'frac_mid2'      # 구간 중간 시각 = frac_hour2 + 예상 소요 초 ÷ 2
LGB_KW = {'min_child_samples': 5}
XGB_KW = {'max_depth': 8}


def thu_fri(train, rows):
    xl = base_features(train).join(minute2_features(train, train)[[TIME_COL]])
    xr = base_features(rows).join(minute2_features(train, rows)[[TIME_COL]])
    a, b = as_category(xl, xr)
    return np.mean([make_lgbm(**LGB_KW).fit(a, train.tt_sec).predict(b),
                    make_xgb(**XGB_KW).fit(a, train.tt_sec).predict(b)], axis=0)


def sunday(train, test, prior):
    """SON12 일요일과 같은 보정. 1단계 SON1만 frac_hour2를 넣은 모델로 바꿈(연습용·대회 모두)."""
    p_train, p_test = read_frames(ROOT / 'data' / 'practice', True)
    son12.predict_son1 = son1_frac
    p_sunday, px = son12.practice_inputs(p_train, p_test)
    sun = test.date.eq(SUNDAY)
    rows = test.loc[sun]
    son1 = pd.Series(son1_frac(train, rows), index=rows.index)
    cat = prior['SON2'].loc[sun]
    base = pd.Series(np.minimum(son1, cat), index=rows.index)
    inputs = son12.make_features(train, rows, base, son1, cat)
    log_t, sec_t = son12.model_predictions(px, p_sunday.tt_sec, inputs)
    return son12.blend(prior['SON10'].loc[sun], log_t, sec_t, inputs).clip(lower=0), sun


def main():
    _, _, train, test, sample, prior = son12.read_inputs(ROOT / 'data' / 'practice', ROOT / 'data' / 'final',
                                                          ROOT / 'submissions')
    pred = pd.Series(np.nan, index=test.index)
    sun_pred, sun = sunday(train, test, prior)
    pred.loc[sun] = sun_pred
    weekday = ~sun
    pred.loc[weekday] = thu_fri(train, test.loc[weekday])
    assert pred.notna().all()
    print(f'목·금 {weekday.sum():,}행 / 일요일 {sun.sum():,}행')
    contest_train, contest_test = load_contest()
    order = contest_test.row_id.map(dict(zip(test.row_id, pred.to_numpy())))
    write_submission(contest_test, order.to_numpy(), 'SON15')


if __name__ == '__main__':
    main()

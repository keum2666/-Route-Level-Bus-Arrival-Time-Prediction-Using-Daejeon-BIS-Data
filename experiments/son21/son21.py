"""SON21 제출 CSV. 목·금은 SON18 그대로. 일요일 보정 섞기를 SON20(0.2 SON10 + 0.4 로그 LightGBM + 0.4 초 CatBoost)에서
0 SON10 + 0.375 로그 LightGBM + 0.5 초 CatBoost(SON10 피처) + 0.125 초 CatBoost(입력 전부)로. 세 보정 모두 90% 적용(회차 100%).
1,500m 넘는 구간은 이전처럼 SON10 제출값. 연습 일요일 노선 하나씩 빼고 27.184 → 27.151(son21_sunday.py).
실행: python experiments/son21/son21.py [--overwrite]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (ROOT / 'experiments' / 'son11', ROOT / 'experiments' / 'son12', ROOT / 'experiments' / 'son14',
          ROOT / 'experiments' / 'son15', ROOT / 'experiments' / 'son18', ROOT / 'experiments', HERE):
    sys.path.insert(0, str(p))
import son11  # noqa: E402
import son12  # noqa: E402
from catboost import CatBoostRegressor  # noqa: E402
from common import load_contest, write_submission  # noqa: E402
from son11 import MAX_CORRECT_DIST, SUNDAY, read_frames  # noqa: E402
from son15_sunday import son1_frac  # noqa: E402
from son18_sunday import NAME_COLS, name_features  # noqa: E402

STRENGTH = 0.9
W_LOG, W_SEC, W_ALL = 0.375, 0.5, 0.125


def cat_all_factor(px, y, inputs):
    m = CatBoostRegressor(iterations=450, depth=5, learning_rate=0.035, loss_function='MAE', thread_count=8,
                          random_seed=0, verbose=False, allow_writing_files=False)
    pred = m.fit(px[son12.COLUMNS], y - px.base).predict(inputs[son12.COLUMNS])
    return np.clip(1 + pred / inputs.base.clip(lower=5), 0.3, 3.0)


def sunday21(train, test, prior):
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
    all_t = son12.apply_son9(inputs, cat_all_factor(px, p_sunday.tt_sec, inputs))
    mixed = W_LOG * log_t + W_SEC * sec_t + W_ALL * all_t
    pred = mixed.where(inputs.dist_m.le(MAX_CORRECT_DIST), prior['SON10'].loc[sun])
    return pred.clip(lower=0), sun


def main():
    _, _, train, test, sample, prior = son12.read_inputs(ROOT / 'data' / 'practice', ROOT / 'data' / 'final',
                                                          ROOT / 'submissions')
    original_make, original_cols, original_apply = son12.make_features, list(son12.COLUMNS), son12.apply_son9
    son12.make_features = lambda t, r, b, s, c: original_make(t, r, b, s, c).join(name_features(r))
    son12.COLUMNS[:] = original_cols + NAME_COLS
    son12.apply_son9 = lambda x, f: son11.apply_son9(x, f, strength=STRENGTH)
    sun_pred, sun = sunday21(train, test, prior)
    son12.make_features, son12.COLUMNS[:], son12.apply_son9 = original_make, original_cols, original_apply

    prev = pd.read_csv(ROOT / 'submissions' / 'SON20_submission.csv').set_index('row_id').tt_sec
    pred = pd.Series(prev.loc[test.row_id].to_numpy(), index=test.index)
    pred.loc[sun] = sun_pred
    d = (pred - prev.loc[test.row_id].to_numpy()).abs()
    print(f'SON20 대비 일요일 평균 {d[sun].mean():.2f}초, 최대 {d[sun].max():.1f}초 | 목·금 차이 최대 {d[~sun].max():.1f}초')
    _, contest_test = load_contest()
    order = contest_test.row_id.map(dict(zip(test.row_id, pred.to_numpy())))
    write_submission(contest_test, order.to_numpy(), 'SON21', overwrite='--overwrite' in sys.argv)


if __name__ == '__main__':
    main()

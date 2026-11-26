"""SON20 제출 CSV. 목·금은 SON18 그대로. 일요일은 SON19(로그 LightGBM·초 CatBoost 배율 90% 적용)에서
세 보정을 섞는 비율을 0.25 : 0.5 : 0.25 대신 0.2 : 0.4 : 0.4(SON10 : 로그 LightGBM : 초 CatBoost)로.
연습 일요일 노선 하나씩 빼고 27.222 → 27.184.
실행: python experiments/son20/son20.py [--overwrite]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (ROOT / 'experiments' / 'son11', ROOT / 'experiments' / 'son12', ROOT / 'experiments' / 'son14',
          ROOT / 'experiments' / 'son15', ROOT / 'experiments' / 'son18', ROOT / 'experiments' / 'son19', ROOT / 'experiments', HERE):
    sys.path.insert(0, str(p))
import son11  # noqa: E402
import son12  # noqa: E402
from common import load_contest, write_submission  # noqa: E402
from son15_sunday import sunday  # noqa: E402
from son18_sunday import NAME_COLS, name_features  # noqa: E402

STRENGTH19 = 0.9
BLEND20 = (0.2, 0.4, 0.4)


def main():
    _, _, train, test, sample, prior = son12.read_inputs(ROOT / 'data' / 'practice', ROOT / 'data' / 'final',
                                                          ROOT / 'submissions')
    original_make, original_cols, original_apply = son12.make_features, list(son12.COLUMNS), son12.apply_son9
    son12.make_features = lambda t, r, b, s, c: original_make(t, r, b, s, c).join(name_features(r))
    son12.COLUMNS[:] = original_cols + NAME_COLS
    son12.apply_son9 = lambda x, f: son11.apply_son9(x, f, strength=STRENGTH19)   # model_predictions 안의 두 보정만
    original_blend, son12.BLEND = son12.BLEND, BLEND20
    sun_pred, sun = sunday(train, test, prior)
    son12.make_features, son12.COLUMNS[:], son12.apply_son9 = original_make, original_cols, original_apply
    son12.BLEND = original_blend

    son18 = pd.read_csv(ROOT / 'submissions' / 'SON18_submission.csv').set_index('row_id').tt_sec
    pred = pd.Series(son18.loc[test.row_id].to_numpy(), index=test.index)
    pred.loc[sun] = sun_pred
    d = (pred - son18.loc[test.row_id].to_numpy()).abs()
    print(f'일요일 {sun.sum():,}행 바뀜: 평균 {d[sun].mean():.2f}초, 최대 {d[sun].max():.1f}초 | 목·금 차이 최대 {d[~sun].max():.1f}초')
    _, contest_test = load_contest()
    order = contest_test.row_id.map(dict(zip(test.row_id, pred.to_numpy())))
    write_submission(contest_test, order.to_numpy(), 'SON20', overwrite='--overwrite' in sys.argv)


if __name__ == '__main__':
    main()

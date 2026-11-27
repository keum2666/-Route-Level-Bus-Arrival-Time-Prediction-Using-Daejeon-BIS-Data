"""SON22 제출 CSV.
목·금: SON18 스태킹(51개 편차 + 시 경계 블록)의 메타 입력에 차량 하루 순서 피처(son22_stack.seq) + 시 블록 위치 피처
(son22_stack2.block2) 추가. 대회 평일 3-fold 22.762 → 22.690, 연습 목·금 25.694 → 25.616.
일요일: SON21과 같은 보정·섞기(0.375 로그 LightGBM + 0.5 초 CatBoost + 0.125 초 CatBoost 전부, 90%)에서 보정 모델 입력에
차량 하루 피처 6개(son22_block.VEH) 추가. 연습 일요일 노선 하나씩 빼고 27.151 → 27.112(4개 노선 모두 개선).
실행: python experiments/son22/son22.py [--overwrite]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in ('son11', 'son12', 'son14', 'son15', 'son16', 'son17', 'son18', 'son19', 'son21'):
    sys.path.insert(0, str(ROOT / 'experiments' / p))
sys.path.insert(0, str(ROOT / 'experiments'))
sys.path.insert(0, str(HERE))
import son11  # noqa: E402
import son12  # noqa: E402
import son18  # noqa: E402
import son21  # noqa: E402
from common import load_contest, write_submission  # noqa: E402
from son18_sunday import NAME_COLS, name_features  # noqa: E402
from son22_block import VEH, vehicle_features  # noqa: E402
from son22_stack import seq  # noqa: E402
from son22_stack2 import block2  # noqa: E402

_with_block = son18.with_block


def with_more(X, rows):
    X = _with_block(X, rows)
    avg = X.avg18.to_numpy()
    return pd.concat([X, seq(rows, avg), block2(rows, avg)], axis=1)


def main():
    _, _, train, test, sample, prior = son12.read_inputs(ROOT / 'data' / 'practice', ROOT / 'data' / 'final',
                                                          ROOT / 'submissions')
    sun = test.date.eq(son11.SUNDAY)
    son18.with_block = with_more
    weekday = son18.thu_fri(test.loc[~sun])
    son18.with_block = _with_block

    original_make, original_cols, original_apply = son12.make_features, list(son12.COLUMNS), son12.apply_son9
    son12.make_features = lambda t, r, b, s, c: (original_make(t, r, b, s, c).join(name_features(r))
                                                 .join(vehicle_features(r, np.asarray(b, dtype=float))))
    son12.COLUMNS[:] = original_cols + NAME_COLS + VEH
    son12.apply_son9 = lambda x, f: son11.apply_son9(x, f, strength=son21.STRENGTH)
    sun_pred, _ = son21.sunday21(train, test, prior)
    son12.make_features, son12.COLUMNS[:], son12.apply_son9 = original_make, original_cols, original_apply

    pred = pd.Series(np.nan, index=test.index)
    pred.loc[~sun] = weekday
    pred.loc[sun] = sun_pred
    assert pred.notna().all()
    prev = pd.read_csv(ROOT / 'submissions' / 'SON21_submission.csv').set_index('row_id').tt_sec
    d = (pred - prev.loc[test.row_id].to_numpy()).abs()
    print(f'SON21 대비 목·금 평균 {d[~sun].mean():.2f}초(최대 {d[~sun].max():.1f}) | 일요일 평균 {d[sun].mean():.2f}초(최대 {d[sun].max():.1f})')
    _, contest_test = load_contest()
    order = contest_test.row_id.map(dict(zip(test.row_id, pred.to_numpy())))
    write_submission(contest_test, order.to_numpy(), 'SON22', overwrite='--overwrite' in sys.argv)


if __name__ == '__main__':
    main()

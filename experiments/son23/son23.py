"""SON23 제출 CSV. 목·금은 SON22 그대로.
일요일 = 0.5 × SON22 일요일 + 0.5 × (1단계 SON1 부분을 차량 순서 모델 s_seq_noveh로 바꾼 같은 보정).
연습 일요일 노선 하나씩 빼고 27.112 → 26.960(4개 노선 모두 개선, ../son22/son22_sunbase.py).
실행: python experiments/son22/son22_grid.py s_seq_noveh && python experiments/son23/son23.py [--overwrite]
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
sys.path.insert(0, str(ROOT / 'experiments' / 'son22'))
import son11  # noqa: E402
import son12  # noqa: E402
import son21  # noqa: E402
from common import load_contest, write_submission  # noqa: E402
from son18_sunday import NAME_COLS, name_features  # noqa: E402
from son22_block import VEH, vehicle_features  # noqa: E402
from son22_grid import NEW  # noqa: E402

A = 0.5


def main():
    _, _, train, test, sample, prior = son12.read_inputs(ROOT / 'data' / 'practice', ROOT / 'data' / 'final',
                                                          ROOT / 'submissions')
    sun = test.date.eq(son11.SUNDAY)
    original_make, original_cols, original_apply = son12.make_features, list(son12.COLUMNS), son12.apply_son9
    son12.make_features = lambda t, r, b, s, c: (original_make(t, r, b, s, c).join(name_features(r))
                                                 .join(vehicle_features(r, np.asarray(b, dtype=float))))
    son12.COLUMNS[:] = original_cols + NAME_COLS + VEH
    son12.apply_son9 = lambda x, f: son11.apply_son9(x, f, strength=son21.STRENGTH)
    son21.son1_frac = lambda t, r: NEW['s_seq_noveh'](t, r)
    new_sun, _ = son21.sunday21(train, test, prior)
    son12.make_features, son12.COLUMNS[:], son12.apply_son9 = original_make, original_cols, original_apply

    prev = pd.read_csv(ROOT / 'submissions' / 'SON22_submission.csv').set_index('row_id').tt_sec
    pred = pd.Series(prev.loc[test.row_id].to_numpy(), index=test.index)
    pred.loc[sun] = ((1 - A) * pred.loc[sun] + A * new_sun).round(1)
    d = (pred - prev.loc[test.row_id].to_numpy()).abs()
    print(f'SON22 대비 일요일 평균 {d[sun].mean():.2f}초(최대 {d[sun].max():.1f}) | 목·금 최대 {d[~sun].max():.1f}')
    _, contest_test = load_contest()
    order = contest_test.row_id.map(dict(zip(test.row_id, pred.to_numpy())))
    write_submission(contest_test, order.to_numpy(), 'SON23', overwrite='--overwrite' in sys.argv)


if __name__ == '__main__':
    main()

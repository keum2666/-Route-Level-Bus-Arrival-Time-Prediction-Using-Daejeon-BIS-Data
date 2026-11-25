"""SON18 — 목·금: SON17 스태킹(45개)에 1단계 모델 6개(pace, vehdir, noseg_veh, veh_seed, rdir, et_veh)를 더함. 메타 입력은 SON16처럼
14개 평균과의 차이 + 시 경계 블록 피처(son18_block.py). 일요일은 SON15 방식 보정에 정류장 이름 종류 추가(son18_sunday.py).
검증: 대회 평일 3-fold SON17 22.811 → 22.777(모델 6개) → 22.762(블록), 연습 목·금 25.746 → 25.694.
연습 일요일(노선 하나씩 빼고) 27.330 → 27.292.
실행: python experiments/son15/son15_basepreds.py && python experiments/son16/son16_basepreds.py
      && python experiments/son17/son17_basepreds.py
      && python experiments/son18/son18_basepreds.py && python experiments/son18/son18.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (ROOT / 'experiments' / 'son12', ROOT / 'experiments' / 'son14', ROOT / 'experiments' / 'son15', ROOT / 'experiments' / 'son16', ROOT / 'experiments' / 'son17',
          ROOT / 'experiments', HERE):
    sys.path.insert(0, str(p))
import son12  # noqa: E402
from common import load_contest, write_submission  # noqa: E402
from son15_basepreds import OUT as OUT15  # noqa: E402
from son15_grid import folds  # noqa: E402
from son15_stack import fit_meta  # noqa: E402
from son15_sunday import sunday  # noqa: E402
from son16_stack import NAMES as NAMES16, OUT16, meta_x  # noqa: E402
import son18_stack  # noqa: E402,F401  (meta_x가 son17·18 예측도 읽게)
from son17_basepreds import ADDED as ADDED17  # noqa: E402
from son17_grid import OUT as OUT17  # noqa: E402
from son18_basepreds import ADDED  # noqa: E402
from son18_grid import OUT as OUT18  # noqa: E402
from son18_block import block_features  # noqa: E402
from son18_sunday import NAME_COLS, name_features  # noqa: E402

NAMES = NAMES16 + ADDED17 + ADDED

META_FOLDS = ['mon', 'tue', 'wed', 'prac']


def test_pred(name):
    for d in (OUT18, OUT17, OUT16, OUT15):
        if (d / f'{name}_test.npy').exists():
            return np.load(d / f'{name}_test.npy')
    raise FileNotFoundError(name)


def with_block(X, rows):
    """메타 입력에 시 경계 블록 피처(son18_block.py) 추가."""
    b = block_features(rows, X.avg18.to_numpy()).reset_index(drop=True)
    return pd.concat([X.reset_index(drop=True), b], axis=1)


def thu_fri(rows):
    for d in (OUT15, OUT16, OUT17, OUT18):
        assert (np.load(d / 'row_id.npy', allow_pickle=True) == rows.row_id.to_numpy()).all()
    vals = folds()
    X = pd.concat([with_block(meta_x(NAMES, k), vals[k][1]) for k in META_FOLDS])
    y = np.concatenate([vals[k][1].tt_sec.to_numpy() for k in META_FOLDS])
    Xs = with_block(meta_x(NAMES, None, get=test_pred), rows)
    add = np.mean([fit_meta(X, y, s).predict(Xs) for s in range(3)], axis=0)
    print('14개 평균에 더한 값: 평균', round(add.mean(), 3), '절댓값 평균', round(np.abs(add).mean(), 3))
    return np.clip(Xs.avg18.to_numpy() + add, 0, None)


def main():
    _, _, train, test, sample, prior = son12.read_inputs(ROOT / 'data' / 'practice', ROOT / 'data' / 'final',
                                                          ROOT / 'submissions')
    pred = pd.Series(np.nan, index=test.index)
    original_make, original_cols = son12.make_features, list(son12.COLUMNS)   # 일요일 보정에 정류장 이름 종류 추가
    son12.make_features = lambda t, r, b, s, c: original_make(t, r, b, s, c).join(name_features(r))
    son12.COLUMNS[:] = original_cols + NAME_COLS
    sun_pred, sun = sunday(train, test, prior)
    son12.make_features, son12.COLUMNS[:] = original_make, original_cols
    pred.loc[sun] = sun_pred
    weekday = ~sun
    pred.loc[weekday] = thu_fri(test.loc[weekday])
    assert pred.notna().all()
    print(f'목·금 {weekday.sum():,}행 / 일요일 {sun.sum():,}행')
    contest_train, contest_test = load_contest()
    order = contest_test.row_id.map(dict(zip(test.row_id, pred.to_numpy())))
    write_submission(contest_test, order.to_numpy(), 'SON18', overwrite='--overwrite' in sys.argv)


if __name__ == '__main__':
    main()

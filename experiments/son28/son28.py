"""SON28 제출 CSV. 목·금 = SON27 그대로.
일요일: SON25의 다섯 base 보정 각각을 한 번 더(2회차). 1회차 보정 예측으로 차량 하루 피처(vd_ratio)·1회차/base 비·
차량 시 평균 비를 만들어 보정 입력에 추가(son28_sunround2.py). 연습 일요일 노선 하나씩 빼기 26.827 → 26.779,
다섯 base 모두 각각 개선.
학습(연습 일요일) 쪽 1회차 피처는 노선 하나씩 빼기 예측(preds/sun_r12_*.npy), 대회 쪽은 대회 1회차 예측으로 계산.
실행: python experiments/son28/son28.py [--overwrite]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in ('son11', 'son12', 'son14', 'son15', 'son16', 'son17', 'son18', 'son19', 'son21', 'son22', 'son24', 'son25'):
    sys.path.insert(0, str(ROOT / 'experiments' / p))
sys.path.insert(0, str(ROOT / 'experiments'))
sys.path.insert(0, str(HERE))
import son11  # noqa: E402
import son12  # noqa: E402
import son21  # noqa: E402
import son25  # noqa: E402
from common import load_contest, write_submission  # noqa: E402
from son11 import MAX_CORRECT_DIST  # noqa: E402
from son18_sunday import NAME_COLS, name_features  # noqa: E402
from son22_block import VEH, vehicle_features  # noqa: E402
from son28_sunround2 import R2, all_bases, r2  # noqa: E402


def correct(px, y, inputs, son10):
    log_t, sec_t = son12.model_predictions(px, y, inputs)
    all_t = son12.apply_son9(inputs, son21.cat_all_factor(px, y, inputs))
    mixed = son21.W_LOG * log_t + son21.W_SEC * sec_t + son21.W_ALL * all_t
    return mixed.where(inputs.dist_m.le(MAX_CORRECT_DIST), son10).clip(lower=0)


def main():
    _, _, train, test, sample, prior = son12.read_inputs(ROOT / 'data' / 'practice', ROOT / 'data' / 'final',
                                                          ROOT / 'submissions')
    sun = test.date.eq(son11.SUNDAY)
    rows = test.loc[sun]
    son10 = prior['SON10'].loc[sun]
    craw = son25.contest_raw(train, rows)
    old_son1 = son21.son1_frac(train, rows)
    cat0 = prior['SON2'].loc[sun].to_numpy()
    s = lambda v: pd.Series(np.asarray(v, dtype=float), index=rows.index)
    cont = {'old': (old_son1, cat0, np.minimum(old_son1, cat0)),
            'seq': (craw['noveh'], cat0, np.minimum(craw['noveh'], cat0)),
            'seqcat': (craw['noveh'], craw['cat'], np.minimum(craw['noveh'], craw['cat'])),
            'mean': (craw['noveh'], craw['cat'], (np.asarray(craw['noveh']) + np.asarray(craw['cat'])) / 2),
            'veh': (craw['veh'], craw['cat'], np.minimum(craw['veh'], craw['cat']))}
    p_sunday, xs = all_bases()
    y = p_sunday.tt_sec

    original_make, original_cols, original_apply = son12.make_features, list(son12.COLUMNS), son12.apply_son9
    son12.make_features = lambda t, r, b, so, c: (original_make(t, r, b, so, c).join(name_features(r))
                                                  .join(vehicle_features(r, np.asarray(b, dtype=float))))
    son12.apply_son9 = lambda x, f: son11.apply_son9(x, f, strength=son21.STRENGTH)
    R1, R2s = [], []
    for k, (so, c, b) in cont.items():
        inputs = son12.make_features(train, rows, s(b), s(so), s(c))
        px = xs[k]
        son12.COLUMNS[:] = original_cols + NAME_COLS + VEH
        p1 = correct(px, y, inputs, son10)
        r1_prac = np.load(HERE / 'preds' / f'sun_r12_{k}.npy')[0]
        son12.COLUMNS[:] = original_cols + NAME_COLS + VEH + R2
        p2 = correct(px.join(r2(p_sunday.drop(columns='tt_sec'), px, r1_prac)), y,
                     inputs.join(r2(rows, inputs, p1.to_numpy())), son10)
        R1.append(p1.to_numpy()); R2s.append(p2.to_numpy())
        print(k, '1회차→2회차 평균 차이', round(float(np.abs(p2 - p1).mean()), 2), flush=True)
    son12.make_features, son12.COLUMNS[:], son12.apply_son9 = original_make, original_cols, original_apply

    prev = pd.read_csv(ROOT / 'submissions' / 'SON27_submission.csv').set_index('row_id').tt_sec
    pred = pd.Series(prev.loc[test.row_id].to_numpy(), index=test.index)
    r1 = np.mean(R1, axis=0)
    print('다섯 1회차 vs SON27 일요일(=SON25) 평균 차이', round(float(np.abs(np.round(r1, 1) - pred.loc[sun].to_numpy()).mean()), 3))
    pred.loc[sun] = np.round(np.mean(R2s, axis=0), 1)
    d = (pred - prev.loc[test.row_id].to_numpy()).abs()
    print(f'SON27 대비 일요일 평균 {d[sun].mean():.2f}초(최대 {d[sun].max():.1f}) | 목·금 최대 {d[~sun].max():.1f}')
    _, contest_test = load_contest()
    order = contest_test.row_id.map(dict(zip(test.row_id, pred.to_numpy())))
    write_submission(contest_test, order.to_numpy(), 'SON28', overwrite='--overwrite' in sys.argv)


if __name__ == '__main__':
    main()

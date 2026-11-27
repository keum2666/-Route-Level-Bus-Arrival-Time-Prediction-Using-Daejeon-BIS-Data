"""SON25 제출 CSV.
목·금: SON24(=SON22) 예측에서 회차 행만 0.75 × 스태킹 + 0.25 × 회차 전용 모델(../son22/son22_layover.py, 정답 있는 모든 날의
회차 행으로 학습, 연습 일요일 제외). 대회 월·화·수 하루씩 빼기 22.690 → 22.685, 연습 목·금 25.616 → 25.564(4개 모두 개선,
../son24/son24_laymix2.py).
일요일: 0.6 × SON24 일요일 + 0.2 × b_mean(base = 평균(s_seq_noveh, 순서 CatBoost)) + 0.2 × b_veh(base = min(s_seq, 순서 CatBoost))
= 다섯 base 보정 1/5씩. 연습 일요일 26.879 → 26.827(../son24/son24_bases.py).
실행: python experiments/son25/son25.py [--overwrite]
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in ('son11', 'son12', 'son14', 'son15', 'son16', 'son17', 'son18', 'son19', 'son21', 'son22', 'son24'):
    sys.path.insert(0, str(ROOT / 'experiments' / p))
sys.path.insert(0, str(ROOT / 'experiments'))
import son11  # noqa: E402
import son12  # noqa: E402
import son21  # noqa: E402
from common import SUNDAY, load_contest, write_submission  # noqa: E402
from son11 import MAX_CORRECT_DIST, read_frames  # noqa: E402
from son18_sunday import NAME_COLS, name_features  # noqa: E402
from son22_block import VEH, vehicle_features  # noqa: E402
from son22_grid import NEW  # noqa: E402
from son22_layover import fit_pred, frames, seq_features, stop_median  # noqa: E402
from son24_sunbase import cat_seq  # noqa: E402

A_LAY = 0.25
CACHE = HERE / 'preds' / 'contest_sun_raw.pkl'


def contest_raw(train, rows):
    if CACHE.exists():
        return pickle.loads(CACHE.read_bytes())
    r = {'noveh': NEW['s_seq_noveh'](train, rows), 'veh': NEW['s_seq'](train, rows), 'cat': cat_seq(train, rows)}
    CACHE.write_bytes(pickle.dumps(r))
    return r


def corrected(p_train, p_sunday, prac, train, rows, cont, base_fn, son10):
    """SON22식 보정(로그 LGB·초 Cat·초 Cat 전부 섞기, 90%)을 주어진 base로."""
    pu = p_sunday.drop(columns='tt_sec')
    s = lambda v, idx: pd.Series(np.asarray(v, dtype=float), index=idx)
    pb = s(base_fn(prac), pu.index)
    px = son12.make_features(p_train, pu, pb, s(prac['son1'], pu.index), s(prac['cat'], pu.index))
    cb = s(base_fn(cont), rows.index)
    inputs = son12.make_features(train, rows, cb, s(cont['son1'], rows.index), s(cont['cat'], rows.index))
    log_t, sec_t = son12.model_predictions(px, p_sunday.tt_sec, inputs)
    all_t = son12.apply_son9(inputs, son21.cat_all_factor(px, p_sunday.tt_sec, inputs))
    mixed = son21.W_LOG * log_t + son21.W_SEC * sec_t + son21.W_ALL * all_t
    return mixed.where(inputs.dist_m.le(MAX_CORRECT_DIST), son10).clip(lower=0)


def sunday_extra(train, test, prior):
    p_train, p_test = read_frames(ROOT / 'data' / 'practice', True)
    p_sunday = p_test.loc[p_test.date.eq(SUNDAY)]
    praw = pickle.loads((ROOT / 'experiments' / 'son24' / 'preds' / 'sun_raw.pkl').read_bytes())
    sun = test.date.eq(SUNDAY)
    rows = test.loc[sun]
    craw = contest_raw(train, rows)
    son10 = prior['SON10'].loc[sun]
    out = []
    for son1_key, base_fn in (('noveh', lambda d: (np.asarray(d['son1']) + np.asarray(d['cat'])) / 2),
                              ('veh', lambda d: np.minimum(d['son1'], d['cat']))):
        prac = {'son1': praw[son1_key], 'cat': praw['cat']}
        cont = {'son1': craw[son1_key], 'cat': craw['cat']}
        out.append(corrected(p_train, p_sunday, prac, train, rows, cont, base_fn, son10))
    return out, sun


def layover_weekday(test_rows):
    """대회 목·금 회차 행 예측: 정답 있는 모든 날(연습 일요일 제외)의 회차 행으로 학습."""
    allf = frames()
    tr = test_rows.assign(src='t', lay=test_rows.from_name.eq(test_rows.to_name))
    full = pd.concat([allf, tr], ignore_index=True)
    X = seq_features(full); X['y'] = full.tt_sec
    lay = full.lay.astype(bool)
    learn = lay & full.src.ne('t') & ~(full.src.eq('p') & full.date.eq(SUNDAY))
    hold = lay & full.src.eq('t')
    for c in ('stop_med', 'stop_q25', 'stop_q75'):
        X[c] = np.nan
    for (s, dd), _ in full[learn].groupby(['src', 'date']):
        r = learn & full.src.eq(s) & full.date.eq(dd)
        X.loc[r, ['stop_med', 'stop_q25', 'stop_q75']] = stop_median(full[learn & ~r], full[r]).to_numpy()
    X.loc[hold, ['stop_med', 'stop_q25', 'stop_q75']] = stop_median(full[learn], full[hold]).to_numpy()
    cols = [c for c in X.columns if c != 'y']
    p = fit_pred(learn, hold, X, cols)
    m = tr.lay.to_numpy()
    out = np.full(len(tr), np.nan); out[m] = p
    return out, m


def main():
    _, _, train, test, sample, prior = son12.read_inputs(ROOT / 'data' / 'practice', ROOT / 'data' / 'final',
                                                          ROOT / 'submissions')
    original_make, original_cols, original_apply = son12.make_features, list(son12.COLUMNS), son12.apply_son9
    son12.make_features = lambda t, r, b, s, c: (original_make(t, r, b, s, c).join(name_features(r))
                                                 .join(vehicle_features(r, np.asarray(b, dtype=float))))
    son12.COLUMNS[:] = original_cols + NAME_COLS + VEH
    son12.apply_son9 = lambda x, f: son11.apply_son9(x, f, strength=son21.STRENGTH)
    (p_mean, p_veh), sun = sunday_extra(train, test, prior)
    son12.make_features, son12.COLUMNS[:], son12.apply_son9 = original_make, original_cols, original_apply

    prev = pd.read_csv(ROOT / 'submissions' / 'SON24_submission.csv').set_index('row_id').tt_sec
    pred = pd.Series(prev.loc[test.row_id].to_numpy(), index=test.index)
    pred.loc[sun] = (0.6 * pred.loc[sun] + 0.2 * p_mean + 0.2 * p_veh).round(1)

    wk = test.loc[~sun]
    pl, m = layover_weekday(wk)
    w = pred.loc[~sun].to_numpy().copy()
    w[m] = np.round((1 - A_LAY) * w[m] + A_LAY * pl[m], 1)
    pred.loc[~sun] = w

    d = (pred - prev.loc[test.row_id].to_numpy()).abs()
    print(f'SON24 대비 일요일 평균 {d[sun].mean():.2f}초(최대 {d[sun].max():.1f}) | 목·금 회차 {m.sum()}행 평균 '
          f'{d[~sun].to_numpy()[m].mean():.1f}초, 나머지 최대 {d[~sun].to_numpy()[~m].max():.1f}')
    _, contest_test = load_contest()
    order = contest_test.row_id.map(dict(zip(test.row_id, pred.to_numpy())))
    write_submission(contest_test, order.to_numpy(), 'SON25', overwrite='--overwrite' in sys.argv)


if __name__ == '__main__':
    main()

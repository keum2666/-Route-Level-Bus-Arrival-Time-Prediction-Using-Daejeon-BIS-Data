"""SON28 후보: 일요일 회차 행에도 회차 전용 모델(../son22/son22_layover.py) 섞기.
SON25 일요일(다섯 base 보정 1/5씩, 연습 일요일 노선 하나씩 빼기 26.827)을 다시 만들고,
회차 모델은 정답 있는 모든 날의 회차 행(연습 일요일 제외)으로 학습해 연습 일요일 회차 행을 예측.
실행: python experiments/son28/son28_sunlay.py
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
E = HERE.parent
for p in ('son11', 'son12', 'son14', 'son15', 'son17', 'son18', 'son19', 'son21', 'son22', 'son24', ''):
    sys.path.insert(0, str(E / p) if p else str(E))
from common import SUNDAY  # noqa: E402
from son19_sunday import inputs  # noqa: E402
from son21_sunday import predict, score  # noqa: E402
from son22_block import vehicle_features  # noqa: E402
from son22_layover import fit_pred, frames, seq_features, stop_median  # noqa: E402
from son24_bases import W  # noqa: E402


def son25_val():
    s0, x0 = inputs()
    rows = s0.drop(columns='tt_sec')
    s1, x1 = pickle.loads((E / 'son22' / 'preds' / 'sunday_seqbase.pkl').read_bytes())
    s2, x2 = pickle.loads((E / 'son24' / 'preds' / 'sunday_seqcat.pkl').read_bytes())
    Cs = [np.load(E / 'son22' / 'preds' / 'sun_C_지.npy'), np.load(E / 'son22' / 'preds' / 'sun_C_새.npy'),
          np.load(E / 'son24' / 'preds' / 'sun_C_seqcat.npy')]
    ps = [predict(x.join(vehicle_features(rows, x.base.to_numpy())), C, W) for x, C in zip((x0, x1, x2), Cs)]
    pm = np.load(E / 'son24' / 'preds' / 'sun_p_mean.npy'); pv = np.load(E / 'son24' / 'preds' / 'sun_p_veh.npy')
    return s0, (sum(ps) + pm + pv) / 5


def layover_sunday(s0):
    allf = frames()
    X = seq_features(allf); X['y'] = allf.tt_sec
    lay = allf.lay
    psun = allf.src.eq('p') & allf.date.eq(SUNDAY)
    learn, hold = lay & ~psun, lay & psun
    for c in ('stop_med', 'stop_q25', 'stop_q75'):
        X[c] = np.nan
    for (s, dd), _ in allf[learn].groupby(['src', 'date']):
        r = learn & allf.src.eq(s) & allf.date.eq(dd)
        X.loc[r, ['stop_med', 'stop_q25', 'stop_q75']] = stop_median(allf[learn & ~r], allf[r]).to_numpy()
    X.loc[hold, ['stop_med', 'stop_q25', 'stop_q75']] = stop_median(allf[learn], allf[hold]).to_numpy()
    cols = [c for c in X.columns if c != 'y']
    p = pd.Series(fit_pred(learn, hold, X, cols), index=allf.loc[hold, 'row_id'].to_numpy())
    return p


if __name__ == '__main__':
    s0, son25 = son25_val()
    y = s0.tt_sec.to_numpy()
    print('SON25 재현', *score(s0, np.round(son25, 1)), flush=True)
    m = s0.from_name.eq(s0.to_name).to_numpy()
    pl = layover_sunday(s0)
    lp = s0.row_id.map(pl).to_numpy()
    assert not np.isnan(lp[m]).any()
    print('회차 행', m.sum(), 'SON25 회차 MAE', round(np.abs(son25[m] - y[m]).mean(), 1), '회차 모델', round(np.abs(lp[m] - y[m]).mean(), 1),
          '오차 상관', round(np.corrcoef(son25[m] - y[m], lp[m] - y[m])[0, 1], 3), flush=True)
    np.save(HERE / 'preds' / 'sun_lay.npy', lp) if (HERE / 'preds').mkdir(exist_ok=True) is None else None
    for a in (.125, .25, .375, .5):
        mix = son25.copy(); mix[m] = (1 - a) * son25[m] + a * lp[m]
        print(f'회차 모델 {a}', *score(s0, np.round(mix, 1)), '회차 MAE', round(np.abs(mix[m] - y[m]).mean(), 1), flush=True)

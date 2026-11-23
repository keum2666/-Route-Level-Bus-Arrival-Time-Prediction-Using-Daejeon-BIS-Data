"""SON15 튜닝 B: SON14-4 전체 구성(LGB+XGB frac_hour2 + SON8 CatBoost + 회차 중앙값)의 섞는 비율 다시 맞추기.
대회 평일 3-fold(월·화·수 하루씩 빼기) + 연습용 목·금. 예측은 fold마다 한 번 만들어 두고 비율만 바꿔 채점."""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
for p in (HERE.parent, HERE.parent / 'son5', HERE.parent / 'son7', HERE.parent / 'son8', HERE.parent / 'son13',
          HERE.parent / 'son14', HERE):
    sys.path.insert(0, str(p))
import numpy as np, pandas as pd
from common import SUNDAY, load_contest, load_practice, mae
from son8 import RAW, train_predict
from son13 import turnaround_median
from son15_grid import one_pass

if __name__ == '__main__':
    c_train, _ = load_contest(); p_train, p_test = load_practice()
    vals = {nm: (c_train[c_train.date.ne(d)], c_train[c_train.date.eq(d)]) for d, nm in
            {'2024-09-23': '월', '2024-09-24': '화', '2024-09-25': '수'}.items()}
    vals['연습목금'] = (p_train, p_test[p_test.date.ne(SUNDAY)])
    preds = {}
    for k, (l, r) in vals.items():
        l, r = l.reset_index(drop=True), r.reset_index(drop=True)
        ens = one_pass(l, r, ['frac_hour2'])
        cat = train_predict(l[RAW + ['tt_sec']], r[RAW])
        med = turnaround_median(l, r)
        preds[k] = (r.tt_sec.to_numpy(), ens, cat, med)
        print(k, 'LGB+XGB', round(mae(r.tt_sec, ens), 3), 'CatBoost', round(mae(r.tt_sec, cat), 3), flush=True)
    rows = []
    for cw in (0, .1, .15, .2, .25, .35):
        for tw in (0, .5, .75):
            s = {}
            for k, (y, ens, cat, med) in preds.items():
                p = (1 - cw) * ens + cw * cat
                has = ~np.isnan(med)
                p[has] = (1 - tw) * p[has] + tw * med[has]
                s[k] = mae(y, p)
            s['대회평일'] = np.mean([s['월'], s['화'], s['수']])
            rows.append(pd.Series(s, name=f'CatBoost {cw:.2f} / 회차 중앙값 {tw:.2f}'))
    print('\n' + pd.DataFrame(rows).round(3).to_string())

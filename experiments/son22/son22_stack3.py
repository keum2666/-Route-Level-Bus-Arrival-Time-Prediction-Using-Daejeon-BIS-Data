"""SON22 목·금: SON22 메타(51개 + 블록 + 차량 순서 + 시 블록 위치)에 1단계 s_seq·s_seq_noveh 추가.
실행: python experiments/son22/son22_stack3.py [이름 ...]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / 'son19'), str(HERE)]
import son19_stack  # noqa: E402,F811
import son16_stack  # noqa: E402
import son19_stack  # noqa: E402
from son15_grid import folds  # noqa: E402
from son18_block import NAMES  # noqa: E402
from son22_stack import run, seq  # noqa: E402
from son22_stack2 import block2  # noqa: E402

OUT22 = HERE / 'preds'
_prev = son16_stack.load


def load(name, k):
    p = OUT22 / f'{name}_{k}.npy'
    return np.load(p) if p.exists() else _prev(name, k)


son16_stack.load = load


def cache_for(names, vals):
    cache = son19_stack.build(names, vals)
    for k in cache:
        X, y = cache[k]
        cache[k] = (pd.concat([X, seq(vals[k][1], X.avg18.to_numpy()), block2(vals[k][1], X.avg18.to_numpy())], axis=1), y)
    return cache


if __name__ == '__main__':
    vals = folds()
    new = sys.argv[1:] or ['s_seq', 's_seq_noveh']
    for add in [[n] for n in new] + ([new] if len(new) > 1 else []):
        o, l, _ = run(cache_for(NAMES + add, vals), vals)
        print('SON22 +', add, o, '회차', l, flush=True)

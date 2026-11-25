"""SON17 목·금 스태킹 검증: SON16의 38개 + son17_grid 새 후보. 메타 설정·입력(14개 평균과의 차이)·검증 방식은
son16_stack과 같음.
실행: python experiments/son17/son17_stack.py [후보 ...]
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / 'son14'), str(HERE.parent / 'son12'), str(HERE.parent / 'son15'),
                str(HERE.parent / 'son16'), str(HERE)]
import son16_stack  # noqa: E402
from son15_grid import folds  # noqa: E402
from son16_stack import NAMES as NAMES16, evaluate  # noqa: E402

OUT17 = HERE / 'preds'
_load16 = son16_stack.load


def load(name, k):
    p = OUT17 / f'{name}_{k}.npy'
    return np.load(p) if p.exists() else _load16(name, k)


son16_stack.load = load   # meta_x가 son17 예측도 읽게

CANDIDATES = ['noseg', 'veh', 'nbr', 'shallow', 'lgb_et', 'route', 'xdom']

if __name__ == '__main__':
    vals = folds()
    cands = sys.argv[1:] or [c for c in CANDIDATES if (OUT17 / f'{c}_prac.npy').exists()]
    print('SON16 (38개)', evaluate(NAMES16, vals), flush=True)
    for c in cands:
        print(f'SON16 + {c}', evaluate(NAMES16 + [c], vals), flush=True)
    print('SON16 + 전부', evaluate(NAMES16 + cands, vals), flush=True)

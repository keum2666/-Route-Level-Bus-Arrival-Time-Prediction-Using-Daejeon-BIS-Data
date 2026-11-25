"""SON18 목·금 스태킹 검증: SON17의 45개 + son18_grid 새 후보. 메타 설정·입력·검증 방식은 son16_stack과 같음.
실행: python experiments/son18/son18_stack.py [후보 ...]
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / 'son14'), str(HERE.parent / 'son12'), str(HERE.parent / 'son15'),
                str(HERE.parent / 'son16'), str(HERE.parent / 'son17'), str(HERE)]
import son16_stack  # noqa: E402
import son17_stack  # noqa: E402,F401  (son16_stack.load가 son17 예측을 읽게 바꿈)
from son15_grid import folds  # noqa: E402
from son16_stack import NAMES as NAMES16, evaluate  # noqa: E402
from son17_basepreds import ADDED as ADDED17  # noqa: E402

OUT18 = HERE / 'preds'
NAMES17 = NAMES16 + ADDED17
_load17 = son16_stack.load


def load(name, k):
    p = OUT18 / f'{name}_{k}.npy'
    return np.load(p) if p.exists() else _load17(name, k)


son16_stack.load = load

CANDIDATES = ['pace', 'vehdir', 'noseg_veh', 'veh_seed', 'rdir', 'et_veh']

if __name__ == '__main__':
    vals = folds()
    cands = sys.argv[1:] or [c for c in CANDIDATES if (OUT18 / f'{c}_prac.npy').exists()]
    print('SON17 (45개)', evaluate(NAMES17, vals), flush=True)
    for c in cands:
        print(f'SON17 + {c}', evaluate(NAMES17 + [c], vals), flush=True)
    print('SON17 + 전부', evaluate(NAMES17 + cands, vals), flush=True)
    print('SON17, 메타 시드 5', evaluate(NAMES17, vals, seeds=5), flush=True)

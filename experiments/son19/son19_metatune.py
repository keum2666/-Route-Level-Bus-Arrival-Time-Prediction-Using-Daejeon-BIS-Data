"""SON19 메타(2단계 LightGBM) 설정 탐색. 기준 META = 31잎·600그루·학습률 0.03·mcs 100, L1.
실행: python experiments/son19/son19_metatune.py
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from son19_stack import NAMES18, evaluate, folds  # noqa: E402

GRID = {
    '63잎': dict(num_leaves=63),
    '15잎': dict(num_leaves=15),
    '1200그루·학습률 0.015': dict(n_estimators=1200, learning_rate=0.015),
    'mcs 300': dict(min_child_samples=300),
    'mcs 30': dict(min_child_samples=30),
    '피처 샘플 0.5': dict(colsample_bytree=0.5),
    'huber': dict(objective='huber', alpha=30),
}

if __name__ == '__main__':
    vals = folds()
    print('SON18', evaluate(NAMES18, vals), flush=True)
    for n, kw in GRID.items():
        print(n, evaluate(NAMES18, vals, **kw), flush=True)

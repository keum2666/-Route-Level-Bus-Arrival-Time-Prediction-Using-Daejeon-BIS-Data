"""예상 소요 초를 학습 행에서는 '그날을 뺀 다른 학습일' 중앙값으로 계산(자기 정답이 섞이지 않게).
평가 행은 학습일 전체 중앙값. 이렇게 하면 학습과 평가에서 피처의 정확도가 같아짐.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'son14'))
import numpy as np
import pandas as pd
from son14_minute2 import expected_seconds


def expected_oof(learn, f):
    if f is not learn:
        return expected_seconds(learn, f).to_numpy()
    e = pd.Series(np.nan, index=learn.index)
    for d in learn.date.unique():
        m = learn.date.eq(d)
        e[m] = expected_seconds(learn[~m], learn[m]).to_numpy()
    return e.to_numpy()

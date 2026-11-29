"""SON33: SON31과 SON32 제출을 반반 평균. 프라이빗까지 생각해 두 검증이 모두 나빠지지 않는 조합으로 고름.
검증(층별 후보 예측 반반): 대회 평일 22.653 → 22.631, 연습 목·금 25.641 → 25.634.
일요일은 두 파일 모두 SON28과 같고, 휴게 행 섞기(0.75·스택 + 0.25·휴게 모델)가 선형이라 파일 평균 = 예측 평균 뒤 섞기.
실행: python experiments/son33/son33.py (SON31·SON32 제출 파일이 있어야 함)
"""
from pathlib import Path

import numpy as np
import pandas as pd

SUB = Path(__file__).resolve().parents[2] / 'submissions'
a = pd.read_csv(SUB / 'SON31_submission.csv')
b = pd.read_csv(SUB / 'SON32_submission.csv').set_index('row_id').loc[a.row_id].reset_index()
out = a.copy()
out['tt_sec'] = np.clip(0.5 * a.tt_sec.to_numpy() + 0.5 * b.tt_sec.to_numpy(), 0, None)
d = np.abs(out.tt_sec - a.tt_sec)
assert out.row_id.is_unique and out.tt_sec.notna().all()
print(f'SON31 대비 평균 {d.mean():.2f}초(최대 {d.max():.1f}), {len(out):,}행')
out.to_csv(SUB / 'SON33_submission.csv', index=False)
print('SON33_submission.csv 저장')

"""SON15 일요일 실험: SON12 일요일 보정(LightGBM 로그 보정)에 '몇 분쯤' 피처를 더해 연습용 노선 제외 검증.

SON14-4의 frac_hour2를 일요일에도 쓰는 시도. 일요일 행의 분 추정은 그 프레임의 학습일(연습용 또는 대회
월·화·수·토) 구간·시간대 중앙값으로 계산함. 검증은 SON12와 같음(연습용 일요일, 노선 하나씩 빼고 보정 학습).
실행: python experiments/son15/son15_sunday.py
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'experiments' / 'son12')); sys.path.insert(0, str(ROOT / 'experiments' / 'son14'))
import son12  # noqa: E402
from son11 import read_frames  # noqa: E402
from son14_minute2 import minute2_features  # noqa: E402

MIN_COLS = ['frac_hour2', 'est_minute2', 'sec_from_boundary']


def main():
    p_train, p_test = read_frames(ROOT / 'data' / 'practice', True)
    print('연습용 1단계 모델 학습 중 (SON12와 같음)', flush=True)
    sunday, x = son12.practice_inputs(p_train, p_test)
    x = x.join(minute2_features(p_train, sunday.drop(columns='tt_sec'))[MIN_COLS])
    base_cols = list(son12.COLUMNS)
    for name, extra in [('SON12 (기준)', []), ('+ frac_hour2', ['frac_hour2']),
                        ('+ frac_hour2, est_minute2', ['frac_hour2', 'est_minute2']),
                        ('+ 몇 분쯤 3개', MIN_COLS)]:
        son12.COLUMNS = base_cols + extra
        res = son12.validate(sunday, x)['SON12']
        print(f'{name:<28} 일요일 {res["전체"]} | ' +
              ' '.join(f'{k}:{v[0]:.3f}' for k, v in res.items() if k != '전체'), flush=True)
    son12.COLUMNS = base_cols


if __name__ == '__main__':
    main()

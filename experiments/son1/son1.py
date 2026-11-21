"""SON1 — 첫 제출. LightGBM + XGBoost 1:1 평균, 피처 19개.

실행:  python experiments/son1/son1.py            (제출 파일 생성·기존 파일과 비교)
       python experiments/son1/son1.py --validate (날짜별 검증 점수도 출력, 약 1분 추가)
설명:  experiments/son1/son1.md
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import leave_one_day_out, load_contest, predict_son1, write_submission


def main():
    train, test = load_contest()
    if '--validate' in sys.argv:
        print('하루씩 빼서 검증한 MAE(초)')
        print(leave_one_day_out(train, predict_son1).round(4).to_string())
    # 월·화·수·토 전체로 학습해 목·금·일 예측
    write_submission(test, predict_son1(train, test), 'SON1', overwrite='--overwrite' in sys.argv)


if __name__ == '__main__':
    main()

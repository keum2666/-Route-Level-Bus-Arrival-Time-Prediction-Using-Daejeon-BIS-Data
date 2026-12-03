"""발표용 그림 만들기: 개념도 3개 + 실제 데이터 그래프·표.

실행: .venv/Scripts/python.exe docs/figures/make_figures.py
결과: docs/figures/*.png (그래프 숫자는 데이터와 실험 기록(README, sonN.md)에서 가져옴)
"""
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT / 'experiments'))
from common import load_contest, load_practice  # noqa: E402

plt.rcParams.update({'font.family': 'Malgun Gothic', 'axes.unicode_minus': False,
                     'font.size': 13, 'axes.spines.top': False, 'axes.spines.right': False,
                     'savefig.dpi': 200, 'savefig.bbox': 'tight', 'savefig.facecolor': 'white'})
NAVY, BLACK, GRAY, LIGHT = '#1F3A5F', '#111111', '#8A8F98', '#E6E9EE'
ACCENT = '#C8553D'


def save(fig, name):
    fig.savefig(OUT / name)
    plt.close(fig)
    print('저장', name)


def arrow(ax, a, b, color=BLACK, lw=1.2, style='-|>', ls='-'):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=14, color=color,
                                 lw=lw, linestyle=ls, shrinkA=0, shrinkB=0))


# ------------------------------------------------------------------ 개념도
def fig_segment_concept():
    fig, ax = plt.subplots(figsize=(16, 6))
    ax.set_xlim(-0.5, 8.5); ax.set_ylim(-2.6, 2.2); ax.axis('off')
    xs = [0, 2, 4, 6, 8]; names = 'ABCDE'
    ax.plot([xs[0], xs[-1]], [0, 0], color=BLACK, lw=1.5)
    for i, (x, n) in enumerate(zip(xs, names)):
        ax.plot(x, 0, 'o', ms=16, mfc='white', mec=BLACK, mew=1.5)
        ax.text(x, 0.55, f'정류장 {n}', ha='center', fontsize=15)
        cum = 'T$_A$' if i == 0 else 'T$_A$ + ' + ' + '.join(f't$_{k}$' for k in range(1, i + 1))
        ax.text(x, -0.75, cum, ha='center', fontsize=13, color=NAVY)
    for k in range(4):
        m = (xs[k] + xs[k + 1]) / 2
        ax.annotate('', xy=(xs[k + 1] - .15, 1.3), xytext=(xs[k] + .15, 1.3),
                    arrowprops=dict(arrowstyle='<->', color=NAVY, lw=1.2))
        ax.text(m, 1.45, f't$_{k + 1}$', ha='center', fontsize=17, color=NAVY)
    ax.text(-0.4, -0.75, '도착 시각', ha='right', fontsize=13, color=NAVY)
    ax.text(4, -1.7, '구간 통행시간 t$_i$를 예측하면, 정류장 도착 시각은 그 합으로 계산됨',
            ha='center', fontsize=14)
    ax.text(4, -2.25, '예: 정류장 E 도착 = 출발 시각 T$_A$ + t$_1$ + t$_2$ + t$_3$ + t$_4$',
            ha='center', fontsize=13, color=GRAY)
    save(fig, 'fig3_segment_concept.png')


def fig_minute_recovery():
    fig, ax = plt.subplots(figsize=(16, 9))
    ax.set_xlim(-1.6, 11); ax.set_ylim(-4.2, 3.4); ax.axis('off')
    xs = [0, 2, 4, 6, 8, 10]
    raw = ['8시', '8시', '8시', '9시', '9시', '9시']
    est = ['08:51', '08:54', '08:57', '09:00', '09:02', '09:05']
    seg = ['3분', '3분', '3분', '2분', '3분']
    # 위: 원본 기록
    ax.text(-1.5, 2.2, '원본 기록\n(시 단위)', fontsize=14, va='center')
    ax.plot([0, 10], [1.4, 1.4], color=BLACK, lw=1.3)
    for x, n, r in zip(xs, 'ABCDEF', raw):
        ax.plot(x, 1.4, 'o', ms=14, mfc='white', mec=BLACK, mew=1.4)
        ax.text(x, 2.75, n, ha='center', fontsize=16, weight='bold')
        ax.text(x, 2.05, r, ha='center', fontsize=15)
    # 시 경계
    ax.plot([5, 5], [3.2, -3.0], ls='--', color=NAVY, lw=1.2)
    ax.text(5, 3.25, '시 경계 (8시 → 9시)', ha='center', fontsize=13, color=NAVY)
    # 구간 통행시간 추정치
    for k in range(5):
        m = (xs[k] + xs[k + 1]) / 2
        ax.text(m, 0.75, f't = {seg[k]}', ha='center', fontsize=12, color=GRAY,
                bbox=dict(fc='white', ec='none', pad=2))
    # 아래: 복원
    ax.text(-1.5, -1.7, '복원된 시각\n(추정값)', fontsize=14, va='center', color=NAVY)
    ax.plot([0, 10], [-1.0, -1.0], color=NAVY, lw=1.3, ls=(0, (4, 3)))
    for x, e in zip(xs, est):
        bold = e == '09:00'
        ax.plot(x, -1.0, 'o', ms=14, mfc=NAVY if bold else 'white', mec=NAVY, mew=1.4)
        ax.text(x, -1.75, e + ('' if bold else '*'), ha='center', fontsize=16, color=NAVY,
                weight='bold' if bold else 'normal')
    ax.text(6, -2.35, '기준 09:00', ha='center', fontsize=12, color=NAVY)
    for x in xs:
        arrow(ax, (x, 1.05), (x, -0.62), color=LIGHT, lw=1.0)
    # 방향 화살표
    arrow(ax, (5.8, -2.85), (0.2, -2.85), color=NAVY)
    ax.text(3, -3.25, '구간 통행시간을 빼서 거슬러 올라감', ha='center', fontsize=13, color=NAVY)
    arrow(ax, (6.2, -2.85), (9.8, -2.85), color=NAVY)
    ax.text(8, -3.25, '구간 통행시간을 더해 나아감', ha='center', fontsize=13, color=NAVY)
    ax.text(10.9, -4.1, '* 실제 관측값이 아닌 추정값', ha='right', fontsize=12, color=GRAY)
    save(fig, 'fig4_minute_recovery.png')


def box(ax, x, y, w, h, title, items=(), title_size=13, lw=1.2, color=BLACK):
    ax.add_patch(Rectangle((x, y), w, h, fill=False, ec=color, lw=lw))
    ax.text(x + w / 2, y + h - 0.25, title, ha='center', va='top', fontsize=title_size,
            weight='bold', color=color)
    for i, t in enumerate(items):
        txt = '   ' + t.strip() if t.startswith('  ') else '• ' + t
        ax.text(x + 0.18, y + h - 0.8 - i * 0.42, txt, fontsize=11, va='top', color=BLACK)


def fig_architecture():
    fig, ax = plt.subplots(figsize=(20, 9))
    ax.set_xlim(0, 29.2); ax.set_ylim(0.6, 11.8); ax.axis('off')
    box(ax, 0.2, 5.2, 3.0, 1.6, 'Input', ['Daejeon BIS Data'])
    box(ax, 3.8, 4.1, 4.0, 3.8, 'Feature Engineering',
        ['Minute-Level Time', '  Estimation', 'Vehicle-Level Features', 'Segment-Level Features',
         'Congestion Features'])
    box(ax, 8.4, 3.6, 3.2, 4.8, 'Stage 1', ['Base Models (51)', 'LightGBM', 'XGBoost', 'CatBoost',
                                            'Random Forest', 'Extra Trees'], color=NAVY)
    arrow(ax, (3.2, 6.0), (3.8, 6.0)); arrow(ax, (7.8, 6.0), (8.4, 6.0))
    ax.text(18.7, 11.3, 'Thursday and Friday Prediction', ha='center', fontsize=13, weight='bold',
            color=NAVY)
    box(ax, 12.6, 8.2, 3.8, 2.6, 'Stage 2', ['Stacking Ensemble', 'LightGBM Meta Model'], color=NAVY)
    box(ax, 17.0, 8.2, 4.2, 2.6, 'Stage 3', ['Iterative Refinement', 'Prediction-Based Feature',
                                             '  Recalculation', 'Refined Prediction'], color=NAVY)
    box(ax, 17.0, 5.4, 4.2, 1.7, 'Turnaround Correction', ['Terminal segments only'])
    box(ax, 21.8, 8.2, 3.0, 2.6, 'Thu / Fri', ['Segment', '  travel time'])
    arrow(ax, (11.6, 7.6), (12.6, 9.5)); arrow(ax, (16.4, 9.5), (17.0, 9.5))
    arrow(ax, (21.2, 9.5), (21.8, 9.5))
    arrow(ax, (21.2, 6.25), (23.3, 8.2), ls='--')
    ax.text(22.4, 6.4, 'blend on\nturnaround rows', fontsize=10, color=GRAY)
    ax.text(18.7, 4.4, 'Sunday Prediction', ha='center', fontsize=13, weight='bold', color=NAVY)
    box(ax, 12.6, 1.2, 3.8, 2.6, 'Route-Based Correction', ['Learned on similar', '  practice routes'],
        title_size=12)
    box(ax, 17.0, 1.2, 4.2, 2.6, 'Refinement', ['Correction repeated', '  with first-pass', '  predictions'])
    box(ax, 21.8, 1.2, 3.0, 2.6, 'Sunday', ['Segment', '  travel time'])
    arrow(ax, (11.6, 4.4), (12.6, 2.5)); arrow(ax, (16.4, 2.5), (17.0, 2.5))
    arrow(ax, (21.2, 2.5), (21.8, 2.5))
    box(ax, 25.6, 4.9, 3.4, 2.2, 'Output', ['Predicted Bus', '  Segment', '  Travel Time'], lw=1.6, color=NAVY)
    arrow(ax, (24.8, 9.5), (27.3, 7.1)); arrow(ax, (24.8, 2.5), (27.3, 4.9))
    save(fig, 'fig5_model_architecture.png')


# ------------------------------------------------------------------ 데이터 그래프
def fig_route_map(tr, pt):
    fig, ax = plt.subplots(figsize=(11, 11))
    i = 0
    for df, kind, ls in [(pt, '연습', '--'), (tr, '대회', '-')]:
        for rid, g in df.groupby('route_id'):
            g = g[g.direction == g.direction.min()].drop_duplicates('stop_seq').sort_values('stop_seq')
            c = plt.cm.tab10(i); i += 1
            ax.plot(g.from_lon, g.from_lat, ls, color=c, lw=2.2, label=f'{kind} {g.route_nm.iloc[0]}번')
            ax.plot(g.from_lon.iloc[0], g.from_lat.iloc[0], 'o', color=c, ms=6)
    ax.set_aspect(1 / np.cos(np.radians(36.35))); ax.grid(color=LIGHT, lw=0.6)
    ax.set_xlabel('경도'); ax.set_ylabel('위도')
    ax.legend(frameon=False, fontsize=12, loc='upper right', ncol=2)
    ax.set_title('연습 노선(점선)과 대회 노선(실선) 경로 · 정류장 좌표, 한 방향, 점 = 출발', fontsize=14)
    save(fig, 'data_route_map.png')


def fig_hourly(tr):
    fig, ax = plt.subplots(figsize=(12, 6))
    day = {'2024-09-23': '월', '2024-09-24': '화', '2024-09-25': '수', '2024-09-28': '토'}
    for i, (d, name) in enumerate(day.items()):
        s = tr[(tr.date == d) & (tr.arrive_hour >= 5)].groupby('arrive_hour').tt_sec.mean()
        ax.plot(s.index, s.values, marker='o', ms=4, lw=2 if name != '토' else 1.5,
                color=NAVY if name != '토' else ACCENT, alpha=1 if name != '토' else .9,
                ls='-' if name != '토' else '--', label=name if name == '토' or i == 0 else None)
    ax.plot([], [], color=NAVY, label='월·화·수 (각 선)')
    h = ax.get_legend_handles_labels()
    ax.legend([h[0][1], h[0][2]], ['토', '월·화·수 (각 선)'], frameon=False)
    for a, b in [(7, 9), (17, 19)]:
        ax.axvspan(a - .5, b + .5, color=LIGHT, zorder=0)
    ax.set_xlabel('도착 시 (arrive_hour)'); ax.set_ylabel('평균 구간 통행시간 (초)')
    ax.set_title('시간대별 평균 구간 통행시간 (대회 학습 데이터, 5~23시, 회색 = 출퇴근 시간)')
    ax.set_xticks(range(5, 24))
    save(fig, 'data_hourly_tt.png')


def fig_weekday(pt, ps):
    df = pd.concat([pt, ps])
    names = ['월', '화', '수', '목', '금', '토', '일']
    dow = pd.to_datetime(df.date).dt.day_of_week
    data = [df.tt_sec[dow == k].values for k in range(7)]
    fig, ax = plt.subplots(figsize=(12, 6))
    bp = ax.boxplot(data, showfliers=False, patch_artist=True, widths=.55,
                    medianprops=dict(color=NAVY, lw=2))
    for k, b in enumerate(bp['boxes']):
        b.set(facecolor='white' if k < 5 else LIGHT, edgecolor=BLACK)
    means = [d.mean() for d in data]
    ax.plot(range(1, 8), means, 'D', color=ACCENT, ms=7, label='평균')
    for k, m in enumerate(means):
        ax.text(k + 1.3, m, f'{m:.0f}', va='center', fontsize=11, color=ACCENT)
    ax.set_xticks(range(1, 8), names); ax.set_ylabel('구간 통행시간 (초)')
    ax.set_title('요일별 구간 통행시간 분포 (연습 노선, 정답이 있는 7일 · 이상치 제외 상자그림)')
    ax.legend(frameon=False)
    save(fig, 'data_weekday_dist.png')


def fig_layover(tr, pt, ps):
    allf = pd.concat([tr, pt, ps])
    lay = allf[allf.from_name == allf.to_name].tt_sec
    rest = allf[allf.from_name != allf.to_name].tt_sec
    tr = allf
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.hist(lay.clip(upper=2000), bins=np.arange(0, 2050, 50), color=NAVY, ec='white')
    q25, med = lay.quantile(.25), lay.median()
    for v, t in [(q25, f'하위 25%: {q25:.0f}초\n(바로 출발)'), (med, f'중앙값: {med:.0f}초\n(쉬고 출발)')]:
        ax.axvline(v, color=ACCENT, ls='--', lw=1.5)
        ax.text(v + 25 if v == med else v + 60, ax.get_ylim()[1] * (.85 if v == med else .55), t, color=ACCENT, fontsize=12, bbox=dict(fc='white', ec='none', pad=2))
    ax.set_xlabel('회차 구간 통행시간 (초, 2,000초 이상은 마지막 칸)'); ax.set_ylabel('행 수')
    ax.set_title(f'회차(종점) 구간 통행시간 (정답 있는 모든 날): {len(lay):,}행 ({len(lay) / len(tr):.1%})\n'
                 f'일반 구간 평균 {rest.mean():.0f}초 vs 회차 평균 {lay.mean():.0f}초')
    save(fig, 'data_layover_hist.png')


def table_png(df, name, title, col_w=None):
    fig, ax = plt.subplots(figsize=(14, 0.55 * (len(df) + 2)))
    ax.axis('off')
    t = ax.table(cellText=df.values, colLabels=df.columns, loc='center', cellLoc='center',
                 colWidths=col_w)
    t.auto_set_font_size(False); t.set_fontsize(12); t.scale(1, 1.8)
    for c in range(len(df.columns)):
        t[0, c].set_height(t[0, c].get_height() * 1.7)
    for (r, c), cell in t.get_celld().items():
        cell.set_edgecolor(GRAY); cell.set_linewidth(0.6)
        if r == 0:
            cell.set_facecolor(NAVY); cell.set_text_props(color='white', weight='bold')
    ax.set_title(title, fontsize=15, pad=12)
    save(fig, name)


def table_routes(tr, pt):
    pair = {'2': '1', 'B1': '1', '311': '102', '211': '605', '704': '511'}
    rows = []
    for kind, df in [('연습', pt), ('대회', tr)]:
        for rid, g in df.groupby('route_id'):
            nm = str(g.route_nm.iloc[0])
            one = g[g.direction == g.direction.min()].drop_duplicates('stop_seq')
            rows.append([kind, f'{nm}번', {1: '급행', 2: '간선', 3: '지선', 4: '광역', 7: '광역'}.get(int(g.route_type.iloc[0]), str(g.route_type.iloc[0])),
                         f'{one.stop_seq.nunique()}', f'{one.dist_m.sum() / 1000:.1f}',
                         f'{g.dist_m.mean():.0f}', f'{g.tt_sec.mean():.0f}', f'{g.interval_wd.iloc[0]}',
                         (f'{pair[nm]}번' if kind == '대회' and nm in pair else '-')])
    df = pd.DataFrame(rows, columns=['구분', '노선', '유형', '정류장 수\n(한 방향)', '길이(km)\n(한 방향)',
                                     '평균 구간\n거리(m)', '평균\n통행시간(초)', '평일\n배차(분)', '짝 연습\n노선'])
    df.to_csv(OUT / 'data_route_table.csv', index=False, encoding='utf-8-sig')
    table_png(df, 'data_route_table.png', '노선별 기본 정보 (학습 데이터 기준)')
    return df


def fig_cv():
    fig, ax = plt.subplots(figsize=(16, 7))
    ax.set_xlim(0, 16); ax.set_ylim(0, 9.4); ax.axis('off')

    def cells(y, labels, val, x0=4.2, w=1.35):
        for i, l in enumerate(labels):
            v = i in val
            ax.add_patch(Rectangle((x0 + i * (w + .1), y), w, .7, fc=NAVY if v else LIGHT, ec='white'))
            ax.text(x0 + i * (w + .1) + w / 2, y + .35, l, ha='center', va='center', fontsize=12,
                    color='white' if v else BLACK)

    ax.text(0.2, 8.6, '① 대회 노선 평일: 하루씩 빼고 검증 (3번)', fontsize=14, weight='bold')
    for k, d in enumerate(['월', '화', '수']):
        y = 7.6 - k * .85
        ax.text(3.9, y + .35, f'{k + 1}번째', ha='right', va='center', fontsize=12)
        cells(y, ['월', '화', '수', '토'], [k])
    ax.text(0.2, 4.6, '② 연습 노선 목·금: 다른 노선에서도 맞나', fontsize=14, weight='bold')
    cells(3.6, ['대회 월화수토', '연습 월화수토', '연습 목', '연습 금'], [2, 3], w=2.3)
    ax.text(0.2, 2.4, '③ 연습 노선 일요일: 노선 하나씩 빼고 검증 (4번)', fontsize=14, weight='bold')
    cells(1.4, ['1번', '102번', '605번', '511번'], [0])
    ax.text(10.2, 1.75, '← 1번 노선 일요일을 맞히는 예 (나머지 3번 반복)', fontsize=11, color=GRAY)
    ax.add_patch(Rectangle((11.2, 8.5), .5, .35, fc=LIGHT)); ax.text(11.8, 8.67, '학습', va='center')
    ax.add_patch(Rectangle((12.8, 8.5), .5, .35, fc=NAVY)); ax.text(13.4, 8.67, '검증 (정답 맞혀 보기)', va='center')
    ax.text(0.2, 0.35, '채택 기준: ①과 ②가 둘 다 좋아질 때만 (일요일 방법은 ③으로 판단)', fontsize=13, color=NAVY)
    save(fig, 'data_cv_structure.png')


def fig_feature_gain():
    names = ['도착 분\n(몇 시 몇 분쯤)', '버스 하루 흐름', '첫 예측으로\n다시 계산', '그날 막힘 정도']
    vals = [0.257, 0.072, 0.034, 0.021]
    src = ['SON14: 23.422→23.165', 'SON22: 22.762→22.690', 'SON27: 22.696→22.662', 'SON32: 22.653→22.632*']
    fig, ax = plt.subplots(figsize=(12, 6))
    b = ax.bar(names, vals, color=NAVY, width=.55)
    for r, v, s in zip(b, vals, src):
        ax.text(r.get_x() + r.get_width() / 2, v + .005, f'-{v:.3f}초\n{s}', ha='center', fontsize=11)
    ax.set_ylabel('검증 오차(MAE) 감소 (초)'); ax.set_ylim(0, .32)
    ax.set_title('새로 만든 정보(파생 변수)별 오차 감소 (대회 평일 검증)')
    ax.text(3.4, -.075, '* 2단계 잎 63 변경 포함', ha='right', fontsize=10, color=GRAY)
    save(fig, 'data_feature_gain.png')


def fig_models():
    g = ['피처를 바꾼\nLightGBM+XGBoost', '알고리즘을 바꾼 모델\n(RF·ET·DART 등)', '손실 함수를 바꾼 모델\n(분위수·Huber 등)',
         '연습 노선 데이터를\n더한 모델', '차량 ID를 쓴 모델', 'CatBoost']
    n = [25, 8, 6, 5, 5, 2]
    fig, ax = plt.subplots(figsize=(12, 6))
    b = ax.barh(g[::-1], n[::-1], color=NAVY, height=.6)
    for r, v in zip(b, n[::-1]):
        ax.text(v + .3, r.get_y() + r.get_height() / 2, f'{v}개', va='center')
    ax.set_xlabel('모델 수'); ax.set_title('1단계 기초 모델 51개 구성')
    save(fig, 'data_models_51.png')


def table_hparams():
    df = pd.DataFrame([
        ['LightGBM 잎 최소 데이터', '50 → 10', '23.090 → 23.058', '26.555 → 26.532', 'SON13 (5도 비슷)'],
        ['2단계 모델 잎 수', '31 → 63', '22.653 → 22.639', '25.641 → 25.678', '연습 노선 나빠짐'],
        ['2단계 31 + 63(혼잡 포함) 평균', '반반', '22.653 → 22.631', '25.641 → 25.634', '둘 다 개선 → 최종'],
        ['일요일 보정 세기', '70% → 90%', '-', '27.292 → 27.222 (일요일)', 'SON19'],
    ], columns=['설정', '변경', '대회 평일 검증 MAE', '연습 노선 검증 MAE', '비고'])
    table_png(df, 'data_hparam_table.png', '하이퍼파라미터별 검증 오차 (초)', col_w=[.28, .12, .2, .24, .18])


def fig_scores():
    rows = []
    for line in (ROOT / 'README.md').read_text(encoding='utf-8').splitlines():
        m = re.match(r'\| (SON[\d-]+) \|.*\| \**([\d.]+)\** \|$', line)
        if m:
            rows.append((m.group(1), float(m.group(2))))
    df = pd.DataFrame(rows, columns=['son', 'mae'])
    df['best'] = df.mae.cummin()
    key = {'SON1': '시작', 'SON3': '일요일 따로 고치기', 'SON14-4': '몇 분 계산', 'SON15': '모델 답 종합',
           'SON22': '버스 하루 흐름', 'SON27': '다시 풀기', 'SON33': '그날 막힘 (최종)'}
    off = {'SON3': (12, -8), 'SON14-4': (-12, -8), 'SON15': (12, -8), 'SON22': (0, 30),
           'SON27': (0, 22), 'SON33': (0, 22)}
    fig, ax = plt.subplots(figsize=(15, 7))
    x = np.arange(len(df))
    ax.plot(x, df.mae, 'o', color=GRAY, ms=5, label='각 제출')
    ax.step(x, df.best, where='post', color=NAVY, lw=2, label='그때까지 최고')
    for i, r in df.iterrows():
        if r.son in key:
            ax.plot(i, r.mae, 'o', color=NAVY, ms=9)
            dx, dy = off.get(r.son, (0, 18))
            ax.annotate(f'{r.son}\n{key[r.son]}\n{r.mae:.3f}', (i, r.mae), xytext=(dx, dy),
                        textcoords='offset points', ha='left' if dx > 0 else ('right' if dx < 0 else 'center'),
                        va='bottom' if dy > 0 else 'top', fontsize=10)
    ax.set_xticks(x, df.son, rotation=60, fontsize=9)
    ax.set_ylabel('퍼블릭 MAE (초)'); ax.set_ylim(df.mae.min() - .15, df.mae.max() + .35)
    ax.set_title('제출별 퍼블릭 점수 변화 (최종 SON33: 퍼블릭 23.690 · 프라이빗 23.627, 1등)')
    ax.legend(frameon=False, loc='upper right')
    save(fig, 'data_score_curve.png')


if __name__ == '__main__':
    fig_segment_concept(); fig_minute_recovery(); fig_architecture()
    tr, _ = load_contest(); pt, ps = load_practice()
    fig_route_map(tr, pt); fig_hourly(tr); fig_weekday(pt, ps); fig_layover(tr, pt, ps)
    print(table_routes(tr, pt).to_string())
    fig_cv(); fig_feature_gain(); fig_models(); table_hparams(); fig_scores()

"""시간표 맞춤 검증: 예측으로 추정한 출발 시각을 다른 날 출발 시각 중 가장 가까운 것으로 바꾸면 더 정확한지. 실행: python experiments/son20/son20_snap.py"""
import sys; sys.path[:0]=['experiments','experiments/son14','experiments/son15','experiments/son16','experiments/son17','experiments/son18','experiments/son12',
  'experiments/son20']
import numpy as np, pandas as pd
import son18_stack
from son16_stack import meta_x
from son18_block import NAMES
from son15_grid import folds
from son20_dep import deps
v=folds()
for k in ('wed','mon'):
    learn,rows=v[k]
    avg=meta_x(NAMES,k).avg18.to_numpy()
    _,tt=deps(rows)                       # 진짜 출발
    _,tp=deps(rows.assign(tt_sec=avg))   # 예측으로 추정한 출발
    _,tl=deps(learn)
    tl=tl[(tl.w>=0)]
    j=tt[['dep','w']].join(tp[['dep','route','dir']],rsuffix='_p').dropna()
    j=j[j.w>=0]
    cand={key:np.sort(g.dep.values) for key,g in tl.groupby(['route','dir'])}
    snap=[];dist=[]
    for r,di,dp in zip(j.route,j.dir,j.dep_p):
        B=cand[(r,di)]; i=np.clip(np.searchsorted(B,dp),1,len(B)-1)
        c=B[i-1] if abs(dp-B[i-1])<abs(dp-B[i]) else B[i]; snap.append(c); dist.append(abs(c-dp))
    j['snap']=snap; j['dist']=dist
    e_p=abs(j.dep_p-j.dep); e_s=abs(j.snap-j.dep)
    print(k,'운행',len(j),'| 예측 출발 오차 중앙값',round(e_p.median()),'평균',round(e_p.mean()),'| 시간표 맞춤 오차 중앙값',round(e_s.median()),'평균',round(e_s.mean()))
    for th in (30,60,120):
        m=j.dist<th
        print(f'  맞춤 거리<{th}s: 비율 {m.mean():.2f}, 예측 오차 {e_p[m].mean():.0f} → 맞춤 오차 {e_s[m].mean():.0f}, 반반 {abs((j.snap+j.dep_p)/2-j.dep)[m].mean():.0f}')

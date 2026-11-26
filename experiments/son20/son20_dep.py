"""운행 출발 시각 추정: 시가 바뀌는 행 앞뒤 누적 통행시간으로 출발 시각 구간을 구하고, 다른 날과 맞춰 봄. 실행: python experiments/son20/son20_dep.py"""
import sys; sys.path[:0]=['experiments','experiments/son14']
import numpy as np, pandas as pd
from common import load_contest
from son14_features import add_trips
def deps(frame):
    d=add_trips(frame).reset_index(drop=True)
    d['C']=d.groupby('trip').tt_sec.cumsum(); d['C_next']=d.groupby('trip').C.shift(-1)
    nxt=d.groupby('trip').arrive_hour.shift(-1)
    b=d[nxt.eq(d.arrive_hour+1)].copy(); T=(b.arrive_hour+1)*3600
    b['hi']=T-b.C; b['lo']=T-b.C_next
    t=b.groupby('trip').agg(lo=('lo','max'),hi=('hi','min'),route=('route_id','first'),dir=('direction','first'),date=('date','first'),
        s0=('stop_seq','first'),veh=('vehicle_id','first'))
    s0=d.groupby('trip').stop_seq.min(); t['s0']=s0.reindex(t.index)
    t['dep']=(t.lo+t.hi)/2; t['w']=t.hi-t.lo
    return d,t
if __name__=='__main__':
    tr,_=load_contest(); d,t=deps(tr)
    t=t[(t.w>=0)&(t.w<200)&t.s0.eq(t.groupby(['route','dir']).s0.transform('min'))]
    days=sorted(t.date.unique())
    for a,b2 in [(days[0],days[1]),(days[1],days[2]),(days[0],days[3])]:
        out=[]
        for (r,di),g in t.groupby(['route','dir']):
            A=np.sort(g[g.date.eq(a)].dep.values); B=np.sort(g[g.date.eq(b2)].dep.values)
            if len(A) and len(B):
                idx=np.clip(np.searchsorted(B,A),1,len(B)-1)
                out+=list(np.minimum(abs(A-B[idx-1]),abs(A-B[idx])))
        out=np.array(out); print(a,b2,'가장 가까운 다른 날 출발과 차이(초) 분위수 25/50/75/90', np.percentile(out,[25,50,75,90]).round(0), len(out))
    # 같은 날 같은 노선 방향 연속 출발 간격
    g=t.sort_values('dep').groupby(['route','dir','date']).dep.diff()
    print('같은 날 출발 간격 중앙값', g.median())

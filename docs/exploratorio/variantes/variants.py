import sys; sys.path[:0]=['src','.','experiments']
import json,numpy as np; from pathlib import Path; from scipy.ndimage import gaussian_filter
from objects import DEV,CONFIRM; from relbo.scenarios import *; from relbo import engine as E; from dataclasses import replace
out,k,n,group,sc,sig,seeds=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),sys.argv[4],sys.argv[5],float(sys.argv[6]),range(*map(int,sys.argv[7].split(':'))); VAR=sys.argv[8].split(',')
O=[o for o in {'dev':DEV,'conf':CONFIRM,'all':DEV+CONFIRM}[group] if Path(f'data/maps/{o}.npz').exists()]
L0=tuple(E.LENGTHS); fh=open(f'{out}.{k}.jsonl','a')
for o,s in [(o,s) for s in seeds for o in O][k::n]:
    b=Bank(f'data/banks/{o}.npz'); m=np.load(f'data/maps/{o}.npz')['mean'].astype(float); g=grid_for(b); r={}
    V=Episode(b,sc,sig,s).deploy(g.X); r['map']={'0':float(1-V[b.interp(gaussian_filter(m,sig/b.step,mode='constant'),g.X).argmax()]/V.max())}
    for v in VAR:  # e.g. t1-a0.4-s0.25-k
        tr,al,sd,*w=v.split('_'); E.LENGTHS=((.001,) if w else ())+L0; E.TRUST={'t1':(1.0,),'t015':(0.0,.5,1.0),'t51':(.5,1.0)}[tr]
        M=methods(sc,sig); M={**M,'REBO+map':replace(M['REBO+map'],temper=float(al))}
        q=run(b,sc,sig,'REBO+map',s,prior=lambda p:b.interp(m,p),smoothed_prior=None,map_sd=float(sd),assumed=M); r[v]={str(t):x for t,x in q.items()}
    fh.write(json.dumps({'cell':['v',o,sc,sig,s],'regret':r})+'\n'); fh.flush()

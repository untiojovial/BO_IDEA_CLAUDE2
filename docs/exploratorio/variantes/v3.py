import sys; sys.path[:0]=['src','.','experiments']
import json,numpy as np; from pathlib import Path; from scipy.ndimage import gaussian_filter
from objects import DEV,CONFIRM; from relbo import scenarios as SC; from relbo.scenarios import *; from relbo.calibrated import *; from dataclasses import replace
out,k,n,sc,sig,seeds=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),sys.argv[4],float(sys.argv[5]),range(*map(int,sys.argv[6].split(':'))); VAR=sys.argv[7].split(',')
z=np.load('docs/exploratorio/variantes/hyper.npz'); W=em(z['LE'])
O=[o for o in DEV+CONFIRM if Path(f'data/maps/{o}.npz').exists()]; fh=open(f'{out}.{k}.jsonl','a')
for o,s in [(o,s) for s in seeds for o in O][k::n]:
    b=Bank(f'data/banks/{o}.npz'); m=np.load(f'data/maps/{o}.npz')['mean'].astype(float); g=grid_for(b); r={}
    V=Episode(b,sc,sig,s).deploy(g.X); r['map']={'0':float(1-V[b.interp(gaussian_filter(m,sig/b.step,mode='constant'),g.X).argmax()]/V.max())}
    for v in VAR:
        name,al,keep=v.split('_'); M=methods(sc,sig); M={**M,name:replace(M[name],temper=float(al))}
        SC.Learner=lambda *a,**kw: CalibratedLearner(*a,hyper=list(zip(CELLS,W)),keep=int(keep),**kw)
        q=run(b,sc,sig,name,s,prior=lambda p:b.interp(m,p),smoothed_prior=lambda p:b.interp(m,p),map_sd=.25,assumed=M); r[v]={str(t):x for t,x in q.items()}
    fh.write(json.dumps({'cell':['v',o,sc,sig,s],'regret':r})+'\n'); fh.flush()

import sys; sys.path[:0]=['src','.','experiments']
import numpy as np, itertools; from pathlib import Path; from scipy.special import logsumexp
from objects import DEV,CONFIRM; from relbo.scenarios import *; from relbo.engine import *
O=[o for o in DEV+CONFIRM if Path(f'data/maps/{o}.npz').exists()]
ELL=(.001,.008,.014,.024,.040); NZ=(1e-4,.03,.2,1.0); A0=(.05,.1,.2,.35)
CELLS=[(t,e,n,a) for t in (0.,.5,1.) for e in ELL for n in NZ for a in A0]
LE=[];who=[]
for o in O:
    b=Bank(f'data/banks/{o}.npz'); m=np.load(f'data/maps/{o}.npz')['mean'].astype(float); g=grid_for(b); mz=b.interp(m,g.X); Fz=b.interp(b.F,g.X)
    for s in range(6):
        r=np.random.default_rng([s,77]); p=mz+.05; 
        idx=np.unique(np.r_[r.choice(len(g.X),8,replace=False),r.choice(len(g.X),20,replace=False,p=p/p.sum())]); y=Fz[idx]; row=[]
        K={e:g.cov(g.table(e,np.zeros((1,2)),np.ones(1),'k'),idx,idx) for e in ELL}
        for t,e,n,a in CELLS: row.append(evidence(K[e],n,(y-t*mz[idx]-(1-t)*LEVEL0)[None],a)[0][0])
        LE.append(row); who.append(o)
LE=np.array(LE); who=np.array(who); np.savez('docs/exploratorio/variantes/hyper.npz',LE=LE,who=who)
pi=np.full(len(CELLS),1/len(CELLS))
for _ in range(500):
    q=LE+np.log(pi+1e-300); q=np.exp(q-logsumexp(q,axis=1)[:,None]); pi=(q.sum(0)+.02)/(q.sum()+.02*len(CELLS))
print('mean log evidence uniform prior',round(np.mean(logsumexp(LE-np.log(len(CELLS)),axis=1)),2),'EM',round(np.mean(logsumexp(LE+np.log(pi),axis=1)),2),'old grid',round(np.mean(logsumexp(np.stack([LE[:,i] for i,c in enumerate(CELLS) if c[1]!=.001 and c[3]==(.35 if c[0]==0 else .2)]),axis=0)-np.log(48)),2))
for i in np.argsort(-pi)[:14]: print(CELLS[i],round(pi[i],3))
print('trust marginal',{t:round(sum(p for p,c in zip(pi,CELLS) if c[0]==t),2) for t in (0.,.5,1.)})
dev=np.isin(who,DEV); 
for n,k in (('dev',dev),('conf',~dev)): q=LE[k]+np.log(pi); q=np.exp(q-logsumexp(q,axis=1)[:,None]).mean(0); print(n,{t:round(sum(p for p,c in zip(q,CELLS) if c[0]==t),2) for t in (0.,.5,1.)})

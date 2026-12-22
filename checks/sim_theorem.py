"""Synthetic scores on the real event-station pattern: checks validity and finiteness of the crossed threshold. Reads no targets."""
import pandas as pd, numpy as np, sys
n=pd.read_csv('data_clean/nga.csv',usecols=['rec','event','station']); a=.1; rows=[]
def thr(S,w,inf):           # largest s with mass{cal S>=s}+inf > a*total
    k=np.argsort(-S); c=np.cumsum(w[k])+inf; tot=w.sum()+inf; j=np.searchsorted(c,a*tot,side='right'); return np.inf if inf>a*tot else S[k][min(j,len(S)-1)]
E=n.event.unique();T=n.station.unique(); ei=n.event.map({v:i for i,v in enumerate(E)}).to_numpy(); si=n.station.map({v:i for i,v in enumerate(T)}).to_numpy()
for b in range(int(sys.argv[2])):
    r=np.random.default_rng([int(sys.argv[1]),b]); re=r.permutation(len(E))/len(E); rs=r.permutation(len(T))/len(T); r1=r.random(len(n))<.1
    te,ts=[.0,.5,1.][b%3],.4; g=1+.5*r.standard_normal(len(E))**2
    s=np.abs(te*r.standard_normal(len(E))[ei]+ts*r.standard_normal(len(T))[si]+.6*g[ei]*r.standard_normal(len(n)))
    C=(re[ei]<.2)&(rs[si]<.2)&~r1; Q=(re[ei]>=.8)&(rs[si]>=.8)
    ce,cs,cS=ei[C],si[C],s[C]; R=np.bincount(ce,minlength=len(E)); inS=(rs[si]<.2)&~r1; rowR=np.bincount(ei[inS],minlength=len(E))
    colE={}; m=(re[ei]<.2)&~r1
    for e_,s_ in zip(ei[m],si[m]): colE.setdefault(s_,[]).append(e_)
    w0=1/R[ce]; o=np.sort(cS); q0=o[min(len(o)-1,int(np.ceil((1-a)*(len(o)+1)))-1)]
    for i in np.flatnonzero(Q):
        x=[e for e in colE.get(si[i],[])]; w=w0
        inf=1.
        if x:
            w=w0.copy()
            for e in x: w[ce==e]=1/(R[e]+1); inf+=1/(R[e]+1)
        t=thr(cS,w,inf); rows.append((te,1/(1+rowR[ei[i]]),s[i]<=t,np.isinf(t),s[i]<=q0,t if np.isfinite(t) else np.nan,b,ei[i]))
d=pd.DataFrame(rows,columns='tau w cov inf naive t b e'.split())
for k,g in d.groupby('tau'):
    print(k,'reps',g.b.nunique(),'weighted cov P %.4f naive %.4f | record cov P %.4f naive %.4f | inf %.4f'%(np.average(g['cov'],weights=g.w),np.average(g.naive,weights=g.w),g['cov'].mean(),g.naive.mean(),g['inf'].mean()))

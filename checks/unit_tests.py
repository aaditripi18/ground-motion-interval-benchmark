"""Unit tests on synthetic data only."""
import sys,time; sys.path.insert(0,'src'); from run import *
import run
r=np.random.default_rng(0); w=sys.argv[1]
if w=='grad':
    a=r.normal(size=(40,3)); b=r.normal(size=40); p=r.normal(size=5)*.3; g=gp_obj(p,a,b)[1]; num=[(gp_obj(p+1e-5*e,a,b)[0]-gp_obj(p-1e-5*e,a,b)[0])/2e-5 for e in np.eye(5)]; assert np.allclose(g,num,rtol=1e-4),(g,num)
    x=r.normal(size=(60,3)); y=r.normal(size=60); n=nets(x,y,np.arange(60)%6,1); P=[r.normal(size=s) for s in ((3,8),8,(8,8),8,(8,2),2)]
    def L():
        o=n.fwd(P,x)[2]; return np.mean(o[:,1]+(y-o[:,0])**2*np.exp(-o[:,1]))
    if np.abs(n.fwd(P,x)[2][:,1]).max()>5: P[4]*=.05
    G=n.grad(P,x,y,0.)
    for q,u in zip(P,G):
        i=tuple(0 for _ in q.shape); q[i]+=1e-6; f1=L(); q[i]-=2e-6; f0=L(); q[i]+=1e-6; assert abs((f1-f0)/2e-6-u[i])<1e-4,(f1-f0,u[i])
    print('GP and network gradients match finite differences')
if w=='cross':
    for k in range(60):   # brute force of Section 6 against crossed()
        q=np.random.default_rng(k); D=pd.DataFrame([(e,s) for e in range(30) for s in range(12) if q.random()<.3],columns=['event','station']); D['S']=q.normal(size=len(D))
        cal=D[(D.event<15)&(D.station<6)]; known=D[D.event<15]; big=pd.Series(q.random(30)<.4,index=range(30)); te=D[(D.event>=8)&(D.station>=4)].copy()
        inc=[tuple(v) for v in cal[['event','station']].to_numpy()]; te=te[[(e,s) not in inc for e,s in zip(te.event,te.station)]]; te['event_cal']=te.event<15; te['big']=big[te.event].to_numpy()
        for grp in (None,big):
            t=crossed(cal,cal.S.to_numpy(),known,te,grp)
            for (e,s,b),v in zip(zip(te.event,te.station,te.big),t):
                I=[i for i in range(15) if grp is None or big[i]==b]; I=set(I)|{e}; J=set(range(6))|{s}; G={}
                for a_,b_,c_ in zip(D.event,D.station,D.S):
                    if a_ in I and b_ in J and (a_<15 ): G[(a_,b_)]=c_ if (a_,b_) in inc else np.inf
                G[(e,s)]=np.inf; R=pd.Series([z[0] for z in G]).value_counts(); W={z:1/R[z[0]] for z in G}; tot=sum(W.values()); c=sorted([G[z] for z in G if np.isfinite(G[z])],reverse=True)
                F=lambda x:sum(W[z] for z in G if G[z]>=x)/tot; ok=[x for x in c if F(x)>A+1e-9]; exp=np.inf if F(np.inf)>A+1e-9 else ok[0]
                assert exp==v,(k,e,s,exp,v)
    print('crossed threshold equals brute-force definition')
if w=='lme':
    n,_=load(True); d=n.sample(8000,random_state=0); t=time.time(); _,s,v=lme(d,np.log(d.pga.to_numpy())); print('LME',{k:round(float(z),3) for k,z in v.items()},'truth .4 .4 .5',round(time.time()-t,1),'s'); assert abs(v['tau']-.4)<.05 and abs(v['phi_s2s']-.4)<.04 and abs(v['phi0']-.5)<.02

if w=='learners':
    x=r.normal(size=(6000,7)); y=x[:,0]+np.exp(.4*x[:,1])*r.normal(size=6000); g=np.arange(4000)%200; f=folds(g); assert all(not set(g[a])&set(g[b]) for a,b in f) and sorted(np.concatenate([b for _,b in f]).tolist())==list(range(4000))
    for nm,h in (('qrf',lambda:qrf(x[:4000],y[:4000],g,1)),('lgb_q',lambda:lgb_q(x[:4000],y[:4000],g,1)),('nets',lambda:nets(x[:4000],y[:4000],g,1)),('gp',lambda:gp(x[:4000],y[:4000],1))):
        t=time.time(); p=h()(x[4000:]); 
        if nm in('nets','gp'): p=np.column_stack([p[0]-Z*p[1],p[0]+Z*p[1]])
        print(nm,'coverage %.3f width %.2f (oracle %.2f) %.0f s'%(((y[4000:]>=p[:,0])&(y[4000:]<=p[:,1])).mean(),(p[:,1]-p[:,0]).mean(),2*Z*np.exp(.4*x[4000:,1]).mean(),time.time()-t),flush=True)

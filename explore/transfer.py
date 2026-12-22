"""EXPLORATORY (post-results). Why does coverage drop on ITA18? All three targets."""
import pandas as pd,numpy as np,glob,json
R,H=[],{}; edges=np.linspace(-4,4,33); H['x']=((edges[1:]+edges[:-1])/2).tolist(); i=pd.read_csv('data_clean/ita.csv').set_index('rec')
for im in ('pga','sa02','sa10'):
    d=pd.concat([pd.read_csv(f,dtype={'event':str,'station':str}) for f in sorted(glob.glob(f'results/pred_*_{im}.csv.gz'))]); assert d.seed.nunique()==10; H[im]={}
    for m in ('B1','B2','B3','B4','B5','B6','B7','B8','P'):
        lo,hi=d[m+'_lo'],d[m+'_hi']; ok=np.isfinite(hi-lo); e=d.y-(lo+hi)/2; h=(hi-lo)/2
        for rg in('R4','R5'):
            k=(d.regime==rg)&ok; x=d[k]; ee,hh,w=e[k],h[k],x.w; b=np.average(ee,weights=w); g=ee.groupby([x.seed,x.event]); be=g.transform('mean')
            R.append(dict(im=im,method=m,regime=rg,dropped_infinite=int(((d.regime==rg)&~ok).sum()),cover=np.average(abs(ee)<=hh,weights=w),above=np.average(ee>hh,weights=w),below=np.average(ee<-hh,weights=w),bias=b,sd=np.sqrt(np.average((ee-b)**2,weights=w)),between_event_sd=g.mean().std(),within_sd=np.sqrt(np.average((ee-be)**2,weights=w)),cover_if_global_bias_removed=np.average(abs(ee-b)<=hh,weights=w)))
            if m=='P': c,_=np.histogram(ee,edges,weights=w); H[im][rg]=(c/c.sum()/(edges[1]-edges[0])).tolist()
r=pd.DataFrame(R); r.to_csv('explore/transfer.csv',index=False); json.dump(H,open('explore/transfer_hist.json','w')); pd.set_option('display.width',240); print(r[r.method.isin(['B1','B2','B3','P'])].round(3).to_string())

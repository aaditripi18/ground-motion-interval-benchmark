"""Deterministic cleaning + frozen split roles. Fits no model."""
import pandas as pd, numpy as np, json, os
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
G=980.665; log={}
d=pd.read_csv('data_raw/ngaw2/x/d050.csv',low_memory=False)
c={'Record Sequence Number':'rec','EQID':'event','Station Sequence Number':'station','Earthquake Magnitude':'M','Joyner-Boore Dist. (km)':'rjb','Vs30 (m/s) selected for analysis':'vs30','Hypocenter Depth (km)':'depth','Mechanism Based on Rake Angle':'mech','PGA (g)':'pga','T0.200S':'sa02','T1.000S':'sa10','Lowest Usable Freq - Ave. Component (Hz)':'luf','Quality_Flag':'qf','Spectra Quality Flag':'sq','YEAR':'yr','MODY':'md','Hypocenter Latitude (deg)':'elat','Hypocenter Longitude (deg)':'elon','Station Latitude':'slat','Station Longitude':'slon'}
n=d[list(c)].rename(columns=c).apply(pd.to_numeric,errors='coerce').replace(-999,np.nan); log['nga_raw']=len(n)
core=['rec','event','station','M','rjb','vs30','depth','mech','pga','sa02','sa10','luf']
for name,f in [('complete core fields',lambda x:x[core].notna().all(axis=1)),('M>=3',lambda x:x.M>=3),('0<=RJB<=300',lambda x:x.rjb.between(0,300)),('quality flags 0/blank',lambda x:(x.qf.fillna(0)==0)&(x.sq.fillna(0)==0)),('positive targets',lambda x:(x[['pga','sa02','sa10']]>0).all(axis=1)),('lowest usable freq <=1 Hz',lambda x:x.luf<=1),('first record per event-station',lambda x:~x.sort_values('rec').duplicated(['event','station']).reindex(x.index))]:
    n=n[f(n)]; log['nga '+name]=[len(n),n.event.nunique(),n.station.nunique()]
n['mech']=n.mech.map({0:'SS',1:'NF',4:'NF',2:'TF',3:'TF'})
i=pd.read_csv('data_raw/ita18/x/ITA18_SA_flatfile.csv',sep=';',low_memory=False).copy(); log['ita_raw']=[len(i),i.event_id.nunique()]
t=pd.DataFrame(dict(rec=np.arange(len(i)),event=i.event_id,station=i.network_code.astype(str)+'.'+i.station_code.astype(str),M=i.Mw,rjb=i.JB_dist.where(i.JB_dist.notna(),i.epi_dist.where(i.Mw<=5.5)),rjb_is_epi=i.JB_dist.isna(),vs30=i.vs30_m_sec.fillna(i.vs30_m_sec_WA),depth=i.ev_depth_km,mech=i.fm_type_code,pga=i.rotD50_pga/G,sa02=i.rotD50_T0_200/G,sa10=i.rotD50_T1_000/G,luf=1.25*i[['U_hp','V_hp']].max(axis=1),late=i.late_triggered_flag_01,nation=i.ev_nation_code,elat=i.ev_latitude,elon=i.ev_longitude,slat=i.st_latitude,slon=i.st_longitude,day=pd.to_datetime(i.event_time).dt.normalize()))
print('ITA SA(0.01s)/PGA median',(i.rotD50_T0_010/i.rotD50_pga).median())
N=pd.DataFrame(d[list(c)].rename(columns=c)).apply(pd.to_numeric,errors='coerce').drop_duplicates('event').dropna(subset=['yr','md'])
N['day']=pd.to_datetime(N.yr.astype(int).astype(str)+N.md.astype(int).astype(str).str.zfill(4),errors='coerce')
sh=set()
for a in t.drop_duplicates('event').itertuples():
    if (((N.day-a.day).abs()<=pd.Timedelta('1D'))&((N.elat-a.elat).abs()<1)&((N.elon-a.elon).abs()<1)).any(): sh.add(a.event)
for name,f in [('not shared with NGA-West2',lambda x:~x.event.isin(sh)),('complete core fields',lambda x:x[['M','rjb','vs30','depth','pga','sa02','sa10','luf']].notna().all(axis=1)&x.mech.isin(['NF','TF','SS'])),('M>=3',lambda x:x.M>=3),('0<=RJB<=300',lambda x:x.rjb.between(0,300)),('not late triggered',lambda x:x.late.fillna(0)==0),('positive targets',lambda x:(x[['pga','sa02','sa10']]>0).all(axis=1)),('lowest usable freq <=1 Hz',lambda x:x.luf<=1)]:
    t=t[f(t)]; log['ita '+name]=[len(t),t.event.nunique(),t.station.nunique()]
S=n.drop_duplicates('station')[['slat','slon']].dropna().to_numpy(); q=t.drop_duplicates('station').set_index('station')[['slat','slon']]
near={s for s,v in zip(q.index,q.to_numpy()) if (np.hypot((S[:,0]-v[0])*111.2,(S[:,1]-v[1])*111.2*np.cos(np.radians(v[0])))<.5).any()}
t['station_near_nga']=t.station.isin(near); log['ita shared events removed']=len(sh); log['ita stations <0.5 km of an NGA station']=[len(near),int(t.station_near_nga.sum())]
for k,x in (('nga',n),('ita',t)): log[k+' subgroups']={'M>=6':[int((x.M>=6).sum()),x[x.M>=6].event.nunique()],'RJB<=30':[int((x.rjb<=30).sum()),x[x.rjb<=30].event.nunique()],'both':int(((x.M>=6)&(x.rjb<=30)).sum())}
log['ita nations']=t.nation.value_counts().to_dict(); log['ita rjb from epicentral']=int(t.rjb_is_epi.sum())
n.sort_values('rec').to_csv('data_clean/nga.csv',index=False); t.to_csv('data_clean/ita.csv',index=False)
out=[]
n=n.sort_values('rec')
for s in range(10):
    r=np.random.default_rng(20261222+s); m={}
    for k in('event','station'):
        u=np.sort(n[k].unique()); r.shuffle(u); z=int(.2*len(u)); m[k]=dict(zip(u,['cal']*z+['test']*z+['train']*(len(u)-2*z)))
    e=n.event.map(m['event']);t_=n.station.map(m['station']); blk=(e!='test')&(t_!='test'); R1=blk&(r.random(len(n))<.10)
    reg=np.select([R1,(e=='test')&(t_=='test'),e=='test',t_=='test'],['R1','R4','R2','R3'],'fit')
    out.append(pd.DataFrame(dict(seed=s,rec=n.rec.astype(int),event_role=e,station_role=t_,regime=reg)))
o=pd.concat(out); o.to_csv('splits/splits.csv',index=False,lineterminator='\n')
o['p']=np.where((o.regime=='fit')&(o.event_role=='train')&(o.station_role=='train'),'P_train',np.where((o.regime=='fit')&(o.event_role=='cal')&(o.station_role=='cal'),'P_cal',''))
log['split sizes min/median/max']={**{k:[int(v) for v in g.groupby('seed').size().reindex(range(10),fill_value=0).quantile([0,.5,1])] for k,g in o.groupby('regime')},**{k:[int(v) for v in g.groupby('seed').size().quantile([0,.5,1])] for k,g in o[o.p!=''].groupby('p')}}
w=o.merge(n[['rec','event','station','M','rjb']],on='rec'); a=w[w.regime=='R4']
log['R4 per seed events; M>=6 records,events; RJB<=30 records (median)']=[float(x) for x in (a.groupby('seed').event.nunique().median(),a[a.M>=6].groupby('seed').size().median(),a[a.M>=6].groupby('seed').event.nunique().median(),a[a.rjb<=30].groupby('seed').size().median())]
log['R4 union over seeds: events, stations, records']=[a.event.nunique(),a.station.nunique(),a.rec.nunique()]
json.dump(log,open('checks/data_verification.json','w'),indent=1); print(json.dumps(log,indent=0))

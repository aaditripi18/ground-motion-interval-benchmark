import pandas as pd
o=pd.read_csv('splits/splits.csv'); n=pd.read_csv('data_clean/nga.csv',usecols=['rec','event','station']); w=o.merge(n,on='rec',validate='m:1'); assert len(w)==10*len(n)
for s,g in w.groupby('seed'):
    f=g[g.regime=='fit']; S={k:g[g.regime==k] for k in('R1','R2','R3','R4')}
    pt=f[(f.event_role=='train')&(f.station_role=='train')]; pc=f[(f.event_role=='cal')&(f.station_role=='cal')]
    assert not set(f.event)&set(S['R4'].event) and not set(f.station)&set(S['R4'].station)
    assert not set(f.event)&set(S['R2'].event) and not set(f.station)&set(S['R3'].station)
    assert not set(pt.event)&set(pc.event) and not set(pt.station)&set(pc.station) and g.rec.is_unique
print('split checks passed for',w.seed.nunique(),'seeds')

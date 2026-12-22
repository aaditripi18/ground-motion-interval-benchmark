"""Metrics, tests and gates of PROTOCOL.md v1.0. usage: analyze.py PRED_DIR OUT_DIR"""
import sys, glob, json, os
import numpy as np, pandas as pd
from scipy import stats
src, out = sys.argv[1:3]; os.makedirs(out, exist_ok=True); ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
A, NB = .10, 2000; BASE = [f'B{k}' for k in range(1, 9)]; MAIN = BASE + ['P']; ALL = MAIN + ['P-pool', 'P-event', 'P-station', 'P-abs', 'P-Mw']
d = pd.concat([pd.read_csv(f, dtype={'event': str, 'station': str}) for f in sorted(glob.glob(f'{src}/pred_*.csv.gz'))], ignore_index=True)
for m in ALL:
    lo, hi = d[m + '_lo'].to_numpy(), d[m + '_hi'].to_numpy(); y = d.y.to_numpy(); d[m + '_inf'] = ~np.isfinite(hi - lo)
    d[m + '_c'] = ((y >= lo) & (y <= hi)).astype(float); f = d[m + '_inf'].to_numpy(); L, H = np.where(f, d.ymin, lo), np.where(f, d.ymax, hi)
    d[m + '_n'] = H - L; d[m + '_s'] = H - L + 2 / A * (np.maximum(L - y, 0) + np.maximum(y - H, 0)); d[m + '_e'] = y - (L + H) / 2


def unit(x, m, k, u):   # record -> seed x unit -> unit
    return x.groupby(['seed', u])[f'{m}_{k}'].mean().groupby(level=1).mean()


def holm(p):
    p = np.asarray(p); o = np.argsort(p); r = np.empty(len(p)); c = 0
    for i, j in enumerate(o):
        c = max(c, min(1, (len(p) - i) * p[j])); r[j] = c
    return r


def tests(x, u):
    S = pd.DataFrame({m: unit(x, m, 's', u) for m in MAIN}); fr = stats.friedmanchisquare(*[S[m] for m in MAIN]); rk = S.rank(axis=1).mean()
    p = [stats.wilcoxon(S.P, S[b]).pvalue for b in BASE]
    return [dict(unit=u, n=len(S), friedman_p=fr.pvalue, baseline=b, P_mean=S.P.mean(), base_mean=S[b].mean(), median_diff=(S.P - S[b]).median(), p=p[i], p_holm=h, rank_P=rk.P, rank_base=rk[b]) for i, (b, h) in enumerate(zip(BASE, holm(p)))]


def boot(x, seed=1):    # two-way bootstrap of events and stations
    r = np.random.default_rng(seed); e, ne = pd.factorize(x.event)[0], x.event.nunique(); t, nt = pd.factorize(x.station)[0], x.station.nunique()
    se = pd.factorize(x.seed.astype(str) + '|' + x.event)[0]; k = se.max() + 1; eo = np.empty(k, int); eo[se] = e; w = x.w.to_numpy()
    C = x[[m + '_c' for m in ALL]].to_numpy(); S = x[[m + '_s' for m in MAIN]].to_numpy(); P, W = np.empty((NB, len(ALL))), np.empty((NB, len(MAIN)))
    for b in range(NB):
        ke, kt = np.bincount(r.integers(0, ne, ne), minlength=ne), np.bincount(r.integers(0, nt, nt), minlength=nt); kr = kt[t].astype(float); v = w * ke[e] * kr
        P[b] = v @ C / v.sum(); den = np.bincount(se, kr, k); ok = den > 0; ns = np.bincount(eo[ok], minlength=ne); g = ns > 0
        for j in range(len(MAIN)):
            a = np.bincount(se, kr * S[:, j], k)[ok] / den[ok]; q = np.bincount(eo[ok], a, ne)[g] / ns[g]; W[b, j] = (q * ke[g]).sum() / ke[g].sum()
    return P, W


rows, T, ci = [], [], {}
for (im, rg), x in d.groupby(['im', 'regime']):
    subs = {'all': x, 'M>=6': x[x.M >= 6], 'RJB<=30': x[x.rjb <= 30], 'both': x[(x.M >= 6) & (x.rjb <= 30)]}
    if rg == 'R5':
        i = pd.read_csv(f'{ROOT}/data_clean/ita.csv').set_index('rec').loc[x.rec]
        subs.update({'Italy only': x[(i.nation == 'IT').to_numpy()], 'no near-NGA stations': x[~i.station_near_nga.to_numpy()], 'measured RJB only': x[~i.rjb_is_epi.to_numpy()]})
    for sn, z in subs.items():
        for m in ALL:
            c = z[m + '_c']
            rows.append(dict(im=im, regime=rg, subset=sn, method=m, records=z.groupby('seed').size().mean(), events=z.event.nunique(), picp_event=np.average(c, weights=z.w), picp_record=c.mean(), picp_eventmean=unit(z, m, 'c', 'event').mean(), mpiw=z[m + '_n'].mean(), winkler_record=z[m + '_s'].mean(), winkler_event=unit(z, m, 's', 'event').mean(), rmse=(z[m + '_e'] ** 2).mean() ** .5, bias=z[m + '_e'].mean(), inf_frac=z[m + '_inf'].mean()))
    for u in ('event', 'station'):
        T += [dict(im=im, regime=rg, **r) for r in tests(x, u)]
    if im == 'pga' or rg == 'R4':
        P, W = boot(x); j = MAIN.index('P'); pc = lambda v: [float(q) for q in np.percentile(v, [2.5, 97.5])]
        ci[f'{im}|{rg}'] = dict(picp={m: pc(P[:, k]) for k, m in enumerate(ALL)}, winkler={m: pc(W[:, k]) for k, m in enumerate(MAIN)}, ratio_P_over={m: pc(W[:, j] / W[:, k]) for k, m in enumerate(BASE)})
M = pd.DataFrame(rows); T = pd.DataFrame(T); M.to_csv(f'{out}/metrics.csv', index=False); T.to_csv(f'{out}/tests.csv', index=False); json.dump(ci, open(f'{out}/ci.json', 'w'), indent=1)
g = lambda rg, m, k='picp_event', s='all': float(M[(M.im == 'pga') & (M.regime == rg) & (M.subset == s) & (M.method == m)][k].iloc[0])
t = T[(T.im == 'pga') & (T.regime == 'R4') & (T.unit == 'event')].set_index('baseline'); c = ci['pga|R4']; drop = {b: g('R1', b) - g('R4', b) for b in ('B7', 'B8')}
wst = {s: g('R4', 'P', s=s) for s in ('M>=6', 'RJB<=30')}; G = {
    'H1': dict(ok=all(v >= .05 for v in drop.values()), drop=drop),
    'H2': dict(ok=g('R4', 'P') >= .89 and c['picp']['P'][0] >= .87, picp=g('R4', 'P'), ci=c['picp']['P']),
    'H3': dict(ok=bool(t.friedman_p.iloc[0] < .05 and all(t.loc[b, 'P_mean'] < t.loc[b, 'base_mean'] and t.loc[b, 'p_holm'] < .05 for b in ('B7', 'B8'))), friedman_p=float(t.friedman_p.iloc[0]), P=float(t.P_mean.iloc[0]), **{b: [float(t.loc[b, 'base_mean']), float(t.loc[b, 'p_holm'])] for b in ('B7', 'B8')}),
    'H4': dict(ok=c['ratio_P_over']['B2'][1] <= 1.05, ratio=g('R4', 'P', 'winkler_event') / g('R4', 'B2', 'winkler_event'), ci=c['ratio_P_over']['B2']),
    'H5': dict(ok=min(wst.values()) >= .85, picp=wst)}
G['main_claim'] = 'SUPPORTED' if G['H1']['ok'] and G['H2']['ok'] and G['H3']['ok'] else 'NOT SUPPORTED'
json.dump(G, open(f'{out}/gates.json', 'w'), indent=1, default=bool); pd.set_option('display.width', 220)
print(json.dumps(G, indent=1, default=bool))
print(M[(M.im == 'pga') & (M.subset == 'all')].pivot(index='method', columns='regime', values='picp_event').loc[ALL].round(3).to_string())
print(M[(M.im == 'pga') & (M.regime == 'R4') & (M.subset == 'all')].set_index('method')[['picp_event', 'picp_record', 'picp_eventmean', 'mpiw', 'winkler_event', 'rmse', 'inf_frac']].round(3).to_string())

"""Exploratory (AMENDMENTS.md A4): score differences in R4 with two-way bootstrap intervals, same resamples as src/analyze.py. usage: paired_ci.py [im]"""
import sys, glob, json
import numpy as np, pandas as pd
A, NB = .10, 2000; KEEP = ['B8', 'CQRm', 'B3', 'P']; IMS = ['pga', 'sa02', 'sa10']


def one(im):
    x = pd.concat([pd.read_csv(f, dtype={'event': str, 'station': str}) for f in sorted(glob.glob(f'results/pred_*_{im}.csv.gz'))], ignore_index=True); x = x[x.regime == 'R4']
    m = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f'results/explore/matched_*_{im}.csv'))]); assert m.seed.nunique() == 10
    n0 = len(x); x = x.merge(m[['seed', 'rec', 'lo', 'hi']].rename(columns={'lo': 'CQRm_lo', 'hi': 'CQRm_hi'}), on=['seed', 'rec'], validate='1:1'); assert len(x) == n0 == len(m)
    y = x.y.to_numpy(); w = x.w.to_numpy(); C, S, N = [], [], []
    for k in KEEP:
        lo, hi = x[k + '_lo'].to_numpy(), x[k + '_hi'].to_numpy(); f = ~np.isfinite(hi - lo); L, H = np.where(f, x.ymin, lo), np.where(f, x.ymax, hi)
        C.append(((y >= lo) & (y <= hi)).astype(float)); N.append(H - L); S.append(H - L + 2 / A * (np.maximum(L - y, 0) + np.maximum(y - H, 0)))
    C, S, N = map(np.column_stack, (C, S, N)); r = np.random.default_rng(1); e, ne = pd.factorize(x.event)[0], x.event.nunique(); t, nt = pd.factorize(x.station)[0], x.station.nunique()
    se = pd.factorize(x.seed.astype(str) + '|' + x.event)[0]; k = se.max() + 1; eo = np.empty(k, int); eo[se] = e

    def stat(ke, kt):
        kr = kt[t].astype(float); v = w * ke[e] * kr; den = np.bincount(se, kr, k); ok = den > 0; ns = np.bincount(eo[ok], minlength=ne); g = ns > 0
        s = [(np.bincount(eo[ok], np.bincount(se, kr * S[:, j], k)[ok] / den[ok], ne)[g] / ns[g] * ke[g]).sum() / ke[g].sum() for j in range(len(KEEP))]
        return np.r_[v @ C / v.sum(), s]
    z = stat(np.ones(ne, int), np.ones(nt, int)); B = np.array([stat(np.bincount(r.integers(0, ne, ne), minlength=ne), np.bincount(r.integers(0, nt, nt), minlength=nt)) for _ in range(NB)])
    q = lambda v: [float(u) for u in np.percentile(v, [2.5, 97.5])]; J = len(KEEP); p = KEEP.index('P'); o = dict(events=int(ne), stations=int(nt), records=int(n0))
    for j, a in enumerate(KEEP): o[a] = dict(coverage=float(z[j]), coverage_ci=q(B[:, j]), width=float(N[:, j].mean()), score=float(z[J + j]), **({} if a == 'P' else dict(diff=float(z[J + p] - z[J + j]), diff_ci=q(B[:, J + p] - B[:, J + j]))))
    ref = json.load(open('results/out/ci.json'))[f'{im}|R4']; M = pd.read_csv('results/out/metrics.csv'); M = M[(M.im == im) & (M.regime == 'R4') & (M.subset == 'all')].set_index('method')
    for a in ('B8', 'B3', 'P'):   # the published values must be reproduced
        assert np.allclose(o[a]['coverage_ci'], ref['picp'][a], atol=1e-9) and np.allclose([o[a]['coverage'], o[a]['width'], o[a]['score']], M.loc[a, ['picp_event', 'mpiw', 'winkler_event']].astype(float), atol=1e-9), a
        assert np.allclose(q(B[:, J + KEEP.index(a)]), ref['winkler'][a], atol=1e-9)
    return o


if __name__ == '__main__':
    from multiprocessing import Pool; I = sys.argv[1:] or IMS; R = dict(zip(I, Pool(3).map(one, I))); json.dump(R, open('results/explore/sensitivity.json', 'w'), indent=1); print(json.dumps(R, indent=1)); print('published values reproduced')

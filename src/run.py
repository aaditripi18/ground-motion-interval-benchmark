"""Confirmatory run, PROTOCOL.md v1.0. One task = one seed x one target; finished tasks are skipped on restart.
usage: run.py OUT_DIR [--synthetic] [--tasks s:im,s:im] [--procs 4]"""
import os
for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(k, '2')
import sys, time, argparse, warnings
import numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bssa14 import bssa14
warnings.filterwarnings('ignore')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
A, Z, T = .10, 1.645, 2
IMS = ['pga', 'sa02', 'sa10']


# ---------- data ----------
def load(synthetic):
    n = pd.read_csv(f'{ROOT}/data_clean/nga.csv'); i = pd.read_csv(f'{ROOT}/data_clean/ita.csv')
    if synthetic:   # known model with crossed random effects; real targets are overwritten
        r = np.random.default_rng(7)
        for d in (n, i):
            e = d.event.astype('category').cat.codes.to_numpy(); s = d.station.astype('category').cat.codes.to_numpy()
            for im in IMS:
                mu = -4 + .9 * (d.M - 5) - 1.3 * np.log(np.hypot(d.rjb, 4.5)) - .004 * d.rjb - .5 * np.log(d.vs30 / 760)
                d[im] = np.exp(mu + .4 * r.standard_normal(e.max() + 1)[e] + .4 * r.standard_normal(s.max() + 1)[s] + .5 * r.standard_normal(len(d)))
    return n, i


def X(d):
    return np.column_stack([d.M, d.rjb, np.log(np.hypot(d.rjb, 4.5)), np.log(d.vs30), d.depth, d.mech == 'NF', d.mech == 'TF']).astype(float)


def region(d):
    la, lo = d.elat, d.elon
    ij = (la.between(30, 46) & lo.between(128, 146)) | (la.between(36, 47.5) & lo.between(6, 19))
    ct = (la.between(20, 50) & lo.between(73, 119)) | (la.between(35.5, 42.5) & lo.between(25.5, 45))
    return np.where(ij, 'IJ', np.where(ct, 'CT', 'G'))


# ---------- learners ----------
def pin(y, q, t):
    e = y - q
    return np.mean(np.maximum(t * e, (t - 1) * e))


def folds(g):
    """Event-grouped 3 folds: largest groups first, each to the currently smallest fold."""
    c = pd.Series(g).value_counts(); c = c.sort_index().sort_values(ascending=False, kind='stable'); size, where = [0, 0, 0], {}
    for k, v in c.items():
        j = int(np.argmin(size)); size[j] += v; where[k] = j
    f = np.array([where[k] for k in g]); return [(np.flatnonzero(f != j), np.flatnonzero(f == j)) for j in range(3)]


def pick(cfgs, loss, g):
    f = folds(g)
    return min(cfgs, key=lambda c: np.mean([loss(c, a, b) for a, b in f]))


LG = [dict(num_leaves=l, min_data_in_leaf=m) for l in (15, 31) for m in (20, 60)]


def lgb(x, y, c, seed, q=None):
    import lightgbm as L
    k = dict(objective='quantile', alpha=q) if q else dict(objective='regression')
    return L.train(dict(learning_rate=.05, seed=seed, num_threads=T, verbose=-1, deterministic=True, force_row_wise=True, **c, **k), L.Dataset(x, y, params=dict(verbose=-1)), 400)


def lgb_q(x, y, g, seed):
    c = pick(LG, lambda c, a, b: sum(pin(y[b], lgb(x[a], y[a], c, seed, q).predict(x[b]), q) for q in (.05, .95)), g)
    m = [lgb(x, y, c, seed, q) for q in (.05, .95)]
    return lambda z: np.sort(np.column_stack([k.predict(z) for k in m]), 1)


def lgb_m(x, y, g, seed):
    c = pick(LG, lambda c, a, b: np.mean((y[b] - lgb(x[a], y[a], c, seed).predict(x[b])) ** 2), g)
    m = lgb(x, y, c, seed)
    return m.predict


def qrf(x, y, g, seed):
    """Quantile regression forest (leaf co-membership weights) on LightGBM random-forest trees: 63.2% subsample per tree, feature subset per node."""
    import lightgbm as L
    from scipy import sparse

    def fit(x, y, c):
        rf = L.train(dict(boosting='rf', objective='regression', bagging_freq=1, bagging_fraction=.632, feature_fraction_bynode=c[1] / x.shape[1] + 1e-6, num_leaves=4096, min_data_in_leaf=c[0], min_sum_hessian_in_leaf=0, seed=seed, num_threads=T, verbose=-1, deterministic=True, force_row_wise=True), L.Dataset(x, y, params=dict(verbose=-1)), 500)
        off = np.arange(rf.num_trees() + 1) * 4096; o = np.argsort(y, kind='stable')

        def mat(z):
            l = rf.predict(z, pred_leaf=True).astype(np.int64) + off[:-1]
            return sparse.csr_matrix((np.ones(l.size, np.float32), l.ravel(), np.arange(0, l.size + 1, l.shape[1])), (len(z), off[-1]))
        tr = mat(x[o]); cnt = np.asarray(tr.sum(0)).ravel(); tr = tr.multiply(1 / np.maximum(cnt, 1)).tocsc().T.tocsr(); ys = y[o]

        def pred(z):
            out = []
            for k in range(0, len(z), 1000):
                w = np.cumsum((mat(z[k:k + 1000]) @ tr).toarray(), 1); w /= w[:, -1:]
                out.append(np.column_stack([ys[np.minimum((w < q).sum(1), len(ys) - 1)] for q in (.05, .95)]))
            return np.vstack(out)
        return pred
    c = pick([(l, f) for l in (5, 15) for f in (2, 4)], lambda c, a, b: (lambda p: pin(y[b], p[:, 0], .05) + pin(y[b], p[:, 1], .95))(fit(x[a], y[a], c)(x[b])), g)
    return fit(x, y, c)


def nets(x, y, g, seed):
    """NumPy implementation: two hidden ReLU layers, Gaussian output, Adam with L2 weight decay."""
    def fwd(P, a):
        h1 = np.maximum(a @ P[0] + P[1], 0); h2 = np.maximum(h1 @ P[2] + P[3], 0)
        return h1, h2, h2 @ P[4] + P[5]

    def grad(P, a, b, wd):
        h1, h2, o = fwd(P, a); raw = o[:, 1]; lv = np.clip(raw, -7, 5); iv = np.exp(-lv); e = o[:, 0] - b; n = len(b)
        go = np.column_stack([2 * e * iv, (1 - e * e * iv) * ((raw > -7) & (raw < 5))]) / n
        g2 = (go @ P[4].T) * (h2 > 0); g1 = (g2 @ P[2].T) * (h1 > 0)
        G = [a.T @ g1, g1.sum(0), h1.T @ g2, g2.sum(0), h2.T @ go, go.sum(0)]
        return [u + wd * p for u, p in zip(G, P)]

    def fit(x, y, c, s, ep=200, bs=256):
        r = np.random.default_rng(s); mx, sx, my, sy = x.mean(0), x.std(0) + 1e-9, y.mean(), y.std(); F = np.float32; w, wd = c
        a = ((x - mx) / sx).astype(F); b = ((y - my) / sy).astype(F); P = []
        for i, o in ((x.shape[1], w), (w, w), (w, 2)):
            k = 1 / np.sqrt(i); P += [r.uniform(-k, k, (i, o)).astype(F), r.uniform(-k, k, o).astype(F)]
        m = [np.zeros_like(p) for p in P]; v = [np.zeros_like(p) for p in P]; t = 0
        for _ in range(ep):
            q = r.permutation(len(a))
            for j in range(0, len(a), bs):
                i = q[j:j + bs]; t += 1; l = F(1e-3 * np.sqrt(1 - .999 ** t) / (1 - .9 ** t))
                for p, u, mm, vv in zip(P, grad(P, a[i], b[i], F(wd)), m, v):
                    mm *= F(.9); mm += F(.1) * u; vv *= F(.999); vv += F(.001) * u * u; p -= l * mm / (np.sqrt(vv) + F(1e-8))

        def pred(z):
            o = fwd(P, ((z - mx) / sx).astype(F))[2].astype(float)
            return o[:, 0] * sy + my, np.exp(np.clip(o[:, 1], -7, 5)) * sy ** 2
        return pred

    def nll(c, a, b):
        m, v = fit(x[a], y[a], c, seed)(x[b])
        return np.mean(np.log(v) + (y[b] - m) ** 2 / v)
    c = pick([(w, d) for w in (64, 128) for d in (1e-4, 1e-2)], nll, g); E = [fit(x, y, c, seed * 10 + k) for k in range(5)]

    def pred(z):
        m, v = map(np.array, zip(*[f(z) for f in E]))
        return m.mean(0), np.sqrt((v + m ** 2).mean(0) - m.mean(0) ** 2)
    pred.grad, pred.fwd = grad, fwd
    return pred


def gp_obj(p, a, b):
    """Negative log marginal likelihood (constant dropped) and gradient; p = log length scales, log sf, log sn."""
    from scipy.linalg import cho_factor, cho_solve, lapack
    n, D = a.shape; q = a / np.exp(p[:D]); s2 = (q ** 2).sum(1); r = np.sqrt(5 * np.maximum(s2[:, None] + s2[None] - 2 * q @ q.T, 1e-12))
    sf, sn = np.exp(2 * p[D]), np.exp(2 * p[D + 1]); ex = np.exp(-r); K = sf * (1 + r + r * r / 3) * ex; H = sf * 5 / 3 * (1 + r) * ex; Ky = K.copy(); Ky[np.diag_indices(n)] += sn + 1e-6
    L = cho_factor(Ky, lower=True); al = cho_solve(L, b); f = .5 * b @ al + np.log(np.diag(L[0])).sum()
    Ki = lapack.dpotri(L[0], lower=1)[0]; Ki = np.tril(Ki) + np.tril(Ki, -1).T; W = Ki - np.outer(al, al); WH = W * H; rs = WH.sum(1)
    gl = [.5 * (2 * rs @ q[:, d] ** 2 - 2 * q[:, d] @ WH @ q[:, d]) for d in range(D)]
    return f, np.array(gl + [(W * K).sum(), sn * np.trace(W)]), L, al


def gp(x, y, seed, steps=100):
    from scipy.linalg import solve_triangular
    i = np.random.default_rng(seed).permutation(len(x))[:3000]; x, y = x[i], y[i]
    mx, sx, my, sy = x.mean(0), x.std(0) + 1e-9, y.mean(), y.std(); a, b = (x - mx) / sx, (y - my) / sy; D = x.shape[1]
    p = np.r_[np.zeros(D + 1), -1.]; m = np.zeros(D + 2); v = np.zeros(D + 2)
    for t in range(1, steps + 1):
        g = gp_obj(p, a, b)[1]; m = .9 * m + .1 * g; v = .999 * v + .001 * g * g; p = p - .1 * (m / (1 - .9 ** t)) / (np.sqrt(v / (1 - .999 ** t)) + 1e-8)
    _, _, L, al = gp_obj(p, a, b); l, sf, sn = np.exp(p[:D]), np.exp(2 * p[D]), np.exp(2 * p[D + 1])

    def pred(z):
        M, S = [], []
        for k in range(0, len(z), 2000):
            q, c = (z[k:k + 2000] - mx) / sx / l, a / l; r = np.sqrt(5 * np.maximum((c ** 2).sum(1)[:, None] + (q ** 2).sum(1)[None] - 2 * c @ q.T, 1e-12))
            Ks = sf * (1 + r + r * r / 3) * np.exp(-r); u = solve_triangular(L[0], Ks, lower=True); M.append(Ks.T @ al); S.append(np.maximum(sf - (u ** 2).sum(0), 0) + sn)
        return np.concatenate(M) * sy + my, np.sqrt(np.concatenate(S)) * sy
    return pred


def fx(d):
    M, R = d.M.to_numpy(), np.hypot(d.rjb, 4.5).to_numpy(); l = np.log(R)
    return np.column_stack([np.ones(len(d)), M, M ** 2, np.maximum(M - 5.5, 0), l, (M - 4.5) * l, R, np.log(d.vs30 / 760), d.mech == 'NF', d.mech == 'TF']).astype(float)


def lme(d, y):
    """Maximum likelihood, crossed event + station intercepts; the station block is eliminated analytically."""
    from scipy import sparse, optimize
    F = fx(d); m, s = F.mean(0), F.std(0); m[0], s[0] = 0, 1; F = (F - m) / s; n = len(y); B = np.column_stack([F, y])
    e, ne = pd.factorize(d.event)[0], d.event.nunique(); t, nt = pd.factorize(d.station)[0], d.station.nunique(); o = np.ones(n)
    Ze = sparse.csr_matrix((o, (np.arange(n), e))); Zt = sparse.csr_matrix((o, (np.arange(n), t)))
    ce, ct, Cx = np.bincount(e), np.bincount(t), (Ze.T @ Zt).toarray(); be, bt, BB = Ze.T @ B, Zt.T @ B, B.T @ B

    def ev(p):
        le, lt = np.exp(p); dt = ct + 1 / lt; S = np.diag(ce + 1 / le) - (Cx / dt) @ Cx.T; L = np.linalg.cholesky(S)
        r = np.linalg.solve(L, be - (Cx / dt) @ bt); G = BB - (bt.T / dt) @ bt - r.T @ r
        b = np.linalg.solve(G[:-1, :-1], G[:-1, -1]); rss = G[-1, -1] - G[:-1, -1] @ b
        ld = 2 * np.log(np.diag(L)).sum() + np.log(dt).sum() + ne * p[0] + nt * p[1]
        return n * np.log(rss / n) + ld, b, rss / n
    p = optimize.minimize(lambda p: ev(np.clip(p, -8, 5))[0], [-1., -1.], method='Nelder-Mead', options=dict(xatol=1e-3, fatol=1e-4)).x
    _, b, s2 = ev(np.clip(p, -8, 5)); v = s2 * np.exp(np.clip(p, -8, 5))
    return (lambda q: ((fx(q) - m) / s) @ b), np.sqrt(s2 + v.sum()), dict(tau=v[0] ** .5, phi_s2s=v[1] ** .5, phi0=s2 ** .5)


# ---------- calibration ----------
def split_q(s):
    k = int(np.ceil((1 - A) * (len(s) + 1)))
    return np.sort(s)[k - 1] if k <= len(s) else np.inf


def upper(S, w, inf):
    """Largest s with (weight of calibration scores >= s) + inf > A * total."""
    tot = w.sum() + inf
    if inf > A * tot + 1e-9:      # tolerance: an exact tie F = A is not covered
        return np.inf
    o = np.argsort(-S, kind='stable'); c = np.cumsum(w[o]) + inf
    return S[o][min(np.searchsorted(c, A * tot + 1e-9, side='right'), len(S) - 1)]


def crossed(cal, S, known, te, group=None):
    """Section 6. cal: event, station of calibration records with scores S. known: all non-withheld records with
    calibration-role event. te: test event, station. group: optional event label (M < 6 or >= 6) restricting I."""
    ce = cal.event.to_numpy(); R0 = cal.groupby('event').size().to_dict(); have = set(zip(cal.event, cal.station)); col = {}
    for e, s in zip(known.event, known.station):
        if (e, s) not in have:
            col.setdefault(s, []).append(e)
    cache, out = {}, np.empty(len(te))
    for k, (e, s, isc) in enumerate(zip(te.event, te.station, te.event_cal)):
        g = None if group is None else te.big.iloc[k]; ok = np.ones(len(ce), bool) if group is None else group[ce].to_numpy() == g
        x = tuple(sorted(v for v in col.get(s, []) if v != e and (group is None or group[v] == g))); key = (x, e if isc else None, g)
        if key not in cache:
            R = dict(R0); inf = 0.
            for v in x:
                R[v] = R.get(v, 0) + 1; inf += 1 / R[v]
            if isc:
                R[e] = R.get(e, 0) + 1; inf += 1 / R[e]
            else:
                inf += 1.
            cache[key] = upper(S[ok], np.array([1 / R[v] for v in ce[ok]]), inf)
        out[k] = cache[key]
    return out


def one_way(g, S):      # one grouping factor: equal weight per group, new group at +inf
    c = pd.Series(g).value_counts(); return upper(S, 1 / c.loc[g].to_numpy(), 1.)


# ---------- one task ----------
def task(a):
    out, syn, seed, im = a; fn = f'{out}/pred_s{seed}_{im}.csv.gz'
    if os.path.exists(fn):
        return fn, 0, {}
    t0 = time.time(); n, ita = load(syn); sp = pd.read_csv(f'{ROOT}/splits/splits.csv'); sp = sp[sp.seed == seed].drop(columns='seed')
    n = n.merge(sp, on='rec', validate='1:1'); rs = 20261222 + seed; f = n[n.regime == 'fit'].reset_index(drop=True)
    te = n[n.regime != 'fit'].copy(); it = ita.assign(regime='R5', event_role='ita', station_role='ita')
    q = pd.concat([te, it], ignore_index=True); q['event_cal'] = q.event_role == 'cal'; q['big'] = q.M >= 6
    y = np.log(f[im].to_numpy()); xf, xq = X(f), X(q); g = f.event.to_numpy(); I, tm = {}, {}

    def put(k, lo, hi, t):
        I[k] = (np.asarray(lo, float), np.asarray(hi, float)); tm[k] = round(time.time() - t, 1)
    t = time.time(); mu, sg = bssa14(im, q.M, q.rjb, q.vs30, q.mech, region(q)); put('B1', mu - Z * sg, mu + Z * sg, t)
    t = time.time(); h, s, vc = lme(f, y); m = h(q); put('B2', m - Z * s, m + Z * s, t)
    t = time.time(); p = qrf(xf, y, g, rs)(xq); put('B3', p[:, 0], p[:, 1], t)
    t = time.time(); p = lgb_q(xf, y, g, rs)(xq); put('B4', p[:, 0], p[:, 1], t)
    t = time.time(); m, s = nets(xf, y, g, rs)(xq); put('B5', m - Z * s, m + Z * s, t)
    t = time.time(); m, s = gp(xf, y, rs)(xq); put('B6', m - Z * s, m + Z * s, t)
    c = np.random.default_rng(rs + 1000).permutation(len(f)) < len(f) // 4; r = ~c
    t = time.time(); h = lgb_m(xf[r], y[r], g[r], rs); d = split_q(abs(y[c] - h(xf[c]))); m = h(xq); put('B7', m - d, m + d, t)
    score = lambda p, y: np.maximum(p[:, 0] - y, y - p[:, 1])
    t = time.time(); h = lgb_q(xf[r], y[r], g[r], rs); d = split_q(score(h(xf[c]), y[c])); p = h(xq); put('B8', p[:, 0] - d, p[:, 1] + d, t)
    # CES-CP and ablations
    et, st = f.event_role.to_numpy(), f.station_role.to_numpy(); tr = (et == 'train') & (st == 'train'); ca = (et == 'cal') & (st == 'cal')
    known = n[(n.event_role == 'cal') & (n.regime != 'R1')][['event', 'station']]; cal = f.loc[ca, ['event', 'station']]
    t = time.time(); h = lgb_q(xf[tr], y[tr], g[tr], rs); S = score(h(xf[ca]), y[ca]); p = h(xq); d = crossed(cal, S, known, q); put('P', p[:, 0] - d, p[:, 1] + d, t)
    d = split_q(S); put('P-pool', p[:, 0] - d, p[:, 1] + d, t)
    big = n.drop_duplicates('event').set_index('event').M >= 6; d = crossed(cal, S, known, q, big); put('P-Mw', p[:, 0] - d, p[:, 1] + d, t)
    t = time.time(); h = lgb_m(xf[tr], y[tr], g[tr], rs); m = h(xq); d = crossed(cal, abs(y[ca] - h(xf[ca])), known, q); put('P-abs', m - d, m + d, t)
    for k, role, grp in (('P-event', et, 'event'), ('P-station', st, 'station')):
        t = time.time(); a_, b_ = role != 'cal', role == 'cal'; h = lgb_q(xf[a_], y[a_], g[a_], rs); p = h(xq)
        d = one_way(f[grp].to_numpy()[b_], score(h(xf[b_]), y[b_])); put(k, p[:, 0] - d, p[:, 1] + d, t)
    # weights of Section 7
    sc = n[(n.station_role == 'cal') & (n.regime != 'R1')].groupby('event').size()
    w = 1 / (1 + q.event.map(sc).fillna(0).to_numpy(float)); r5 = (q.regime == 'R5').to_numpy(); w[r5] = 1 / q[r5].groupby('event').event.transform('size')
    o = pd.DataFrame(dict(seed=seed, im=im, regime=q.regime, rec=q.rec, event=q.event, station=q.station, M=q.M, rjb=q.rjb, w=w, y=np.log(q[im]), ymin=y.min(), ymax=y.max()))
    for k, (lo, hi) in I.items():
        assert not np.isnan(lo).any() and not np.isnan(hi).any(), k
        o[k + '_lo'], o[k + '_hi'] = lo, hi
    o.to_csv(fn + '.tmp', index=False, compression='gzip', float_format='%.6g'); os.replace(fn + '.tmp', fn)
    return fn, round(time.time() - t0), {**tm, **{k: round(v, 3) for k, v in vc.items()}}


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('out'); p.add_argument('--synthetic', action='store_true'); p.add_argument('--tasks'); p.add_argument('--procs', type=int, default=4); a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    J = [(int(s), i) for s, i in (v.split(':') for v in a.tasks.split(','))] if a.tasks else [(s, i) for i in IMS for s in range(10)]
    t0 = time.time()
    with Pool(a.procs, maxtasksperchild=1) as pool:
        for k, r in enumerate(pool.imap_unordered(task, [(a.out, a.synthetic, *j) for j in J]), 1):
            print(k, len(J), round(time.time() - t0), *r, flush=True)
    print('ALL DONE', round(time.time() - t0), flush=True)

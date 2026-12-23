"""Exploratory (AMENDMENTS.md A4): CQR with the training and calibration sizes of CES-CP, drawn at record level. usage: matched_cqr.py [procs]"""
import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from run import *
OUT = f'{ROOT}/results/explore'; score = lambda p, y: np.maximum(p[:, 0] - y, y - p[:, 1])


def cqr(xf, y, g, r, c, xq, rs):
    h = lgb_q(xf[r], y[r], g[r], rs); d = split_q(score(h(xf[c]), y[c])); p = h(xq); return p[:, 0] - d, p[:, 1] + d


def job(a):
    seed, im, check = a; t0 = time.time(); n, _ = load(False); sp = pd.read_csv(f'{ROOT}/splits/splits.csv'); n = n.merge(sp[sp.seed == seed].drop(columns='seed'), on='rec', validate='1:1')
    f = n[n.regime == 'fit'].reset_index(drop=True); q = n[n.regime == 'R4'].reset_index(drop=True); y = np.log(f[im].to_numpy()); g = f.event.to_numpy(); xf, xq = X(f), X(q); rs = 20261222 + seed
    if check:   # the unchanged CQR of the main run must be reproduced
        c = np.random.default_rng(rs + 1000).permutation(len(f)) < len(f) // 4; lo, hi = cqr(xf, y, g, ~c, c, xq, rs)
        s = pd.read_csv(f'{ROOT}/results/pred_s{seed}_{im}.csv.gz'); s = s[s.regime == 'R4'].set_index('rec').loc[q.rec]
        return f'CHECK s{seed} {im}: max difference from saved CQR limits {max(abs(s.B8_lo - lo).max(), abs(s.B8_hi - hi).max()):.1e}'
    nt = int(((f.event_role == 'train') & (f.station_role == 'train')).sum()); nc = int(((f.event_role == 'cal') & (f.station_role == 'cal')).sum())
    i = np.random.default_rng(rs + 2000).permutation(len(f)); r, c = i[:nt], i[nt:nt + nc]; lo, hi = cqr(xf, y, g, r, c, xq, rs)
    pd.DataFrame(dict(seed=seed, im=im, rec=q.rec, lo=lo, hi=hi, n_train=nt, n_cal=nc)).to_csv(f'{OUT}/matched_s{seed}_{im}.csv', index=False, float_format='%.6g')
    return f's{seed} {im}: {nt} train, {nc} calibration, {len(f)} available, {time.time() - t0:.0f} s'


if __name__ == '__main__':
    J = [(0, 'pga', 1)] + [(s, i, 0) for i in IMS for s in range(10)]
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 4, maxtasksperchild=1) as p:
        for k in p.imap_unordered(job, J): print(k, flush=True)
    print('ALL DONE', flush=True)

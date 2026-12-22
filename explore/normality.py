"""Shapiro-Wilk test of the paired event-level score differences, CES-CP minus each baseline; PGA, regime R4."""
import glob
import numpy as np, pandas as pd
from scipy import stats
d = pd.concat([pd.read_csv(f, dtype={'event': str}) for f in sorted(glob.glob('results/pred_*_pga.csv.gz'))]); d = d[d.regime == 'R4']


def score(m):
    lo, hi = d[m + '_lo'], d[m + '_hi']; inf = ~np.isfinite(hi - lo); lo, hi = lo.where(~inf, d.ymin), hi.where(~inf, d.ymax)
    s = hi - lo + 20 * ((lo - d.y).clip(lower=0) + (d.y - hi).clip(lower=0))
    return s.groupby([d.seed, d.event]).mean().groupby(level=1).mean()


p = score('P')
for b in ('B1', 'B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8'):
    x = p - score(b); print(b, 'skewness %.1f' % stats.skew(x), 'Shapiro-Wilk P %.1e' % stats.shapiro(x).pvalue)

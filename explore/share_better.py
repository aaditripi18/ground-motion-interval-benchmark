"""Share of held-out earthquakes for which split conformal (B7) scores better than CES-CP (P); PGA, regime R4."""
import glob
import numpy as np, pandas as pd
d = pd.concat([pd.read_csv(f, dtype={'event': str}) for f in sorted(glob.glob('results/pred_*_pga.csv.gz'))]); d = d[d.regime == 'R4']


def score(m):
    lo, hi = d[m + '_lo'], d[m + '_hi']; inf = ~np.isfinite(hi - lo); lo, hi = lo.where(~inf, d.ymin), hi.where(~inf, d.ymax)
    s = hi - lo + 20 * ((lo - d.y).clip(lower=0) + (d.y - hi).clip(lower=0))
    return s.groupby([d.seed, d.event]).mean().groupby(level=1).mean()


b, p = score('B7'), score('P'); print(len(p), 'earthquakes; B7 better for %.1f%%; mean scores B7 %.2f, P %.2f' % (100 * (b < p).mean(), b.mean(), p.mean()))

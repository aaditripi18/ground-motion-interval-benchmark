"""Figures 1-5 from the result files. Run from the project root with a Python that has matplotlib.
usage: make_figures.py [names...]   (default: all)"""
import json, os, sys
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
OUT = 'paper/figures'; os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({'font.family': 'Arial', 'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8, 'xtick.labelsize': 7.5, 'ytick.labelsize': 8, 'legend.fontsize': 7.5,
                     'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 1, 'xtick.major.width': 1, 'ytick.major.width': 1, 'xtick.minor.width': 1, 'ytick.minor.width': 1,
                     'axes.edgecolor': '#52514e', 'xtick.color': '#52514e', 'ytick.color': '#0b0b0b', 'text.color': '#0b0b0b', 'axes.labelcolor': '#0b0b0b', 'mathtext.default': 'regular'})
FAM = {'conv': ('#2a78d6', 'o', 'Classical or machine learning'), 'rec': ('#eb6834', 's', 'Conformal, random records held out'), 'ces': ('#1baf7a', 'D', 'Conformal, events and stations held out')}
NAME = {'B1': 'BSSA14', 'B2': 'Mixed-effects', 'B3': 'Quantile forest', 'B4': 'LightGBM quantile', 'B5': 'Neural ensemble', 'B6': 'Gaussian process', 'B7': 'Split conformal', 'B8': 'CQR', 'P': 'CES-CP'}
fam = lambda m: 'rec' if m in ('B7', 'B8') else 'conv' if m[0] == 'B' else 'ces'
REG = {'R1': 'Random', 'R2': 'Unseen event', 'R3': 'Unseen station', 'R4': 'Both unseen', 'R5': 'New region (ITA18)'}
IM = {'pga': 'PGA', 'sa02': 'SA(0.2 s)', 'sa10': 'SA(1.0 s)'}
M = pd.read_csv('results/out/metrics.csv'); CI = json.load(open('results/out/ci.json')); MAIN = list(NAME)
get = lambda im, rg, m, k, s='all': float(M[(M.im == im) & (M.regime == rg) & (M.subset == s) & (M.method == m)][k].iloc[0])


def save(f, n):
    f.savefig(f'{OUT}/{n}.pdf', bbox_inches='tight', pad_inches=.03); f.savefig(f'{OUT}/{n}.png', dpi=600, bbox_inches='tight', pad_inches=.03); plt.close(f); print(n)


def tag(ax, s, x=-.02, y=1.04):
    ax.text(x, y, s, transform=ax.transAxes, fontweight='bold', fontsize=8.5, ha='right', va='bottom')


def fig1():
    n, i = pd.read_csv('data_clean/nga.csv'), pd.read_csv('data_clean/ita.csv')
    f = plt.figure(figsize=(7.1, 2.75)); g = f.add_gridspec(1, 3, width_ratios=[1, 1, 1.45], wspace=.32)
    for k, (d, t, c) in enumerate(((n, 'NGA-West2', '#52514e'), (i, 'ITA18', '#52514e'))):
        a = f.add_subplot(g[k]); a.scatter(d.rjb.clip(lower=.1), d.M, s=2, c=c, alpha=.25, lw=0, rasterized=True); a.set_xscale('log'); a.set_xlim(.09, 330); a.set_ylim(2.9, 8.1)
        a.set_xticks([.1, 1, 10, 100], ['≤0.1', '1', '10', '100']); a.set_xlabel('Joyner–Boore distance (km)'); a.set_title(f'{t}\n{len(d) if len(d) < 10000 else format(len(d), ',')} records, {d.event.nunique()} events', loc='left'); tag(a, 'ab'[k])
        if k == 0: a.set_ylabel('Moment magnitude')
    a = f.add_subplot(g[2]); a.set_xlim(-.1, 1.01); a.set_ylim(1.01, -.1); a.axis('off'); tag(a, 'c', -.03, 1.04)
    e = [0, .4, .7, 1]; lab = ['Train (60%)', 'Calib. (20%)', 'Test (20%)']; g1 = '#52514e'
    col = {(0, 0): '#b9d3f3', (1, 1): '#a5dfc8', (0, 1): '#e6edf5', (1, 0): '#e6edf5', (2, 2): '#f7c7b0'}
    for r in range(3):
        for c in range(3):
            a.add_patch(Rectangle((e[c], e[r]), e[c + 1] - e[c], e[r + 1] - e[r], fc=col.get((r, c), '#f1f0ea'), ec='white', lw=2))
    q = dict(ha='center', va='center', fontsize=7); a.text(.2, .2, 'CES-CP\ntraining', **q); a.text(.55, .55, 'CES-CP\ncalibration', **q); a.text(.55, .2, 'Unused by\nCES-CP', color=g1, **q); a.text(.2, .55, 'Unused by\nCES-CP', color=g1, **q)
    a.text(.36, .86, 'Unseen event (R2)', **q); a.text(.86, .36, 'Unseen station (R3)', rotation=90, **q); a.text(.86, .86, 'Both\nunseen\n(R4)', fontweight='bold', **q)
    for k in range(3):
        a.text((e[k] + e[k + 1]) / 2, -.02, lab[k], ha='center', va='bottom', fontsize=6.2, color=g1); a.text(-.02, (e[k] + e[k + 1]) / 2, lab[k], ha='right', va='center', rotation=90, fontsize=6.2, color=g1)
    a.set_title('Roles of events (rows)\nand stations (columns)', loc='left'); save(f, 'Figure_1')


def fig2():
    f, A = plt.subplots(1, 5, figsize=(7.1, 3.1), sharey=True); y = np.arange(len(MAIN))[::-1]
    for a, rg in zip(A, REG):
        a.axvline(.9, color='#52514e', lw=1, ls=(0, (4, 3)), zorder=.9)
        for yy, m in zip(y, MAIN):
            c, k, _ = FAM[fam(m)]; lo, hi = CI[f'pga|{rg}']['picp'][m]; p = get('pga', rg, m, 'picp_event')
            a.plot([lo, hi], [yy, yy], color=c, lw=1.4, solid_capstyle='butt', marker='|', ms=5, mew=1); hollow = m == 'B1' and rg != 'R5'
            a.plot(p, yy, k, ms=3.6 if m == 'P' else 4, mfc='white' if hollow else c, mec=c if hollow else 'white', mew=1.1 if hollow else 0); a.text(1.005, yy, f'{100 * p:.1f}', fontsize=6.6, va='center', color='#52514e')
        a.set_xlim(.54, .985); a.set_xticks([.6, .75, .9], ['60', '75', '90']); a.set_title(REG[rg].replace(' (ITA18)', '\n(ITA18)') if rg == 'R5' else REG[rg], fontweight='bold' if rg == 'R4' else 'normal'); a.grid(axis='x', color='#e1e0d9', lw=1); a.set_axisbelow(True); a.tick_params(axis='y', length=0)
    A[0].set_yticks(y, [NAME[m] for m in MAIN]); A[2].set_xlabel('Event-balanced coverage of 90% intervals (%), PGA')
    h = [Line2D([], [], marker=k, color=c, mec='white', ms=6, lw=1.6, label=l) for c, k, l in FAM.values()]
    f.legend(handles=h, loc='lower center', ncol=3, frameon=False, bbox_to_anchor=(.5, -.07)); f.subplots_adjust(wspace=.3, bottom=.16); save(f, 'Figure_2')


def fig3():
    f, A = plt.subplots(1, 3, figsize=(7.1, 2.8)); off = json.load(open('paper/fig3_offsets.json')) if os.path.exists('paper/fig3_offsets.json') else {}
    for a, im, t in zip(A, IM, 'abc'):
        a.axvline(90, color='#52514e', lw=1, ls=(0, (4, 3)), zorder=.9)
        for m in MAIN:
            c, k, _ = FAM[fam(m)]; x, y = 100 * get(im, 'R4', m, 'picp_event'), get(im, 'R4', m, 'winkler_event'); hol = m == 'B1'
            a.plot(x, y, k, ms=6.5, mfc='white' if hol else c, mec=c if hol else 'white', mew=1.1 if hol else 1); dx, dy, ha = off.get(im, {}).get(m, [5, 4, 'left']); a.annotate(NAME[m], (x, y), (dx, dy), textcoords='offset points', fontsize=6.8, ha=ha, zorder=1.5, bbox=dict(fc='white', ec='none', lw=0, pad=.6))
        a.set_title(IM[im], loc='left'); tag(a, t); a.set_xlim(74, 95); a.margins(y=.12); a.grid(color='#e1e0d9', lw=1); a.set_axisbelow(True); a.set_xlabel('Coverage (%), both unseen')
    A[0].set_ylabel('Mean interval score (lower is better)'); h = [Line2D([], [], marker=k, color=c, mec='white', ms=6.5, lw=0, label=l) for c, k, l in FAM.values()]
    f.legend(handles=h, loc='lower center', ncol=3, frameon=False, bbox_to_anchor=(.5, -.08)); f.subplots_adjust(wspace=.3, bottom=.18); save(f, 'Figure_3')


def fig4():
    R = [('B8', 'Random records (CQR)'), ('P-station', 'Stations only'), ('P-event', 'Events only'), ('P-pool', 'Both, unweighted'), ('P', 'Both, crossed weights (CES-CP)')]; f, A = plt.subplots(1, 2, figsize=(7.1, 2.3), sharey=True); y = np.arange(5)[::-1]
    for j, (im, k) in enumerate(zip(IM, 'oDs')):
        c = ['#86b6ef', '#2a78d6', '#104281'][j]
        for yy, (m, _) in zip(y, R):
            v = yy + .22 * (1 - j); lo, hi = CI[f'{im}|R4']['picp'][m]; A[0].plot([100 * lo, 100 * hi], [v, v], color=c, lw=1.5, solid_capstyle='round'); A[0].plot(100 * get(im, 'R4', m, 'picp_event'), v, k, ms=5, mfc=c, mec='white', mew=1)
            A[1].plot(get(im, 'R4', m, 'mpiw'), v, k, ms=5.5, mfc=c, mec='white', mew=1)
    A[0].axvline(90, color='#52514e', lw=1, ls=(0, (4, 3)), zorder=.9); A[0].set_xticks([80, 85, 90]); A[0].set_yticks(y, [n for _, n in R]); A[0].set_xlabel('Coverage (%), both unseen'); A[1].set_xlabel('Mean interval width (ln units), both unseen'); A[0].set_ylabel('Held out for calibration')
    for a, t in zip(A, 'ab'): a.grid(axis='x', color='#e1e0d9', lw=1); a.set_axisbelow(True); a.tick_params(axis='y', length=0); tag(a, t)
    f.legend(handles=[Line2D([], [], marker=k, color=c, mec='white', ms=5.5, lw=1.5, label=IM[i]) for i, k, c in zip(IM, 'oDs', ['#86b6ef', '#2a78d6', '#104281'])], loc='lower center', ncol=3, frameon=False, bbox_to_anchor=(.55, -.13)); f.subplots_adjust(wspace=.08, bottom=.2); save(f, 'Figure_4')


def fig5():
    H = json.load(open('explore/transfer_hist.json')); T = pd.read_csv('explore/transfer.csv'); f, A = plt.subplots(1, 4, figsize=(7.1, 2.4), gridspec_kw=dict(width_ratios=[1, 1, 1, 1.25], wspace=.3)); x = np.array(H['x']); b, o = FAM['conv'][0], FAM['rec'][0]
    for a, im, t in zip(A, IM, 'abc'):
        for rg, c, l in (('R4', b, '-'), ('R5', o, '--')):
            a.plot(x, H[im][rg], color=c, lw=1.6, ls=l); v = T[(T.im == im) & (T.method == 'P') & (T.regime == rg)].bias.iloc[0]; a.plot([v, v], [0, .045], color=c, lw=2.2)
        a.axvline(0, color='#52514e', lw=1, zorder=0); a.set_xlim(-3.5, 3.5); a.set_xticks([-2, 0, 2]); a.set_ylim(0, .56); a.set_title(IM[im], loc='left'); tag(a, t); a.set_yticks([0, .2, .4])
        if t != 'a': a.set_yticklabels([])
    A[0].set_ylabel('Density'); A[1].set_xlabel('ln(observed) − centre of CES-CP interval')
    a = A[3]; y = np.arange(3)[::-1]
    for yy, im in zip(y, IM):
        r = T[(T.im == im) & (T.method == 'P') & (T.regime == 'R5')].iloc[0]; p, q = 100 * r.cover, 100 * r.cover_if_global_bias_removed; a.plot([p, q], [yy, yy], color='#c3c2b7', lw=1.5, zorder=1); a.plot(p, yy, 's', ms=6.5, mfc=o, mec='white'); a.plot(q, yy, 's', ms=6, mfc='white', mec=o, mew=1.2)
    a.axvline(90, color='#52514e', lw=1, ls=(0, (4, 3)), zorder=.9); a.set_yticks(y, [IM[i] for i in IM]); a.set_xticks([80, 85, 90]); a.set_ylim(-.6, 2.6); a.yaxis.tick_right(); a.spines['left'].set_visible(False); a.tick_params(axis='y', length=0); a.set_xlabel('CES-CP coverage on ITA18 (%)'); a.grid(axis='x', color='#e1e0d9', lw=1); a.set_axisbelow(True); tag(a, 'd', .02)
    f.legend(handles=[Line2D([], [], color=b, lw=1.6, label='NGA-West2, both unseen'), Line2D([], [], color=o, lw=1.6, ls='--', label='ITA18'), Line2D([], [], marker='s', color=o, mec='white', lw=0, ms=6.5, label='Coverage observed'), Line2D([], [], marker='s', color='none', mfc='white', mec=o, ms=6, label='After removing mean offset')], loc='lower center', ncol=4, frameon=False, bbox_to_anchor=(.5, -.14)); f.subplots_adjust(bottom=.22); save(f, 'Figure_5')


if __name__ == '__main__':
  for k in (sys.argv[1:] or ['fig1', 'fig2', 'fig3', 'fig4', 'fig5']): globals()[k]()

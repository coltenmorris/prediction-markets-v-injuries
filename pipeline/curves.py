"""Local linear calibration curves with market-level bootstrap CIs, by decile of market lifetime, plus Figure 1."""
import json, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

mk = pd.read_pickle('markets.pkl'); ob = pd.read_pickle('obs.pkl')
rng = np.random.default_rng(2026)
NB = 100                                  # price bins of 1 cent
b = (np.arange(NB) + 0.5) / NB            # bin centres
G = np.linspace(0, 1, 101)                # evaluation grid
H = 0.04                                  # Gaussian kernel bandwidth (price units)
D = b[:, None] - G[None, :]
KW = np.exp(-0.5 * (D / H) ** 2)
K0, K1, K2 = KW, KW * D, KW * D ** 2
COLORS = plt.cm.RdYlGn_r(np.linspace(0.02, 0.98, 10))
ORDER = ['NFL', 'NCAAF', 'NCAAM', 'NBA', 'NHL', 'MLB']


def group_curves(mi, flip=None, n_boot=500, sym=False):
    """mi: market indices in the group. flip: bool array (same length) to take the other side's view."""
    mi = np.asarray(mi)
    pos = {m: j for j, m in enumerate(mi)}
    o = ob[ob.mi.isin(pos)]
    j = o.mi.map(pos).values
    p = o.p.values.astype(float); y = o.y.values.astype(float)
    if flip is not None:
        fl = np.asarray(flip)[j]
        p = np.where(fl, 1 - p, p); y = np.where(fl, 1 - y, y)
    dec = o.dec.values
    if sym:   # both teams' contracts: each game counted once per side, mirrored (p -> 1 - p, y -> 1 - y)
        p = np.r_[p, 1 - p]; y = np.r_[y, 1 - y]; j = np.r_[j, j]; dec = np.r_[dec, dec]
    bins = np.minimum((p * NB).astype(int), NB - 1)
    yv = np.zeros(len(mi))
    np.add.at(yv, j, 0)  # placeholder
    W = rng.multinomial(len(mi), np.full(len(mi), 1 / len(mi)), size=n_boot).astype('float32')
    W = np.vstack([np.ones((1, len(mi)), 'float32'), W])          # row 0 = point estimate
    out = []
    for d in range(10):
        s = dec == d
        N = np.zeros((len(mi), NB), 'float32'); Y = np.zeros((len(mi), NB), 'float32')
        np.add.at(N, (j[s], bins[s]), 1); np.add.at(Y, (j[s], bins[s]), y[s])
        C = W @ N; T = W @ Y                                          # (boot+1) x bins
        S0, S1, S2 = C @ K0, C @ K1, C @ K2
        T0, T1 = T @ K0, T @ K1
        est = (S2 * T0 - S1 * T1) / np.maximum(S0 * S2 - S1 ** 2, 1e-12)
        est = np.clip(est, 0, 1)
        local = (C[0][None, :] * (np.abs(D) <= 0.05).T).sum(1)        # obs within 5 cents of each grid point
        mask = local >= 30
        lo, hi = np.nanpercentile(est[1:], [2.5, 97.5], axis=0)
        # summary statistics with bootstrap CIs
        pb = b[None, :]
        def mean_err(sel):
            c = C[:, sel]; t = T[:, sel]
            return ((c * pb[:, sel]).sum(1) - t.sum(1)) / np.maximum(c.sum(1), 1)   # mean(price - outcome)
        ece = (np.abs(C * pb - T).sum(1)) / np.maximum(C.sum(1), 1)
        lowsel, highsel, midsel = b < 0.3, b > 0.7, (b >= 0.3) & (b <= 0.7)
        stat = {}
        for name, v in [('ece', ece), ('bias_all', mean_err(np.ones(NB, bool))), ('bias_low', mean_err(lowsel)),
                        ('bias_mid', mean_err(midsel)), ('bias_high', mean_err(highsel))]:
            stat[name] = (float(v[0]), float(np.percentile(v[1:], 2.5)), float(np.percentile(v[1:], 97.5)))
        out.append(dict(dec=d, n_obs=int(C[0].sum()), est=est[0], lo=lo, hi=hi, mask=mask, **stat))
    return out


def plot(curves, title, sub, fn):
    fig, axes = plt.subplots(2, 5, figsize=(20, 8.4), sharex=True, sharey=True)
    for c, ax in zip(curves, axes.ravel()):
        col = COLORS[c['dec']]
        mk_ = c['mask']
        ax.plot([0, 1], [0, 1], ls='--', color='grey', lw=1)
        ax.fill_between(G[mk_], c['lo'][mk_], c['hi'][mk_], color=col, alpha=0.25, lw=0)
        ax.plot(np.where(mk_, G, np.nan), np.where(mk_, c['est'], np.nan), color=col, lw=2.4)
        ax.set_title(f"D{c['dec'] + 1}  ({c['n_obs']:,} obs)", fontsize=12)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.grid(alpha=0.3)
        if c['dec'] >= 5: ax.set_xlabel('Price  p')
        if c['dec'] in (0, 5): ax.set_ylabel('Estimated E[y | p]')
    fig.suptitle(f"{title}\n{sub}", fontsize=14, fontweight='bold', y=0.995)
    fig.tight_layout()
    fig.savefig(fn, dpi=130); plt.close(fig)


def figure1(fn):
    d = mk[mk.dollars >= 1].copy()
    edges = np.logspace(0, np.log10(d.dollars.max()) + 0.1, 60)
    fig, ax = plt.subplots(figsize=(12, 6.2))
    palette = {'NFL': '#1f77b4', 'NCAAF': '#ff7f0e', 'NCAAM': '#d62728', 'NBA': '#9467bd', 'NHL': '#e377c2', 'MLB': '#2ca02c'}
    ax.hist([d[d.sport == s].dollars for s in ORDER], bins=edges, stacked=True, label=ORDER, color=[palette[s] for s in ORDER])
    ax.set_xscale('log')
    qs = np.percentile(d.dollars, [25, 50, 75, 90])
    ymax = ax.get_ylim()[1]
    for q, lab, a in zip(qs, ['p25', 'p50', 'p75', 'p90'], [0.4, 0.55, 0.7, 0.85]):
        ax.axvline(q, ls='--', color='black', alpha=a, lw=1)
        ax.text(q * 1.05, ymax * 0.93, f'{lab}\n${q:,.0f}', fontsize=9, va='top', alpha=0.9)
    txt = (f"n = {len(d):,}\nMedian = ${np.median(d.dollars):,.0f}\nMean   = ${d.dollars.mean():,.0f}\n"
           f"Min    = ${d.dollars.min():,.0f}\nMax    = ${d.dollars.max():,.0f}")
    ax.text(0.012, 0.98, txt, transform=ax.transAxes, va='top', family='monospace', fontsize=10,
            bbox=dict(boxstyle='round', fc='white', ec='black'))
    ax.set_xlabel('Total volume ($, log scale)'); ax.set_ylabel('Number of markets')
    ax.set_title(f'Market Volume Distribution  (n = {len(d):,} markets)\nLog scale', fontsize=14, fontweight='bold')
    ax.legend(loc='upper right'); ax.grid(axis='y', alpha=0.3)
    fig.tight_layout(); fig.savefig(fn, dpi=130); plt.close(fig)
    return dict(n=len(d), median=float(np.median(d.dollars)), mean=float(d.dollars.mean()), q=[float(x) for x in qs])


if __name__ == '__main__':
    summary = {'fig1': figure1('fig1_volume.png')}
    for s in ORDER:
        sel = mk[(mk.sport == s) & mk.usable & (mk.dollars >= 500)]
        cur = group_curves(sel.index.values, n_boot=500, sym=True)
        plot(cur, f'Calibration of Kalshi Prices:  {s}', f'Unweighted  |  n = {len(sel):,} games, both teams\' contracts  (D1 = early, D10 = late)', f'fig_{s}.png')
        summary[s] = dict(n=len(sel), dec=[{k: v for k, v in c.items() if k not in ('est', 'lo', 'hi', 'mask')} for c in cur])
        print(s, len(sel), [round(c['bias_low'][0], 3) for c in cur], [round(c['bias_high'][0], 3) for c in cur])
    import os
    if os.path.exists('star_tag.pkl'):
        st = pd.read_pickle('star_tag.pkl')
        st = st[st.mi.isin(mk[mk.usable & (mk.dollars >= 200)].index)]
        cur = group_curves(st.mi.values, flip=st.flip.values, n_boot=100)
        plot(cur, 'Calibration of Kalshi Prices:  star player ruled out (tag)',
             f'Injured team\'s price  |  NFL, NCAAF, NCAAM  |  n = {len(st):,} markets  (D1 = early, D10 = late)', 'fig_star.png')
        summary['star'] = dict(n=len(st), dec=[{k: v for k, v in c.items() if k not in ('est', 'lo', 'hi', 'mask')} for c in cur])
        print('star', len(st), [round(c['bias_all'][0], 3) for c in cur])
    json.dump(summary, open('summary.json', 'w'), indent=1)

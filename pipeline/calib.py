"""Calibration of Kalshi sports game markets by decile of market lifetime.

Input: one or more export JSON files {M: market rows, F: hourly series}. Builds:
  markets.pkl  one row per game (one side): sport, result, start of play, cleaned lifetime, volume
  obs.pkl      one row per market-hour inside the cleaned lifetime: market idx, price, decile
Cleaning:
  * Opening prices: a market's lifetime starts at the first hour after which at least MIN_OPEN contracts have traded.
    Earlier hours are stale listing quotes (for example a lone 1-contract trade at 97 cents) and are dropped.
  * End date: walking back from the last hour, the lifetime ends at the start of the final stretch in which the
    hourly Brier score (p - y)^2 stays at or below BRIER_STABLE, i.e. the price already sits within 10 cents of the
    settled outcome. Hours after that are a decided game still trading and are dropped.
"""
import glob, json, sys
import numpy as np, pandas as pd

SPORT = {'KXNFLGAME': 'NFL', 'KXNCAAFGAME': 'NCAAF', 'KXNCAAMBGAME': 'NCAAM',
         'KXNBAGAME': 'NBA', 'KXNHLGAME': 'NHL', 'KXMLBGAME': 'MLB'}
MIN_OPEN = 100          # contracts traded before the lifetime starts
BRIER_STABLE = 0.01     # (p - y)^2 <= 0.01  <=>  price within 10 cents of the outcome

def refs(t, m, cv, start_play):
    """Price and cumulative contracts at the last valid hour at or before start minus h hours."""
    out = {}
    for h in (144, 72, 24, 0):
        k = np.searchsorted(t, start_play - h * 3600, side='right') - 1
        while k >= 0 and np.isnan(m[k]):
            k -= 1
        out[f'p_{h}'] = m[k] if k >= 0 else np.nan
        out[f'cv_{h}'] = cv[k] if k >= 0 else 0.0
    return out


files = sys.argv[1:] or sorted(glob.glob('exports/*.json'))
M, F = [], {}
for fn in files:
    d = json.load(open(fn))
    M += d.get('M', [])
    for r in d.get('F', []):
        F[r['tk']] = r
cols = ['ticker', 'event', 'team', 'result', 'occ', 'open', 'close', 'contracts', 'series', 'hist', 'settled']
M = pd.DataFrame(M, columns=cols).drop_duplicates('ticker')
names = M.groupby('event').team.apply(list).to_dict()
M = M[M.ticker.isin(F)].copy()
print('markets listed with price history:', len(M))

rows, obs = [], []
for r in M.itertuples():
    f = F[r.ticker]
    if f['t0'] is None or not f['m']:
        continue
    m = np.array(f['m'], float); m[m < 0] = np.nan; m /= 1000
    v = np.array(f['v'], float)
    t = f['t0'] + 3600 * np.arange(len(m))                     # end of each hourly candle (unix s)
    y = 1 if r.result == 'yes' else 0
    start_play = pd.Timestamp(r.occ).timestamp() - 3 * 3600
    other = [n for n in names.get(r.event, []) if n != r.team]
    dollars = np.nansum(v * np.where(np.isnan(m), 0.5, m))
    # opening-price cleaning
    cv = np.cumsum(v)
    ok_open = np.where(cv >= MIN_OPEN)[0]
    valid = ~np.isnan(m)
    if len(ok_open) == 0 or valid.sum() < 3:
        rows.append(dict(ticker=r.ticker, event=r.event, sport=SPORT[r.series], team=r.team, opp=other[0] if other else None,
                         y=y, start_play=start_play, dollars=dollars, contracts=r.contracts, usable=False))
        continue
    i0 = ok_open[0]
    # Brier-based end: last hour whose squared error exceeds the stable band, scanning valid hours in reverse
    se = (m - y) ** 2
    vi = np.where(valid)[0]
    unstable = vi[se[vi] > BRIER_STABLE]
    i1 = unstable[-1] if len(unstable) else vi[0]
    usable = i1 > i0
    rows.append(dict(ticker=r.ticker, event=r.event, sport=SPORT[r.series], team=r.team, opp=other[0] if other else None,
                     y=y, start_play=start_play, dollars=dollars, contracts=r.contracts, usable=bool(usable),
                     t_open=t[0], t_start=t[i0], t_end=t[i1], t_last=t[-1], hours=int(i1 - i0 + 1),
                     p_start=m[np.searchsorted(t, start_play, side='right') - 1] if t[0] <= start_play else np.nan,
                     t0=f['t0'], p_liq=m[i0:][~np.isnan(m[i0:])][0], h_liq=(start_play - t[i0]) / 3600, **refs(t, m, cv, start_play)))
    if usable:
        k = np.arange(i0, i1 + 1)
        k = k[valid[k]]
        frac = (t[k] - t[i0]) / max(t[i1] - t[i0], 1)
        dec = np.minimum((frac * 10).astype(int), 9)
        obs.append(pd.DataFrame({'mi': len(rows) - 1, 'p': m[k].astype('float32'), 'dec': dec.astype('int8'),
                                 'pregame': (t[k] <= start_play)}))
mk = pd.DataFrame(rows)
ob = pd.concat(obs, ignore_index=True)
ob['y'] = mk.y.values[ob.mi.values].astype('int8')
mk.to_pickle('markets.pkl'); ob.to_pickle('obs.pkl')
print(mk.groupby('sport').agg(markets=('ticker', 'size'), usable=('usable', 'sum'), med_hours=('hours', 'median'),
                               med_dollars=('dollars', 'median')).round(0))
print('observations:', len(ob))

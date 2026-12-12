"""Re-check earlier findings on the refreshed data, and build the star-out tag (market index + side flip)."""
import re, json
import numpy as np, pandas as pd
from scipy.stats import norm
from rapidfuzz import fuzz

mk = pd.read_pickle('markets.pkl')
mk['date_et'] = pd.to_datetime(mk.start_play, unit='s', utc=True).dt.tz_convert('America/New_York').dt.strftime('%Y-%m-%d')
CUT = pd.Timestamp('2026-11-08', tz='America/New_York').timestamp()     # end of the previous pull
ORDER = ['NFL', 'NCAAF', 'NCAAM', 'NBA', 'NHL', 'MLB']
out = {}

# ---- reference price before the news, with the 100-contract rule
def ref(r):
    target = 144 if r.sport in ('NFL', 'NCAAF') else 72
    p, cv = getattr(r, f'p_{target}'), getattr(r, f'cv_{target}')
    if cv >= 100 and not np.isnan(p):
        return p, target
    if r.usable and r.h_liq >= 12 and r.h_liq <= target:
        return r.p_liq, r.h_liq
    if r.usable and r.h_liq > target and not np.isnan(p):
        return p, target
    return np.nan, np.nan
R = mk.apply(lambda r: pd.Series(ref(r), index=['p_ref', 'ref_h']), axis=1)
mk = pd.concat([mk, R], axis=1)
ok = mk.p_ref.between(0.02, 0.98) & mk.p_0.between(0.02, 0.98)
mo, dy = pd.to_datetime(mk.start_play, unit='s').dt.month, pd.to_datetime(mk.start_play, unit='s').dt.day
pre = (((mk.sport == 'NBA') & (mo.isin([7, 8, 9]) | ((mo == 10) & (dy < 20)))) |
       ((mk.sport == 'NHL') & (mo.isin([7, 8, 9]) | ((mo == 10) & (dy < 6)))) |
       ((mk.sport == 'MLB') & ((mo < 3) | ((mo == 3) & (dy < 25)))) |
       ((mk.sport == 'NFL') & ((mo == 8) | ((mo == 9) & (dy < 4)))))
E = mk[ok & ~pre].copy()
down = E.p_0 < E.p_ref
E['p_b'] = np.where(down, E.p_ref, 1 - E.p_ref); E['p_s'] = np.where(down, E.p_0, 1 - E.p_0)
E['won'] = np.where(down, E.y, 1 - E.y); E['drop'] = ((E.p_b - E.p_s) * 100).round(6)
E['new'] = E.start_play > CUT


def side(d, s):
    p = (1 - d.p_s) if s == 'fade' else d.p_s
    yy = (1 - d.won) if s == 'fade' else d.won
    a = (p + 0.01).clip(upper=0.99); f = 0.07 * a * (1 - a)
    return (yy - a - f).sum() / (a + f).sum() if len(d) else np.nan


def edge(d, pcol='p_s', ycol='won'):
    n = len(d)
    if n == 0: return dict(n=0)
    w, pc = d[ycol].mean(), d[pcol].mean()
    se = np.sqrt((d[pcol] * (1 - d[pcol])).sum()) / n
    return dict(n=n, won=w, priced=pc, edge=(w - pc) * 100, p=2 * (1 - norm.cdf(abs((w - pc) / se))))


out['coverage'] = {s: dict(games=int((mk.sport == s).sum()), usable=int(((mk.sport == s) & mk.usable).sum()),
                           first=mk[mk.sport == s].date_et.min(), last=mk[mk.sport == s].date_et.max(),
                           new_games=int(((mk.sport == s) & (mk.start_play > CUT)).sum())) for s in ORDER}
big = E[E['drop'] >= 6]
out['drops6'] = {s: dict(all=edge(big[big.sport == s]), new=edge(big[(big.sport == s) & big.new])) for s in ORDER}
out['drops6']['All'] = dict(all=edge(big), new=edge(big[big.new]))
out['games_with_ref'] = len(E)

# ---- every backtest rule: full sample and the new month (Nov 9 to Dec 9) as a true holdout
rules = []
for s in ORDER:
    for t in (6, 10, 15):
        d = E[(E.sport == s) & (E['drop'] >= t)]
        if len(d) < 15: continue
        dn = d[d.new]
        for sd in ('fade', 'back'):
            rules.append(dict(sport=s, thr=t, side=sd, n=len(d), roi=side(d, sd), n_new=len(dn), roi_new=side(dn, sd) if len(dn) else np.nan))
out['rules'] = rules

# ---- star-out tag
star_rows = []
nfl = pd.read_csv('nfl_star_injury_events.csv')
nfl = nfl[~nfl.both_teams_missing_star]
fix = {'JAC': 'JAX', 'LAR': 'LA'}
nm = mk[(mk.sport == 'NFL') & mk.event.str.contains('-')].copy()
nm['abbr'] = nm.ticker.str.split('-').str[-1].replace(fix)
code = nm.event.str.split('-').str[1]
nm['tdate'] = pd.to_datetime(code.str[:7], format='%y%b%d').dt.strftime('%Y-%m-%d')
nm['teams'] = code.str[7:]
for r in nfl.itertuples():
    c = nm[(nm.tdate == r.gameday)]
    hit = c[c.abbr == r.team]
    if len(hit):
        star_rows.append(dict(mi=hit.index[0], flip=False, sport='NFL', players=r.players, team=r.team, date=r.gameday)); continue
    hit = c[c.teams.str.contains(r.team.replace('LA', 'LA'))]
    hit = hit[[r.team in t or fix.get(r.team, r.team) in t for t in hit.teams]]
    if len(hit):
        star_rows.append(dict(mi=hit.index[0], flip=True, sport='NFL', players=r.players, team=r.team, date=r.gameday))


def norm_(s):
    s = str(s).lower(); s = re.sub(r'\(([a-z]+)\)', r' \1', s); s = s.replace('&', ' and ').replace("'", '')
    s = re.sub(r'\bst\.?\b', 'state', s); s = re.sub(r'[^a-z0-9 ]', ' ', s)
    return re.sub(r'\s+', ' ', s).strip()


col = pd.read_pickle('college_star_raw.pkl')
for sp in ('NCAAF', 'NCAAM'):
    g = mk[mk.sport == sp].copy(); g['nt'] = g.team.map(norm_); g['no'] = g.opp.map(norm_)
    byd = {d: x for d, x in g.groupby('date_et')}
    for s_ in col[col.sport == sp].itertuples():
        days = [(pd.Timestamp(s_.date) + pd.Timedelta(days=k)).strftime('%Y-%m-%d') for k in (0, 1, -1)]
        cands = [byd[d] for d in days if d in byd]
        if not cands: continue
        c = pd.concat(cands); nt, no = norm_(s_.team), norm_(s_.opp)
        best, bs, same = None, 0, True
        for cc in c.itertuples():
            a = (fuzz.token_set_ratio(nt, cc.nt) + fuzz.token_set_ratio(no, cc.no)) / 2
            b2 = (fuzz.token_set_ratio(nt, cc.no) + fuzz.token_set_ratio(no, cc.nt)) / 2
            sc, sm = (a, True) if a >= b2 else (b2, False)
            if sc > bs: best, bs, same = cc, sc, sm
        if best is not None and bs >= 80:
            star_rows.append(dict(mi=best.Index, flip=not same, sport=sp, players=s_.player, team=s_.team, date=s_.date))
S = pd.DataFrame(star_rows)
S = S.groupby(['mi', 'flip'], as_index=False).agg(sport=('sport', 'first'), players=('players', lambda x: '; '.join(x)),
                                                  team=('team', 'first'), date=('date', 'first'))
S = S[S.groupby('mi').mi.transform('count') == 1]          # drop games where both teams were missing a star
S.to_pickle('star_tag.pkl')
st = S.join(mk[['y', 'p_0', 'p_ref', 'start_play']], on='mi')
st['p_s'] = np.where(st.flip, 1 - st.p_0, st.p_0); st['p_b'] = np.where(st.flip, 1 - st.p_ref, st.p_ref)
st['won'] = np.where(st.flip, 1 - st.y, st.y)
st = st[st.p_s.between(0.02, 0.98)]
out['star'] = {s: dict(**edge(st[st.sport == s]), move=float((st[st.sport == s].p_s - st[st.sport == s].p_b).mean() * 100),
                       n_new=int(((st.sport == s) & (st.start_play > CUT)).sum())) for s in ('NFL', 'NCAAF', 'NCAAM')}
out['star']['All'] = dict(**edge(st), move=float((st.p_s - st.p_b).mean() * 100))
json.dump(out, open('verify.json', 'w'), indent=1, default=float)
st.to_pickle('star_games.pkl'); E.to_pickle('events_new.pkl')
print(json.dumps({k: out[k] for k in ('coverage', 'games_with_ref', 'star')}, indent=1, default=float))
print(pd.DataFrame(out['rules']).round(3).to_string())

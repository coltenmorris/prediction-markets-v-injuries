"""Write the site's CSVs (same schemas as before) from the December pull, plus calibration summary tables."""
import json, sys
import numpy as np, pandas as pd

OUT = sys.argv[1] if len(sys.argv) > 1 else 'site_data'
import os; os.makedirs(OUT, exist_ok=True)
mk = pd.read_pickle('markets.pkl')
E = pd.read_pickle('events_new.pkl')
st = pd.read_pickle('star_games.pkl')
season = lambda ts: [d.year if d.month >= 7 else d.year - 1 for d in pd.to_datetime(ts, unit='s')]

# ---- events.csv (one row per game, oriented to the team the market marked down)
down = E.p_0 < E.p_ref
a_b = (E.p_s + 0.01).clip(upper=0.99); f_b = 0.07 * a_b * (1 - a_b)
a_f = ((1 - E.p_s) + 0.01).clip(upper=0.99); f_f = 0.07 * a_f * (1 - a_f)
ev = pd.DataFrame({
    'ticker': E.ticker, 'sport': E.sport, 'season': season(E.start_play), 'game_date_et': E.date_et,
    'marked_down_team': np.where(down, E.team, E.opp), 'opponent': np.where(down, E.opp, E.team),
    'ref_hours_before_start': E.ref_h, 'price_ref': E.p_b,
    'price_24h': np.where(down, E.p_24, 1 - E.p_24), 'price_start': E.p_s, 'drop_pts': E['drop'], 'won': E.won,
    'fav_or_dog': np.where(E.p_s >= 0.5, 'Favorite', 'Underdog'),
    'roi_back_marked_down': (E.won - a_b - f_b) / (a_b + f_b), 'pregame_contracts': E.cv_0,
    'roi_fade_marked_down': ((1 - E.won) - a_f - f_f) / (a_f + f_f)})
ev.round(6).to_csv(f'{OUT}/events.csv', index=False)

# ---- games.csv (calibration of the start price, all usable games)
g = mk[mk.p_0.between(0.0, 1.0)].copy()
g['date_et'] = pd.to_datetime(g.start_play, unit='s', utc=True).dt.tz_convert('America/New_York').dt.strftime('%Y-%m-%d')
games = pd.DataFrame({'ticker': g.ticker, 'event_ticker': g.event, 'sport': g.sport, 'season': season(g.start_play),
                      'game_date_et': g.date_et, 'team': g.team, 'opponent': g.opp, 'team_won': g.y,
                      'price_144h': g.p_144, 'price_72h': g.p_72, 'price_24h': g.p_24, 'price_start': g.p_0,
                      'pregame_contracts': g.cv_0, 'dollar_volume': g.dollars.round(0)})
games.round(6).to_csv(f'{OUT}/games.csv', index=False)

# ---- nfl_star_out.csv
nfl = pd.read_csv('nfl_star_injury_events.csv')
s_nfl = st[st.sport == 'NFL']
rows = []
for r in s_nfl.itertuples():
    m = nfl[(nfl.gameday == r.date) & (nfl.team == r.team)]
    if m.empty: continue
    m = m.iloc[0]
    rows.append(dict(game_id=m.game_id, season=m.season, week=m.week, team=m.team, opp=m.opp, players=m.players, tier=m.tier,
                     first_game_out=m.first_game_out, both_out=m.both_teams_missing_star, sportsbook_spread=m.team_spread,
                     price_144h=r.p_b, price_start=r.p_s, won=r.won, score=m.score_team_opp, covered=m.covered,
                     move_pts=(r.p_s - r.p_b) * 100))
pd.DataFrame(rows).round(6).to_csv(f'{OUT}/nfl_star_out.csv', index=False)

# ---- college_star_out.csv
raw = pd.read_pickle('college_star_raw.pkl')
prof = raw.groupby(['team', 'date']).tier.apply(lambda x: '; '.join(x)).to_dict()
c = st[st.sport != 'NFL'].copy()
opp = np.where(c.flip, mk.team.values[c.mi.values], mk.opp.values[c.mi.values])
col = pd.DataFrame({'ticker': mk.ticker.values[c.mi.values], 'sport': c.sport, 'date': c.date, 'team': c.team, 'opp': opp,
                    'players': c.players, 'star_profile': [prof.get((t, d), '') for t, d in zip(c.team, c.date)],
                    'price_ref': c.p_b, 'price_start': c.p_s, 'move_pts': (c.p_s - c.p_b) * 100, 'won': c.won})
col.round(6).to_csv(f'{OUT}/college_star_out.csv', index=False)

# ---- calibration summary for the site text
s = json.load(open('summary.json'))
cal = []
for sp in ['NFL', 'NCAAF', 'NCAAM', 'NBA', 'NHL', 'MLB', 'star']:
    for d in s[sp]['dec']:
        key = 'bias_high' if sp != 'star' else 'bias_all'
        cal.append(dict(group=sp, n=s[sp]['n'], decile=d['dec'] + 1, obs=d['n_obs'], bias=d[key][0] * 100,
                        lo=d[key][1] * 100, hi=d[key][2] * 100))
pd.DataFrame(cal).round(3).to_csv(f'{OUT}/calibration_summary.csv', index=False)
v = json.load(open('verify.json'))
json.dump({'fig1': s['fig1'], 'verify': {k: v[k] for k in ('coverage', 'games_with_ref', 'star', 'drops6')}, 'rules': v['rules']},
          open(f'{OUT}/refresh.json', 'w'), indent=1, default=float)
print({f: len(pd.read_csv(f'{OUT}/{f}')) for f in ['events.csv', 'games.csv', 'nfl_star_out.csv', 'college_star_out.csv', 'calibration_summary.csv']})

# Star Injury Overreaction Study

Do prediction markets overreact when a star player is ruled out? This repo tests that idea on 18,746 settled Kalshi
game markets (NFL, NCAAF, NCAAM, NBA, NHL, MLB, 2025 season through Dec 9 2026) and publishes the results as an
interactive website built with Python and Plotly.

**Finding:** no. Teams whose price fell 6+ points before the game won 39.3% of the time against 39.5% implied by their
final price, and the 2,284 games added since the first pull (a true holdout) agree: 44.3% won against 43.3% priced.
Star-out teams win slightly less often than priced, not more. A calibration study across each market's lifetime finds
that NCAAM favorites are overpriced by 2 to 3 points until the final decile, MLB shows a favorite-longshot pattern that
flips late, and the injured team in star-out games starts about 5 points overpriced and drifts toward fair value: the
market reacts too little at first, not too much.

## Run it locally
```bash
pip install -r requirements.txt
python build_site.py
# open site/index.html in a browser
```

## Publish on GitHub Pages
1. In the repo, open Settings > Pages and set Source to **GitHub Actions**.
2. The workflow in `.github/workflows/pages.yml` rebuilds the site on every push. The live link appears under
   Actions > the latest run, and on the Pages settings screen.

## What's in here
| Path | What it is |
|---|---|
| `build_site.py` | Reads `data/` and `figures/`, computes every statistic, writes `site/index.html` |
| `data/events.csv` | One row per game (13,594) from the side of the team the market marked down |
| `data/games.csv` | One row per game (18,739) with Kalshi prices at the reference time, 72h, 24h and the start |
| `data/nfl_star_out.csv` | NFL games with a star ruled out, matched to Kalshi prices |
| `data/college_star_out.csv` | NCAAF and NCAAM games with a star missing from the box score |
| `data/calibration_summary.csv` | Favorite overpricing by sport and lifetime decile, with 95% bootstrap intervals |
| `data/refresh.json` | Volume stats, holdout verification and rule results from the Dec 9 pull |
| `data/miami_nd_path.csv` | Hourly Miami win price before Miami at Notre Dame, Nov 7 2026 |
| `figures/` | Volume histogram and calibration curve grids per sport and for the star-out tag |
| `pipeline/` | The scripts that produced the data (see below) |

## Pipeline
1. `run2.js` runs in a browser on the Kalshi API origin and pulls market listings and hourly candlesticks.
2. `calib.py` builds per-market fields and hourly observations, applying the two cleaning rules.
3. `verify.py` rebuilds the star-out tables and checks the Nov 8 findings against the new data.
4. `curves.py` fits the calibration curves and writes the figures.
5. `make_site_data.py` writes the CSVs and `refresh.json` in `data/`.

Older scripts from the first study (`eng.js`, `analyze.py`, `study.py`, `report.py`, `backtest.py`, `dash_data.py`,
`build_nfl.py`, `college_stars.py`) are kept for reference.

## Definitions
- **Star player (NFL):** a QB with 60%+ of the team's pass attempts in prior games, or the WR/TE/RB leading the team in
  scrimmage yards per game at 70+, each with 3+ prior games. A star-out event is an Out or Doubtful listing with no stat line.
- **Star player (NCAAM):** in his team's top two for minutes per game and averaging 12+ points over 5+ prior games.
- **Star player (NCAAF):** same QB and skill-player rules as the NFL. A college star-out event is a game with no box-score
  line for him after he appeared in one of the team's recent games.
- **Marked-down team (all sports):** the side whose Kalshi price fell between the reference time (6 days out for NFL and
  NCAAF, 72 hours elsewhere) and the start. The reference price needs 100+ contracts traded, which drops stale opening quotes.
- **Market lifetime:** from the first hour with 100+ contracts traded to the last hour the price was more than 10 cents
  from the final result. Split into deciles D1 (earliest) to D10 (latest).
- **Calibration curve:** win rate at each price, estimated with a local linear regression (Gaussian kernel, bandwidth
  0.04) and a market-level bootstrap.
- **Price:** hourly bid/ask midpoint. **ROI:** buy at the start price plus 1 cent, paying Kalshi's taker fee 0.07 x P x (1 minus P).

Data: Kalshi public API (pulled Dec 9 2026), nflverse and public college box scores. Research only, not financial advice.

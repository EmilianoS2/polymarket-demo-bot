# paper_bot_v2

Paper trading bot for Polymarket's BTC 5-minute Up/Down binary markets.

Uses an EMA(9) deviation percentile signal to fire bets, logs all trades to a CSV, and resolves outcomes automatically by reading Polymarket market results.

---

## How it works

Every 5 minutes (15 seconds after each candle closes):

1. **Resolve** any pending trades whose Polymarket market has now closed.
2. **Fetch** the latest BTC-USD 5m candles from Coinbase.
3. **Score** the last closed candle: percentile rank of `(close - EMA9) / EMA9` over the last 50 candles.
4. **Signal** fires if the score lands in a cherry-picked bucket:
   - `[80–85]` or `[95–100]` → BET DOWN (price extended above EMA, expect reversion)
   - `[0–5]` or `[15–20]` → BET UP (price extended below EMA, expect reversion)
5. **Log** the trade as PENDING in `trades_v2.csv`.

Resolution reads the Polymarket market after it closes and checks if the fill-side token price touched `$0.50` during the 5-minute window (simulating a limit order). Trades that never touched `$0.50` are marked `NO_FILL` with zero PnL impact.

---

## Signal buckets

The `[85–95]` DOWN and `[5–15]` UP bands are intentionally excluded — they tested below 50% win rate in the full backtest and are not profitable. Do not simplify to a plain 80/20 threshold.

---

## Sizing

Half-Kelly staking based on actual entry price:

- Backtest win rate: 54.5%
- Assumed entry: `$0.50` limit order
- Full Kelly ≈ 7.0% → Half Kelly ≈ 3.5% of bankroll per bet
- Hard cap: 4% of bankroll per bet
- Starting paper bankroll: `$500`

---

## Files

| File | Purpose |
|---|---|
| `paper_bot_v2.py` | Main bot |
| `backtest_ema.py` | Provides `fetch_candles`, `compute_ema_score`, and shared constants |
| `trades_v2.csv` | Auto-generated trade log (created at runtime) |

---

## Setup

```bash
pip install requests
```

No API keys required. Candle data is fetched from the public Coinbase Advanced Trade API. Polymarket data is fetched from the public Gamma and CLOB APIs.

---

## Usage

```bash
# Run continuously (polls every 5 minutes)
python paper_bot_v2.py

# Run a single cycle and exit (useful for testing)
python paper_bot_v2.py --once
```

---

## Trade log columns

| Column | Description |
|---|---|
| `signal_time` | UTC timestamp when signal fired |
| `bet_candle_time` | Open time of the candle being bet on |
| `pm_slug` | Polymarket market slug (`btc-updown-5m-{unix}`) |
| `signal` | `BET_UP` or `BET_DOWN` |
| `score` | EMA(9) percentile score that triggered the signal (0–100) |
| `ema9` / `close` | EMA9 value and close price at signal time |
| `pm_up_price` / `pm_down_price` | CLOB midpoint prices at signal time |
| `fill_side` | Which side was bet (`Up` or `Down`) |
| `fill_token_id` | CLOB token ID for fill-side (used to check price range) |
| `balance_before` / `bet_size` | Bankroll and stake at signal time |
| `odds_low` / `odds_high` | Fill-side token price range during the 5-min window |
| `fill_likely` | `YES` if price touched `$0.50` (limit order would have filled) |
| `pm_winner` | `Up`, `Down`, or `PUSH` |
| `outcome` | `WIN`, `LOSS`, `PUSH`, `NO_FILL`, `UNRESOLVED`, or `PENDING` |
| `pnl` | Trade P&L in USD |
| `balance_after` / `running_pnl` | Bankroll and cumulative P&L after resolution |

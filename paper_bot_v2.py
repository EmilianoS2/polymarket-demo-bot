"""
Paper Trade Runner -- EMA(9) cherry-picked buckets strategy.

Signal: percentile rank of (close - EMA9)/EMA9 deviation over last 50 candles.
Cherry-picked signal buckets (validated in backtest; DO NOT simplify to 80/20):
  DOWN: score in [80,85] or [95,100]  <- price extended above EMA, expect reversion
  UP  : score in [0,5]  or [15,20]   <- price extended below EMA, expect reversion

Each 5-minute cycle (fires ~15s after candle boundary to allow API propagation):
  1. Resolve any PENDING trades whose Polymarket market has resolved.
  2. Fetch latest candles, compute EMA(9) score on last closed candle.
  3. If score falls in a cherry-picked bucket -> signal fires.
  4. Record the Polymarket 5-min market slug and log a new PENDING trade.

Resolution reads the Polymarket market directly after it closes:
  outcomePrices[0] == "1" -> Up won   (YES)
  outcomePrices[0] == "0" -> Down won (NO)
  Slug pattern: btc-updown-5m-{bet_candle_unix}

Sizing: Half-Kelly with $500 starting balance.
  Backtest win rate : 54.5%
  Net win fraction  : 0.98x bet  (2% fee)
  Net loss fraction : 1.02x bet  (2% fee on the other side)
  Full Kelly        : p/loss_frac - q/win_frac = 0.545/1.02 - 0.455/0.98 ~= 7.0%
  Half Kelly        : 3.5% of current bankroll per bet

Usage:
  python paper_bot_v2.py        # runs indefinitely, polling every 5 minutes
  python paper_bot_v2.py --once # single cycle (for testing / manual cron)
"""

import argparse
import csv
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

from backtest_ema import (
    fetch_candles,
    compute_ema_score,
    EMA_PERIOD,
    RANK_WINDOW,
    GRANULARITY,
)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

EMA_DOWN_RANGES  = [(80, 85), (95, 100)]
EMA_UP_RANGES    = [(0,   5), (15,  20)]

TRADES_FILE       = Path(__file__).parent / "trades_v2.csv"
GAMMA_API         = "https://gamma-api.polymarket.com"
CANDLE_BUFFER_SEC = 15     # seconds after boundary before fetching candles

STARTING_BALANCE  = 500.0  # paper bankroll in USD

# Kelly sizing constants
BACKTEST_WIN_RATE = 0.545  # from 10,000-candle backtest
WIN_FEE_FACTOR    = 0.98   # net win multiplier after 2% fee
LOSS_FEE_FACTOR   = 1.02   # net loss multiplier after 2% fee
MAX_BET_FRACTION  = 0.04   # hard cap: never bet more than 4% of bankroll (~$20 on $500)

def compute_half_kelly(bankroll: float, entry_price: float) -> float:
    """
    Half-Kelly stake based on actual entry price and backtest win rate.

    Kelly formula (asymmetric payoff):
      full_kelly = p / loss_frac - q / win_frac
      win_frac   = (1/entry_price - 1) * WIN_FEE_FACTOR   (net profit per unit staked)
      loss_frac  = LOSS_FEE_FACTOR                         (net loss per unit staked)

    At $0.50 entry: win_frac=0.98, full_kelly=7.0%, half=3.5% (matches old constant).
    At $0.45 entry: win_frac=1.198, full_kelly=15.4%, half=7.7% (better odds → bigger bet).
    Capped at MAX_BET_FRACTION to avoid oversize at extreme prices.
    """
    p = BACKTEST_WIN_RATE
    q = 1.0 - p
    win_frac = (1.0 / entry_price - 1.0) * WIN_FEE_FACTOR
    if win_frac <= 0:
        return 0.0
    full_kelly = p / LOSS_FEE_FACTOR - q / win_frac
    full_kelly = max(0.0, min(full_kelly, MAX_BET_FRACTION * 2))
    half_kelly = full_kelly / 2.0
    return round(bankroll * half_kelly, 2)


CANDLES_NEEDED        = EMA_PERIOD + RANK_WINDOW + 2  # minimum to produce a valid score
MAX_RESOLUTION_WAIT   = GRANULARITY * 10              # 50 min: give up resolving after this

CSV_FIELDS = [
    "signal_time",     # UTC ISO -- when signal fired (just-closed candle)
    "bet_candle_time", # UTC ISO -- open time of the candle being bet on
    "pm_slug",         # Polymarket market slug: btc-updown-5m-{unix}
    "signal",          # BET_UP / BET_DOWN
    "score",           # EMA(9) percentile score that triggered the signal (0-100)
    "ema9",            # EMA(9) value at signal time
    "close",           # Close price of the signal candle
    "pm_question",     # Polymarket market question
    "pm_up_price",     # Polymarket Up token price at signal time
    "pm_down_price",   # Polymarket Down token price at signal time
    "fill_side",       # Up (BET_UP) or Down (BET_DOWN)
    "fill_token_id",   # CLOB token ID for the fill-side token (used for price range lookup)
    "balance_before",  # bankroll before this bet (USD)
    "bet_size",        # half-Kelly stake for this trade (USD)
    "odds_low",        # lowest fill-side token price during 5m window (filled on resolution)
    "odds_high",       # highest fill-side token price during 5m window (filled on resolution)
    "fill_likely",     # YES if odds_low <= 0.50 (limit order would have touched), else NO
    "pm_winner",       # Up / Down / PUSH (filled on resolution)
    "outcome",         # WIN / LOSS / PUSH / PENDING
    "pnl",             # +bet_size / -bet_size / 0.00 / PENDING
    "balance_after",   # bankroll after resolution (USD)
    "running_pnl",     # cumulative P&L vs starting balance
]


# ---------------------------------------------------------------------------
# Signal logic
# ---------------------------------------------------------------------------

def get_ema_signal(candles: list[dict]) -> tuple[str, float, float, float] | None:
    """
    Returns (signal, score, ema9, close) if the last candle's EMA score falls
    in a cherry-picked bucket, else None.
    signal is 'BET_UP' or 'BET_DOWN'.
    """
    if len(candles) < CANDLES_NEEDED:
        return None

    scores, ema_values = compute_ema_score(candles)
    last_idx = len(candles) - 1
    score    = scores[last_idx]
    ema9     = ema_values[last_idx]
    close    = candles[last_idx]["close"]

    if score is None or ema9 is None:
        return None

    if any(lo <= score <= hi for lo, hi in EMA_DOWN_RANGES):
        return "BET_DOWN", score, ema9, close
    if any(lo <= score <= hi for lo, hi in EMA_UP_RANGES):
        return "BET_UP", score, ema9, close

    return None


# ---------------------------------------------------------------------------
# CSV helpers
# ---------------------------------------------------------------------------

def load_trades() -> list[dict]:
    if not TRADES_FILE.exists():
        return []
    with open(TRADES_FILE, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def save_trades(trades: list[dict]) -> None:
    tmp = TRADES_FILE.with_suffix(".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(trades)
    tmp.replace(TRADES_FILE)


# ---------------------------------------------------------------------------
# Timing
# ---------------------------------------------------------------------------

def next_candle_boundary(now: datetime) -> datetime:
    ts      = int(now.timestamp())
    next_ts = ((ts // GRANULARITY) + 1) * GRANULARITY
    return datetime.fromtimestamp(next_ts, tz=timezone.utc)


def sleep_until(target: datetime) -> None:
    delta = (target - datetime.now(timezone.utc)).total_seconds()
    if delta > 0:
        time.sleep(delta)


# ---------------------------------------------------------------------------
# Bankroll
# ---------------------------------------------------------------------------

def get_current_balance(trades: list[dict]) -> float:
    """
    Return the current bankroll: last resolved balance_after minus any stakes
    locked in PENDING trades. Falls back to STARTING_BALANCE if no resolved trades.

    Deducting pending stakes prevents two back-to-back signals from both
    sizing off the same (pre-bet) balance.
    """
    resolved_balance = STARTING_BALANCE
    for t in reversed(trades):
        if t.get("outcome") not in ("PENDING", "", None):
            try:
                resolved_balance = float(t["balance_after"])
                break
            except (ValueError, KeyError, TypeError):
                pass

    pending_stake = sum(
        float(t.get("bet_size") or 0)
        for t in trades
        if t.get("outcome") in ("PENDING", "", None)
    )
    return max(0.0, resolved_balance - pending_stake)


# ---------------------------------------------------------------------------
# Polymarket 5-min market
# ---------------------------------------------------------------------------

def fetch_polymarket_5m_market(bet_candle_unix: int, closed: bool | None = None) -> dict | None:
    """
    Fetch a Polymarket 5-minute BTC Up/Down market by its start timestamp.
    Slug pattern: btc-updown-5m-{bet_candle_unix}

    closed=False  -- open/live market (signal time)
    closed=True   -- closed/resolved market (resolution time)
    closed=None   -- try open first, then closed (default fallback)

    Returns dict with:
      question    -- market question string
      up_price    -- float price of Up token (0.0-1.0), or None
      down_price  -- float price of Down token (0.0-1.0), or None
      resolved    -- True if market is closed/resolved
      winner      -- "Up" / "Down" / "PUSH" / None
    """
    slug = f"btc-updown-5m-{bet_candle_unix}"
    try:
        params: dict = {"slug": slug}
        if closed is True:
            params["closed"] = "true"
        elif closed is False:
            params["closed"] = "false"
        # closed=None: omit param, Gamma returns open markets by default;
        # if empty, retry with closed=true to catch recently-closed markets
        resp = requests.get(
            f"{GAMMA_API}/markets",
            params=params,
            timeout=10,
        )
        resp.raise_for_status()
        data = resp.json()
        if not data and closed is None:
            # Market may have just closed; retry with closed=true
            resp2 = requests.get(
                f"{GAMMA_API}/markets",
                params={"slug": slug, "closed": "true"},
                timeout=10,
            )
            resp2.raise_for_status()
            data = resp2.json()
        if not data:
            return None

        m = data[0] if isinstance(data, list) else data

        raw_prices = m.get("outcomePrices", [])
        if isinstance(raw_prices, str):
            try:
                raw_prices = json.loads(raw_prices)
            except (json.JSONDecodeError, TypeError):
                raw_prices = []
        prices = raw_prices if isinstance(raw_prices, list) else []
        try:
            up_price   = float(prices[0]) if len(prices) > 0 else None
            down_price = float(prices[1]) if len(prices) > 1 else None
        except (ValueError, TypeError):
            up_price = down_price = None

        closed = bool(m.get("closed"))
        winner = None
        if closed and up_price is not None and down_price is not None:
            if up_price == 1.0 and down_price == 0.0:
                winner = "Up"
            elif up_price == 0.0 and down_price == 1.0:
                winner = "Down"
            elif up_price == 0.0 and down_price == 0.0:
                winner = "PUSH"
            # else: still being resolved, leave as None

        raw_token_ids = m.get("clobTokenIds", [])
        if isinstance(raw_token_ids, str):
            try:
                raw_token_ids = json.loads(raw_token_ids)
            except (json.JSONDecodeError, TypeError):
                raw_token_ids = []
        token_ids = raw_token_ids if isinstance(raw_token_ids, list) else []

        return {
            "question":   m.get("question", slug),
            "up_price":   up_price,
            "down_price": down_price,
            "resolved":   closed,
            "winner":     winner,
            "token_ids":  token_ids,  # [up_token_id, down_token_id]
        }

    except Exception as e:
        print(f"  [Polymarket] Failed to fetch {slug}: {e}")
        return None


CLOB_API = "https://clob.polymarket.com"
LIMIT_PRICE = 0.50  # only enter trades at 1:1 odds or better


def fetch_fill_price_range(token_id: str, start_ts: int, end_ts: int) -> tuple[float, float] | None:
    """
    Fetch the high/low of a token's price over [start_ts, end_ts] from CLOB history.
    Returns (low, high) or None if unavailable.
    fidelity=1 gives 1-minute buckets -- enough for a 5-minute window.
    """
    try:
        resp = requests.get(
            f"{CLOB_API}/prices-history",
            params={
                "market":   token_id,
                "startTs":  start_ts,
                "endTs":    end_ts,
                "fidelity": 1,
            },
            timeout=10,
        )
        resp.raise_for_status()
        history = resp.json().get("history", [])
        prices = [float(p["p"]) for p in history if "p" in p]
        if not prices:
            return None
        return min(prices), max(prices)
    except Exception as e:
        print(f"  [CLOB] Price range fetch failed for {token_id}: {e}")
        return None


def fetch_clob_midpoint(token_id: str) -> float | None:
    """
    Fetch the CLOB midpoint price for a given token ID.
    Returns midpoint as float (0.0-1.0) or None on failure.
    """
    try:
        resp = requests.get(
            f"{CLOB_API}/midpoint",
            params={"token_id": token_id},
            timeout=10,
        )
        resp.raise_for_status()
        data = resp.json()
        mid = float(data.get("mid", data.get("midpoint", data.get("price", ""))))
        return mid if 0.0 <= mid <= 1.0 else None
    except Exception as e:
        print(f"  [CLOB] Midpoint fetch failed for {token_id}: {e}")
        return None


# ---------------------------------------------------------------------------
# Resolution
# ---------------------------------------------------------------------------

def resolve_pending(trades: list[dict]) -> tuple[list[dict], bool]:
    """
    Resolve PENDING trades whose Polymarket 5-min market has now closed.
    Reads outcomePrices from the market: Up=1 means Up won, Up=0 means Down won.
    Gives up and marks UNRESOLVED if market hasn't resolved after MAX_RESOLUTION_WAIT.
    Returns (updated_trades, any_resolved).
    """
    now_unix     = int(datetime.now(timezone.utc).timestamp())
    any_resolved = False

    for trade in trades:
        if trade["outcome"] != "PENDING":
            continue

        try:
            bet_dt   = datetime.fromisoformat(trade["bet_candle_time"])
            bet_unix = int(bet_dt.timestamp())
        except ValueError:
            continue

        # Market resolves at end of bet candle (bet_unix + GRANULARITY)
        if now_unix < bet_unix + GRANULARITY:
            continue  # market still running

        # Issue 4: give up after MAX_RESOLUTION_WAIT (50 min past close)
        if now_unix > bet_unix + GRANULARITY + MAX_RESOLUTION_WAIT:
            trade["pm_winner"]   = "UNRESOLVED"
            trade["outcome"]     = "UNRESOLVED"
            trade["pnl"]         = "0.00"
            any_resolved         = True
            fill_token_id = trade.get("fill_token_id", "")
            if fill_token_id and trade.get("odds_low", "PENDING") == "PENDING":
                price_range = fetch_fill_price_range(fill_token_id, bet_unix, bet_unix + GRANULARITY)
                if price_range:
                    odds_lo, odds_hi = price_range
                    trade["odds_low"]    = f"{odds_lo:.3f}"
                    trade["odds_high"]   = f"{odds_hi:.3f}"
                    trade["fill_likely"] = "YES" if odds_lo <= LIMIT_PRICE else "NO"
            print(f"  [Resolve] Market for {trade['bet_candle_time']} unresolved after 50 min -- marking UNRESOLVED (no PnL impact).")
            continue

        pm = fetch_polymarket_5m_market(bet_unix, closed=True)
        if pm is None:
            print(f"  [Polymarket] Could not fetch market for {trade['bet_candle_time']} -- will retry next cycle.")
            continue

        if not pm["resolved"]:
            print(f"  [Polymarket] Market for {trade['bet_candle_time']} not yet resolved -- will retry next cycle.")
            continue

        winner = pm["winner"]
        if winner is None:
            print(f"  [Polymarket] Market for {trade['bet_candle_time']} closed but winner unclear -- will retry next cycle.")
            continue

        trade["pm_winner"] = winner

        # Fetch fill-side price range for the 5-minute window
        fill_token_id = trade.get("fill_token_id", "")
        if fill_token_id:
            price_range = fetch_fill_price_range(fill_token_id, bet_unix, bet_unix + GRANULARITY)
            if price_range:
                odds_lo, odds_hi = price_range
                trade["odds_low"]    = f"{odds_lo:.3f}"
                trade["odds_high"]   = f"{odds_hi:.3f}"
                trade["fill_likely"] = "YES" if odds_lo <= LIMIT_PRICE else "NO"
                print(f"  Odds range : ${odds_lo:.3f} - ${odds_hi:.3f}  fill@$0.50={'YES' if odds_lo <= LIMIT_PRICE else 'NO'}")
            else:
                trade["odds_low"]    = "N/A"
                trade["odds_high"]   = "N/A"
                trade["fill_likely"] = "N/A"
        else:
            trade["odds_low"]    = "N/A"
            trade["odds_high"]   = "N/A"
            trade["fill_likely"] = "N/A"

        # If the limit order would not have filled (price never touched $0.50),
        # treat as NO_FILL: zero PnL, bankroll unchanged.
        if trade.get("fill_likely") == "NO":
            trade["outcome"] = "NO_FILL"
            trade["pnl"]     = "0.00"
            any_resolved     = True
            print(
                f"  Resolved [{trade['signal']}]: NO_FILL  "
                f"(odds_low={trade.get('odds_low')} never touched $0.50 -- trade skipped)"
            )
            continue

        signal = trade["signal"]
        try:
            bet_size = float(trade.get("bet_size") or 0)
            if bet_size <= 0:
                print(f"  [Resolve] Invalid bet_size for {trade['bet_candle_time']} -- skipping.")
                continue
        except ValueError:
            print(f"  [Resolve] Invalid bet_size for {trade['bet_candle_time']} -- skipping.")
            continue

        if winner == "PUSH":
            outcome  = "PUSH"
            base_pnl = 0.0
        elif signal == "BET_UP":
            outcome  = "WIN" if winner == "Up" else "LOSS"
            base_pnl = bet_size if outcome == "WIN" else -bet_size
        else:  # BET_DOWN
            outcome  = "WIN" if winner == "Down" else "LOSS"
            base_pnl = bet_size if outcome == "WIN" else -bet_size

        trade["outcome"] = outcome
        trade["pnl"]     = f"{base_pnl:+.2f}"
        any_resolved     = True

        print(
            f"  Resolved [{signal}]: {outcome}  "
            f"winner={winner}  stake=${bet_size:.2f}  pnl={trade['pnl']}"
        )

    if any_resolved:
        # Recompute running_pnl and balance_after for all resolved trades
        running = 0.0
        balance = STARTING_BALANCE
        for t in trades:
            if t["outcome"] in ("PENDING", ""):
                t["running_pnl"]   = "PENDING"
                t["balance_after"] = "PENDING"
                continue
            try:
                pnl = float(t["pnl"])
            except (ValueError, TypeError):
                pnl = 0.0
            running += pnl
            balance  = STARTING_BALANCE + running
            t["running_pnl"]   = f"{running:+.2f}"
            t["balance_after"] = f"{balance:.2f}"

    return trades, any_resolved


# ---------------------------------------------------------------------------
# Main cycle
# ---------------------------------------------------------------------------

def run_cycle() -> None:
    now = datetime.now(timezone.utc)
    print(f"\n[{now.strftime('%Y-%m-%d %H:%M:%S UTC')}] Cycle start")

    trades = load_trades()

    # 1. Resolve pending trades
    trades, resolved = resolve_pending(trades)

    # 2. Fetch candles and compute EMA signal
    try:
        candles = fetch_candles(num_candles=300)
    except Exception as e:
        print(f"  [Coinbase] Failed to fetch candles: {e}")
        if resolved:
            save_trades(trades)
        return

    # Issue 2: stale candle check
    # Expected last closed candle open time = last 5-min boundary - GRANULARITY
    now_ts            = int(now.timestamp())
    expected_last_ts  = (now_ts // GRANULARITY) * GRANULARITY - GRANULARITY
    actual_last_ts    = candles[-1]["time"]
    candles_behind    = (expected_last_ts - actual_last_ts) // GRANULARITY

    if candles_behind > 1:
        print(
            f"  [WARNING] Stale candles from Coinbase: expected last={expected_last_ts}, "
            f"got={actual_last_ts} ({candles_behind} candles behind). Skipping signal this cycle."
        )
        if resolved:
            save_trades(trades)
        return
    elif candles_behind == 1:
        print(f"  [WARNING] Coinbase candle 1 period behind -- proceeding but signal may lag.")

    signal_result = get_ema_signal(candles)

    if signal_result is None:
        print("  No signal this cycle.")
    else:
        signal, score, ema9, close = signal_result

        # Bet candle = next candle after the last closed one
        last_ts      = candles[-1]["time"]
        bet_ts       = last_ts + GRANULARITY
        bet_dt       = datetime.fromtimestamp(bet_ts, tz=timezone.utc)
        fill_side    = "Up" if signal == "BET_UP" else "Down"

        # Bankroll: last resolved balance_after minus any pending stakes
        current_balance = get_current_balance(trades)

        if current_balance <= 0:
            print(f"  WARNING: Bankroll exhausted (${current_balance:.2f}). Skipping bet.")
            signal_result = None
        else:
            # Deduplicate -- skip if we already have a trade for this bet candle
            slug = f"btc-updown-5m-{bet_ts}"
            if any(t.get("pm_slug") == slug for t in trades):
                print(f"  Duplicate signal for {slug} -- already logged, skipping.")
                signal_result = None
            else:
                # Fetch the Polymarket 5-min market for this bet candle (open market)
                pm = fetch_polymarket_5m_market(bet_ts, closed=False)

                pm_question   = slug
                pm_up_price   = "N/A"
                pm_down_price = "N/A"
                fill_token_id = ""

                if pm:
                    pm_question = pm["question"]
                    token_ids   = pm.get("token_ids", [])
                    if len(token_ids) >= 2:
                        fill_token_id = token_ids[0] if signal == "BET_UP" else token_ids[1]

                    # Fetch CLOB midpoint prices for live token pricing
                    if len(token_ids) >= 2:
                        up_mid   = fetch_clob_midpoint(token_ids[0])
                        down_mid = fetch_clob_midpoint(token_ids[1])
                        if up_mid is not None:
                            pm_up_price = f"{up_mid:.3f}"
                        if down_mid is not None:
                            pm_down_price = f"{down_mid:.3f}"
                    # Fallback to Gamma outcomePrices if CLOB unavailable
                    if pm_up_price == "N/A" and pm["up_price"] is not None:
                        pm_up_price = f"{pm['up_price']:.3f}"
                    if pm_down_price == "N/A" and pm["down_price"] is not None:
                        pm_down_price = f"{pm['down_price']:.3f}"

                # Always post a limit order at $0.50. Whether it fills is
                # determined at resolution by odds_low (fill_likely). No
                # signal-time midpoint gate -- the limit either touches or it
                # doesn't during the 5-minute window.
                bet_size = compute_half_kelly(current_balance, LIMIT_PRICE)

                if bet_size <= 0:
                    print(f"  WARNING: Kelly gives $0 bet -- bankroll exhausted, skipping.")
                    signal_result = None
                else:
                    # Log the trade
                    trade_row = {
                        "signal_time":     now.isoformat(),
                        "bet_candle_time": bet_dt.isoformat(),
                        "pm_slug":         slug,
                        "signal":          signal,
                        "score":           f"{score:.1f}",
                        "ema9":            f"{ema9:.2f}",
                        "close":           f"{close:.2f}",
                        "pm_question":     pm_question,
                        "pm_up_price":     pm_up_price,
                        "pm_down_price":   pm_down_price,
                        "fill_side":       fill_side,
                        "fill_token_id":   fill_token_id,
                        "balance_before":  f"{current_balance:.2f}",
                        "bet_size":        f"{bet_size:.2f}",
                        "odds_low":        "PENDING",
                        "odds_high":       "PENDING",
                        "fill_likely":     "PENDING",
                        "pm_winner":       "PENDING",
                        "outcome":         "PENDING",
                        "pnl":             "PENDING",
                        "balance_after":   "PENDING",
                        "running_pnl":     "PENDING",
                    }
                    trades.append(trade_row)

                    kelly_pct = (bet_size / current_balance) * 100
                    print(f"  SIGNAL     : {signal}  score={score:.1f}  EMA9={ema9:.2f}  close={close:.2f}")
                    print(f"  Balance    : ${current_balance:.2f}  ->  stake ${bet_size:.2f} (half-Kelly {kelly_pct:.1f}% @ $0.50 limit)")
                    print(f"  Market     : {pm_question}")
                    print(f"  Up={pm_up_price}  Down={pm_down_price}  fill_side={fill_side}")
                    print(f"  Bet candle : {bet_dt.strftime('%H:%M:%S UTC')}  slug={slug}")

    # Save if anything changed
    if resolved or signal_result is not None:
        try:
            save_trades(trades)
            print(f"  Saved -> {TRADES_FILE}")
        except Exception as e:
            print(f"  [CSV] Failed to save trades: {e}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="EMA(9) paper trade runner")
    parser.add_argument("--once", action="store_true", help="Run one cycle and exit")
    args = parser.parse_args()

    if args.once:
        run_cycle()
    else:
        print("EMA(9) Paper Trade Runner -- cherry-picked buckets")
        print(f"Trades log  : {TRADES_FILE}")
        print(f"DOWN buckets: {EMA_DOWN_RANGES}")
        print(f"UP   buckets: {EMA_UP_RANGES}")
        print(f"Half-Kelly  : dynamic (price-adjusted, cap={MAX_BET_FRACTION*100:.0f}%, WR={BACKTEST_WIN_RATE*100:.1f}%)  starting balance: ${STARTING_BALANCE:.0f}")
        print("Press Ctrl+C to stop.\n")

        while True:
            now           = datetime.now(timezone.utc)
            next_boundary = next_candle_boundary(now)
            wait          = (next_boundary - now).total_seconds()
            print(f"Next candle boundary at {next_boundary.strftime('%H:%M:%S UTC')} (in {wait:.0f}s)...")
            sleep_until(next_boundary)

            # Wait for Coinbase to propagate the closed candle
            time.sleep(CANDLE_BUFFER_SEC)
            run_cycle()

"""
Backtest: EMA(9) deviation score on BTC 5m candles for a prediction market.

Score (0-100):
  Percentile rank of (close - EMA9) / EMA9 over the last RANK_WINDOW candles.
  100 = price far above EMA (overbought/greedy)
    0 = price far below EMA (oversold/fearful)

Signal thresholds (mean-reversion):
  score >= SCORE_HIGH → BET DOWN  (price extended above EMA, likely to revert)
  score <= SCORE_LOW  → BET UP    (price extended below EMA, likely to revert)

Win conditions (prediction market):
  UP  bet: close > open → win
  DOWN bet: close < open → win

Fetches candles from Coinbase Exchange public API.
"""

import csv
import requests
from datetime import datetime, timezone

COINBASE_API = "https://api.exchange.coinbase.com"
PRODUCT_ID   = "BTC-USD"
GRANULARITY  = 300   # 5 minutes in seconds
EMA_PERIOD   = 9
RANK_WINDOW  = 50    # candles used for deviation percentile ranking
SCORE_HIGH   = 80
SCORE_LOW    = 20
CANDLE_LIMIT = 300   # max candles per Coinbase request


# ---------------------------------------------------------------------------
# Data fetching
# ---------------------------------------------------------------------------

def fetch_candles(num_candles: int = 300) -> list[dict]:
    """
    Fetch up to num_candles five-minute BTC-USD candles from Coinbase.
    Paginates backwards in time using start/end params (300 candles per request max).
    Returns list of dicts sorted oldest -> newest.
    Each dict: {time, open, high, low, close, volume}
    """
    import time as _time

    url         = f"{COINBASE_API}/products/{PRODUCT_ID}/candles"
    page_size   = CANDLE_LIMIT
    all_candles = []
    end_ts      = int(_time.time())

    pages_needed = -(-num_candles // page_size)  # ceiling division

    for page in range(pages_needed):
        start_ts = end_ts - (page_size * GRANULARITY)
        params   = {"granularity": GRANULARITY, "start": start_ts, "end": end_ts}
        resp     = requests.get(url, params=params, timeout=10)
        resp.raise_for_status()

        raw = resp.json()
        if not raw:
            print(f"  Page {page + 1}: no data returned, stopping early.")
            break

        batch = [
            {
                "time":   row[0],
                "low":    float(row[1]),
                "high":   float(row[2]),
                "open":   float(row[3]),
                "close":  float(row[4]),
                "volume": float(row[5]),
            }
            for row in raw
        ]
        all_candles.extend(batch)

        fetched_so_far = len(set(c["time"] for c in all_candles))
        print(f"  Page {page + 1}/{pages_needed} — {len(batch)} candles fetched  (total unique: {fetched_so_far})", end="\r")

        end_ts = start_ts

    print()

    # Deduplicate by timestamp
    seen = {}
    for c in all_candles:
        seen[c["time"]] = c
    candles = sorted(seen.values(), key=lambda c: c["time"])

    # Drop the last candle — still in progress
    if candles:
        candles = candles[:-1]

    return candles[-num_candles:]


# ---------------------------------------------------------------------------
# Indicators
# ---------------------------------------------------------------------------

def compute_ema(closes: list[float], period: int) -> list[float | None]:
    """
    Standard EMA using smoothing factor k = 2 / (period + 1).
    First `period - 1` values are None; index `period - 1` is seeded with
    the simple average of the first `period` closes.
    """
    ema    = [None] * len(closes)
    k      = 2.0 / (period + 1)
    warmup = period - 1

    if len(closes) < period:
        return ema

    ema[warmup] = sum(closes[:period]) / period

    for i in range(period, len(closes)):
        ema[i] = closes[i] * k + ema[i - 1] * (1 - k)

    return ema


def compute_ema_score(candles: list[dict], window: int = RANK_WINDOW) -> list[float | None]:
    """
    0-100 score: percentile rank of (close - EMA9) / EMA9 deviation
    over the last `window` candles.

    High score = price extended above EMA = overbought.
    Low  score = price extended below EMA = oversold.
    None until enough valid deviations to rank.
    """
    closes     = [c["close"] for c in candles]
    ema_values = compute_ema(closes, EMA_PERIOD)
    scores     = [None] * len(candles)
    deviations = []

    for i, (close, ema) in enumerate(zip(closes, ema_values)):
        if ema is None:
            deviations.append(None)
            continue

        dev = (close - ema) / ema * 100
        deviations.append(dev)

        window_devs = [
            d for d in deviations[max(0, i - window + 1): i + 1]
            if d is not None
        ]

        if len(window_devs) < 2:
            continue

        scores[i] = sum(1 for d in window_devs if d <= dev) / len(window_devs) * 100

    return scores, ema_values


# ---------------------------------------------------------------------------
# Backtest
# ---------------------------------------------------------------------------

def _build_events(candles: list[dict], scores: list[float | None], ema_values: list[float | None]) -> list[dict]:
    """
    Build a list of all candidate events (one per valid scored candle that is
    not at a data gap). Each event stores the score and the next-candle outcome
    so that threshold sweeps can filter without re-iterating candles.
    """
    events      = []
    gap_skipped = 0

    for i in range(len(candles) - 1):
        score = scores[i]
        if score is None:
            continue

        if candles[i + 1]["time"] != candles[i]["time"] + GRANULARITY:
            gap_skipped += 1
            continue

        bet_candle = candles[i + 1]
        o, c = bet_candle["open"], bet_candle["close"]
        went_up   = c > o
        went_down = c < o

        events.append({
            "signal_time": datetime.fromtimestamp(candles[i]["time"],   tz=timezone.utc).strftime("%Y-%m-%d %H:%M"),
            "bet_time":    datetime.fromtimestamp(bet_candle["time"],   tz=timezone.utc).strftime("%Y-%m-%d %H:%M"),
            "ema9":        round(ema_values[i], 2),
            "close":       round(candles[i]["close"], 2),
            "score":       round(score, 1),
            "bet_open":    o,
            "bet_close":   c,
            "went_up":     went_up,
            "went_down":   went_down,
        })

    if gap_skipped:
        print(f"NOTE: {gap_skipped} candle(s) skipped due to data gaps.")

    return events


def _apply_thresholds(events: list[dict], score_high: float, score_low: float) -> list[dict]:
    """Filter events by threshold and attach direction + outcome."""
    results = []
    for e in events:
        score = e["score"]
        if score >= score_high:
            direction = "DOWN"
        elif score <= score_low:
            direction = "UP"
        else:
            continue

        if e["went_up"]:
            outcome = "WIN" if direction == "UP" else "LOSS"
        elif e["went_down"]:
            outcome = "WIN" if direction == "DOWN" else "LOSS"
        else:
            outcome = "PUSH"

        results.append({**e, "direction": direction, "outcome": outcome})

    return results


def _apply_bucket_filter(events: list[dict],
                         down_ranges: list[tuple[float, float]],
                         up_ranges:   list[tuple[float, float]]) -> list[dict]:
    """
    Filter events to only specific score buckets rather than a single threshold.
    down_ranges: list of (lo, hi) score bands that trigger a DOWN bet
    up_ranges:   list of (lo, hi) score bands that trigger an UP bet
    Ranges are inclusive on both ends.
    """
    results = []
    for e in events:
        score = e["score"]

        if any(lo <= score <= hi for lo, hi in down_ranges):
            direction = "DOWN"
        elif any(lo <= score <= hi for lo, hi in up_ranges):
            direction = "UP"
        else:
            continue

        if e["went_up"]:
            outcome = "WIN" if direction == "UP" else "LOSS"
        elif e["went_down"]:
            outcome = "WIN" if direction == "DOWN" else "LOSS"
        else:
            outcome = "PUSH"

        results.append({**e, "direction": direction, "outcome": outcome})

    return results


def run_backtest(candles: list[dict], score_high: float = SCORE_HIGH, score_low: float = SCORE_LOW) -> list[dict]:
    if len(candles) < EMA_PERIOD + RANK_WINDOW + 2:
        print(f"WARNING: Only {len(candles)} candles — need at least {EMA_PERIOD + RANK_WINDOW + 2}. Aborting.")
        return []

    scores, ema_values = compute_ema_score(candles)
    events = _build_events(candles, scores, ema_values)
    return _apply_thresholds(events, score_high, score_low)


def run_threshold_sweep(candles: list[dict], thresholds: list[tuple[float, float]] | None = None) -> None:
    """
    Compute scores once, then sweep over threshold pairs and print a win-rate
    table. Thresholds are (score_high, score_low) pairs — e.g. (80, 20).
    """
    if thresholds is None:
        thresholds = [(80, 20), (85, 15), (90, 10), (95, 5)]

    if len(candles) < EMA_PERIOD + RANK_WINDOW + 2:
        print("Not enough candles for sweep.")
        return

    scores, ema_values = compute_ema_score(candles)
    events = _build_events(candles, scores, ema_values)

    print(f"\n{'='*74}")
    print(f"  EMA({EMA_PERIOD}) Threshold Sweep — BTC/USD 5m  |  {len(candles):,} candles")
    print(f"{'='*74}")
    print(f"  {'Thresh':>10}  {'Trades':>7}  {'Wins':>6}  {'Losses':>7}  {'WR':>7}  {'UP WR':>7}  {'DN WR':>7}  Bar")
    print(f"  {'-'*10}  {'-'*7}  {'-'*6}  {'-'*7}  {'-'*7}  {'-'*7}  {'-'*7}  ---")

    for high, low in thresholds:
        results = _apply_thresholds(events, high, low)
        if not results:
            print(f"  {high:.0f}/{low:.0f}{'':>6}  (no trades)")
            continue

        wins    = sum(1 for r in results if r["outcome"] == "WIN")
        losses  = sum(1 for r in results if r["outcome"] == "LOSS")
        decided = wins + losses
        wr      = wins / decided * 100 if decided else 0.0

        ups     = [r for r in results if r["direction"] == "UP"]
        downs   = [r for r in results if r["direction"] == "DOWN"]
        up_dec  = sum(1 for r in ups   if r["outcome"] != "PUSH")
        dn_dec  = sum(1 for r in downs if r["outcome"] != "PUSH")
        up_wins = sum(1 for r in ups   if r["outcome"] == "WIN")
        dn_wins = sum(1 for r in downs if r["outcome"] == "WIN")
        up_wr   = up_wins / up_dec * 100 if up_dec else 0.0
        dn_wr   = dn_wins / dn_dec * 100 if dn_dec else 0.0

        bar   = "#" * int(wr / 2)
        edge  = " <-- edge" if wr > 50.9 else ""
        label = f"{high:.0f}/{low:.0f}"
        print(
            f"  {label:>10}  {len(results):>7,}  {wins:>6,}  {losses:>7,}  "
            f"{wr:>6.1f}%  {up_wr:>6.1f}%  {dn_wr:>6.1f}%  {bar}{edge}"
        )

    print(f"{'='*74}\n")


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def print_summary(results: list[dict]) -> None:
    if not results:
        print("No trades generated.")
        return

    wins    = sum(1 for r in results if r["outcome"] == "WIN")
    losses  = sum(1 for r in results if r["outcome"] == "LOSS")
    pushes  = sum(1 for r in results if r["outcome"] == "PUSH")
    decided = wins + losses
    wr      = wins / decided * 100 if decided else 0.0

    ups       = [r for r in results if r["direction"] == "UP"]
    downs     = [r for r in results if r["direction"] == "DOWN"]
    up_wins   = sum(1 for r in ups   if r["outcome"] == "WIN")
    down_wins = sum(1 for r in downs if r["outcome"] == "WIN")

    print(f"\n{'='*72}")
    print(f"  EMA({EMA_PERIOD}) Score Backtest — BTC/USD 5m  |  {len(results)} trades")
    print(f"  Thresholds: score >= {SCORE_HIGH} -> DOWN  |  score <= {SCORE_LOW} -> UP")
    print(f"{'='*72}")
    print(f"  Wins:     {wins}")
    print(f"  Losses:   {losses}")
    print(f"  Pushes:   {pushes}  (excluded from win rate)")
    print(f"  Win Rate: {wr:.1f}%  ({decided} decided trades)")
    print(f"{'='*72}")
    if ups:
        print(f"  UP   signals: {len(ups):>4}  |  wins: {up_wins:>4}  |  win rate: {up_wins / len(ups) * 100:.1f}%")
    if downs:
        print(f"  DOWN signals: {len(downs):>4}  |  wins: {down_wins:>4}  |  win rate: {down_wins / len(downs) * 100:.1f}%")
    print(f"{'='*72}\n")

    print(f"  {'Signal Time':>16}  {'Dir':>4}  {'EMA9':>10}  {'Close':>10}  {'Score':>5}  {'Open':>10}  {'Close':>10}  Outcome")
    print(f"  {'-'*16}  {'-'*4}  {'-'*10}  {'-'*10}  {'-'*5}  {'-'*10}  {'-'*10}  -------")
    for r in results:
        print(
            f"  {r['signal_time']:>16}  {r['direction']:>4}  "
            f"{r['ema9']:>10.2f}  {r['close']:>10.2f}  {r['score']:>5.1f}  "
            f"{r['bet_open']:>10.2f}  {r['bet_close']:>10.2f}  {r['outcome']}"
        )
    print()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    target = 10_000
    print(f"Fetching {target:,} BTC-USD 5m candles from Coinbase (paginated)...")
    candles = fetch_candles(num_candles=target)
    print(f"Fetched {len(candles):,} candles.")

    run_threshold_sweep(candles)

    # Cherry-picked buckets: DOWN 80-85 + 95-100, UP 0-5 + 15-20
    scores, ema_values = compute_ema_score(candles)
    events  = _build_events(candles, scores, ema_values)
    results = _apply_bucket_filter(
        events,
        down_ranges=[(80, 85), (95, 100)],
        up_ranges=  [(0,   5), (15,  20)],
    )
    print_summary(results)

    if results:
        csv_path = "backtest_ema_results.csv"
        fields = ["signal_time", "bet_time", "ema9", "close", "score",
                  "direction", "bet_open", "bet_close", "outcome"]
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(results)
        print(f"Results saved to {csv_path}")

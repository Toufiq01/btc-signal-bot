cat << 'EOF' > bot.py
import os
import ccxt
import pandas as pd
import numpy as np
import requests
from datetime import datetime, timezone

# ==========================================
# 1. TELEGRAM & MARKET SETTINGS
# ==========================================
TELEGRAM_TOKEN   = os.environ.get("TELEGRAM_TOKEN", "")
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "")

SYMBOL    = "BTC/USDT"
TIMEFRAME = "5m"  # GitHub Actions 5 মিনিট পরপর চলে, তাই 5m সবচেয়ে ভালো (চাইলে "1m" দিতে পারেন)

# Tutorial Default Settings
STOP_ATR_LEN = 59
STOP_MULT    = 5.0
HEAT_ATR_LEN = 71
LEVELS_INP   = 18
HEAT_THRESH  = 3
SCORE_VAL    = 6

BB_LEN    = 12
BB_DEV    = 1.0
FAST_LEN  = 14
SLOW_LEN  = 24
SIG_LEN   = 10

RR_RATIO  = 1.5

exchange = ccxt.binance({'enableRateLimit': True})

def send_telegram(message: str):
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        print("[Error] TELEGRAM_TOKEN or TELEGRAM_CHAT_ID is missing!")
        return
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    payload = {
        "chat_id": TELEGRAM_CHAT_ID,
        "text": message,
        "parse_mode": "HTML"
    }
    try:
        r = requests.post(url, json=payload, timeout=10)
        if r.status_code != 200:
            print(f"[Telegram Error] {r.text}")
        else:
            print("[Telegram] Message sent successfully!")
    except Exception as e:
        print(f"[Telegram Exception] {e}")

# ==========================================
# 2. INDICATOR LOGIC (Exact Pine Script Port)
# ==========================================
def calculate_signals(df: pd.DataFrame):
    high  = df['high'].values
    low   = df['low'].values
    close = df['close'].values
    open_ = df['open'].values
    n = len(df)

    tr = np.zeros(n)
    tr[0] = high[0] - low[0]
    for i in range(1, n):
        tr[i] = max(high[i] - low[i], abs(high[i] - close[i-1]), abs(low[i] - close[i-1]))

    atr_trail = pd.Series(tr).ewm(span=STOP_ATR_LEN, adjust=False).mean().values
    stop_offset = STOP_MULT * atr_trail
    bull_stop = high - stop_offset
    bear_stop = low + stop_offset

    trend_up   = np.zeros(n)
    trend_down = np.zeros(n)
    trend_dir  = np.ones(n, dtype=int)
    trail      = np.zeros(n)
    ex         = np.zeros(n)

    trend_up[0]   = bull_stop[0]
    trend_down[0] = bear_stop[0]
    trail[0]      = trend_up[0]
    ex[0]         = high[0]

    for i in range(1, n):
        trend_up[i]   = max(bull_stop[i], trend_up[i-1]) if close[i-1] > trend_up[i-1] else bull_stop[i]
        trend_down[i] = min(bear_stop[i], trend_down[i-1]) if close[i-1] < trend_down[i-1] else bear_stop[i]
        if close[i] > trend_down[i-1]:
            trend_dir[i] = 1
        elif close[i] < trend_up[i-1]:
            trend_dir[i] = -1
        else:
            trend_dir[i] = trend_dir[i-1]

        trail[i] = trend_up[i] if trend_dir[i] == 1 else trend_down[i]

        if trend_dir[i] != trend_dir[i-1]:
            ex[i] = high[i] if trend_dir[i] == 1 else low[i]
        else:
            ex[i] = max(ex[i-1], high[i]) if trend_dir[i] == 1 else min(ex[i-1], low[i])

    fib1 = ex + (trail - ex) * 0.618
    fib2 = ex + (trail - ex) * 0.786
    fib3 = ex + (trail - ex) * 0.886

    idx = n - 2  # Last CLOSED candle
    hi_win = high[idx - HEAT_ATR_LEN : idx + 1]
    lo_win = low[idx - HEAT_ATR_LEN : idx + 1]
    hi_val = np.max(hi_win)
    lo_val = np.min(lo_win)
    step   = (hi_val - lo_val) / LEVELS_INP if hi_val > lo_val else 1e-6

    lvl_vals = [lo_val + step * k for k in range(LEVELS_INP)]
    lvl_cnts = [int(np.sum((hi_win >= lvl) & (lo_win <= lvl))) for lvl in lvl_vals]

    def get_score(val):
        dists = [abs(val - lvl) for lvl in lvl_vals]
        best_idx = int(np.argmin(dists))
        raw = (float(lvl_cnts[best_idx]) - HEAT_THRESH) / 10.0
        norm = min(max(raw, 0.0), 1.0)
        return round(1 + norm * 9)

    score = np.mean([get_score(trail[idx]), get_score(fib1[idx]), get_score(fib2[idx]), get_score(fib3[idx]), get_score(trail[idx])])

    bull_flip = (trend_dir[idx] == 1 and trend_dir[idx-1] == -1)
    bear_flip = (trend_dir[idx] == -1 and trend_dir[idx-1] == 1)

    c, o, h, l = close[idx], open_[idx], high[idx], low[idx]
    bull_pa = (c > o) and ((c - o) > (h - l) * 0.5)
    bear_pa = (c < o) and ((o - c) > (h - l) * 0.5)
    mom_up  = (c > high[idx-1]) and (c > high[idx-2])
    mom_dn  = (c < low[idx-1]) and (c < low[idx-2])

    sig_l = bull_pa and mom_up and (trend_dir[idx] == 1) and (score > SCORE_VAL)
    sig_s = bear_pa and mom_dn and (trend_dir[idx] == -1) and (score > SCORE_VAL)

    close_s = pd.Series(close)
    fast_ma = close_s.ewm(span=FAST_LEN, adjust=False).mean()
    slow_ma = close_s.ewm(span=SLOW_LEN, adjust=False).mean()
    macd    = fast_ma - slow_ma
    std     = macd.rolling(BB_LEN).std()
    sma_m   = macd.rolling(BB_LEN).mean()
    upper   = sma_m + (std * BB_DEV)
    lower   = sma_m - (std * BB_DEV)

    easy_bull = macd.iloc[idx] >= upper.iloc[idx]
    easy_bear = macd.iloc[idx] <= lower.iloc[idx]

    valid_buy  = (sig_l or bull_flip) and (c > o) and easy_bull
    valid_sell = (sig_s or bear_flip) and (c < o) and easy_bear

    return {
        "valid_buy": valid_buy,
        "valid_sell": valid_sell,
        "entry": c,
        "fib618": fib1[idx],
        "trail": trail[idx],
        "score": round(score, 1)
    }

# ==========================================
# 3. SINGLE RUN EXECUTION
# ==========================================
def main():
    print(f"Checking {SYMBOL} ({TIMEFRAME}) at {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')} UTC...")
    ohlcv = exchange.fetch_ohlcv(SYMBOL, timeframe=TIMEFRAME, limit=250)
    df = pd.DataFrame(ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])

    res = calculate_signals(df)

    if res['valid_buy']:
        entry = res['entry']
        sl = res['fib618'] if res['fib618'] < entry else res['trail']
        risk = entry - sl
        tp = entry + (risk * RR_RATIO)
        msg = (
            f"🟢 <b>BUY SIGNAL ({SYMBOL} - {TIMEFRAME})</b>\n"
            f"Entry: <code>{entry:.2f}</code>\n"
            f"Stop Loss (Fib 61.8): <code>{sl:.2f}</code>\n"
            f"Take Profit (1:{RR_RATIO}): <code>{tp:.2f}</code>\n"
            f"Heatmap Score: {res['score']}/10"
        )
        send_telegram(msg)

    elif res['valid_sell']:
        entry = res['entry']
        sl = res['fib618'] if res['fib618'] > entry else res['trail']
        risk = sl - entry
        tp = entry - (risk * RR_RATIO)
        msg = (
            f"🔴 <b>SELL SIGNAL ({SYMBOL} - {TIMEFRAME})</b>\n"
            f"Entry: <code>{entry:.2f}</code>\n"
            f"Stop Loss (Fib 61.8): <code>{sl:.2f}</code>\n"
            f"Take Profit (1:{RR_RATIO}): <code>{tp:.2f}</code>\n"
            f"Heatmap Score: {res['score']}/10"
        )
        send_telegram(msg)

    else:
        print(f"No signal. Last close: {res['entry']:.2f} | Heatmap Score: {res['score']}/10")

if __name__ == "__main__":
    main()
EOF
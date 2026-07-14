"""
OpenOptions - Professional Institutional Grade Quantitative Options Platform
Developed for Indian F&O (NSE) Market Analysis & EOD Backtesting.
"""

import datetime
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import scipy.stats as stat
import streamlit as strl
import yfinance as yf
from plotly.subplots import make_subplots

# ==============================================================================
# 1. ARCHITECTURE & LOGGING CONFIGURATION
# ==============================================================================
logging.basicConfig(
   level=logging.INFO,
   format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("OpenOptions.Engine")

strl.set_page_config(
   page_title="OpenOptions | Institutional EOD Platform",
   page_icon="⚡",
   layout="wide",
   initial_sidebar_state="expanded",
)

# Professional Bloomberg/TradingView Dark Theme CSS
THEME_CSS = """
<style>
   @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600;700&family=Inter:wght@400;500;600;700&display=swap');
   
   :root {
       --bg-main: #0B0E11;
       --bg-panel: #161A1E;
       --border-color: #23282E;
       --text-main: #E0E3EB;
       --text-muted: #848E9C;
       --accent: #F0B90B;
       --positive: #0ECB81;
       --negative: #F6465D;
       --info: #2196F3;
   }
   html, body, [data-testid="stAppViewContainer"] {
       background-color: var(--bg-main);
       color: var(--text-main);
       font-family: 'Inter', sans-serif;
   }
   [data-testid="stSidebar"] {
       background-color: #12161A !important;
       border-right: 1px solid var(--border-color);
   }
   .kpi-card {
       background-color: var(--bg-panel);
       border: 1px solid var(--border-color);
       border-radius: 8px;
       padding: 16px;
       box-shadow: 0 4px 12px rgba(0,0,0,0.5);
   }
   .kpi-title {
       font-size: 11px;
       text-transform: uppercase;
       letter-spacing: 1.2px;
       color: var(--text-muted);
       margin-bottom: 8px;
   }
   .kpi-value {
       font-family: 'JetBrains Mono', monospace;
       font-size: 22px;
       font-weight: 700;
       color: var(--text-main);
   }
   .kpi-positive { color: var(--positive); }
   .kpi-negative { color: var(--negative); }
   .kpi-accent { color: var(--accent); }
   
   .badge {
       padding: 4px 8px;
       border-radius: 4px;
       font-size: 11px;
       font-weight: 700;
       font-family: 'JetBrains Mono', monospace;
       text-transform: uppercase;
       display: inline-block;
   }
   .badge-elite { background: rgba(14,203,129,0.15); color: #0ECB81; border: 1px solid #0ECB81; }
   .badge-excellent { background: rgba(33,150,243,0.15); color: #2196F3; border: 1px solid #2196F3; }
   .badge-good { background: rgba(240,185,11,0.15); color: #F0B90B; border: 1px solid #F0B90B; }
   .badge-average { background: rgba(132,142,156,0.15); color: #848E9C; border: 1px solid #848E9C; }
   .badge-reject { background: rgba(246,70,93,0.15); color: #F6465D; border: 1px solid #F6465D; }
   
   h1, h2, h3, h4, h5 { font-family: 'Inter', sans-serif; font-weight: 600; }
   .stTabs [data-baseweb="tab"] { font-family: 'Inter', sans-serif; font-weight: 500;}
</style>
"""
strl.markdown(THEME_CSS, unsafe_allow_html=True)

# ==============================================================================
# 2. CORE DATA STRUCTURES & DATACLASSES
# ==============================================================================
@dataclass
class OptionLeg:
   """Represents a single leg in an options strategy."""
   strike: float
   type_: str  # "CALL" or "PUT"
   side: str   # "BUY" or "SELL"
   dte: float
   price: float
   delta: float
   gamma: float
   theta: float
   vega: float
   iv: float

@dataclass
class StrategyMetrics:
   """Comprehensive metrics for an evaluated options strategy."""
   name: str
   net_credit: float
   net_debit: float
   max_profit: float
   max_loss: float
   breakevens: List[float]
   pop: float  # Probability of Profit
   risk_reward: float
   ev: float
   margin_req: float
   legs: List[OptionLeg]
   recommendation_score: float = 0.0

@dataclass
class TradeRecord:
   """Historical trade log entry for backtesting."""
   entry_date: pd.Timestamp
   exit_date: pd.Timestamp
   entry_price: float
   exit_price: float
   return_pct: float
   days_held: int

@dataclass
class BacktestStats:
   """Institutional backtest performance metrics."""
   total_trades: int
   win_rate: float
   cagr: float
   max_drawdown: float
   sharpe_ratio: float
   sortino_ratio: float
   profit_factor: float
   expectancy: float
   avg_win: float
   avg_loss: float
   equity_curve: pd.Series
   trade_log: List[TradeRecord]
   monthly_returns: pd.DataFrame

# ==============================================================================
# 3. EOD MARKET DATA LAYER
# ==============================================================================
class MarketDataGateway:
   """Handles EOD data extraction using caching and concurrency."""
   
   @staticmethod
   @strl.cache_data(ttl=86400)
   def fetch_universe() -> List[str]:
       """Returns liquid NSE F&O universe constituents."""
       return [
           "RELIANCE", "HDFCBANK", "ICICIBANK", "INFY", "TCS", "ITC", "LT", 
           "SBIN", "BHARTIARTL", "BAJFINANCE", "AXISBANK", "KOTAKBANK", "M&M", 
           "MARUTI", "SUNPHARMA", "ULTRACEMCO", "HINDUNILVR", "NTPC", "TATAMOTORS",
           "POWERGRID", "TATASTEEL", "COALINDIA", "BAJAJFINSV", "ONGC", "HCLTECH",
           "ASIANPAINT", "ADANIENT", "ADANIPORTS", "TITAN", "HAL", "JSWSTEEL",
           "INDUSINDBK", "GRASIM", "TECHM", "HINDALCO", "DIVISLAB", "CIPLA", 
           "DRREDDY", "BRITANNIA", "EICHERMOT", "APOLLOHOSP", "BAJAJ-AUTO",
           "SHRIRAMFIN", "WIPRO", "HEROMOTOCO", "BPCL", "TATACONSUM", "ZOMATO",
           "TRENT", "BEL", "PFC", "RECLTD", "VEDL", "GAIL", "AMBUJACEM", 
           "TVSMOTOR", "CHOLAFIN", "INDIGO", "PIDILITIND", "HDFCLIFE", "DLF", 
           "SBILIFE", "BANKBARODA", "PNB", "LTIM", "HINDCOPPER", "CUMMINSIND"
       ]

   @staticmethod
   @strl.cache_data(ttl=3600, show_spinner=False)
   def fetch_historical_data(symbol: str, start_date: str, end_date: str) -> pd.DataFrame:
       """Fetches and cleans OHLCV data for a given symbol."""
       try:
           ticker = "^NSEI" if symbol == "NIFTY50" else f"{symbol}.NS"
           df = yf.download(ticker, start=start_date, end=end_date, progress=False, group_by="ticker")
           if df.empty:
               return pd.DataFrame()
           
           # Handle yfinance multi-index structural changes
           if isinstance(df.columns, pd.MultiIndex):
               if ticker in df.columns.levels[0]:
                   df = df.xs(ticker, axis=1, level=0)
               else:
                   df.columns = df.columns.droplevel(0) 

           df.index = pd.to_datetime(df.index).tz_localize(None)
           df.columns = [col.capitalize() for col in df.columns]
           
           req_cols = ["Open", "High", "Low", "Close", "Volume"]
           if not all(col in df.columns for col in req_cols):
               return pd.DataFrame()
               
           return df[req_cols].dropna()
       except Exception as e:
           logger.error(f"Data fetch error for {symbol}: {e}")
           return pd.DataFrame()

# ==============================================================================
# 4. INSTITUTIONAL TECHNICAL ENGINE (VECTORIZED)
# ==============================================================================
class TechnicalEngine:
   """Calculates professional quantitative momentum and volatility factors."""

   @staticmethod
   def _wilder_smooth(series: pd.Series, period: int) -> pd.Series:
       """Wilder's smoothing: an EMA with alpha = 1/period. This is what ATR, RSI, and ADX
       are actually defined with; a plain simple moving average is a common but materially
       different approximation."""
       return series.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()

   @classmethod
   def calc_atr(cls, high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
       tr = pd.concat([
           high - low,
           (high - close.shift(1)).abs(),
           (low - close.shift(1)).abs()
       ], axis=1).max(axis=1)
       return cls._wilder_smooth(tr, period)

   @classmethod
   def calc_rsi(cls, series: pd.Series, period: int = 14) -> pd.Series:
       delta = series.diff()
       gain = cls._wilder_smooth(delta.where(delta > 0, 0.0), period)
       loss = cls._wilder_smooth(-delta.where(delta < 0, 0.0), period)
       rs = gain / (loss + 1e-9)
       return 100.0 - (100.0 / (1.0 + rs))

   @staticmethod
   def calc_macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> Tuple[pd.Series, pd.Series, pd.Series]:
       ema_fast = close.ewm(span=fast, adjust=False).mean()
       ema_slow = close.ewm(span=slow, adjust=False).mean()
       macd = ema_fast - ema_slow
       signal_line = macd.ewm(span=signal, adjust=False).mean()
       return macd, signal_line, macd - signal_line

   @classmethod
   def calc_adx(cls, high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
       up = high - high.shift(1)
       down = low.shift(1) - low
       plus_dm = np.where((up > down) & (up > 0), up, 0.0)
       minus_dm = np.where((down > up) & (down > 0), down, 0.0)
       
       atr = cls.calc_atr(high, low, close, period)
       plus_di = 100 * (cls._wilder_smooth(pd.Series(plus_dm, index=close.index), period) / atr)
       minus_di = 100 * (cls._wilder_smooth(pd.Series(minus_dm, index=close.index), period) / atr)
       
       dx = 100 * (abs(plus_di - minus_di) / (plus_di + minus_di + 1e-9))
       return cls._wilder_smooth(dx, period)

   @staticmethod
   def calc_historical_volatility(close: pd.Series, period: int = 20) -> pd.Series:
       log_returns = np.log(close / close.shift(1))
       return log_returns.rolling(window=period).std() * np.sqrt(252)

   @classmethod
   def apply_technicals(cls, df: pd.DataFrame) -> pd.DataFrame:
       """Applies all vectorized indicators to the OHLCV dataframe."""
       df = df.copy()
       c, h, l, v = df['Close'], df['High'], df['Low'], df['Volume']
       
       df['SMA_50'] = c.rolling(50).mean()
       df['SMA_150'] = c.rolling(150).mean()
       df['SMA_200'] = c.rolling(200).mean()
       
       df['ATR'] = cls.calc_atr(h, l, c)
       df['RSI'] = cls.calc_rsi(c)
       df['MACD'], df['MACD_Signal'], df['MACD_Hist'] = cls.calc_macd(c)
       df['ADX'] = cls.calc_adx(h, l, c)
       
       df['HV_20'] = cls.calc_historical_volatility(c, 20)
       df['HV_252'] = cls.calc_historical_volatility(c, 252)
       
       df['Vol_SMA_50'] = v.rolling(50).mean()
       df['RVOL'] = v / (df['Vol_SMA_50'] + 1e-9)
       
       return df

class RelativeStrengthEngine:
   @staticmethod
   def calculate_rs(stock_df: pd.DataFrame, bench_df: pd.DataFrame) -> Tuple[float, float]:
       """Calculates Mansfield Relative Strength score and relative momentum."""
       if stock_df.empty or bench_df.empty: return 0.0, 0.0
       
       aligned = pd.concat([stock_df['Close'], bench_df['Close']], axis=1, join='inner')
       aligned.columns = ['Stock', 'Bench']
       if len(aligned) < 252: return 0.0, 0.0
       
       ratio = aligned['Stock'] / aligned['Bench']
       rs_line = (ratio / ratio.rolling(252).mean() - 1) * 100
       rs_momentum = rs_line.iloc[-1]
       
       perf_1y = (aligned['Stock'].iloc[-1] / aligned['Stock'].iloc[-252]) - 1
       bench_1y = (aligned['Bench'].iloc[-1] / aligned['Bench'].iloc[-252]) - 1
       outperformance = (perf_1y - bench_1y) * 100
       
       rs_score = max(0.0, min(100.0, 50.0 + (outperformance / 1.5)))
       return rs_score, rs_momentum

# ==============================================================================
# 5. WEINSTEIN STAGE ANALYSIS ENGINE
# ==============================================================================
class WeinsteinAnalyzer:
   """Professional implementation of Stan Weinstein's Market Phase Analysis."""
   
   @staticmethod
   def evaluate_stage(df_daily: pd.DataFrame) -> dict:
       """Calculates stage, slope, transition, and quality metrics using weekly aggregates."""
       df_weekly = df_daily.resample('W').agg({'Open':'first', 'High':'max', 'Low':'min', 'Close':'last', 'Volume':'sum'}).dropna()
       if len(df_weekly) < 52:
           return {"Stage": 0, "Score": 0.0, "Confidence": 0.0, "Support": 0.0, "Resistance": 0.0}
           
       c = df_weekly['Close']
       ma30 = c.rolling(30).mean() # 30-week MA
       ma10 = c.rolling(10).mean() # 10-week MA
       
       # Calculate slope via linear regression over the last 10 weeks
       slopes = []
       x = np.arange(10)
       for i in range(len(ma30)):
           if i < 10 or pd.isna(ma30.iloc[i-10:i]).any():
               slopes.append(0.0)
           else:
               y = ma30.iloc[i-10:i].values
               slope, _ = np.polyfit(x, y, 1)
               normalized_slope = (slope / np.mean(y)) * 100 
               slopes.append(normalized_slope)
               
       df_weekly['Slope_30W'] = slopes
       
       curr_price = c.iloc[-1]
       curr_ma30 = ma30.iloc[-1]
       curr_ma10 = ma10.iloc[-1]
       slope_30w = slopes[-1]
       
       dist_from_30ma = ((curr_price - curr_ma30) / curr_ma30) * 100
       
       # Support/Resistance over recent 26 weeks (~6 months)
       recent_low = df_weekly['Low'].iloc[-26:].min()
       recent_high = df_weekly['High'].iloc[-26:].max()
       
       # Classification Engine
       stage = 4
       confidence = 0.0
       
       # Stage 2: Advancing (Price > MAs, MAs pointing up)
       if curr_price > curr_ma30 and curr_ma10 > curr_ma30 and slope_30w > 0.15:
           stage = 2
           confidence = min(100.0, 50.0 + (slope_30w * 25.0) - abs(dist_from_30ma - 10.0))
       # Stage 1: Basing (Price near MA, MA flat)
       elif abs(slope_30w) <= 0.15 and curr_price > curr_ma30 * 0.95:
           stage = 1
           confidence = 100 - abs(dist_from_30ma * 5)
       # Stage 4: Declining (Price < MA, MA down)
       elif curr_price < curr_ma30 and slope_30w < -0.15:
           stage = 4
           confidence = min(100.0, abs(slope_30w * 30))
       # Stage 3: Topping (Price near MA, MA flat but after uptrend)
       elif curr_price < curr_ma30 and abs(slope_30w) <= 0.15:
           stage = 3
           confidence = 100 - abs(dist_from_30ma * 5)
           
       return {
           "Stage": stage,
           "Quality_Score": max(0.0, min(100.0, confidence if stage == 2 else 0.0)),
           "Slope_30W": slope_30w,
           "Dist_MA": dist_from_30ma,
           "Support": recent_low,
           "Resistance": recent_high
       }

# ==============================================================================
# 6. QUANTITATIVE OPTIONS PRICING ENGINE (BSM)
# ==============================================================================
class OptionsPricingEngine:
   """Derives fair value option metrics using historical volatility and BSM model."""
   
   @staticmethod
   def d1_d2(S: float, K: float, T: float, r: float, sigma: float) -> Tuple[float, float]:
       if T <= 0 or sigma <= 0: return 0.0, 0.0
       d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
       d2 = d1 - sigma * np.sqrt(T)
       return d1, d2

   @classmethod
   def price_option(cls, S: float, K: float, T: float, r: float, sigma: float, is_call: bool) -> dict:
       """Returns Price, Delta, Gamma, Theta, Vega, and Prob ITM."""
       if T <= 0:
           price = max(0.0, S - K) if is_call else max(0.0, K - S)
           return {"price": price, "delta": 1.0 if (is_call and S>K) else (-1.0 if not is_call and S<K else 0.0), 
                   "gamma": 0.0, "theta": 0.0, "vega": 0.0, "prob_itm": 1.0 if price > 0 else 0.0}

       d1, d2 = cls.d1_d2(S, K, T, r, sigma)
       nd1, nd2 = stat.norm.cdf(d1), stat.norm.cdf(d2)
       n_d1, n_d2 = stat.norm.cdf(-d1), stat.norm.cdf(-d2)
       pdf_d1 = stat.norm.pdf(d1)

       gamma = pdf_d1 / (S * sigma * np.sqrt(T))
       vega = (S * np.sqrt(T) * pdf_d1) / 100.0
       
       if is_call:
           price = S * nd1 - K * np.exp(-r * T) * nd2
           delta = nd1
           theta = (-(S * sigma * pdf_d1) / (2 * np.sqrt(T)) - r * K * np.exp(-r * T) * nd2) / 365
           prob_itm = nd2
       else:
           price = K * np.exp(-r * T) * n_d2 - S * n_d1
           delta = nd1 - 1
           theta = (-(S * sigma * pdf_d1) / (2 * np.sqrt(T)) + r * K * np.exp(-r * T) * n_d2) / 365
           prob_itm = n_d2

       return {
           "price": max(0.05, float(price)), "delta": float(delta), "gamma": float(gamma), 
           "theta": float(theta), "vega": float(vega), "prob_itm": float(prob_itm)
       }

   @classmethod
   def generate_theoretical_chain(cls, S: float, T_days: int, r: float, hv: float) -> pd.DataFrame:
       """Generates a matrix of theoretical strikes strictly derived from real Spot & real HV."""
       T = T_days / 365.25
       step = 5 if S < 500 else (10 if S < 1500 else (20 if S < 3000 else 50))
       atm = round(S / step) * step
       strikes = [atm + (i * step) for i in range(-25, 26)]
       
       options = []
       for K in strikes:
           if K <= 0: continue
           # Volatility smile heuristic: +10% IV per 10% OTM distance
           iv = hv * (1.0 + 0.1 * (abs(K - S) / S)) 
           
           call_metrics = cls.price_option(S, K, T, r, iv, True)
           put_metrics = cls.price_option(S, K, T, r, iv, False)
           
           options.append({"Strike": K, "Type": "CALL", "DTE": T_days, "IV": iv, **call_metrics})
           options.append({"Strike": K, "Type": "PUT", "DTE": T_days, "IV": iv, **put_metrics})
           
       return pd.DataFrame(options)

# ==============================================================================
# 7. MULTI-STRATEGY OPTIONS FACTORY
# ==============================================================================
class StrategyBuilder:
   """Evaluates and scores optimal standard option structures."""
   
   @staticmethod
   def _calc_ev_and_score(net_credit: float, max_loss: float, pop: float, rr: float) -> Tuple[float, float]:
       ev = (net_credit * pop) - (max_loss * (1 - pop))
       # Custom scoring formula for recommendation ranking
       score = (pop * 0.4) + (min(rr * 100, 50) * 0.3) + (max(0, ev / (max_loss + 1e-9) * 100) * 0.3)
       return ev, max(0.0, min(100.0, score))

   @classmethod
   def build_bull_put_spread(cls, chain: pd.DataFrame, S: float) -> Optional[StrategyMetrics]:
       puts = chain[chain["Type"] == "PUT"].sort_values("Strike")
       # Target ~0.20 Delta for short leg
       shorts = puts[(puts["delta"] > -0.25) & (puts["delta"] < -0.15)]
       if shorts.empty: shorts = puts[puts["Strike"] < S].tail(3)
       if shorts.empty: return None
       
       short_data = shorts.iloc[-1]
       longs = puts[puts["Strike"] < short_data["Strike"]]
       if longs.empty: return None
       long_data = longs.iloc[-2] if len(longs) > 1 else longs.iloc[-1] # Buy 2 strikes out if possible
       
       leg1 = OptionLeg(short_data["Strike"], "PUT", "SELL", short_data["DTE"], short_data["price"], short_data["delta"], short_data["gamma"], short_data["theta"], short_data["vega"], short_data["IV"])
       leg2 = OptionLeg(long_data["Strike"], "PUT", "BUY", long_data["DTE"], long_data["price"], long_data["delta"], long_data["gamma"], long_data["theta"], long_data["vega"], long_data["IV"])
       
       credit = leg1.price - leg2.price
       width = leg1.strike - leg2.strike
       if credit <= 0 or width <= 0: return None
       
       loss = width - credit
       pop = 1.0 - short_data["prob_itm"]
       rr = credit / loss if loss > 0 else 0
       ev, rec = cls._calc_ev_and_score(credit, loss, pop, rr)
       
       return StrategyMetrics("Bull Put Spread", credit, 0, credit, loss, [leg1.strike - credit], pop*100, rr, ev, loss, [leg1, leg2], rec)

   @classmethod
   def build_bear_call_spread(cls, chain: pd.DataFrame, S: float) -> Optional[StrategyMetrics]:
       calls = chain[chain["Type"] == "CALL"].sort_values("Strike")
       shorts = calls[(calls["delta"] < 0.25) & (calls["delta"] > 0.15)]
       if shorts.empty: shorts = calls[calls["Strike"] > S].head(3)
       if shorts.empty: return None
       
       short_data = shorts.iloc[0]
       longs = calls[calls["Strike"] > short_data["Strike"]]
       if longs.empty: return None
       long_data = longs.iloc[1] if len(longs) > 1 else longs.iloc[0]
       
       leg1 = OptionLeg(short_data["Strike"], "CALL", "SELL", short_data["DTE"], short_data["price"], short_data["delta"], short_data["gamma"], short_data["theta"], short_data["vega"], short_data["IV"])
       leg2 = OptionLeg(long_data["Strike"], "CALL", "BUY", long_data["DTE"], long_data["price"], long_data["delta"], long_data["gamma"], long_data["theta"], long_data["vega"], long_data["IV"])
       
       credit = leg1.price - leg2.price
       width = leg2.strike - leg1.strike
       if credit <= 0 or width <= 0: return None
       
       loss = width - credit
       pop = 1.0 - short_data["prob_itm"]
       rr = credit / loss if loss > 0 else 0
       ev, rec = cls._calc_ev_and_score(credit, loss, pop, rr)
       
       return StrategyMetrics("Bear Call Spread", credit, 0, credit, loss, [leg1.strike + credit], pop*100, rr, ev, loss, [leg1, leg2], rec)

   @classmethod
   def build_iron_condor(cls, chain: pd.DataFrame, S: float) -> Optional[StrategyMetrics]:
       bp = cls.build_bull_put_spread(chain, S)
       bc = cls.build_bear_call_spread(chain, S)
       if not bp or not bc: return None
       
       credit = bp.net_credit + bc.net_credit
       width = max(bp.legs[0].strike - bp.legs[1].strike, bc.legs[1].strike - bc.legs[0].strike)
       loss = width - credit
       if loss <= 0: return None
       
       pop = (bp.pop / 100) * (bc.pop / 100)
       rr = credit / loss
       ev, rec = cls._calc_ev_and_score(credit, loss, pop, rr)
       
       be_lower = bp.legs[0].strike - credit
       be_upper = bc.legs[0].strike + credit
       
       return StrategyMetrics("Iron Condor", credit, 0, credit, loss, [be_lower, be_upper], pop*100, rr, ev, loss, bp.legs + bc.legs, rec)

   @classmethod
   def build_covered_call(cls, chain: pd.DataFrame, S: float, rfr: float = 0.065) -> Optional[StrategyMetrics]:
       calls = chain[chain["Type"] == "CALL"].sort_values("Strike")
       shorts = calls[(calls["delta"] < 0.35) & (calls["delta"] > 0.25)]
       if shorts.empty: shorts = calls[calls["Strike"] > S].head(1)
       if shorts.empty: return None
       
       short = shorts.iloc[0]
       leg = OptionLeg(short["Strike"], "CALL", "SELL", short["DTE"], short["price"], short["delta"], short["gamma"], short["theta"], short["vega"], short["IV"])
       
       max_profit = (leg.strike - S) + leg.price
       max_loss = S - leg.price
       breakeven = max_loss
       # POP = probability stock finishes above the breakeven at expiry, derived from the
       # same BSM risk-neutral distribution used for the short call (not a flat assumption).
       T = leg.dte / 365.25
       pop = OptionsPricingEngine.price_option(S, breakeven, T, rfr, leg.iv, True)["prob_itm"]
       
       rr = max_profit / max_loss
       ev, rec = cls._calc_ev_and_score(max_profit, max_loss, pop, rr)
       
       return StrategyMetrics("Covered Call", leg.price, 0, max_profit, max_loss, [breakeven], pop*100, rr, ev, max_loss, [leg], rec)

   @classmethod
   def build_cash_secured_put(cls, chain: pd.DataFrame, S: float) -> Optional[StrategyMetrics]:
       puts = chain[chain["Type"] == "PUT"].sort_values("Strike")
       shorts = puts[(puts["delta"] > -0.35) & (puts["delta"] < -0.25)]
       if shorts.empty: shorts = puts[puts["Strike"] < S].tail(1)
       if shorts.empty: return None
       
       short = shorts.iloc[-1]
       leg = OptionLeg(short["Strike"], "PUT", "SELL", short["DTE"], short["price"], short["delta"], short["gamma"], short["theta"], short["vega"], short["IV"])
       
       max_profit = leg.price
       max_loss = leg.strike - leg.price
       breakeven = max_loss
       pop = 1.0 - short["prob_itm"]
       
       rr = max_profit / max_loss
       ev, rec = cls._calc_ev_and_score(max_profit, max_loss, pop, rr)
       
       return StrategyMetrics("Cash Secured Put", max_profit, 0, max_profit, max_loss, [breakeven], pop*100, rr, ev, max_loss, [leg], rec)

   @classmethod
   def evaluate_all(cls, chain: pd.DataFrame, S: float, rfr: float = 0.065) -> List[StrategyMetrics]:
       strats = [
           cls.build_bull_put_spread(chain, S),
           cls.build_bear_call_spread(chain, S),
           cls.build_iron_condor(chain, S),
           cls.build_covered_call(chain, S, rfr),
           cls.build_cash_secured_put(chain, S)
       ]
       valid = [s for s in strats if s is not None]
       return sorted(valid, key=lambda x: x.recommendation_score, reverse=True)


# ==============================================================================
# 8. INSTITUTIONAL BACKTESTING ENGINE
# ==============================================================================
class WalkForwardBacktester:
   """Executes vectorized strategy backtesting with rigorous performance metrics."""
   
   @staticmethod
   def run_trend_backtest(df: pd.DataFrame, initial_capital: float = 100_000) -> BacktestStats:
       """Backtests a Mechanical Stage 2 Momentum Crossover Strategy."""
       if len(df) < 252:
           return BacktestStats(0,0,0,0,0,0,0,0,0,0, pd.Series(), [], pd.DataFrame())
           
       c = df['Close']
       ma150 = c.rolling(150).mean()
       ma50 = c.rolling(50).mean()
       
       # Entry: 50 crosses above 150 AND price > 50
       entry_signals = (ma50 > ma150) & (ma50.shift(1) <= ma150.shift(1)) & (c > ma50)
       # Exit: Price closes below 150 MA
       exit_signals = (c < ma150) & (c.shift(1) >= ma150.shift(1))
       
       trades = []
       equity_vals = []
       current_cap = initial_capital  # realized capital as of the last closed trade
       in_trade = False
       entry_idx = 0
       entry_price = 0.0
       
       # Iterative log builder to strictly avoid look-ahead bias and capture dates
       for i in range(150, len(df)):
           date = df.index[i]
           price = c.iloc[i]
           
           if not in_trade and entry_signals.iloc[i]:
               in_trade = True
               entry_idx = i
               entry_price = price
           elif in_trade and exit_signals.iloc[i]:
               in_trade = False
               ret = (price - entry_price) / entry_price
               current_cap = current_cap * (1 + ret)
               days_held = (date - df.index[entry_idx]).days
               
               trades.append(TradeRecord(
                   entry_date=df.index[entry_idx],
                   exit_date=date,
                   entry_price=entry_price,
                   exit_price=price,
                   return_pct=ret,
                   days_held=days_held
               ))
           
           # Mark-to-market: while a position is open, reflect its unrealized P&L in the
           # equity curve rather than only updating capital at realized exits. Otherwise the
           # curve (and any Sharpe/Sortino/drawdown derived from it) is flat during every open
           # trade and only jumps on exit days, badly understating true volatility and risk.
           if in_trade:
               unrealized_ret = (price - entry_price) / entry_price
               equity_vals.append(current_cap * (1 + unrealized_ret))
           else:
               equity_vals.append(current_cap)
           
       # Prepend flat capital for the warm-up window (indices 0..149, before any signal is evaluated)
       padding = [initial_capital] * 150
       full_equity = padding + equity_vals
       equity_series = pd.Series(full_equity, index=df.index)
       
       if not trades:
           return BacktestStats(0,0,0,0,0,0,0,0,0,0, equity_series, [], pd.DataFrame())
           
       # Metrics Calculations
       returns = [t.return_pct for t in trades]
       wins = [r for r in returns if r > 0]
       losses = [r for r in returns if r <= 0]
       
       win_rate = (len(wins) / len(trades)) * 100
       avg_win = np.mean(wins) * 100 if wins else 0
       avg_loss = abs(np.mean(losses)) * 100 if losses else 0
       pf = sum(wins) / abs(sum(losses)) if sum(losses) != 0 else float('inf')
       expectancy = (win_rate/100 * avg_win) - ((1 - win_rate/100) * avg_loss)
       
       final_equity = equity_series.iloc[-1]
       years = (df.index[-1] - df.index[0]).days / 365.25
       cagr = ((final_equity / initial_capital) ** (1/years) - 1) * 100 if final_equity > 0 else -100.0
       
       running_max = equity_series.cummax()
       drawdown = (equity_series - running_max) / running_max
       max_dd = abs(drawdown.min()) * 100
       
       daily_returns = equity_series.pct_change().dropna()
       sharpe = (daily_returns.mean() / daily_returns.std()) * np.sqrt(252) if daily_returns.std() != 0 else 0
       downside_std = daily_returns[daily_returns < 0].std()
       sortino = (daily_returns.mean() / downside_std) * np.sqrt(252) if downside_std != 0 else 0
       
       # Monthly Returns Matrix
       df_eq = pd.DataFrame({'Returns': daily_returns})
       monthly = df_eq.resample('ME').apply(lambda x: (x + 1).prod() - 1)
       monthly['Year'] = monthly.index.year
       monthly['Month'] = monthly.index.strftime('%b')
       monthly_pivot = monthly.pivot(index='Year', columns='Month', values='Returns').fillna(0) * 100
       month_order = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
       monthly_pivot = monthly_pivot[[m for m in month_order if m in monthly_pivot.columns]]
       
       return BacktestStats(
           len(trades), win_rate, cagr, max_dd, sharpe, sortino, 
           pf, expectancy, avg_win, avg_loss, equity_series, trades, monthly_pivot
       )

# ==============================================================================
# 9. MASTER SCANNER PIPELINE ORCHESTRATOR
# ==============================================================================
def process_symbol_pipeline(symbol: str, bench_df: pd.DataFrame, rfr: float = 0.065) -> Optional[dict]:
   """Master quantitative orchestrator merging Tech, Stage, and Options metrics."""
   try:
       end = datetime.datetime.now()
       start = end - datetime.timedelta(days=365*3) # 3 years for robust metrics
       
       df = MarketDataGateway.fetch_historical_data(symbol, start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d"))
       if df.empty or len(df) < 200: return None
       
       df = TechnicalEngine.apply_technicals(df)
       
       # Core Analytics
       stage_data = WeinsteinAnalyzer.evaluate_stage(df)
       rs_score, rs_mom = RelativeStrengthEngine.calculate_rs(df, bench_df)
       
       curr_price = df['Close'].iloc[-1]
       hv = df['HV_20'].iloc[-1]
       atr = df['ATR'].iloc[-1]
       rvol = df['RVOL'].iloc[-1]
       adx = df['ADX'].iloc[-1]
       
       # Liquidity Filter (Min 5Cr Turnover)
       if df['Volume'].iloc[-1] * curr_price < 50_000_000:
           return None
           
       # Weighted Institutional Alpha Score Generation
       # Weights: Stage(25%), Trend/ADX(20%), RS(15%), Mom/RSI(15%), Liq/RVOL(15%), Vol(10%)
       stage_w = stage_data['Quality_Score'] * 0.25
       trend_w = min(100.0, max(0.0, adx * 2)) * 0.20
       rs_w = rs_score * 0.15
       mom_w = min(100.0, max(0.0, df['RSI'].iloc[-1] * 1.5)) * 0.15
       liq_w = min(100.0, rvol * 50) * 0.15
       vol_w = max(0.0, 100.0 - abs(hv - 0.25) * 100) * 0.10 # Prefers moderate HV (~25%)
       
       alpha_score = stage_w + trend_w + rs_w + mom_w + liq_w + vol_w
       
       if alpha_score >= 85: grade = "ELITE"
       elif alpha_score >= 70: grade = "EXCELLENT"
       elif alpha_score >= 55: grade = "GOOD"
       elif alpha_score >= 40: grade = "AVERAGE"
       else: grade = "REJECT"
       
       # Options Matrix & Strategy Selection
       chain = OptionsPricingEngine.generate_theoretical_chain(curr_price, 30, rfr, hv)
       strategies = StrategyBuilder.evaluate_all(chain, curr_price, rfr)
       
       best_strat = strategies[0] if strategies else None
       
       return {
           "Symbol": symbol,
           "Spot": curr_price,
           "Stage": stage_data['Stage'],
           "Alpha_Score": alpha_score,
           "Grade": grade,
           "RS_Score": rs_score,
           "ADX": adx,
           "HV": hv * 100,
           "ATR": atr,
           "RVOL": rvol,
           "Support": stage_data['Support'],
           "Resistance": stage_data['Resistance'],
           "Best_Strategy": best_strat.name if best_strat else "None",
           "Opt_Credit": best_strat.net_credit if best_strat else 0,
           "Opt_POP": best_strat.pop if best_strat else 0,
           "Opt_MaxLoss": best_strat.max_loss if best_strat else 0,
           "Opt_RR": best_strat.risk_reward if best_strat else 0,
           "Opt_EV": best_strat.ev if best_strat else 0,
           "Opt_Rec_Score": best_strat.recommendation_score if best_strat else 0,
           "Raw_DF": df,
           "Strategies": strategies
       }
   except Exception as e:
       logger.error(f"Error processing {symbol}: {e}")
       return None

# ==============================================================================
# 10. INSTITUTIONAL DASHBOARD UI RENDERING
# ==============================================================================
def render_payoff_chart(strategy: StrategyMetrics, spot: float) -> go.Figure:
   """Renders professional standard options payoff diagram."""
   lower = spot * 0.75
   upper = spot * 1.25
   x = np.linspace(lower, upper, 500)
   
   y = np.zeros_like(x)
   for leg in strategy.legs:
       multiplier = 1 if leg.side == "BUY" else -1
       if leg.type_ == "CALL":
           payoff = np.maximum(0, x - leg.strike) - leg.price
       else:
           payoff = np.maximum(0, leg.strike - x) - leg.price
       y += multiplier * payoff
       
   fig = go.Figure()
   fig.add_trace(go.Scatter(x=x, y=y, fill='tozeroy', name='Payoff', line_color='#0ECB81' if y.mean() > 0 else '#F6465D'))
   fig.add_vline(x=spot, line_dash="dash", line_color="#848E9C", annotation_text="Current Spot")
   for be in strategy.breakevens:
       fig.add_vline(x=be, line_dash="dot", line_color="#F0B90B", annotation_text="BE")
       
   fig.update_layout(template="plotly_dark", title=f"Risk Profile: {strategy.name}", margin=dict(l=10,r=10,t=40,b=10), height=350)
   return fig

def main_app():
   # Application Header
   strl.markdown(
       """
       <div style="border-bottom:1px solid #23282E; padding-bottom:10px; margin-bottom:20px; display:flex; justify-content:space-between; align-items:center;">
           <div>
               <h1 style="margin:0; color:#E0E3EB;">OpenOptions Institutional</h1>
               <p style="margin:0; color:#848E9C; font-size:14px;">Quantitative EOD Scanning, Options Structuring & Walk-Forward Validation Platform</p>
           </div>
           <div><span class="badge badge-elite">PROD V2.0</span></div>
       </div>
       """, unsafe_allow_html=True
   )

   # Sidebar Controls
   with strl.sidebar:
       strl.markdown("### Matrix Configuration")
       scan_btn = strl.button("RUN EOD SCAN MATRIX", type="primary", use_container_width=True)
       
       strl.markdown("---")
       min_alpha = strl.slider("Minimum Alpha Score", 40, 95, 60)
       req_stage = strl.multiselect("Allowed Weinstein Stages", [1, 2, 3, 4], default=[2])
       rfr = strl.slider("India 10Y Yield (RFR %)", 5.0, 9.0, 6.75, 0.1) / 100.0
       
       strl.markdown("---")
       strl.info("💡 **Methodology**: Options pricing engine utilizes real EOD underlying prices and 20-day Realized Historical Volatility applied through the BSM model. No simulated placeholder data is used.")

   # State Init
   if "scan_results" not in strl.session_state:
       strl.session_state.scan_results = []
   
   # Global Benchmark Fetch
   end = datetime.datetime.now()
   start = end - datetime.timedelta(days=365*3)
   bench_df = MarketDataGateway.fetch_historical_data("NIFTY50", start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d"))
   if bench_df.empty:
       strl.sidebar.warning("⚠️ NIFTY50 benchmark data unavailable. Relative Strength scores will read 0 for this session.")

   # Scanner Execution
   if scan_btn:
       universe = MarketDataGateway.fetch_universe()
       results = []
       
       prog = strl.progress(0)
       stat_txt = strl.empty()
       
       with ThreadPoolExecutor(max_workers=10) as executor:
           futures = {executor.submit(process_symbol_pipeline, sym, bench_df, rfr): sym for sym in universe}
           for i, fut in enumerate(as_completed(futures)):
               sym = futures[fut]
               stat_txt.markdown(f"🔬 Compiling Quant Vectors: **{sym}**")
               prog.progress((i + 1) / len(universe))
               res = fut.result()
               if res: results.append(res)
               
       prog.empty()
       stat_txt.empty()
       strl.session_state.scan_results = results

   raw_results = strl.session_state.scan_results
   if not raw_results:
       strl.warning("System Idle. Initialize EOD Scan Matrix via sidebar to begin.")
       return

   df_res = pd.DataFrame(raw_results)
   # Apply user filters
   filtered_df = df_res[(df_res["Alpha_Score"] >= min_alpha) & (df_res["Stage"].isin(req_stage))]

   # Tabs Generation
   t_dash, t_scan, t_deep, t_back = strl.tabs(["📊 Market Dashboard", "⚡ Opportunity Scanner", "🔍 Deep Dive Strategy", "🕰️ Backtest Engine"])

   # --- TAB 1: DASHBOARD ---
   with t_dash:
       c1, c2, c3, c4 = strl.columns(4)
       c1.markdown(f"<div class='kpi-card'><div class='kpi-title'>Total Universe Scanned</div><div class='kpi-value'>{len(df_res)}</div></div>", unsafe_allow_html=True)
       c2.markdown(f"<div class='kpi-card'><div class='kpi-title'>Qualified Targets</div><div class='kpi-value'>{len(filtered_df)}</div></div>", unsafe_allow_html=True)
       
       avg_score = df_res['Alpha_Score'].mean()
       c3.markdown(f"<div class='kpi-card'><div class='kpi-title'>Market Average Alpha</div><div class='kpi-value'>{avg_score:.1f}</div></div>", unsafe_allow_html=True)
       
       top_sym = filtered_df.sort_values('Alpha_Score', ascending=False).iloc[0]['Symbol'] if not filtered_df.empty else "N/A"
       c4.markdown(f"<div class='kpi-card'><div class='kpi-title'>Top Alpha Target</div><div class='kpi-value kpi-positive'>{top_sym}</div></div>", unsafe_allow_html=True)

       strl.markdown("<br>", unsafe_allow_html=True)
       col_c1, col_c2 = strl.columns(2)
       with col_c1:
           stage_counts = df_res['Stage'].value_counts().reset_index()
           stage_counts.columns = ['Stage', 'Count']
           fig_pie = px.pie(stage_counts, values='Count', names='Stage', title="Weinstein Market Breadth Distribution", hole=0.4, template="plotly_dark", color_discrete_sequence=['#F6465D', '#F0B90B', '#2196F3', '#0ECB81'])
           strl.plotly_chart(fig_pie, use_container_width=True)
       with col_c2:
           fig_scat = px.scatter(df_res, x='Alpha_Score', y='RS_Score', color='Grade', hover_name='Symbol', title="Alpha vs Relative Strength Scatter Matrix", template="plotly_dark")
           strl.plotly_chart(fig_scat, use_container_width=True)

   # --- TAB 2: SCANNER ---
   with t_scan:
       if filtered_df.empty:
           strl.warning("No assets met the strict filtering parameters.")
       else:
           display_cols = ['Symbol', 'Spot', 'Grade', 'Stage', 'Alpha_Score', 'RS_Score', 'ADX', 'HV', 'Best_Strategy', 'Opt_POP']
           d_df = filtered_df[display_cols].copy().sort_values('Alpha_Score', ascending=False)
           
           # Formatting for display
           for c in ['Spot', 'Alpha_Score', 'RS_Score', 'ADX', 'HV']:
               d_df[c] = d_df[c].round(2)
           d_df['Opt_POP'] = d_df['Opt_POP'].round(1).astype(str) + "%"
           
           strl.dataframe(d_df, use_container_width=True, hide_index=True)
           
           csv = d_df.to_csv(index=False).encode('utf-8')
           strl.download_button("Export Scan Matrix (CSV)", data=csv, file_name=f"openoptions_scan_{datetime.date.today()}.csv", mime="text/csv")

   # --- TAB 3: DEEP DIVE ---
   with t_deep:
       if not filtered_df.empty:
           tgt = strl.selectbox("Select Target Asset for Institutional Diagnosis:", filtered_df.sort_values('Alpha_Score', ascending=False)['Symbol'].tolist())
           row = filtered_df[filtered_df['Symbol'] == tgt].iloc[0]
           raw_df = row['Raw_DF']
           
           col_chart, col_stats = strl.columns([2, 1])
           with col_chart:
               fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.03, row_heights=[0.7, 0.3])
               fig.add_trace(go.Candlestick(x=raw_df.index, open=raw_df['Open'], high=raw_df['High'], low=raw_df['Low'], close=raw_df['Close'], name='Price'), row=1, col=1)
               fig.add_trace(go.Scatter(x=raw_df.index, y=raw_df['SMA_50'], line=dict(color='#2196F3', width=1.5), name='50 SMA'), row=1, col=1)
               fig.add_trace(go.Scatter(x=raw_df.index, y=raw_df['SMA_150'], line=dict(color='#F0B90B', width=2), name='150 SMA (30W)'), row=1, col=1)
               fig.add_trace(go.Bar(x=raw_df.index, y=raw_df['Volume'], marker_color='#848E9C', name='Volume'), row=2, col=1)
               fig.update_layout(template="plotly_dark", title=f"{tgt} Market Microstructure", xaxis_rangeslider_visible=False, height=550, margin=dict(l=10,r=10,t=40,b=10))
               strl.plotly_chart(fig, use_container_width=True)
               
           with col_stats:
               grade_badge_map = {
                   "ELITE": "badge-elite", "EXCELLENT": "badge-excellent",
                   "GOOD": "badge-good", "AVERAGE": "badge-average", "REJECT": "badge-reject",
               }
               badge_cls = grade_badge_map.get(row['Grade'], "badge-average")
               strl.markdown(f"### {tgt} Profile Overview")
               strl.markdown(f"- **Alpha Grade**: <span class='badge {badge_cls}'>{row['Grade']}</span>", unsafe_allow_html=True)
               strl.markdown(f"- **Weinstein Stage**: `{row['Stage']}`")
               strl.markdown(f"- **Relative Strength Score**: `{row['RS_Score']:.1f}`")
               strl.markdown(f"- **ADX Trend Intensity**: `{row['ADX']:.1f}`")
               strl.markdown(f"- **Historical Volatility**: `{row['HV']:.1f}%`")
               strl.markdown(f"- **Implied Floor (Support)**: `₹{row['Support']:.2f}`")
               
               strl.markdown("---")
               strl.markdown("### Options Strategy Ranking")
               for strat in row['Strategies'][:3]:
                   strl.markdown(f"**{strat.name}** - Score: `{strat.recommendation_score:.1f}`")
                   strl.markdown(f"<span style='font-size:12px;color:#848E9C;'>POP: {strat.pop:.1f}% | EV: ₹{strat.ev:.2f} | Max Loss: ₹{strat.max_loss:.2f}</span>", unsafe_allow_html=True)
                   strl.markdown("<br>", unsafe_allow_html=True)

           # Detail section for top strategy
           top_strat = row['Strategies'][0] if row['Strategies'] else None
           if top_strat:
               strl.markdown("---")
               strl.markdown(f"### Optimal Strategy Execution: {top_strat.name}")
               
               s_c1, s_c2 = strl.columns([1, 2])
               with s_c1:
                   strl.info(f"**Leg Details:**")
                   for leg in top_strat.legs:
                       strl.markdown(f"- **{leg.side}** {leg.strike} {leg.type_} @ ₹{leg.price:.2f} (Δ: {leg.delta:.2f})")
                   strl.markdown(f"\n- **Net Credit/Debit:** `₹{top_strat.net_credit:.2f}` / `₹{top_strat.net_debit:.2f}`")
                   strl.markdown(f"- **Max Profit:** `₹{top_strat.max_profit:.2f}`")
                   strl.markdown(f"- **Max Risk:** `₹{top_strat.max_loss:.2f}`")
                   strl.markdown(f"- **Expected Value:** `₹{top_strat.ev:.2f}`")
               with s_c2:
                   fig_p = render_payoff_chart(top_strat, row['Spot'])
                   strl.plotly_chart(fig_p, use_container_width=True)

   # --- TAB 4: BACKTESTER ---
   with t_back:
       strl.markdown("### Walk-Forward EOD Strategy Validation")
       strl.markdown("Evaluates Mechanical Stage 2 Momentum Breakout historical performance strictly avoiding look-ahead bias.")
       
       if not df_res.empty:
           bt_tgt = strl.selectbox("Select Asset for Backtest Engine:", df_res['Symbol'].tolist(), key="bt_tgt")
           bt_row = df_res[df_res['Symbol'] == bt_tgt].iloc[0]
           
           with strl.spinner("Executing Walk-Forward Matrix..."):
               stats = WalkForwardBacktester.run_trend_backtest(bt_row['Raw_DF'])
               
           b1, b2, b3, b4, b5 = strl.columns(5)
           b1.metric("Total Trades", stats.total_trades)
           b2.metric("Win Rate", f"{stats.win_rate:.1f}%")
           b3.metric("CAGR", f"{stats.cagr:.2f}%")
           b4.metric("Max Drawdown", f"-{stats.max_drawdown:.2f}%")
           b5.metric("Sharpe Ratio", f"{stats.sharpe_ratio:.2f}")
           
           eq_c, log_c = strl.columns([2, 1])
           with eq_c:
               fig_eq = go.Figure()
               fig_eq.add_trace(go.Scatter(x=stats.equity_curve.index, y=stats.equity_curve.values, fill='tozeroy', line_color='#2196F3', name='Equity'))
               fig_eq.update_layout(template="plotly_dark", title=f"Equity Curve Simulation: {bt_tgt}", height=350, margin=dict(l=10,r=10,t=40,b=10))
               strl.plotly_chart(fig_eq, use_container_width=True)
               
               strl.markdown("#### Monthly Returns Heatmap (%)")
               if not stats.monthly_returns.empty:
                   fig_hm = px.imshow(stats.monthly_returns, text_auto=".1f", aspect="auto", color_continuous_scale="RdYlGn", template="plotly_dark")
                   fig_hm.update_layout(height=250, margin=dict(l=10,r=10,t=10,b=10))
                   strl.plotly_chart(fig_hm, use_container_width=True)
               
           with log_c:
               strl.markdown("#### Institutional Trade Log")
               if stats.trade_log:
                   log_df = pd.DataFrame([vars(t) for t in stats.trade_log])
                   log_df['entry_date'] = log_df['entry_date'].dt.strftime('%Y-%m-%d')
                   log_df['exit_date'] = log_df['exit_date'].dt.strftime('%Y-%m-%d')
                   log_df['entry_price'] = log_df['entry_price'].round(2)
                   log_df['exit_price'] = log_df['exit_price'].round(2)
                   log_df['return_pct'] = (log_df['return_pct'] * 100).round(2).astype(str) + "%"
                   
                   strl.dataframe(log_df[['entry_date', 'return_pct', 'days_held']], use_container_width=True, hide_index=True)
                   
                   csv_log = log_df.to_csv(index=False).encode('utf-8')
                   strl.download_button("Export Full Trade Log", data=csv_log, file_name=f"{bt_tgt}_backtest_log.csv", mime="text/csv")
               else:
                   strl.info("No trades executed for this asset within parameters.")
       else:
           strl.warning("Run the EOD Scan Matrix via the sidebar to populate the backtest universe.")

if __name__ == "__main__":
   try:
       main_app()
   except Exception as e:
       logger.error(f"Application crash: {e}")
       strl.error("Critical Engine Failure. Please review internal logs.")
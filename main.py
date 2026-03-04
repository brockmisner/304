#!/usr/bin/env python3
"""
PolyBot v2 — Polymarket 5-Min BTC Up/Down Quant Trading Bot
=============================================================

Key innovation: Uses Polymarket's own Chainlink RTDS feed as primary oracle,
eliminating the $20-60 basis error from using Binance/Coinbase prices.

Architecture:
  - chainlink_rtds.py  → Primary oracle (exact resolution feed)
  - oracle_engine.py   → Edge decision logic (cone, Z-gate, persistence)
  - main.py            → Bot orchestration, survival engine, execution

Price hierarchy:
  1. Chainlink RTDS (wss://ws-live-data.polymarket.com)  — PRIMARY (ground truth)
  2. Binance Futures (wss://fstream.binance.com)          — Lead indicator + sigma
  3. Coinbase WS (wss://ws-feed.exchange.coinbase.com)    — Flow confirmation
  4. Chainlink on-chain poll (Polygon)                     — emergency only

Edge pipeline (100 Hz):
  cone_p_and_z → edge calculation → Z gate → persistence → Kelly sizing → IOC/FOK
"""

import asyncio
import logging
import json
import time
import math
import os
import csv
from datetime import datetime, timezone, timedelta
from dataclasses import dataclass
from collections import deque
from typing import Optional, Dict, Any
from concurrent.futures import ThreadPoolExecutor
import sys
import threading
import random

import requests
import websockets
import numpy as np
from zoneinfo import ZoneInfo
from dotenv import load_dotenv

from py_clob_client.order_builder.constants import BUY, SELL
from py_clob_client.client import ClobClient
from py_clob_client.clob_types import (
    OrderArgs, OrderType, ApiCreds,
    PartialCreateOrderOptions,
    BalanceAllowanceParams, AssetType,
)
from py_clob_client.constants import POLYGON

# Local modules
from oracle_engine import (
    LagAdaptiveZ, PersistState, decide_edge, ms_now,
    fee_per_share, maker_fee, taker_fee, set_market_fee_rate, get_fee_rate_bps, cone_p_and_z,
    update_sigma_history, Z_TRAJ, reset_sniper_lock,
    confirm_sniper_fire, reset_window_locks,
    BASIS, CB_LEAD,
)
from chainlink_rtds import (
    RTDS, chainlink_rtds_task, STRIKE_CAPTURE,
)
from oracle_predictor import RTDSPredictor
from oracle_gamma import OracleGammaEngine, clamp
from vacuum_detector import VacuumDetector, VacuumConfig
from synthetic_exit import SyntheticExitEngine, SyntheticExitConfig
from spine import DecisionSpine, Features, Decision
from execution_fsm import ExecutionFSM, ExecFSMConfig
from edge_attribution import EdgeAttribution, AttributionConfig, TradeRecord
from regime import RegimeClassifier, JumpDetector
from micro_predictor import MicroPredictor
from probability_smoother import ProbSmoother
from tail_risk import TailRiskGuard
from order_flow import FlowTracker, GoldskyAnalytics
from participation import ParticipationVelocity, PVConfig
from bipower_jump import BipowerJumpFilter, BipowerConfig
from momentum import MomentumEngine, MomentumConfig
from fill_prob import FillProbModel, ExpiryScaler
from sprt import SPRTValidator
from calibration import load_calibration_overrides, get_bucket_adjustment, bucket_key, t_bucket, spread_bucket, lag_bucket, sigma_bucket
from vwap_overlay import VWAPTracker
from execution_safety import validate_execution_edge, book_health_score
from micro_decay import micro_edge_buffer
from endgame_manager import EndgameManager, EndgameConfig
from exit_manager import ExitManager, ExitConfig
from position_monitor import PositionMonitor, PositionMonitorConfig, edge_now_for_position
from leakage_model import LeakageModel
from pnl_tracker import PnLTracker
from position import Position, Portfolio, Side
from inventory_layer import InventoryDecisionLayer, InventoryLayerConfig, DecisionType
from telemetry import TelemetryEmitter, TelemetryConfig
from adaptive_executor import L2Tracker, AdaptiveExecutor, MicroSnapshot, ExecutionResult
from unwind_controller import UnwindControllerV2, UnwindConfig
from gamma_engine import GammaEngine


# ════════════════════════════════════════════════════════════════════════════
# INITIALIZATION
# ════════════════════════════════════════════════════════════════════════════

WINDOW_OPEN_MS:     int = 0
FIRST_REAL_BOOK_MS: int = 0

load_dotenv()
os.makedirs("logs", exist_ok=True)

# ── Logging ─────────────────────────────────────────────────────────────────
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
fh = logging.FileHandler("logs/bot.log", encoding="utf-8")
fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
logger.addHandler(fh)
sh = logging.StreamHandler(sys.stdout)
sh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
logger.addHandler(sh)


# ════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ════════════════════════════════════════════════════════════════════════════

# Entry window guard (seconds remaining)
WINDOW_LO = 20.0
WINDOW_HI = 240.0

CANDLE_API_URL      = "https://polymarket.com/api/chainlink-candles"
CRYPTO_PRICE_URL    = "https://polymarket.com/api/crypto/crypto-price"
POLYMARKET_TIMEZONE = ZoneInfo("America/New_York")
SIMULATION_MODE     = os.getenv("SIM_MODE", "true").lower() == "true"

MAX_SPEND_PER_ORDER_USD    = float(os.getenv("MAX_SPEND_PER_ORDER_USD", os.getenv("MAX_SPEND_USD", "999999.0")))
WINDOW_SPEND_CAP_USD       = float(os.getenv("WINDOW_SPEND_CAP_USD", "999999.0"))
POLY_BOOK_MAX_AGE_MS       = int(os.getenv("POLY_BOOK_MAX_AGE_MS", "15000"))
POLY_BOOK_RESEED_AHEAD_MS  = int(os.getenv("POLY_BOOK_RESEED_AHEAD_MS", "4000"))

# EV attribution + online calibration knobs
EXEC_LEAKAGE_WARN = float(os.getenv("EXEC_LEAKAGE_WARN", "0.30"))
CAL_EDGE_BASE_SHIFT = float(os.getenv("CAL_EDGE_BASE_SHIFT", "0.0"))
CAL_MIN_P_BASE_SHIFT = float(os.getenv("CAL_MIN_P_BASE_SHIFT", "0.0"))
CAL_MAX_PAY_BASE_SHIFT = float(os.getenv("CAL_MAX_PAY_BASE_SHIFT", "0.0"))
CAL_DOWN_EDGE_BONUS = float(os.getenv("CAL_DOWN_EDGE_BONUS", "0.003"))
CAL_DOWN_MIN_P_BONUS = float(os.getenv("CAL_DOWN_MIN_P_BONUS", "0.008"))
CALIBRATION_LOG_FILE = os.getenv("CALIBRATION_LOG_FILE", "logs/ev_calibration.csv")
IMBALANCE_DECAY_K = float(os.getenv("IMBALANCE_DECAY_K", "0.90"))
CALIBRATION_OUTPUT_FILE = os.getenv("CALIBRATION_OUTPUT_FILE", "config/calibration_output.json")
_CAL_OVERRIDES: dict = load_calibration_overrides(CALIBRATION_OUTPUT_FILE)
MASTER_CALIBRATION_FILE = os.getenv("MASTER_CALIBRATION_FILE", "config/master_calibration.json")
CALIBRATION_MAP: dict = {}
try:
    with open(MASTER_CALIBRATION_FILE, "r") as f:
        CALIBRATION_MAP = json.load(f)
        logger.info(f"Loaded {len(CALIBRATION_MAP)} master calibration buckets.")
except Exception as e:
    logger.warning(f"Could not load master calibration map: {e}")

# Oracle staleness thresholds
RTDS_FRESH_MS        = 45_000   
COINBASE_STALE_MS    = 5_000    
BTC_FEED_MAX_AGE_MS  = 3_000    

# Vol regime gates 
SIGMA_MIN_TRADE = 0.0005   
SIGMA_MAX_TRADE = 0.0060   

EXIT_ALPHA_BASE = float(os.getenv("EXIT_ALPHA_BASE", "0.55"))
EXIT_MIN_BUF    = float(os.getenv("EXIT_MIN_BUF", "0.01"))    
EXIT_HARD_FLOOR_T = float(os.getenv("EXIT_HARD_FLOOR_T", "15"))  

# ── Session PnL & Circuit Breaker ──────────────────────────────────────────
SESSION_PNL:              float = 0.0
CONSEC_LOSSES:            int   = 0
LAST_WINDOW_PNL:          float = 0.0
SESSION_LOSS_LIMIT:       float = float(os.getenv("SESSION_LOSS_LIMIT", "-50.0"))
MAX_CONSEC_LOSSES:        int   = int(os.getenv("MAX_CONSEC_LOSSES", "4"))
CIRCUIT_BREAKER_ACTIVE:   bool  = False
CIRCUIT_BREAKER_UNTIL:    float = 0.0
CIRCUIT_BREAKER_PAUSE_S:  int   = int(os.getenv("CIRCUIT_BREAKER_PAUSE_S", "1800"))

LOSS_STREAK_KELLY_PENALTY: float = 1.0   
LOSS_STREAK_TRADES_LEFT:   int   = 0     

RISK_A_BASE = float(os.getenv("RISK_A_BASE", "0.45"))
RISK_B_BASE = float(os.getenv("RISK_B_BASE", "0.60"))
RISK_A_MIN  = float(os.getenv("RISK_A_MIN",  "0.15"))
RISK_A_MAX  = float(os.getenv("RISK_A_MAX",  "0.55"))
RISK_B_MIN  = float(os.getenv("RISK_B_MIN",  "0.20"))
RISK_B_MAX  = float(os.getenv("RISK_B_MAX",  "0.80"))

EQUITY_PEAK: float = 0.0
EQUITY_LAST: float = 0.0
DRAWDOWN:    float = 0.0
DD_START = float(os.getenv("DD_START", "0.03"))   
DD_MAX   = float(os.getenv("DD_MAX",   "0.12"))   
DD_FLOOR = float(os.getenv("DD_FLOOR", "0.35"))   

ROLL_SHARPE_N  = int(os.getenv("ROLL_SHARPE_N", "20"))
SHARPE_SOFT    = float(os.getenv("SHARPE_SOFT", "-0.15"))
SHARPE_HARD    = float(os.getenv("SHARPE_HARD", "-0.40"))
SHARPE_MULT_MIN = float(os.getenv("SHARPE_MULT_MIN", "0.25"))
SHARPE_MULT_MAX = float(os.getenv("SHARPE_MULT_MAX", "1.25"))

WINDOW_RETURNS: deque  = deque(maxlen=200)
WIN_REALIZED_START     = None
ROLL_SHARPE: float     = 0.0
SHARPE_MULT: float     = 1.0
SHARPE_PAUSED: bool    = False

DAY_LOSS_LIMIT = float(os.getenv("DAY_LOSS_LIMIT", "-150.0"))
DAY_DD_MAX     = float(os.getenv("DAY_DD_MAX", "0.10"))
DAY_PAUSE_SEC  = int(os.getenv("DAY_PAUSE_SEC", "86400"))
DAY_KILL_ACTIVE:    bool  = False
DAY_KILL_UNTIL_MS:  int   = 0
DAY_KEY:            str   = None
DAY_EQUITY_START:   float = 0.0
DAY_EQUITY_PEAK:    float = 0.0


def record_pnl(proceeds: float, cost: float) -> None:
    global SESSION_PNL, CONSEC_LOSSES, LAST_WINDOW_PNL
    global CIRCUIT_BREAKER_ACTIVE, CIRCUIT_BREAKER_UNTIL
    global LOSS_STREAK_KELLY_PENALTY, LOSS_STREAK_TRADES_LEFT

    pnl = proceeds - cost
    SESSION_PNL += pnl
    LAST_WINDOW_PNL = pnl

    if pnl < -0.01:
        CONSEC_LOSSES += 1
    elif pnl > 0.01:
        CONSEC_LOSSES = 0
        if LOSS_STREAK_TRADES_LEFT > 0:
            LOSS_STREAK_TRADES_LEFT -= 1
            if LOSS_STREAK_TRADES_LEFT == 0:
                LOSS_STREAK_KELLY_PENALTY = 1.0
                logger.info("LOSS_STREAK penalty expired — Kelly restored to 1.0×")

    logger.info(
        f"PNL: trade={pnl:+.2f} session={SESSION_PNL:+.2f} streak={CONSEC_LOSSES} "
        f"kelly_pen={LOSS_STREAK_KELLY_PENALTY:.2f}({LOSS_STREAK_TRADES_LEFT} left)"
    )

    if CONSEC_LOSSES >= 3 and LOSS_STREAK_TRADES_LEFT == 0:
        LOSS_STREAK_KELLY_PENALTY = 0.5
        LOSS_STREAK_TRADES_LEFT = 5
        logger.warning(f"LOSS_STREAK: {CONSEC_LOSSES} consecutive losses — Kelly halved for next 5 trades")
        CONSEC_LOSSES = 0  # reset so circuit breaker doesn't fire on same tick

    if SESSION_PNL < SESSION_LOSS_LIMIT or CONSEC_LOSSES >= MAX_CONSEC_LOSSES:
        CIRCUIT_BREAKER_ACTIVE = True
        CIRCUIT_BREAKER_UNTIL  = ms_now() + CIRCUIT_BREAKER_PAUSE_S * 1000
        logger.critical(f"CIRCUIT BREAKER: PnL={SESSION_PNL:.2f} consec={CONSEC_LOSSES} pausing {CIRCUIT_BREAKER_PAUSE_S}s")


EMERGENCY_EXIT_MODE: bool = False
EMERGENCY_EXIT_UNTIL_MS: int = 0

def enter_emergency_exit(ttl_ms: int = 30_000) -> None:
    global EMERGENCY_EXIT_MODE, EMERGENCY_EXIT_UNTIL_MS
    EMERGENCY_EXIT_MODE = True
    EMERGENCY_EXIT_UNTIL_MS = ms_now() + ttl_ms
    logger.warning(f"EMERGENCY_EXIT_MODE: activated for {ttl_ms}ms — entries blocked")

def check_emergency_exit() -> bool:
    global EMERGENCY_EXIT_MODE
    if EMERGENCY_EXIT_MODE and ms_now() >= EMERGENCY_EXIT_UNTIL_MS:
        EMERGENCY_EXIT_MODE = False
        logger.info("EMERGENCY_EXIT_MODE: expired, resuming normal operation")
    return EMERGENCY_EXIT_MODE

def get_available_usdc_balance() -> float:
    try:
        if client is None:
            return 0.0
        resp = client.get_balance_allowance(params=BalanceAllowanceParams(asset_type=AssetType.COLLATERAL))
        balance   = float(resp.get("balance",   0) or 0) / 1e6
        allowance = float(resp.get("allowance", 0) or 0) / 1e6
        logger.info(f"BALANCE_CHECK: balance=${balance:.2f} allowance=${allowance:.2f}")
        if balance > 0 and allowance == 0:
            return balance
        return max(0.0, min(balance, allowance))
    except Exception as e:
        logger.warning(f"Balance fetch failed: {e}")
        return 0.0

def get_exchange_conditional_balance(token_id: str) -> float:
    try:
        if client is None: return 0.0
        resp = client.get_balance_allowance(params=BalanceAllowanceParams(asset_type=AssetType.CONDITIONAL, token_id=str(token_id)))
        return float(resp.get("balance", 0) or 0.0) / 1e6
    except Exception as e:
        return 0.0

def get_reserved_conditional(token_id: str) -> float:
    try:
        if client is None: return 0.0
        orders = client.get_orders()
        reserved = 0.0
        for o in (orders or []):
            if (o.get("asset_id") == token_id or o.get("token_id") == token_id) and str(o.get("side", "")).upper() == "SELL":
                sz = float(o.get("original_size", 0) or o.get("size", 0) or 0)
                matched = float(o.get("size_matched", 0) or 0)
                reserved += max(sz - matched, 0.0)
        return reserved
    except Exception:
        return 0.0

def compute_exit_urgency(T_sec: float, T_crit: float = 60.0) -> float:
    return max(0.0, min(1.0, (T_crit - T_sec) / T_crit))

def exit_ttl_ms(urgency: float) -> int:
    return int(600 - 450 * urgency)

def book_is_sane(bid: float, ask: float) -> bool:
    return (bid > 0.02 and ask < 0.98 and 0.0 < (ask - bid) < 0.20)

def floor3(x: float) -> float:
    return math.floor(float(x) * 1000.0) / 1000.0

EXIT_BAL_EPS = 0.001

def portfolio_liquidation_value(up_bid: float, dn_bid: float) -> float:
    v_up = float(POS_UP.inventory) * max(0.0, float(up_bid) - fee_per_share(float(up_bid)))
    v_dn = float(POS_DOWN.inventory) * max(0.0, float(dn_bid) - fee_per_share(float(dn_bid)))
    return float(v_up + v_dn)

def portfolio_gross_shares() -> float:
    return float(abs(POS_UP.inventory) + abs(POS_DOWN.inventory))

def portfolio_net_shares() -> float:
    return float(POS_UP.inventory - POS_DOWN.inventory)

def net_sell_after_fee(bid: float) -> float:
    return max(0.0, float(bid) - fee_per_share(float(bid)))

_FLIP_BREACH_TS: dict = {"UP": 0, "DOWN": 0}
_FLIP_P_THRESHOLD = 0.48
_FLIP_PERSIST_MS  = 200

def _mono_ms() -> int:
    return int(time.monotonic() * 1000)

def early_sell_profit_gate(sec_remaining: float, bid: float, entry_price: float, p_cone: float = 0.5, side: str = "UP", T_entry: float = 0.0):
    net_bid = net_sell_after_fee(float(bid))
    entry = max(0.01, float(entry_price))
    p_side = p_cone if side == "UP" else (1.0 - p_cone)
    edge = max(0.0, p_side - entry)
    T = float(sec_remaining)
    T_e = float(T_entry) if T_entry and T_entry > 0 else 230.0
    alpha_time = EXIT_ALPHA_BASE * max(0.0, min(1.0, T / T_e))
    exit_target = max(entry + EXIT_MIN_BUF, entry + alpha_time * edge)

    if T <= EXIT_HARD_FLOOR_T and net_bid > entry + EXIT_MIN_BUF:
        # Preserve gamma convexity: if model says position is winning (p_side > 0.55),
        # holding to settlement beats selling at the bid.  Only force-exit when:
        # 1) Thesis is losing/neutral (p_side < 0.55) — take the profit before it flips
        # 2) Bid exceeds model price — market is offering more than EV, sell immediately
        if p_side < 0.55 or net_bid >= p_side:
            return True, net_bid, exit_target
        # Winning thesis with T <= 15s: let settlement capture the full payout

    _now_mono = _mono_ms()
    if p_side < _FLIP_P_THRESHOLD and net_bid > entry + EXIT_MIN_BUF:
        if _FLIP_BREACH_TS[side] == 0:
            _FLIP_BREACH_TS[side] = _now_mono
        elif _now_mono - _FLIP_BREACH_TS[side] >= _FLIP_PERSIST_MS:
            _FLIP_BREACH_TS[side] = 0
            return True, net_bid, exit_target
    else:
        _FLIP_BREACH_TS[side] = 0

    return (net_bid >= exit_target), net_bid, exit_target


def log_risk_state(collateral, liq, risk_budget, gross_before, net_before, new_spend, gross_after, capped_size, limit_price, side):
    logger.info(
        "RISK_STATE | "
        f"collat=${collateral:.2f} liq=${liq:.2f} budget=${risk_budget:.2f} | "
        f"gross_before={gross_before:.2f} net_before={net_before:.2f} | "
        f"new_spend=${new_spend:.2f} gross_after=${gross_after:.2f} | "
        f"size={capped_size}@{limit_price:.2f} side={side}"
    )

def settle_window():
    up_qty = float(POS_UP.inventory)
    dn_qty = float(POS_DOWN.inventory)

    if up_qty <= 0 and dn_qty <= 0:
        return 0.0

    strike = float(STATE.open_price) if np.isfinite(STATE.open_price) else None
    if strike is None:
        up_cost = up_qty * float(POS_UP.avg_entry_price) if up_qty > 0 else 0.0
        dn_cost = dn_qty * float(POS_DOWN.avg_entry_price) if dn_qty > 0 else 0.0
        total_cost = up_cost + dn_cost
        if total_cost > 0: record_pnl(0.0, total_cost)
        return -total_cost

    close_price = None
    try:
        _prev_start_unix = get_window_start_unix(offset=-1)
        _prev_start = datetime.fromtimestamp(_prev_start_unix, tz=POLYMARKET_TIMEZONE)
        _prev_end = _prev_start + timedelta(minutes=5)
        _settle_data = fetch_crypto_price(_prev_start, _prev_end)
        if _settle_data and _settle_data.get("completed", False) and "closePrice" in _settle_data:
            close_price = float(_settle_data["closePrice"])
            if "openPrice" in _settle_data and STATE.strike_type != "OFFICIAL":
                strike = float(_settle_data["openPrice"])
    except Exception:
        pass

    if close_price is None:
        if RTDS.price and RTDS.age_ms() < 30_000: close_price = float(RTDS.price)
    if close_price is None:
        if STATE.btc_ts_ms > 0 and not np.isnan(STATE.btc_price) and STATE.btc_price > 0: close_price = float(STATE.btc_price)

    if close_price is None or close_price <= 0:
        up_cost = up_qty * float(POS_UP.avg_entry_price) if up_qty > 0 else 0.0
        dn_cost = dn_qty * float(POS_DOWN.avg_entry_price) if dn_qty > 0 else 0.0
        total_cost = up_cost + dn_cost
        if total_cost > 0: record_pnl(0.0, total_cost)
        return -total_cost

    up_wins = close_price >= strike
    up_entry_cost = up_qty * float(POS_UP.avg_entry_price) if up_qty > 0 else 0.0
    dn_entry_cost = dn_qty * float(POS_DOWN.avg_entry_price) if dn_qty > 0 else 0.0

    if up_wins:
        up_proceeds, dn_proceeds = up_qty * 1.0, 0.0
    else:
        up_proceeds, dn_proceeds = 0.0, dn_qty * 1.0

    total_proceeds = up_proceeds + dn_proceeds
    total_cost = up_entry_cost + dn_entry_cost
    settlement_pnl = total_proceeds - total_cost

    if total_cost > 0 or total_proceeds > 0:
        record_pnl(total_proceeds, total_cost)

    if total_cost > 0:
        for _sprt_side, _sprt_won in [("UP", up_wins), ("DOWN", not up_wins)]:
            _sp_model = ENTRY_P_CONE.get(_sprt_side)
            _sp_market = ENTRY_P_MARKET.get(_sprt_side)
            if _sp_model is not None and _sp_market is not None:
                SPRT.record(p_model=max(0.0, min(1.0, float(_sp_model))), p_market=max(0.0, min(1.0, float(_sp_market))), outcome=_sprt_won)

    return settlement_pnl

def regime_risk_multipliers():
    label = getattr(REGIME, "label", "NORMAL")
    flip = float(getattr(REGIME, "flip_rate", 0.0) or 0.0)
    intensity = float(getattr(REGIME.vol_detector, "intensity", 0.0) or 0.0) if hasattr(REGIME, "vol_detector") else 0.0
    a_mult, b_mult = 1.0, 1.0
    why = [label]

    if flip >= 0.10: a_mult *= 0.65; b_mult *= 0.70; why.append(f"flip>=0.10({flip:.2f})")
    elif flip >= 0.06: a_mult *= 0.80; b_mult *= 0.85; why.append(f"flip>=0.06({flip:.2f})")
    elif flip <= 0.02: a_mult *= 1.10; b_mult *= 1.05; why.append(f"flip<=0.02({flip:.2f})")

    if label in ("HIGH_VOL", "VOL_EVENT"): a_mult *= 0.75; b_mult *= 0.80; why.append("vol_regime")
    elif label == "TRANSITION": a_mult *= 0.85; b_mult *= 0.90; why.append("transition")
    elif label == "CALM": a_mult *= 1.10; b_mult *= 1.05; why.append("calm")

    if intensity >= 1.0: a_mult *= 0.85; b_mult *= 0.90; why.append(f"intensity>=1.0({intensity:.2f})")
    return a_mult, b_mult, "|".join(why)

def drawdown_risk_multiplier(equity: float) -> float:
    global EQUITY_PEAK, EQUITY_LAST, DRAWDOWN
    EQUITY_LAST = float(equity)
    if EQUITY_PEAK <= 0: EQUITY_PEAK = float(equity)
    if equity > EQUITY_PEAK: EQUITY_PEAK = float(equity)
    dd = max(0.0, (EQUITY_PEAK - equity) / EQUITY_PEAK) if EQUITY_PEAK > 0 else 0.0
    DRAWDOWN = dd
    if dd <= DD_START: return 1.0
    if dd >= DD_MAX: return float(DD_FLOOR)
    t = (dd - DD_START) / max(1e-9, (DD_MAX - DD_START))
    return float(1.0 - t * (1.0 - DD_FLOOR))

def _compute_roll_sharpe(rets) -> float:
    if len(rets) < 5: return 0.0
    m = sum(rets) / len(rets)
    var = sum((x - m) ** 2 for x in rets) / max(1, (len(rets) - 1))
    sd = math.sqrt(var)
    if sd < 1e-15: return 0.0
    return m / sd

def _sharpe_to_mult(sh: float) -> float:
    if sh >= 0.25: return SHARPE_MULT_MAX
    if sh >= 0.0: return 1.0 + (sh / 0.25) * (SHARPE_MULT_MAX - 1.0)
    if sh >= SHARPE_SOFT: return 0.60 + ((sh - SHARPE_SOFT) / max(1e-9, (0.0 - SHARPE_SOFT))) * (1.0 - 0.60)
    if sh <= SHARPE_HARD: return SHARPE_MULT_MIN
    return SHARPE_MULT_MIN + ((sh - SHARPE_HARD) / max(1e-9, (SHARPE_SOFT - SHARPE_HARD))) * (0.60 - SHARPE_MULT_MIN)

def _day_key_now(): return datetime.now(POLYMARKET_TIMEZONE).strftime("%Y-%m-%d")

def update_day_kill_switch(equity: float):
    global DAY_KEY, DAY_EQUITY_START, DAY_EQUITY_PEAK, DAY_KILL_ACTIVE, DAY_KILL_UNTIL_MS
    key = _day_key_now()
    if DAY_KEY != key:
        DAY_KEY = key
        DAY_EQUITY_START = float(equity)
        DAY_EQUITY_PEAK  = float(equity)
        DAY_KILL_ACTIVE = False
        DAY_KILL_UNTIL_MS = 0
    if equity > DAY_EQUITY_PEAK: DAY_EQUITY_PEAK = float(equity)
    day_pnl = equity - DAY_EQUITY_START
    day_dd = max(0.0, (DAY_EQUITY_PEAK - equity) / DAY_EQUITY_PEAK) if DAY_EQUITY_PEAK > 0 else 0.0
    if (day_pnl <= DAY_LOSS_LIMIT) or (day_dd >= DAY_DD_MAX):
        if not DAY_KILL_ACTIVE:
            DAY_KILL_ACTIVE = True
            DAY_KILL_UNTIL_MS = ms_now() + DAY_PAUSE_SEC * 1000
    return day_pnl, day_dd


# ════════════════════════════════════════════════════════════════════════════
# STATE & DATA MODELS
# ════════════════════════════════════════════════════════════════════════════

@dataclass
class BookSnapshot:
    token_id:    str
    best_bid:    float = 0.0
    best_ask:    float = 1.0
    spread:      float = 1.0
    imbalance:   float = 0.5
    bid_size:    float = 0.0
    ask_size:    float = 0.0
    source:      str   = "unknown"
    last_update: float = 0.0

class BookCache:
    def __init__(self):
        self._books: dict = {}
        self._lock  = threading.Lock()
    def update(self, token_id: str, snap: BookSnapshot) -> None:
        with self._lock: self._books[token_id] = snap
    def get(self, token_id: str) -> Optional[BookSnapshot]:
        with self._lock: return self._books.get(token_id)
    def delete(self, token_id: str) -> None:
        with self._lock: self._books.pop(token_id, None)
    def is_fresh(self, token_id: str, max_age_ms: float = 1500) -> bool:
        snap = self.get(token_id)
        if not snap: return False
        return (ms_now() - snap.last_update) < max_age_ms

BOOK_CACHE = BookCache()

class MarketState:
    btc_price:     float = np.nan
    btc_ts_ms:     int   = 0
    btc_ts_exch_ms: int  = 0      # Binance exchange timestamp (for sequencing/debug)
    cb_price:      float = np.nan    # Coinbase spot (secondary flow feed)
    cb_ts_ms:      int   = 0        # Coinbase local recv timestamp
    open_price:    float = np.nan
    sec_remaining: float = np.nan
    sigma_1m:      float = 0.0009
    sigma_slow:    float = 0.0003
    sigma_fast:    float = 0.0003
    sigma_w:       float = 0.5
    strike_type:   Optional[str] = None
    rtds_last_msg_ts:    float = 0.0
    poly_last_msg_ts:    float = 0.0
    trading_suspended:   bool  = False

STATE        = MarketState()
PERSIST      = PersistState()
LAG_ADAPTIVE = LagAdaptiveZ()
REGIME       = RegimeClassifier()
JUMP_DETECTOR = JumpDetector(dt_seconds=1.0)
TAIL_RISK    = TailRiskGuard()
FLOW         = FlowTracker()
ORACLE_LEAD  = RTDSPredictor()
ORACLE_GAMMA = OracleGammaEngine()
VACUUM_UP    = VacuumDetector(VacuumConfig())
VACUUM_DOWN  = VacuumDetector(VacuumConfig())
SYN_EXIT     = SyntheticExitEngine(SyntheticExitConfig())
PV_TRACKER   = ParticipationVelocity(PVConfig())
BIPOWER      = BipowerJumpFilter(BipowerConfig())
MOMENTUM     = MomentumEngine(MomentumConfig())
POS_MONITOR  = PositionMonitor(PositionMonitorConfig())
ADAPTIVE_EXEC: AdaptiveExecutor = None
MICRO         = MicroPredictor(window=40)
P_SMOOTH      = ProbSmoother(alpha=0.18)
UNWIND_CTRLS = {
    "UP": UnwindControllerV2(UnwindConfig()),
    "DOWN": UnwindControllerV2(UnwindConfig()),
}
GAMMA         = GammaEngine()
SPINE_UP      = DecisionSpine(gamma_engine=GAMMA, vacuum_detector=VACUUM_UP, synthetic_exit=SYN_EXIT)
SPINE_DN      = DecisionSpine(gamma_engine=GAMMA, vacuum_detector=VACUUM_DOWN, synthetic_exit=SYN_EXIT)
EXEC_FSM      = ExecutionFSM(ExecFSMConfig())
ATTR          = EdgeAttribution(AttributionConfig(log_dir="logs", min_tick_interval_ms=100, window=1000, report_every=1))
PNL_TRACKER  = PnLTracker()
FILL_PROB    = FillProbModel()
EXPIRY       = ExpiryScaler()
SPRT         = SPRTValidator()
VWAP         = VWAPTracker()
GOLDSKY      = GoldskyAnalytics()
L2_TRACKER   = L2Tracker()
LEAK_MODEL   = LeakageModel()
LATEST_DEBUG: dict = {}

class DirectionalCoverageController:
    def __init__(self, target_up=0.30, target_dn=0.20, window=40):
        self.window = window
        self.target_up = target_up
        self.target_dn = target_dn
        self.up_hist = deque(maxlen=window)
        self.dn_hist = deque(maxlen=window)
    def record_window(self, traded_up: bool, traded_dn: bool):
        self.up_hist.append(1 if traded_up else 0)
        self.dn_hist.append(1 if traded_dn else 0)
    def coverage_up(self): return sum(self.up_hist) / len(self.up_hist) if self.up_hist else 0.0
    def coverage_dn(self): return sum(self.dn_hist) / len(self.dn_hist) if self.dn_hist else 0.0
    def z_bias(self, side: str):
        if side == "UP": coverage, target = self.coverage_up(), self.target_up
        else: coverage, target = self.coverage_dn(), self.target_dn
        return max(-0.10, min(0.15, (coverage - target) * 0.20))

COVERAGE = DirectionalCoverageController(target_up=0.30, target_dn=0.20, window=40)
TRADED_UP_THIS_WINDOW: bool = False
TRADED_DN_THIS_WINDOW: bool = False
TRADES_THIS_WINDOW: int = 0
ENTRY_P_CONE: dict = {"UP": None, "DOWN": None}
ENTRY_P_MARKET: dict = {"UP": None, "DOWN": None}
ENTRY_T_SEC: dict = {"UP": None, "DOWN": None}
ENTRY_EDGE: dict = {"UP": 0.0, "DOWN": 0.0}
ENTRY_Z_EMA: dict = {"UP": 0.0, "DOWN": 0.0}
ENTRY_TS_MS: dict = {"UP": 0, "DOWN": 0}
ENTRY_MOM_REGIME: dict = {"UP": "", "DOWN": ""}  # MRSE: momentum regime at entry time
# ── EAE: Entry metadata for attribution ──
ENTRY_SIGNAL: dict     = {"UP": "", "DOWN": ""}       # signal_type at entry (mispricing, fast_brain, vacuum_sniper, ...)
ENTRY_EXEC_MODE: dict  = {"UP": "", "DOWN": ""}       # execution method at entry
ENTRY_SPREAD: dict     = {"UP": 0.0, "DOWN": 0.0}    # spread at entry
ENTRY_REGIME: dict     = {"UP": "", "DOWN": ""}       # regime at entry

# ── Position stacking: edge-weighted pyramiding ──
POSITION_STACK: dict       = {"UP": 0, "DOWN": 0}
STACK_LAST_Z: dict         = {"UP": 0.0, "DOWN": 0.0}
STACK_LAST_EDGE: dict      = {"UP": 0.0, "DOWN": 0.0}
STACK_EXPOSURE: dict       = {"UP": 0.0, "DOWN": 0.0}   # $ spent this window per side
MAX_WINDOW_EXPOSURE_FRAC   = 0.35                         # hard cap: 35% of wallet
LATE_SNIPER_SPENT: float   = 0.0                          # $ spent by late-window sniper this window
LATE_SNIPER_RISK_FRAC      = 0.04                         # 4% of wallet per window budget
GTC_EXIT_ATTEMPTS: dict = {}
GTC_EXIT_MAX: int = 8
SIS_LAST_ACTION_U: dict = {"UP": 0.0, "DOWN": 0.0}
SIS_LAST_ACTION_BID: dict = {"UP": 0.0, "DOWN": 0.0}
MAX_TRADES_PER_WINDOW: int = 3
WINDOW_BANKROLL: float = 0.0

MARKET_ID     = ""
UP_TOKEN_ID   = ""
DOWN_TOKEN_ID = ""
POLY_STATE = {}
WINDOW_CRYPTO_PRICE: Optional[dict] = None
LAST_BTC_MOVE_TS: int   = 0
LAST_BTC_PRICE:   float = np.nan
LAST_BTC_DIR:     int   = 0
_FLOW_EMA:        float = 0.0
QUOTE_FIRST_SEEN:     dict = {}
PRICE_UPDATE_TIMES:   dict = {}
MAX_PRICE_UPDATE_TRACK: int = 50
FLOW_REVERSAL_LAST_TS:    int = 0
FLOW_REVERSAL_COOLDOWN_MS: int = 300
BOOK_RECONNECT_FLAG:          bool = False
REST_SEED_INFLIGHT:           bool = False
LAST_REST_SEED_MS:            int  = 0
REST_SEED_COOLDOWN_MS:        int  = 5000
REST_SEED_EMPTY_COOLDOWN_MS:  int  = 30000
LAST_REST_SEED_HAD_QUOTES:    bool = False
LAST_STALE_BOOK_LOG_MS:       int  = 0
LAST_NON_WS_BOOK_LOG_MS:      int  = 0
LIQUIDITY_TIMEOUT_THIS_WINDOW: bool = False
_P_CONE_HISTORY: deque = deque(maxlen=20)

import hashlib
RECENT_FILLS: deque = deque(maxlen=2000)
PENDING_LOCKS: Dict[tuple, int] = {}

def order_fingerprint(token_id: str, side: str, price: float, size: float) -> str:
    payload = {"t": token_id, "s": side, "p": round(price, 2), "q": int(size)}
    return hashlib.sha1(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:12]

def lock_side(token_id: str, side: str, ttl_ms: int = 1200) -> None:
    PENDING_LOCKS[(token_id, side)] = ms_now() + ttl_ms

def is_locked(token_id: str, side: str) -> bool:
    return ms_now() < PENDING_LOCKS.get((token_id, side), 0)

def find_fill_match(token_id: str, price: float, now_ms: int, window_ms: int = 1200, price_tol: float = 0.02, side: str = None, expected_size: float = 0.0) -> Optional[dict]:
    cutoff = now_ms - window_ms
    for f in reversed(RECENT_FILLS):
        if f["ts_ms"] < cutoff: continue  # skip old fills but don't break (timestamps may be non-monotone)
        if f["token_id"] != token_id: continue
        if abs(f["price"] - price) > price_tol: continue
        if side and f.get("side") != side: continue
        if expected_size > 0:
            if abs(float(f.get("size", 0)) - expected_size) / max(1e-9, expected_size) > 0.25: continue
        return f
    return None

def flow_size_scale(flow: float) -> float:
    return max(0.25, min(1.0, 1.0 - abs(flow) * 0.8))

def get_master_calib_penalty(side: str, sec_remaining: float, spread: float,
                              lag_p50_ms: float, sigma_ratio: float) -> float:
    """Look up historical win rate from master calibration map and return edge penalty/bonus.
    Low win rate buckets get +0.025 penalty (raise edge bar).
    High win rate buckets get -0.010 subsidy (lower edge bar).
    Returns 0.0 if no data or insufficient fills."""
    if not CALIBRATION_MAP:
        return 0.0
    key = bucket_key(side, t_bucket(sec_remaining), spread_bucket(spread),
                     lag_bucket(lag_p50_ms), sigma_bucket(sigma_ratio))
    entry = CALIBRATION_MAP.get(key)
    if not entry or entry.get("fills", 0) < 10:
        return 0.0
    wr = entry.get("wr", 0.5)
    if wr < 0.45:
        return 0.025   # penalty: raise edge target
    elif wr > 0.65:
        return -0.010  # subsidy: lower edge target
    return 0.0

def state_calibration_adjustments(*, side: str, sec_remaining: float, spread: float, lag_p50_ms: float, sigma_ratio: float) -> dict:
    edge_shift = CAL_EDGE_BASE_SHIFT
    min_p_shift = CAL_MIN_P_BASE_SHIFT
    max_pay_shift = CAL_MAX_PAY_BASE_SHIFT

    if sec_remaining <= 60: edge_shift += 0.004
    elif sec_remaining >= 180: edge_shift -= 0.001

    if spread > 0.06: edge_shift += 0.004; max_pay_shift -= 0.010
    elif spread < 0.03: edge_shift -= 0.001; max_pay_shift += 0.005

    if lag_p50_ms > 900: edge_shift += 0.003; min_p_shift += 0.005
    elif lag_p50_ms < 450: edge_shift -= 0.001

    if sigma_ratio > 1.5: edge_shift += 0.002
    elif sigma_ratio < 0.8: min_p_shift += 0.004

    if side == "DOWN": edge_shift += CAL_DOWN_EDGE_BONUS; min_p_shift += CAL_DOWN_MIN_P_BONUS

    if _CAL_OVERRIDES:
        cal_adj = get_bucket_adjustment(_CAL_OVERRIDES, side, sec_remaining, spread, lag_p50_ms, sigma_ratio)
        edge_shift += cal_adj["edge_boost"]
        min_p_shift += cal_adj["min_p_shift"]
        max_pay_shift += cal_adj["max_pay_shift"]

    # Master calibration: EMA-blended historical win rate penalty/bonus
    _mc_penalty = get_master_calib_penalty(side, sec_remaining, spread, lag_p50_ms, sigma_ratio)
    edge_shift += _mc_penalty

    return {"edge_boost": round(edge_shift, 5), "min_p_shift": round(min_p_shift, 5), "max_pay_shift": round(max_pay_shift, 5)}

_RECENT_EDGES: deque = deque(maxlen=200)

def quality_score(edge: float, spread: float, p_fill: float, lag_p50_ms: float) -> float:
    _RECENT_EDGES.append(edge)
    e = sum(1 for x in _RECENT_EDGES if x <= edge) / len(_RECENT_EDGES) if len(_RECENT_EDGES) > 20 else max(0.0, min(1.0, edge / 0.08))
    sp = max(0.0, min(1.0, 1.0 - spread / 0.08))
    pf = max(0.0, min(1.0, p_fill))
    lag = max(0.0, min(1.0, 1.0 - lag_p50_ms / 1500.0))
    return 0.40 * e + 0.20 * sp + 0.25 * pf + 0.15 * lag

def depth_decayed_imbalance(bids: list, asks: list, mid: float, *, k: float = 0.90, tick_size: float = 0.01) -> float:
    if not bids and not asks: return 0.0
    def _w_sum(levels: list) -> float:
        s = 0.0
        for px, sz in levels:
            try: p, q = float(px), max(0.0, float(sz))
            except Exception: continue
            s += q * math.exp(-k * (abs(p - mid) / max(1e-9, tick_size)))
        return s
    wb, wa = _w_sum(bids), _w_sum(asks)
    tot = wb + wa
    return max(-1.0, min(1.0, (wb - wa) / tot)) if tot > 1e-9 else 0.0

def log_calibration_sample(*, side: str, t_bucket: str, spread: float, lag_ms: float, sigma_ratio: float, edge: float, p_token: float, ask: float, reason: str) -> None:
    try:
        _new = not os.path.exists(CALIBRATION_LOG_FILE)
        with open(CALIBRATION_LOG_FILE, "a", newline="") as f:
            w = csv.writer(f)
            if _new: w.writerow(["ts_ms", "side", "t_bucket", "spread", "lag_ms", "sigma_ratio", "edge", "p_token", "ask", "reason"])
            w.writerow([ms_now(), side, t_bucket, f"{spread:.5f}", f"{lag_ms:.1f}", f"{sigma_ratio:.3f}", f"{edge:.5f}", f"{p_token:.5f}", f"{ask:.4f}", reason])
    except Exception as e:
        logger.debug(f"CALIB_LOG_SKIP: {e}")

EXEC_LOCKED: bool = False
EXEC_LOCK_MS: int = 0
STATE_LOCK = asyncio.Lock()

def exec_lock(ttl_ms: int = 1500):
    global EXEC_LOCKED, EXEC_LOCK_MS
    EXEC_LOCKED = True
    EXEC_LOCK_MS = ms_now() + ttl_ms

def exec_unlock():
    global EXEC_LOCKED
    EXEC_LOCKED = False

def exec_lock_expired() -> bool:
    return ms_now() >= EXEC_LOCK_MS

PENDING_FLIP: dict = {"active": False, "side": None, "token_id": None, "limit": None, "size": 0.0, "expires_ms": 0}
PENDING_FLIP_INTENT: dict = {"active": False, "buy_token_id": None, "buy_side": None, "buy_limit": None, "buy_size": 0.0, "expires_ms": 0}
LAST_FIRE_SNAPSHOT: dict = {}

POS_UP   = Position("UP", lot_method="FIFO")
POS_DOWN = Position("DOWN", lot_method="FIFO")
PORTFOLIO = Portfolio(POS_UP, POS_DOWN)
IADL = InventoryDecisionLayer(InventoryLayerConfig(
    reversal_z=2.2, reversal_conf=0.88, reversal_cooldown_sec=30, late_t_sec=75, late_reversal_z=3.0, late_reversal_conf=0.93,
))
TELEMETRY = TelemetryEmitter(TelemetryConfig(jsonl_path="logs/pnl_telemetry.jsonl"))

@dataclass
class PortfolioPos:
    up: float
    dn: float
    total: float
    dominant_side: Optional[str]
    dominant_token_id: Optional[str]
    avg_cost_up: float
    avg_cost_dn: float

def get_portfolio_pos() -> PortfolioPos:
    up, dn = float(POS_UP.inventory), float(POS_DOWN.inventory)
    total = up + dn
    dom_side = "UP" if up >= dn else "DOWN" if total > 0 else None
    dom_tid = UP_TOKEN_ID if dom_side == "UP" else (DOWN_TOKEN_ID if dom_side == "DOWN" else None)
    try: acu = float(POS_UP.avg_entry_incl_fee)
    except Exception: acu = 0.5
    try: acd = float(POS_DOWN.avg_entry_incl_fee)
    except Exception: acd = 0.5
    return PortfolioPos(up=up, dn=dn, total=total, dominant_side=dom_side, dominant_token_id=dom_tid, avg_cost_up=acu, avg_cost_dn=acd)

class DualSigmaEstimator:
    def __init__(self, slow_window_s: float = 90.0, fast_window_s: float = 8.0):
        self.slow_window_s = slow_window_s
        self.fast_window_s = fast_window_s
        self.log_prices: deque = deque(maxlen=2000)
        self.timestamps: deque = deque(maxlen=2000)
    def add_price(self, price: float, ts_ms: int):
        if price > 0:
            self.log_prices.append(math.log(price))
            self.timestamps.append(ts_ms)
    def _rv(self, window_s: float) -> float:
        if len(self.log_prices) < 5 or len(self.timestamps) < 5: return 0.0
        cutoff = self.timestamps[-1] - int(window_s * 1000)
        arr = np.array(self.log_prices)
        ts_arr = np.array(self.timestamps)
        mask = ts_arr >= cutoff
        lps = arr[mask]
        ts_win = ts_arr[mask]
        if len(lps) < 3: return 0.0
        returns = np.diff(lps)
        if len(returns) < 2: return 0.0
        # Normalize by actual time span to handle uneven sample spacing
        t_span_min = (ts_win[-1] - ts_win[0]) / 60000.0
        if t_span_min < 0.05: return 0.0  # < 3s of data
        return float(np.sum(returns ** 2)) / t_span_min
    def compute_sigma(self):
        if len(self.log_prices) < 5: return 0.0003, 0.0003, 0.0003, 0.5
        rv_slow, rv_fast = self._rv(self.slow_window_s), self._rv(self.fast_window_s)
        sigma_slow = math.sqrt(max(0.0, rv_slow))  # _rv already returns per-minute RV
        sigma_fast = math.sqrt(max(0.0, rv_fast))
        denom = sigma_fast + sigma_slow
        w = sigma_fast / denom if denom > 1e-10 else 0.5
        sigma_eff = max(0.00008, min(0.01, sigma_slow + w * (sigma_fast - sigma_slow)))
        return float(sigma_eff), float(sigma_slow), float(sigma_fast), float(w)

DUAL_SIGMA = DualSigmaEstimator(slow_window_s=90.0, fast_window_s=8.0)
SIGMA_HISTORY: deque = deque(maxlen=300)

MIN_FIRE_GAP_MS_IMPULSE = 700
MIN_FIRE_GAP_MS_DRIFT   = 1500
LAST_FIRE_TS: dict      = {}
ORDER_COOLDOWN: dict    = {}
EXIT_COOLDOWN: dict     = {}
LAST_ENTRY_MS: dict     = {"UP": 0, "DOWN": 0}
ENTRY_COOLDOWN_MS: int  = 900
EXEC_ATTEMPTED: set     = set()
EXEC_ATTEMPTED_MAX      = 200
IN_FLIGHT_QTY: dict     = {"UP": 0.0, "DOWN": 0.0}
IN_FLIGHT_TS: dict      = {"UP": 0, "DOWN": 0}
_IN_FLIGHT_TTL_MS       = 5000

def _release_in_flight(side: str, qty: float):
    IN_FLIGHT_QTY[side] = max(0.0, IN_FLIGHT_QTY[side] - qty)

def _check_in_flight_ttl():
    now = ms_now()
    for s in ("UP", "DOWN"):
        if IN_FLIGHT_QTY[s] > 0 and now - IN_FLIGHT_TS.get(s, 0) > _IN_FLIGHT_TTL_MS:
            IN_FLIGHT_QTY[s] = 0.0

def fire_allowed(token_id: str, order_side: str, mode: str) -> bool:
    now = ms_now()
    key = (token_id, order_side)
    # Fast/aggressive modes use the low-latency impulse gap, not the 1500ms drift gap
    if mode in ("impulse", "fast_brain", "vacuum_cross", "stale_quote_snipe", "vacuum_sniper"):
        gap = MIN_FIRE_GAP_MS_IMPULSE
    else:
        gap = MIN_FIRE_GAP_MS_DRIFT
    if now - LAST_FIRE_TS.get(key, 0) < gap: return False
    LAST_FIRE_TS[key] = now
    return True

_LAST_SIGMA_TS:           float = 0.0
_SIGMA_UPDATE_INTERVAL_S: float = 1.0

def _update_sigma(price: float, ts_ms: int) -> None:
    global _LAST_SIGMA_TS
    DUAL_SIGMA.add_price(price, ts_ms)
    now_s = ts_ms / 1000.0
    if now_s - _LAST_SIGMA_TS < _SIGMA_UPDATE_INTERVAL_S: return
    _LAST_SIGMA_TS = now_s
    sigma_eff, sigma_slow, sigma_fast, w = DUAL_SIGMA.compute_sigma()
    SIGMA_HISTORY.append(sigma_eff)
    dyn_floor = float(np.percentile(list(SIGMA_HISTORY), 20)) if len(SIGMA_HISTORY) >= 30 else 0.00015
    _flip_rate = float(getattr(REGIME, "flip_rate", 0.0) or 0.0)
    if _flip_rate > 0.08: dyn_floor *= 1.5
    elif _flip_rate > 0.05: dyn_floor *= 1.25
    sigma_eff = max(sigma_eff, dyn_floor)
    STATE.sigma_1m, STATE.sigma_slow, STATE.sigma_fast, STATE.sigma_w = sigma_eff, sigma_slow, sigma_fast, w
    update_sigma_history(sigma_eff)
    LATEST_DEBUG["sigma_floor"] = dyn_floor

HOST           = "https://clob.polymarket.com"
PRIVATE_KEY    = os.getenv("CLOB_PRIVATE_KEY") or os.getenv("PK")
API_KEY        = os.getenv("CLOB_API_KEY")      or os.getenv("POLY_API_KEY")
API_SECRET     = os.getenv("CLOB_SECRET")       or os.getenv("POLY_SECRET")
API_PASSPHRASE = (os.getenv("CLOB_PASSPHRASE") or os.getenv("CLOB_PASS_PHRASE") or os.getenv("POLY_PASSPHRASE"))
CLOB_FUNDER    = os.getenv("CLOB_FUNDER") or os.getenv("PROXY_FUNDER")

try:
    clob_creds = ApiCreds(api_key=API_KEY, api_secret=API_SECRET, api_passphrase=API_PASSPHRASE) if API_KEY else None
    client = ClobClient(host=HOST, key=PRIVATE_KEY, chain_id=137, signature_type=1, funder=CLOB_FUNDER, creds=clob_creds)
    try:
        refreshed = client.create_or_derive_api_creds()
        if refreshed: client.set_api_creds(refreshed); logger.info("CLOB API creds refreshed.")
    except Exception as e: logger.warning(f"CLOB creds refresh failed: {e}")
except Exception as e:
    logger.error(f"Failed to init ClobClient: {e}")
    client = None

thread_pool:     ThreadPoolExecutor = ThreadPoolExecutor(max_workers=32)
execution_queue: asyncio.Queue      = asyncio.Queue()

if client is not None:
    ADAPTIVE_EXEC = AdaptiveExecutor(client)
    def _toxic_maker_abort(side: str, token_id: str) -> bool:
        try:
            _label = str(getattr(REGIME, "label", "NORMAL") or "NORMAL")
            if _label in ("BURST", "FAST_TAIL", "PANIC", "ADVERSARIAL"): return True
            if float(getattr(REGIME, "flip_rate", 0.0) or 0.0) > 0.12: return True
            if side in ("UP", "DOWN") and LAG_ADAPTIVE.fast_tail_active(side): return True
            if LAST_BTC_MOVE_TS > 0 and (ms_now() - LAST_BTC_MOVE_TS) < 500:
                if side == "UP" and LAST_BTC_DIR == -1: return True
                if side == "DOWN" and LAST_BTC_DIR == 1: return True
        except Exception: return False
        return False
    ADAPTIVE_EXEC.set_toxic_abort_fn(_toxic_maker_abort)

    def _repost_snapshot(token_id: str) -> "Optional[MicroSnapshot]":
        """Build a fresh MicroSnapshot from BOOK_CACHE for the Maker Repost Engine."""
        try:
            snap = BOOK_CACHE.get(token_id)
            if snap is None or snap.best_bid <= 0 or snap.best_ask <= 0:
                return None
            ms = MicroSnapshot()
            ms.best_bid = float(snap.best_bid)
            ms.best_ask = float(snap.best_ask)
            ms.best_bid_sz = float(getattr(snap, "bid_size", 50.0))
            ms.best_ask_sz = float(getattr(snap, "ask_size", 50.0))
            ms.sigma = float(STATE.sigma_1m) if np.isfinite(STATE.sigma_1m) else 0.001
            ms.lag_p10_ms = 500.0
            try:
                ms.lag_p10_ms = float(LAG_ADAPTIVE.p10_ms("UP"))
            except Exception:
                pass
            ms.trade_vel = float(len(getattr(FLOW, "_fills", [])) / 30.0) if FLOW and hasattr(FLOW, "_fills") else 1.0
            # Flow bias (simplified — no side context needed for repost pricing)
            _mid = 0.5 * (ms.best_bid + ms.best_ask)
            ms.flow_bias = float(FLOW.imbalance(up_price=_mid, down_price=_mid)) if FLOW else 0.0
            ms.strike_price = float(STATE.open_price) if np.isfinite(STATE.open_price) else 0.5
            ms.current_btc_price = float(STATE.btc_price) if np.isfinite(STATE.btc_price) else 0.0
            # Imbalance from L2 if available
            _ps = POLY_STATE.get(token_id, {}) if token_id else {}
            _bids_l2 = list(_ps.get("bids_l2", [])) or [(ms.best_bid, ms.best_bid_sz)]
            _asks_l2 = list(_ps.get("asks_l2", [])) or [(ms.best_ask, ms.best_ask_sz)]
            ms.imbalance = float(depth_decayed_imbalance(_bids_l2, _asks_l2, _mid, k=IMBALANCE_DECAY_K))
            return ms
        except Exception as e:
            logger.debug(f"repost_snapshot failed: {e}")
            return None
    ADAPTIVE_EXEC.set_snapshot_fn(_repost_snapshot)
else: logger.warning("AdaptiveExecutor NOT initialized (no client)")

def ensure_logs() -> None:
    if not os.path.exists("logs/trades.csv"):
        with open("logs/trades.csv", "w", newline="") as f:
            csv.writer(f).writerow(["ts_ms", "side", "token_id", "limit_price", "size", "result", "order_id", "exec_ms", "retry_idx", "edge", "p_cone", "z", "sigma_1m", "oracle_source", "oracle_price", "execution_mode", "detail", "regime", "edge_target", "mode", "flow", "T_sec"])

def _prime_tick_size_cache(token_id: str) -> None:
    if client is None: return
    try: client.get_tick_size(token_id); return
    except Exception: pass
    try: client.get_order_book(token_id); return
    except Exception: pass
    try:
        client._ClobClient__tick_sizes[token_id] = "0.01"
        client._ClobClient__tick_size_timestamps[token_id] = time.monotonic()
    except Exception as e: logger.error(f"tick_size inject failed: {e}")

def best_executable_price(signal_side: str, up_snap: BookSnapshot, dn_snap: BookSnapshot, tick_buffer: float = 0.02, allow_implied: bool = False) -> tuple:
    ILLIQUID = 0.50
    own, opp = (up_snap, dn_snap) if signal_side == "UP" else (dn_snap, up_snap)
    own_tok, opp_tok = (UP_TOKEN_ID, DOWN_TOKEN_ID) if signal_side == "UP" else (DOWN_TOKEN_ID, UP_TOKEN_ID)

    if own.best_ask > 0 and own.best_ask < 1.0: direct = (round(min(0.99, own.best_ask + tick_buffer), 2), own_tok, "BUY", False, round(min(0.99, own.best_ask + tick_buffer), 2))
    else: direct = (float("inf"), own_tok, "BUY", False, 0.0)

    if not allow_implied: return direct
    if (opp.best_bid > 0.02 and opp.best_bid < 0.98):
        o_exec = round(max(0.01, opp.best_bid - tick_buffer), 2)
        implied = (round(1.0 - o_exec, 4), opp_tok, "SELL", True, o_exec)
    else: implied = (float("inf"), opp_tok, "SELL", True, 0.0)
    return direct if direct[0] <= implied[0] else implied

RATE_LIMIT_UNTIL_MS: int = 0
RATE_LIMIT_COOLDOWN_MS: int = 2000

def _check_rate_limit_response(resp, error_str: str = "") -> bool:
    global RATE_LIMIT_UNTIL_MS
    is_429 = False
    if isinstance(resp, dict): is_429 = resp.get("status", 0) == 429 or "429" in str(resp.get("errorMsg", ""))
    if "429" in error_str or "Too Many" in error_str: is_429 = True
    if is_429:
        RATE_LIMIT_UNTIL_MS = ms_now() + RATE_LIMIT_COOLDOWN_MS
        logger.error(f"RATE_LIMIT: 429 detected — suspending new orders until {RATE_LIMIT_COOLDOWN_MS}ms cooldown")
    return is_429

def is_rate_limited() -> bool:
    return ms_now() < RATE_LIMIT_UNTIL_MS

def _get_l2_top2(token_id: str):
    try:
        url = f"https://clob.polymarket.com/book?token_id={token_id}"
        r = requests.get(url, timeout=0.35)
        r.raise_for_status()
        data = r.json()
        bids = [(float(x["price"]), float(x.get("size", 0.0))) for x in (data.get("bids") or [])[:2]]
        asks = [(float(x["price"]), float(x.get("size", 0.0))) for x in (data.get("asks") or [])[:2]]
        return bids, asks, True
    except Exception:
        return [], [], False

try: _fok_cap_env = float(os.getenv("FOK_HARD_CAP", "0.95"))
except Exception: _fok_cap_env = 0.86
FOK_HARD_CAP   = min(0.95, max(0.50, _fok_cap_env))
FOK_HARD_FLOOR = 0.01

def dynamic_fok_buffer(spread: float = 0.10, regime_label: str = "NORMAL") -> float:
    base = max(0.01, min(spread, 0.02))
    if regime_label in ("HIGH_VOL", "ADVERSARIAL", "VOL_EVENT"): base = min(0.04, base * 2.0)
    return round(base, 2)

def _execute_fok_aggressive(token_id: str, order_side: str, target_size: float, fair_value: float = 0.50, max_slip: float = 0.06, signal_ask: float = 0.0, signal_bid: float = 0.0, is_exit: bool = False) -> Dict[str, Any]:
    global WINDOW_BANKROLL
    t0 = time.time()
    if client is None: return {"ok": False, "order_id": "", "exec_ms": 0, "used_limit": 0.0, "used_size": 0.0, "error": "No client", "state": "CONFIRMED_MISS"}
    order_side = order_side.upper()
    is_buy = (order_side == "BUY")

    if is_locked(token_id, order_side) and not is_exit:
        return {"ok": False, "order_id": "", "exec_ms": 0, "used_limit": 0.0, "used_size": 0.0, "error": "SKIP_LOCKED", "state": "SKIP_LOCKED"}

    cd_key = (token_id, order_side)
    snap = BOOK_CACHE.get(token_id)
    _used_signal_book = False

    if snap is None or (snap.best_bid == 0.0 and snap.best_ask == 1.0):
        if signal_ask > 0.01 and signal_ask < 0.96:
            bid, ask = float(signal_bid), float(signal_ask)
            _used_signal_book = True
        else: return {"ok": False, "order_id": "", "exec_ms": int((time.time()-t0)*1000), "used_limit": 0.0, "used_size": 0.0, "error": "NO_BOOK_DATA", "state": "CONFIRMED_MISS"}
    else: bid, ask = float(snap.best_bid), float(snap.best_ask)

    spread = max(0.0, ask - bid)
    _book_broken_buy = (is_buy and ask > 0.95 and spread > 0.90)
    _book_broken_sell = (not is_buy and bid < 0.05 and spread > 0.90)

    if (_book_broken_buy or _book_broken_sell) and not _used_signal_book:
        _sig_spread = signal_ask - signal_bid
        _sig_sane = (signal_ask > 0.01 and signal_ask < 0.96 and signal_bid >= 0.0 and _sig_spread < 0.90)
        if _sig_sane:
            bid, ask = float(signal_bid), float(signal_ask)
            spread = max(0.0, ask - bid)
            _used_signal_book = True
        elif is_exit:
            _sigma = max(0.0005, float(STATE.sigma_1m))
            _spread_est = max(0.0, float(signal_ask) - float(signal_bid))
            if _spread_est < 0.005 or _spread_est > 0.20: _spread_est = min(0.06, 2.0 * _sigma)
            _T = max(1.0, float(STATE.sec_remaining))
            _p_adv = min(0.95, max(0.10, 1.0 - (_T / 300.0)))
            _regime_mult = {"CALM": 0.6, "NORMAL": 1.0, "TRANSITION": 1.2, "HIGH_VOL": 1.5, "VOL_EVENT": 1.8}.get(REGIME.label, 1.0)
            _offset = (0.5 * _spread_est + 15.0 * _sigma + 0.03 * _p_adv) * _regime_mult
            _offset = max(0.01, min(0.10, _offset))
            if not is_buy: _gtc_limit = round(max(FOK_HARD_FLOOR, fair_value - _offset), 2)
            else: _gtc_limit = round(min(FOK_HARD_CAP, fair_value + _offset), 2)
            _gtc_size = round(float(max(0.0001, target_size)), 6)
            if _gtc_size * _gtc_limit < 1.0: _gtc_size = max(_gtc_size, float(math.ceil(1.0 / max(0.01, _gtc_limit))))
            
            _repost_key = (token_id, order_side)
            _repost_count = GTC_EXIT_ATTEMPTS.get(_repost_key, 0)
            if _repost_count >= GTC_EXIT_MAX:
                EXIT_COOLDOWN[_repost_key] = ms_now() + 2000
                return {"ok": False, "order_id": "", "exec_ms": int((time.time()-t0)*1000), "used_limit": 0.0, "used_size": 0.0, "error": "GTC_BUDGET_EXHAUSTED", "state": "CONFIRMED_MISS"}
            GTC_EXIT_ATTEMPTS[_repost_key] = _repost_count + 1
            try:
                _prime_tick_size_cache(token_id)
                _gtc_side_const = SELL if not is_buy else BUY
                _gtc_args = OrderArgs(price=_gtc_limit, size=_gtc_size, side=_gtc_side_const, token_id=token_id)
                _gtc_signed = client.create_order(_gtc_args, options=PartialCreateOrderOptions(tick_size="0.01", neg_risk=False))
                _gtc_resp = client.post_order(_gtc_signed, OrderType.GTC)
                _gtc_oid = _gtc_resp.get("orderID", "") if isinstance(_gtc_resp, dict) else ""
                if bool(_gtc_resp) and _gtc_resp.get("success", False) and _gtc_oid:
                    _exit_u = compute_exit_urgency(float(STATE.sec_remaining))
                    _ttl = exit_ttl_ms(_exit_u)
                    time.sleep(_ttl / 1000.0)
                    _gtc_info = client.get_order(_gtc_oid)
                    _gtc_matched = math.floor(min(float(_gtc_info.get("size_matched", 0) or 0) if _gtc_info else 0.0, _gtc_size) * 10000) / 10000.0
                    try: client.cancel(_gtc_oid)
                    except Exception: pass
                    if _gtc_matched > 0: return {"ok": True, "order_id": _gtc_oid, "exec_ms": int((time.time() - t0) * 1000), "used_limit": _gtc_limit, "used_size": _gtc_matched, "matched_size": _gtc_matched, "state": "FILL"}
                    else: return {"ok": False, "order_id": _gtc_oid, "exec_ms": int((time.time() - t0) * 1000), "used_limit": _gtc_limit, "used_size": 0.0, "error": "GTC_NO_FILL", "state": "CONFIRMED_MISS"}
                else: return {"ok": False, "order_id": "", "exec_ms": int((time.time()-t0)*1000), "used_limit": _gtc_limit, "used_size": 0.0, "error": "GTC_POST_FAIL", "state": "CONFIRMED_MISS"}
            except Exception as _gtc_exc: return {"ok": False, "order_id": "", "exec_ms": int((time.time()-t0)*1000), "used_limit": 0.0, "used_size": 0.0, "error": str(_gtc_exc), "state": "CONFIRMED_MISS"}
        else: return {"ok": False, "order_id": "", "exec_ms": int((time.time()-t0)*1000), "used_limit": 0.0, "used_size": 0.0, "error": f"BOOK_SANITY ask={ask:.2f}", "state": "CONFIRMED_MISS"}

    size = round(float(max(0.0001, target_size)), 6)
    CLOB_MIN_SHARES = 5.0
    if is_buy:
        _min_shares = max(CLOB_MIN_SHARES, float(math.ceil(1.0 / max(0.01, fair_value))))
        if size < _min_shares: size = _min_shares
    else:
        # FIX: Never block exits locally based on size. Let the API decide.
        # If it's a remnant balance close, Polymarket's matching engine will accept it.
        pass

    _dyn_buf = dynamic_fok_buffer(spread, REGIME.label)
    # FIX: Hard cap dynamic buffer to prevent sweeping thin books
    _dyn_buf = min(_dyn_buf, max(0.01, spread * 1.5)) 

    if is_buy:
        limit = ask + _dyn_buf
        
        # FIX: Volatility-Scaled Slippage Cap
        _regime_lbl = getattr(REGIME, 'label', 'NORMAL')
        _sigma_rt = float(STATE.sigma_1m) if hasattr(STATE, 'sigma_1m') else 0.001
        
        if _regime_lbl == "CALM":
            _hard_slip_cap = 0.015  # 1.5 cents max in calm markets
        elif _regime_lbl in ("HIGH_VOL", "VOL_EVENT", "ADVERSARIAL"):
            _hard_slip_cap = min(0.04, max(0.025, _sigma_rt * 20.0)) # Up to 4 cents if vol is screaming
        else:
            _hard_slip_cap = 0.02   # 2 cents normal
            
        _effective_slip = min(max_slip, _hard_slip_cap)
        fv_cap = fair_value + _effective_slip
        
        limit = min(limit, fv_cap, FOK_HARD_CAP)
        limit = round(min(0.99, max(0.01, limit)), 2)

        if limit < ask and not is_exit: return {"ok": False, "order_id": "", "exec_ms": int((time.time()-t0)*1000), "used_limit": limit, "used_size": size, "error": f"NON_MARKETABLE limit={limit:.2f}<ask={ask:.2f}", "state": "CONFIRMED_MISS"}
    else:
        limit = bid - _dyn_buf
        fv_floor = fair_value - max_slip
        limit = max(limit, fv_floor, FOK_HARD_FLOOR)
        limit = round(max(0.01, min(0.99, limit)), 2)

        if limit > bid and not is_exit: return {"ok": False, "order_id": "", "exec_ms": int((time.time()-t0)*1000), "used_limit": limit, "used_size": size, "error": f"NON_MARKETABLE limit={limit:.2f}>bid={bid:.2f}", "state": "CONFIRMED_MISS"}

    if is_buy and (size * limit < 1.0): size = max(size, float(math.ceil(1.0 / max(0.01, limit))))

    try:
        _est_notional = float(size) * float(limit)
        _avail = max(0.0, float(WINDOW_BANKROLL))
        _buffer = 2.0
        if is_buy and _avail <= 0.0:
            ORDER_COOLDOWN[cd_key] = ms_now() + 3000
            return {"ok": False, "order_id": "", "exec_ms": 0, "used_limit": limit, "used_size": float(size), "error": "WINDOW_BUDGET_EXHAUSTED", "state": "CONFIRMED_MISS"}
        if is_buy and _avail > 0 and _est_notional > (_avail - _buffer):
            ORDER_COOLDOWN[cd_key] = ms_now() + 3000
            return {"ok": False, "order_id": "", "exec_ms": 0, "used_limit": limit, "used_size": float(size), "error": "PREFLIGHT_BALANCE", "state": "CONFIRMED_MISS"}
    except Exception: pass

    _prime_tick_size_cache(token_id)

    if is_exit and not is_buy and _used_signal_book and not book_is_sane(bid, ask):
        _exit_u = compute_exit_urgency(float(STATE.sec_remaining))
        _gtc_ttl = exit_ttl_ms(_exit_u)
        try:
            args = OrderArgs(price=limit, size=size, side=SELL, token_id=token_id)
            signed = client.create_order(args, options=PartialCreateOrderOptions(tick_size="0.01", neg_risk=False))
            resp = client.post_order(signed, OrderType.GTC)
            oid = resp.get("orderID", "") if isinstance(resp, dict) else ""
            if bool(resp) and resp.get("success", False) and oid:
                time.sleep(_gtc_ttl / 1000.0)
                _info = client.get_order(oid)
                _matched = math.floor(min(float(_info.get("size_matched", 0) or 0) if _info else 0.0, size) * 10000) / 10000.0
                try: client.cancel(oid)
                except Exception: pass
                if _matched > 0: return {"ok": True, "order_id": oid, "exec_ms": int((time.time() - t0) * 1000), "used_limit": limit, "used_size": _matched, "matched_size": _matched, "state": "FILL"}
                else: return {"ok": False, "order_id": oid, "exec_ms": int((time.time() - t0) * 1000), "used_limit": limit, "used_size": 0.0, "error": "GTC_GATE_NO_FILL", "state": "CONFIRMED_MISS"}
            else: return {"ok": False, "order_id": "", "exec_ms": int((time.time()-t0)*1000), "used_limit": limit, "used_size": 0.0, "error": "GTC_GATE_POST_FAIL", "state": "CONFIRMED_MISS"}
        except Exception as _gex: return {"ok": False, "order_id": "", "exec_ms": int((time.time()-t0)*1000), "used_limit": limit, "used_size": 0.0, "error": str(_gex), "state": "CONFIRMED_MISS"}

    try:
        side_const = BUY if is_buy else SELL
        args = OrderArgs(price=limit, size=size, side=side_const, token_id=token_id)
        signed = client.create_order(args, options=PartialCreateOrderOptions(tick_size="0.01", neg_risk=False))
        lock_side(token_id, order_side, ttl_ms=2000)
        resp = client.post_order(signed, OrderType.FAK)

        accepted = bool(resp) and resp.get("success", False)
        exec_ms = int((time.time() - t0) * 1000)
        oid = resp.get("orderID", "") if isinstance(resp, dict) else ""

        matched_size = 0.0
        fill_price = limit
        if accepted and oid:
            try:
                time.sleep(0.15)
                order_info = client.get_order(oid)
                if order_info:
                    matched_size = math.floor(min(float(order_info.get("size_matched", 0) or 0), size) * 10000) / 10000.0
                    _avg_price = order_info.get("associate_trades", [])
                    if _avg_price and isinstance(_avg_price, list) and len(_avg_price) > 0:
                        try:
                            _prices = [float(t.get("price", limit)) for t in _avg_price]
                            _sizes = [float(t.get("size", 1)) for t in _avg_price]
                            _total = sum(_sizes)
                            if _total > 0: fill_price = sum(p * s for p, s in zip(_prices, _sizes)) / _total
                        except Exception: pass
            except Exception as ve: lock_side(token_id, order_side, ttl_ms=3000)

        ok = matched_size > 0
        if ok: return {"ok": True, "order_id": oid, "exec_ms": exec_ms, "used_limit": fill_price, "used_size": matched_size, "error": "", "state": "FILLED"}

        last_err = str(resp.get("errorMsg", resp) if isinstance(resp, dict) else resp)
        return {"ok": False, "order_id": oid, "exec_ms": exec_ms, "used_limit": limit, "used_size": 0.0, "error": last_err or "NO_FILL", "state": "CONFIRMED_MISS"}

    except Exception as e:
        err_str = str(e).lower()
        exec_ms = int((time.time() - t0) * 1000)
        if any(x in err_str for x in ["status_code=400", "not enough balance", "allowance", "status_code=401", "status_code=403", "status_code=422"]):
            lock_side(token_id, order_side, ttl_ms=800)
            return {"ok": False, "order_id": "", "exec_ms": exec_ms, "used_limit": limit, "used_size": 0.0, "error": f"EXCEPTION: {e}", "state": "CONFIRMED_MISS"}
        lock_side(token_id, order_side, ttl_ms=4000)
        return {"ok": False, "order_id": "", "exec_ms": exec_ms, "used_limit": limit, "used_size": 0.0, "error": f"EXCEPTION: {e}", "state": "PENDING_ACK"}


def execute_order_sync(payload: Dict[str, Any]) -> Dict[str, Any]:
    TICK_BUFFER   = 0.01
    t0            = time.time()
    token_id      = payload["token_id"]
    size          = float(payload["size"])
    original_edge = float(payload.get("edge", 0.0))
    retry_idx     = payload.get("retry_idx", 0)
    order_side_str = payload.get("order_side", "BUY")
    is_sell        = (order_side_str == "SELL")

    try:
        if client is None: return {"ok": False, "resp": {"error": "No client"}, "exec_ms": 0, "retry_idx": retry_idx}
        live_snap = BOOK_CACHE.get(token_id)
        if is_sell:
            signal_bid = round(payload["price"] + TICK_BUFFER, 2)
            if live_snap is not None:
                live_bid = live_snap.best_bid
                if signal_bid - live_bid > 0.10: return {"ok": False, "exec_ms": int((time.time()-t0)*1000), "resp": {"error": f"EXIT_SLIPPAGE: {signal_bid - live_bid:.2f}"}, "retry_idx": retry_idx}
                limit_price = round(live_bid - TICK_BUFFER, 2)
            else: limit_price = round(payload["price"], 2)
            limit_price = max(0.01, limit_price)
        else:
            signal_ask = round(payload["price"] - TICK_BUFFER, 2)
            if live_snap is not None:
                live_ask = live_snap.best_ask
                if live_ask - signal_ask > max(0.03, original_edge): return {"ok": False, "exec_ms": int((time.time()-t0)*1000), "resp": {"error": f"EDGE_ERODED: slip={live_ask - signal_ask:.2f}"}, "retry_idx": retry_idx}
                limit_price = round(live_ask + TICK_BUFFER, 2)
            else: limit_price = round(payload["price"], 2)
            limit_price = min(0.99, limit_price)

        _prime_tick_size_cache(token_id)
        side_const = SELL if is_sell else BUY
        args   = OrderArgs(price=limit_price, size=size, side=side_const, token_id=token_id)
        signed = client.create_order(args, options=PartialCreateOrderOptions(tick_size="0.01", neg_risk=False))
        resp = client.post_order(signed, OrderType.FAK)

        exec_ms = int((time.time() - t0) * 1000)
        accepted = bool(resp) and resp.get("success", False)
        oid = resp.get("orderID", "") if isinstance(resp, dict) else ""

        matched_size = 0.0
        if accepted and oid:
            try:
                time.sleep(0.15)
                order_info = client.get_order(oid)
                if order_info: matched_size = min(float(order_info.get("size_matched", 0) or 0), size)
            except Exception: pass

        return {"ok": matched_size > 0, "resp": resp, "exec_ms": exec_ms, "retry_idx": retry_idx, "exec_price": limit_price, "matched_size": matched_size}
    except Exception as e: return {"ok": False, "resp": {"error": str(e)}, "exec_ms": int((time.time()-t0)*1000), "retry_idx": retry_idx}


async def process_order_task(payload: dict) -> None:
    """Concurrent worker task that handles a single order."""
    global TRADED_UP_THIS_WINDOW, TRADED_DN_THIS_WINDOW, TRADES_THIS_WINDOW, WINDOW_BANKROLL
    global ENTRY_P_CONE, ENTRY_P_MARKET, ENTRY_T_SEC

    action = payload.get("action", "ORDER")
    _fsm_intent = str(payload.get("intent_id", ""))
    order_side = payload.get("order_side", "BUY").upper()
    token_id = payload["token_id"]
    mode = str(payload.get("mode", "") or "").lower()
    _is_exit = (
        mode in ("exit", "trim", "hedge", "reduce", "close")
        or "exit" in mode       # catches synthetic_exit, thesis_exit, force_exit, maker_exit, sis_exit
        or mode.startswith("sell")
    )
    side = payload.get("side", "UP")

    _spread_tier_exec = str(payload.get("spread_tier", "taker_allowed"))
    _lm_route = "MAKER" if _spread_tier_exec in ("maker_only", "maker_preferred") else "TAKER"

    # Use same oracle selection as brain loop (exchange-preferred)
    oracle_px, oracle_src, _ = get_best_oracle_price()

    def pos_for_token(tid: str):
        return POS_UP if tid == UP_TOKEN_ID else POS_DOWN if tid == DOWN_TOKEN_ID else None

    try:
        if action in ("ORDER", "PAIR_BUY", "PAIR_REBALANCE"):
            if client is None: return

            limit_price = round(float(payload["price"]), 2)
            size = float(payload["size"])
            now_ms_exec = ms_now()
            cd_key = (token_id, order_side)
            _exec_method = "UNKNOWN"

            if is_rate_limited(): return

            _fire_id = payload.get("fire_id", "")
            if _fire_id:
                _attempt_key = (_fire_id, token_id, order_side)
                async with STATE_LOCK:
                    if _attempt_key in EXEC_ATTEMPTED: return
                    EXEC_ATTEMPTED.add(_attempt_key)
                    if len(EXEC_ATTEMPTED) > EXEC_ATTEMPTED_MAX:
                        _sorted = sorted(EXEC_ATTEMPTED)
                        EXEC_ATTEMPTED.difference_update(_sorted[:len(_sorted)//2])

            if check_emergency_exit() and not _is_exit:
                exec_unlock()
                return

            _is_fast_brain = str(payload.get("mode", "")).lower() == "fast_brain"
            if not _is_exit:
                if now_ms_exec < ORDER_COOLDOWN.get(cd_key, 0):
                    # Fast brain signals are <80ms old — don't let stale cooldowns kill them
                    if not _is_fast_brain:
                        _cd_remain = ORDER_COOLDOWN.get(cd_key, 0) - now_ms_exec
                        logger.debug(
                            f"ORDER_COOLDOWN_DROP: {side} {token_id[:8]} "
                            f"remaining={_cd_remain}ms mode={payload.get('mode','slow')}"
                        )
                        exec_unlock()
                        return
                    # Fast brain: clear expired cooldown and proceed
                    logger.debug(f"FAST_BRAIN_COOLDOWN_BYPASS: {side} {token_id[:8]}")
            else:
                async with STATE_LOCK:
                    if now_ms_exec < EXIT_COOLDOWN.get(cd_key, 0): return
                    EXIT_COOLDOWN[cd_key] = now_ms_exec + 2000
            
            if size <= 0:
                if not _is_exit: exec_unlock()
                return

            if order_side == "BUY":
                _max_buy_qty = math.floor(MAX_SPEND_PER_ORDER_USD / max(0.01, limit_price))
                if _max_buy_qty < 1:
                    exec_unlock()
                    return
                if size > _max_buy_qty: size = float(_max_buy_qty)
            else:
                # Local inventory fetch logic moved to thread pool section

                size = math.floor(size * 1000) / 1000.0
                if size <= 0.0: return

            loop = asyncio.get_running_loop()
            p_cone = float(payload.get("p_cone", 0.5) or 0.5)
            z_val = float(payload.get("z", 0.0) or 0.0)
            edge_val = float(payload.get("edge", 0.0) or 0.0)
            max_slip = min(0.25, max(0.06, edge_val)) if edge_val >= 0.10 else max(0.03, min(0.10, edge_val))

            _fresh_oracle, _, _ = get_best_oracle_price()
            if (np.isfinite(_fresh_oracle) and _fresh_oracle > 0 and np.isfinite(STATE.open_price) and STATE.open_price > 0 and STATE.sec_remaining > 0 and STATE.sigma_1m > 0):
                from oracle_engine import cone_p_and_z
                p_cone, _ = cone_p_and_z(_fresh_oracle, STATE.open_price, STATE.sec_remaining, STATE.sigma_1m)
            
            if token_id == UP_TOKEN_ID: token_fair_value, token_prob = p_cone, p_cone
            elif token_id == DOWN_TOKEN_ID: token_fair_value, token_prob = 1.0 - p_cone, 1.0 - p_cone
            else: token_fair_value = token_prob = p_cone if side == "UP" else (1.0 - p_cone)

            # ── TWO-STAGE COMMIT: edge re-validation at submit time ──
            # Re-check edge with live book + fresh oracle before placing BUY entries.
            # Kills stale/toxic fills where edge evaporated between signal and submit.
            if order_side == "BUY" and not _is_exit:
                snap_live = BOOK_CACHE.get(token_id)

                # Fast brain: if live book is placeholder but signal was healthy,
                # use signal prices. The fast brain computed edge <80ms ago — the
                # book just flickered to placeholder between signal and execution.
                _ask_for_commit = 0.0
                if snap_live and snap_live.best_ask > 0 and snap_live.best_ask < 0.96:
                    _ask_for_commit = float(snap_live.best_ask)
                elif _is_fast_brain and float(payload.get("signal_ask", 0.0) or 0.0) > 0:
                    _ask_for_commit = float(payload["signal_ask"])
                    logger.info(
                        f"FAST_BRAIN_PLACEHOLDER_BYPASS: using signal_ask={_ask_for_commit:.2f} "
                        f"(live_ask={(snap_live.best_ask if snap_live else 0.0):.2f})"
                    )

                if _ask_for_commit <= 0 or _ask_for_commit >= 0.96:
                    if not _is_fast_brain:
                        exec_unlock()
                        return
                    # Fast brain last resort: use payload price directly
                    _ask_for_commit = float(payload.get("price", 0.0) or 0.0)
                    if _ask_for_commit <= 0 or _ask_for_commit >= 0.96:
                        exec_unlock()
                        return

                p_side_live = float(p_cone) if side == "UP" else (1.0 - float(p_cone))
                edge_live = p_side_live - _ask_for_commit - float(fee_per_share(_ask_for_commit))
                min_edge_commit = max(float(payload.get("min_edge_commit", 0.0) or 0.0), 0.008)
                logger.info(
                    f"COMMIT_DIAG: side={side} p_cone={p_cone:.3f} "
                    f"p_side={p_side_live:.3f} ask={_ask_for_commit:.2f} "
                    f"fee={float(fee_per_share(_ask_for_commit)):.4f} "
                    f"rate={get_fee_rate_bps()}bps "
                    f"edge={edge_live:.4f} min={min_edge_commit:.4f}"
                    f"{' [fast_brain]' if _is_fast_brain else ''}"
                )
                # Vacuum sniper gets a slightly wider epsilon because
                # vacuum edge moves fast; the edge at signal time may
                # have shifted slightly by the time commit re-evaluates.
                _edge_eps = 0.004 if mode == "vacuum_sniper" else 0.0
                if edge_live + _edge_eps < min_edge_commit:
                    logger.info(
                        f"TWO_STAGE_REJECT: {side} edge_live={edge_live:.4f}"
                        f"{f'+eps{_edge_eps}' if _edge_eps else ''}"
                        f" < min_edge_commit={min_edge_commit:.4f} ask={_ask_for_commit:.2f}"
                        f"{' [fast_brain]' if _is_fast_brain else ''}"
                        f"{' [vacuum_sniper]' if mode == 'vacuum_sniper' else ''}"
                    )
                    if not _is_fast_brain:
                        ORDER_COOLDOWN[(token_id, "BUY")] = ms_now() + 500
                    exec_unlock()
                    return
            # ─────────────────────────────────────────────────────────

            if action == "ORDER" and order_side == "SELL" and not _is_exit:
                if not _is_exit: exec_unlock()
                return

            _fok_hard_cap = round(min(0.99, token_fair_value + max_slip), 2)

            if token_prob < 0.03 or token_prob > 0.97:
                if not _is_exit: exec_unlock()
                return

            if action == "ORDER":
                _snap_up_exec = BOOK_CACHE.get(UP_TOKEN_ID)
                _snap_dn_exec = BOOK_CACHE.get(DOWN_TOKEN_ID)
                if _snap_up_exec and _snap_dn_exec:
                    _lag50 = float(LAG_ADAPTIVE.p50_ms()) if hasattr(LAG_ADAPTIVE, 'p50_ms') else 400.0
                    _lag10 = float(LAG_ADAPTIVE.p10_ms(side)) if hasattr(LAG_ADAPTIVE, 'p10_ms') else 200.0
                    _sigma_rt = float(STATE.sigma_1m) if STATE.sigma_1m > 1e-10 else 0.001
                    _exec_side_snap = _snap_up_exec if side == "UP" else _snap_dn_exec
                    _dyn_buf_result = micro_edge_buffer(
                        spread=float(_exec_side_snap.spread), bid_sz=float(getattr(_exec_side_snap, 'bid_size', 50.0)),
                        ask_sz=float(getattr(_exec_side_snap, 'ask_size', 50.0)), sigma=_sigma_rt, lag_p50_ms=_lag50,
                        lag_p10_ms=_lag10, trade_vel=float(len(getattr(FLOW, '_fills', [])) / 30.0) if hasattr(FLOW, '_fills') else 1.0,
                        flow_bias=float(FLOW.imbalance(up_price=0.5, down_price=0.5)) if FLOW else 0.0,
                    )
                    _dyn_buf = _dyn_buf_result["buffer"]
                    _lm_floor = 0.0
                    _lm_allow = True
                    if LEAK_MODEL and hasattr(LEAK_MODEL, "should_allow"):
                        _lm_chk_allow, _lm_chk = LEAK_MODEL.should_allow(
                            edge_val, lag50_ms=_lag50, sigma=_sigma_rt, regime=str(getattr(REGIME, "label", "NORMAL")), route=_lm_route, side=side
                        )
                        _lm_allow, _lm_floor = _lm_chk_allow, _lm_chk.get("q_floor", 0.0)
                    _min_edge_for_check = max(float(_dyn_buf), float(_lm_floor))
                    
                    if (edge_val < _min_edge_for_check or not _lm_allow) and not _is_exit:
                        ORDER_COOLDOWN[cd_key] = ms_now() + 2000
                        with open("logs/trades.csv", "a", newline="") as f:
                            csv.writer(f).writerow([
                                ms_now(), side, token_id, limit_price, size, "EXEC_EDGE_BLOCK", "", 0, 0,
                                payload.get("edge", ""), payload.get("p_cone", ""), payload.get("z", ""), payload.get("sigma_1m", ""),
                                oracle_src, f"{oracle_px:.2f}" if np.isfinite(oracle_px) else "", "FOK_AGGRESSIVE", f"edge_now={edge_val:.4f}",
                                "", "", "", "", round(float(STATE.sec_remaining), 1) if np.isfinite(STATE.sec_remaining) else "",
                            ])
                        exec_unlock()
                        return

                if order_side == "SELL":
                    # FIX: Emergency Exit GTC Clearing
                    _pm_reason = payload.get("exit_reason", "")
                    _STOP_LOSS_REASONS = {"prob_stop_loss", "endgame_strong_loss", "trailing_stop", "gamma_danger", "sis_exit"}
                    if _pm_reason in _STOP_LOSS_REASONS:
                        try:
                            _open_orders = await loop.run_in_executor(thread_pool, client.get_orders)
                            for _o in (_open_orders or []):
                                if _o.get("asset_id") == token_id or _o.get("token_id") == token_id:
                                    # FIX: Polymarket's get_orders() uses "id", not "orderID"
                                    _oid = _o.get("id") or _o.get("orderID")
                                    if _oid:
                                        logger.info(f"EMERGENCY_CLEAR: Canceling resting order {_oid} for {token_id[:6]}...")
                                        await loop.run_in_executor(thread_pool, client.cancel, _oid)
                            await asyncio.sleep(0.4)  # Give the exchange time to un-reserve the balance
                        except Exception as _ce:
                            logger.error(f"GTC_CLEAR_ERROR: {_ce}")

                    # FIX: Authoritative sizing AFTER async waits
                    _exch_inv = await loop.run_in_executor(thread_pool, get_exchange_conditional_balance, token_id)
                    _reserved = await loop.run_in_executor(thread_pool, get_reserved_conditional, token_id)
                    _pos_local = pos_for_token(token_id)
                    _local_inv = float(_pos_local.inventory) if _pos_local else 0.0
# Allow 100% exact clearance (removed EXIT_BAL_EPS to clear fractions)
                    _available = max(0.0, _exch_inv - _reserved)

                    _sis_frac = float(payload.get("sis_frac", 1.0) or 1.0)
                    
                    # FIX 1: All-or-nothing on remnants. No scaling out if < 5 shares.
                    if _available < 5.0:
                        _sis_frac = 1.0
                        
                    _desired = _available * _sis_frac
                    
                    # FIX 2: Polymarket supports 6 decimals. Use 5 to be safe, eliminating 0.0001 remnants.
                    size = math.floor(min(size, _desired, _local_inv, _available) * 100000) / 100000.0

                    # FIX: Enforce CLOB $5 minimum notional for SELL exits
                    _sell_notional = size * limit_price
                    if _sell_notional < 5.0 and _sell_notional > 0:
                        _notional_min_size = math.ceil(5.0 / max(0.01, limit_price))
                        if _local_inv >= _notional_min_size and _available >= _notional_min_size:
                            size = math.floor(min(_notional_min_size, _local_inv, _available) * 100000) / 100000.0
                        # else: let through as-is for remnant close (PM allows sub-min for position closure)

                    # FIX 3: Instantly write off micro-dust (< 0.05 shares) so we don't infinite loop.
                    if _local_inv > 0 and _local_inv < 1.0 and _available < 0.05:
                        logger.info(f"DUST_SETTLE: Writing off {_local_inv:.6f} shares of micro-dust.")
                        if _pos_local:
                            _pos_local.apply_fill(side=Side.SELL, qty=_local_inv, price=limit_price, ts_ms=ms_now(), fee_per_share=0.0, meta={"path": "DUST_SETTLE"})
                        EXIT_COOLDOWN[cd_key] = ms_now() + 500
                        return

                    MIN_EXIT_SHARES = 5.0

                    # End-of-window dust settle
                    if _local_inv < 1.0 and _available < MIN_EXIT_SHARES and float(STATE.sec_remaining) < 5.0:
                        if _pos_local and _pos_local.inventory > 0:
                            _dust = float(_pos_local.inventory)
                            _pos_local.apply_fill(side=Side.SELL, qty=_dust, price=limit_price, ts_ms=ms_now(), fee_per_share=0.0, meta={"path": "DUST_SETTLE"})
                        EXIT_COOLDOWN[cd_key] = ms_now() + 2000
                        return
                        
                    # Standard API Minimum routing
                    if size < MIN_EXIT_SHARES:
                        if _available >= MIN_EXIT_SHARES: 
                            size = math.floor(min(MIN_EXIT_SHARES, _available, _local_inv) * 100000) / 100000.0
                        elif _reserved > 0.01:
                            # We have < 5, but some are trapped in pending GTCs. Wait for cancel.
                            EXIT_COOLDOWN[cd_key] = ms_now() + 2000
                            return
                        else:
                            pass # Flows to router for final liquidation!
                            
                    if size <= 0.0:
                        EXIT_COOLDOWN[cd_key] = ms_now() + 500
                        return

                order_cost = size * limit_price
                avail_bal = WINDOW_BANKROLL if WINDOW_BANKROLL > 0 else 0.0
                if order_side == "BUY" and avail_bal <= 0:
                    exec_unlock()
                    return
                if avail_bal > 0 and order_cost > avail_bal:
                    size = max(1.0, float(math.floor(avail_bal / max(0.01, limit_price))))
                    if size * limit_price > avail_bal or size < 1:
                        exec_unlock()
                        return

                _mode_exec = str(payload.get("mode", "") or "").lower()
                _fok_fv, _fok_slip = token_fair_value, max_slip
                if _mode_exec == "mispricing":
                    sniper_cap = round(float(payload.get("price", 1.0)), 2)
                    _fok_slip = max(0.01, sniper_cap - _fok_fv)

                _exec_regime = str(payload.get("regime", "NORMAL"))
                _exec_snap = BOOK_CACHE.get(token_id)
                _exec_spread = float(_exec_snap.best_ask - _exec_snap.best_bid) if _exec_snap else 0.10
                _exec_T = float(STATE.sec_remaining)
                _spread_tier_exec = str(payload.get("spread_tier", "taker_allowed"))

                # FIX: Depth Guard Routing
                _exec_ask_sz = float(getattr(_exec_snap, "ask_size", 0.0)) if _exec_snap else 0.0
                _exec_bid_sz = float(getattr(_exec_snap, "bid_size", 0.0)) if _exec_snap else 0.0
                _target_depth = _exec_ask_sz if order_side == "BUY" else _exec_bid_sz

                # MAKER-FIRST: Default to adaptive maker for BUY entries.
                # Maker → step → cross ladder saves 3-5c of edge vs FAK_AGGRESSIVE.
                _use_adaptive = (
                    ADAPTIVE_EXEC is not None
                    and order_side == "BUY"
                    and _mode_exec not in ("exit", "trim", "hedge", "vacuum_sniper")
                    and _exec_regime not in ("BURST", "FAST_TAIL", "PANIC")
                    and _exec_T > 35.0
                    and _exec_spread <= 0.20
                )
                # All spread tiers now route through adaptive maker first.
                # Cross only fires if EV still positive after maker + step phases.

                fok_result, _ae_result = None, None

                if _use_adaptive:
                    _ms = MicroSnapshot()
                    if _exec_snap:
                        _ms.best_bid, _ms.best_ask = float(_exec_snap.best_bid), float(_exec_snap.best_ask)
                        _ms.best_bid_sz, _ms.best_ask_sz = float(getattr(_exec_snap, 'bid_size', 50.0)), float(getattr(_exec_snap, 'ask_size', 50.0))
                    _ms.sigma = float(STATE.sigma_1m)
                    _ms.lag_p10_ms = float(LAG_ADAPTIVE.p10_ms(side)) if hasattr(LAG_ADAPTIVE, 'p10_ms') else 500.0
                    _ms.trade_vel = float(len(getattr(FLOW, '_fills', [])) / 30.0) if hasattr(FLOW, '_fills') else 1.0
                    _ps = POLY_STATE.get(token_id, {}) if token_id else {}
                    _mid = 0.5 * (_ms.best_bid + _ms.best_ask)
                    _bids_l2 = list(_ps.get("bids_l2", [])) or [(_ms.best_bid, _ms.best_bid_sz)]
                    _asks_l2 = list(_ps.get("asks_l2", [])) or [(_ms.best_ask, _ms.best_ask_sz)]
                    _ms.imbalance = float(depth_decayed_imbalance(_bids_l2, _asks_l2, _mid, k=IMBALANCE_DECAY_K))
                    _ms.flow_bias = float(FLOW.imbalance(up_price=_ms.best_bid if side == "UP" else 0.5, down_price=_ms.best_bid if side == "DOWN" else 0.5) if FLOW else 0.0)
                    _ms.strike_price = float(STATE.open_price) if np.isfinite(STATE.open_price) else 0.5
                    _ms.current_btc_price = float(STATE.btc_price) if np.isfinite(STATE.btc_price) else 0.0
                    _ms.net_position = float(POS_UP.inventory if side == "UP" else POS_DOWN.inventory)
                    _ms.max_inventory = 200.0

                    try:
                        _ae_result = await loop.run_in_executor(thread_pool, ADAPTIVE_EXEC.execute, side, token_id, float(payload.get("p_cone", 0.5)), float(payload.get("z", 0.0)), size, _ms, 1.0, order_side)
                        fok_result = {"ok": _ae_result.filled, "order_id": _ae_result.order_id, "exec_ms": _ae_result.exec_ms, "used_limit": _ae_result.fill_price, "used_size": _ae_result.fill_size, "error": _ae_result.error, "state": "FILLED" if _ae_result.filled else "CONFIRMED_MISS"}
                        _exec_method = f"ADAPTIVE_{_ae_result.method}"
                    except Exception as e:
                        _use_adaptive = False

                if not _use_adaptive and fok_result is None:
                    _exec_method = "FAK_FALLBACK"
                    _sig_ask, _sig_bid = float(payload.get("signal_ask", 0.0) or 0.0), float(payload.get("signal_bid", 0.0) or 0.0)
                    fok_result = await loop.run_in_executor(thread_pool, _execute_fok_aggressive, token_id, order_side, size, _fok_fv, _fok_slip, _sig_ask, _sig_bid, _is_exit)

                ok = fok_result["ok"]
                trade_state = fok_result.get("state", "FILLED" if ok else "CONFIRMED_MISS")

                if _fsm_intent:
                    EXEC_FSM.on_result(
                        side=side, intent_id=_fsm_intent,
                        now_ms=ms_now(), state=trade_state,
                        order_id=str(fok_result.get("order_id", "")),
                        filled_qty=float(fok_result.get("used_size", 0)) if ok else 0.0,
                        avg_price=float(fok_result.get("used_limit", 0)) if ok else 0.0,
                    )

                ATTR.log_exec(
                    ts=ms_now(),
                    intent_id=_fsm_intent or str(payload.get("fire_id", "")),
                    side=side, action=order_side, mode=mode,
                    price=limit_price, size_req=size, state=trade_state,
                    order_id=str(fok_result.get("order_id", "")),
                    filled_qty=float(fok_result.get("used_size", 0)) if ok else 0.0,
                    avg_price=float(fok_result.get("used_limit", 0)) if ok else 0.0,
                    realized_edge=0.0, realized_pnl=0.0,
                    detail=str(fok_result.get("error", "")),
                    tags={
                        "spread_tier": str(payload.get("spread_tier", "")),
                        "regime": str(payload.get("regime", "")),
                        "posture": str(payload.get("oracle_posture", "")),
                    },
                )

                if not ok:
                    err_text = str(fok_result.get("error", "")).lower()
                    if ("not enough balance" in err_text or "allowance" in err_text) and order_side == "SELL":
                        _exch_inv = get_exchange_conditional_balance(token_id)
                        _pos_local = pos_for_token(token_id)
                        if _pos_local is not None:
                            _ghost = float(_pos_local.inventory) - _exch_inv
                            if _ghost > 0.001: _pos_local.apply_fill(side=Side.SELL, qty=_ghost, price=limit_price, ts_ms=ms_now(), fee_per_share=0.0, meta={"path": "INV_SYNC"})
                        EXIT_COOLDOWN[cd_key] = ms_now() + 500
                        if order_side == "SELL": _release_in_flight(side, size)
                    elif _is_exit:
                        EXIT_COOLDOWN[cd_key] = ms_now() + 250
                        if order_side == "SELL": _release_in_flight(side, size)
                    elif trade_state in ("EXEC_EDGE_BLOCK", "INSUFFICIENT_BALANCE", "NON_MARKETABLE") or "NON_MARKETABLE" in err_text.upper():
                        ORDER_COOLDOWN[cd_key] = ms_now() + 2000

                if ok:
                    _fill_price_attr = float(fok_result.get("used_limit", limit_price))
                    _fill_size_actual = float(fok_result.get("used_size", size))

                    async with STATE_LOCK:
                        if order_side == "BUY": WINDOW_BANKROLL = max(0.0, WINDOW_BANKROLL - (_fill_size_actual * _fill_price_attr))

                    _sig_edge_attr = float(payload.get("edge", 0.0) or 0.0)
                    _p_side_attr = float(payload.get("p_cone", 0.5)) if side == "UP" else (1.0 - float(payload.get("p_cone", 0.5)))
                    _realized_edge_attr = _p_side_attr - (_fill_price_attr + float(fee_per_share(_fill_price_attr)))
                    _edge_leak_attr = (_sig_edge_attr - _realized_edge_attr) if _sig_edge_attr > 1e-9 else 0.0
                    _edge_leak_ratio_attr = (_edge_leak_attr / _sig_edge_attr) if _sig_edge_attr > 1e-9 else 0.0
                    _ev_cols = [round(_realized_edge_attr, 5), round(_edge_leak_attr * 10000, 1), round(_edge_leak_ratio_attr, 4)]
                    
                    if not _is_exit:
                        _lm_diag = LEAK_MODEL.record(
                            _sig_edge_attr, _realized_edge_attr,
                            lag50_ms=float(payload.get("lag50_ms", 0.0) or 0.0), sigma=float(payload.get("sigma_1m", 0.0) or 0.0),
                            spread=max(0.0, float(payload.get("signal_ask", 0.5)) - float(payload.get("signal_bid", 0.5))), flow=float(payload.get("flow", 0.0) or 0.0),
                            regime=str(payload.get("regime", "NORMAL")), route=_lm_route, side=side, ts_ms=ms_now()
                        )
                else: _ev_cols = ["", "", ""]

                with open("logs/trades.csv", "a", newline="") as f:
                    csv.writer(f).writerow([ms_now(), side, token_id, fok_result.get("used_limit", limit_price), fok_result.get("used_size", size), trade_state, fok_result.get("order_id", ""), fok_result["exec_ms"], 0, payload.get("edge", ""), payload.get("p_cone", ""), payload.get("z", ""), payload.get("sigma_1m", ""), oracle_src, f"{oracle_px:.2f}" if np.isfinite(oracle_px) else "", _exec_method, fok_result.get("error", ""), payload.get("regime", ""), payload.get("edge_target", ""), payload.get("mode", "entry"), payload.get("flow", ""), *_ev_cols, round(float(STATE.sec_remaining), 1) if np.isfinite(STATE.sec_remaining) else ""])

                if ok:
                    async with STATE_LOCK:
                        if side == "UP": TRADED_UP_THIS_WINDOW = True
                        elif side == "DOWN": TRADED_DN_THIS_WINDOW = True
                        TRADES_THIS_WINDOW += 1

                    if _mode_exec not in ("exit", "trim", "hedge") and side in ("UP", "DOWN"):
                        if ENTRY_P_CONE.get(side) is None:
                            ENTRY_P_CONE[side] = float(payload.get("p_cone", 0.5) or 0.5)
                            ENTRY_T_SEC[side] = float(STATE.sec_remaining)
                            _fill_snap = BOOK_CACHE.get(token_id)
                            ENTRY_P_MARKET[side] = (float(_fill_snap.best_bid) + float(_fill_snap.best_ask)) / 2 if _fill_snap else float(fok_result.get("used_limit", 0.5))
                            ENTRY_EDGE[side] = float(payload.get("edge", 0.0) or 0.0)
                            ENTRY_Z_EMA[side] = float(payload.get("z_ema", 0.0) or 0.0)
                            ENTRY_TS_MS[side] = int(ms_now())
                            ENTRY_MOM_REGIME[side] = str(getattr(MOMENTUM, "regime", "MR"))
                            # ── EAE: Record entry metadata for attribution ──
                            ENTRY_SIGNAL[side] = str(payload.get("mode", "") or payload.get("signal_type", "") or "unknown")
                            ENTRY_EXEC_MODE[side] = str(_exec_method)
                            ENTRY_SPREAD[side] = max(0.0, float(payload.get("signal_ask", 0.5)) - float(payload.get("signal_bid", 0.5)))
                            ENTRY_REGIME[side] = str(REGIME.label) if REGIME else "NORMAL"

                    _fill_pos = pos_for_token(token_id)
                    if _fill_pos is not None:
                        _actual_qty = _fill_size_actual
                        if order_side == "SELL":
                            _actual_qty = min(_actual_qty, float(_fill_pos.inventory))
                            if _actual_qty > 0:
                                _pnl_before = float(_fill_pos.realized_pnl)
                                _avg_entry = float(_fill_pos.avg_entry_price) if hasattr(_fill_pos, "avg_entry_price") else 0.0
                                async with STATE_LOCK: _fill_pos.apply_fill(side=Side.SELL, qty=_actual_qty, price=_fill_price_attr, ts_ms=ms_now(), fee_per_share=fee_per_share(_fill_price_attr), meta={"path": _exec_method, "token_id": token_id, "order_side": order_side})
                                _release_in_flight(side, _actual_qty)
                                # ── EAE: Record per-trade PnL attribution ──
                                _trade_pnl = float(_fill_pos.realized_pnl) - _pnl_before
                                _entry_ts = ENTRY_TS_MS.get(side, 0)
                                ATTR.record_trade(TradeRecord(
                                    ts=int(ms_now()), side=side,
                                    signal=ENTRY_SIGNAL.get(side, "") or str(_mode_exec),
                                    exec_mode=ENTRY_EXEC_MODE.get(side, "") or str(_exec_method),
                                    regime=ENTRY_REGIME.get(side, "") or str(REGIME.label),
                                    spread=ENTRY_SPREAD.get(side, 0.0),
                                    z=float(ENTRY_Z_EMA.get(side, 0.0)),
                                    edge_pred=float(ENTRY_EDGE.get(side, 0.0)),
                                    edge_realized=float(_fill_price_attr - _avg_entry) if _avg_entry > 0 else 0.0,
                                    pnl=_trade_pnl,
                                    size=_actual_qty, entry_price=_avg_entry,
                                    exit_price=_fill_price_attr,
                                    hold_ms=int(ms_now()) - _entry_ts if _entry_ts > 0 else 0,
                                    exit_reason="sell_fill",
                                ))
                        else:
                            async with STATE_LOCK: _fill_pos.apply_fill(side=Side.BUY, qty=_actual_qty, price=_fill_price_attr, ts_ms=ms_now(), fee_per_share=fee_per_share(_fill_price_attr), meta={"path": _exec_method, "token_id": token_id, "order_side": order_side})

                    # FIX: Asynchronous Resting Take-Profit (0-Fee EV Capture)
                    # NOTE: exec_unlock is handled in the finally block — don't double-unlock
                        
                    if order_side == "BUY" and _fill_size_actual > 0:
                        _tp_target = round(min(0.98, _fill_price_attr + _sig_edge_attr + 0.12), 2)
                        async def post_take_profit(tid, qty, price):
                            try:
                                await asyncio.sleep(0.5)
                                logger.info(f"RESTING_TP: Queuing Maker SELL for {qty} shares at ${price:.2f}")
                                def _sync_post():
                                    _prime_tick_size_cache(tid)
                                    tp_args = OrderArgs(price=price, size=qty, side=SELL, token_id=tid)
                                    tp_signed = client.create_order(tp_args, options=PartialCreateOrderOptions(tick_size="0.01", neg_risk=False))
                                    client.post_order(tp_signed, OrderType.GTC)
                                await loop.run_in_executor(thread_pool, _sync_post)
                            except Exception as e: logger.debug(f"RESTING_TP_FAIL: {e}")
                        asyncio.create_task(post_take_profit(token_id, _fill_size_actual, _tp_target))
                        
                    return

            loop = asyncio.get_running_loop()
            fok_result = await loop.run_in_executor(thread_pool, execute_order_sync, payload)
            ok, resp = fok_result["ok"], fok_result["resp"]
            with open("logs/trades.csv", "a", newline="") as f:
                csv.writer(f).writerow([ms_now(), payload.get("side"), payload["token_id"], payload["price"], payload["size"], "FILLED" if ok else "MISS", resp.get("orderID") if isinstance(resp, dict) else "", fok_result["exec_ms"], fok_result.get("retry_idx", 0), payload.get("edge", ""), payload.get("p_cone", ""), payload.get("z", ""), payload.get("sigma_1m", ""), oracle_src, f"{oracle_px:.2f}" if np.isfinite(oracle_px) else "", "", "", "", "", "", "", round(float(STATE.sec_remaining), 1) if np.isfinite(STATE.sec_remaining) else ""])
            if action == "PAIR_BUY" and ok:
                _pair_pos = pos_for_token(payload["token_id"])
                if _pair_pos is not None:
                    async with STATE_LOCK: _pair_pos.apply_fill(side=Side.BUY, qty=float(payload["size"]), price=float(payload["price"]), ts_ms=ms_now(), fee_per_share=fee_per_share(float(payload["price"])), meta={"path": "PAIR_BUY", "token_id": payload["token_id"]})
            elif action == "PAIR_REBALANCE" and ok:
                _pair_pos = pos_for_token(payload["token_id"])
                _exec_price = float(fok_result.get("exec_price", payload["price"]))
                _matched_qty = float(fok_result.get("matched_size", payload["size"]))  # use actual fill, not requested
                _fee = fee_per_share(_exec_price)
                if _pair_pos is not None:
                    async with STATE_LOCK: _pair_pos.apply_fill(side=Side.SELL, qty=_matched_qty, price=_exec_price, ts_ms=ms_now(), fee_per_share=_fee, meta={"path": "PAIR_REBALANCE", "token_id": payload["token_id"]})

    except Exception as e:
        logger.error(f"PROCESS_ORDER_TASK_ERROR: {e}", exc_info=True)
    finally:
        if not _is_exit: exec_unlock()
        execution_queue.task_done()


async def execution_loop() -> None:
    ensure_logs()
    while True:
        payload = await execution_queue.get()
        _mode_raw = str(payload.get("mode", "") or "").lower()
        _is_exit = (
            _mode_raw in ("exit", "trim", "hedge", "reduce", "close")
            or "exit" in _mode_raw       # catches synthetic_exit, thesis_exit, force_exit, maker_exit, sis_exit
            or _mode_raw.startswith("sell")
        )
        # Fast brain orders don't take the global exec_lock — they're
        # lightweight taker crosses that complete in <100ms and must not
        # block the slow brain's Spine evaluation or subsequent fast fires.
        _is_fast = (
            payload.get("_is_fast_brain", False)
            or _mode_raw in ("fast_brain", "vacuum_cross", "stale_quote_snipe", "vacuum_sniper")
        )
        if not _is_exit and not _is_fast:
            exec_lock()
        asyncio.create_task(process_order_task(payload))


# WEBSOCKET TASKS
# ════════════════════════════════════════════════════════════════════════════

def _process_book_update(msg: dict) -> bool:
    updated = False
    try:
        tid = msg.get("asset_id")
        if not tid:
            changes = msg.get("price_changes", [])
            if changes:
                for change in changes:
                    if _process_book_update(change): updated = True
            return updated

        et = msg.get("event_type")
        if tid not in POLY_STATE:
            POLY_STATE[tid] = {"bid": 0.0, "ask": 1.0, "bid_size": 0.0, "ask_size": 0.0, "last_update": 0, "source": "ws", "bids_l2": [], "asks_l2": []}

        state, now = POLY_STATE[tid], ms_now()
        _old_bid, _old_ask = state["bid"], state["ask"]

        if et == "best_bid_ask":
            bid, ask = msg.get("bid_price") or msg.get("best_bid"), msg.get("ask_price") or msg.get("best_ask")
            if bid is not None: state["bid"] = float(bid)
            if ask is not None: state["ask"] = float(ask)
            bid_sz, ask_sz = msg.get("bid_size"), msg.get("ask_size")
            if bid_sz is not None: state["bid_size"] = float(bid_sz)
            if ask_sz is not None: state["ask_size"] = float(ask_sz)
            state["last_update"], state["source"], updated = now, "ws", True

        elif et == "orderbook_snapshot" or (msg.get("bids") is not None or msg.get("asks") is not None):
            bids, asks = msg.get("bids", []), msg.get("asks", [])
            try:
                if bids: state["bid"], state["bid_size"] = float(bids[0]["price"]), float(bids[0].get("size", 0))
                if asks: state["ask"], state["ask_size"] = float(asks[0]["price"]), float(asks[0].get("size", 0))
                state["bids_l2"] = [(float(x.get("price", 0.0)), float(x.get("size", 0.0))) for x in bids[:5]]
                state["asks_l2"] = [(float(x.get("price", 1.0)), float(x.get("size", 0.0))) for x in asks[:5]]
            except Exception: pass
            state["last_update"], state["source"], updated = now, "ws", True

        elif et == "price_changes":
            for change in msg.get("price_changes", []):
                side, price, size = change.get("side"), float(change.get("price", 0)), float(change.get("size", 0))
                if side == "BUY" and price == state["bid"]: state["bid_size"], state["bid"] = (size, price) if size > 0 else (0.0, 0.0)
                elif side == "SELL" and price == state["ask"]: state["ask_size"], state["ask"] = (size, price) if size > 0 else (0.0, 1.0)
                
                if side in ("BUY", "SELL"):
                    l2_list = state["bids_l2"] if side == "BUY" else state["asks_l2"]
                    updated_l2 = False
                    for i, (lvl_px, _) in enumerate(l2_list):
                        if lvl_px == price:
                            if size == 0: l2_list.pop(i)
                            else: l2_list[i] = (price, size)
                            updated_l2 = True
                            break
                    if not updated_l2 and size > 0:
                        l2_list.append((price, size))
                        l2_list.sort(key=lambda x: x[0], reverse=(side == "BUY"))

            bb, ba = msg.get("best_bid"), msg.get("best_ask")
            if bb is not None: state["bid"] = float(bb)
            if ba is not None: state["ask"] = float(ba)
            bs, as_ = msg.get("bid_size"), msg.get("ask_size")
            if bs is not None: state["bid_size"] = float(bs)
            if as_ is not None: state["ask_size"] = float(as_)
            state["last_update"], state["source"], updated = now, "ws", True

        elif et == "last_trade_price":
            price = msg.get("price")
            if price is not None:
                side = msg.get("side")
                if side not in ("BUY", "SELL"): return updated
                fill_price, fill_size = float(price), float(msg.get("size", 1.0))
                FLOW.record_fill(token_id=tid, price=fill_price, size=fill_size, ts_ms=now, is_buy=(side == "BUY"))
                RECENT_FILLS.append({"ts_ms": now, "token_id": tid, "side": side, "price": fill_price, "size": fill_size})

        if updated and tid in (UP_TOKEN_ID, DOWN_TOKEN_ID):
            BOOK_CACHE.update(tid, BookSnapshot(token_id=tid, best_bid=state["bid"], best_ask=state["ask"], spread=max(0.0, state["ask"] - state["bid"]), bid_size=state["bid_size"], ask_size=state["ask_size"], source=state["source"], last_update=state["last_update"]))
            L2_TRACKER.update(state["bid_size"], state["ask_size"], 0.0, 0.0)
            # ── Update adaptive executor queue position tracker ──
            if ADAPTIVE_EXEC is not None:
                try:
                    ADAPTIVE_EXEC.update_queue_positions(
                        bid_size=state["bid_size"], ask_size=state["ask_size"],
                    )
                except Exception:
                    pass

            # ── DEFENSIVE: Quote Lifetime & Replacement Churn ──
            if (state["bid"] != _old_bid and state["bid"] > 0) or (state["ask"] != _old_ask and state["ask"] < 1.0):
                if tid not in PRICE_UPDATE_TIMES:
                    PRICE_UPDATE_TIMES[tid] = deque(maxlen=MAX_PRICE_UPDATE_TRACK)
                PRICE_UPDATE_TIMES[tid].append(now)

            # Track quote lifetime (BID)
            _bid_key = (tid, state["bid"], state["bid_size"])
            if state["bid"] > 0 and state["bid_size"] > 0:
                if _bid_key not in QUOTE_FIRST_SEEN:
                    QUOTE_FIRST_SEEN[_bid_key] = now

            # Track quote lifetime (ASK)
            _ask_key = (tid, state["ask"], state["ask_size"])
            if state["ask"] < 1.0 and state["ask_size"] > 0:
                if _ask_key not in QUOTE_FIRST_SEEN:
                    QUOTE_FIRST_SEEN[_ask_key] = now

            # Lazy purge old entries (5% chance per tick)
            if random.random() < 0.05:
                _cutoff = now - 5000
                for k in list(QUOTE_FIRST_SEEN.keys()):
                    if QUOTE_FIRST_SEEN[k] < _cutoff:
                        del QUOTE_FIRST_SEEN[k]

    except Exception as e: logger.warning(f"WS_BOOK_ERROR: {e}")
    return updated


async def polymarket_book_task(poly_ws_url: str) -> None:
    global BOOK_RECONNECT_FLAG
    retry_delay, last_tokens = 1, (None, None)
    while True:
        try:
            async with websockets.connect(poly_ws_url, ping_interval=None, ping_timeout=None, close_timeout=10, open_timeout=15) as ws:
                logger.info("Poly CLOB WS connected.")
                retry_delay = 1
                while True:
                    if BOOK_RECONNECT_FLAG:
                        us, ds = BOOK_CACHE.get(UP_TOKEN_ID), BOOK_CACHE.get(DOWN_TOKEN_ID)
                        if us and ds and us.source == "ws" and ds.source == "ws" and (ms_now()-us.last_update) < POLY_BOOK_MAX_AGE_MS and (ms_now()-ds.last_update) < POLY_BOOK_MAX_AGE_MS:
                            BOOK_RECONNECT_FLAG = False
                        else:
                            BOOK_RECONNECT_FLAG, last_tokens = False, (None, None)
                            break
                    cur = (UP_TOKEN_ID, DOWN_TOKEN_ID)
                    if cur != last_tokens and cur[0] and cur[1]:
                        await ws.send(json.dumps({"type": "market", "assets_ids": list(cur), "custom_feature_enabled": True}))
                        logger.info(f"Subscribed: UP={cur[0][:12]}… DOWN={cur[1][:12]}…")
                        last_tokens = cur
                    try: raw = await asyncio.wait_for(ws.recv(), timeout=5.0)
                    except asyncio.TimeoutError:
                        up_s, dn_s = BOOK_CACHE.get(UP_TOKEN_ID), BOOK_CACHE.get(DOWN_TOKEN_ID)
                        if (max((ms_now() - up_s.last_update) if up_s and up_s.source == "ws" else 999999, (ms_now() - dn_s.last_update) if dn_s and dn_s.source == "ws" else 999999) if (up_s or dn_s) else 999999) > 60_000:
                            logger.warning("Poly WS: no data for 60s, forcing reconnect")
                            break
                        continue
                    if not raw: continue
                    try: msg_data = json.loads(raw)
                    except ValueError: continue
                    for m in (msg_data if isinstance(msg_data, list) else [msg_data]):
                        if _process_book_update(m):
                            if LAST_BTC_MOVE_TS > 0 and LAST_BTC_DIR != 0:
                                lag = ms_now() - LAST_BTC_MOVE_TS
                                if 10 < lag < 5000: LAG_ADAPTIVE.add_lag(lag, direction=LAST_BTC_DIR)
        except Exception as e:
            logger.error(f"Poly WS error: {e}. Retry in {retry_delay}s")
            await asyncio.sleep(retry_delay)
            retry_delay, last_tokens = min(retry_delay * 2, 60), (None, None)


async def binance_futures_task() -> None:
    """Binance USDT-M Futures aggTrade — primary BTC price oracle for lead indicator."""
    global LAST_BTC_MOVE_TS, LAST_BTC_PRICE, LAST_BTC_DIR
    url = "wss://fstream.binance.com/ws/btcusdt@aggTrade"

    retry_delay = 1
    while True:
        try:
            async with websockets.connect(url, ping_interval=30, ping_timeout=30) as ws:
                logger.info("Binance Futures WS connected (Primary Lead).")
                retry_delay = 1
                while True:
                    data = json.loads(await ws.recv())

                    price = float(data["p"])
                    ts_exch_ms = int(data.get("E", 0))
                    ts_local_ms = ms_now()

                    STATE.btc_price = price
                    STATE.btc_ts_ms = ts_local_ms          # local clock for latency harness
                    STATE.btc_ts_exch_ms = ts_exch_ms      # exchange clock for sequencing/debug

                    # sigma / tail risk as before
                    _update_sigma(price, ts_local_ms)
                    TAIL_RISK.feed_price(price, ts_local_ms)
                    TAIL_RISK.feed_sigma(STATE.sigma_1m)

                    if not np.isnan(LAST_BTC_PRICE) and abs(price - LAST_BTC_PRICE) >= 8.0:
                        LAST_BTC_MOVE_TS = ts_local_ms
                        LAST_BTC_DIR = 1 if price > LAST_BTC_PRICE else -1
                    LAST_BTC_PRICE = price

        except Exception as e:
            logger.error(f"Binance WS error: {e}. Reconnecting in {retry_delay}s")
            await asyncio.sleep(retry_delay)
            retry_delay = min(retry_delay * 2, 60)


async def coinbase_ws_task() -> None:
    """Coinbase WS — secondary feed for flow confirmation. Does NOT drive btc_price."""
    url = "wss://ws-feed.exchange.coinbase.com"
    retry_delay = 1
    while True:
        try:
            async with websockets.connect(url, ping_interval=30, ping_timeout=30) as ws:
                await ws.send(json.dumps({
                    "type": "subscribe",
                    "channels": [{"name": "ticker", "product_ids": ["BTC-USD"]}],
                }))
                logger.info("Coinbase WS connected (Secondary Flow Feed).")
                retry_delay = 1
                while True:
                    data = json.loads(await ws.recv())
                    if data.get("type") != "ticker":
                        continue
                    price = float(data["price"])
                    ts_local = ms_now()

                    STATE.cb_price = price
                    STATE.cb_ts_ms = ts_local

        except Exception as e:
            logger.error(f"Coinbase WS error: {e}. Reconnecting in {retry_delay}s")
            await asyncio.sleep(retry_delay)
            retry_delay = min(retry_delay * 2, 60)


# ════════════════════════════════════════════════════════════════════════════
# WINDOW TIMING & MARKET DISCOVERY
# ════════════════════════════════════════════════════════════════════════════

def get_window_start_unix(offset: int = 0) -> int:
    now = datetime.now(POLYMARKET_TIMEZONE)
    ws_local = now.replace(minute=(now.minute // 5) * 5, second=0, microsecond=0) + timedelta(minutes=5 * offset)
    return int(ws_local.timestamp())

def get_current_window_times():
    ws = datetime.fromtimestamp(get_window_start_unix(0), tz=POLYMARKET_TIMEZONE)
    return ws, ws + timedelta(minutes=5)

def fetch_crypto_price(window_start_dt: datetime, window_end_dt: datetime) -> Optional[dict]:
    params = {"symbol": "BTC", "eventStartTime": window_start_dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "variant": "fiveminute", "endDate": window_end_dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    try:
        resp = requests.get(CRYPTO_PRICE_URL, params=params, timeout=5)
        resp.raise_for_status()
        data = resp.json()
        return data if "openPrice" in data else None
    except Exception as e: return None

def fetch_price_from_candle_api(window_ts: int) -> Optional[float]:
    try:
        resp = requests.get(CANDLE_API_URL, params={"symbol": "BTC", "interval": "5m", "limit": 2, "endTime": (window_ts + 300) * 1000 - 1}, timeout=5)
        resp.raise_for_status()
        for c in resp.json().get("candles", []):
            if c["time"] == window_ts: return float(c["open"])
    except Exception: pass
    return None

def _auto_discover_market_sync() -> Optional[dict]:
    logger.info("Discovering active BTC 5-min market…")
    url, params, now = "https://gamma-api.polymarket.com/events", {"active": "true", "closed": "false", "order": "id", "ascending": "true", "limit": 100, "series_id": 10684}, datetime.now(timezone.utc)
    for offset_idx in range(5):
        if offset_idx > 0: params["offset"] = offset_idx * 100
        try:
            events = requests.get(url, params=params, timeout=15).json()
            if not events: break
        except Exception: break
        for event in events:
            if not event.get("ticker", "").startswith("btc-updown-5m"): continue
            market = event.get("markets", [{}])[0]
            start_str, end_str = market.get("eventStartTime") or event.get("startTime"), market.get("endDate")
            if not start_str or not end_str: continue
            try: st, et = datetime.fromisoformat(start_str.replace("Z", "+00:00")), datetime.fromisoformat(end_str.replace("Z", "+00:00"))
            except Exception: continue
            if st > now or et <= now: continue
            clob_raw = market.get("clobTokenIds", "[]")
            clob_ids = json.loads(clob_raw) if isinstance(clob_raw, str) else clob_raw
            if len(clob_ids) >= 2:
                logger.info(f"Discovered: {event.get('slug')}")
                return {"market_id": event.get("slug"), "up_token": str(clob_ids[0]), "down_token": str(clob_ids[1]), "end_time": et}
    return None

def _seed_book_from_rest() -> None:
    global LAST_REST_SEED_HAD_QUOTES, REST_SEED_INFLIGHT
    got_real = False
    for side, tid in [("UP", UP_TOKEN_ID), ("DOWN", DOWN_TOKEN_ID)]:
        if not tid: continue
        try:
            data = requests.get(f"https://clob.polymarket.com/book?token_id={tid}", timeout=3).json()
            bids, asks = data.get("bids", []), data.get("asks", [])
            bid_r, ask_r = float(bids[0]["price"]) if bids else None, float(asks[0]["price"]) if asks else None
            bid_sz, ask_sz = float(bids[0].get("size", 0)) if bids else 0.0, float(asks[0].get("size", 0)) if asks else 0.0

            prev = BOOK_CACHE.get(tid)
            bb = bid_r if bid_r is not None else (prev.best_bid if prev else None) or POLY_STATE.get(tid, {}).get("bid")
            ba = ask_r if ask_r is not None else (prev.best_ask if prev else None) or POLY_STATE.get(tid, {}).get("ask")
            if bb is None or ba is None: continue
            bb, ba = max(0.0, min(1.0, float(bb))), max(0.0, min(1.0, float(ba)))
            if bb > ba: continue

            existing = BOOK_CACHE.get(tid)
            if existing and existing.source == "ws" and (ms_now()-existing.last_update) < POLY_BOOK_MAX_AGE_MS: continue

            if tid not in POLY_STATE: POLY_STATE[tid] = {"bid": 0.0, "ask": 1.0, "bid_size": 0.0, "ask_size": 0.0, "last_update": 0, "source": "rest"}
            POLY_STATE[tid]["bid"], POLY_STATE[tid]["ask"] = bb, ba
            POLY_STATE[tid]["bid_size"], POLY_STATE[tid]["ask_size"] = bid_sz, ask_sz
            POLY_STATE[tid]["source"], POLY_STATE[tid]["last_update"] = "rest" if (bid_r and ask_r) else "fallback", ms_now()
            BOOK_CACHE.update(tid, BookSnapshot(token_id=tid, best_bid=bb, best_ask=ba, spread=ba-bb, bid_size=bid_sz, ask_size=ask_sz, source=POLY_STATE[tid]["source"], last_update=ms_now()))
            if (ba - bb) < 0.95: got_real = True
        except Exception as e: logger.warning(f"REST SEED {side} failed: {e}")
    LAST_REST_SEED_HAD_QUOTES = got_real

def _seed_book_from_rest_with_reset() -> None:
    global REST_SEED_INFLIGHT
    try: _seed_book_from_rest()
    finally: REST_SEED_INFLIGHT = False


async def market_clock_task(end_time: datetime) -> None:
    global UP_TOKEN_ID, DOWN_TOKEN_ID, BOOK_RECONNECT_FLAG
    global WINDOW_OPEN_MS, FIRST_REAL_BOOK_MS, LIQUIDITY_TIMEOUT_THIS_WINDOW
    global LAST_REST_SEED_HAD_QUOTES, LAST_REST_SEED_MS
    global TRADED_UP_THIS_WINDOW, TRADED_DN_THIS_WINDOW, TRADES_THIS_WINDOW
    global WINDOW_BANKROLL, WINDOW_CRYPTO_PRICE, LATE_SNIPER_SPENT

    last_api_check = 0.0
    last_ws, _ = get_current_window_times()

    while True:
        ws, we = get_current_window_times()
        now_et = datetime.now(POLYMARKET_TIMEZONE)
        STATE.sec_remaining = float((we - now_et).total_seconds())

        if last_ws != ws:
            WINDOW_OPEN_MS, FIRST_REAL_BOOK_MS = ms_now(), 0
            PERSIST.side = PERSIST.start_ms = PERSIST.wait_ms = None
            LIQUIDITY_TIMEOUT_THIS_WINDOW = False
            LAST_REST_SEED_HAD_QUOTES = False
            LAST_REST_SEED_MS = ms_now()
            brain_loop._both_illiquid_since_ms = 0

            _pp_settle, _up_snap_settle, _dn_snap_settle = get_portfolio_pos(), BOOK_CACHE.get(UP_TOKEN_ID), BOOK_CACHE.get(DOWN_TOKEN_ID)
            _model_pnl_this_window = settle_window()

            # ── EAE: Attribute settlement PnL per side ──
            try:
                _settle_now = int(ms_now())
                for _attr_side, _attr_pos, _attr_snap in [
                    ("UP", POS_UP, _up_snap_settle), ("DOWN", POS_DOWN, _dn_snap_settle)
                ]:
                    _attr_qty = float(_attr_pos.inventory)
                    if _attr_qty > 0 and _model_pnl_this_window != 0:
                        _attr_entry = float(_attr_pos.avg_entry_price) if hasattr(_attr_pos, "avg_entry_price") else 0.0
                        _attr_bid = float(_attr_snap.best_bid) if _attr_snap else 0.0
                        # Approximate per-side PnL from settlement
                        _attr_won = (_attr_side == "UP" and _model_pnl_this_window > 0) or (_attr_side == "DOWN" and _model_pnl_this_window > 0 and _attr_qty > 0)
                        _attr_exit = 1.0 if _attr_won else 0.0
                        _attr_pnl = (_attr_exit - _attr_entry) * _attr_qty
                        _attr_ts_entry = ENTRY_TS_MS.get(_attr_side, 0)
                        ATTR.record_trade(TradeRecord(
                            ts=_settle_now, side=_attr_side,
                            signal=ENTRY_SIGNAL.get(_attr_side, "") or "unknown",
                            exec_mode=ENTRY_EXEC_MODE.get(_attr_side, "") or "unknown",
                            regime=ENTRY_REGIME.get(_attr_side, "") or str(REGIME.label),
                            spread=ENTRY_SPREAD.get(_attr_side, 0.0),
                            z=float(ENTRY_Z_EMA.get(_attr_side, 0.0)),
                            edge_pred=float(ENTRY_EDGE.get(_attr_side, 0.0)),
                            edge_realized=_attr_exit - _attr_entry if _attr_entry > 0 else 0.0,
                            pnl=_attr_pnl, size=_attr_qty,
                            entry_price=_attr_entry, exit_price=_attr_exit,
                            hold_ms=_settle_now - _attr_ts_entry if _attr_ts_entry > 0 else 0,
                            exit_reason="settle_win" if _attr_won else "settle_lose",
                        ))
                ATTR.on_window_end()
            except Exception as _attr_err:
                logger.debug(f"EAE_SETTLE_ERR: {_attr_err}")

            if client is not None:
                try: PNL_TRACKER.on_window_end(client=client, up_token_id=UP_TOKEN_ID, dn_token_id=DOWN_TOKEN_ID, up_bid=float(_up_snap_settle.best_bid) if _up_snap_settle else 0.0, dn_bid=float(_dn_snap_settle.best_bid) if _dn_snap_settle else 0.0, model_pnl=_model_pnl_this_window, fifo_up_inventory=float(POS_UP.inventory), fifo_dn_inventory=float(POS_DOWN.inventory))
                except Exception as _pnl_err: logger.warning(f"PNL_TRACKER_END_FAIL: {_pnl_err}")

            STRIKE_CAPTURE.reset()
            COVERAGE.record_window(traded_up=TRADED_UP_THIS_WINDOW, traded_dn=TRADED_DN_THIS_WINDOW)
            logger.info(f"COVERAGE UPDATE | UP={COVERAGE.coverage_up():.2%} DN={COVERAGE.coverage_dn():.2%} | fills_this_window={TRADES_THIS_WINDOW} traded_up={TRADED_UP_THIS_WINDOW} traded_dn={TRADED_DN_THIS_WINDOW}")
            
            TRADED_UP_THIS_WINDOW, TRADED_DN_THIS_WINDOW, TRADES_THIS_WINDOW = False, False, 0
            for side in ("UP", "DOWN"):
                ENTRY_P_CONE[side], ENTRY_P_MARKET[side], ENTRY_T_SEC[side] = None, None, None
                ENTRY_EDGE[side], ENTRY_Z_EMA[side], ENTRY_TS_MS[side] = 0.0, 0.0, 0
                ENTRY_MOM_REGIME[side] = ""
                ENTRY_SIGNAL[side], ENTRY_EXEC_MODE[side] = "", ""
                ENTRY_SPREAD[side], ENTRY_REGIME[side] = 0.0, ""
                SIS_LAST_ACTION_U[side], SIS_LAST_ACTION_BID[side], _FLIP_BREACH_TS[side] = 0.0, 0.0, 0
                IN_FLIGHT_QTY[side] = 0.0
            GTC_EXIT_ATTEMPTS.clear()
            LATE_SNIPER_SPENT = 0.0

            # Capture realized PnL BEFORE position reset (for Roll-Sharpe calculation later)
            _pre_reset_realized_pnl = float(POS_UP.realized_pnl + POS_DOWN.realized_pnl)

            async with STATE_LOCK:
                POS_UP.__init__("UP", lot_method="FIFO")
                POS_DOWN.__init__("DOWN", lot_method="FIFO")
            IADL.window_bias, IADL.last_flip_ts_ms = None, None
            POS_MONITOR.reset_window(ms_now())
            UNWIND_CTRLS["UP"].reset()
            UNWIND_CTRLS["DOWN"].reset()

            STATE.open_price, STATE.strike_type, WINDOW_CRYPTO_PRICE = np.nan, None, None
            for _rst_side in ("UP", "DOWN"):
                if hasattr(STATE, f"_expiry_sell_{_rst_side}"): setattr(STATE, f"_expiry_sell_{_rst_side}", False)

            reset_window_locks()

            FLOW.__init__()                         
            LAG_ADAPTIVE.__init__()                 
            BIPOWER.__init__(BipowerConfig())       
            MOMENTUM.__init__(MomentumConfig())     
            VWAP.__init__()                         
            SPRT.__init__()                         
            TAIL_RISK.__init__()                    
            PV_TRACKER.__init__(PVConfig())         
            JUMP_DETECTOR.__init__(dt_seconds=1.0)  
            EXPIRY.__init__()                       
            FILL_PROB.__init__()                    
            L2_TRACKER.__init__()                   
            Z_TRAJ.__init__()
            BASIS.__init__(BASIS.cfg)
            MICRO.reset()
            P_SMOOTH.reset()
            LATEST_DEBUG.clear()
            EXIT_COOLDOWN.clear()                   

            exec_unlock()                           
            PENDING_FLIP["active"], PENDING_FLIP_INTENT["active"] = False, False    
            LAST_FIRE_SNAPSHOT.clear()               
            LAST_FIRE_TS.clear()
            ORDER_COOLDOWN.clear()
            LAST_ENTRY_MS.update({"UP": 0, "DOWN": 0})                   
            EXEC_ATTEMPTED.clear()                   
            PENDING_LOCKS.clear()                    
            RECENT_FILLS.clear()                     
            REGIME.__init__()                        
            DUAL_SIGMA.__init__(slow_window_s=90.0, fast_window_s=8.0)  
            SIGMA_HISTORY.clear()                    
            _P_CONE_HISTORY.clear()                  
            _RECENT_EDGES.clear()                    
            LEAK_MODEL.reset()
            POSITION_STACK.update({"UP": 0, "DOWN": 0})
            STACK_LAST_Z.update({"UP": 0.0, "DOWN": 0.0})
            STACK_LAST_EDGE.update({"UP": 0.0, "DOWN": 0.0})
            STACK_EXPOSURE.update({"UP": 0.0, "DOWN": 0.0})

            for _attr in ('_last_fire_ms', '_last_rp', '_last_good_up', '_last_good_dn', '_last_survival_ms', '_last_diff_log_ms', '_last_edge_log_ms', '_last_rej_log', '_zh_window_id', '_zh_last_T', '_last_status_log_ms'):
                if hasattr(brain_loop, _attr): delattr(brain_loop, _attr)

            logger.info("MARKET_RESET_COMPLETE: all microstructure + execution state re-initialized")
            last_ws = ws

            try:
                WINDOW_BANKROLL = min(get_available_usdc_balance(), WINDOW_SPEND_CAP_USD)
                logger.info(f"WINDOW_BANKROLL: ${WINDOW_BANKROLL:.2f} (window_cap=${WINDOW_SPEND_CAP_USD:.2f})")
            except Exception: logger.warning("Failed to snapshot bankroll, using previous")

            # ── Check AI/Edge Monitor Kill Switch ──
            try:
                if os.path.exists("config/edge_health.json"):
                    with open("config/edge_health.json", "r") as f:
                        health_data = json.load(f)
                    if ms_now() - health_data.get("ts_ms", 0) < 300_000:
                        if health_data.get("kill_switch_active", False):
                            global DAY_KILL_ACTIVE, DAY_KILL_UNTIL_MS
                            DAY_KILL_ACTIVE = True
                            DAY_KILL_UNTIL_MS = ms_now() + DAY_PAUSE_SEC * 1000
                            logger.critical(
                                f"EDGE_COLLAPSE_DETECTED: Decay Factor dropped to {health_data.get('decay_factor')}. "
                                f"Triggering DAY_KILL to protect bankroll."
                            )
            except Exception as e:
                logger.debug(f"Edge health check failed: {e}")

            if client is not None:
                try:
                    _u_s, _d_s = BOOK_CACHE.get(UP_TOKEN_ID), BOOK_CACHE.get(DOWN_TOKEN_ID)
                    PNL_TRACKER.on_window_start(client=client, up_token_id=UP_TOKEN_ID, dn_token_id=DOWN_TOKEN_ID, up_bid=float(_u_s.best_bid) if _u_s else 0.0, dn_bid=float(_d_s.best_bid) if _d_s else 0.0, window_id=str(ws))
                except Exception as _pnl_err: logger.warning(f"PNL_TRACKER_START_FAIL: {_pnl_err}")

            try:
                global WIN_REALIZED_START, ROLL_SHARPE, SHARPE_MULT, SHARPE_PAUSED
                cur_realized = _pre_reset_realized_pnl  # use pre-reset value (positions are already zeroed)
                if WIN_REALIZED_START is None: WIN_REALIZED_START = cur_realized
                win_ret = cur_realized - WIN_REALIZED_START
                WIN_REALIZED_START = 0.0  # positions are reset so next window starts from 0
                WINDOW_RETURNS.append(float(win_ret))
                recent = list(WINDOW_RETURNS)[-ROLL_SHARPE_N:]
                ROLL_SHARPE = _compute_roll_sharpe(recent)
                SHARPE_MULT = max(SHARPE_MULT_MIN, min(SHARPE_MULT_MAX, _sharpe_to_mult(ROLL_SHARPE)))
                SHARPE_PAUSED = (ROLL_SHARPE <= SHARPE_HARD)
                logger.info(f"ROLL_SHARPE | n={len(recent)} ret={win_ret:+.2f} sh={ROLL_SHARPE:+.3f} mult={SHARPE_MULT:.2f} paused={SHARPE_PAUSED}")
            except Exception as e: logger.warning(f"ROLL_SHARPE update failed: {e}")

            loop = asyncio.get_running_loop()
            info = await loop.run_in_executor(None, _auto_discover_market_sync)
            if info:
                new_up, new_dn = info["up_token"], info["down_token"]
                if new_up != UP_TOKEN_ID or new_dn != DOWN_TOKEN_ID:
                    BOOK_RECONNECT_FLAG = True
                    for old in (UP_TOKEN_ID, DOWN_TOKEN_ID):
                        if old: BOOK_CACHE.delete(old)
                    for old_tid in (UP_TOKEN_ID, DOWN_TOKEN_ID):
                        if old_tid and old_tid in POLY_STATE: del POLY_STATE[old_tid]
                    UP_TOKEN_ID, DOWN_TOKEN_ID = new_up, new_dn
                    logger.info(f"Tokens updated: UP={UP_TOKEN_ID[:16]}… DOWN={DOWN_TOKEN_ID[:16]}…")
                    try: set_market_fee_rate(client.get_fee_rate_bps(UP_TOKEN_ID))
                    except Exception as _fee_err: logger.warning(f"FEE_RATE_FETCH_FAIL: {_fee_err} — keeping previous rate")
                    FLOW.set_tokens(UP_TOKEN_ID, DOWN_TOKEN_ID)
                    GOLDSKY.set_market(MARKET_ID, UP_TOKEN_ID, DOWN_TOKEN_ID)
                    await loop.run_in_executor(None, _seed_book_from_rest)
                    await loop.run_in_executor(None, _prime_tick_size_cache, UP_TOKEN_ID)
                    await loop.run_in_executor(None, _prime_tick_size_cache, DOWN_TOKEN_ID)
            else: logger.error("Market rediscovery failed")

        if STATE.strike_type is None:
            unix_ts, now_ts = int(ws.timestamp()), now_et.timestamp()
            should_poll = (280.0 <= STATE.sec_remaining <= 300.0) or (STATE.sec_remaining < 280.0 and now_ts - last_api_check > 5.0)

            if should_poll:
                last_api_check = now_ts
                loop = asyncio.get_running_loop()
                _cp_data = await loop.run_in_executor(None, fetch_crypto_price, ws, we)
                if _cp_data and _cp_data.get("openPrice") is not None:
                    WINDOW_CRYPTO_PRICE = _cp_data
                    STATE.open_price, STATE.strike_type = float(_cp_data["openPrice"]), "OFFICIAL"
                    logger.info(f"STRIKE LOCKED (OFFICIAL): {STATE.open_price:.2f} (completed={_cp_data.get('completed', False)})")

            if STATE.strike_type is None:
                rtds_strike = STRIKE_CAPTURE.try_capture(unix_ts)
                if rtds_strike:
                    STATE.open_price, STATE.strike_type = rtds_strike, "RTDS"
                    logger.info(f"STRIKE LOCKED (RTDS): {STATE.open_price:.2f}")

            if STATE.strike_type is None and should_poll:
                cp = await loop.run_in_executor(None, fetch_price_from_candle_api, unix_ts)
                if cp:
                    STATE.open_price, STATE.strike_type = cp, "CANDLE"
                    logger.info(f"STRIKE LOCKED (CANDLE): {STATE.open_price:.2f}")

        # ── Change 3: CANDLE strike drift correction ──
        # For the first 30s after a CANDLE lock, check if RTDS disagrees.
        # CANDLE API uses exchange candle data which can lag RTDS by seconds,
        # causing p_cone errors that produce p_wrong_side spam.
        if (STATE.strike_type == "CANDLE"
            and STATE.sec_remaining >= 270.0
            and RTDS.recv_ts_ms > 0
            and (ms_now() - RTDS.recv_ts_ms) < 5000):
            _rtds_strike = float(RTDS.price)
            _candle_strike = float(STATE.open_price)
            _strike_drift = abs(_rtds_strike - _candle_strike)
            if _strike_drift > 15.0:  # $15 divergence = clearly wrong candle
                logger.info(
                    f"STRIKE_DRIFT_CORRECTION: CANDLE={_candle_strike:.2f} "
                    f"RTDS={_rtds_strike:.2f} drift=${_strike_drift:.1f} "
                    f"— re-locking with RTDS")
                # Try proper capture first (closest to boundary)
                _corrected = STRIKE_CAPTURE.try_capture(int(ws.timestamp()))
                if _corrected:
                    STATE.open_price, STATE.strike_type = _corrected, "RTDS"
                else:
                    STATE.open_price, STATE.strike_type = _rtds_strike, "RTDS"
                logger.info(f"STRIKE LOCKED (RTDS_CORRECTED): {STATE.open_price:.2f}")

        await asyncio.sleep(1.0)

def get_best_oracle_price() -> tuple:
    """
    Oracle priority (post-sanity-switch):
      1. Exchange mid (Binance/Coinbase) — real market microstructure
      2. RTDS — only when exchanges are stale OR as sanity-checked supplement
      3. RTDS fallback — when no exchange feed available
    If RTDS diverges > $20 from exchange, prefer exchange.
    If divergence > $50, flag for circuit breaker.
    """
    now = ms_now()

    # ── Best exchange price (Binance primary, Coinbase secondary) ──
    _have_binance = STATE.btc_ts_ms > 0 and (now - STATE.btc_ts_ms) < BTC_FEED_MAX_AGE_MS * 2
    _have_coinbase = STATE.cb_ts_ms > 0 and (now - STATE.cb_ts_ms) < BTC_FEED_MAX_AGE_MS * 3
    _have_rtds = RTDS.recv_ts_ms > 0 and (now - RTDS.recv_ts_ms) < RTDS_FRESH_MS

    # Compute exchange mid
    _exch_price = np.nan
    _exch_src = "none"
    _exch_age = 999_999
    if _have_binance and _have_coinbase:
        _exch_price = (STATE.btc_price + STATE.cb_price) / 2.0
        _exch_src = "exchange_mid"
        _exch_age = min(now - STATE.btc_ts_ms, now - STATE.cb_ts_ms)
    elif _have_binance:
        _exch_price = STATE.btc_price
        _exch_src = "binance"
        _exch_age = now - STATE.btc_ts_ms
        if BASIS._init and BASIS.is_stable:
            _exch_price = BASIS.corrected_price(STATE.btc_price)
            _exch_src = "binance_corrected"
    elif _have_coinbase:
        _exch_price = STATE.cb_price
        _exch_src = "coinbase"
        _exch_age = now - STATE.cb_ts_ms

    # ── Divergence check: RTDS vs exchange ──
    _rtds_divergence = 0.0
    if _have_rtds and np.isfinite(_exch_price):
        _rtds_divergence = abs(float(RTDS.price) - float(_exch_price))

    # ── Oracle selection ──
    # Case 1: Exchange feed available — use it (trust market microstructure)
    if np.isfinite(_exch_price):
        # If RTDS agrees (< $20 divergence) and is fresher, blend toward RTDS
        if _have_rtds and _rtds_divergence < 20.0 and (now - RTDS.recv_ts_ms) < _exch_age:
            return RTDS.price, "rtds_verified", (now - RTDS.recv_ts_ms)
        # Otherwise use exchange price (RTDS diverges or is stale)
        if _rtds_divergence >= 20.0 and _have_rtds:
            logger.warning(
                f"ORACLE_SANITY_SWITCH: RTDS=${RTDS.price:.2f} vs "
                f"exchange=${_exch_price:.2f} divergence=${_rtds_divergence:.1f} "
                f"— using {_exch_src}")
        return _exch_price, _exch_src, _exch_age

    # Case 2: No exchange — fall back to RTDS (strike confirmation, etc.)
    if _have_rtds:
        return RTDS.price, "rtds_fallback", (now - RTDS.recv_ts_ms)

    return np.nan, "none", 999_999


# ════════════════════════════════════════════════════════════════════════════
# SURVIVAL ENGINE
# ════════════════════════════════════════════════════════════════════════════

def survival_decide_portfolio(*, p_up: float, z: float, sec_remaining: float, up_snap, dn_snap, pos: PortfolioPos):
    A, B = float(pos.up), float(pos.dn)
    q = A + B
    if q <= 0: return {"action": "HOLD", "reason": "flat", "size": 0, "token_id": "", "limit": 0, "order_side": "SELL"}

    p_up = float(max(0.0, min(1.0, p_up)))
    bid_up, ask_up = float(up_snap.best_bid), float(up_snap.best_ask)
    bid_dn, ask_dn = float(dn_snap.best_bid), float(dn_snap.best_ask)

    # Pure EV calculation (No artificial gamma/theta penalties distorting EV)
    EV_exit = A * max(0.0, bid_up - fee_per_share(bid_up)) + B * max(0.0, bid_dn - fee_per_share(bid_dn))
    EV_hold = p_up * A + (1.0 - p_up) * B

    if sec_remaining <= 8:
        _legs = []
        if A > 0 and bid_up > 0.01: _legs.append(("UP", UP_TOKEN_ID, A, bid_up))
        if B > 0 and bid_dn > 0.01: _legs.append(("DOWN", DOWN_TOKEN_ID, B, bid_dn))
        if _legs:
            _legs.sort(key=lambda x: x[2], reverse=True)
            _side, _tid, _qty, _bid = _legs[0]
            return {"action": "EXIT", "reason": "last_8s", "token_id": _tid, "order_side": "SELL", "size": _qty, "limit": round(max(0.01, _bid - 0.01), 2)}
        return {"action": "HOLD", "reason": "last_8s_no_book", "size": 0, "token_id": "", "limit": 0, "order_side": "SELL"}

    uncertainty = 4.0 * p_up * (1.0 - p_up)
    EV_EPS = max(0.01, min(0.05, 0.5 * q * uncertainty))
    if EV_exit > (EV_hold + EV_EPS):
        if A >= B and A > 0 and bid_up > 0.01:
            ok_up, net_up, req_up = early_sell_profit_gate(sec_remaining=sec_remaining, bid=bid_up, entry_price=pos.avg_cost_up, p_cone=p_up, side="UP", T_entry=ENTRY_T_SEC.get("UP") or 230.0)
            if ok_up: return {"action": "TRIM", "reason": "ev_exit_pref", "token_id": UP_TOKEN_ID, "order_side": "SELL", "size": max(1.0, math.floor(A * 0.6)), "limit": round(max(0.01, bid_up - 0.01), 2)}
        if B > 0 and bid_dn > 0.01:
            ok_dn, net_dn, req_dn = early_sell_profit_gate(sec_remaining=sec_remaining, bid=bid_dn, entry_price=pos.avg_cost_dn, p_cone=p_up, side="DOWN", T_entry=ENTRY_T_SEC.get("DOWN") or 230.0)
            if ok_dn: return {"action": "TRIM", "reason": "ev_exit_pref", "token_id": DOWN_TOKEN_ID, "order_side": "SELL", "size": max(1.0, math.floor(B * 0.6)), "limit": round(max(0.01, bid_dn - 0.01), 2)}
        
        _up_te, _dn_te = ENTRY_T_SEC.get("UP") or 230.0, ENTRY_T_SEC.get("DOWN") or 230.0
        _, _u_net, _u_req = early_sell_profit_gate(sec_remaining, bid_up, pos.avg_cost_up, p_up, "UP", _up_te)
        _, _d_net, _d_req = early_sell_profit_gate(sec_remaining, bid_dn, pos.avg_cost_dn, p_up, "DOWN", _dn_te)
        if sec_remaining > EXIT_HARD_FLOOR_T: return {"action": "HOLD", "reason": "alpha_exit_gate", "size": 0, "token_id": "", "limit": 0, "order_side": "SELL", "up_net": round(_u_net, 4), "up_req": round(_u_req, 4), "dn_net": round(_d_net, 4), "dn_req": round(_d_req, 4)}
        return {"action": "HOLD", "reason": "ev_exit_no_book", "size": 0, "token_id": "", "limit": 0, "order_side": "SELL"}

    if sec_remaining < 35 and abs(float(z)) < 0.9 and uncertainty > 0.85:
        if A > B and ask_dn < 0.99 and ask_dn > 0.01: return {"action": "HEDGE", "reason": "pin_risk_balance", "token_id": DOWN_TOKEN_ID, "order_side": "BUY", "size": max(1.0, math.floor((A - B) * 0.5)), "limit": round(min(0.99, ask_dn + 0.01), 2)}
        if B > A and ask_up < 0.99 and ask_up > 0.01: return {"action": "HEDGE", "reason": "pin_risk_balance", "token_id": UP_TOKEN_ID, "order_side": "BUY", "size": max(1.0, math.floor((B - A) * 0.5)), "limit": round(min(0.99, ask_up + 0.01), 2)}

    return {"action": "HOLD", "reason": "ev_hold", "size": 0, "token_id": "", "limit": 0, "order_side": "SELL", "ev_hold": round(EV_hold, 4), "ev_exit": round(EV_exit, 4)}

def maybe_request_flip(ts_ms: int, p_cone: float, z: float, T_sec: float, up_snap, dn_snap):
    total_inv = POS_UP.inventory + POS_DOWN.inventory
    if total_inv <= 0: return False, []

    cur_side = "UP" if POS_UP.inventory >= POS_DOWN.inventory else "DOWN"
    model_side = "UP" if p_cone >= 0.5 else "DOWN"
    if model_side == cur_side: return False, []

    try:
        dec = IADL.gate(ts_ms=ts_ms, portfolio=PORTFOLIO, proposed_side=model_side, z=float(z), p_cone=float(p_cone), T_sec=float(T_sec), up_bid=float(up_snap.best_bid), up_ask=float(up_snap.best_ask), dn_bid=float(dn_snap.best_bid), dn_ask=float(dn_snap.best_ask), debug_in={"reason": "FLIP_CHECK"})
        if dec.kind not in (DecisionType.CLOSE_THEN_REVERSE, DecisionType.UNWIND_STRADDLE): return False, []
    except Exception as e: return False, []

    if cur_side == "UP": sell_tid, sell_qty, sell_bid = UP_TOKEN_ID, float(POS_UP.inventory), float(up_snap.best_bid)
    else: sell_tid, sell_qty, sell_bid = DOWN_TOKEN_ID, float(POS_DOWN.inventory), float(dn_snap.best_bid)

    if sell_qty <= 0 or sell_bid <= 0.01: return False, []

    sell_entry = float(POS_UP.avg_entry_price) if cur_side == "UP" else float(POS_DOWN.avg_entry_price)
    flip_ok, net_bid, req_bid = early_sell_profit_gate(sec_remaining=T_sec, bid=sell_bid, entry_price=sell_entry, p_cone=float(p_cone), side=cur_side, T_entry=max(1.0, 300.0 - T_sec))
    if not flip_ok: return False, []

    sell_limit = round(max(0.01, sell_bid - 0.01), 2)
    if model_side == "UP": buy_tok, buy_ask = UP_TOKEN_ID, float(up_snap.best_ask)
    else: buy_tok, buy_ask = DOWN_TOKEN_ID, float(dn_snap.best_ask)

    buy_limit = round(min(0.99, buy_ask + 0.01), 2)
    PENDING_FLIP_INTENT.update({"active": True, "buy_token_id": buy_tok, "buy_side": model_side, "buy_limit": buy_limit, "buy_size": sell_qty, "expires_ms": ts_ms + 4000})
    return True, [{"token_side": cur_side, "token_id": sell_tid, "qty": sell_qty, "limit_price": sell_limit}]


# ════════════════════════════════════════════════════════════════════════════
# DASHBOARD
# ════════════════════════════════════════════════════════════════════════════

async def dashboard_task() -> None:
    while True:
        _pp = get_portfolio_pos()
        src = LATEST_DEBUG 
        p, z_val, edge, side, reason = src.get("p_cone", np.nan), src.get("z", np.nan), src.get("edge", 0.0), src.get("side", "-"), src.get("reason", "Wait")
        ora_px, ora_src, ora_age = get_best_oracle_price()
        ora_s = f"${ora_px:.2f}({ora_src},{ora_age/1000:.0f}s)" if np.isfinite(ora_px) else "---"
        btc_s = f"${STATE.btc_price:.2f}" if not np.isnan(STATE.btc_price) else "---"
        rtds_s = f"${RTDS.price:.2f}" if RTDS.is_fresh(RTDS_FRESH_MS) else "---"
        strike_s = f"${STATE.open_price:.2f}" if not np.isnan(STATE.open_price) else "---"
        rem_s = f"{STATE.sec_remaining:.0f}s" if not np.isnan(STATE.sec_remaining) else "---"
        pos_str = f"[INV:{_pp.dominant_side} U={_pp.up:.0f} D={_pp.dn:.0f}]" if _pp.total > 0 else ""
        gate = "POSITION_OPEN" if _pp.total > 0 else reason
        cb_str = " [CB:PAUSED]" if CIRCUIT_BREAKER_ACTIVE else ""

        try:
            sys.stdout.write(f"\r\033[K[Live] ORA:{ora_s} | CB:{btc_s} | CL:{rtds_s} | K:{strike_s}({STATE.strike_type}) | T:{rem_s} | sig:{STATE.sigma_1m:.4f}(w={STATE.sigma_w:.2f}) | p:{p:.3f} z:{z_val:.2f} e:{edge:.4f} | PnL:{SESSION_PNL:+.2f}{cb_str} | ${WINDOW_BANKROLL:.0f}({'U' + str(int(_pp.up)) if _pp.up > 0 else ''}{'D' + str(int(_pp.dn)) if _pp.dn > 0 else ''}) => {side} {gate} {pos_str}")
            sys.stdout.flush()
        except UnicodeEncodeError: pass
        await asyncio.sleep(1.0)


# ════════════════════════════════════════════════════════════════════════════
# BRAIN LOOP
# ════════════════════════════════════════════════════════════════════════════

async def brain_loop(eq: asyncio.Queue) -> None:
    global LATEST_DEBUG, LAST_FIRE_SNAPSHOT
    global REST_SEED_INFLIGHT, LAST_REST_SEED_MS
    global LAST_STALE_BOOK_LOG_MS, LAST_NON_WS_BOOK_LOG_MS
    global WINDOW_OPEN_MS, FIRST_REAL_BOOK_MS, LIQUIDITY_TIMEOUT_THIS_WINDOW
    global FLOW_REVERSAL_LAST_TS
    global TRADED_UP_THIS_WINDOW, TRADED_DN_THIS_WINDOW, TRADES_THIS_WINDOW
    global LAST_REST_SEED_HAD_QUOTES, CIRCUIT_BREAKER_ACTIVE
    global DAY_KILL_ACTIVE, LATE_SNIPER_SPENT

    logger.info("Brain loop operational.")
    _last_status_log_ms = 0

    while True:
        await asyncio.sleep(0.01)
        _now = ms_now()

        maint = EXEC_FSM.maybe_tick(_now)
        if maint:
            for _m in maint:
                await eq.put(_m)

        if _now - _last_status_log_ms >= 10_000:
            _last_status_log_ms = _now
            _up_snap, _dn_snap = BOOK_CACHE.get(UP_TOKEN_ID), BOOK_CACHE.get(DOWN_TOKEN_ID)
            logger.info(
                f"BRAIN: reason={LATEST_DEBUG.get('reason', '?')} | regime={REGIME.label} | "
                f"flow={FLOW.imbalance(up_price=_up_snap.best_bid if _up_snap else 0.5, down_price=_dn_snap.best_bid if _dn_snap else 0.5):.2f}({int(FLOW.trade_velocity(window_s=30.0) * 30)}fills) | "
                f"oracle={LATEST_DEBUG.get('oracle_source', '?')}(age={RTDS.age_ms()}ms,n={RTDS.updates}) | "
                f"btc_age={_now - STATE.btc_ts_ms}ms | strike={STATE.open_price:.2f}({STATE.strike_type}) | "
                f"T={STATE.sec_remaining:.0f}s | sig={STATE.sigma_1m:.5f} | "
                f"UP={f'{_up_snap.best_bid:.2f}/{_up_snap.best_ask:.2f}' if _up_snap else '?/?'}({_up_snap.source if _up_snap else 'none'},{(_now - _up_snap.last_update) if _up_snap else 999999}ms) "
                f"DN={f'{_dn_snap.best_bid:.2f}/{_dn_snap.best_ask:.2f}' if _dn_snap else '?/?'}({_dn_snap.source if _dn_snap else 'none'},{(_now - _dn_snap.last_update) if _dn_snap else 999999}ms) | "
                f"pos={'INV:' + ('UP' if POS_UP.inventory >= POS_DOWN.inventory else 'DOWN') if (POS_UP.inventory + POS_DOWN.inventory) > 0 else 'none'}"
            )

        if CIRCUIT_BREAKER_ACTIVE:
            if ms_now() >= CIRCUIT_BREAKER_UNTIL: CIRCUIT_BREAKER_ACTIVE = False
            else:
                LATEST_DEBUG = {"reason": "CIRCUIT_BREAKER"}
                continue

        oracle_px, oracle_src, oracle_age = get_best_oracle_price()
        LATEST_DEBUG = {"reason": "Wait", "p_cone": np.nan, "z": np.nan, "edge": 0.0, "side": "-", "oracle_source": oracle_src}

        if not hasattr(brain_loop, "_last_diff_log_ms"): brain_loop._last_diff_log_ms = 0
        if (_now - brain_loop._last_diff_log_ms >= 30_000 and RTDS.is_fresh(60_000) and STATE.btc_ts_ms > 0 and not np.isnan(STATE.btc_price)):
            brain_loop._last_diff_log_ms = _now
            _exch_mid = STATE.btc_price
            if STATE.cb_ts_ms > 0 and not np.isnan(STATE.cb_price) and (_now - STATE.cb_ts_ms) < 10_000:
                _exch_mid = (STATE.btc_price + STATE.cb_price) / 2.0
            _oracle_delta = abs(RTDS.price - _exch_mid)
            logger.info(f"ORACLE_DIFF: rtds=${RTDS.price:.2f} exchange=${_exch_mid:.2f} delta={RTDS.price - _exch_mid:+.2f} | using={oracle_src}")
            # ── Oracle divergence circuit breaker ──
            # If RTDS diverges > $50 from exchange feeds, something is very wrong.
            # Halt trading for 30s to avoid phantom-edge trades.
            if _oracle_delta > 50.0:
                logger.warning(
                    f"ORACLE_DIVERGENCE_HALT: RTDS-exchange delta=${_oracle_delta:.1f} > $50 "
                    f"— halting entries for 30s (phantom edge risk)")
                LATEST_DEBUG["reason"] = "ORACLE_DIVERGENCE"
                LATEST_DEBUG["oracle_delta"] = round(_oracle_delta, 1)
                # Don't set full CIRCUIT_BREAKER (that blocks exits too).
                # Instead set a soft flag that blocks new entries only.
                if not hasattr(brain_loop, "_oracle_halt_until"):
                    brain_loop._oracle_halt_until = 0
                brain_loop._oracle_halt_until = _now + 30_000

        # ── Oracle divergence soft halt (entries only, exits still work) ──
        if hasattr(brain_loop, "_oracle_halt_until") and _now < brain_loop._oracle_halt_until:
            LATEST_DEBUG["reason"] = "ORACLE_DIVERGENCE_HALT"
            continue

        if RTDS.recv_ts_ms > 0: STRIKE_CAPTURE.feed(RTDS.price, RTDS.recv_ts_ms)

        rp = getattr(brain_loop, '_last_rp', None)
        if (np.isfinite(oracle_px) and not np.isnan(STATE.open_price) and STATE.sec_remaining > 0):
            _prev_oracle = LATEST_DEBUG.get("_prev_oracle_px", oracle_px)
            rp = REGIME.update(sigma_eff=STATE.sigma_1m, delta_sign=1 if oracle_px > _prev_oracle else (-1 if oracle_px < _prev_oracle else 0), z=float(LATEST_DEBUG.get("z", 0.0)), sigma_fast=STATE.sigma_fast if hasattr(STATE, 'sigma_fast') else STATE.sigma_1m, sigma_slow=STATE.sigma_slow if hasattr(STATE, 'sigma_slow') else STATE.sigma_1m, spread=float(LATEST_DEBUG.get("spread_max", 0.01)))
            LATEST_DEBUG["regime"] = REGIME.label

            _up_for_ofi, _dn_for_ofi = BOOK_CACHE.get(UP_TOKEN_ID), BOOK_CACHE.get(DOWN_TOKEN_ID)
            _ofi = FLOW.imbalance(up_price=_up_for_ofi.best_bid, down_price=_dn_for_ofi.best_bid) if (_up_for_ofi and _dn_for_ofi and _up_for_ofi.best_bid > 0 and _dn_for_ofi.best_bid > 0) else 0.0
            mom_regime = MOMENTUM.update(
                ts_ms=ms_now(),
                z=float(LATEST_DEBUG.get("z", 0.0)),
                ofi=_ofi,
                price=oracle_px,
                jump_regime=BIPOWER.jump_regime
            )

            LATEST_DEBUG["mom_regime"] = mom_regime
            LATEST_DEBUG.update(MOMENTUM.status_dict())
            
            VWAP.feed(oracle_px)
            LATEST_DEBUG.update(VWAP.status_dict())
            LATEST_DEBUG.update(SPRT.status_dict())

            if _prev_oracle > 0 and oracle_px > 0:
                r_t = math.log(oracle_px / _prev_oracle)
                if JUMP_DETECTOR.update(r_t, STATE.sigma_slow if hasattr(STATE, 'sigma_slow') else STATE.sigma_1m): LATEST_DEBUG["jump_detected"] = True
                BIPOWER.feed(r_t)
                LATEST_DEBUG.update(BIPOWER.status_dict())
            LATEST_DEBUG["_oracle_jump"] = abs(oracle_px - _prev_oracle) if _prev_oracle > 0 else 0.0
            LATEST_DEBUG["_prev_oracle_px"] = oracle_px

            # ── MRSE: Cache regime actuation parameters for fast brain + decide_edge ──
            LATEST_DEBUG["regime_min_z"] = float(REGIME.current_params.min_z)
            LATEST_DEBUG["regime_size_mult"] = float(REGIME.current_params.size_multiplier)
            LATEST_DEBUG["regime_ev_mult"] = float(REGIME.current_params.min_ev_multiplier)
            LATEST_DEBUG["regime_kelly_mult"] = float(REGIME.current_params.kelly_multiplier)
            LATEST_DEBUG["regime_drift_ok"] = bool(REGIME.current_params.drift_enabled)
            LATEST_DEBUG["mom_z_cont"] = float(MOMENTUM.z_multiplier(True))    # 0.70 in MOM
            LATEST_DEBUG["mom_z_rev"] = float(MOMENTUM.z_multiplier(False))    # 1.50 in MOM
            LATEST_DEBUG["mom_kelly"] = float(MOMENTUM.kelly_multiplier)
            LATEST_DEBUG["mom_dir"] = int(MOMENTUM.mom_direction)
            LATEST_DEBUG["bipower_kelly"] = float(BIPOWER.kelly_multiplier)
            _T_eg = float(STATE.sec_remaining) if not np.isnan(STATE.sec_remaining) else 999.0
            _endgame_active = _T_eg < 60 and float(STATE.sigma_1m) > 0.0020
            LATEST_DEBUG["endgame_active"] = _endgame_active

            p, z = cone_p_and_z(oracle_px, STATE.open_price, STATE.sec_remaining, STATE.sigma_1m, calibration_alpha=rp.calibration_alpha)
            # Smooth p_cone to stabilize edge across micro-ticks
            p = P_SMOOTH.update(p)
            LATEST_DEBUG.update({"p_cone": p, "z": z})
            brain_loop._last_rp = rp

        up_snap, dn_snap = BOOK_CACHE.get(UP_TOKEN_ID), BOOK_CACHE.get(DOWN_TOKEN_ID)

        if not up_snap or not BOOK_CACHE.is_fresh(UP_TOKEN_ID, 800):
            try: await asyncio.get_running_loop().run_in_executor(None, _seed_book_from_rest); up_snap = BOOK_CACHE.get(UP_TOKEN_ID)
            except Exception: pass
        if not dn_snap or not BOOK_CACHE.is_fresh(DOWN_TOKEN_ID, 800):
            try: await asyncio.get_running_loop().run_in_executor(None, _seed_book_from_rest); dn_snap = BOOK_CACHE.get(DOWN_TOKEN_ID)
            except Exception: pass

        if not up_snap or not dn_snap: LATEST_DEBUG["reason"] = "WAITING_FOR_BOOK"; continue

        # ── PREVENT TRADING DEAD LATE-JOINED WINDOWS ──
        # If we joined a window with T < 60s and never saw a real book,
        # the book is likely junk for the remainder. Don't waste capital.
        if STATE.sec_remaining < 60 and FIRST_REAL_BOOK_MS == 0:
            LATEST_DEBUG["reason"] = "LATE_JOIN_SKIP"
            continue

        # Skip placeholder books — not a real market state.
        # Only skip if BOTH sides are placeholder. One side waking up first
        # is normal in Polymarket 5-min markets — those are tradeable.
        # Change 2: Depth override — prices near 0.02/0.98 but with real depth,
        # tight spread, and fresh book are NOT placeholders.
        def _is_placeholder(s):
            if s.best_bid > 0.02 or s.best_ask < 0.98:
                return False   # prices clearly not placeholder
            # Prices look placeholder — check for depth override
            _ph_depth = float(s.bid_size + s.ask_size)
            _ph_spread = float(s.best_ask - s.best_bid)
            _ph_age = int(ms_now()) - s.last_update if hasattr(s, "last_update") else 9999
            if _ph_depth >= 50 and _ph_spread <= 0.03 and _ph_age <= 300:
                return False   # real liquidity behind placeholder-ish prices
            return True
        _up_placeholder = _is_placeholder(up_snap)
        _dn_placeholder = _is_placeholder(dn_snap)
        if _up_placeholder and _dn_placeholder:
            LATEST_DEBUG["reason"] = "BOOK_PLACEHOLDER"
            continue
        # Diagnostic flag for half-placeholder markets
        _half_placeholder = _up_placeholder != _dn_placeholder
        if _half_placeholder:
            LATEST_DEBUG["half_placeholder"] = True

        # Skip thin/fake books that look real but have no depth.
        # Change 1: In half-placeholder mode, only require depth on the real side
        # + parity sanity (real_ask + placeholder_ask ≤ 1.03).
        _up_depth = float(up_snap.bid_size + up_snap.ask_size)
        _dn_depth = float(dn_snap.bid_size + dn_snap.ask_size)
        if _half_placeholder:
            _real_snap = dn_snap if _up_placeholder else up_snap
            _ph_snap = up_snap if _up_placeholder else dn_snap
            _real_depth = _dn_depth if _up_placeholder else _up_depth
            # Use derived complement for parity — raw placeholder ask is 0.99/1.00
            # which always fails. Derived = 1.0 - real_bid gives a meaningful check.
            _derived_ph_ask = 1.0 - float(_real_snap.best_bid)
            _parity_sum = float(_real_snap.best_ask) + _derived_ph_ask
            _real_spread = float(_real_snap.best_ask - _real_snap.best_bid)
            _half_ph_side = "DOWN" if _up_placeholder else "UP"
            if _real_depth < 20 or _parity_sum > 1.04 or _real_spread > 0.06:
                logger.debug(
                    f"HALF_PH_CHECK: side={_half_ph_side} FAIL "
                    f"real_bid={float(_real_snap.best_bid):.2f} real_ask={float(_real_snap.best_ask):.2f} "
                    f"derived_ask={_derived_ph_ask:.2f} parity={_parity_sum:.3f} "
                    f"spread={_real_spread:.3f} depth={_real_depth:.0f}")
                LATEST_DEBUG["reason"] = "HALF_PH_FAIL"
                continue
            logger.info(
                f"HALF_PH_CHECK: side={_half_ph_side} PASS "
                f"real_bid={float(_real_snap.best_bid):.2f} real_ask={float(_real_snap.best_ask):.2f} "
                f"derived_ask={_derived_ph_ask:.2f} parity={_parity_sum:.3f} "
                f"spread={_real_spread:.3f} depth={_real_depth:.0f}")
            LATEST_DEBUG["half_ph_tradable"] = True
            LATEST_DEBUG["half_ph_side"] = _half_ph_side
            LATEST_DEBUG["half_ph_parity"] = round(_parity_sum, 3)
        else:
            if _up_depth < 20 or _dn_depth < 20:
                LATEST_DEBUG["reason"] = "LOW_LIQUIDITY"
                continue

        if STATE.trading_suspended: LATEST_DEBUG["reason"] = "WS_SUSPENDED"; continue
        if is_rate_limited(): LATEST_DEBUG["reason"] = "RATE_LIMITED"; continue
        if np.isnan(oracle_px) or np.isnan(STATE.open_price) or np.isnan(STATE.sec_remaining): LATEST_DEBUG["reason"] = "MISSING_DATA"; continue
        if STATE.strike_type not in ("OFFICIAL", "CANDLE", "RTDS"): LATEST_DEBUG["reason"] = "WAITING_FOR_STRIKE"; continue

        p_preview = LATEST_DEBUG.get("p_cone", np.nan)
        if np.isfinite(p_preview):
            ua, da = up_snap.best_ask, dn_snap.best_ask
            if np.isfinite(ua) and np.isfinite(da):
                eu, ed = p_preview - ua - fee_per_share(ua), (1-p_preview) - da - fee_per_share(da)
                LATEST_DEBUG.update({"side": "UP", "edge": float(eu)} if eu >= ed else {"side": "DOWN", "edge": float(ed)})

        now_ms_val = ms_now()
        eff_max_age = REST_SEED_EMPTY_COOLDOWN_MS + 5000 if not LAST_REST_SEED_HAD_QUOTES else POLY_BOOK_MAX_AGE_MS
        oldest = max(now_ms_val - up_snap.last_update, now_ms_val - dn_snap.last_update)
        if oldest >= max(0, eff_max_age - POLY_BOOK_RESEED_AHEAD_MS) and not REST_SEED_INFLIGHT and (now_ms_val - LAST_REST_SEED_MS >= (REST_SEED_COOLDOWN_MS if LAST_REST_SEED_HAD_QUOTES else REST_SEED_EMPTY_COOLDOWN_MS)):
            REST_SEED_INFLIGHT = True
            LAST_REST_SEED_MS = now_ms_val
            await asyncio.get_running_loop().run_in_executor(None, _seed_book_from_rest_with_reset)

        if oldest >= eff_max_age: LATEST_DEBUG["reason"] = "STALE_POLY_BOOK"; continue

        up_sp, dn_sp = up_snap.best_ask - up_snap.best_bid, dn_snap.best_ask - dn_snap.best_bid
        TAIL_RISK.feed_spread(max(up_sp, dn_sp))

        if not hasattr(brain_loop, "_last_good_up"): brain_loop._last_good_up, brain_loop._last_good_dn = None, None
        if not (up_snap.best_bid <= 0.02 and up_snap.best_ask >= 0.98): brain_loop._last_good_up = up_snap
        elif brain_loop._last_good_up is not None: up_snap, up_sp = brain_loop._last_good_up, brain_loop._last_good_up.best_ask - brain_loop._last_good_up.best_bid
        if not (dn_snap.best_bid <= 0.02 and dn_snap.best_ask >= 0.98): brain_loop._last_good_dn = dn_snap
        elif brain_loop._last_good_dn is not None: dn_snap, dn_sp = brain_loop._last_good_dn, brain_loop._last_good_dn.best_ask - brain_loop._last_good_dn.best_bid

        if (up_snap.best_bid <= 0 and up_snap.best_ask >= 1.0) and (dn_snap.best_bid <= 0 and dn_snap.best_ask >= 1.0):
            LATEST_DEBUG["reason"] = "EMPTY_BOOK"; continue

        up_mid, dn_mid = (up_snap.best_bid + up_snap.best_ask) / 2, (dn_snap.best_bid + dn_snap.best_ask) / 2
        if (up_mid >= 0.93 and dn_mid <= 0.07) or (dn_mid >= 0.93 and up_mid <= 0.07):
            LATEST_DEBUG["reason"] = "MARKET_DECIDED"; continue

        if FIRST_REAL_BOOK_MS == 0 and WINDOW_OPEN_MS > 0: FIRST_REAL_BOOK_MS = now_ms_val
        if oracle_age > BTC_FEED_MAX_AGE_MS * 5: LATEST_DEBUG["reason"] = "ALL_FEEDS_STALE"; continue

        pos = get_portfolio_pos()
        if pos.total > 0:
            _surv_oracle = RTDS.price if RTDS.is_fresh(RTDS_FRESH_MS) else STATE.btc_price
            if (np.isfinite(_surv_oracle) and _surv_oracle > 0 and np.isfinite(STATE.open_price) and STATE.open_price > 0 and STATE.sec_remaining > 0 and STATE.sigma_1m > 0):
                _rp_surv = getattr(brain_loop, '_last_rp', None)
                p_surv, z_surv = cone_p_and_z(_surv_oracle, STATE.open_price, STATE.sec_remaining, STATE.sigma_1m, calibration_alpha=_rp_surv.calibration_alpha if _rp_surv else 1.0)
            else: p_surv, z_surv = float(LATEST_DEBUG.get("p_cone", 0.5) or 0.5), float(LATEST_DEBUG.get("z", 0.0) or 0.0)
            LATEST_DEBUG["p_cone"], LATEST_DEBUG["z"] = p_surv, z_surv

            _u_snap, _d_snap = BOOK_CACHE.get(UP_TOKEN_ID), BOOK_CACHE.get(DOWN_TOKEN_ID)
            _regime_lbl = REGIME.label if REGIME else "NORMAL"

            for _pm_side, _pm_pos, _pm_tid, _pm_snap, _pm_entry in [("UP", POS_UP, UP_TOKEN_ID, _u_snap, pos.avg_cost_up), ("DOWN", POS_DOWN, DOWN_TOKEN_ID, _d_snap, pos.avg_cost_dn)]:
                if _pm_pos.inventory <= 0 or _pm_snap is None or _pm_snap.best_bid <= 0.01: continue
                _pm_bid, _pm_spread = float(_pm_snap.best_bid), max(0.0, float(_pm_snap.best_ask) - float(_pm_snap.best_bid))
                
                _pm_dec = POS_MONITOR.evaluate(
                    side=_pm_side, entry_price=_pm_entry, bid=_pm_bid, p_cone=p_surv, T_sec=STATE.sec_remaining, sigma_1m=STATE.sigma_1m, regime=_regime_lbl, spread=_pm_spread, now_ms=now_ms_val,
                    edge_entry=float(ENTRY_EDGE.get(_pm_side, 0.0)), edge_now=float(edge_now_for_position(_pm_side, p_surv, float(_u_snap.best_bid) if _u_snap else 0.0, float(_d_snap.best_bid) if _d_snap else 0.0, fee_fn=fee_per_share)),
                    z_ema_now=float(LATEST_DEBUG.get("z_ema", z_surv) or z_surv), flow_centered=float(LATEST_DEBUG.get("flow_centered", 0.0) or 0.0), entry_ts_ms=int(ENTRY_TS_MS.get(_pm_side, 0)),
                    fee_fn=fee_per_share,
                )

                # ── Unwind Controller state update (per-side) ──
                _leg_unwind = UNWIND_CTRLS[_pm_side]
                _unwind_state = _leg_unwind.update(
                    now_ms=now_ms_val,
                    inventory=float(_pm_pos.inventory),
                    urgency=float(_pm_dec.exit_urgency),
                    profit_per_share=float(_pm_dec.profit),
                    ev_sell=float(_pm_dec.sell_ev),
                    ev_hold=float(_pm_dec.hold_ev),
                    spread=_pm_spread,
                    best_bid=_pm_bid,
                    time_remaining=float(STATE.sec_remaining),
                    z=float(z_surv),
                    regime=_regime_lbl,
                    p_side=p_surv if _pm_side == "UP" else (1.0 - p_surv),
                    side=_pm_side,
                    flow_centered=float(LATEST_DEBUG.get("flow_centered", 0.0) or 0.0),
                    best_ask=float(_pm_snap.best_ask) if _pm_snap else 1.0,
                )
                LATEST_DEBUG[f"unwind_state_{_pm_side}"] = _unwind_state
                LATEST_DEBUG[f"book_sane_{_pm_side}"] = _leg_unwind._book_sane
                LATEST_DEBUG[f"thesis_broken_{_pm_side}"] = _leg_unwind._thesis_broken
                LATEST_DEBUG[f"thesis_raw_{_pm_side}"] = _leg_unwind._thesis_broken_raw
                LATEST_DEBUG[f"thesis_streak_{_pm_side}"] = _leg_unwind._thesis_broken_streak

                # ── MRSE: Momentum exit — entered during MOM, now MOM ended ──
                _entry_mom = ENTRY_MOM_REGIME.get(_pm_side, "")
                if (_entry_mom == "MOM"
                    and str(getattr(MOMENTUM, "regime", "MR")) != "MOM"
                    and _leg_unwind.state == "HOLDING"
                    and (abs(z_surv) < 0.3
                         or ((_pm_side == "UP" and int(LATEST_DEBUG.get("mom_dir", 0)) < 0)
                             or (_pm_side == "DOWN" and int(LATEST_DEBUG.get("mom_dir", 0)) > 0)))):
                    _leg_unwind.state = "UNWINDING"
                    _leg_unwind._thesis_broken = True
                    ENTRY_MOM_REGIME[_pm_side] = ""  # Clear so we don't re-trigger
                    logger.info(
                        f"MOMENTUM_EXIT: {_pm_side} entered during MOM, "
                        f"now regime={getattr(MOMENTUM, 'regime', '?')} "
                        f"|z|={abs(z_surv):.2f} — triggering unwind"
                    )

                # Dust suppression: skip all actions if inventory is dust
                if _leg_unwind.suppress_actions(float(_pm_pos.inventory)):
                    continue

                _STOP_LOSS_REASONS = {"prob_stop_loss", "endgame_strong_loss", "trailing_stop", "endgame_gamma_exit", "gamma_danger", "sis_exit"}
                _is_stop_loss = _pm_dec.reason in _STOP_LOSS_REASONS
                
                if _pm_dec.action == "SELL" and not SIMULATION_MODE and ((not EXEC_LOCKED) or _is_stop_loss):
                    _spine = SPINE_UP if _pm_side == "UP" else SPINE_DN
                    _opp_side = "DOWN" if _pm_side == "UP" else "UP"
                    _opp_snap = _d_snap if _pm_side == "UP" else _u_snap
                    _opp_tid = DOWN_TOKEN_ID if _pm_side == "UP" else UP_TOKEN_ID

                    features = Features(
                        now_ms=now_ms_val,
                        price_binance=float(STATE.btc_price or 0.0),
                        price_coinbase=float(STATE.cb_price or 0.0),
                        price_rtds=float(RTDS.price or 0.0),
                        rtds_age_ms=int(ms_now() - RTDS.recv_ts_ms) if RTDS.recv_ts_ms > 0 else 999999,
                        T_sec=float(STATE.sec_remaining),
                        bid=float(_pm_snap.best_bid),
                        ask=float(_pm_snap.best_ask),
                        spread=float(_pm_snap.best_ask - _pm_snap.best_bid),
                        depth=float(_pm_snap.bid_size + _pm_snap.ask_size),
                        bid_depth_1=float(_pm_snap.bid_size),
                        ask_depth_1=float(_pm_snap.ask_size),
                        quote_age_ms=float(LATEST_DEBUG.get("toxic_quote_age_ms", 999)),
                        quote_updates_per_s=float(LATEST_DEBUG.get("toxic_updates_1s", 0)),
                        best_price_changed=True,
                        z=float(z_surv),
                        p_cone=float(p_surv),
                        sigma_1m=float(STATE.sigma_1m),
                        regime=str(_regime_lbl),
                        p_update=float(LATEST_DEBUG.get("p_update", 0.0) or 0.0),
                        oracle_gamma=float(LATEST_DEBUG.get("oracle_gamma", 0.0) or 0.0),
                        oracle_posture=str(LATEST_DEBUG.get("oracle_posture", "MAKER") or "MAKER"),
                        flow=float(LATEST_DEBUG.get("flow_centered", 0.0) or 0.0),
                        flow_accel=float(LATEST_DEBUG.get("flow_accel", 0.0) or 0.0),
                        side=_pm_side,
                        token_id=_pm_tid,
                        inventory=float(_pm_pos.inventory),
                        available_qty=float(max(0.0, float(_pm_pos.inventory) - IN_FLIGHT_QTY.get(_pm_side, 0.0))),
                        in_flight=float(IN_FLIGHT_QTY.get(_pm_side, 0.0)),
                        entry_price=float(_pm_entry),
                        thesis_broken=bool(_leg_unwind._thesis_broken),
                        book_sane=bool(_leg_unwind._book_sane),
                        unwind_state=str(_unwind_state),
                        sis_urgency=float(_pm_dec.exit_urgency or 0.0),
                        sis_frac=float(_pm_dec.exit_frac or 0.0),
                        sis_offset=float(_pm_dec.exit_offset or 0.0),
                        exit_reason=str(_pm_dec.reason or ""),
                        opp_best_ask=float(_opp_snap.best_ask) if _opp_snap else 1.0,
                        opp_token_id=str(_opp_tid),
                    )

                    decision = _spine.decide(features)

                    if decision and not SIMULATION_MODE:
                        # Spine has its own internal state machine, exit locks, and
                        # debouncing — does not need the global EXEC_LOCKED gate.
                        # EXEC_FSM handles dedup via active_intent.
                        req = EXEC_FSM.request(decision, now_ms_val)
                        if req:
                            await eq.put(req)

                            if decision.action == "SELL":
                                IN_FLIGHT_QTY[decision.side] = IN_FLIGHT_QTY.get(decision.side, 0.0) + float(decision.size)
                                IN_FLIGHT_TS[decision.side] = ms_now()

                            if decision.mode == "synthetic_exit":
                                IN_FLIGHT_QTY[decision.side] = IN_FLIGHT_QTY.get(decision.side, 0.0) + float(decision.size)
                                IN_FLIGHT_TS[decision.side] = ms_now()
                                _exit_side = decision.debug.get("exit_side")
                                if _exit_side in ("UP", "DOWN"):
                                    IN_FLIGHT_QTY[_exit_side] = IN_FLIGHT_QTY.get(_exit_side, 0.0) + float(decision.size)
                                    IN_FLIGHT_TS[_exit_side] = ms_now()

                            LATEST_DEBUG["spine_reason"] = decision.reason
                            LATEST_DEBUG["spine_mode"] = decision.mode
                            LATEST_DEBUG["spine_action"] = decision.action
                            brain_loop._last_survival_ms = now_ms_val
                            break

            flow_now = FLOW.imbalance(up_price=_u_snap.best_bid if _u_snap else 0.5, down_price=_d_snap.best_bid if _d_snap else 0.5)
            _flow_against = ((pos.dominant_side == "UP" and flow_now < -0.70) or (pos.dominant_side == "DOWN" and flow_now > 0.70)) and pos.total > 0
            if _flow_against and now_ms_val - FLOW_REVERSAL_LAST_TS > FLOW_REVERSAL_COOLDOWN_MS:
                FLOW_REVERSAL_LAST_TS = now_ms_val
                logger.warning(f"FLOW REVERSAL: side={pos.dominant_side} but flow={flow_now:.2f} — triggering early exit")
                LATEST_DEBUG["reason"] = "SURV_FLOW_REVERSAL"
                if not SIMULATION_MODE:
                    _fr_side, _fr_tid, _fr_inv, _fr_snap = pos.dominant_side, UP_TOKEN_ID if pos.dominant_side == "UP" else DOWN_TOKEN_ID, pos.up if pos.dominant_side == "UP" else pos.dn, _u_snap if pos.dominant_side == "UP" else _d_snap
                    if _fr_snap and _fr_snap.best_bid > 0.01 and _fr_inv > 0:
                        await eq.put({"action": "ORDER", "side": _fr_side, "token_id": _fr_tid, "price": round(max(0.01, _fr_snap.best_bid - 0.01), 2), "size": float(_fr_inv), "order_side": "SELL", "mode": "exit", "edge": 0.0, "p_cone": p_surv, "z": z_surv, "sigma_1m": STATE.sigma_1m, "signal_bid": float(_fr_snap.best_bid), "signal_ask": float(_fr_snap.best_ask)})
                        brain_loop._last_survival_ms = now_ms_val
                        continue

            if not hasattr(brain_loop, "_last_survival_ms"): brain_loop._last_survival_ms = 0
            if now_ms_val - brain_loop._last_survival_ms < 900: LATEST_DEBUG["reason"] = "POSITION_OPEN"; continue

            flip_ok, flip_sells = maybe_request_flip(ms_now(), p_surv, z_surv, STATE.sec_remaining, up_snap, dn_snap)
            if flip_ok and not SIMULATION_MODE:
                for op in flip_sells: await eq.put({"action": "ORDER", "side": op["token_side"], "token_id": op["token_id"], "price": round(float(op["limit_price"]), 2), "size": float(op["qty"]), "order_side": "SELL", "mode": "close", "edge": 0.0, "p_cone": p_surv, "z": z_surv, "sigma_1m": STATE.sigma_1m})
                LATEST_DEBUG["reason"] = "SURV_FLIP_SELL"
                brain_loop._last_survival_ms = now_ms_val
                continue

            _dom_side = pos.dominant_side
            _dom_unwind = UNWIND_CTRLS[_dom_side] if _dom_side else None

            if _dom_unwind and _dom_unwind.allow_survival():
                sv = survival_decide_portfolio(p_up=p_surv, z=z_surv, sec_remaining=STATE.sec_remaining, up_snap=up_snap, dn_snap=dn_snap, pos=pos)
                action = sv["action"]
                LATEST_DEBUG.update(sv)
                LATEST_DEBUG["reason"] = f"SURV_{action}"

                if action in ("EXIT", "TRIM", "HEDGE") and not SIMULATION_MODE and sv.get("token_id") and sv.get("size", 0) > 0:
                    # ── Survival action cooldown: prevent trim spam ──
                    if not hasattr(brain_loop, "_surv_last_action_ms"):
                        brain_loop._surv_last_action_ms = {"UP": 0, "DOWN": 0}
                    _surv_side = "UP" if sv["token_id"] == UP_TOKEN_ID else "DOWN"
                    if now_ms_val - brain_loop._surv_last_action_ms[_surv_side] < 2500:
                        LATEST_DEBUG["reason"] = "SURV_COOLDOWN"
                    else:
                        brain_loop._surv_last_action_ms[_surv_side] = now_ms_val
                        logger.info(f"SURVIVAL {action}: {sv['reason']} size={sv['size']} | unwind={_dom_unwind.state}")
                        await eq.put({"action": "ORDER", "side": ("UP" if sv["token_id"] == UP_TOKEN_ID else "DOWN"), "token_id": sv["token_id"], "price": float(sv["limit"]), "size": float(sv["size"]), "order_side": sv["order_side"], "mode": action.lower(), "edge": 0.0, "p_cone": p_surv, "z": z_surv, "sigma_1m": STATE.sigma_1m})
            else:
                LATEST_DEBUG["reason"] = f"SURV_BLOCKED_unwind={_dom_unwind.state if _dom_unwind else 'NONE'}"
            brain_loop._last_survival_ms = now_ms_val
            continue

        if PENDING_FLIP_INTENT.get("active", False):
            if ms_now() > PENDING_FLIP_INTENT["expires_ms"]: PENDING_FLIP_INTENT["active"] = False
            elif abs(portfolio_net_shares()) < 1.0:
                if not SIMULATION_MODE: await eq.put({"action": "ORDER", "side": PENDING_FLIP_INTENT["buy_side"], "token_id": PENDING_FLIP_INTENT["buy_token_id"], "price": float(PENDING_FLIP_INTENT["buy_limit"]), "size": float(PENDING_FLIP_INTENT["buy_size"]), "order_side": "BUY", "edge": 0.0, "p_cone": float(LATEST_DEBUG.get("p_cone", 0.5) or 0.5), "z": float(LATEST_DEBUG.get("z", 0.0) or 0.0), "sigma_1m": STATE.sigma_1m})
                PENDING_FLIP_INTENT["active"] = False

        if pos.total == 0 and PENDING_FLIP.get("active", False):
            if ms_now() > PENDING_FLIP["expires_ms"]: PENDING_FLIP["active"] = False
            elif not SIMULATION_MODE and PENDING_FLIP.get("token_id") and PENDING_FLIP.get("size", 0) > 0:
                await eq.put({"action": "ORDER", "side": PENDING_FLIP["side"], "token_id": PENDING_FLIP["token_id"], "price": float(PENDING_FLIP["limit"]), "size": float(PENDING_FLIP["size"]), "order_side": "BUY", "edge": 0.0, "p_cone": LATEST_DEBUG.get("p_cone", np.nan), "z": LATEST_DEBUG.get("z", np.nan), "sigma_1m": STATE.sigma_1m})
                PENDING_FLIP["active"] = False

        # ── LATE-WINDOW CONVEXITY SNIPER ──
        # High-EV small entries late in window when probability is extremely convex,
        # the move is already underway, and execution is fresh.
        _T_lw = float(STATE.sec_remaining)
        if 12.0 <= _T_lw <= 35.0 and not SIMULATION_MODE:
            _lw_oracle_age = int(oracle_age) if oracle_age is not None else 999999
            _lw_book_age = int(max(now_ms_val - up_snap.last_update, now_ms_val - dn_snap.last_update))
            if _lw_oracle_age <= 500 and _lw_book_age <= 150:
                _lw_up_mid = 0.5 * (up_snap.best_bid + up_snap.best_ask)
                _lw_dn_mid = 0.5 * (dn_snap.best_bid + dn_snap.best_ask)
                if (0.08 < _lw_up_mid < 0.92) and (0.08 < _lw_dn_mid < 0.92):
                    _lw_p = float(LATEST_DEBUG.get("p_cone", 0.5) or 0.5)
                    _lw_z = float(LATEST_DEBUG.get("z", 0.0) or 0.0)
                    _lw_side = "UP" if _lw_p >= 0.5 else "DOWN"
                    _lw_z_abs = abs(_lw_z)
                    _lw_z_ema = abs(float(LATEST_DEBUG.get("z_ema", _lw_z) or _lw_z))
                    _lw_micro_ok = abs(float(LATEST_DEBUG.get("micro_score", 0.0) or 0.0)) >= 0.65

                    # Stricter late threshold: z >= 1.0 AND (strengthening OR micro confirms)
                    if _lw_z_abs >= 1.0 and (_lw_z_abs > _lw_z_ema + 0.15 or _lw_micro_ok):
                        _lw_flow = float(LATEST_DEBUG.get("flow_centered", 0.0) or 0.0)
                        _lw_flow_ok = (_lw_side == "UP" and _lw_flow >= -0.10) or (_lw_side == "DOWN" and _lw_flow <= 0.10)

                        if _lw_flow_ok:
                            _lw_snap = up_snap if _lw_side == "UP" else dn_snap
                            _lw_spread = float(_lw_snap.best_ask - _lw_snap.best_bid)
                            if _lw_spread <= 0.06:
                                _lw_wallet = float(WINDOW_BANKROLL)
                                _lw_budget = _lw_wallet * LATE_SNIPER_RISK_FRAC
                                _lw_room = max(0.0, _lw_budget - LATE_SNIPER_SPENT)

                                if _lw_room > 1.0:
                                    _lw_ask = float(_lw_snap.best_ask)
                                    _lw_size = max(1, int(_lw_room / max(0.01, _lw_ask)))

                                    _lw_edge_target = float(LATEST_DEBUG.get("edge_target", 0.02) or 0.02)
                                    # ── MRSE: Regime min_ev scaling for late-window sniper ──
                                    _lw_min_edge_commit = max(0.005, round(max(0.008, _lw_edge_target * 0.55) * float(REGIME.current_params.min_ev_multiplier), 5))

                                    logger.info(
                                        f"LATE_CONVEXITY_SNIPER: {_lw_side} T={_T_lw:.0f}s "
                                        f"z={_lw_z_abs:.2f} z_ema={_lw_z_ema:.2f} micro={_lw_micro_ok} "
                                        f"spread={_lw_spread:.3f} size={_lw_size} ask={_lw_ask:.2f} "
                                        f"budget_left=${_lw_room:.2f}"
                                    )
                                    await eq.put({
                                        "action": "ORDER",
                                        "side": _lw_side,
                                        "token_id": UP_TOKEN_ID if _lw_side == "UP" else DOWN_TOKEN_ID,
                                        "price": round(_lw_ask, 2),
                                        "size": float(_lw_size),
                                        "order_side": "BUY",
                                        "mode": "late_convexity_sniper",
                                        "min_edge_commit": _lw_min_edge_commit,
                                        "p_cone": float(_lw_p),
                                        "z": float(_lw_z),
                                        "sigma_1m": float(STATE.sigma_1m),
                                        "flow": round(_lw_flow, 3),
                                        "edge": 0.0,
                                    })
                                    LATE_SNIPER_SPENT += (_lw_size * _lw_ask)
                                    LATEST_DEBUG["late_sniper_fired"] = True

        btc_for_edge = oracle_px
        eff_up_bid, eff_up_ask, eff_dn_bid, eff_dn_ask = up_snap.best_bid, up_snap.best_ask, dn_snap.best_bid, dn_snap.best_ask
        implied_up, implied_dn = False, False

        if up_sp > 0.50 and dn_sp <= 0.50: eff_up_bid, eff_up_ask, implied_up = round(1.0 - dn_snap.best_ask, 4), round(1.0 - dn_snap.best_bid, 4), True
        elif dn_sp > 0.50 and up_sp <= 0.50: eff_dn_bid, eff_dn_ask, implied_dn = round(1.0 - up_snap.best_ask, 4), round(1.0 - up_snap.best_bid, 4), True

        # Phantom book guard: skip tick if both books show placeholder prices
        if eff_up_bid <= 0.01 and eff_up_ask >= 0.99 and eff_dn_bid <= 0.01 and eff_dn_ask >= 0.99:
            LATEST_DEBUG["reason"] = "book_not_ready"
            continue

        _pv = PV_TRACKER.update(ts_ms=now_ms_val, z=float(LATEST_DEBUG.get("z", 0.0) or 0.0), T_sec=float(STATE.sec_remaining), up_bid=up_snap.best_bid, up_ask=up_snap.best_ask, up_bid_sz=up_snap.bid_size, up_ask_sz=up_snap.ask_size, dn_bid=dn_snap.best_bid, dn_ask=dn_snap.best_ask, dn_bid_sz=dn_snap.bid_size, dn_ask_sz=dn_snap.ask_size, tv_fast=float(FLOW.trade_velocity(window_s=5.0)), tv_slow=float(FLOW.trade_velocity(window_s=20.0)))
        LATEST_DEBUG.update({"pv": round(_pv["pv"], 3), "pa": round(_pv["pa"], 3), "qc": round(_pv["qc"], 3), "signal_quality": round(_pv["signal_quality"], 3), "pv_confirms": bool(_pv["participation_confirms"]), "ttp_ms": _pv["ttp_ms"], "breakout": bool(_pv["breakout"]), "trap": bool(_pv["trap"])})

        _cb_lead_info = {"anticipation_active": False, "cb_z": 0.0, "cb_z_velocity": 0.0, "direction_agrees": False}
        _cb_has_feed = not np.isnan(STATE.cb_price) and STATE.cb_price > 0
        _cb_feed_price = STATE.cb_price if _cb_has_feed else STATE.btc_price
        if (not np.isnan(_cb_feed_price) and _cb_feed_price > 0 and not np.isnan(STATE.open_price) and STATE.open_price > 0 and STATE.sec_remaining > 0 and STATE.sigma_1m > 0):
            _cb_z = CB_LEAD.compute_cb_z(_cb_feed_price, STATE.open_price, STATE.sec_remaining, STATE.sigma_1m)
            _cb_lead_info = CB_LEAD.update(cb_z=_cb_z, rtds_z=float(LATEST_DEBUG.get("z", 0.0) or 0.0), sec_remaining=STATE.sec_remaining, basis_stable=BASIS.is_stable)
            Z_TRAJ.set_anticipation_mode(_cb_lead_info["anticipation_active"] and _cb_lead_info["direction_agrees"], reduced_ticks=1)

        LATEST_DEBUG.update({"cb_z": round(_cb_lead_info.get("cb_z", 0.0), 3), "cb_z_vel": round(_cb_lead_info.get("cb_z_velocity", 0.0), 4), "anticipation": bool(_cb_lead_info.get("anticipation_active", False)), "dir_agrees": bool(_cb_lead_info.get("direction_agrees", False)), "basis": round(BASIS.rolling_basis, 2), "basis_std": round(BASIS.basis_stdev, 2)})

        # ── ORACLE LEAD (RTDS Update Predictor) ──
        global _FLOW_EMA
        _ol_flow_centered = float(LATEST_DEBUG.get("flow_centered", 0.0) or 0.0)
        _FLOW_EMA = 0.9 * _FLOW_EMA + 0.1 * _ol_flow_centered
        _ol_flow_accel = _ol_flow_centered - _FLOW_EMA

        _ol_info = ORACLE_LEAD.update(
            p_bin=float(STATE.btc_price),
            p_rtds=float(RTDS.price),
            rtds_age_ms=int(RTDS.age_ms()),
            sigma_1m=float(STATE.sigma_1m),
            flow_accel=float(_ol_flow_accel),
            regime=str(REGIME.label),
        )
        LATEST_DEBUG.update(_ol_info)
        LATEST_DEBUG["flow_ema"] = round(_FLOW_EMA, 4)
        # ──────────────────────────────────────────

        # ── COINBASE FLOW CONFIRMATION ──
        _cb_confirms = False
        _cb_diverges = False
        if (not np.isnan(STATE.cb_price) and STATE.cb_price > 0
                and not np.isnan(STATE.btc_price) and STATE.btc_price > 0
                and np.isfinite(RTDS.price) and RTDS.price > 0
                and (ms_now() - STATE.cb_ts_ms) < 3000):
            _bin_dir = 1 if STATE.btc_price > RTDS.price else (-1 if STATE.btc_price < RTDS.price else 0)
            _cb_dir  = 1 if STATE.cb_price > RTDS.price else (-1 if STATE.cb_price < RTDS.price else 0)
            if _bin_dir != 0:
                _cb_confirms = (_cb_dir == _bin_dir)
                _cb_diverges = (_cb_dir != 0 and _cb_dir != _bin_dir)

        _p_upd = float(LATEST_DEBUG.get("p_update", 0.0) or 0.0)
        if _cb_confirms and _p_upd > 0.0:
            _p_upd = min(1.0, _p_upd * 1.15)   # +15% boost when Coinbase confirms
            LATEST_DEBUG["p_update"] = round(_p_upd, 4)
            LATEST_DEBUG["p_update_cb_boost"] = True
        elif _cb_diverges and _p_upd > 0.0:
            _p_upd = _p_upd * 0.70              # -30% penalty when Coinbase diverges
            LATEST_DEBUG["p_update"] = round(_p_upd, 4)
            LATEST_DEBUG["p_update_cb_boost"] = False
        LATEST_DEBUG["cb_confirms"] = _cb_confirms
        LATEST_DEBUG["cb_diverges"] = _cb_diverges
        # ──────────────────────────────────────────

        # ── ORACLE GAMMA (Execution Posture) ──
        _og_info = {"oracle_gamma": 0.0, "oracle_dt_s": 0.0, "dp_cone": 0.0}
        _og_posture = "MAKER"
        if (not np.isnan(STATE.btc_price) and STATE.btc_price > 0
                and np.isfinite(RTDS.price) and RTDS.price > 0
                and STATE.sec_remaining > 0 and STATE.sigma_1m > 0):
            _og_delta = float(STATE.btc_price) - float(RTDS.price)
            _og_snap_cap = 2.0 * float(RTDS.price) * max(0.00035, float(STATE.sigma_1m))
            _og_pred_rtds = float(RTDS.price) + clamp(_og_delta, -_og_snap_cap, _og_snap_cap)

            _rp_og = getattr(brain_loop, '_last_rp', None)
            _og_cal_alpha = _rp_og.calibration_alpha if _rp_og else 1.0
            _og_p_pred, _ = cone_p_and_z(
                _og_pred_rtds, STATE.open_price, STATE.sec_remaining,
                STATE.sigma_1m, calibration_alpha=_og_cal_alpha,
            )

            _og_info = ORACLE_GAMMA.compute(
                p_update=float(LATEST_DEBUG.get("p_update", 0.0) or 0.0),
                p_bin=float(STATE.btc_price),
                p_rtds=float(RTDS.price),
                sigma_1m=float(STATE.sigma_1m),
                p_cone_now=float(LATEST_DEBUG.get("p_cone", 0.5) or 0.5),
                p_cone_pred=float(_og_p_pred),
            )
            _og_posture = ORACLE_GAMMA.posture(_og_info["oracle_gamma"])

        LATEST_DEBUG.update(_og_info)
        LATEST_DEBUG["oracle_posture"] = _og_posture
        # ──────────────────────────────────────────

        # ── LIQUIDITY VACUUM DETECTOR ──
        if not hasattr(brain_loop, '_last_up_bid'):
            brain_loop._last_up_bid = 0.0
            brain_loop._last_dn_bid = 0.0

        vac = {"vacuum": False, "vacuum_score": 0}
        if up_snap and dn_snap:
            _best_changed_up = up_snap.best_bid != brain_loop._last_up_bid
            brain_loop._last_up_bid = up_snap.best_bid
            _best_changed_dn = dn_snap.best_bid != brain_loop._last_dn_bid
            brain_loop._last_dn_bid = dn_snap.best_bid

            vac_up = VACUUM_UP.update(
                now_ms=now_ms_val, best_bid=up_snap.best_bid, best_ask=up_snap.best_ask,
                bid_depth_1=up_snap.bid_size, ask_depth_1=up_snap.ask_size,
                best_price_changed=_best_changed_up,
            )
            vac_dn = VACUUM_DOWN.update(
                now_ms=now_ms_val, best_bid=dn_snap.best_bid, best_ask=dn_snap.best_ask,
                bid_depth_1=dn_snap.bid_size, ask_depth_1=dn_snap.ask_size,
                best_price_changed=_best_changed_dn,
            )
            # Use the vacuum signal for whichever side has higher score
            vac = vac_up if _og_posture != "MAKER" and vac_up.get("vacuum_score", 0) >= vac_dn.get("vacuum_score", 0) else vac_dn

        LATEST_DEBUG.update({
            "vacuum": vac.get("vacuum", False),
            "vacuum_score": vac.get("vacuum_score", 0),
            "vacuum_churn": vac.get("churn_1s", 0.0),
            "vacuum_depth_collapse": vac.get("depth_collapse", False),
        })

        # ── DEFENSIVE TRAP DETECTOR ──
        _is_toxic_liquidity = False
        _quote_age = 999
        _recent_updates = 0
        if up_snap and dn_snap:
            for _trap_side, _trap_snap, _trap_tid in [("UP", up_snap, UP_TOKEN_ID), ("DOWN", dn_snap, DOWN_TOKEN_ID)]:
                _target_ask_key = (_trap_tid, _trap_snap.best_ask, _trap_snap.ask_size)
                _qa = now_ms_val - QUOTE_FIRST_SEEN.get(_target_ask_key, now_ms_val)
                _updates = PRICE_UPDATE_TIMES.get(_trap_tid, deque())
                _ru = sum(1 for t in _updates if now_ms_val - t < 1000)
                if _qa < 150 and _ru > 8:
                    _is_toxic_liquidity = True
                    _quote_age = _qa
                    _recent_updates = _ru
                    break

        LATEST_DEBUG["toxic_liquidity"] = _is_toxic_liquidity
        if _is_toxic_liquidity:
            LATEST_DEBUG["toxic_quote_age_ms"] = _quote_age
            LATEST_DEBUG["toxic_updates_1s"] = _recent_updates
        # ──────────────────────────────────────────

        _sig_spread = max(up_sp, dn_sp)
        _sig_lag_p50 = float(LAG_ADAPTIVE.p50_ms("UP"))
        _sig_sigma_ratio = float(STATE.sigma_fast / STATE.sigma_slow) if STATE.sigma_slow > 1e-10 else 1.0
        
        _pre_md_flow = FLOW.imbalance(up_price=eff_up_bid, down_price=eff_dn_bid)
        _pre_md = micro_edge_buffer(
            spread=_sig_spread, bid_sz=min(up_snap.bid_size + up_snap.ask_size, dn_snap.bid_size + dn_snap.ask_size) * 0.5, ask_sz=min(up_snap.bid_size + up_snap.ask_size, dn_snap.bid_size + dn_snap.ask_size) * 0.5,
            sigma=float(STATE.sigma_1m), lag_p50_ms=_sig_lag_p50, lag_p10_ms=float(LAG_ADAPTIVE.p10_ms("UP")), trade_vel=float(FLOW.trade_velocity(window_s=5.0)), flow_bias=_pre_md_flow
        )

        # ── Microstructure predictor: directional pressure score ──
        _micro_tv = float(FLOW.trade_velocity(window_s=5.0))
        _micro_imb = float(depth_decayed_imbalance(
            list(POLY_STATE.get(UP_TOKEN_ID, {}).get("bids_l2", [])) or [(eff_up_bid, up_snap.bid_size)],
            list(POLY_STATE.get(UP_TOKEN_ID, {}).get("asks_l2", [])) or [(eff_up_ask, up_snap.ask_size)],
            0.5 * (eff_up_bid + eff_up_ask), k=IMBALANCE_DECAY_K,
        )) if UP_TOKEN_ID else 0.0
        _micro_spread = float(min(up_sp, dn_sp))
        _micro_score = MICRO.score(trade_vel=_micro_tv, imbalance=_micro_imb, spread=_micro_spread)

        # ── Latency-adaptive Z multiplier ──
        # Stale oracle or book → widen Z gate (demand stronger signal)
        # Fresh data → allow Z gate to relax slightly (lat_mult < 1.0 min 0.85)
        _lat_oracle_ms = int(oracle_age) if oracle_age is not None else 999999
        _lat_book_ms = int(max(now_ms_val - up_snap.last_update, now_ms_val - dn_snap.last_update))
        _lat_o = min(2.0, max(0.0, (_lat_oracle_ms - 150) / 900.0))
        _lat_b = min(2.0, max(0.0, (_lat_book_ms - 80) / 250.0))
        _lat_mult = max(0.92, min(1.15, 1.0 + 0.18 * _lat_o + 0.15 * _lat_b))
        LATEST_DEBUG["_lat_mult"] = round(_lat_mult, 4)
        LATEST_DEBUG["oracle_age_ms"] = _lat_oracle_ms

        # ── Oracle shock filter ──
        # Large tick-to-tick oracle jumps mean Polymarket lags temporarily.
        # Widen Z gate during shock to avoid chasing stale-book mispricing.
        _oracle_jump = float(LATEST_DEBUG.get("_oracle_jump", 0.0))
        _shock_mult = 1.0
        if _oracle_jump > 120:
            _shock_mult = 1.50
        elif _oracle_jump > 80:
            _shock_mult = 1.30
        elif _oracle_jump > 40:
            _shock_mult = 1.15

        side, token, limit_price, size, debug = decide_edge(
            btc_price=btc_for_edge, open_price=STATE.open_price, sec_remaining=STATE.sec_remaining, sigma_1m=STATE.sigma_1m,
            up_bid=eff_up_bid, up_ask=eff_up_ask, down_bid=eff_dn_bid, down_ask=eff_dn_ask,
            lag_adaptive=LAG_ADAPTIVE, persist=PERSIST, regime_params=REGIME.current_params, flow_imbalance=_pre_md_flow,
            coverage_bias=COVERAGE.z_bias("UP"), coverage_bias_dn=COVERAGE.z_bias("DOWN"), sigma_fast=STATE.sigma_fast, sigma_slow=STATE.sigma_slow,
            flip_rate=float(getattr(REGIME, 'flip_rate', 0.0) or 0.0), pv_quality=float(_pv["signal_quality"]), pv_confirms=bool(_pv["participation_confirms"]),
            jump_regime=BIPOWER.jump_regime, oracle_age_ms=int(oracle_age), window_key=get_window_start_unix(),
            cb_lead_agrees=bool(_cb_lead_info.get("direction_agrees", False)), cb_anticipation=bool(_cb_lead_info.get("anticipation_active", False)),
            basis_shrinking=bool(BASIS.rolling_basis != 0 and abs(BASIS.rolling_basis) < abs(getattr(BASIS, '_prev_basis', BASIS.rolling_basis))),
            up_edge_boost=float(state_calibration_adjustments(side="UP", sec_remaining=STATE.sec_remaining, spread=_sig_spread, lag_p50_ms=_sig_lag_p50, sigma_ratio=_sig_sigma_ratio)["edge_boost"]),
            down_edge_boost=float(state_calibration_adjustments(side="DOWN", sec_remaining=STATE.sec_remaining, spread=_sig_spread, lag_p50_ms=_sig_lag_p50, sigma_ratio=_sig_sigma_ratio)["edge_boost"]),
            up_min_p_shift=float(state_calibration_adjustments(side="UP", sec_remaining=STATE.sec_remaining, spread=_sig_spread, lag_p50_ms=_sig_lag_p50, sigma_ratio=_sig_sigma_ratio)["min_p_shift"]),
            down_min_p_shift=float(state_calibration_adjustments(side="DOWN", sec_remaining=STATE.sec_remaining, spread=_sig_spread, lag_p50_ms=_sig_lag_p50, sigma_ratio=_sig_sigma_ratio)["min_p_shift"]),
            up_max_pay_shift=float(state_calibration_adjustments(side="UP", sec_remaining=STATE.sec_remaining, spread=_sig_spread, lag_p50_ms=_sig_lag_p50, sigma_ratio=_sig_sigma_ratio)["max_pay_shift"]),
            down_max_pay_shift=float(state_calibration_adjustments(side="DOWN", sec_remaining=STATE.sec_remaining, spread=_sig_spread, lag_p50_ms=_sig_lag_p50, sigma_ratio=_sig_sigma_ratio)["max_pay_shift"]),
            top_depth=float(max(up_snap.bid_size + up_snap.ask_size, dn_snap.bid_size + dn_snap.ask_size)), edge_buffer_dyn=float(_pre_md["buffer"]),
            micro_score=_micro_score,
            lat_mult=_lat_mult,
            shock_mult=_shock_mult,
            # ── MRSE passthrough ──
            mom_direction=int(MOMENTUM.mom_direction),
            mom_z_cont=float(MOMENTUM.z_multiplier(True)),
            mom_z_rev=float(MOMENTUM.z_multiplier(False)),
            mom_kelly=float(MOMENTUM.kelly_multiplier),
            bipower_kelly=float(BIPOWER.kelly_multiplier),
            endgame_active=bool(LATEST_DEBUG.get("endgame_active", False)),
        )

        debug["oracle_source"] = oracle_src
        if implied_up or implied_dn: debug["implied_side"] = "UP" if implied_up else "DN"
        LATEST_DEBUG.update(debug)

        # ── MASTER CALIBRATION TELEMETRY ──
        _mc_side = str(debug.get("side") or "UP")
        _mc_penalty = get_master_calib_penalty(_mc_side, STATE.sec_remaining, _sig_spread,
                                                _sig_lag_p50, _sig_sigma_ratio)
        _mc_key = bucket_key(_mc_side, t_bucket(STATE.sec_remaining), spread_bucket(_sig_spread),
                             lag_bucket(_sig_lag_p50), sigma_bucket(_sig_sigma_ratio))
        _mc_entry = CALIBRATION_MAP.get(_mc_key, {})
        LATEST_DEBUG["mc_penalty"] = round(_mc_penalty, 4)
        LATEST_DEBUG["mc_bucket"] = _mc_key
        LATEST_DEBUG["mc_wr"] = round(_mc_entry.get("wr", 0.0), 3)
        LATEST_DEBUG["mc_fills"] = _mc_entry.get("fills", 0)

        ATTR.log_tick(now_ms_val, {
            "p_update": LATEST_DEBUG.get("p_update"),
            "oracle_gamma": LATEST_DEBUG.get("oracle_gamma"),
            "oracle_posture": LATEST_DEBUG.get("oracle_posture"),
            "vacuum": LATEST_DEBUG.get("vacuum"),
            "toxic": LATEST_DEBUG.get("toxic_liquidity"),
            "stale": LATEST_DEBUG.get("stale_liquidity"),
            "z": LATEST_DEBUG.get("z"),
            "p_cone": LATEST_DEBUG.get("p_cone"),
            "flow": LATEST_DEBUG.get("flow_centered"),
            "regime": LATEST_DEBUG.get("regime"),
            "side": str(debug.get("side", "")),
            "bid": round(eff_up_bid, 4),
            "ask": round(eff_up_ask, 4),
            "spread": round(max(up_sp, dn_sp), 4),
        }, decision=None)

        _t_bucket = "20_60" if STATE.sec_remaining <= 60 else ("60_120" if STATE.sec_remaining <= 120 else "120_240")
        _dbg_side = str(debug.get("side") or side or "NA")
        log_calibration_sample(side=_dbg_side, t_bucket=_t_bucket, spread=max(up_sp, dn_sp), lag_ms=float(LAG_ADAPTIVE.p50_ms(_dbg_side if _dbg_side in ("UP", "DOWN") else "UP")), sigma_ratio=_sig_sigma_ratio, edge=float(debug.get("edge", 0.0) or 0.0), p_token=float(debug.get("p_token", 0.0) or 0.0), ask=float(limit_price or 0.0), reason=str(debug.get("reason", "")))

        if side is not None and _cb_lead_info.get("anticipation_active", False) and not _cb_lead_info.get("direction_agrees", False):
            debug["reason"], side = "cb_direction_disagree", None
            LATEST_DEBUG.update(debug)

        _FLOW_ADVERSE_THRESHOLD = 0.35  # FIX: Tightened from 0.55
        if side is not None:
            _flow_c = float(debug.get("flow_centered", 0.0) or 0.0)
            if (side == "UP" and _flow_c < -_FLOW_ADVERSE_THRESHOLD) or (side == "DOWN" and _flow_c > _FLOW_ADVERSE_THRESHOLD):
                debug["reason"], side = "flow_adverse_gate", None
                LATEST_DEBUG.update(debug)

        if side is not None:
            _iadl_dec = IADL.gate(ts_ms=now_ms_val, portfolio=PORTFOLIO, proposed_side=side, z=float(debug.get("z", 0.0) or 0.0), p_cone=float(debug.get("p_cone", 0.5) or 0.5), T_sec=STATE.sec_remaining, up_bid=eff_up_bid, up_ask=eff_up_ask, dn_bid=eff_dn_bid, dn_ask=eff_dn_ask, debug_in=debug)
            debug.update({"iadl": _iadl_dec.kind.value, "iadl_reason": _iadl_dec.reason, "iadl_size_mult": _iadl_dec.size_mult})
            LATEST_DEBUG.update(debug)
            
            if _iadl_dec.kind == DecisionType.REJECT: side = None
            elif _iadl_dec.kind in (DecisionType.CLOSE_THEN_REVERSE, DecisionType.UNWIND_STRADDLE):
                if _iadl_dec.plan and not SIMULATION_MODE and not EXEC_LOCKED:
                    for _op in _iadl_dec.plan: await eq.put({"action": "ORDER", "side": _op.token_side, "token_id": UP_TOKEN_ID if _op.token_side == "UP" else DOWN_TOKEN_ID, "price": round(float(_op.limit_price), 2), "size": float(_op.qty), "order_side": _op.action, "edge": 0.0, "p_cone": float(debug.get("p_cone", 0.5) or 0.5), "z": float(debug.get("z", 0.0) or 0.0), "sigma_1m": STATE.sigma_1m})
                side = None
            elif _iadl_dec.kind == DecisionType.FLATTEN:
                if _iadl_dec.plan and not SIMULATION_MODE:
                    for _op in _iadl_dec.plan: await eq.put({"action": "ORDER", "side": _op.token_side, "token_id": UP_TOKEN_ID if _op.token_side == "UP" else DOWN_TOKEN_ID, "price": round(float(_op.limit_price), 2), "size": float(_op.qty), "order_side": _op.action, "edge": 0.0})
                side = None

        if side is None:
            _now_rej = time.time()
            if _now_rej - getattr(brain_loop, '_last_rej_log', 0) > 1.0:
                brain_loop._last_rej_log = _now_rej

        _p = debug.get("p_cone")
        if _p is not None and np.isfinite(_p): _P_CONE_HISTORY.append(float(_p))
        _pcone_slope = _P_CONE_HISTORY[-1] - _P_CONE_HISTORY[-4] if len(_P_CONE_HISTORY) >= 4 else 0.0
        debug["pcone_slope"] = round(_pcone_slope, 5)

        _reason = debug.get("reason", "?")
        if str(_reason).startswith("FIRE") or (now_ms_val - getattr(brain_loop, "_last_edge_log_ms", 0) >= 1000):
            brain_loop._last_edge_log_ms = now_ms_val
            try:
                import json as _json
                with open("logs/edge_stats.jsonl", "a") as _f:
                    _f.write(_json.dumps({"ts": now_ms_val, "reason": _reason, "edge": debug.get("edge"), "z": debug.get("z"), "p_cone": debug.get("p_cone"), "Z_MIN": debug.get("Z_MIN"), "min_ev": debug.get("min_ev"), "side": debug.get("side"), "spread_max": debug.get("spread_max"), "cap": debug.get("cap"), "flow": round(FLOW.imbalance(up_price=eff_up_bid, down_price=eff_dn_bid), 3), "flow_01": debug.get("flow_01"), "flow_boost": debug.get("flow_boost"), "flow_confirms": debug.get("flow_confirms"), "regime": debug.get("regime"), "T": round(STATE.sec_remaining, 1), "sigma": round(STATE.sigma_1m, 6)}) + "\n")
            except Exception: pass

            try:
                import json as _json
                _strike = round(STATE.open_price, 2) if np.isfinite(STATE.open_price) else None
                if not hasattr(brain_loop, "_zh_window_id"): brain_loop._zh_window_id, brain_loop._zh_last_T = None, 0
                _cur_T = STATE.sec_remaining
                if _cur_T > brain_loop._zh_last_T + 60: brain_loop._zh_window_id = f"{_strike}_{now_ms_val}"
                brain_loop._zh_last_T = _cur_T
                with open("logs/z_history.jsonl", "a") as _f:
                    _f.write(_json.dumps({"ts": now_ms_val, "window_id": brain_loop._zh_window_id, "strike": _strike, "T": round(_cur_T, 1), "z": debug.get("z"), "z_ema": debug.get("z_ema"), "edge": debug.get("edge"), "edge_target": debug.get("edge_target"), "p_cone": debug.get("p_cone"), "spread_max": debug.get("spread_max"), "side": debug.get("side"), "reason": _reason, "oracle_price": round(oracle_px, 2) if np.isfinite(oracle_px) else None, "sigma": round(STATE.sigma_1m, 6), "regime": debug.get("regime"), "up_ask": round(eff_up_ask, 4), "dn_ask": round(eff_dn_ask, 4), "up_bid": round(eff_up_bid, 4), "dn_bid": round(eff_dn_bid, 4), "fired": str(_reason).startswith("FIRE")}) + "\n")
            except Exception: pass

        try:
            TELEMETRY.maybe_emit(portfolio=PORTFOLIO, up_bid=up_snap.best_bid, up_ask=up_snap.best_ask, dn_bid=dn_snap.best_bid, dn_ask=dn_snap.best_ask, extra={"z": debug.get("z"), "p_cone": debug.get("p_cone"), "T": round(STATE.sec_remaining, 1), "bias": IADL.window_bias, "regime": REGIME.label, "pos_state": {"up": POS_UP.inventory, "dn": POS_DOWN.inventory}, "fifo_state": {"up": POS_UP.inventory, "dn": POS_DOWN.inventory}})
        except Exception: pass

        if not str(debug.get("reason", "")).startswith("FIRE"):
            if (not EXEC_LOCKED and POS_UP.inventory > 0 and POS_DOWN.inventory > 0):
                total = POS_UP.inventory + POS_DOWN.inventory
                if total > 0 and max(POS_UP.inventory, POS_DOWN.inventory) / total >= 0.65:
                    ex_side, ex_snap, ex_tok, ex_qty = ("UP", up_snap, UP_TOKEN_ID, POS_UP.inventory - POS_DOWN.inventory) if POS_UP.inventory > POS_DOWN.inventory else ("DOWN", dn_snap, DOWN_TOKEN_ID, POS_DOWN.inventory - POS_UP.inventory)
                    if ex_snap.best_bid > 0.01 and ex_snap.best_ask - ex_snap.best_bid < 0.50:
                        await eq.put({"action": "PAIR_REBALANCE", "side": ex_side, "token_id": ex_tok, "price": round(max(0.01, ex_snap.best_bid - 0.01), 2), "size": max(1.0, math.floor(ex_qty * 0.5)), "order_side": "SELL", "edge": 0.0})
            continue

        _fire_now = ms_now()
        if not hasattr(brain_loop, '_last_fire_ms'): brain_loop._last_fire_ms = 0
        if _fire_now - brain_loop._last_fire_ms < 500: continue
        brain_loop._last_fire_ms = _fire_now

        LATEST_DEBUG["pcone_slope"], LATEST_DEBUG["burst_score"] = round(_pcone_slope, 4), round(max(up_sp, dn_sp) * 3.0, 2)
        if REGIME.sigma_ratio < 0.6: LATEST_DEBUG["sigma_regime"] = "CALM_SIGMA"
        elif REGIME.sigma_ratio > 1.8: LATEST_DEBUG["sigma_regime"] = "EXPLOSIVE_SIGMA"

        # Relaxed oracle gate: allow Binance/CB fallback if RTDS stale but exchange feed < 3s old
        _rtds_ok = RTDS.is_fresh(RTDS_FRESH_MS)
        _binance_age_ms = (ms_now() - STATE.btc_ts_ms) if STATE.btc_ts_ms > 0 else 999999
        _cb_age_ms = (ms_now() - STATE.cb_ts_ms) if STATE.cb_ts_ms > 0 else 999999
        _exchange_ok = _binance_age_ms < BTC_FEED_MAX_AGE_MS or _cb_age_ms < BTC_FEED_MAX_AGE_MS
        if not (_rtds_ok or _exchange_ok):
            LATEST_DEBUG["reason"] = "NO_ORACLE_NO_ENTRY"
            continue

        if EXEC_LOCKED:
            if (ms_now() - EXEC_LOCK_MS) / 1000 > 5.0 or exec_lock_expired(): exec_unlock()
            else: LATEST_DEBUG["reason"] = "ORDER_INFLIGHT"; continue

        if check_emergency_exit(): LATEST_DEBUG["reason"] = "EMERGENCY_EXIT_MODE"; continue
        if CIRCUIT_BREAKER_ACTIVE: LATEST_DEBUG["reason"] = "CIRCUIT_BREAKER"; continue
        if not side: continue

        # ── Re-entry guard: don't add to a side that already has an active lifecycle ──
        _entry_ctrl = UNWIND_CTRLS.get(side)
        if _entry_ctrl and _entry_ctrl.state != "FLAT":
            LATEST_DEBUG["reason"] = f"REENTRY_BLOCKED_{side}_unwind={_entry_ctrl.state}"
            continue

        # FIX: Relaxed time window gates (15.0 and 275.0)
        _T = STATE.sec_remaining
        if not np.isnan(_T):
            if _T > WINDOW_HI: LATEST_DEBUG["reason"] = "WINDOW_EARLY"; continue
            if _T <= WINDOW_LO: LATEST_DEBUG["reason"] = "WINDOW_LATE"; continue

        tr = TAIL_RISK.check(ts_ms=now_ms_val, flip_rate=REGIME.flip_rate, sigma_eff=STATE.sigma_1m, spread=max(up_sp, dn_sp))
        LATEST_DEBUG["tail_risk"] = tr.reason if tr.reason else "OK"

        if str(debug.get("reason", "")).startswith("FIRE_MISPRICING"):
            exec_price, exec_token, exec_order_side, exec_implied, exec_limit = round(float(limit_price), 2), UP_TOKEN_ID if side == "UP" else DOWN_TOKEN_ID, "BUY", False, round(float(limit_price), 2)
        else: exec_price, exec_token, exec_order_side, exec_implied, exec_limit = best_executable_price(side, up_snap, dn_snap, allow_implied=False)

        if exec_price == float("inf"): LATEST_DEBUG["reason"] = "BOTH_BOOKS_ILLIQUID"; continue
        if exec_price < 0.05 or exec_price > 0.95:
            LATEST_DEBUG["reason"] = "EXTREME_PRICE"
            exec_unlock()
            continue

        if SHARPE_PAUSED: LATEST_DEBUG["reason"] = "SHARPE_PAUSE"; continue
        if DAY_KILL_ACTIVE and ms_now() < DAY_KILL_UNTIL_MS: LATEST_DEBUG["reason"] = "DAY_KILL"; continue
        elif DAY_KILL_ACTIVE and ms_now() >= DAY_KILL_UNTIL_MS: DAY_KILL_ACTIVE = False

        limit_price, edge_val, p_fire, z_fire = exec_limit, debug.get("edge", np.nan), debug.get("p_cone", np.nan), debug.get("z", np.nan)
        p_win = p_fire if side == "UP" else (1.0 - p_fire)

        # ── Risk-budget sizing ──
        wallet = float(WINDOW_BANKROLL)
        WINDOW_RISK = 0.30
        _sz_risk_budget = wallet * WINDOW_RISK

        # Z confidence tiers
        _z_abs = abs(z_fire) if np.isfinite(z_fire) else 0.0
        if _z_abs < 0.55:
            signal_mult = 0.10
        elif _z_abs < 0.75:
            signal_mult = 0.20
        elif _z_abs < 1.10:
            signal_mult = 0.35
        else:
            signal_mult = 0.50

        # Edge scaling: reward edge overshoot, clamp at 2×
        edge_target_sz = float(debug.get("edge_target", 0.0) or 0.0)
        edge_ratio = edge_val / max(edge_target_sz, 1e-6) if edge_val > 0 else 0.0
        edge_mult = min(2.0, max(0.0, edge_ratio))

        spend = _sz_risk_budget * signal_mult * edge_mult
        # ── MRSE: Regime size scaling ──
        _regime_size_mult = max(0.30, float(REGIME.current_params.size_multiplier))
        spend *= _regime_size_mult
        # ── Loss streak penalty (halve size after 3 consecutive losses) ──
        spend *= LOSS_STREAK_KELLY_PENALTY
        capped_size = max(1, math.floor(spend / max(0.01, limit_price)))

        # ── Position stacking: edge-weighted pyramiding ──
        _stack_count = POSITION_STACK.get(side, 0)
        if _stack_count > 0:
            # Re-entry: require Z improvement (+0.08) AND edge improvement
            _last_z_side = STACK_LAST_Z.get(side, 0.0)
            _last_edge_side = STACK_LAST_EDGE.get(side, 0.0)
            if _z_abs > _last_z_side + 0.08 and edge_val > _last_edge_side:
                # Signal strengthened → boost size with stack multiplier
                stack_mult = 1.0 + (_stack_count * 0.6)
                capped_size = max(1, math.floor(capped_size * stack_mult))
                logger.info(f"STACK_ADD: {side} stack={_stack_count + 1} z={_z_abs:.2f}>{_last_z_side:.2f} edge={edge_val:.4f}>{_last_edge_side:.4f} mult={stack_mult:.1f} size={capped_size}")
            else:
                # Signal didn't improve → block this re-entry
                LATEST_DEBUG["reason"] = f"STACK_NO_IMPROVE(z={_z_abs:.2f}<={_last_z_side + 0.08:.2f},edge={edge_val:.4f}<={_last_edge_side:.4f})"
                continue

        # Hard exposure cap: never exceed 35% of wallet on one window
        _window_exposure_cap = float(WINDOW_BANKROLL) * MAX_WINDOW_EXPOSURE_FRAC
        _side_spent = STACK_EXPOSURE.get(side, 0.0)
        _this_spend = capped_size * limit_price
        if _side_spent + _this_spend > _window_exposure_cap:
            _room = max(0.0, _window_exposure_cap - _side_spent)
            capped_size = max(0, math.floor(_room / max(0.01, limit_price)))
            if capped_size <= 0:
                LATEST_DEBUG["reason"] = "STACK_EXPOSURE_CAP"
                continue

        bankroll = max(0.0, float(WINDOW_BANKROLL))
        if bankroll > 0: capped_size = max(max(1, math.ceil(1.0 / limit_price)), min(capped_size, math.floor(TAIL_RISK.clamp_size(capped_size * limit_price, bankroll) / limit_price)))

        collateral, liq = bankroll, portfolio_liquidation_value(up_snap.best_bid, dn_snap.best_bid)
        a_mult, b_mult, why = regime_risk_multipliers()
        equity = float(collateral + liq + SESSION_PNL)
        dd_mult = drawdown_risk_multiplier(equity)
        day_pnl, day_dd = update_day_kill_switch(equity)
        
        a = max(RISK_A_MIN, min(RISK_A_MAX, RISK_A_BASE * a_mult * dd_mult))
        b = max(RISK_B_MIN, min(RISK_B_MAX, RISK_B_BASE * b_mult * dd_mult))
        RISK_BUDGET = a * collateral + b * liq

        gross_before, net_before = liq, portfolio_net_shares()
        if gross_before + (capped_size * limit_price) > RISK_BUDGET:
            capped_size = int(max(max(1, math.ceil(1.0 / limit_price)), math.floor(max(0.0, RISK_BUDGET - gross_before) / max(0.01, limit_price))))

        MAX_GROSS_SHARES, MAX_NET_SHARES = int(os.getenv("MAX_GROSS_SHARES", "150")), int(os.getenv("MAX_NET_SHARES", "100"))
        if portfolio_gross_shares() + capped_size > MAX_GROSS_SHARES:
            capped_size = max(max(1, math.ceil(1.0 / limit_price)), int(MAX_GROSS_SHARES - portfolio_gross_shares()))
        _net_after = abs(portfolio_net_shares() + (capped_size if side == "UP" else -capped_size))
        if _net_after > MAX_NET_SHARES:
            _net_room = int(MAX_NET_SHARES - abs(portfolio_net_shares()))
            if _net_room <= 0:
                capped_size = 0
            else:
                capped_size = min(capped_size, _net_room)

        if capped_size <= 0:
            LATEST_DEBUG["reason"] = "SIZE_CAPPED_ZERO"
            continue

        log_risk_state(collateral, liq, RISK_BUDGET, gross_before, net_before, capped_size * limit_price, gross_before + (capped_size * limit_price), capped_size, limit_price, side)
        LAST_FIRE_SNAPSHOT = dict(debug)

        if SIMULATION_MODE: continue

        _mode = debug.get("mode", "regular")
        if not fire_allowed(exec_token, exec_order_side, _mode): LATEST_DEBUG["reason"] = "FIRE_DEBOUNCE"; continue
        # Per-side entry cooldown: prevents clustered same-direction entries
        if exec_order_side == "BUY" and now_ms_val - LAST_ENTRY_MS.get(side, 0) < ENTRY_COOLDOWN_MS:
            LATEST_DEBUG["reason"] = "ENTRY_COOLDOWN"; continue
        if _pv["trap"] and _pv["spread_norm"] > 1.4: LATEST_DEBUG["reason"] = "PV_TRAP_BLOCK"; continue
        # ── MRSE: Drift gate — block drift entries in regimes that don't allow drift ──
        if debug.get("mode") == "drift" and not REGIME.current_params.drift_enabled:
            LATEST_DEBUG["reason"] = f"DRIFT_BLOCKED_REGIME_{REGIME.label}"; continue
        if BIPOWER.jump_regime and debug.get("mode", "impulse") not in ("drift", "mispricing"): LATEST_DEBUG["reason"] = "BIPOWER_MR_SUPPRESS"; continue
        if debug.get("mode", "impulse") not in ("drift", "mispricing") and not VWAP.mr_allowed(): LATEST_DEBUG["reason"] = "VWAP_INSIDE_FAIR"; continue

        # ── FUSED EXECUTION POLICY (Oracle Lead + Vacuum + Trap) ──
        _p_update = float(LATEST_DEBUG.get("p_update", 0.0) or 0.0)
        _vacuum = LATEST_DEBUG.get("vacuum", False)
        _pm_spread = max(up_sp, dn_sp)

        _spread_tier_exec = debug.get("spread_tier", "maker_only")

        # 1. Base Posture from RTDS Predictor
        if _p_update >= 0.70:
            _spread_tier_exec = "taker_allowed" if _pm_spread <= 0.02 else "maker_preferred"
        elif _p_update >= 0.40:
            _spread_tier_exec = "maker_preferred"

        # 2. Oracle Gamma Override (existing logic, kept as boost)
        if _og_posture == "CROSS" and _spread_tier_exec != "taker_allowed":
            _spread_tier_exec = "taker_allowed"

        # 3. Offensive Upgrade: Liquidity Vacuum
        if _vacuum and _p_update > 0.50:
            if _spread_tier_exec == "maker_only":
                _spread_tier_exec = "maker_preferred"
            elif _spread_tier_exec == "maker_preferred":
                _spread_tier_exec = "taker_allowed"
                _mode = "vacuum_cross"

        # 4. Offensive Upgrade: Stale Quote Snipe
        _stale_liquidity = False
        if _spread_tier_exec != "taker_allowed" and _p_update > 0.55:
            _snipe_snap = up_snap if exec_token == UP_TOKEN_ID else dn_snap
            _snipe_tid = UP_TOKEN_ID if exec_token == UP_TOKEN_ID else DOWN_TOKEN_ID
            _snipe_ask_key = (_snipe_tid, _snipe_snap.best_ask, _snipe_snap.ask_size)
            _snipe_age = now_ms_val - QUOTE_FIRST_SEEN.get(_snipe_ask_key, now_ms_val)
            _snipe_depth = float(_snipe_snap.bid_size) + float(_snipe_snap.ask_size)
            _snipe_spread = float(_snipe_snap.best_ask - _snipe_snap.best_bid)
            if _snipe_age > 600 and _snipe_spread < 0.03 and _snipe_depth > 50:
                _stale_liquidity = True
                _spread_tier_exec = "taker_allowed"
                _mode = "stale_quote_snipe"
                LATEST_DEBUG["stale_quote_age_ms"] = _snipe_age
        LATEST_DEBUG["stale_liquidity"] = _stale_liquidity

        # 5. Defensive Downgrade: Toxic Liquidity Trap
        #    Bypass: strong edge (>3¢) + tight spread means the book IS mispriced
        #    and everyone is racing to fill — that's exactly when we cross.
        _edge_f = float(edge_val) if np.isfinite(edge_val) else 0.0
        if _spread_tier_exec == "taker_allowed" and _is_toxic_liquidity:
            if _edge_f > 0.03 and _pm_spread <= 0.02:
                logger.info(
                    f"TOXIC_LIQUIDITY_OVERRIDE: edge={_edge_f:.4f} > 0.03 spread={_pm_spread:.3f} — "
                    f"keeping CROSS despite toxic book "
                    f"(Updates: {_recent_updates}/s, Age: {_quote_age}ms)")
            else:
                logger.info(f"BLOCKED_TOXIC_LIQUIDITY: Downgrading CROSS to MAKER_AGGR "
                            f"(Updates: {_recent_updates}/s, Age: {_quote_age}ms, edge={_edge_f:.4f})")
                _spread_tier_exec = "maker_preferred"
                _mode = "trap_avoided"

        # 6. MRSE: Momentum-aware spread_tier adjustment
        _mom_dir_fep = int(LATEST_DEBUG.get("mom_dir", 0))
        _mom_regime_fep = str(getattr(MOMENTUM, "regime", "MR"))
        _is_cont_fep = (side == "UP" and _mom_dir_fep > 0) or (side == "DOWN" and _mom_dir_fep < 0)
        _z_abs_fep = abs(float(debug.get("z", 0.0) or 0.0))
        _mom_tier_action = None
        if _mom_regime_fep == "MOM" and _is_cont_fep:
            if _z_abs_fep > 1.2 and _spread_tier_exec != "taker_allowed":
                _spread_tier_exec = "taker_allowed"
                _mode = "momentum_cross"
                _mom_tier_action = "BOOST_TAKER"
            elif _z_abs_fep > 0.8 and _spread_tier_exec == "maker_only":
                _spread_tier_exec = "maker_preferred"
                _mom_tier_action = "UPGRADE_MAKER_PREF"
        elif _mom_regime_fep == "MOM" and not _is_cont_fep:
            if _spread_tier_exec == "taker_allowed" and _og_posture != "CROSS":
                _spread_tier_exec = "maker_only"
                _mode = "momentum_reversion_block"
                _mom_tier_action = "DOWNGRADE_REVERSION"
        if _mom_tier_action:
            LATEST_DEBUG["mom_tier_action"] = _mom_tier_action

        # 7. MRSE: Endgame spread_tier boost
        if LATEST_DEBUG.get("endgame_active") and _z_abs_fep > 1.0:
            if _spread_tier_exec != "taker_allowed":
                _spread_tier_exec = "taker_allowed"
                _mode = "endgame_cross"
                LATEST_DEBUG["endgame_tier_boost"] = True

        debug["spread_tier"] = _spread_tier_exec
        debug["spread_tier_reason"] = (
            "endgame_cross" if _mode == "endgame_cross"
            else "momentum_cross" if _mode == "momentum_cross"
            else "momentum_reversion_block" if _mode == "momentum_reversion_block"
            else "toxic_trap_block" if _is_toxic_liquidity and _spread_tier_exec == "maker_preferred"
            else "stale_quote_snipe" if _stale_liquidity and _spread_tier_exec == "taker_allowed"
            else "vacuum_cross" if _vacuum and _spread_tier_exec == "taker_allowed"
            else "oracle_gamma_cross" if _og_posture == "CROSS"
            else "p_update_base"
        )
        LATEST_DEBUG["posture_after_vacuum"] = _spread_tier_exec
        # ──────────────────────────────────────────

        _signal_snap = up_snap if exec_token == UP_TOKEN_ID else dn_snap
        _md_lag50 = float(LAG_ADAPTIVE.p50_ms(side if side in ("UP", "DOWN") else "UP"))
        _md_flow = float(debug.get("flow_centered", 0.0) or FLOW.imbalance(up_price=eff_up_bid, down_price=eff_dn_bid))
        _md_sp = float(_signal_snap.best_ask - _signal_snap.best_bid)

        _md = micro_edge_buffer(
            spread=_md_sp, bid_sz=float(getattr(_signal_snap, "bid_size", 0.0)) * 0.5, ask_sz=float(getattr(_signal_snap, "ask_size", 0.0)) * 0.5,
            sigma=float(STATE.sigma_1m), lag_p50_ms=_md_lag50, lag_p10_ms=float(LAG_ADAPTIVE.p10_ms(side if side in ("UP", "DOWN") else "UP")), trade_vel=float(FLOW.trade_velocity(window_s=5.0)),
            flow_bias=_md_flow, retries_expected=0.25 if debug.get("spread_tier", "taker_allowed") in ("maker_only", "maker_preferred") else 0.0,
        )

        _leak_hat = LEAK_MODEL.predict(lag50_ms=_md_lag50, sigma=float(STATE.sigma_1m), spread=_md_sp, flow=_md_flow, regime=REGIME.label)
        
        await eq.put({
            "action": "ORDER", "side": side, "token_id": exec_token, "price": limit_price, "size": capped_size, "order_side": exec_order_side, "edge": edge_val,
            "edge_target": float(debug.get("edge_target", 0.0) or 0.0), "edge_buffer_dyn": round(_md["buffer"], 5), "edge_target_exec": round(float(debug.get("edge_target", 0.0) or 0.0) + _md["buffer"], 5),
            "min_edge_commit": max(0.005, round(max(0.008, float(debug.get("edge_target", 0.0) or 0.0) * 0.55) * float(REGIME.current_params.min_ev_multiplier) * (1.0 + max(0.0, _lat_mult - 1.0) * 0.6) * (0.70 if LATEST_DEBUG.get("endgame_active") else 1.0), 5)),
            "micro_decay_why": _md["why"], "lag50_ms": round(_md_lag50, 1), "p_cone": p_fire, "z": z_fire, "sigma_1m": STATE.sigma_1m, "z_ema": float(debug.get("z_ema", 0.0) or 0.0),
            "spread_tier": debug.get("spread_tier", "taker_allowed"), "mode": _mode, "regime": REGIME.label, "flow": round(FLOW.imbalance(up_price=eff_up_bid, down_price=eff_dn_bid), 3),
            "signal_type": debug.get("reason", ""), "signal_ask": round(float(_signal_snap.best_ask), 4), "signal_bid": round(float(_signal_snap.best_bid), 4), "fire_id": f"{int(ms_now())}_{side}_{exec_token}",
            "micro_score": round(float(debug.get("micro_score", 0.0) or 0.0), 3), "micro_accel": bool(debug.get("micro_accel", False))
        })
        confirm_sniper_fire()
        LAST_ENTRY_MS[side] = ms_now()
        # Update stacking state
        POSITION_STACK[side] = POSITION_STACK.get(side, 0) + 1
        STACK_LAST_Z[side] = abs(z_fire) if np.isfinite(z_fire) else 0.0
        STACK_LAST_EDGE[side] = float(edge_val) if np.isfinite(edge_val) else 0.0
        STACK_EXPOSURE[side] = STACK_EXPOSURE.get(side, 0.0) + (capped_size * limit_price)

# ═════════════════════════════════════════════════════════════════════════════
# FAST EXECUTION BRAIN — 80ms tick, uses cached model outputs
# ═════════════════════════════════════════════════════════════════════════════

_FAST_BRAIN_INTERVAL = 0.08  # 80ms


def _latency_adjust_probability(
    p_side: float,
    btc_velocity: float,
    oracle_age_ms: float,
    sec_remaining: float,
    k: float = 0.35,
) -> float:
    """
    Adjust probability to compensate for oracle latency drift.

    During the oracle_age gap, BTC has been moving but our probability
    estimate is frozen.  This shifts p_side in the direction of the
    current velocity so the fast brain's edge estimate better matches
    what commit will see with a fresher oracle.

    btc_velocity: BTC price change per second ($/s)
    oracle_age_ms: time since last oracle update (ms)
    sec_remaining: time until market resolution (s)
    k: scaling factor (0.35 = moderate correction)
    """
    if sec_remaining <= 0:
        return p_side
    age_s = oracle_age_ms / 1000.0
    drift = k * btc_velocity * age_s / max(sec_remaining, 1.0)
    return max(0.0, min(1.0, p_side + drift))


def _decide_edge_fast(
    up_snap, dn_snap, state, debug: dict, lat_mult: float,
):
    """
    Lightweight edge decision using cached model outputs from slow brain.
    Only re-evaluates: book state, Z threshold (TDZ), microstructure, edge.
    Returns fire-ready dict or None.
    """
    # 1. Cached model outputs from slow brain
    p_cone = debug.get("p_cone")
    z_ema_val = debug.get("z_ema")
    edge_target = debug.get("edge_target")
    micro_score = float(debug.get("micro_score", 0.0) or 0.0)

    if p_cone is None or z_ema_val is None:
        return None
    if not np.isfinite(p_cone) or not np.isfinite(z_ema_val):
        return None

    # 2. Book quality — skip if both sides are wide or stale
    _fb_now = int(ms_now())
    _fb_book_age_up = _fb_now - int(up_snap.last_update) if up_snap.last_update > 0 else 999999
    _fb_book_age_dn = _fb_now - int(dn_snap.last_update) if dn_snap.last_update > 0 else 999999
    if min(_fb_book_age_up, _fb_book_age_dn) > 500:
        return None  # both books too stale for fast-brain precision
    spread_up = up_snap.best_ask - up_snap.best_bid
    spread_dn = dn_snap.best_ask - dn_snap.best_bid
    if spread_up > 0.06 and spread_dn > 0.06:
        return None

    # 3. Direction from cached z
    if z_ema_val > 0:
        side, snap, spread = "UP", up_snap, spread_up
    else:
        side, snap, spread = "DOWN", dn_snap, spread_dn

    if spread > 0.06:
        return None
    ask = snap.best_ask
    if ask <= 0.05 or ask >= 0.95:
        return None

    # 4. Placeholder check
    if snap.best_bid <= 0.02 and snap.best_ask >= 0.98:
        return None

    # 5. Z threshold — TDZ with spread relaxation
    T_sec = float(state.sec_remaining) if not np.isnan(state.sec_remaining) else 300.0
    if T_sec > 240:    t_mult = 1.00
    elif T_sec > 180:  t_mult = 0.90
    elif T_sec > 120:  t_mult = 0.80
    elif T_sec > 60:   t_mult = 0.70
    elif T_sec > 30:   t_mult = 0.60
    else:              t_mult = 0.50

    Z_req = 0.38 * t_mult * lat_mult

    # ── MRSE: Regime Z floor + momentum Z mult (from cached slow brain) ──
    _regime_min_z = float(debug.get("regime_min_z", 0.0) or 0.0)
    if _regime_min_z > 0:
        Z_req = max(Z_req, _regime_min_z * t_mult)
    _mom_dir_fb = int(debug.get("mom_dir", 0))
    _is_cont_fb = (side == "UP" and _mom_dir_fb > 0) or (side == "DOWN" and _mom_dir_fb < 0)
    _mom_z_fb = float(debug.get("mom_z_cont", 1.0) if _is_cont_fb else debug.get("mom_z_rev", 1.0))
    Z_req *= _mom_z_fb
    # Endgame Z reduction
    if debug.get("endgame_active", False) and T_sec < 60:
        Z_req *= max(0.50, 0.60 + 0.40 * (T_sec / 60.0))

    if spread <= 0.02:
        Z_req *= 0.75
    elif spread <= 0.03:
        Z_req *= 0.85

    z_abs = abs(z_ema_val)
    oracle_age = int(debug.get("oracle_age_ms", 999))

    micro_ok = (
        abs(micro_score) > 0.25
        and z_abs > 0.40
        and spread <= 0.03
        and oracle_age <= 150
    )

    if not (z_abs >= Z_req or micro_ok):
        return None

    # 6. Edge check — MUST match commit formula exactly:
    #    edge = p_side − ask − fee(ask)
    #    with latency drift correction so fast brain's edge estimate
    #    reflects where the probability will be when commit re-evaluates.
    p_token = p_cone if side == "UP" else (1.0 - p_cone)

    # Latency drift: adjust p_token for oracle staleness.
    # BTC velocity estimated from RTDS consecutive prices.
    _oracle_age_f = float(oracle_age)
    _T_sec = float(state.sec_remaining) if not np.isnan(state.sec_remaining) else 300.0
    _btc_vel = 0.0
    if (not np.isnan(RTDS.prev_price) and RTDS.prev_price > 0
            and not np.isnan(RTDS.price) and RTDS.price > 0
            and _oracle_age_f > 0):
        _btc_vel = (RTDS.price - RTDS.prev_price) / max(0.5, _oracle_age_f / 1000.0)
    p_token = _latency_adjust_probability(
        p_token, _btc_vel, _oracle_age_f, _T_sec,
    )

    if p_token <= 0.50:
        return None

    edge_live = p_token - ask - fee_per_share(ask)
    # Floor at 0.015: fast brain should only trigger when move is large
    # enough to survive fees + spread. Eliminates noise fires.
    _min_edge = max(0.015, float(edge_target or 0.01) * 0.55)
    if edge_live < _min_edge:
        return None

    # 7. Build payload
    token_id = UP_TOKEN_ID if side == "UP" else DOWN_TOKEN_ID
    return {
        "action": "ORDER", "side": side, "token_id": token_id,
        "price": round(float(ask), 2), "order_side": "BUY",
        "edge": round(edge_live, 5),
        "edge_target": float(edge_target or 0.01),
        "p_cone": float(p_cone), "z": float(z_ema_val), "z_ema": float(z_ema_val),
        "sigma_1m": float(state.sigma_1m) if np.isfinite(state.sigma_1m) else 0.001,
        "regime": str(debug.get("regime", "NORMAL")),
        "spread_tier": "maker_preferred", "mode": "fast_brain",
        "micro_score": round(micro_score, 3), "micro_accel": micro_ok,
        "signal_bid": round(float(snap.best_bid), 4),
        "signal_ask": round(float(snap.best_ask), 4),
        "fire_id": f"{int(ms_now())}_{side}_{token_id}_fast",
        "flow": 0.0, "signal_type": "FIRE_FAST_BRAIN",
        "_t_mult": t_mult, "_Z_req": round(Z_req, 4),
    }


async def execution_brain(eq: asyncio.Queue) -> None:
    """
    Fast execution loop (80ms tick).  Uses cached model outputs from the
    slow brain_loop to detect time-sensitive microstructure opportunities
    that appear and vanish within 100-300ms.
    """
    global RISK_BUDGET
    logger.info("FAST_BRAIN: started (80ms tick)")
    _last_err_log_ms = 0
    _vac_cd_until: Dict[str, int] = {"UP": 0, "DOWN": 0}   # per-side vacuum cooldown
    _VAC_CD_MS = 1200  # 1.2s between vacuum fires on same side

    while True:
        await asyncio.sleep(_FAST_BRAIN_INTERVAL)

        try:
            # ── Basic state guards ──
            if np.isnan(STATE.open_price) or STATE.trading_suspended:
                continue
            if SIMULATION_MODE:
                continue

            up_snap = BOOK_CACHE.get(UP_TOKEN_ID)
            dn_snap = BOOK_CACHE.get(DOWN_TOKEN_ID)
            if not up_snap or not dn_snap:
                continue

            _T = STATE.sec_remaining
            if np.isnan(_T) or _T > WINDOW_HI or _T <= WINDOW_LO:
                continue

            # Don't fire in dead late-joined windows
            if _T < 60 and FIRST_REAL_BOOK_MS == 0:
                continue
            if CIRCUIT_BREAKER_ACTIVE or SHARPE_PAUSED or DAY_KILL_ACTIVE:
                continue

            now_ms_val = int(ms_now())

            # ── LIQUIDITY VACUUM SNIPER (LVS) ──────────────────────────
            # Detects rapid depth evaporation and fires an immediate taker
            # order before the mid-price officially adjusts.  Evaluates
            # both sides independently, fires at most one per tick.
            _lvs_fired = False
            for _vac_side, _vac_snap, _vac_tid, _vac_pos in (
                ("UP", up_snap, UP_TOKEN_ID, POS_UP),
                ("DOWN", dn_snap, DOWN_TOKEN_ID, POS_DOWN),
            ):
                # Only fire when flat on this side
                if float(_vac_pos.inventory) > 0:
                    continue

                _vac_bid = float(_vac_snap.best_bid)
                _vac_ask = float(_vac_snap.best_ask)
                _vac_spread = max(0.0, _vac_ask - _vac_bid)
                _vac_depth = float(_vac_snap.bid_size + _vac_snap.ask_size)

                # Rolling depth history (15 ticks ≈ 1.2s at 80ms)
                _dh_key = f"_depth_hist_{_vac_side}"
                if not hasattr(execution_brain, _dh_key):
                    setattr(execution_brain, _dh_key, deque(maxlen=15))
                _dh = getattr(execution_brain, _dh_key)
                _dh.append((now_ms_val, _vac_depth))

                if len(_dh) < 6:
                    continue

                # Depth velocity (shares/sec)
                _t0, _d0 = _dh[0]
                _t1, _d1 = _dh[-1]
                _dt = max(1.0, (_t1 - _t0)) / 1000.0
                _vac_vel = (_d1 - _d0) / _dt

                # Vacuum trigger: depth collapsing fast
                _vacuum_on = (_vac_vel < -80.0) or (_vac_depth < 0.55 * _d0)
                if not _vacuum_on:
                    continue

                # Per-side vacuum cooldown — prevents clustered fires
                if now_ms_val < _vac_cd_until.get(_vac_side, 0):
                    continue

                # ── Non-negotiable guardrails ──
                _vac_oracle_px, _vac_oracle_src, _vac_oracle_age = get_best_oracle_price()
                _vac_oracle_age = int(_vac_oracle_age)
                _vac_book_age = int(now_ms_val - _vac_snap.last_update)
                if _vac_oracle_age > 250:   continue
                if _vac_book_age > 150:     continue
                if _vac_spread > 0.03:      continue
                if _vac_ask >= 0.98:        continue
                if _vac_bid <= 0.02:        continue
                if _vac_depth < 20:         continue

                # Z-score conviction gate: never fire without directional signal
                _vac_z_raw = abs(float(LATEST_DEBUG.get("z_ema", 0.0) or 0.0))
                if _vac_z_raw < 0.15:
                    continue

                # Direction: model probability + imbalance override
                _vac_p_cone = float(LATEST_DEBUG.get("p_cone", 0.5) or 0.5)
                _vac_imb = (float(_vac_snap.bid_size) - float(_vac_snap.ask_size)) / max(1.0, _vac_depth)
                if abs(_vac_imb) > 0.25:
                    _vac_dir = "UP" if _vac_imb > 0 else "DOWN"
                else:
                    _vac_dir = "UP" if _vac_p_cone >= 0.5 else "DOWN"

                if _vac_dir != _vac_side:
                    continue

                # Edge check (must survive fees + slippage)
                _p_win = _vac_p_cone if _vac_side == "UP" else (1.0 - _vac_p_cone)
                _vac_edge = _p_win - _vac_ask - fee_per_share(_vac_ask)
                if _vac_edge < 0.010:
                    continue

                # Shared fast-brain guards
                if not fire_allowed(_vac_tid, "BUY", "vacuum_sniper"):
                    continue
                if now_ms_val - LAST_ENTRY_MS.get(_vac_side, 0) < ENTRY_COOLDOWN_MS:
                    continue
                _vac_uw = UNWIND_CTRLS.get(_vac_side)
                if _vac_uw and _vac_uw.state != "FLAT":
                    continue
                if str(REGIME.label) in ("BURST", "FAST_TAIL", "PANIC"):
                    continue

                # Sizing: same confidence-adaptive model as fast brain.
                # Guardrails are already strict (oracle≤250ms, book≤150ms,
                # depth≥20, flat-only) so sizing need not be penalised.
                _vac_wallet = float(WINDOW_BANKROLL)
                _vac_z_abs = _vac_z_raw  # already computed above in z-gate
                if _vac_z_abs < 0.55:    _vac_sig_mult = 0.15
                elif _vac_z_abs < 0.75:  _vac_sig_mult = 0.25
                elif _vac_z_abs < 1.10:  _vac_sig_mult = 0.40
                else:                    _vac_sig_mult = 0.55
                _vac_et = float(LATEST_DEBUG.get("edge_target", 0.02) or 0.02)
                _vac_edge_ratio = _vac_edge / max(_vac_et, 1e-6)
                _vac_edge_mult = min(2.5, max(0.5, _vac_edge_ratio))
                _vac_spend = (_vac_wallet * 0.30) * _vac_sig_mult * _vac_edge_mult
                # ── MRSE: Regime size scaling ──
                _vac_regime_mult = max(0.30, float(REGIME.current_params.size_multiplier))
                _vac_spend *= _vac_regime_mult
                # ── Loss streak penalty ──
                _vac_spend *= LOSS_STREAK_KELLY_PENALTY
                _vac_size = max(1, math.floor(_vac_spend / max(0.01, _vac_ask)))

                # Exposure cap
                _vac_side_spent = STACK_EXPOSURE.get(_vac_side, 0.0)
                _vac_cap = _vac_wallet * MAX_WINDOW_EXPOSURE_FRAC
                if _vac_side_spent + (_vac_size * _vac_ask) > _vac_cap:
                    _vac_room = max(0.0, _vac_cap - _vac_side_spent)
                    _vac_size = max(0, math.floor(_vac_room / max(0.01, _vac_ask)))
                    if _vac_size <= 0:
                        continue

                # Tail risk clamp
                if _vac_wallet > 0:
                    _vac_size = max(1, min(_vac_size, math.floor(
                        TAIL_RISK.clamp_size(_vac_size * _vac_ask, _vac_wallet) / _vac_ask
                    )))

                # ── MRSE: Regime min_ev scaling for vacuum sniper ──
                _vac_min_edge = max(0.010, max(0.010, _vac_edge * 0.35) * float(REGIME.current_params.min_ev_multiplier))

                logger.info(
                    f"VACUUM_SNIPER_FIRE: side={_vac_side} ask={_vac_ask:.2f} "
                    f"size={_vac_size} vel={_vac_vel:.1f} depth={_vac_depth:.1f} "
                    f"spr={_vac_spread:.3f} edge={_vac_edge:.4f} "
                    f"z={_vac_z_abs:.2f} sig_m={_vac_sig_mult:.2f} "
                    f"edge_m={_vac_edge_mult:.2f} spend=${_vac_spend:.2f}"
                )

                _vac_req = {
                    "action": "ORDER",
                    "side": _vac_side,
                    "token_id": _vac_tid,
                    "order_side": "BUY",
                    "price": round(_vac_ask, 2),
                    "size": float(_vac_size),
                    "_is_fast_brain": True,
                    "mode": "vacuum_sniper",
                    "execution_mode": "efa_cross",
                    "spread_tier": "taker_allowed",
                    "signal_ask": float(_vac_ask),
                    "signal_bid": float(_vac_bid),
                    "min_edge_commit": float(_vac_min_edge),
                    "edge": round(_vac_edge, 5),
                    "edge_target": max(0.01, _vac_edge),
                    "vacuum_vel": float(_vac_vel),
                    "depth_total": float(_vac_depth),
                    "spread": float(_vac_spread),
                    "p_cone": float(_vac_p_cone),
                    "z": float(LATEST_DEBUG.get("z_ema", 0.0) or 0.0),
                    "z_ema": float(LATEST_DEBUG.get("z_ema", 0.0) or 0.0),
                    "fire_id": f"{now_ms_val}_{_vac_side}_{_vac_tid}_vacuum",
                    "signal_type": "VACUUM_SNIPER",
                }

                # Route through EXEC_FSM for lifecycle tracking
                _vac_fsm = EXEC_FSM.request(_vac_req, now_ms_val)
                if not _vac_fsm:
                    logger.debug(f"VACUUM_SNIPER_FSM_BLOCK: {_vac_side}")
                    continue

                _vac_fsm["_is_fast_brain"] = True
                await eq.put(_vac_fsm)
                logger.info(
                    f"FAST_ORDER_DISPATCH: {_vac_fsm['side']} "
                    f"{_vac_fsm.get('size', _vac_size)}@"
                    f"{_vac_fsm.get('price', _vac_ask)} [mode=vacuum_sniper] "
                    f"intent={_vac_fsm.get('intent_id', '?')[:8]}"
                )
                confirm_sniper_fire()
                LAST_ENTRY_MS[_vac_side] = now_ms_val
                _vac_cd_until[_vac_side] = now_ms_val + _VAC_CD_MS
                POSITION_STACK[_vac_side] = POSITION_STACK.get(_vac_side, 0) + 1
                STACK_LAST_Z[_vac_side] = abs(float(LATEST_DEBUG.get("z_ema", 0.0) or 0.0))
                STACK_LAST_EDGE[_vac_side] = float(_vac_edge)
                STACK_EXPOSURE[_vac_side] = STACK_EXPOSURE.get(_vac_side, 0.0) + (_vac_size * _vac_ask)
                _lvs_fired = True
                break  # One side per tick

            if _lvs_fired:
                continue
            # ── END LVS ────────────────────────────────────────────────

            # ── Fast decision ──
            _lat = float(LATEST_DEBUG.get("_lat_mult", 1.0) or 1.0)
            decision = _decide_edge_fast(up_snap, dn_snap, STATE, LATEST_DEBUG, _lat)
            if decision is None:
                continue

            side = decision["side"]
            token_id = decision["token_id"]
            limit_price = decision["price"]
            edge_val = decision["edge"]
            z_fire = decision["z"]
            now_ms_val = int(ms_now())

            # ── Shared guards (same global state as slow brain) ──
            if not fire_allowed(token_id, "BUY", "fast_brain"):
                continue
            if now_ms_val - LAST_ENTRY_MS.get(side, 0) < ENTRY_COOLDOWN_MS:
                continue

            _entry_ctrl = UNWIND_CTRLS.get(side)
            if _entry_ctrl and _entry_ctrl.state != "FLAT":
                continue
            if str(REGIME.label) in ("BURST", "FAST_TAIL", "PANIC"):
                continue

            # ── Risk-budget sizing (same model as slow brain) ──
            wallet = float(WINDOW_BANKROLL)
            _z_abs = abs(z_fire) if np.isfinite(z_fire) else 0.0
            if _z_abs < 0.55:    signal_mult = 0.10
            elif _z_abs < 0.75:  signal_mult = 0.20
            elif _z_abs < 1.10:  signal_mult = 0.35
            else:                signal_mult = 0.50

            edge_target_sz = float(decision.get("edge_target", 0.01))
            edge_ratio = edge_val / max(edge_target_sz, 1e-6) if edge_val > 0 else 0.0
            edge_mult = min(2.0, max(0.0, edge_ratio))

            spend = (wallet * 0.30) * signal_mult * edge_mult
            # ── MRSE: Regime size scaling ──
            _fb_size_mult = max(0.30, float(REGIME.current_params.size_multiplier))
            spend *= _fb_size_mult
            # ── Loss streak penalty ──
            spend *= LOSS_STREAK_KELLY_PENALTY
            capped_size = max(1, math.floor(spend / max(0.01, limit_price)))

            # Stacking check
            _stack_count = POSITION_STACK.get(side, 0)
            if _stack_count > 0:
                _last_z = STACK_LAST_Z.get(side, 0.0)
                _last_edge = STACK_LAST_EDGE.get(side, 0.0)
                if _z_abs > _last_z + 0.08 and edge_val > _last_edge:
                    capped_size = max(1, math.floor(capped_size * (1.0 + _stack_count * 0.6)))
                else:
                    continue

            # Exposure cap
            _side_spent = STACK_EXPOSURE.get(side, 0.0)
            _cap = wallet * MAX_WINDOW_EXPOSURE_FRAC
            if _side_spent + (capped_size * limit_price) > _cap:
                _room = max(0.0, _cap - _side_spent)
                capped_size = max(0, math.floor(_room / max(0.01, limit_price)))
                if capped_size <= 0:
                    continue

            # Risk budget + position limits
            collateral = max(0.0, wallet)
            liq = portfolio_liquidation_value(up_snap.best_bid, dn_snap.best_bid)
            a_mult, b_mult, _why = regime_risk_multipliers()
            equity = float(collateral + liq + SESSION_PNL)
            dd_mult = drawdown_risk_multiplier(equity)
            a = max(RISK_A_MIN, min(RISK_A_MAX, RISK_A_BASE * a_mult * dd_mult))
            b = max(RISK_B_MIN, min(RISK_B_MAX, RISK_B_BASE * b_mult * dd_mult))
            _rb = a * collateral + b * liq
            gross_before = liq
            if gross_before + (capped_size * limit_price) > _rb:
                capped_size = int(max(1, math.floor(max(0.0, _rb - gross_before) / max(0.01, limit_price))))

            MAX_GROSS = int(os.getenv("MAX_GROSS_SHARES", "150"))
            MAX_NET = int(os.getenv("MAX_NET_SHARES", "100"))
            if portfolio_gross_shares() + capped_size > MAX_GROSS:
                capped_size = max(1, int(MAX_GROSS - portfolio_gross_shares()))
            _net_after = abs(portfolio_net_shares() + (capped_size if side == "UP" else -capped_size))
            if _net_after > MAX_NET:
                _room = int(MAX_NET - abs(portfolio_net_shares()))
                if _room <= 0:
                    continue
                capped_size = min(capped_size, _room)

            if capped_size <= 0:
                continue

            # Tail risk clamp
            bankroll = max(0.0, wallet)
            if bankroll > 0:
                capped_size = max(1, min(capped_size, math.floor(TAIL_RISK.clamp_size(capped_size * limit_price, bankroll) / limit_price)))

            # ── Fire ──
            decision["size"] = capped_size
            decision["min_edge_commit"] = max(0.005, round(max(0.005, edge_target_sz * 0.35) * float(REGIME.current_params.min_ev_multiplier) * (1.0 + max(0.0, _lat - 1.0) * 0.6) * (0.70 if LATEST_DEBUG.get("endgame_active") else 1.0), 5))
            decision["edge_buffer_dyn"] = 0.005
            decision["edge_target_exec"] = round(edge_target_sz + 0.005, 5)
            decision["micro_decay_why"] = "fast_brain"
            decision["lag50_ms"] = 0.0

            # Huge z + tight spread → instant EFA cross, skip maker ladder
            _fast_spread = decision["signal_ask"] - decision["signal_bid"]
            if _z_abs > 2.0 and _fast_spread <= 0.01:
                decision["spread_tier"] = "taker_allowed"
                decision["execution_mode"] = "efa_cross"

            # ── MRSE: Momentum-aware fast brain tier boost ──
            _fb_mom_dir = int(LATEST_DEBUG.get("mom_dir", 0))
            _fb_mom_regime = str(getattr(MOMENTUM, "regime", "MR"))
            _fb_is_cont = (side == "UP" and _fb_mom_dir > 0) or (side == "DOWN" and _fb_mom_dir < 0)
            if _fb_mom_regime == "MOM" and _fb_is_cont and _z_abs > 1.0:
                decision["spread_tier"] = "taker_allowed"
                decision["execution_mode"] = "efa_cross"
                decision["mode"] = "momentum_cross"
            # ── MRSE: Endgame fast brain tier boost ──
            if LATEST_DEBUG.get("endgame_active") and _z_abs > 1.0:
                decision["spread_tier"] = "taker_allowed"
                decision["execution_mode"] = "efa_cross"
                decision["mode"] = "endgame_cross"

            logger.info(
                f"FAST_BRAIN_FIRE: side={side} z={z_fire:.3f} "
                f"Z_req={decision.get('_Z_req', 0):.3f} "
                f"t_mult={decision.get('_t_mult', 1):.2f} "
                f"edge={edge_val:.4f} spread={decision['signal_ask'] - decision['signal_bid']:.3f} "
                f"size={capped_size}"
            )

            # Route through EXEC_FSM for lifecycle tracking + dedup
            req = EXEC_FSM.request(decision, now_ms_val)
            if not req:
                logger.debug(f"FAST_BRAIN_FSM_BLOCK: {side} (FSM rejected)")
                continue
            req["_is_fast_brain"] = True
            await eq.put(req)
            logger.info(
                f"FAST_ORDER_DISPATCH: {req['side']} {req.get('size', capped_size)}@"
                f"{req.get('price', limit_price)} intent={req.get('intent_id', '?')[:8]}"
            )
            confirm_sniper_fire()
            LAST_ENTRY_MS[side] = now_ms_val
            POSITION_STACK[side] = POSITION_STACK.get(side, 0) + 1
            STACK_LAST_Z[side] = _z_abs
            STACK_LAST_EDGE[side] = float(edge_val) if np.isfinite(edge_val) else 0.0
            STACK_EXPOSURE[side] = STACK_EXPOSURE.get(side, 0.0) + (capped_size * limit_price)

        except Exception as e:
            _now_err = int(ms_now())
            if _now_err - _last_err_log_ms > 5000:
                logger.warning(f"FAST_BRAIN_ERR: {e}")
                _last_err_log_ms = _now_err

def _on_rtds_price(price: float, ts_ms: int) -> None:
    STRIKE_CAPTURE.feed(price, ts_ms)
    TAIL_RISK.feed_oracle(price, ts_ms)
    _update_sigma(price, ts_ms)
    _basis_ref = STATE.cb_price if (STATE.cb_ts_ms > 0 and not np.isnan(STATE.cb_price)
                                     and (ms_now() - STATE.cb_ts_ms) < 5000) else STATE.btc_price
    if not np.isnan(_basis_ref) and _basis_ref > 0:
        BASIS.update(price, _basis_ref)

    # ── RTDS ground truth label for predictor harness ──
    if not np.isnan(RTDS.prev_price) and abs(price - RTDS.prev_price) > 0.01:
        LATEST_DEBUG["rtds_changed"] = True
        LATEST_DEBUG["rtds_change_ms"] = ms_now()
        LATEST_DEBUG["rtds_p_update_at_change"] = ORACLE_LEAD.p_update

async def main() -> None:
    global MARKET_ID, UP_TOKEN_ID, DOWN_TOKEN_ID, WINDOW_OPEN_MS, FIRST_REAL_BOOK_MS
    logger.info("=" * 60)
    logger.info("PolyBot v2 starting — Chainlink RTDS oracle mode")
    logger.info("=" * 60)

    loop = asyncio.get_running_loop()
    info = None
    for _disc_attempt in range(60):
        info = await loop.run_in_executor(None, _auto_discover_market_sync)
        if info: break
        logger.warning(f"No active market found. Retrying in 10s… ({_disc_attempt+1}/60)")
        await asyncio.sleep(10)
    if not info: return

    MARKET_ID, UP_TOKEN_ID, DOWN_TOKEN_ID, WINDOW_OPEN_MS, FIRST_REAL_BOOK_MS = info["market_id"], info["up_token"], info["down_token"], ms_now(), 0
    for _tid in (UP_TOKEN_ID, DOWN_TOKEN_ID):
        if _tid not in POLY_STATE: POLY_STATE[_tid] = {"bid": 0.0, "ask": 1.0, "bid_size": 0.0, "ask_size": 0.0, "last_update": 0, "source": "init"}
    FLOW.set_tokens(UP_TOKEN_ID, DOWN_TOKEN_ID)
    GOLDSKY.set_market(MARKET_ID, UP_TOKEN_ID, DOWN_TOKEN_ID)

    await loop.run_in_executor(None, _seed_book_from_rest)
    global WINDOW_BANKROLL
    WINDOW_BANKROLL = min(float(await loop.run_in_executor(None, get_available_usdc_balance)), WINDOW_SPEND_CAP_USD)
    await loop.run_in_executor(None, _prime_tick_size_cache, UP_TOKEN_ID)
    await loop.run_in_executor(None, _prime_tick_size_cache, DOWN_TOKEN_ID)

    if client is not None and UP_TOKEN_ID:
        try: set_market_fee_rate(client.get_fee_rate_bps(UP_TOKEN_ID))
        except Exception: pass

    await asyncio.gather(
        chainlink_rtds_task(on_price=_on_rtds_price),
        binance_futures_task(),
        coinbase_ws_task(),
        polymarket_book_task("wss://ws-subscriptions-clob.polymarket.com/ws/market"),
        execution_loop(),
        market_clock_task(info["end_time"]),
        brain_loop(execution_queue),
        execution_brain(execution_queue),   # Fast brain (80ms tick)
        GOLDSKY.poll_task(),
        watchdog_task(),
        dashboard_task(),
    )

async def watchdog_task():
    while True:
        await asyncio.sleep(1)
        rtds_age, cb_age_s = RTDS.age_ms() / 1000.0, (ms_now() - STATE.btc_ts_ms) / 1000.0 if STATE.btc_ts_ms > 0 else 999.0
        if rtds_age > 10.0 and cb_age_s > 10.0:
            if not STATE.trading_suspended:
                STATE.trading_suspended = True
        elif STATE.trading_suspended:
            STATE.trading_suspended = False

if __name__ == "__main__":
    try: asyncio.run(main())
    except KeyboardInterrupt: logger.info("Bot stopped by user.")
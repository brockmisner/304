# micro_predictor.py — Short-horizon Microstructure Directional Predictor
"""
Exploits order-book imbalance + trade acceleration to predict
price movement 150–300 ms ahead.

Professional market-making bots use this to front-run liquidity
shifts before the visible price changes.

Inputs (already logged):
    trade_vel  — trades/sec from FLOW
    imbalance  — bid/ask size imbalance from L2
    spread     — best_ask - best_bid

Output:
    score in [-1, +1]
    +1 = strong upward pressure (buy signal)
    -1 = strong downward pressure (sell signal)

Usage:
    MICRO = MicroPredictor()
    score = MICRO.score(trade_vel=3.2, imbalance=0.4, spread=0.03)
"""
from __future__ import annotations

import math
from collections import deque


class MicroPredictor:
    """
    Combines trade velocity acceleration, imbalance momentum,
    and spread compression into a single directional micro-signal.
    """

    def __init__(self, window: int = 40):
        self.trade_vel_hist: deque[float] = deque(maxlen=window)
        self.imbalance_hist: deque[float] = deque(maxlen=window)

    def score(self, trade_vel: float, imbalance: float, spread: float) -> float:
        """
        Predict short-term directional pressure.

        Args:
            trade_vel:  trades/sec (from FLOW or L2 prints)
            imbalance:  signed bid/ask size imbalance [-1, +1]
            spread:     best_ask - best_bid

        Returns:
            float in [-1.0, +1.0]:
              >0 = upward pressure (buy)
              <0 = downward pressure (sell)
        """
        self.trade_vel_hist.append(trade_vel)
        self.imbalance_hist.append(imbalance)

        # ── Acceleration of participation ──
        # Positive dv = velocity picking up (someone is aggressively hitting)
        avg_vel = sum(self.trade_vel_hist) / len(self.trade_vel_hist) if self.trade_vel_hist else 0.0
        dv = trade_vel - avg_vel

        # ── Imbalance momentum ──
        # Positive di = imbalance shifting toward bids (buy pressure building)
        avg_imb = sum(self.imbalance_hist) / len(self.imbalance_hist) if self.imbalance_hist else 0.0
        di = imbalance - avg_imb

        # ── Spread compression factor ──
        # Tight spread often precedes a move; wider spread = less signal
        # Linear ramp: spread < 0.05 contributes positively, above = 0
        spread_factor = max(0.0, 0.05 - spread) * 20.0  # peaks at 1.0 when spread=0

        # ── Composite score ──
        # dv: velocity accel (moderate weight — noisy but fast)
        # di: imbalance shift (high weight — most predictive)
        # spread_factor: spread tightening (low weight — confirming signal)
        raw = (0.45 * dv) + (2.0 * di) + (0.5 * spread_factor)

        return max(-1.0, min(1.0, raw))

    def reset(self):
        """Clear history (e.g., on window rollover)."""
        self.trade_vel_hist.clear()
        self.imbalance_hist.clear()

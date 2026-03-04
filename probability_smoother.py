# probability_smoother.py — EMA Smoother for Cone Probability
"""
Smooths p_cone with an exponential moving average so micro-noise
in the BTC feed doesn't cause edge to flip sign tick-to-tick.

Without smoothing:
    p_cone: 0.73 → 0.69 → 0.74 → 0.70
    edge:   +0.06 → -0.01 → +0.07 → +0.00  (flips, missed entries)

With smoothing (alpha=0.18):
    p_cone: 0.73 → 0.72 → 0.73 → 0.72
    edge:   +0.06 → +0.05 → +0.06 → +0.05  (stable, fires correctly)

Usage:
    P_SMOOTH = ProbSmoother(alpha=0.18)
    p_cone = P_SMOOTH.update(p_cone)
"""
from __future__ import annotations


class ProbSmoother:
    """
    Simple EMA smoother for probability estimates.

    alpha controls responsiveness:
        0.10 = very smooth (slow to react, best for calm regimes)
        0.18 = balanced (default — filters tick noise, preserves trends)
        0.30 = light smoothing (fast reaction, still kills single-tick spikes)
    """

    def __init__(self, alpha: float = 0.15):
        self.alpha = alpha
        self.p_last: float | None = None

    def update(self, p_raw: float) -> float:
        """Apply EMA smoothing. Returns smoothed probability."""
        if self.p_last is None:
            self.p_last = p_raw
        else:
            self.p_last = (
                self.alpha * p_raw
                + (1.0 - self.alpha) * self.p_last
            )
        return self.p_last

    def reset(self):
        """Clear state (call on window rollover)."""
        self.p_last = None

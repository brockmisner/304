# edge_attribution.py
# Tracks which signals actually make money — per-trade PnL attribution
# by signal_type, execution_mode, regime, and spread bucket.

import json
import logging
import os
import statistics
from collections import defaultdict, deque
from dataclasses import dataclass, field, asdict
from typing import Dict, Any, List, Optional

logger = logging.getLogger("polybot")


# ═══════════════════════════════════════════════════════════════════
# Configuration
# ═══════════════════════════════════════════════════════════════════

@dataclass
class AttributionConfig:
    log_dir: str = "logs"
    min_tick_interval_ms: int = 100
    window: int = 1000          # rolling window for analytics
    report_every: int = 1       # print report every N windows


# ═══════════════════════════════════════════════════════════════════
# Trade record — one per closed trade (exit fill or settlement)
# ═══════════════════════════════════════════════════════════════════

@dataclass
class TradeRecord:
    ts: int                     # epoch ms
    side: str                   # UP / DOWN
    signal: str                 # entry signal: mispricing, fast_brain, vacuum_sniper, ...
    exec_mode: str              # FAK_FALLBACK, ADAPTIVE_MAKER, efa_cross, ...
    regime: str                 # CALM, NORMAL, HIGH_VOL, ...
    spread: float               # spread at entry
    z: float                    # z-score at entry
    edge_pred: float            # predicted edge at entry
    edge_realized: float        # actual edge (p_side - ask - fee at exit, or settlement)
    pnl: float                  # realised PnL in $
    size: float                 # position size (shares)
    entry_price: float          # avg entry price
    exit_price: float           # avg exit price or settlement value
    hold_ms: int = 0            # hold duration in ms
    exit_reason: str = ""       # why we exited: settle_win, settle_lose, sell_fill


# ═══════════════════════════════════════════════════════════════════
# Attribution Engine
# ═══════════════════════════════════════════════════════════════════

class EdgeAttribution:

    def __init__(self, config: AttributionConfig):
        self.cfg = config
        os.makedirs(config.log_dir, exist_ok=True)

        # ── Existing JSONL loggers (backward compat) ──
        self.tick_file = os.path.join(config.log_dir, "edge_ticks.jsonl")
        self.exec_file = os.path.join(config.log_dir, "edge_exec.jsonl")
        self.attr_file = os.path.join(config.log_dir, "edge_trades.jsonl")
        self.last_tick = 0

        # ── Rolling trade window ──
        self.trades: deque = deque(maxlen=config.window)
        self.total_trades: int = 0
        self.total_pnl: float = 0.0
        self._windows_since_report: int = 0

    # ─────────────────────────────────────────
    # Tick snapshot (unchanged)
    # ─────────────────────────────────────────

    def log_tick(self, now_ms: int, features: Dict[str, Any], decision):
        if now_ms - self.last_tick < self.cfg.min_tick_interval_ms:
            return
        self.last_tick = now_ms
        rec = {"ts": now_ms, "features": features, "decision": decision}
        with open(self.tick_file, "a") as f:
            f.write(json.dumps(rec) + "\n")

    # ─────────────────────────────────────────
    # Execution event (unchanged)
    # ─────────────────────────────────────────

    def log_exec(
        self, ts, intent_id, side, action, mode, price, size_req, state,
        order_id, filled_qty, avg_price, realized_edge, realized_pnl,
        detail="", tags=None
    ):
        rec = {
            "ts": ts, "intent_id": intent_id, "side": side, "action": action,
            "mode": mode, "price": price, "size_req": size_req, "state": state,
            "order_id": order_id, "filled_qty": filled_qty, "avg_price": avg_price,
            "realized_edge": realized_edge, "realized_pnl": realized_pnl,
            "detail": detail, "tags": tags or {}
        }
        with open(self.exec_file, "a") as f:
            f.write(json.dumps(rec) + "\n")

    # ─────────────────────────────────────────
    # Trade attribution recording
    # ─────────────────────────────────────────

    def record_trade(self, record: TradeRecord):
        """Record a completed trade for attribution analytics."""
        self.trades.append(record)
        self.total_trades += 1
        self.total_pnl += record.pnl

        # Persist to JSONL for offline analysis
        try:
            with open(self.attr_file, "a") as f:
                f.write(json.dumps(asdict(record)) + "\n")
        except Exception:
            pass  # never crash the bot for logging

    # ─────────────────────────────────────────
    # On window end — maybe print report
    # ─────────────────────────────────────────

    def on_window_end(self):
        """Call at every window boundary. Prints report every N windows."""
        self._windows_since_report += 1
        if self._windows_since_report >= self.cfg.report_every:
            self._windows_since_report = 0
            self.summarize()

    # ─────────────────────────────────────────
    # Analytics (computed from rolling deque)
    # ─────────────────────────────────────────

    def _bucket_stats(self, key_fn) -> Dict[str, Dict]:
        """Bucket trades by key_fn and compute stats per bucket."""
        buckets: Dict[str, List[float]] = defaultdict(list)
        edge_buckets: Dict[str, List[float]] = defaultdict(list)
        size_buckets: Dict[str, List[float]] = defaultdict(list)
        for t in self.trades:
            k = key_fn(t)
            if k:
                buckets[k].append(t.pnl)
                edge_buckets[k].append(t.edge_pred)
                size_buckets[k].append(t.size * t.entry_price)

        result = {}
        for k, pnls in buckets.items():
            n = len(pnls)
            if n < 2:
                continue
            avg_pnl = statistics.mean(pnls)
            win_rate = sum(1 for p in pnls if p > 0) / n
            avg_edge = statistics.mean(edge_buckets[k]) if edge_buckets[k] else 0.0
            avg_spend = statistics.mean(size_buckets[k]) if size_buckets[k] else 0.0
            total = sum(pnls)
            result[k] = {
                "n": n, "avg_pnl": avg_pnl, "total_pnl": total,
                "win_rate": win_rate, "avg_edge": avg_edge, "avg_spend": avg_spend,
            }
        return dict(sorted(result.items(), key=lambda x: x[1]["avg_pnl"], reverse=True))

    def summarize(self):
        """Print attribution report to logger."""
        n = len(self.trades)
        if n < 3:
            return

        logger.info("=" * 60)
        logger.info("EDGE ATTRIBUTION REPORT  (rolling %d trades, %d total)",
                     n, self.total_trades)
        logger.info("=" * 60)

        # ── Signal Performance ──
        sig_stats = self._bucket_stats(lambda t: t.signal)
        if sig_stats:
            logger.info("  Signal Performance")
            logger.info("  %-22s %8s %6s %6s %8s %6s",
                        "signal", "avg_pnl", "win%", "n", "tot_pnl", "edge")
            logger.info("  " + "-" * 56)
            for k, s in sig_stats.items():
                logger.info("  %-22s %+8.4f %5.0f%% %6d %+8.3f %6.4f",
                            k, s["avg_pnl"], s["win_rate"] * 100, s["n"],
                            s["total_pnl"], s["avg_edge"])

        # ── Execution Mode ──
        exec_stats = self._bucket_stats(lambda t: t.exec_mode)
        if exec_stats:
            logger.info("")
            logger.info("  Execution Mode")
            logger.info("  %-22s %8s %6s %6s %8s",
                        "exec_mode", "avg_pnl", "win%", "n", "tot_pnl")
            logger.info("  " + "-" * 56)
            for k, s in exec_stats.items():
                logger.info("  %-22s %+8.4f %5.0f%% %6d %+8.3f",
                            k, s["avg_pnl"], s["win_rate"] * 100, s["n"],
                            s["total_pnl"])

        # ── Regime Performance ──
        reg_stats = self._bucket_stats(lambda t: t.regime)
        if reg_stats:
            logger.info("")
            logger.info("  Regime Performance")
            logger.info("  %-22s %8s %6s %6s %8s",
                        "regime", "avg_pnl", "win%", "n", "tot_pnl")
            logger.info("  " + "-" * 56)
            for k, s in reg_stats.items():
                logger.info("  %-22s %+8.4f %5.0f%% %6d %+8.3f",
                            k, s["avg_pnl"], s["win_rate"] * 100, s["n"],
                            s["total_pnl"])

        # ── Spread Impact ──
        def _spread_bucket(t):
            if t.spread <= 0.01: return "spread<=0.01"
            elif t.spread <= 0.02: return "spread<=0.02"
            elif t.spread <= 0.03: return "spread<=0.03"
            else: return "spread>0.03"
        spr_stats = self._bucket_stats(_spread_bucket)
        if spr_stats:
            logger.info("")
            logger.info("  Spread Impact")
            logger.info("  %-22s %8s %6s %6s %8s",
                        "spread", "avg_pnl", "win%", "n", "tot_pnl")
            logger.info("  " + "-" * 56)
            for k, s in spr_stats.items():
                logger.info("  %-22s %+8.4f %5.0f%% %6d %+8.3f",
                            k, s["avg_pnl"], s["win_rate"] * 100, s["n"],
                            s["total_pnl"])

        # ── Side Performance ──
        side_stats = self._bucket_stats(lambda t: t.side)
        if side_stats:
            logger.info("")
            logger.info("  Side Performance")
            logger.info("  %-22s %8s %6s %6s %8s",
                        "side", "avg_pnl", "win%", "n", "tot_pnl")
            logger.info("  " + "-" * 56)
            for k, s in side_stats.items():
                logger.info("  %-22s %+8.4f %5.0f%% %6d %+8.3f",
                            k, s["avg_pnl"], s["win_rate"] * 100, s["n"],
                            s["total_pnl"])

        # ── Overall ──
        all_pnl = [t.pnl for t in self.trades]
        logger.info("")
        logger.info("  Overall: avg=%+.4f  total=%+.3f  win%%=%.0f%%  n=%d  session_total=%+.3f",
                     statistics.mean(all_pnl), sum(all_pnl),
                     sum(1 for p in all_pnl if p > 0) / n * 100,
                     n, self.total_pnl)
        logger.info("=" * 60)

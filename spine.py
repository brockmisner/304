# spine.py — Decision Spine for PolyBot
# Centralizes: features → veto ordering → decision (one per side per tick)
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Dict, Any
# ─────────────────────────────────────────────
# Feature Container (single source of truth)
# ─────────────────────────────────────────────
@dataclass
class Features:
    now_ms: int
    # prices
    price_binance: float
    price_coinbase: float
    price_rtds: float
    rtds_age_ms: int
    T_sec: float
    # book (for THIS side)
    bid: float
    ask: float
    spread: float
    depth: float
    bid_depth_1: float
    ask_depth_1: float
    quote_age_ms: float
    quote_updates_per_s: float
    best_price_changed: bool
    # model
    z: float
    p_cone: float
    sigma_1m: float
    regime: str
    # oracle prediction / posture
    p_update: float
    oracle_gamma: float
    oracle_posture: str
    # flow
    flow: float
    flow_accel: float
    # inventory (for THIS side)
    side: str
    token_id: str
    inventory: float
    available_qty: float
    in_flight: float
    # exits / unwind state
    thesis_broken: bool
    book_sane: bool
    unwind_state: str
    sis_urgency: float
    sis_frac: float
    sis_offset: float
    exit_reason: str
    # entry info (for gamma pin-band escape)
    entry_price: float = 0.0
    # opposite book (for synthetic exit / parity)
    opp_best_ask: float
    opp_token_id: str
# ─────────────────────────────────────────────
# Decision object
# ─────────────────────────────────────────────
@dataclass
class Decision:
    action: str
    side: str
    token_id: str
    size: float
    price: float
    mode: str
    reason: str
    debug: Dict[str, Any]
# ─────────────────────────────────────────────
# Decision Spine
# ─────────────────────────────────────────────
class DecisionSpine:
    """
    Deterministic policy spine.
    Call decide(f) once per side per tick.
    """
    def __init__(
        self,
        *,
        gamma_engine,
        vacuum_detector,
        synthetic_exit,
        decision_cooldown_ms: int = 40,
        exit_lock_ms: int = 450,
    ):
        self.gamma = gamma_engine
        self.vacuum = vacuum_detector
        self.synthetic = synthetic_exit
        self._decision_cooldown_ms = int(decision_cooldown_ms)
        self._exit_lock_ms = int(exit_lock_ms)
        self._last_decision_ms: Dict[str, int] = {"UP": 0, "DOWN": 0}
        self._exit_locked_until_ms: Dict[str, int] = {"UP": 0, "DOWN": 0}
        # Critical stop loss reasons that MUST bypass the Gamma hold
        self._critical_stops = {
            "prob_stop_loss",
            "trailing_stop",
            "gamma_danger",
            "sis_exit",
            "endgame_strong_loss"
        }
    # ─────────────────────────────────────────
    # public API
    # ─────────────────────────────────────────
    def decide(self, f: Features) -> Optional[Decision]:
        side = str(f.side).upper()
        now = int(f.now_ms)
        # 0) One decision per side per tick (debounce)
        if now - self._last_decision_ms.get(side, 0) < self._decision_cooldown_ms:
            return None
        self._last_decision_ms[side] = now
        # 1) INVENTORY SANITY
        # Fix: Rely solely on calculated available_qty to prevent double-selling
        if f.available_qty <= 0 and f.inventory <= 0:
            return None
        if now < self._exit_locked_until_ms.get(side, 0):
            # Exit already issued very recently; avoid double-sells.
            return None
        # ─────────────────────────────────────────
        # EXIT PATH (if we have inventory)
        # ─────────────────────────────────────────
        if f.inventory > 0 and f.bid > 0.01:

            # 2) THESIS BROKEN — immediate thesis exit
            if bool(f.thesis_broken):
                self._exit_locked_until_ms[side] = now + self._exit_lock_ms
                return Decision(
                    action="SELL",
                    side=side,
                    token_id=f.token_id,
                    size=float(max(0.0, f.available_qty)),
                    price=float(f.bid),
                    mode="thesis_exit",
                    reason="thesis_broken",
                    debug={"unwind_state": f.unwind_state, "book_sane": f.book_sane},
                )
            # 3) CRITICAL STOP LOSSES — bypass gamma veto
            is_critical_stop = f.exit_reason in self._critical_stops
            if is_critical_stop:
                frac = float(f.sis_frac) if f.sis_frac and f.sis_frac > 0 else 1.0
                size = float(max(0.0, f.available_qty * frac))
                if size > 0:
                    self._exit_locked_until_ms[side] = now + self._exit_lock_ms
                    return Decision(
                        action="SELL",
                        side=side,
                        token_id=f.token_id,
                        size=size,
                        price=float(max(0.01, f.bid - float(f.sis_offset or 0.0))),
                        mode="exit",
                        reason=str(f.exit_reason),
                        debug={"sis_u": f.sis_urgency, "bypassed_gamma": True},
                    )
            # 4) GAMMA VETO — blocks standard EV exits and profit-taking
            p_side = float(f.p_cone) if side == "UP" else float(1.0 - f.p_cone)
            gamma_block, gamma_why = self.gamma.should_block_exit(
                T=float(max(0.0, f.T_sec)),
                p_side=float(p_side),
                z=float(f.z),
                bid=float(f.bid),
                regime=str(f.regime),
                thesis_broken=bool(f.thesis_broken),
                entry_price=float(f.entry_price),
            )

            if gamma_block:
                return None
            # 5) SYNTHETIC EXIT (box spread)
            if self.synthetic is not None and f.opp_best_ask > 0.01 and f.opp_best_ask < 0.99:
                syn = self.synthetic.evaluate(
                    side=side,
                    bid=float(f.bid),
                    opp_ask=float(f.opp_best_ask),
                    size=float(max(0.0, f.available_qty)),
                    offset=float(f.sis_offset or 0.0),
                )
                if syn.get("use_synthetic"):
                    self._exit_locked_until_ms[side] = now + self._exit_lock_ms
                    return Decision(
                        action="BUY",
                        side=("DOWN" if side == "UP" else "UP"),
                        token_id=str(f.opp_token_id),
                        size=float(max(0.0, f.available_qty)),
                        price=float(syn["synthetic_price"]),
                        mode="synthetic_exit",
                        reason="synthetic_dominates_direct_sell",
                        debug={
                            "exit_side": side,
                            "exit_token_id": f.token_id,
                            "direct_bid": f.bid,
                            "opp_ask": f.opp_best_ask,
                            "implied_bid": syn.get("implied_bid"),
                            "improvement_net": syn.get("improvement_net"),
                        },
                    )
            # 6) STANDARD SIS EXIT / PROFIT TAKING
            if f.exit_reason:
                frac = float(f.sis_frac) if f.sis_frac and f.sis_frac > 0 else 1.0
                size = float(max(0.0, f.available_qty * frac))
                if size > 0:
                    self._exit_locked_until_ms[side] = now + self._exit_lock_ms
                    return Decision(
                        action="SELL",
                        side=side,
                        token_id=f.token_id,
                        size=size,
                        price=float(max(0.01, f.bid - float(f.sis_offset or 0.0))),
                        mode="exit",
                        reason=str(f.exit_reason),
                        debug={
                            "sis_u": f.sis_urgency,
                            "sis_frac": f.sis_frac,
                            "sis_offset": f.sis_offset,
                            "unwind_state": f.unwind_state,
                            "gamma": gamma_why,
                        },
                    )
            # Default exit HOLD
            return None
        # ─────────────────────────────────────────
        # ENTRY PATH (if flat on this side)
        # ─────────────────────────────────────────
        # Basic sanity
        if not f.book_sane:
            return None
        if f.in_flight and f.in_flight > 0:
            return None
        if f.ask <= 0.01 or f.ask >= 0.99:
            return None
        # A) VACUUM / MICROSTRUCTURE CROSS
        vac = self.vacuum.update(
            now_ms=int(f.now_ms),
            best_bid=float(f.bid),
            best_ask=float(f.ask),
            bid_depth_1=float(f.bid_depth_1),
            ask_depth_1=float(f.ask_depth_1),
            best_price_changed=bool(f.best_price_changed),
        )
        vacuum_on = bool(vac.get("vacuum", False))
        if vacuum_on and float(f.p_update) > 0.50:
            return Decision(
                action="BUY",
                side=side,
                token_id=f.token_id,
                size=float(f.available_qty),
                price=float(f.ask),
                mode="vacuum_cross",
                reason="liquidity_vacuum",
                debug={"vac": vac, "p_update": f.p_update},
            )
        # B) ORACLE GAMMA POSTURE CROSS
        if str(f.oracle_posture).upper() == "CROSS":
            return Decision(
                action="BUY",
                side=side,
                token_id=f.token_id,
                size=float(f.available_qty),
                price=float(f.ask),
                mode="oracle_cross",
                reason="oracle_gamma",
                debug={"oracle_gamma": f.oracle_gamma, "p_update": f.p_update},
            )
        # C) STALE QUOTE SNIPE
        if f.quote_age_ms > 600 and f.spread < 0.03 and f.depth > 50:
            if float(f.p_update) > 0.55:
                return Decision(
                    action="BUY",
                    side=side,
                    token_id=f.token_id,
                    size=float(f.available_qty),
                    price=float(f.ask),
                    mode="stale_quote_snipe",
                    reason="stale_liquidity",
                    debug={"quote_age_ms": f.quote_age_ms, "depth": f.depth, "p_update": f.p_update},
                )
        return None

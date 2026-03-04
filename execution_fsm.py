# execution_fsm.py
# Order lifecycle controller for PolyBot

from dataclasses import dataclass
from typing import Optional, Dict, Any
import uuid


# ─────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────

@dataclass
class ExecFSMConfig:
    min_dispatch_interval_ms: int = 250
    maker_ttl_ms: int = 1200
    miss_cooldown_ms: int = 350
    stale_order_ms: int = 5000


# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────

# Fast-lane modes bypass the standard dispatch interval and use 60ms instead
_FAST_MODES = frozenset(("fast_brain", "vacuum_cross", "stale_quote_snipe", "vacuum_sniper"))


def _attr(obj, key, default=""):
    """Get attribute from object or dict."""
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


# ─────────────────────────────────────────────
# Intent State
# ─────────────────────────────────────────────

class _Intent:

    def __init__(self, decision, now_ms: int):
        self.intent_id = str(uuid.uuid4())
        self.side = _attr(decision, "side", "")
        self.token_id = _attr(decision, "token_id", "")
        self.price = _attr(decision, "price", 0)
        self.size = _attr(decision, "size", 0)
        self.mode = _attr(decision, "mode", "")
        self.action = _attr(decision, "action", "") or _attr(decision, "order_side", "BUY")
        self.reason = _attr(decision, "reason", "") or _attr(decision, "signal_type", "")

        self.created_ms = now_ms
        self.last_update_ms = now_ms

        self.state = "REQUESTED"
        self.order_id = None


# ─────────────────────────────────────────────
# FSM Engine
# ─────────────────────────────────────────────

class ExecutionFSM:

    def __init__(self, config: ExecFSMConfig):
        self.cfg = config

        self.active_intent: Dict[str, Optional[_Intent]] = {
            "UP": None,
            "DOWN": None
        }

        self.last_dispatch_ms: Dict[str, int] = {
            "UP": 0,
            "DOWN": 0
        }

        self.cooldown_until: Dict[str, int] = {
            "UP": 0,
            "DOWN": 0
        }

    # ─────────────────────────────────────────
    # Request new execution
    # ─────────────────────────────────────────

    def request(self, decision, now_ms: int):

        side = _attr(decision, "side", "")

        if now_ms < self.cooldown_until.get(side, 0):
            return None

        # ── FAST LANE BYPASS ──
        # Fast-brain / vacuum / snipe modes use 60ms dispatch interval
        # instead of the standard 250ms to match their tick rate.
        _mode = str(_attr(decision, "mode", "")).lower()
        is_fast = _mode in _FAST_MODES
        min_ms = 60 if is_fast else self.cfg.min_dispatch_interval_ms

        if now_ms - self.last_dispatch_ms.get(side, 0) < min_ms:
            return None

        existing = self.active_intent.get(side)

        if existing and existing.state not in ("FILLED", "REJECT", "ERROR", "MISS", "CONFIRMED_MISS"):
            # Fast brain can override a stale REQUESTED intent (>500ms old)
            if is_fast and existing.state == "REQUESTED" and (now_ms - existing.created_ms) > 500:
                pass  # Allow override
            else:
                return None

        intent = _Intent(decision, now_ms)

        self.active_intent[side] = intent
        self.last_dispatch_ms[side] = now_ms

        # For dict-based decisions (fast brain), return the full payload
        # with intent_id injected so process_order_task gets all fields.
        if isinstance(decision, dict):
            result = dict(decision)
            result["intent_id"] = intent.intent_id
            result["action"] = result.get("action", "ORDER")
            result["order_side"] = result.get("order_side", "BUY")
            return result

        return {
            "action": "ORDER",
            "intent_id": intent.intent_id,
            "side": intent.side,
            "token_id": intent.token_id,
            "price": intent.price,
            "size": intent.size,
            "order_side": intent.action,
            "mode": intent.mode,
            "exit_reason": intent.reason
        }

    # ─────────────────────────────────────────
    # Order submitted
    # ─────────────────────────────────────────

    def on_submitted(self, side, intent_id, order_id, now_ms):

        intent = self.active_intent.get(side)

        if not intent or intent.intent_id != intent_id:
            return

        intent.order_id = order_id
        intent.state = "SUBMITTED"
        intent.last_update_ms = now_ms

    # ─────────────────────────────────────────
    # Order result
    # ─────────────────────────────────────────

    def on_result(
        self,
        side,
        intent_id,
        now_ms,
        state,
        order_id=None,
        filled_qty=0,
        avg_price=0,
        detail=""
    ):

        intent = self.active_intent.get(side)

        if not intent or intent.intent_id != intent_id:
            return

        intent.state = state
        intent.last_update_ms = now_ms
        if order_id is not None:
            intent.order_id = order_id

        if state in ("MISS", "CONFIRMED_MISS"):
            self.cooldown_until[side] = now_ms + self.cfg.miss_cooldown_ms

    # ─────────────────────────────────────────
    # Cancel event
    # ─────────────────────────────────────────

    def on_cancelled(self, side, intent_id, now_ms, detail=""):

        intent = self.active_intent.get(side)

        if not intent or intent.intent_id != intent_id:
            return

        intent.state = "CANCELLED"
        intent.last_update_ms = now_ms

    # ─────────────────────────────────────────
    # Maintenance tick
    # ─────────────────────────────────────────

    def maybe_tick(self, now_ms):
        """Return list of cancel actions for all stale/expired sides."""
        cancels = []

        for side, intent in self.active_intent.items():

            if not intent:
                continue

            if intent.state != "SUBMITTED":
                continue

            age = now_ms - intent.last_update_ms

            if intent.mode.startswith("maker") and age > self.cfg.maker_ttl_ms:

                cancels.append({
                    "action": "CANCEL",
                    "order_id": intent.order_id,
                    "side": side,
                    "intent_id": intent.intent_id
                })
                continue

            if age > self.cfg.stale_order_ms:

                cancels.append({
                    "action": "CANCEL",
                    "order_id": intent.order_id,
                    "side": side,
                    "intent_id": intent.intent_id
                })

        return cancels if cancels else None

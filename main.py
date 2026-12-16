"""Early-liquidity sniper with diversification for agent-fun/replay/v2.

Angle: instead of chasing established momentum, watch every fresh launch and
take many small, capped positions only once real SOL liquidity is rising and
several independent buyers have shown up -- but before the price has gone
vertical. Exits are mechanical: moderate take-profit, tight stop, trailing
stop after a strong move, creator-sell exit, stale-tape exit, hard timeout.
At most five positions (the harness cap) and a small total-exposure budget
keep drawdown far from the 50% guardrail; quick turnover across many distinct
coins targets the >=20 round-trip guardrail. Pure function of the batches:
no clock, no randomness, no I/O, insertion-ordered iteration only.

Revision (dev-window sweep, same strategy): stake 0.04 -> 0.025 SOL and
stop-loss -12% -> -8%. Tightening the entry filters instead dropped the
6h distinct-coin count below the 20-coin guardrail; smaller clips with a
tighter stop kept all 21 coins while cutting the dev 6h loss by a third.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))

import makefun_bot  # noqa: E402

SOL = makefun_bot.LAMPORTS_PER_SOL

# --- entry filters -----------------------------------------------------------
MIN_AGE = 5                 # slots after create before first entry
MAX_AGE = 45                # sniper window; older coins are not chased
MIN_REAL_SOL = 2 * SOL
MAX_REAL_SOL = 6 * SOL
MIN_TRADES = 8
MIN_BUYERS = 5              # distinct non-creator buyers
MAX_SELL_RATIO_BPS = 3500   # sells <= 35% of buys (lamports)
MIN_RUNUP_BPS = 200         # price at least +2% over create price
MAX_RUNUP_BPS = 12000       # ...but not already +120% (vertical)
STAKE = 25 * SOL // 1000    # 0.025 SOL target per coin
MIN_BUY = 12 * SOL // 1000  # 0.012 SOL floor (round-trip minimum is 0.01)
MAX_EXPOSURE = 30 * SOL // 100  # 0.30 SOL total committed at once
BUY_SLIPPAGE_BPS = 800
SELL_SLIPPAGE_BPS = 3000

# --- exit rules --------------------------------------------------------------
TP_BPS = 2500               # +25% net of estimated sell fee/tx
SL_BPS = -800               # -8%
TRAIL_ARM_BPS = 3000        # trailing arms at +30%
TRAIL_GIVEBACK_BPS = 1200   # exit on 12% fall from peak value
MAX_HOLD_SLOTS = 200
STALE_SLOTS = 70            # no trade on the coin for this long -> leave
CURVE_FEE_BPS = 125         # protocol 95 + creator 30 fallback

# Guardrail pacing: 6h is ~54_000 slots. If distinct round trips lag late in
# the window, relax entry quality (never the 0.01 SOL size floor).
LATE_SLOT = 25000
LATE_TARGET = 20


class Tape:
    __slots__ = ("creator", "created_slot", "create_price_num", "create_price_den",
                 "buyers", "buy_lamports", "sell_lamports", "dev_sold",
                 "last_trade_slot", "trades")

    def __init__(self, creator, slot, vq, vt):
        self.creator = creator
        self.created_slot = slot
        self.create_price_num = vq
        self.create_price_den = vt
        self.buyers = set()
        self.buy_lamports = 0
        self.sell_lamports = 0
        self.dev_sold = False
        self.last_trade_slot = slot
        self.trades = 0


tapes = {}          # mint -> Tape, insertion ordered
attempted = set()   # mints already bought (membership only)
held_since = {}     # mint -> slot position first seen
peak_value = {}     # mint -> best estimated net value while held
first_slot = None
completed = set()   # mints whose position has closed (membership only)


def _value_lamports(state, mint):
    """Estimated net SOL from selling the whole position now."""
    pos = state.positions.get(mint)
    curve = state.curves.get(mint)
    if pos is None or curve is None or curve.virtual_token_reserves <= 0:
        return 0
    tokens = pos.token_amount
    gross = tokens * curve.virtual_quote_reserves // (curve.virtual_token_reserves + tokens)
    net = gross * (10000 - CURVE_FEE_BPS) // 10000
    return net - state.tx_fee_lamports()


def _ingest(batch):
    for e in batch["events"]:
        mint = e["mint"]
        kind = e["event"]
        if kind == "CreateEvent":
            if mint not in tapes:
                tapes[mint] = Tape(e.get("creator"), e["slot"],
                                   int(e["virtual_quote_reserves"]),
                                   int(e["virtual_token_reserves"]))
        elif kind == "TradeEvent":
            tape = tapes.get(mint)
            if tape is None:
                continue
            tape.trades += 1
            tape.last_trade_slot = e["slot"]
            amount = int(e.get("sol_amount") or e.get("quote_amount") or 0)
            user = e.get("user")
            if e.get("is_buy"):
                tape.buy_lamports += amount
                if user and user != tape.creator:
                    tape.buyers.add(user)
            else:
                tape.sell_lamports += amount
                if user and user == tape.creator:
                    tape.dev_sold = True


def _qualifies(state, mint, tape, late):
    curve = state.curves.get(mint)
    if curve is None or curve.complete or tape.dev_sold:
        return False
    age = state.slot - tape.created_slot
    if age < MIN_AGE or age > (MAX_AGE * 2 if late else MAX_AGE):
        return False
    rq = curve.real_quote_reserves
    if rq < MIN_REAL_SOL or rq > MAX_REAL_SOL:
        return False
    if tape.trades < (2 if late else MIN_TRADES):
        return False
    if len(tape.buyers) < (2 if late else MIN_BUYERS):
        return False
    if tape.buy_lamports <= 0:
        return False
    if tape.sell_lamports * 10000 > tape.buy_lamports * MAX_SELL_RATIO_BPS:
        return False
    # run-up vs create price, integer cross-multiplication
    # price = vq/vt ; ratio_bps = price/create_price * 10000
    if curve.virtual_token_reserves <= 0 or tape.create_price_den <= 0:
        return False
    lhs = curve.virtual_quote_reserves * tape.create_price_den * 10000
    rhs = curve.virtual_token_reserves * tape.create_price_num
    if rhs <= 0:
        return False
    ratio_bps = lhs // rhs
    if ratio_bps < 10000 + MIN_RUNUP_BPS:
        return False
    if ratio_bps > 10000 + (MAX_RUNUP_BPS * 2 if late else MAX_RUNUP_BPS):
        return False
    return True


def on_batch(state, batch):
    global first_slot
    if first_slot is None:
        first_slot = state.slot
    _ingest(batch)
    caps = state.hello["caps"]
    max_orders = caps["max_orders_per_batch"]
    orders = []
    pending_mints = {p.order["mint"] for p in state.pending.values()}

    # --- exits first: free slots for fresh launches -------------------------
    for mint in list(state.positions.keys()):
        if len(orders) >= max_orders:
            break
        if mint in pending_mints:
            continue
        pos = state.positions[mint]
        held_since.setdefault(mint, state.slot)
        value = _value_lamports(state, mint)
        if value > peak_value.get(mint, 0):
            peak_value[mint] = value
        cost = pos.cost_lamports
        tape = tapes.get(mint)
        exit_now = False
        if cost > 0:
            pnl_bps = (value - cost) * 10000 // cost
            if pnl_bps >= TP_BPS or pnl_bps <= SL_BPS:
                exit_now = True
            peak = peak_value.get(mint, 0)
            if (peak > cost * (10000 + TRAIL_ARM_BPS) // 10000
                    and value * 10000 < peak * (10000 - TRAIL_GIVEBACK_BPS)):
                exit_now = True
        if state.slot - held_since[mint] >= MAX_HOLD_SLOTS:
            exit_now = True
        if tape is not None:
            if tape.dev_sold:
                exit_now = True
            if state.slot - tape.last_trade_slot >= STALE_SLOTS:
                exit_now = True
        if exit_now:
            orders.append({"side": "sell", "mint": mint,
                           "token_amount": pos.token_amount,
                           "max_slippage_bps": SELL_SLIPPAGE_BPS})

    # --- entries -------------------------------------------------------------
    elapsed = state.slot - first_slot
    distinct = len(completed) + len(state.positions)
    late = (elapsed >= LATE_SLOT and distinct < 14) or (
        elapsed >= 40000 and distinct < LATE_TARGET)
    slots_free = caps["max_open_positions"] - state.committed_position_count()
    # sells decided this batch do not free a slot until they fill
    free_cash = state.free_cash_lamports()
    exposure = sum(p.cost_lamports for p in state.positions.values())
    exposure += sum(int(p.order["quote_lamports"]) for p in state.pending.values()
                    if p.order["side"] == "buy")
    tx = state.tx_fee_lamports()

    # candidates in first-seen (create) order; prune dead tapes occasionally
    for mint, tape in list(tapes.items()):
        if len(orders) >= max_orders or slots_free <= 0:
            break
        if mint in attempted or mint in state.positions or mint in pending_mints:
            continue
        if state.slot - tape.created_slot > MAX_AGE * 2:
            continue
        if not _qualifies(state, mint, tape, late):
            continue
        cap = state.max_buy_lamports(mint)
        amount = min(STAKE, cap)
        if amount < MIN_BUY:
            continue
        if exposure + amount > MAX_EXPOSURE:
            continue
        if free_cash < amount + tx:
            continue
        orders.append({"side": "buy", "mint": mint, "quote_lamports": amount,
                       "max_slippage_bps": BUY_SLIPPAGE_BPS})
        attempted.add(mint)
        free_cash -= amount + tx
        exposure += amount
        slots_free -= 1

    # bookkeeping: closed positions
    for mint in list(held_since.keys()):
        if mint not in state.positions and mint not in pending_mints:
            completed.add(mint)
            del held_since[mint]
            peak_value.pop(mint, None)
    # prune old tapes to bound memory (deterministic: insertion order)
    if len(tapes) > 4000:
        for mint in list(tapes.keys())[:2000]:
            if mint not in state.positions:
                del tapes[mint]
    return orders


if __name__ == "__main__":
    makefun_bot.run(on_batch)

"""Structured AI Technical Analyzer payload builder, strict validator, and divergence handler."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import httpx
import jsonschema

from backend.config import ContractSpec, load_shared_schema


def build_ai_analyzer_input(
    *,
    contract: ContractSpec,
    as_of_utc_ts_ms: int,
    weekly_regime: Dict[str, Any],
    intraday_15m_summary: Dict[str, Any],
    forecast_cone: Dict[str, Any],
    top_analogues: List[Dict[str, Any]],
    active_shock_tags: Optional[List[str]] = None,
    policy_rates: Optional[Dict[str, float]] = None,
    request_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Build exact Section 2.6.1 AI Technical Analyzer input JSON payload."""
    sorted_analogues = sorted(top_analogues, key=lambda a: float(a.get("weight", 0.0)), reverse=True)[:10]
    return {
        "requestId": request_id or str(uuid.uuid4()),
        "asOfUtcTsMs": int(as_of_utc_ts_ms),
        "contract": contract.to_schema_dict(),
        "weeklyRegime": {
            "trend": weekly_regime.get("trend", "RANGE"),
            "volBucket": weekly_regime.get("volBucket", "NORMAL_VOL"),
        },
        "intraday15mSummary": {
            "close": float(intraday_15m_summary.get("close", 0.0)),
            "atr1d": float(intraday_15m_summary.get("atr1d", 0.0)),
            "vwap": float(intraday_15m_summary.get("vwap", 0.0)),
            "cvdDelta": float(intraday_15m_summary.get("cvdDelta", 0.0)),
            "structureEvent": str(intraday_15m_summary.get("structureEvent", "NONE")),
            "nearestLiquidityAbove": float(intraday_15m_summary.get("nearestLiquidityAbove", 0.0)),
            "nearestLiquidityBelow": float(intraday_15m_summary.get("nearestLiquidityBelow", 0.0)),
        },
        "forecastCone": forecast_cone,
        "topAnaloguesSample": sorted_analogues,
        "macroContext": {
            "activeShockTags": list(active_shock_tags or []),
            "policyRates": policy_rates
            or {"Fed": 4.25, "ECB": 2.75, "BoE": 4.00, "BoJ": 0.50},
        },
    }


def _fallback_stand_aside(
    request_id: str,
    as_of_utc_ts_ms: int,
    close_price: float,
    contract: ContractSpec,
    reason_flag: str,
    bullet: str,
) -> Dict[str, Any]:
    entry = contract.snap_price(close_price)
    return {
        "requestId": request_id,
        "asOfUtcTsMs": int(as_of_utc_ts_ms),
        "stance": "STAND_ASIDE",
        "setupGrade": "NO_TRADE",
        "suggestedEntry": entry,
        "suggestedStopLoss": entry,
        "suggestedTakeProfit": entry,
        "rationaleBullets": [bullet],
        "conflictFlags": [reason_flag],
    }


def validate_and_reconcile_ai_output(
    *,
    raw_output: Dict[str, Any],
    expected_request_id: str,
    contract: ContractSpec,
    forecast_cone: Dict[str, Any],
    current_close: float,
    now_utc_ts_ms: int,
    mode: str = "SIMULATED",
    bars_elapsed_since_request: int = 0,
) -> Tuple[Dict[str, Any], bool]:
    """Validate Section 2.6.2 schema, staleness, SL/Entry/TP sanity bounds, and cone conflict rules.

    Returns (validated_output, passed_raw_validation).
    """
    schema = load_shared_schema()
    subschema = {
        "$schema": schema["$schema"],
        "$defs": schema["$defs"],
        "$ref": "#/$defs/AiAnalyzerOutput",
    }

    try:
        jsonschema.validate(instance=raw_output, schema=subschema)
    except jsonschema.ValidationError as exc:
        return (
            _fallback_stand_aside(
                expected_request_id,
                now_utc_ts_ms,
                current_close,
                contract,
                "SCHEMA_INVALID",
                f"Rejected malformed AI response: {exc.message[:100]}",
            ),
            False,
        )

    if raw_output["requestId"] != expected_request_id:
        return (
            _fallback_stand_aside(
                expected_request_id,
                now_utc_ts_ms,
                current_close,
                contract,
                "REQUEST_ID_MISMATCH",
                "Rejected AI response with mismatched requestId.",
            ),
            False,
        )

    # Staleness check: 120s in live mode, 2 closed bars in replay/simulated
    age_sec = abs(now_utc_ts_ms - int(raw_output["asOfUtcTsMs"])) / 1000.0
    if mode == "LIVE_WS" and age_sec > 120.0:
        return (
            _fallback_stand_aside(
                expected_request_id,
                now_utc_ts_ms,
                current_close,
                contract,
                "STALE_RESPONSE",
                f"Rejected stale live AI response (age {age_sec:.1f}s > 120s).",
            ),
            False,
        )
    if mode != "LIVE_WS" and bars_elapsed_since_request > 2:
        return (
            _fallback_stand_aside(
                expected_request_id,
                now_utc_ts_ms,
                current_close,
                contract,
                "STALE_RESPONSE",
                f"Rejected stale replay AI response ({bars_elapsed_since_request} bars elapsed > 2).",
            ),
            False,
        )

    out = dict(raw_output)
    out["suggestedEntry"] = contract.snap_price(float(out["suggestedEntry"]))
    out["suggestedStopLoss"] = contract.snap_price(float(out["suggestedStopLoss"]))
    out["suggestedTakeProfit"] = contract.snap_price(float(out["suggestedTakeProfit"]))
    out["conflictFlags"] = list(out.get("conflictFlags", []))
    out["rationaleBullets"] = list(out.get("rationaleBullets", []))[:4]

    stance = out["stance"]
    entry = out["suggestedEntry"]
    sl = out["suggestedStopLoss"]
    tp = out["suggestedTakeProfit"]

    # Sanity bounds
    if stance == "LONG" and not (sl < entry < tp):
        return (
            _fallback_stand_aside(
                expected_request_id,
                now_utc_ts_ms,
                current_close,
                contract,
                "INVALID_PRICE_BOUNDS",
                "Rejected LONG AI setup violating SL < Entry < TP.",
            ),
            False,
        )
    if stance == "SHORT" and not (tp < entry < sl):
        return (
            _fallback_stand_aside(
                expected_request_id,
                now_utc_ts_ms,
                current_close,
                contract,
                "INVALID_PRICE_BOUNDS",
                "Rejected SHORT AI setup violating TP < Entry < SL.",
            ),
            False,
        )

    # Conflict rule against quantitative forecast cone
    p50_h = float(forecast_cone["quantiles"]["p50"][-1])
    cone_dir = 1 if p50_h > current_close else (-1 if p50_h < current_close else 0)
    confidence = float(forecast_cone.get("confidenceScore", 0))
    conformal_adj = bool(forecast_cone.get("conformalAdjusted", False))
    emp_cov = float(forecast_cone.get("empiricalCoverage90", 0.90))

    contradicts_cone = (stance == "LONG" and cone_dir < 0) or (stance == "SHORT" and cone_dir > 0)
    low_conf = confidence < 50
    poor_conformal = conformal_adj and emp_cov < 0.78

    if stance in ("LONG", "SHORT") and (contradicts_cone or low_conf or poor_conformal):
        out["stance"] = "STAND_ASIDE"
        out["setupGrade"] = "NO_TRADE"
        if "CONE_AI_DIVERGENCE" not in out["conflictFlags"]:
            out["conflictFlags"].append("CONE_AI_DIVERGENCE")

    return out, True


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(val)))


def _signal_label(score: float) -> str:
    if score >= 35:
        return "STRONG_BULL"
    if score >= 12:
        return "BULLISH"
    if score <= -35:
        return "STRONG_BEAR"
    if score <= -12:
        return "BEARISH"
    return "NEUTRAL"


def evaluate_six_pillars(
    payload: Dict[str, Any],
    contract: ContractSpec,
    live_market: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Compute weighted 6-pillar technical + order-book scoring, wall-aware SL/TP, and conflict flags."""
    lm = live_market or {}
    cone = lm.get("forecastCone") or payload["forecastCone"]
    intraday = payload["intraday15mSummary"]
    weekly = lm.get("weeklyRegime") or payload["weeklyRegime"]
    macro = payload.get("macroContext", {})
    analogues_list = payload.get("topAnaloguesSample", [])

    close_px = float(lm.get("close", intraday.get("close", contract.initialPrice)))
    atr = max(float(lm.get("atr1d", intraday.get("atr1d", contract.tickSize * 20))), contract.tickSize * 2)
    vwap = float(lm.get("vwap", intraday.get("vwap", close_px)))
    cvd_delta = float(lm.get("cvdDelta", intraday.get("cvdDelta", 0.0)))
    cvd_slope = float(lm.get("cvdSlope", cvd_delta))
    structure = str(lm.get("structureEvent", intraday.get("structureEvent", "NONE")))
    rsi14 = float(lm.get("rsi14", 50.0))
    ema_fast = float(lm.get("emaFast", close_px))
    ema_slow = float(lm.get("emaSlow", close_px))
    price_chg_pct = float(lm.get("priceChangePct", 0.0))
    timeframe = str(lm.get("timeframe", "15m"))

    q = cone["quantiles"]
    p05 = float(q["p05"][-1])
    p25 = float(q["p25"][-1])
    p50 = float(q["p50"][-1])
    p75 = float(q["p75"][-1])
    p95 = float(q["p95"][-1])
    conf = float(cone.get("confidenceScore", 50.0))
    conformal_adj = bool(cone.get("conformalAdjusted", False))
    emp_cov = float(cone.get("empiricalCoverage90", 0.90))

    # Analogue consensus (use full live summary if available, otherwise payload sample)
    ana_sum = lm.get("analogueSummary") or {}
    if ana_sum:
        total_ana = max(1, int(ana_sum.get("total", 1)))
        confirmed_cnt = int(ana_sum.get("confirmed", 0))
        rejected_cnt = int(ana_sum.get("rejected", 0))
        bull_pct = float(ana_sum.get("bullPct", 50.0))
        bear_pct = float(ana_sum.get("bearPct", 50.0))
    else:
        total_ana = max(1, len(analogues_list))
        confirmed_cnt = sum(1 for a in analogues_list if a.get("status") == "confirmed")
        rejected_cnt = sum(1 for a in analogues_list if a.get("status") == "rejected")
        bull_w = sum(
            float(a.get("weight", 1.0))
            for a in analogues_list
            if a.get("projectedPath") and float(a["projectedPath"][-1]) > 0
        )
        tot_w = sum(float(a.get("weight", 1.0)) for a in analogues_list) or 1.0
        bull_pct = (bull_w / tot_w) * 100.0 if analogues_list else (60.0 if p50 >= close_px else 40.0)
        bear_pct = 100.0 - bull_pct

    # Pillar 1: Analogue Cone & Skew (0.25)
    edge_atr = (p50 - close_px) / atr
    iqr = max(p75 - p25, contract.tickSize)
    skew = ((p75 - close_px) - (close_px - p25)) / iqr
    confirm_ratio = (confirmed_cnt - rejected_cnt) / max(confirmed_cnt + rejected_cnt, 1)
    raw_cone_score = _clamp(edge_atr * 68.0 + skew * 28.0 + confirm_ratio * 18.0, -100.0, 100.0)
    conf_scale = 1.0 if conf >= 65.0 else _clamp(0.45 + (conf / 65.0) * 0.55, 0.35, 1.0)
    if conformal_adj:
        conf_scale *= 0.85
    cone_score = round(_clamp(raw_cone_score * conf_scale, -100.0, 100.0), 1)
    cone_detail = (
        f"p50 ${p50:,.0f} ({'+' if edge_atr >= 0 else ''}{edge_atr:.2f} ATR), "
        f"skew {skew:+.2f}, conf {conf:.0f}/100"
    )

    # Pillar 2: Bookmap Order Book & Walls (0.25)
    ob = lm.get("orderBook") or {}
    bid_near = float(ob.get("bidDepthNear", 0.0))
    ask_near = float(ob.get("askDepthNear", 0.0))
    imb_ratio = float(ob.get("imbalanceRatio", 0.0))
    if not imb_ratio and (bid_near + ask_near) > 0:
        imb_ratio = (bid_near - ask_near) / (bid_near + ask_near)
    nearest_ask_wall = ob.get("nearestAskWall")
    nearest_bid_wall = ob.get("nearestBidWall")
    buy_abs = int(ob.get("recentBuyAbsorption", 0))
    sell_abs = int(ob.get("recentSellAbsorption", 0))
    spoof_pulls = int(ob.get("spoofPulls", 0))

    wall_pressure = 0.0
    if nearest_bid_wall and isinstance(nearest_bid_wall, dict):
        b_dist = max(0.05, abs(close_px - float(nearest_bid_wall.get("price", close_px))) / atr)
        b_sz = float(nearest_bid_wall.get("size", 0.0))
        wall_pressure += _clamp((b_sz / 18.0) / max(b_dist, 0.25), 0.0, 45.0)
    if nearest_ask_wall and isinstance(nearest_ask_wall, dict):
        a_dist = max(0.05, abs(float(nearest_ask_wall.get("price", close_px)) - close_px) / atr)
        a_sz = float(nearest_ask_wall.get("size", 0.0))
        wall_pressure -= _clamp((a_sz / 18.0) / max(a_dist, 0.25), 0.0, 45.0)

    # sell_abs = passive bid walls absorbing aggressive market sells (bullish)
    # buy_abs = passive ask walls absorbing aggressive market buys (bearish)
    abs_score = _clamp((sell_abs - buy_abs) * 14.0, -35.0, 35.0)
    lob_score = round(_clamp(imb_ratio * 65.0 + wall_pressure * 0.7 + abs_score, -100.0, 100.0), 1)
    lob_detail = (
        f"Imb {imb_ratio:+.2f} (B {bid_near:.1f} vs A {ask_near:.1f} BTC), "
        f"abs +{sell_abs}/-{buy_abs}"
    )

    # Pillar 3: Order Flow: CVD & VWAP (0.20)
    vwap_atr = (close_px - vwap) / atr
    norm_cvd = cvd_slope / max(abs(cvd_slope) + 12.0, 12.0)
    flow_score_raw = _clamp(vwap_atr * 36.0 + norm_cvd * 64.0, -100.0, 100.0)
    conflict_flags: List[str] = []

    price_up_mom = price_chg_pct > 0.15 or ema_fast > ema_slow * 1.0005
    price_dn_mom = price_chg_pct < -0.15 or ema_fast < ema_slow * 0.9995
    if price_up_mom and cvd_slope < -0.5:
        conflict_flags.append("BEARISH_CVD_DIVERGENCE")
        flow_score_raw = min(flow_score_raw, -18.0)
    elif price_dn_mom and cvd_slope > 0.5:
        conflict_flags.append("BULLISH_CVD_DIVERGENCE")
        flow_score_raw = max(flow_score_raw, 18.0)
    flow_score = round(_clamp(flow_score_raw, -100.0, 100.0), 1)
    flow_detail = f"VWAP {'+' if vwap_atr >= 0 else ''}{vwap_atr:.2f} ATR, CVD slope {cvd_slope:+.1f}"

    # Pillar 4: Market Structure / SMC (0.15)
    struct_map = {
        "BOS_BULL": 75.0,
        "CHOCH_BULL": 55.0,
        "BOS_BEAR": -75.0,
        "CHOCH_BEAR": -55.0,
    }
    struct_score = round(struct_map.get(structure, 0.0), 1)
    struct_detail = f"Event {structure} (Liq above ${intraday.get('nearestLiquidityAbove', close_px):,.0f})"

    # Pillar 5: Momentum & Exhaustion Guard (0.10)
    ema_spread_atr = (ema_fast - ema_slow) / atr
    rsi_centered = (rsi14 - 50.0) * 1.6
    mom_raw = _clamp(ema_spread_atr * 60.0 + rsi_centered * 0.55, -100.0, 100.0)
    is_overbought = rsi14 >= 76.0
    is_oversold = rsi14 <= 24.0
    if is_overbought:
        conflict_flags.append("RSI_OVERBOUGHT")
        mom_raw = min(mom_raw, -10.0)
    elif is_oversold:
        conflict_flags.append("RSI_OVERSOLD")
        mom_raw = max(mom_raw, 10.0)
    mom_score = round(_clamp(mom_raw, -100.0, 100.0), 1)
    mom_detail = f"RSI(14) {rsi14:.1f}, EMA9/21 spread {ema_spread_atr:+.2f} ATR"

    # Pillar 6: Macro & Regime Gate (0.05)
    weekly_trend = str(weekly.get("trend", "RANGE"))
    vol_bucket = str(weekly.get("volBucket", "NORMAL_VOL"))
    shocks = list(macro.get("activeShockTags", []))
    regime_raw = 60.0 if weekly_trend == "UPTREND" else (-60.0 if weekly_trend == "DOWNTREND" else 0.0)
    if vol_bucket == "HIGH_VOL":
        regime_raw *= 0.85
    if shocks:
        regime_raw *= 0.80
    regime_score = round(_clamp(regime_raw, -100.0, 100.0), 1)
    regime_detail = f"{weekly_trend} | {vol_bucket}" + (f" | {len(shocks)} shock(s)" if shocks else "")

    pillars = [
        {
            "id": "cone",
            "label": "Analogue Cone",
            "weight": 0.25,
            "score": cone_score,
            "signal": _signal_label(cone_score),
            "detail": cone_detail,
        },
        {
            "id": "lob",
            "label": "Bookmap LOB",
            "weight": 0.25,
            "score": lob_score,
            "signal": _signal_label(lob_score),
            "detail": lob_detail,
        },
        {
            "id": "flow",
            "label": "CVD & VWAP",
            "weight": 0.20,
            "score": flow_score,
            "signal": _signal_label(flow_score),
            "detail": flow_detail,
        },
        {
            "id": "structure",
            "label": "SMC Structure",
            "weight": 0.15,
            "score": struct_score,
            "signal": _signal_label(struct_score),
            "detail": struct_detail,
        },
        {
            "id": "momentum",
            "label": "Momentum / RSI",
            "weight": 0.10,
            "score": mom_score,
            "signal": _signal_label(mom_score),
            "detail": mom_detail,
        },
        {
            "id": "regime",
            "label": "Macro Regime",
            "weight": 0.05,
            "score": regime_score,
            "signal": _signal_label(regime_score),
            "detail": regime_detail,
        },
    ]

    composite = sum(p["weight"] * p["score"] for p in pillars)

    # Proximity wall conflict guards & score dampening
    if composite > 12 and nearest_ask_wall and isinstance(nearest_ask_wall, dict):
        ask_px = float(nearest_ask_wall.get("price", close_px + atr))
        ask_sz = float(nearest_ask_wall.get("size", 0.0))
        if 0 <= (ask_px - close_px) < 0.4 * atr and ask_sz >= 8.0:
            if "OVERHEAD_ASK_WALL" not in conflict_flags:
                conflict_flags.append("OVERHEAD_ASK_WALL")
            composite -= min(18.0, ask_sz * 0.6)

    if composite < -12 and nearest_bid_wall and isinstance(nearest_bid_wall, dict):
        bid_px = float(nearest_bid_wall.get("price", close_px - atr))
        bid_sz = float(nearest_bid_wall.get("size", 0.0))
        if 0 <= (close_px - bid_px) < 0.4 * atr and bid_sz >= 8.0:
            if "UNDERFOOT_BID_WALL" not in conflict_flags:
                conflict_flags.append("UNDERFOOT_BID_WALL")
            composite += min(18.0, bid_sz * 0.6)

    composite = round(_clamp(composite, -100.0, 100.0), 1)

    # Dynamic stance decision with regime & exhaustion gates
    stance = "STAND_ASIDE"
    if composite >= 22.0 and not is_overbought:
        if weekly_trend != "DOWNTREND" or composite >= 48.0:
            stance = "LONG"
        else:
            conflict_flags.append("COUNTER_WEEKLY_DOWNTREND")
    elif composite <= -22.0 and not is_oversold:
        if weekly_trend != "UPTREND" or composite <= -48.0:
            stance = "SHORT"
        else:
            conflict_flags.append("COUNTER_WEEKLY_UPTREND")

    # Aligned pillar count in active bias direction
    bias_dir = 1 if (stance == "LONG" or (stance == "STAND_ASIDE" and composite >= 0)) else -1
    aligned_pillars = sum(1 for p in pillars if p["score"] * bias_dir >= 10.0)

    # Wall-aware smart Entry / SL / TP computation
    entry = contract.snap_price(close_px)
    min_sl_dist = max(atr * 0.35, contract.tickSize * 4)
    max_sl_dist = max(atr * 2.2, contract.tickSize * 8)

    def _compute_long_levels() -> Tuple[float, float]:
        sl_cand = min(p25, close_px - 0.85 * atr)
        if nearest_bid_wall and isinstance(nearest_bid_wall, dict):
            bw_px = float(nearest_bid_wall.get("price", close_px))
            if bw_px < entry - contract.tickSize * 3:
                sl_cand = min(sl_cand, bw_px - contract.tickSize * 2)
        sl_clamped = _clamp(sl_cand, entry - max_sl_dist, entry - min_sl_dist)
        sl_val = contract.snap_price(sl_clamped)
        if sl_val >= entry:
            sl_val = contract.snap_price(entry - min_sl_dist)

        risk = max(entry - sl_val, contract.tickSize)
        tp_cand = max(p75, close_px + 1.5 * atr)
        if nearest_ask_wall and isinstance(nearest_ask_wall, dict):
            aw_px = float(nearest_ask_wall.get("price", close_px))
            aw_front = aw_px - contract.tickSize
            if aw_front > entry + contract.tickSize * 4 and ((aw_front - entry) / risk) >= 1.4:
                tp_cand = max(aw_front, entry + 1.4 * risk)
        tp_val = contract.snap_price(max(tp_cand, entry + atr * 0.6))
        if tp_val <= entry:
            tp_val = contract.snap_price(entry + atr)
        return sl_val, tp_val

    def _compute_short_levels() -> Tuple[float, float]:
        sl_cand = max(p75, close_px + 0.85 * atr)
        if nearest_ask_wall and isinstance(nearest_ask_wall, dict):
            aw_px = float(nearest_ask_wall.get("price", close_px))
            if aw_px > entry + contract.tickSize * 3:
                sl_cand = max(sl_cand, aw_px + contract.tickSize * 2)
        sl_clamped = _clamp(sl_cand, entry + min_sl_dist, entry + max_sl_dist)
        sl_val = contract.snap_price(sl_clamped)
        if sl_val <= entry:
            sl_val = contract.snap_price(entry + min_sl_dist)

        risk = max(sl_val - entry, contract.tickSize)
        tp_cand = min(p25, close_px - 1.5 * atr)
        if nearest_bid_wall and isinstance(nearest_bid_wall, dict):
            bw_px = float(nearest_bid_wall.get("price", close_px))
            bw_front = bw_px + contract.tickSize
            if bw_front < entry - contract.tickSize * 4 and ((entry - bw_front) / risk) >= 1.4:
                tp_cand = min(bw_front, entry - 1.4 * risk)
        tp_val = contract.snap_price(min(tp_cand, entry - atr * 0.6))
        if tp_val >= entry:
            tp_val = contract.snap_price(entry - atr)
        return sl_val, tp_val

    if stance == "LONG":
        sl, tp = _compute_long_levels()
    elif stance == "SHORT":
        sl, tp = _compute_short_levels()
    else:
        sl, tp = _compute_long_levels() if composite >= 0 else _compute_short_levels()

    rr_ratio = round(abs(tp - entry) / max(abs(entry - sl), contract.tickSize), 2)

    if stance in ("LONG", "SHORT") and rr_ratio < 1.35:
        stance = "STAND_ASIDE"
        if "POOR_RISK_REWARD" not in conflict_flags:
            conflict_flags.append("POOR_RISK_REWARD")

    if stance == "STAND_ASIDE":
        grade = "NO_TRADE"
    elif abs(composite) >= 52.0 and aligned_pillars >= 4 and rr_ratio >= 2.0 and not conflict_flags:
        grade = "A"
    elif abs(composite) >= 32.0 and rr_ratio >= 1.5:
        grade = "B"
    else:
        grade = "C"

    # Build up to 4 crisp quantitative rationale bullets citing live values
    bid_wall_txt = (
        f"${float(nearest_bid_wall['price']):,.0f} ({float(nearest_bid_wall['size']):.1f} BTC)"
        if isinstance(nearest_bid_wall, dict) and nearest_bid_wall.get("price")
        else "none near"
    )
    ask_wall_txt = (
        f"${float(nearest_ask_wall['price']):,.0f} ({float(nearest_ask_wall['size']):.1f} BTC)"
        if isinstance(nearest_ask_wall, dict) and nearest_ask_wall.get("price")
        else "none near"
    )

    bullets = [
        f"Composite {composite:+.1f}/100 ({aligned_pillars}/6 pillars aligned on {timeframe}) | Cone p50 ${p50:,.0f} (conf {conf:.0f}).",
        f"LOB walls: Bid {bid_wall_txt} vs Ask {ask_wall_txt} | Imbalance {imb_ratio:+.2f}, abs +{sell_abs}/-{buy_abs}.",
        f"Order Flow: VWAP ${vwap:,.0f} ({vwap_atr:+.2f} ATR), CVD slope {cvd_slope:+.1f}, RSI {rsi14:.1f}, SMC {structure}.",
    ]
    if stance == "STAND_ASIDE":
        flag_note = ", ".join(conflict_flags) if conflict_flags else "conviction below +/-22 threshold"
        bullets.append(f"Standing aside ({flag_note}); reference bracket SL ${sl:,.0f} / TP ${tp:,.0f} ({rr_ratio:.2f}x).")
    else:
        bullets.append(f"{stance} Grade {grade}: Entry ${entry:,.0f} | SL ${sl:,.0f} | TP ${tp:,.0f} ({rr_ratio:.2f}x R:R).")

    diagnostics = {
        "compositeScore": composite,
        "engineMode": "LOCAL_QUANT_6PILLAR",
        "timeframe": timeframe,
        "riskReward": rr_ratio,
        "alignedPillars": aligned_pillars,
        "pillars": pillars,
        "wallContext": {
            "nearestBidWall": nearest_bid_wall,
            "nearestAskWall": nearest_ask_wall,
            "bidDepthNear": round(bid_near, 2),
            "askDepthNear": round(ask_near, 2),
            "imbalanceRatio": round(imb_ratio, 3),
            "recentSellAbsorption": sell_abs,
            "recentBuyAbsorption": buy_abs,
            "spoofPulls": spoof_pulls,
        },
        "regimeContext": {
            "trend": weekly_trend,
            "volBucket": vol_bucket,
            "empiricalCoverage90": emp_cov,
            "conformalAdjusted": conformal_adj,
            "shocks": shocks,
        },
        "analogueConsensus": {
            "total": int(cone.get("analogueCount", total_ana)),
            "confirmed": confirmed_cnt,
            "rejected": rejected_cnt,
            "bullPct": round(bull_pct, 1),
            "bearPct": round(bear_pct, 1),
        },
        "invalidationSummary": (
            f"Invalidate LONG below ${sl:,.0f} or bearish CVD/regime flip"
            if stance == "LONG"
            else (
                f"Invalidate SHORT above ${sl:,.0f} or bullish reclaim"
                if stance == "SHORT"
                else "Wait for >= +22 or <= -22 composite conviction with clear R:R >= 1.35x"
            )
        ),
    }

    return {
        "stance": stance,
        "setupGrade": grade,
        "entry": entry,
        "stopLoss": sl,
        "takeProfit": tp,
        "rationaleBullets": bullets[:4],
        "conflictFlags": conflict_flags,
        "diagnostics": diagnostics,
    }


class AiTechnicalAnalyzer:
    """Weighted 6-pillar multi-factor analyzer with optional external LLM API hook & 429 backoff."""

    def __init__(self, api_key: str = "", model: str = "", timeout_sec: int = 20) -> None:
        self.api_key = api_key
        self.model = model
        self.timeout_sec = timeout_sec
        self.paused_until_utc_ms: int = 0
        self.parse_error_count: int = 0
        self.divergence_count: int = 0

    def analyze_deterministic(
        self,
        payload: Dict[str, Any],
        contract: ContractSpec,
        mode: str = "SIMULATED",
        live_market: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Produce a strictly schema-valid structured analysis from live 6-pillar metrics."""
        evaluated = evaluate_six_pillars(payload, contract, live_market=live_market)
        raw = {
            "requestId": payload["requestId"],
            "asOfUtcTsMs": int(payload["asOfUtcTsMs"]),
            "stance": evaluated["stance"],
            "setupGrade": evaluated["setupGrade"],
            "suggestedEntry": evaluated["entry"],
            "suggestedStopLoss": evaluated["stopLoss"],
            "suggestedTakeProfit": evaluated["takeProfit"],
            "rationaleBullets": evaluated["rationaleBullets"],
            "conflictFlags": evaluated["conflictFlags"],
        }
        close_px = float((live_market or {}).get("close", payload["intraday15mSummary"]["close"]))
        validated, ok = validate_and_reconcile_ai_output(
            raw_output=raw,
            expected_request_id=payload["requestId"],
            contract=contract,
            forecast_cone=(live_market or {}).get("forecastCone") or payload["forecastCone"],
            current_close=close_px,
            now_utc_ts_ms=int(payload["asOfUtcTsMs"]),
            mode=mode,
        )
        if not ok:
            self.parse_error_count += 1
        if "CONE_AI_DIVERGENCE" in validated.get("conflictFlags", []):
            self.divergence_count += 1
        diag = evaluated["diagnostics"]
        if validated["stance"] == "STAND_ASIDE" and evaluated["stance"] != "STAND_ASIDE":
            diag["invalidationSummary"] = (
                f"Downgraded to STAND_ASIDE ({', '.join(validated.get('conflictFlags', []))})"
            )
        self._last_diagnostics = diag
        return validated

    async def analyze_with_diagnostics(
        self,
        payload: Dict[str, Any],
        contract: ContractSpec,
        mode: str = "SIMULATED",
        live_market: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Run AI analysis returning both schema-validated output and rich 6-pillar diagnostics."""
        now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
        if now_ms < self.paused_until_utc_ms or not self.api_key or not self.model:
            validated = self.analyze_deterministic(payload, contract, mode=mode, live_market=live_market)
            return validated, dict(self._last_diagnostics)

        det_eval = evaluate_six_pillars(payload, contract, live_market=live_market)
        diagnostics = det_eval["diagnostics"]

        # Optional OpenAI-compatible JSON endpoint if configured via env
        try:
            llm_context = dict(payload)
            if live_market:
                llm_context["liveOrderBookAndPillars"] = diagnostics
            async with httpx.AsyncClient(timeout=self.timeout_sec) as client:
                resp = await client.post(
                    "https://api.openai.com/v1/chat/completions",
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": self.model,
                        "response_format": {"type": "json_object"},
                        "messages": [
                            {
                                "role": "system",
                                "content": "Return strict Intergestic AiAnalyzerOutput JSON only.",
                            },
                            {"role": "user", "content": json.dumps(llm_context)},
                        ],
                    },
                )
                if resp.status_code == 429:
                    retry_after = float(resp.headers.get("Retry-After", "60"))
                    self.paused_until_utc_ms = now_ms + int(retry_after * 1000)
                    validated = self.analyze_deterministic(payload, contract, mode=mode, live_market=live_market)
                    return validated, dict(self._last_diagnostics)
                resp.raise_for_status()
                content = resp.json()["choices"][0]["message"]["content"]
                raw = json.loads(content)
                close_px = float((live_market or {}).get("close", payload["intraday15mSummary"]["close"]))
                validated, ok = validate_and_reconcile_ai_output(
                    raw_output=raw,
                    expected_request_id=payload["requestId"],
                    contract=contract,
                    forecast_cone=(live_market or {}).get("forecastCone") or payload["forecastCone"],
                    current_close=close_px,
                    now_utc_ts_ms=now_ms,
                    mode=mode,
                )
                if not ok:
                    self.parse_error_count += 1
                if "CONE_AI_DIVERGENCE" in validated.get("conflictFlags", []):
                    self.divergence_count += 1
                diagnostics["engineMode"] = f"LLM:{self.model}"
                return validated, diagnostics
        except Exception:
            self.parse_error_count += 1
            validated = self.analyze_deterministic(payload, contract, mode=mode, live_market=live_market)
            return validated, dict(self._last_diagnostics)

    async def analyze(
        self,
        payload: Dict[str, Any],
        contract: ContractSpec,
        mode: str = "SIMULATED",
        live_market: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Run AI analysis; honors 429 Retry-After pause and falls back cleanly to deterministic mode."""
        validated, _ = await self.analyze_with_diagnostics(
            payload, contract, mode=mode, live_market=live_market
        )
        return validated

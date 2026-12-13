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


class AiTechnicalAnalyzer:
    """Deterministic local quantitative analyzer with optional external LLM API hook & 429 backoff."""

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
    ) -> Dict[str, Any]:
        """Produce a strictly schema-valid structured analysis from the quantitative payload."""
        cone = payload["forecastCone"]
        intraday = payload["intraday15mSummary"]
        weekly = payload["weeklyRegime"]
        close_px = float(intraday["close"])
        atr = max(float(intraday.get("atr1d", contract.tickSize * 10)), contract.tickSize)
        p05 = float(cone["quantiles"]["p05"][-1])
        p25 = float(cone["quantiles"]["p25"][-1])
        p50 = float(cone["quantiles"]["p50"][-1])
        p75 = float(cone["quantiles"]["p75"][-1])
        p95 = float(cone["quantiles"]["p95"][-1])
        conf = float(cone["confidenceScore"])
        structure = str(intraday.get("structureEvent", "NONE"))

        stance = "STAND_ASIDE"
        grade = "NO_TRADE"
        sl = close_px
        tp = close_px
        bullets: List[str] = []

        if conf >= 65 and p50 > close_px + 0.2 * atr and weekly["trend"] != "DOWNTREND":
            stance = "LONG"
            grade = "A" if conf >= 78 and structure in ("BOS_BULL", "CHOCH_BULL") else "B"
            sl = contract.snap_price(min(p05, close_px - atr * 0.8))
            tp = contract.snap_price(max(p75, close_px + atr * 1.2))
            bullets = [
                f"{contract.symbol} weekly regime {weekly['trend']} ({weekly['volBucket']}).",
                f"Cone median p50 ({p50:.2f}) projects upside above spot ({close_px:.2f}) at confidence {conf:.0f}.",
                f"15m structure={structure}, VWAP={intraday['vwap']:.2f}, CVD delta={intraday['cvdDelta']:.1f}.",
                f"SL anchored near p05 ({sl:.2f}); TP anchored near p75 ({tp:.2f}).",
            ]
        elif conf >= 65 and p50 < close_px - 0.2 * atr and weekly["trend"] != "UPTREND":
            stance = "SHORT"
            grade = "A" if conf >= 78 and structure in ("BOS_BEAR", "CHOCH_BEAR") else "B"
            sl = contract.snap_price(max(p95, close_px + atr * 0.8))
            tp = contract.snap_price(min(p25, close_px - atr * 1.2))
            bullets = [
                f"{contract.symbol} weekly regime {weekly['trend']} ({weekly['volBucket']}).",
                f"Cone median p50 ({p50:.2f}) projects downside below spot ({close_px:.2f}) at confidence {conf:.0f}.",
                f"15m structure={structure}, VWAP={intraday['vwap']:.2f}, CVD delta={intraday['cvdDelta']:.1f}.",
                f"SL anchored near p95 ({sl:.2f}); TP anchored near p25 ({tp:.2f}).",
            ]
        else:
            bullets = [
                f"Standing aside on {contract.symbol}: cone confidence={conf:.0f}, p50={p50:.2f} vs spot={close_px:.2f}.",
                f"Weekly regime {weekly['trend']} ({weekly['volBucket']}); 15m event={structure}.",
                f"Empirical 90% coverage={cone['empiricalCoverage90']:.2f} across {cone['analogueCount']} purged analogues.",
            ]

        raw = {
            "requestId": payload["requestId"],
            "asOfUtcTsMs": int(payload["asOfUtcTsMs"]),
            "stance": stance,
            "setupGrade": grade,
            "suggestedEntry": contract.snap_price(close_px),
            "suggestedStopLoss": sl,
            "suggestedTakeProfit": tp,
            "rationaleBullets": bullets[:4],
            "conflictFlags": [],
        }

        validated, ok = validate_and_reconcile_ai_output(
            raw_output=raw,
            expected_request_id=payload["requestId"],
            contract=contract,
            forecast_cone=cone,
            current_close=close_px,
            now_utc_ts_ms=int(payload["asOfUtcTsMs"]),
            mode=mode,
        )
        if not ok:
            self.parse_error_count += 1
        if "CONE_AI_DIVERGENCE" in validated.get("conflictFlags", []):
            self.divergence_count += 1
        return validated

    async def analyze(
        self,
        payload: Dict[str, Any],
        contract: ContractSpec,
        mode: str = "SIMULATED",
    ) -> Dict[str, Any]:
        """Run AI analysis; honors 429 Retry-After pause and falls back cleanly to deterministic mode."""
        now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
        if now_ms < self.paused_until_utc_ms or not self.api_key or not self.model:
            return self.analyze_deterministic(payload, contract, mode=mode)

        # Optional OpenAI-compatible JSON endpoint if configured via env
        try:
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
                            {"role": "user", "content": json.dumps(payload)},
                        ],
                    },
                )
                if resp.status_code == 429:
                    retry_after = float(resp.headers.get("Retry-After", "60"))
                    self.paused_until_utc_ms = now_ms + int(retry_after * 1000)
                    return self.analyze_deterministic(payload, contract, mode=mode)
                resp.raise_for_status()
                content = resp.json()["choices"][0]["message"]["content"]
                raw = json.loads(content)
                validated, ok = validate_and_reconcile_ai_output(
                    raw_output=raw,
                    expected_request_id=payload["requestId"],
                    contract=contract,
                    forecast_cone=payload["forecastCone"],
                    current_close=float(payload["intraday15mSummary"]["close"]),
                    now_utc_ts_ms=now_ms,
                    mode=mode,
                )
                if not ok:
                    self.parse_error_count += 1
                if "CONE_AI_DIVERGENCE" in validated.get("conflictFlags", []):
                    self.divergence_count += 1
                return validated
        except Exception:
            self.parse_error_count += 1
            return self.analyze_deterministic(payload, contract, mode=mode)

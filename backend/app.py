"""Intergestic FastAPI HTTP + /ws/terminal WebSocket server with R2 hydration & graceful shutdown."""

from __future__ import annotations

import asyncio
import json
import logging
import signal
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import pandas as pd
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

from backend.config import (
    AUG_2026_UTC_MS,
    CONTRACT_REGISTRY,
    DEFAULT_SYMBOL,
    PROJECT_ROOT,
    TIMEFRAME_MS,
    get_contract,
    load_settings,
)
from backend.engine.ai_analyzer import AiTechnicalAnalyzer, build_ai_analyzer_input
from backend.engine.analogues import AnalogueMatcher, AnalogueMatchState
from backend.engine.champion_challenger import StrategyConfig, run_friday_champion_challenger
from backend.engine.cone import CoverageTracker, build_forecast_cone, evaluate_trade_signal
from backend.engine.indicators import classify_weekly_regime, compute_intraday_15m_summary
from backend.engine.risk_gate import RiskRules, derive_lock_reason
from backend.engine.simulator import generate_synthetic_history, make_prng
from backend.ingestion.raw_logger import RawWireLogger
from backend.ingestion.scheduler import aggregate_bars
from backend.storage.duckdb_repo import DuckDbRepo
from backend.storage.parquet_store import ParquetStore
from backend.storage.r2_sync import R2SyncManager

logger = logging.getLogger("intergestic")
FRONTEND_PATH = PROJECT_ROOT / "frontend" / "terminal.html"


class RuntimeState:
    """In-memory runtime engine coordinating ingestion, Parquet/DuckDB, R2 sync, analogues, and WS broadcasts."""

    def __init__(self) -> None:
        self.settings = load_settings()
        self.settings.ensure_dirs()
        self.raw_logger = RawWireLogger(self.settings.raw_dir)
        self.parquet_store = ParquetStore(self.settings.parquet_dir)
        self.duckdb_repo = DuckDbRepo(self.settings.parquet_dir)
        self.r2_sync = R2SyncManager(self.settings.r2, self.settings.data_dir)
        self.ai_analyzer = AiTechnicalAnalyzer(
            api_key=self.settings.ai_analyzer_api_key,
            model=self.settings.ai_analyzer_model,
            timeout_sec=self.settings.ai_analyzer_timeout_sec,
        )
        self.matcher = AnalogueMatcher(window_len=20, horizon_len=5, top_k=200)
        self.coverage_trackers: Dict[str, CoverageTracker] = {
            sym: CoverageTracker(window_size=60) for sym in CONTRACT_REGISTRY
        }
        self.analogue_states: Dict[str, AnalogueMatchState] = {}
        self.cones: Dict[str, Dict[str, Any]] = {}
        self.weekly_regimes: Dict[str, Dict[str, Any]] = {}
        self.intraday_summaries: Dict[str, Dict[str, Any]] = {}
        self.latest_reports: List[Dict[str, Any]] = []
        self.sim_clock_utc_ms: int = AUG_2026_UTC_MS
        self.last_bar_wall_ts: float = time.time()
        self.dropped_ticks: int = 0
        self.is_paused: bool = False
        self.speed_multiplier: int = 1
        self.risk_rules = RiskRules()
        self.daily_pnl: float = 0.0
        self.prng = make_prng("mulberry32", self.settings.prng_seed)
        self.ws_clients: Set[WebSocket] = set()
        self._bg_task: Optional[asyncio.Task] = None
        self._stop_event = asyncio.Event()
        self._bootstrapped = False

    def bootstrap(self) -> None:
        """Hydrate from R2 (if configured), ensure baseline Bitcoin Parquet history, and warm analogues/cones."""
        if self._bootstrapped:
            return
        self.r2_sync.hydrate_from_r2()

        for sym, contract in CONTRACT_REGISTRY.items():
            existing_1d = self.duckdb_repo.query_bars(sym, "1d")
            existing_15m = self.duckdb_repo.query_bars(sym, "15m")
            if len(existing_1d) < 1400 or len(existing_15m) < 50:
                hist = generate_synthetic_history(
                    contract,
                    seed=self.settings.prng_seed,
                    daily_bars=1500,
                    intraday_15m_bars=192,
                    end_utc_ms=AUG_2026_UTC_MS,
                )
                for tf in ("1d", "1w", "15m"):
                    self.parquet_store.write_bars(hist[tf].to_dict(orient="records"))

            self.recompute_symbol_analytics(sym)

        # Load any existing Friday champion/challenger reports from data/reports
        self.latest_reports = []
        for p in sorted(self.settings.reports_dir.glob("champion_challenger_*.json")):
            try:
                self.latest_reports.append(json.loads(p.read_text(encoding="utf-8")))
            except Exception:
                pass
        self._bootstrapped = True

    def recompute_symbol_analytics(self, symbol: str) -> None:
        contract = get_contract(symbol)
        df_1d = self.duckdb_repo.query_bars(symbol, "1d")
        df_1w = self.duckdb_repo.query_bars(symbol, "1w")
        df_15m = self.duckdb_repo.query_bars(symbol, "15m", limit=192)
        if df_1w.empty and not df_1d.empty:
            df_1w = pd.DataFrame(aggregate_bars(df_1d.to_dict(orient="records"), "1w"))

        regime = classify_weekly_regime(df_1w)
        self.weekly_regimes[symbol] = regime

        if len(df_1d) >= self.matcher.window_len + self.matcher.embargo_bars:
            state = self.matcher.match(
                df_1d,
                symbol,
                tick_size=contract.tickSize,
                default_regime_tag=str(regime["regimeTag"]),
            )
            self.analogue_states[symbol] = state
            self.cones[symbol] = build_forecast_cone(
                state,
                timeframe="1d",
                coverage_tracker=self.coverage_trackers[symbol],
            )
            atr_1d = float(state.sigma_trailing * state.anchor_close)
        else:
            atr_1d = contract.initialPrice * 0.025

        self.intraday_summaries[symbol] = compute_intraday_15m_summary(
            df_15m, atr_1d=atr_1d, tick_size=contract.tickSize
        )

    def make_envelope(self, msg_type: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "type": msg_type,
            "utcTsMs": int(self.sim_clock_utc_ms),
            "payload": payload,
        }

    async def broadcast(self, envelope: Dict[str, Any]) -> None:
        if not self.ws_clients:
            return
        data = json.dumps(envelope, separators=(",", ":"))
        dead: List[WebSocket] = []
        for ws in list(self.ws_clients):
            try:
                await ws.send_text(data)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.ws_clients.discard(ws)

    def step_simulated_tick(self) -> List[Dict[str, Any]]:
        """Advance simulated Bitcoin prices by one tick, emitting WsEnvelope frames."""
        envelopes: List[Dict[str, Any]] = []
        if self.is_paused:
            return envelopes

        dt_ms = 1000 * self.speed_multiplier
        self.sim_clock_utc_ms += dt_ms

        for sym, contract in CONTRACT_REGISTRY.items():
            summary = self.intraday_summaries.get(sym)
            last_px = float(summary["close"]) if summary and summary.get("close") else contract.initialPrice
            sigma_tick = (contract.annualizedVol / (365.0 * 86400.0) ** 0.5) * (dt_ms / 1000.0) ** 0.5
            z = self.prng.next_normal()
            new_px = contract.snap_price(max(contract.tickSize * 10, last_px * (1.0 + sigma_tick * z)))
            if summary is not None:
                summary["close"] = new_px

            spread = contract.tickSize * 2
            bid = contract.snap_price(new_px - spread / 2.0)
            ask = contract.snap_price(new_px + spread / 2.0)
            envelopes.append(
                self.make_envelope(
                    "tick_update",
                    {
                        "symbol": sym,
                        "price": new_px,
                        "bid": bid,
                        "ask": ask,
                        "volume": round(0.05 + abs(z) * 0.8, 4),
                        "venueType": contract.venueType,
                    },
                )
            )

            # Build lightweight DOM ladder around mid
            levels = 8
            bids = [
                {
                    "price": contract.snap_price(bid - i * contract.tickSize),
                    "size": round(0.25 + (levels - i) * 0.35 + self.prng.next_float() * 1.4, 3),
                }
                for i in range(levels)
            ]
            asks = [
                {
                    "price": contract.snap_price(ask + i * contract.tickSize),
                    "size": round(0.25 + (levels - i) * 0.35 + self.prng.next_float() * 1.4, 3),
                }
                for i in range(levels)
            ]
            envelopes.append(
                self.make_envelope(
                    "dom_snapshot",
                    {"symbol": sym, "bids": bids, "asks": asks, "mid": new_px},
                )
            )

        self.last_bar_wall_ts = time.time()
        return envelopes

    async def ws_broadcast_loop(self) -> None:
        """Background emitter pushing tick/DOM/health frames to connected WebSocket clients."""
        tick_counter = 0
        while not self._stop_event.is_set():
            try:
                await asyncio.sleep(1.0)
                if not self.ws_clients:
                    continue
                frames = self.step_simulated_tick()
                for frame in frames:
                    await self.broadcast(frame)
                tick_counter += 1
                if tick_counter % 5 == 0:
                    await self.broadcast(self.make_envelope("health_status", self.health_payload()))
            except asyncio.CancelledError:
                break
            except Exception as exc:
                self.dropped_ticks += 1
                logger.exception("WS broadcast tick error: %s", exc)

    def health_payload(self) -> Dict[str, Any]:
        last_bar_age = max(0, int(time.time() - self.last_bar_wall_ts))
        is_stale = self.settings.mode == "LIVE_WS" and last_bar_age > (2 * 900 + 15)
        lock_reason = derive_lock_reason(
            risk_rules=self.risk_rules,
            daily_pnl=self.daily_pnl,
            is_paused=self.is_paused,
            is_feed_stale=is_stale,
        )
        return {
            "status": "ok",
            "mode": self.settings.mode,
            "activeSymbols": list(CONTRACT_REGISTRY.keys()),
            "lastBarAge": last_bar_age,
            "droppedTicks": self.dropped_ticks,
            "lockReason": lock_reason,
            "r2": self.r2_sync.status(),
            "aiParseErrors": self.ai_analyzer.parse_error_count,
            "aiDivergences": self.ai_analyzer.divergence_count,
        }

    def flush_to_r2_on_shutdown(self) -> List[str]:
        return self.r2_sync.sync_all_local()


runtime = RuntimeState()


@asynccontextmanager
async def lifespan(app: FastAPI):
    runtime.bootstrap()
    runtime._stop_event.clear()
    runtime._bg_task = asyncio.create_task(runtime.ws_broadcast_loop())
    try:
        yield
    finally:
        runtime._stop_event.set()
        if runtime._bg_task is not None:
            runtime._bg_task.cancel()
            try:
                await runtime._bg_task
            except asyncio.CancelledError:
                pass
        runtime.flush_to_r2_on_shutdown()


app = FastAPI(title="Intergestic Macro Terminal & Historical Analogue Engine", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
async def serve_terminal():
    if FRONTEND_PATH.exists():
        return FileResponse(
            FRONTEND_PATH,
            media_type="text/html",
            headers={
                "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
                "Pragma": "no-cache",
                "Expires": "0",
            },
        )
    return JSONResponse({"service": "intergestic", "status": "frontend_missing"}, status_code=404)


@app.get("/healthz")
async def healthz():
    return runtime.health_payload()


@app.get("/api/contracts")
async def list_contracts():
    return {"contracts": [spec.to_schema_dict() for spec in CONTRACT_REGISTRY.values()]}


@app.get("/api/bars/{symbol}/{timeframe}")
async def get_bars(symbol: str, timeframe: str, limit: int = 200):
    if symbol not in CONTRACT_REGISTRY:
        raise HTTPException(status_code=404, detail=f"Unknown symbol: {symbol}")
    if timeframe not in TIMEFRAME_MS:
        raise HTTPException(status_code=400, detail=f"Unsupported timeframe: {timeframe}")
    df = runtime.duckdb_repo.query_bars(symbol, timeframe, limit=limit)
    return {"symbol": symbol, "timeframe": timeframe, "bars": df.to_dict(orient="records")}


@app.get("/api/cone/{symbol}")
async def get_cone(symbol: str, horizon_bars: int = 5):
    if symbol not in CONTRACT_REGISTRY:
        raise HTTPException(status_code=404, detail=f"Unknown symbol: {symbol}")
    contract = get_contract(symbol)
    if horizon_bars != 5:
        df_1d = runtime.duckdb_repo.query_bars(symbol, "1d")
        matcher = AnalogueMatcher(window_len=20, horizon_len=max(1, min(20, horizon_bars)), top_k=200)
        state = matcher.match(df_1d, symbol, tick_size=contract.tickSize)
        cone = build_forecast_cone(state, timeframe="1d", coverage_tracker=runtime.coverage_trackers[symbol])
        analogues = state.active
    else:
        cone = runtime.cones.get(symbol)
        state = runtime.analogue_states.get(symbol)
        analogues = state.active if state else []
    regime = runtime.weekly_regimes.get(symbol, {"trend": "RANGE", "volBucket": "NORMAL_VOL", "regimeTag": "RANGE|NORMAL_VOL"})
    intraday = runtime.intraday_summaries.get(symbol, {})
    signal_eval = (
        evaluate_trade_signal(
            contract=contract,
            lock_reason=runtime.health_payload()["lockReason"],
            weekly_trend=str(regime["trend"]),
            cone=cone,
            intraday_summary=intraday,
        )
        if cone
        else {"stance": "STAND_ASIDE"}
    )
    return {
        "symbol": symbol,
        "cone": cone,
        "weeklyRegime": regime,
        "intraday15mSummary": intraday,
        "signal": signal_eval,
        "analogues": analogues[:200],
    }


class AiAnalyzeRequest(BaseModel):
    symbol: str = DEFAULT_SYMBOL
    activeShockTags: List[str] = []
    timeframe: str = "15m"
    simClockUtcMs: Optional[int] = None
    liveMarket: Optional[Dict[str, Any]] = None


@app.post("/api/ai/analyze")
async def run_ai_analysis(req: AiAnalyzeRequest):
    if req.symbol not in CONTRACT_REGISTRY:
        raise HTTPException(status_code=404, detail=f"Unknown symbol: {req.symbol}")
    contract = get_contract(req.symbol)
    cone = runtime.cones.get(req.symbol)
    state = runtime.analogue_states.get(req.symbol)
    if cone is None or state is None:
        runtime.recompute_symbol_analytics(req.symbol)
        cone = runtime.cones[req.symbol]
        state = runtime.analogue_states[req.symbol]

    lm = dict(req.liveMarket) if isinstance(req.liveMarket, dict) else None
    as_of_ms = int(req.simClockUtcMs) if req.simClockUtcMs is not None else runtime.sim_clock_utc_ms
    weekly_regime = dict(runtime.weekly_regimes.get(req.symbol, {"trend": "RANGE", "volBucket": "NORMAL_VOL"}))
    intraday = dict(runtime.intraday_summaries.get(req.symbol, {}))
    use_cone = cone

    if lm is not None:
        lm.setdefault("timeframe", req.timeframe)
        if isinstance(lm.get("weeklyRegime"), dict):
            weekly_regime.update(lm["weeklyRegime"])
        if isinstance(lm.get("forecastCone"), dict) and isinstance(lm["forecastCone"].get("quantiles"), dict):
            use_cone = lm["forecastCone"]
        ob = lm.get("orderBook") if isinstance(lm.get("orderBook"), dict) else {}
        close_px = float(lm.get("close", intraday.get("close", contract.initialPrice)))
        intraday["close"] = close_px
        if "atr1d" in lm and lm["atr1d"] is not None:
            intraday["atr1d"] = float(lm["atr1d"])
        if "vwap" in lm and lm["vwap"] is not None:
            intraday["vwap"] = float(lm["vwap"])
        if "cvdDelta" in lm and lm["cvdDelta"] is not None:
            intraday["cvdDelta"] = float(lm["cvdDelta"])
        if "structureEvent" in lm and lm["structureEvent"]:
            intraday["structureEvent"] = str(lm["structureEvent"])
        if isinstance(ob.get("nearestAskWall"), dict) and ob["nearestAskWall"].get("price") is not None:
            intraday["nearestLiquidityAbove"] = float(ob["nearestAskWall"]["price"])
        if isinstance(ob.get("nearestBidWall"), dict) and ob["nearestBidWall"].get("price") is not None:
            intraday["nearestLiquidityBelow"] = float(ob["nearestBidWall"]["price"])

    payload = build_ai_analyzer_input(
        contract=contract,
        as_of_utc_ts_ms=as_of_ms,
        weekly_regime=weekly_regime,
        intraday_15m_summary=intraday,
        forecast_cone=use_cone,
        top_analogues=state.active,
        active_shock_tags=req.activeShockTags,
    )
    result, diagnostics = await runtime.ai_analyzer.analyze_with_diagnostics(
        payload,
        contract,
        mode=runtime.settings.mode,
        live_market=lm,
    )
    return {"input": payload, "output": result, "diagnostics": diagnostics}


@app.post("/api/reports/friday-evaluate")
async def trigger_friday_report(symbol: str = DEFAULT_SYMBOL, challenger_temperature: float = 0.65):
    if symbol not in CONTRACT_REGISTRY:
        raise HTTPException(status_code=404, detail=f"Unknown symbol: {symbol}")
    contract = get_contract(symbol)
    df_1d = runtime.duckdb_repo.query_bars(symbol, "1d")
    champion = StrategyConfig(name="champion_v1", temperature=0.75)
    challenger = StrategyConfig(name="challenger_temp", temperature=challenger_temperature)
    report = run_friday_champion_challenger(
        daily_df=df_1d,
        contract=contract,
        champion=champion,
        challenger=challenger,
        num_blocks=4,
        reports_dir=runtime.settings.reports_dir,
        as_of_utc_ms=runtime.sim_clock_utc_ms,
    )
    runtime.latest_reports.append(report)
    if "reportPath" in report:
        runtime.r2_sync.upload_files([Path(str(report["reportPath"]))])
    await runtime.broadcast(runtime.make_envelope("champion_challenger_report", report))
    return report


@app.get("/api/reports")
async def list_reports():
    return {"reports": runtime.latest_reports}


@app.websocket("/ws/terminal")
async def ws_terminal(websocket: WebSocket):
    await websocket.accept()
    runtime.ws_clients.add(websocket)
    try:
        # Send immediate hydration snapshot frames
        await websocket.send_text(
            json.dumps(runtime.make_envelope("health_status", runtime.health_payload()))
        )
        for sym in CONTRACT_REGISTRY:
            if sym in runtime.cones:
                await websocket.send_text(
                    json.dumps(runtime.make_envelope("cone_update", runtime.cones[sym]))
                )
            if sym in runtime.analogue_states:
                await websocket.send_text(
                    json.dumps(
                        runtime.make_envelope(
                            "analogues_update",
                            {
                                "symbol": sym,
                                "analogues": runtime.analogue_states[sym].active[:200],
                            },
                        )
                    )
                )

        while True:
            raw_msg = await websocket.receive_text()
            try:
                cmd = json.loads(raw_msg)
            except json.JSONDecodeError:
                continue
            action = cmd.get("action")
            if action == "set_pause":
                runtime.is_paused = bool(cmd.get("paused", False))
                await runtime.broadcast(runtime.make_envelope("health_status", runtime.health_payload()))
            elif action == "set_speed":
                spd = int(cmd.get("speed", 1))
                if spd in (1, 10, 20, 50, 100):
                    runtime.speed_multiplier = 1 if runtime.settings.mode == "LIVE_WS" else spd
            elif action == "ping":
                await websocket.send_text(
                    json.dumps(runtime.make_envelope("health_status", runtime.health_payload()))
                )
    except WebSocketDisconnect:
        pass
    finally:
        runtime.ws_clients.discard(websocket)

"""FastAPI server for the DrunkenYourGPT interactive educational Web Lab."""

from __future__ import annotations

import asyncio
import json
from dataclasses import asdict
from pathlib import Path
from typing import AsyncGenerator

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from ..config import DrunkConfig, PRESETS
from ..engine import DrunkenEngine, discover_local_models

app = FastAPI(title="DrunkenYourGPT Lab", version="0.1.0")

STATIC_DIR = Path(__file__).parent / "static"

_ENGINE_LOCK = asyncio.Lock()
_CURRENT_ENGINE: DrunkenEngine | None = None


def _get_or_load_engine(model_id: str) -> DrunkenEngine:
    global _CURRENT_ENGINE
    if _CURRENT_ENGINE is not None and _CURRENT_ENGINE.model_id == model_id:
        return _CURRENT_ENGINE
    _CURRENT_ENGINE = DrunkenEngine(model_id=model_id)
    return _CURRENT_ENGINE


class LoadModelRequest(BaseModel):
    model_id: str


class CompareRequest(BaseModel):
    model_id: str
    prompt: str = Field(..., min_length=1)
    max_new_tokens: int = Field(default=120, ge=8, le=512)
    run_sober: bool = True
    drunk_config: DrunkConfig = Field(default_factory=DrunkConfig)


@app.get("/")
async def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/locales/{lang}.json")
async def get_locale(lang: str):
    if lang not in ("en", "zh"):
        raise HTTPException(status_code=404, detail="Unsupported locale")
    return FileResponse(STATIC_DIR / "locales" / f"{lang}.json")


@app.get("/api/models")
async def list_models():
    models = discover_local_models()
    return {
        "models": [asdict(m) for m in models],
        "loaded_model": _CURRENT_ENGINE.metadata() if _CURRENT_ENGINE else None,
    }


@app.get("/api/presets")
async def list_presets():
    return {"presets": [p.model_dump() for p in PRESETS]}


@app.post("/api/load")
async def load_model(req: LoadModelRequest):
    async with _ENGINE_LOCK:
        try:
            engine = await asyncio.to_thread(_get_or_load_engine, req.model_id)
            return {"status": "ok", "model": engine.metadata()}
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/compare/stream")
async def compare_stream(req: CompareRequest, request: Request):
    async def event_stream() -> AsyncGenerator[str, None]:
        async with _ENGINE_LOCK:
            try:
                if await request.is_disconnected():
                    return
                yield f"data: {json.dumps({'type': 'status', 'message': f'Loading {req.model_id}...'})}\n\n"
                engine = await asyncio.to_thread(_get_or_load_engine, req.model_id)
                if await request.is_disconnected():
                    return
                yield f"data: {json.dumps({'type': 'model_ready', 'model': engine.metadata()})}\n\n"

                runs: list[tuple[str, DrunkConfig]] = []
                if req.run_sober:
                    sober_cfg = DrunkConfig(
                        seed=req.drunk_config.seed,
                        temperature=0.7,
                        top_k=50,
                        top_p=0.9,
                        repetition_penalty=1.05,
                    )
                    runs.append(("sober", sober_cfg))
                runs.append(("drunk", req.drunk_config))

                for lane, cfg in runs:
                    if await request.is_disconnected():
                        return
                    yield f"data: {json.dumps({'type': 'lane_start', 'lane': lane})}\n\n"
                    gen = engine.stream_generate(
                        prompt=req.prompt,
                        config=cfg,
                        max_new_tokens=req.max_new_tokens,
                    )
                    try:
                        # Pull steps on a worker thread so the event loop stays responsive
                        while True:
                            if await request.is_disconnected():
                                return
                            event = await asyncio.to_thread(next, gen, None)
                            if event is None:
                                break
                            event["lane"] = lane
                            yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
                    finally:
                        # Ensure DrunkInjectorContext.__exit__ runs immediately on early stop
                        gen.close()

                yield f"data: {json.dumps({'type': 'all_done'})}\n\n"
            except asyncio.CancelledError:
                return
            except Exception as exc:
                yield f"data: {json.dumps({'type': 'error', 'message': str(exc)})}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


def main() -> None:
    import uvicorn

    uvicorn.run("drunken_gpt.web.server:app", host="127.0.0.1", port=8765, reload=False)


if __name__ == "__main__":
    main()

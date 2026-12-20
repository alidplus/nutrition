"""Local pilot HTTP API. Bound to 127.0.0.1; no authentication; testing only."""
from __future__ import annotations

import argparse
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse

from .pipeline import PilotEngine, PilotError

STATIC_DIR = Path(__file__).resolve().parent / "static"
LOOPBACK = {"127.0.0.1", "localhost", "::1"}


def refuse_non_loopback(host: str, allow_remote: bool = False) -> None:
    if host not in LOOPBACK and not allow_remote:
        raise SystemExit("Refusing to bind a non-loopback address. This API has no authentication.")


def create_app(engine: PilotEngine | None = None) -> FastAPI:
    engine = engine or PilotEngine()
    app = FastAPI(
        title="nutrition-ai pilot inference",
        description=(
            "Local testing API. Upload 1 to 4 photos of the same dish. "
            "Returns Stage 1 food/plate detections and Stage 2 visual volume (vol1) in mL. "
            "Real volume (vol3) is not computed."
        ),
        docs_url="/api/docs",
        redoc_url=None,
    )
    app.state.engine = engine
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://127.0.0.1:5173", "http://localhost:5173"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/", response_class=HTMLResponse)
    def ui():
        index = STATIC_DIR / "index.html"
        if not index.is_file():
            raise HTTPException(500, "pilot UI file is missing")
        return FileResponse(index, media_type="text/html")

    @app.get("/api/health")
    def health():
        return engine.health()

    @app.post("/api/predict")
    async def predict(files: list[UploadFile] = File(..., description="1 to 4 photos of the same dish")):
        uploads: list[tuple[str, bytes]] = []
        for item in files:
            data = await item.read()
            uploads.append((item.filename or "upload", data))
        try:
            return engine.predict_uploads(uploads)
        except PilotError as exc:
            raise HTTPException(exc.status_code, exc.message) from exc

    return app


def main(argv=None) -> None:
    import uvicorn

    ap = argparse.ArgumentParser(description="Local pilot inference API and UI")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--device", default="cpu", choices=("cpu", "cuda"),
                    help="cpu is the default so a running training job can keep the GPU")
    ap.add_argument("--seg-weights", default=None, help="Stage 1 YOLO best.pt")
    ap.add_argument("--volume-weights", default=None, help="Stage 2 volume best.pt")
    ap.add_argument("--config", default=None)
    ap.add_argument("--allow-remote", action="store_true")
    args = ap.parse_args(argv)
    refuse_non_loopback(args.host, args.allow_remote)
    engine = PilotEngine(
        seg_weights=args.seg_weights,
        volume_weights=args.volume_weights,
        device=args.device,
        config_path=args.config,
    )
    health = engine.health()
    print(f"Pilot UI   http://{args.host}:{args.port}/")
    print(f"API docs   http://{args.host}:{args.port}/api/docs")
    print(f"Device     {health['device']}")
    print(f"Stage 1    {health['seg_checkpoint']} ({'found' if health['seg_checkpoint_present'] else 'MISSING'})")
    print(f"Stage 2    {health['volume_checkpoint']} ({'found' if health['volume_checkpoint_present'] else 'MISSING'})")
    uvicorn.run(create_app(engine), host=args.host, port=args.port, log_level="info")


__all__ = ["create_app", "main", "refuse_non_loopback"]

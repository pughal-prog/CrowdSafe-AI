"""FastAPI server: live dashboard, video streams, JSON state and a WebSocket feed."""
from __future__ import annotations

import asyncio
import logging
import threading
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from ..config import PROJECT_ROOT
from ..pipeline.monitor import Monitor

log = logging.getLogger("crowdsafe.api")
DASHBOARD = PROJECT_ROOT / "dashboard" / "index.html"


def create_app(cfg: dict, source=None, start_monitor: bool = True) -> FastAPI:
    monitor = Monitor(cfg)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if start_monitor:
            th = threading.Thread(target=monitor.run, kwargs={"source": source}, daemon=True)
            th.start()
            app.state.thread = th
        yield
        monitor.stop_event.set()
        if start_monitor:
            app.state.thread.join(timeout=10)  # let the loop finish its frame before files close
        monitor.close()

    app = FastAPI(title="CrowdSafe AI", version="1.0", lifespan=lifespan)
    app.state.monitor = monitor

    app.mount("/vendor", StaticFiles(directory=DASHBOARD.parent / "vendor"), name="vendor")

    @app.get("/")
    def index():
        return FileResponse(DASHBOARD)

    @app.get("/api/state")
    def state():
        return JSONResponse(monitor.snapshot())

    @app.get("/api/alerts")
    def alerts():
        return JSONResponse(list(monitor.events))

    @app.get("/api/config")
    def config():
        safe = {k: cfg[k] for k in ("video", "zones", "levels", "forecast")}
        safe["alerts"] = {k: cfg["alerts"].get(k) for k in ("enabled", "provider", "min_level", "cooldown_seconds")}
        return JSONResponse(safe)

    @app.post("/api/alerts/test")
    def test_alert():
        ev = {"type": "alert", "zone": "TEST", "time": time.time(), "level": "high", "kind": "test", "density": 0,
              "forecast_peak": None, "eta_seconds": None, "message": "CrowdSafe test alert: SMS delivery check.", "sms": "sending"}
        monitor.alerts.dispatch(ev, on_done=monitor._sms_done)
        with monitor.lock:
            monitor.events.appendleft(ev)
        return {"ok": True, "provider": monitor.alerts.sender.name}

    @app.get("/frame/{kind}.jpg")
    def frame(kind: str):
        data = monitor.frame(kind)
        if data is None:
            return Response(status_code=204)
        return Response(content=data, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.get("/stream/{kind}.mjpg")
    async def stream(kind: str):
        async def gen():
            last = None
            while True:
                data = monitor.frame(kind)
                if data is not None and data is not last:
                    last = data
                    yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + data + b"\r\n"
                await asyncio.sleep(0.1)

        return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame")

    @app.websocket("/ws")
    async def ws(sock: WebSocket):
        await sock.accept()
        try:
            while True:
                await sock.send_json(monitor.snapshot())
                await asyncio.sleep(0.5)
        except (WebSocketDisconnect, RuntimeError):
            pass

    return app

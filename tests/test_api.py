"""End-to-end check: process a few frames, then hit the API endpoints. Run with:  pytest -q"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient  # noqa: E402

from crowdsafe.api.server import create_app  # noqa: E402
from crowdsafe.config import load_config  # noqa: E402
from crowdsafe.data.synthetic import random_points, render  # noqa: E402


def test_pipeline_and_api(tmp_path):
    cfg = load_config("configs/demo.yaml")
    cfg["logging"]["dir"] = str(tmp_path)
    cfg["video"]["input_width"] = 160
    cfg["model"]["density_weights"] = str(tmp_path / "none.pth")  # untrained model is fine for plumbing
    cfg["model"]["classifier_weights"] = str(tmp_path / "none.pth")
    cfg["model"]["forecaster_weights"] = str(tmp_path / "none.pth")
    cfg["model"]["gradcam_every"] = 2
    app = create_app(cfg, start_monitor=False)
    mon = app.state.monitor
    rng = np.random.default_rng(0)
    for i in range(6):
        frame = render(random_points(50, 90, 160, rng), 90, 160, rng)
        out = mon.process(frame, t=float(i))
    assert len(out["zones"]) == 2 and all("forecast" in z for z in out["zones"])

    with TestClient(app) as client:
        s = client.get("/api/state").json()
        assert s["status"] == "running" and len(s["zones"]) == 2
        assert client.get("/").status_code == 200
        for kind in ("raw", "density", "gradcam"):
            r = client.get(f"/frame/{kind}.jpg")
            assert r.status_code == 200 and r.content[:2] == b"\xff\xd8"
        assert client.post("/api/alerts/test").json()["ok"]
        with client.websocket_connect("/ws") as ws:
            assert "zones" in ws.receive_json()
    assert (tmp_path / "counts.csv").exists()

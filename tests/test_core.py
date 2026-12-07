"""Fast checks for the core pieces. Run with:  pytest -q"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from crowdsafe.data.density import density_from_points, downsample_density  # noqa: E402
from crowdsafe.data.synthetic import crowd_series, sample_image  # noqa: E402
from crowdsafe.models.csrnet import CSRNet  # noqa: E402
from crowdsafe.models.forecaster import CrowdForecaster  # noqa: E402
from crowdsafe.models.level_classifier import CrowdLevelClassifier  # noqa: E402
from crowdsafe.pipeline.risk import RiskEngine  # noqa: E402
from crowdsafe.pipeline.zones import Zone, zone_counts  # noqa: E402
from crowdsafe.xai.gradcam import GradCAM  # noqa: E402

LEVELS = {"moderate": 2.0, "high": 3.5, "critical": 5.0}


def test_density_map_preserves_count():
    pts = np.array([[10, 10], [50, 40], [52, 42], [100, 60]], np.float32)
    for adaptive in (True, False):
        d = density_from_points(pts, (80, 128), adaptive=adaptive)
        assert abs(d.sum() - 4) < 0.05
        assert abs(downsample_density(d).sum() - 4) < 0.05


def test_csrnet_output_stride_8():
    out = CSRNet()(torch.randn(1, 3, 128, 160))
    assert out.shape == (1, 1, 16, 20) and (out >= 0).all()


def test_gradcam_shape_and_range():
    m = CSRNet()
    cam = GradCAM(m, m.last_conv)(torch.randn(1, 3, 64, 96))
    assert cam.shape == (64, 96) and cam.min() >= 0 and cam.max() <= 1.0001


def test_classifier_and_attention():
    logits, attn = CrowdLevelClassifier()(torch.randn(2, 3, 3, 96, 96))
    assert logits.shape == (2, 4)
    assert torch.allclose(attn.sum(1), torch.ones(2), atol=1e-5)


def test_forecaster_predict_handles_short_history():
    f = CrowdForecaster(history=20, horizon=7)
    y = f.predict([1.0, 1.2, 1.5])
    assert y.shape == (7,) and (y >= 0).all()


def test_zone_counts_split_the_total():
    dens = np.ones((10, 20), np.float32)
    left = Zone("L", [[0, 0], [0.5, 0], [0.5, 1], [0, 1]], 10)
    right = Zone("R", [[0.5, 0], [1, 0], [1, 1], [0.5, 1]], 10)
    a, b = zone_counts(dens, [left, right])
    assert abs(a + b - 200) <= 20  # polygon edges may share a column


def test_risk_engine_alerts_once_then_escalates_then_clears():
    r = RiskEngine(LEVELS, "high", cooldown_seconds=100, clear_after_steps=2)
    assert r.update("Z", 0, 1.0, [1.0], 1) is None                     # low: nothing
    ev = r.update("Z", 1, 2.5, [3.0, 4.0], 1)                            # forecast high
    assert ev and ev["type"] == "alert" and ev["kind"] == "forecast" and ev["level"] == "high"
    assert r.update("Z", 2, 3.0, [4.0], 1) is None                       # same level: no repeat
    ev = r.update("Z", 3, 5.5, [5.6], 1)                                 # critical: escalation
    assert ev and ev["level"] == "critical" and ev["kind"] == "current"
    assert r.update("Z", 4, 1.0, [1.0], 1) is None
    ev = r.update("Z", 5, 1.0, [1.0], 1)
    assert ev and ev["type"] == "cleared"


def test_synthetic_generators():
    img, pts = sample_image(64, 80, 30, np.random.default_rng(0))
    assert img.shape == (64, 80, 3) and len(pts) <= 30
    s = crowd_series(100, np.random.default_rng(1))
    assert s.shape == (100,) and (s >= 0).all()

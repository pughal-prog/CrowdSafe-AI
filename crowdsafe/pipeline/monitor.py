"""The live monitoring loop: video in, densities, levels, forecasts, explanations and alerts out."""
from __future__ import annotations

import csv
import logging
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch

from ..alerts.sms import AlertDispatcher
from ..config import LEVEL_NAMES, pick_device, resolve
from ..models.csrnet import to_tensor
from ..models.io import load_classifier, load_density, load_forecaster
from ..xai.gradcam import GradCAM, overlay
from .preprocess import preprocess
from .risk import RiskEngine
from .zones import zone_counts, zones_from_config

log = logging.getLogger("crowdsafe.monitor")
LEVEL_BGR = [(80, 175, 76), (0, 193, 255), (0, 120, 245), (40, 40, 220)]  # green, amber, orange, red


def linear_forecast(series, horizon):
    """Fallback when no trained forecaster exists: extend the recent linear trend."""
    s = np.asarray(series[-10:], np.float32)
    if len(s) < 2:
        return np.full(horizon, s[-1] if len(s) else 0.0, np.float32)
    slope = np.polyfit(np.arange(len(s)), s, 1)[0]
    return np.clip(s[-1] + slope * np.arange(1, horizon + 1), 0, None)


class Monitor:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.vcfg, self.fcfg = cfg["video"], cfg["forecast"]
        self.device = pick_device(cfg["model"].get("device", "auto"))
        self.density_model, self.density_meta = load_density(resolve(cfg["model"]["density_weights"]), self.device)
        self.classifier, self.cls_meta = load_classifier(resolve(cfg["model"]["classifier_weights"]), self.device)
        self.forecaster, self.fc_meta = load_forecaster(resolve(cfg["model"]["forecaster_weights"]), self.device)
        self.gradcam = GradCAM(self.density_model, self.density_model.last_conv)
        self.zones = zones_from_config(cfg)
        self.risk = RiskEngine(cfg["levels"], cfg["alerts"].get("min_level", "high"),
                               cfg["alerts"].get("cooldown_seconds", 300), cfg["alerts"].get("clear_after_steps", 3))
        self.alerts = AlertDispatcher(cfg["alerts"])
        self.step = float(self.fcfg["step_seconds"])
        self.history_steps = int(self.fcfg["history_steps"])
        self.horizon = int(self.forecaster.horizon if self.forecaster else self.fcfg["horizon_steps"])
        self.series = {z.name: deque(maxlen=max(200, self.history_steps * 4)) for z in self.zones}
        self.bucket = {z.name: [] for z in self.zones}
        self.bucket_id = None
        self.clip = deque(maxlen=int(self.cls_meta.get("clip", 4)))
        self.events = deque(maxlen=200)
        self.lock = threading.Lock()
        self.frames = {"raw": None, "density": None, "gradcam": None}
        self.state = {"status": "starting", "zones": [], "classifier": None, "frame_index": 0, "t": 0.0}
        self.n = 0
        self.stop_event = threading.Event()
        logdir = resolve(cfg.get("logging", {}).get("dir", "logs"))
        logdir.mkdir(parents=True, exist_ok=True)
        self._counts_f = open(logdir / "counts.csv", "a", newline="")
        self._counts = csv.writer(self._counts_f)
        if self._counts_f.tell() == 0:
            self._counts.writerow(["timestamp", "zone", "count", "density", "level"])
        self._alerts_f = open(logdir / "alerts.csv", "a", newline="")
        self._alerts_csv = csv.writer(self._alerts_f)
        if self._alerts_f.tell() == 0:
            self._alerts_csv.writerow(["timestamp", "type", "zone", "level", "kind", "density", "forecast_peak", "message"])

    # ------------------------------------------------------------------ one frame
    @torch.no_grad()
    def _density(self, x):
        return self.density_model(x)[0, 0].cpu().numpy()

    def _classify(self):
        if self.classifier is None or len(self.clip) < self.clip.maxlen:
            return None
        clip = torch.stack(list(self.clip))[None].to(self.device)
        with torch.no_grad():
            logits, attn = self.classifier(clip)
        p = torch.softmax(logits, 1)[0].cpu().numpy()
        return {"level": LEVEL_NAMES[int(p.argmax())], "probs": {n: round(float(v), 3) for n, v in zip(LEVEL_NAMES, p)},
                "attention": [round(float(a), 3) for a in attn[0].cpu().numpy()]}

    def process(self, frame_bgr: np.ndarray, t: float) -> dict:
        img = preprocess(frame_bgr, self.vcfg.get("input_width", 768), self.vcfg.get("bilateral"))
        x = to_tensor(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).to(self.device)
        dens = self._density(x)
        counts = zone_counts(dens, self.zones)
        if self.classifier is not None:
            size = int(self.cls_meta.get("size", 160))
            self.clip.append(torch.nn.functional.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)[0])
        cls = self._classify()

        # time buckets for the forecaster
        b = int(t // self.step)
        new_step = self.bucket_id is not None and b != self.bucket_id
        if new_step:
            for z in self.zones:
                if self.bucket[z.name]:
                    self.series[z.name].append(float(np.mean(self.bucket[z.name])))
                self.bucket[z.name] = []
        self.bucket_id = b

        zone_out, fired = [], []
        for z, c in zip(self.zones, counts):
            d = c / z.area_m2
            self.bucket[z.name].append(d)
            ser = list(self.series[z.name]) + [float(np.mean(self.bucket[z.name]))]
            if self.forecaster is not None:
                fc = self.forecaster.predict(ser)
                method = "lstm"
            else:
                fc = linear_forecast(ser, self.horizon)
                method = "linear"
            level = self.risk.level_of(d)
            ev = None
            if new_step or self.n == 0:
                ev = self.risk.update(z.name, t, d, list(map(float, fc)), self.step)
            if ev:
                fired.append(ev)
            self._counts.writerow([f"{t:.2f}", z.name, f"{c:.1f}", f"{d:.3f}", LEVEL_NAMES[level]])
            zone_out.append({
                "name": z.name, "count": round(c, 1), "density": round(d, 3), "area_m2": z.area_m2,
                "level": LEVEL_NAMES[level], "history": [round(v, 3) for v in list(self.series[z.name])[-60:]],
                "forecast": [round(float(v), 3) for v in fc], "forecast_peak": round(float(max(fc)), 3),
                "forecast_level": LEVEL_NAMES[self.risk.level_of(float(max(fc)))], "forecast_method": method,
                "alert_active": self.risk.state.get(z.name).active if z.name in self.risk.state else False,
            })

        # Grad-CAM: periodically, and on every alert (explains the zone that triggered it)
        gc_every = int(self.cfg["model"].get("gradcam_every", 10))
        gradcam_img, gradcam_zone = None, None
        if fired or self.n % gc_every == 0:
            target = next((e for e in fired if e["type"] == "alert"), None)
            mask = None
            if target:
                z = next(z for z in self.zones if z.name == target["zone"])
                mask = torch.from_numpy(z.mask(*img.shape[:2]).astype(np.uint8))
                gradcam_zone = z.name
            heat = self.gradcam(x, mask)
            gradcam_img = self._draw(overlay(img, heat), zone_out, title=f"Grad-CAM{': ' + gradcam_zone if gradcam_zone else ''}")

        raw = self._draw(img.copy(), zone_out)
        dens_vis = cv2.resize(dens / (dens.max() + 1e-6), (img.shape[1], img.shape[0]))
        dens_img = self._draw(overlay(img, dens_vis, 0.5), zone_out)

        for ev in fired:
            ev["frame_index"] = self.n
            self._alerts_csv.writerow([f"{t:.2f}", ev["type"], ev["zone"], ev["level"], ev["kind"], ev["density"],
                                       ev["forecast_peak"], ev["message"]])
            self._alerts_f.flush()
            ev["sms"] = "sending" if ev["type"] == "alert" and self.alerts.enabled else "off"
            if ev["type"] == "alert":
                self.alerts.dispatch(ev, on_done=self._sms_done)
            log.warning("%s", ev["message"])
        if self.n % 20 == 0:
            self._counts_f.flush()

        with self.lock:
            self.frames["raw"] = cv2.imencode(".jpg", raw, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
            self.frames["density"] = cv2.imencode(".jpg", dens_img, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
            if gradcam_img is not None:
                self.frames["gradcam"] = cv2.imencode(".jpg", gradcam_img, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()
                self.state["gradcam_info"] = {"t": round(t, 1), "zone": gradcam_zone}
            for ev in fired:
                self.events.appendleft(ev)
            self.state.update({
                "status": "running", "t": round(t, 2), "frame_index": self.n, "zones": zone_out, "classifier": cls,
                "total_count": round(sum(counts), 1), "step_seconds": self.step, "horizon_steps": self.horizon,
                "thresholds": dict(self.cfg["levels"]),
                "models": {"density_trained": self.density_meta.get("trained", False),
                           "density_data": self.density_meta.get("data"), "classifier": self.classifier is not None,
                           "forecaster": self.forecaster is not None, "device": str(self.device)},
            })
        self.n += 1
        return {"zones": zone_out, "events": fired, "classifier": cls}

    def _sms_done(self, ev, ok):
        with self.lock:
            ev["sms"] = "sent" if ok else "failed"

    def _draw(self, img, zones_out, title=None):
        h, w = img.shape[:2]
        for z, zo in zip(self.zones, zones_out):
            lv = LEVEL_NAMES.index(zo["level"])
            col = LEVEL_BGR[lv]
            poly = z.pixel_polygon(h, w)
            cv2.polylines(img, [poly], True, col, 2)
            x0, y0 = poly[:, 0].min() + 6, poly[:, 1].min() + 6
            label = f"{z.name}: {zo['count']:.0f} ppl, {zo['density']:.1f}/m2 {zo['level'].upper()}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            cv2.rectangle(img, (x0 - 3, y0 - 2), (x0 + tw + 3, y0 + th + 6), col, -1)
            cv2.putText(img, label, (x0, y0 + th + 1), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        if title:
            cv2.putText(img, title, (8, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        return img

    # ------------------------------------------------------------------ video loop
    def snapshot(self) -> dict:
        with self.lock:
            s = dict(self.state)
            s["events"] = list(self.events)[:50]
            return s

    def frame(self, kind: str):
        with self.lock:
            return self.frames.get(kind) or self.frames.get("raw")

    def run(self, source=None, max_seconds: float | None = None, realtime: bool = True):
        src = source if source is not None else self.vcfg["source"]
        if isinstance(src, str) and src.isdigit():
            src = int(src)
        is_file = isinstance(src, str) and Path(resolve(src)).exists()
        cap = cv2.VideoCapture(str(resolve(src)) if is_file else src)
        if not cap.isOpened():
            self.state["status"] = f"error: cannot open video source {src}"
            log.error(self.state["status"])
            return
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        every = max(1, int(round(fps / float(self.vcfg.get("process_fps", 2)))))
        start, idx, loops = time.time(), 0, 0
        log.info("Monitoring %s (fps %.1f, analysing every %d frames) on %s", src, fps, every, self.device)
        while not self.stop_event.is_set():
            ok, frame = cap.read()
            if not ok:
                if is_file and self.vcfg.get("loop", True) and max_seconds is None:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    loops += 1
                    continue
                break
            if idx % every == 0:
                t = (idx / fps + loops * cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps) if is_file else time.time() - start
                if max_seconds is not None and t > max_seconds:
                    break
                self.process(frame, t)
                if realtime and is_file:  # play files at normal speed so the dashboard looks live
                    lag = t - (time.time() - start)
                    if lag > 0:
                        time.sleep(lag)
            idx += 1
        cap.release()
        self._counts_f.flush()
        with self.lock:
            self.state["status"] = "stopped"

    def close(self):
        self.stop_event.set()
        for f in (self._counts_f, self._alerts_f):
            try:
                f.close()
            except Exception:
                pass

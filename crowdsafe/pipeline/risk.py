"""Risk engine: turns current and forecast densities into crowd levels and alert events.

Alert rules
- risk level = the higher of the current level and the highest forecast level
- an alert fires when a zone's risk reaches `min_level` (or rises further while already alerting)
- the same zone is not alerted again within `cooldown_seconds` unless the level escalates
- an alert clears after the risk stays below `min_level` for `clear_after_steps` updates
"""
from __future__ import annotations

from dataclasses import dataclass

from ..config import LEVEL_NAMES


@dataclass
class ZoneRisk:
    active: bool = False
    active_level: int = -1
    last_alert: float = -1e18
    below: int = 0


class RiskEngine:
    def __init__(self, levels: dict, min_level: str = "high", cooldown_seconds: float = 300, clear_after_steps: int = 3):
        self.th = [levels["moderate"], levels["high"], levels["critical"]]
        self.min_level = LEVEL_NAMES.index(min_level)
        self.cooldown, self.clear_after = cooldown_seconds, clear_after_steps
        self.state: dict[str, ZoneRisk] = {}

    def level_of(self, density: float) -> int:
        return sum(density >= t for t in self.th)

    def update(self, zone: str, now: float, density: float, forecast: list[float] | None,
               step_seconds: float) -> dict | None:
        st = self.state.setdefault(zone, ZoneRisk())
        cur = self.level_of(density)
        fut, peak, eta = -1, None, None
        if forecast is not None and len(forecast):
            i = max(range(len(forecast)), key=lambda k: forecast[k])
            peak, fut = float(forecast[i]), self.level_of(forecast[i])
            # first step at which the forecast reaches the alert level
            hit = next((k for k, v in enumerate(forecast) if self.level_of(v) >= self.min_level), None)
            eta = None if hit is None else (hit + 1) * step_seconds
        risk = max(cur, fut)
        if risk >= self.min_level:
            st.below = 0
            escalated = st.active and risk > st.active_level
            if (not st.active and now - st.last_alert >= self.cooldown) or escalated:
                st.active, st.active_level, st.last_alert = True, risk, now
                kind = "current" if cur >= fut else "forecast"
                return self._event("alert", zone, now, risk, kind, density, peak, eta)
            if not st.active:  # inside cooldown: keep quiet but track
                st.active, st.active_level = True, risk
            return None
        st.below += 1
        if st.active and st.below >= self.clear_after:
            st.active, st.active_level = False, -1
            return self._event("cleared", zone, now, risk, "current", density, peak, eta)
        return None

    @staticmethod
    def _event(typ, zone, now, level, kind, density, peak, eta):
        name = LEVEL_NAMES[level]
        if typ == "cleared":
            msg = f"CrowdSafe: {zone} back to safe levels ({density:.1f} persons/m2)."
        elif kind == "current":
            msg = f"CrowdSafe ALERT: {zone} is {name.upper()} now, {density:.1f} persons/m2. Act now: control entry."
        else:
            when = f"in about {eta / 60:.0f} min" if eta and eta >= 60 else f"in about {eta:.0f} s" if eta else "soon"
            msg = (f"CrowdSafe WARNING: {zone} forecast to reach {name.upper()} {when} "
                   f"(peak {peak:.1f} persons/m2, now {density:.1f}). Prepare crowd control.")
        return {"type": typ, "zone": zone, "time": now, "level": name, "kind": kind, "density": round(density, 2),
                "forecast_peak": None if peak is None else round(peak, 2), "eta_seconds": eta, "message": msg}

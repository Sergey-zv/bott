"""Learned marker verification with time-aware tracking of a moving UI overlay."""
import math
from dataclasses import dataclass


from marker_model import Marker


@dataclass
class MarkerObservation:
    marker: Marker | None = None
    confirmed: bool = False
    reason: str = "not_visible"
    streak: int = 0


class MarkerTracker:
    def __init__(self, settings=None):
        settings = settings or {}
        self.required = int(settings.get("confirm_frames", 2))
        self.max_gap = float(settings.get("max_gap_seconds", .8))
        self.max_speed = float(settings.get("max_speed_pixels_per_second", 600))
        if not 1 <= self.required <= 5 or not .1 <= self.max_gap <= 1.2 or not 20 <= self.max_speed <= 1000:
            raise ValueError("Invalid marker tracking limits")
        self.reset()

    def reset(self):
        self.last = None
        self.last_seen = None
        self.first_seen = None
        self.streak = 0
        self.velocity = (0.0, 0.0)

    def update(self, candidates, now):
        if not math.isfinite(now):
            raise ValueError("Marker timestamp must be finite")
        if self.last_seen is not None and (now < self.last_seen or now-self.last_seen > self.max_gap):
            self.reset()
        if not candidates:
            self.streak = 0
            self.first_seen = None
            return MarkerObservation()
        ordered = sorted(
            candidates,
            key=lambda marker: (1 if getattr(marker, "kind", "soft") == "locked" else 0, marker.score),
            reverse=True,
        )
        locked_only = [m for m in ordered if getattr(m, "kind", "soft") == "locked"]
        if locked_only:
            ordered = locked_only
        compatible = ordered
        if self.last is not None:
            dt = max(0, now-self.last_seen)
            predicted = (self.last.x+self.velocity[0]*dt, self.last.y+self.velocity[1]*dt)
            gate = min(180, 24+self.max_speed*dt)
            compatible = [marker for marker in ordered if math.dist(marker.center, predicted) <= gate]
        if not compatible:
            self.reset()
            compatible = ordered
        if len(compatible) > 1 and compatible[0].score-compatible[1].score < .08:
            self.streak = 0
            self.first_seen = None
            return MarkerObservation(reason="ambiguous")
        chosen = compatible[0]
        if self.last is not None and now == self.last_seen:
            return MarkerObservation(chosen, False, "duplicate_timestamp", self.streak)
        if self.last is not None:
            dt = now-self.last_seen
            vx, vy = (chosen.x-self.last.x)/dt, (chosen.y-self.last.y)/dt
            speed = math.hypot(vx, vy)
            if speed > self.max_speed:
                self.reset()
            else:
                self.velocity = (vx*.6+self.velocity[0]*.4, vy*.6+self.velocity[1]*.4)
        if not self.streak:
            self.first_seen = now
        self.streak += 1
        self.last, self.last_seen = chosen, now
        confirmed = self.streak >= self.required and (self.required == 1 or now-self.first_seen >= .05)
        return MarkerObservation(chosen, confirmed, "confirmed" if confirmed else "confirming", self.streak)

"""Accidental-trigger filter: a finite state machine between the classifier and the keyboard.

States
  IDLE      no confident command gesture
  ARMING    a command gesture is being held; progress = held time / required time
  COOLDOWN  a command just fired; nothing can fire for ``cooldown_seconds``
  LOCKED    the fired gesture is still shown; it must be released (``require_release``)

A command fires when, inside the last ``hold`` seconds, at least ``hold_ratio``
of frames agree on the same command with probability >= ``min_confidence``.
Start/End (``long_hold_gestures``) need a longer hold, because opening or
closing the slideshow by accident is worse than an extra slide change.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import Enum

from .config import OTHER


class State(str, Enum):
    IDLE = "IDLE"
    ARMING = "ARMING"
    COOLDOWN = "COOLDOWN"
    LOCKED = "LOCKED"


@dataclass
class TriggerConfig:
    min_confidence: float = 0.8
    hold_seconds: float = 0.5
    hold_seconds_long: float = 0.8
    long_hold_gestures: tuple[str, ...] = ("ok", "rock")
    hold_ratio: float = 0.8
    cooldown_seconds: float = 1.0
    require_release: bool = True
    release_seconds: float = 0.25

    @classmethod
    def from_dict(cls, d: dict) -> "TriggerConfig":
        d = dict(d)
        if "long_hold_gestures" in d:
            d["long_hold_gestures"] = tuple(d["long_hold_gestures"])
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass
class TriggerStatus:
    state: State
    candidate: str | None = None
    progress: float = 0.0
    fired: str | None = None


@dataclass
class GestureTrigger:
    cfg: TriggerConfig = field(default_factory=TriggerConfig)
    MAX_GAP = 0.2  # seconds without the gesture that still count as "held"

    def __post_init__(self):
        self._hist: deque[tuple[float, str | None]] = deque()
        self._last_fire_t = -1e9
        self._locked: str | None = None
        self._locked_since_absent: float | None = None

    def reset(self) -> None:
        self.__post_init__()

    def block(self, t: float) -> None:
        """Another input (e.g. a swipe) fired at time ``t``: start the cooldown, forget the hold."""
        self._last_fire_t = t
        self._hist.clear()

    def hold_for(self, gesture: str) -> float:
        return self.cfg.hold_seconds_long if gesture in self.cfg.long_hold_gestures else self.cfg.hold_seconds

    def update(self, label: str | None, confidence: float, t: float) -> TriggerStatus:
        """Feed one frame. ``label`` is the top class (None = no hand). ``t`` in seconds."""
        c = self.cfg
        lab = label if (label is not None and label != OTHER and confidence >= c.min_confidence) else None
        self._hist.append((t, lab))
        horizon = max(c.hold_seconds, c.hold_seconds_long) + 0.5
        while self._hist and self._hist[0][0] < t - horizon:
            self._hist.popleft()

        # release logic: the locked gesture must be absent for release_seconds
        if self._locked is not None:
            if lab == self._locked:
                self._locked_since_absent = None
            else:
                if self._locked_since_absent is None:
                    self._locked_since_absent = t
                if t - self._locked_since_absent >= c.release_seconds:
                    self._locked = None
                    self._locked_since_absent = None

        if t - self._last_fire_t < c.cooldown_seconds:
            return TriggerStatus(State.COOLDOWN, lab)
        if self._locked is not None and lab == self._locked:
            return TriggerStatus(State.LOCKED, lab)
        if lab is None or lab == self._locked:
            return TriggerStatus(State.IDLE)

        hold = self.hold_for(lab)
        valid_from = self._last_fire_t + c.cooldown_seconds  # ignore frames from the cooldown
        hist = [(ts, l) for ts, l in self._hist if ts >= valid_from]
        # agreement ratio over exactly the hold window
        window = [(ts, l) for ts, l in hist if ts >= t - hold]
        agree = sum(1 for _, l in window if l == lab)
        ratio = agree / max(len(window), 1)
        # held time = since the start of the current run of this gesture. Single
        # disagreeing frames (detector glitches) are bridged; a gap longer than
        # MAX_GAP ends the run. Measured on real frame timestamps, so it works at any FPS.
        first = t
        last_seen = t
        for ts, l in reversed(hist):
            if l == lab:
                if last_seen - ts > self.MAX_GAP:
                    break
                first = last_seen = ts
            elif last_seen - ts > self.MAX_GAP:
                break
        held = t - first
        progress = min(held / hold, 1.0) if hold > 0 else 1.0
        if held >= hold * 0.999 and ratio >= c.hold_ratio:
            self._last_fire_t = t
            if c.require_release:
                self._locked = lab
                self._locked_since_absent = None
            self._hist.clear()
            return TriggerStatus(State.COOLDOWN, lab, 1.0, fired=lab)
        return TriggerStatus(State.ARMING, lab, progress)

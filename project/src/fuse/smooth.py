"""Temporal smoothing of the published count (§5.8).

The queue is a slow signal — it changes over tens of seconds — while the raw
per-second count jitters by a person or two as tracks confirm and retire. The
published value is the median of the last five 1 s estimates with a dead band of
one person: the number only moves when the underlying evidence moves by more
than a rounding error.

A dead band is not cosmetic. Without it, an operator watching the number sees it
oscillate 22/23/22/24 and stops believing it; with it, the same data reads 23.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field


@dataclass
class Smoother:
    window: int = 5
    dead_band: float = 1.0
    _values: deque = field(default_factory=lambda: deque(maxlen=5))
    _published: float | None = None

    def __post_init__(self) -> None:
        self._values = deque(maxlen=max(1, int(self.window)))

    def push(self, value: float) -> float:
        self._values.append(float(value))
        ordered = sorted(self._values)
        n = len(ordered)
        median = ordered[n // 2] if n % 2 else 0.5 * (ordered[n // 2 - 1] + ordered[n // 2])
        if self._published is None or abs(median - self._published) >= self.dead_band:
            self._published = median
        return self._published

    @property
    def value(self) -> float | None:
        return self._published

    def reset(self) -> None:
        self._values.clear()
        self._published = None

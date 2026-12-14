"""Shared strategy specification protocol for TapeLock L1/L2 strategies."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Mapping, Tuple

import numpy as np


@dataclass(frozen=True)
class StrategySpec:
    """Immutable specification for an AST-sanitized TapeLock strategy."""

    strategy_id: str
    name: str
    description: str
    source_code: str
    signal_fn: Callable[[Mapping[str, np.ndarray]], np.ndarray]
    params: Dict[str, Any] = field(default_factory=dict)
    tracks: Tuple[str, ...] = ("A", "B")

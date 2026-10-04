"""Origin ranking and the seeded estimation/validation split.

Origins are ranked by outgoing commuters. Many tracts tie, so the ranking is pinned by an order file (the paper's
order, one GEOID per line); without a matching file the fallback is jobs descending, GEOID ascending, and a warning
says that the split differs from the paper's.
"""
from __future__ import annotations

import logging
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger("hldcal")


def read_origin_order(path: str | Path) -> list[int]:
    return [int(line) for line in Path(path).read_text().split() if line.strip()]


def _fallback_warning(reason: str) -> None:
    message = f"{reason}; ranking by jobs descending, GEOID ascending, so the split differs from the paper's"
    logger.warning(message)
    warnings.warn(message, stacklevel=3)


def pinned_order(od: pd.DataFrame, order_file: str | Path) -> list[int] | None:
    """The order file's ranking when it holds exactly the origins of ``od``; else None, with a warning."""
    path = Path(order_file)
    if not path.exists():
        _fallback_warning(f"origin order file {path} not found")
        return None
    pinned = read_origin_order(path)
    if len(pinned) == len(set(pinned)) and set(pinned) == {int(o) for o in od["h"].unique()}:
        logger.info(f"origin order pinned from {path.name}")
        return pinned
    _fallback_warning(f"{path.name} does not hold exactly the origins of this data")
    return None


def rank_origins(od: pd.DataFrame, order_file: str | Path | None = None) -> list[int]:
    """Origins of ``od`` (columns h, jobs) by outgoing commuters, descending, or in the order file's order."""
    pinned = pinned_order(od, order_file) if order_file is not None else None
    if pinned is not None:
        return pinned
    totals = od.groupby("h")["jobs"].sum()
    frame = pd.DataFrame({"h": totals.index.astype("int64"), "jobs": totals.to_numpy()})
    frame = frame.sort_values(["jobs", "h"], ascending=[False, True], kind="mergesort")
    return [int(o) for o in frame["h"]]


def holdout_count(n: int, fraction: float) -> int:
    """max(4, round(n * fraction)) with Python's round-half-to-even."""
    return max(4, int(round(n * fraction)))


def split_origins(ranked: list[int], n: int, holdout_fraction: float, seed: int) -> tuple[list[int], list[int]]:
    """Shuffle the top n + held origins with default_rng(seed); the first n estimate, the next held validate."""
    held = holdout_count(n, holdout_fraction)
    pool = list(ranked[:n + held])
    np.random.default_rng(seed).shuffle(pool)
    order = pool + list(ranked[n + held:])
    return order[:n], order[n:n + held]

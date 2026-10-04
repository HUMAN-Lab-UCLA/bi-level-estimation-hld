"""Extra destination attributes appended to the base design [distance km, log jobs ln A_j] (instance.assemble).

logdist   ln(max(km, 0.25))
match20   sum over the 20 NAICS sectors of (home tract's resident-worker share) x (workplace tract's job share),
          from the LEHD RAC and WAC tables; 0 when either tract is missing
"""
from __future__ import annotations

from typing import Callable, Sequence

import numpy as np
import pandas as pd

from ..data.lodes import SECTORS

TOKENS = ("logdist", "match20")


def destination_attributes(spec: str | Sequence[str] | None, sectors: pd.DataFrame | None = None
                           ) -> Callable[[int, int, float], list[float]] | None:
    """Callback (origin, workplace, km) -> extra attribute values, or None for the base design."""
    tokens = [t.strip() for t in (spec.split(",") if isinstance(spec, str) else (spec or ())) if t.strip()]
    if not tokens:
        return None
    parts = []
    for tok in tokens:
        if tok == "logdist":
            parts.append(lambda i, j, km: [float(np.log(max(km, 0.25)))])
        elif tok == "match20":
            if sectors is None:
                raise ValueError("match20 needs the tract sector table")
            rac = sectors[[f"rac_{c}" for c in SECTORS]].to_numpy(float)
            rtot = np.maximum(sectors["rac_C000"].to_numpy(float), 1.0)
            wac = sectors[[f"wac_{c}" for c in SECTORS]].to_numpy(float)
            wtot = np.maximum(sectors["wac_C000"].to_numpy(float), 1.0)
            idx = {int(t): k for k, t in enumerate(sectors.index)}
            wshare = rac / rtot[:, None]
            qshare = wac / wtot[:, None]
            parts.append(lambda i, j, km, wshare=wshare, qshare=qshare, idx=idx:
                         [float(wshare[idx[i]] @ qshare[idx[j]]) if i in idx and j in idx else 0.0])
        else:
            raise ValueError(f"unknown destination attribute {tok!r} (known: {', '.join(TOKENS)})")

    def callback(i: int, j: int, km: float) -> list[float]:
        out: list[float] = []
        for f in parts:
            out.extend(f(i, j, km))
        return out

    return callback

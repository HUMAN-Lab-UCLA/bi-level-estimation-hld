"""Fletcher-Leyffer filter on (relative constraint violation h, objective L_D)."""
from __future__ import annotations


def violation(L: dict, eps_M: float, eps_f: float) -> float:
    """Relative violation of L_M <= eps_M and L_f <= eps_f."""
    return max(L["L_M"] - eps_M, 0.0) / eps_M + max(L["L_f"] - eps_f, 0.0) / eps_f


class Filter:
    def __init__(self, gamma: float = 1e-4) -> None:
        self.gamma = gamma
        self.entries: list[tuple[float, float]] = []

    def acceptable(self, h: float, f: float, current: tuple[float, float] | None = None) -> bool:
        """A pair is acceptable if it improves h or f by the margin against every entry (and the current point)."""
        pts = self.entries + ([current] if current is not None else [])
        g = self.gamma
        return all(h <= (1 - g) * hj or f <= fj - g * hj for hj, fj in pts)

    def add(self, h: float, f: float) -> None:
        self.entries = [(hj, fj) for hj, fj in self.entries if not (h <= hj and f <= fj)]
        self.entries.append((h, f))

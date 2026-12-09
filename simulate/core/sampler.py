"""Anchor-pool-based group sampling + body-yaw formula."""

from __future__ import annotations

import random
from typing import List, Optional

import numpy as np

from simulate.core.geometry import is_strongly_convex


def sample_groups(
    positions: np.ndarray,
    visibility: Optional[np.ndarray],
    k: int,
    n_groups: int,
    min_dist: float = 0.5,
    max_dist: float = 4.0,
    max_y_spread: float = 0.5,
    uniqueness_delta: float = 0.5,
    seed: int = 0,
    max_attempts: int = 200_000,
) -> List[np.ndarray]:
    """Sample up to *n_groups* distinct k-tuples of anchors."""
    rng = random.Random(seed)
    n = len(positions)
    if n < k:
        return []

    max_angle = 180 - 180 / k
    groups: List[np.ndarray] = []

    def is_unique(cand: np.ndarray) -> bool:
        for g in groups:
            taken = set()
            ok = True
            for c in cand:
                best = None
                best_d = float("inf")
                for j, gp in enumerate(g):
                    if j in taken:
                        continue
                    d = float(np.linalg.norm(c - gp))
                    if d < best_d:
                        best_d = d
                        best = j
                if best is None or best_d > uniqueness_delta:
                    ok = False
                    break
                taken.add(best)
            if ok:
                return False
        return True

    for _ in range(max_attempts):
        if len(groups) >= n_groups:
            break
        idxs = rng.sample(range(n), k)
        cand = positions[idxs]

        y_spread = float(cand[:, 1].max() - cand[:, 1].min())
        if y_spread > max_y_spread:
            continue

        dists = [
            float(np.linalg.norm(cand[i] - cand[j]))
            for i in range(k)
            for j in range(i + 1, k)
        ]
        if min(dists) < min_dist or max(dists) > max_dist:
            continue

        if k >= 3 and not is_strongly_convex(
            [cand[i] for i in range(k)], max_angle=max_angle
        ):
            continue

        if visibility is not None:
            bad = False
            for i in range(k):
                for j in range(i + 1, k):
                    if not (
                        visibility[idxs[i], idxs[j]] and visibility[idxs[j], idxs[i]]
                    ):
                        bad = True
                        break
                if bad:
                    break
            if bad:
                continue

        if not is_unique(cand):
            continue

        groups.append(cand)

    return groups


def compute_body_yaws(
    positions: np.ndarray,
    rng: Optional[random.Random] = None,
) -> List[float]:
    """Return one torso yaw (degrees, [0, 360)) per position."""
    rng = rng or random.Random()
    k = len(positions)
    yaws: List[float] = []
    for i in range(k):
        p_i = positions[i]
        others = [positions[j] for j in range(k) if j != i]
        if len(others) == 0:
            yaws.append(float(rng.uniform(0.0, 360.0)))
            continue
        if len(others) == 1:
            d = others[0] - p_i
            y = np.degrees(np.arctan2(d[0], d[2]))
            y = (y + rng.uniform(-15.0, 15.0)) % 360.0
            yaws.append(float(y))
            continue

        az = np.array(
            [
                np.degrees(np.arctan2(o[0] - p_i[0], o[2] - p_i[2])) % 360.0
                for o in others
            ]
        )
        az.sort()

        gaps = np.array(
            [(az[(m + 1) % len(az)] - az[m]) % 360.0 for m in range(len(az))]
        )
        max_gap_idx = int(np.argmax(gaps))

        l = float(az[(max_gap_idx + 1) % len(az)])

        r = float(az[max_gap_idx])
        span = (r - l) % 360.0

        if span > 180.0:
            l, r = r, l
            span = 360.0 - span
        mean_arc = (l + span / 2.0) % 360.0

        half = 0.5 * min(180.0 - span, span)
        cand = mean_arc + rng.uniform(-half, half)
        yaws.append(cand % 360.0)
    return yaws

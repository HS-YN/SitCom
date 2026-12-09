"""Speaker position randomization methods for HabitatSimulator."""

import random
from pathlib import Path

import numpy as np

try:
    from tqdm import tqdm as _tqdm
except ImportError:
    _tqdm = None

from habitat.utils.visualizations import maps

from simulate.core.geometry import is_strongly_convex
from simulate.core.sampler import compute_body_yaws, sample_groups

_MAX_RANDOMIZE_RETRIES = 200


class RandomizerMixin:
    """Speaker position randomization: raycast-based and legacy navmesh."""

    def _find_speaker_configs(self, P_LEN, max_angle, max_dist):
        """Run stratified trials to find valid speaker position configs.

        Returns a list of configs, each being a list of P_LEN 3-D points.
        """
        self._ensure_depth_sim()

        best_config = None
        best_min_dist = 0
        valid_configs = []
        reject_reasons = {
            "min_dist": 0,
            "max_dist": 0,
            "convexity": 0,
            "visibility": 0,
            "clearance": 0,
        }

        _bounds = self.sim.pathfinder.get_bounds()
        _xmin, _zmin = float(_bounds[0][0]), float(_bounds[0][2])
        _xmax, _zmax = float(_bounds[1][0]), float(_bounds[1][2])
        _GRID = 5
        _cell_w = (_xmax - _xmin) / _GRID or 1.0
        _cell_h = (_zmax - _zmin) / _GRID or 1.0
        _cell_pts: dict = {}
        for _ in range(500):
            pt = self.sim.pathfinder.get_random_navigable_point()
            ci = min(int((float(pt[0]) - _xmin) / _cell_w), _GRID - 1)
            cj = min(int((float(pt[2]) - _zmin) / _cell_h), _GRID - 1)
            _cell_pts.setdefault((ci, cj), []).append(pt)
        _cells = list(_cell_pts.keys())

        _trial_iter = (
            _tqdm(range(2000), desc="[RaytraceRandomize]", unit="trial")
            if _tqdm is not None
            else range(2000)
        )
        for trial in _trial_iter:
            cell_key = _cells[trial % len(_cells)]
            anchor_candidates = _cell_pts[cell_key]
            _init_ok = False
            for _init_try in range(50):
                anchor_pt = random.choice(anchor_candidates)
                s_offset = random.random()
                pt_list = [
                    {
                        "point": np.array(
                            [
                                np.sin(2 * np.pi * (pidx + s_offset) / P_LEN) * 0.2,
                                0,
                                np.cos(2 * np.pi * (pidx + s_offset) / P_LEN) * 0.2,
                            ]
                        )
                        + anchor_pt,
                        "nb": ((pidx - 1) % P_LEN, (pidx + 1) % P_LEN),
                        "converge": False,
                    }
                    for pidx in range(P_LEN)
                ]
                if all(self.sim.pathfinder.is_navigable(pt["point"]) for pt in pt_list):
                    _init_ok = True
                    break
            if not _init_ok:
                continue

            _repulsion_rounds = 0
            while not all(p["converge"] for p in pt_list) and _repulsion_rounds < 50:
                _repulsion_rounds += 1
                for pidx in range(P_LEN):
                    if pt_list[pidx]["converge"]:
                        continue
                    vec_1 = (
                        pt_list[pidx]["point"]
                        - pt_list[pt_list[pidx]["nb"][0]]["point"]
                    )
                    vec_2 = (
                        pt_list[pidx]["point"]
                        - pt_list[pt_list[pidx]["nb"][1]]["point"]
                    )
                    vec_1 = 0.1 * vec_1 / (np.linalg.norm(vec_1) + 1e-8)
                    vec_2 = 0.1 * vec_2 / (np.linalg.norm(vec_2) + 1e-8)
                    new_pt_cand = [
                        pt_list[pidx]["point"] + alpha * vec_1 + (1 - alpha) * vec_2
                        for alpha in np.linspace(0, 1, 10)
                    ]
                    new_pt_cand = [
                        pt
                        for pt in new_pt_cand
                        if self.sim.pathfinder.is_navigable(pt)
                        and all(
                            np.linalg.norm(pt[[0, 2]] - pt_list[j]["point"][[0, 2]])
                            <= max_dist
                            for j in range(P_LEN)
                            if j != pidx
                        )
                        and self._is_points_visible_geodesic_relaxed(
                            [
                                pt if j == pidx else pt_list[j]["point"]
                                for j in range(P_LEN)
                            ]
                        )
                        and is_strongly_convex(
                            [
                                pt if j == pidx else pt_list[j]["point"]
                                for j in range(P_LEN)
                            ],
                            max_angle=max_angle,
                        )
                    ]
                    if len(new_pt_cand) > 0:
                        nb0 = pt_list[pt_list[pidx]["nb"][0]]["point"]
                        nb1 = pt_list[pt_list[pidx]["nb"][1]]["point"]
                        pt_score = [
                            min(np.linalg.norm(pt - nb0), np.linalg.norm(pt - nb1))
                            for pt in new_pt_cand
                        ]
                        pt_list[pidx]["point"] = new_pt_cand[np.argmax(pt_score)]
                    else:
                        pt_list[pidx]["converge"] = True

            pt_list = [
                p["point"] + np.array([0.0, 1.3 + 0.4 * random.random(), 0.0])
                for p in pt_list
            ]

            dist_list = [
                np.linalg.norm(pt_list[s_i] - pt_list[s_j])
                for s_i in range(len(pt_list))
                for s_j in range(len(pt_list))
                if s_i != s_j
            ]
            if len(dist_list) > 0 and min(dist_list) < 0.5:
                reject_reasons["min_dist"] += 1
                continue
            if len(dist_list) > 0 and max(dist_list) > max_dist:
                reject_reasons["max_dist"] += 1
                continue

            if len(pt_list) >= 3 and not is_strongly_convex(
                pt_list, max_angle=max_angle
            ):
                reject_reasons["convexity"] += 1
                continue

            if not self.is_points_visible_raycast(pt_list):
                reject_reasons["visibility"] += 1
                continue

            centroid = np.mean(pt_list, axis=0)
            clearance_ok = True
            for pidx in range(len(pt_list)):
                if self._check_clearance(pt_list[pidx]):
                    continue
                nudged = False
                for step in [0.1, 0.2, 0.3]:
                    direction = centroid - pt_list[pidx]
                    direction[1] = 0
                    direction = direction / (np.linalg.norm(direction) + 1e-8)
                    candidate = pt_list[pidx] + step * direction
                    if self._check_clearance(candidate):
                        pt_list[pidx] = candidate
                        nudged = True
                        break
                if not nudged:
                    clearance_ok = False
                    break
            if not clearance_ok:
                reject_reasons["clearance"] += 1
                continue

            if not self.is_points_visible_raycast(pt_list):
                reject_reasons["visibility"] += 1
                continue

            min_dist = min(dist_list)
            if min_dist > best_min_dist:
                best_min_dist = min_dist
                best_config = pt_list
            valid_configs.append(list(pt_list))

        print(
            f"[RaytraceRandomize] {trial + 1} trials, "
            f"rejections={reject_reasons}, "
            f"best_min_dist={best_min_dist:.2f}",
            flush=True,
        )
        if best_config is None:
            raise RuntimeError(
                f"Failed to randomize with raytracing after "
                f"{trial + 1} trials. Rejections: {reject_reasons}"
            )
        return valid_configs

    def _speaker_cache_path(self):
        """Return the cache file path for the current scene/person count."""
        P_LEN = len(self.person_dict)
        return (
            Path(__file__).resolve().parent.parent
            / "data"
            / "speaker_cache"
            / f"{self.env_name}_{self.scene_id}_{P_LEN}p.npz"
        )

    def _load_speaker_cache(self):
        """Load cached speaker configs, filtering out stale entries."""
        _cache_path = self._speaker_cache_path()
        if not _cache_path.exists():
            return None
        try:
            _data = np.load(str(_cache_path))
            _all = [list(c) for c in _data["configs"]]
            if _all:
                print(
                    f"[SpeakerCache] loaded {len(_all)} configs ({_cache_path.name})",
                    flush=True,
                )
                return _all
        except Exception:
            pass
        return None

    def generate_speaker_cache(self, max_dist=4.0):
        """Run the full 100-trial loop and save results to cache."""
        P_LEN = len(self.person_dict)
        max_angle = 180 - 180 / P_LEN
        valid_configs = self._find_speaker_configs(P_LEN, max_angle, max_dist)
        _cache_path = self._speaker_cache_path()
        _cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(str(_cache_path), configs=np.array(valid_configs))
        print(
            f"[SpeakerCache] saved {len(valid_configs)} configs"
            f" \u2192 {_cache_path.name}",
            flush=True,
        )
        return valid_configs

    def randomize_person_raycast(self, max_dist=4.0):
        """Pick a random valid speaker config and return person_dict."""

        valid_configs = self._load_speaker_cache()
        if valid_configs is None:
            valid_configs = self.generate_speaker_cache(max_dist=max_dist)

        chosen = random.choice(valid_configs)

        pt_list = list(chosen)
        random.shuffle(pt_list)
        person_dict = dict()
        for idx, person_id in enumerate(self.person_dict.keys()):
            s_x, s_y = maps.to_grid(
                pt_list[idx][2], pt_list[idx][0], self.bev_shape, self.sim
            )
            candidates = [j for j in range(len(pt_list)) if j != idx]
            if candidates:
                d_mean = (
                    np.mean([pt_list[j] for j in candidates], axis=0) - pt_list[idx]
                )
                pitch_rad = np.arctan2(d_mean[1], np.linalg.norm(d_mean[[0, 2]]))
                other_angles = [
                    np.arctan2(
                        pt_list[j][0] - pt_list[idx][0],
                        pt_list[j][2] - pt_list[idx][2],
                    )
                    for j in candidates
                ]
                if len(other_angles) == 1:
                    yaw_rad = other_angles[0] + random.uniform(
                        -np.deg2rad(15), np.deg2rad(15)
                    )
                else:
                    sorted_a = sorted(a % (2 * np.pi) for a in other_angles)
                    gaps = [
                        sorted_a[k + 1] - sorted_a[k] for k in range(len(sorted_a) - 1)
                    ]
                    gaps.append(sorted_a[0] + 2 * np.pi - sorted_a[-1])
                    max_gap_idx = int(np.argmax(gaps))
                    arc_start = sorted_a[(max_gap_idx + 1) % len(sorted_a)]
                    angular_span = 2 * np.pi - gaps[max_gap_idx]
                    if angular_span < np.pi / 2:
                        yaw_rad = arc_start + random.uniform(0.0, angular_span)
                    else:
                        arc_center = arc_start + angular_span / 2
                        slack = max(0.0, np.pi / 2 - angular_span / 2)
                        yaw_rad = arc_center + random.uniform(-slack, slack)
                    yaw_rad = (yaw_rad + np.pi) % (2 * np.pi) - np.pi
            else:
                d_mean = np.random.randn(3)
                d_mean[1] = 0
                yaw_rad = np.arctan2(d_mean[0], d_mean[2])
                pitch_rad = 0.0
            person_dict[person_id] = {
                "X": s_x,
                "Y": s_y,
                "height": float(pt_list[idx][1]),
                "pitch": int(np.rad2deg(pitch_rad)),
                "yaw": int(np.rad2deg(yaw_rad) - 180) % 360,
            }
        return person_dict

    def randomize_person_from_anchors(
        self, max_dist=4.0, seed=None, n_groups_buffer=50
    ):
        """Sample one participant config from the scene's anchor pool."""
        from simulate.pipeline.prepass import load_anchor_bundle

        positions, visibility = load_anchor_bundle(self.scene_id)
        P_LEN = len(self.person_dict)
        if len(positions) < P_LEN:
            raise RuntimeError(
                f"anchor pool for {self.scene_id!r} has only "
                f"{len(positions)} positions (< {P_LEN}); run prepass."
            )
        rng = random.Random(seed)
        groups = sample_groups(
            positions,
            visibility,
            k=P_LEN,
            n_groups=n_groups_buffer,
            max_dist=max_dist,
            seed=rng.randint(0, 2**31 - 1),
        )
        if not groups:
            raise RuntimeError(
                f"anchor pool for {self.scene_id!r} yielded no groups "
                f"of size {P_LEN} (check min/max dist or visibility)."
            )
        chosen = list(rng.choice(groups))
        rng.shuffle(chosen)
        chosen = np.asarray(chosen)

        yaws = compute_body_yaws(chosen, rng=rng)
        person_dict = dict()
        for idx, person_id in enumerate(self.person_dict.keys()):
            s_x, s_y = maps.to_grid(
                chosen[idx][2], chosen[idx][0], self.bev_shape, self.sim
            )

            pitch_deg = rng.uniform(-2.0, 2.0)

            stored_yaw = int(yaws[idx] - 180) % 360
            person_dict[person_id] = {
                "X": s_x,
                "Y": s_y,
                "height": float(chosen[idx][1]),
                "pitch": int(pitch_deg),
                "yaw": stored_yaw,
            }
        return person_dict

    def randomize_person(self):
        """Simple navmesh-based speaker randomization (fast fallback)."""
        pt_list = None
        anchor_pt = self.sim.pathfinder.get_random_navigable_point()
        for _attempt in range(_MAX_RANDOMIZE_RETRIES):
            cand_list = [
                self.sim.pathfinder.get_random_navigable_point_near(
                    circle_center=anchor_pt, radius=3
                )
                + np.array([0.0, 1.3 + 0.4 * random.random(), 0.0])
                for _ in range(len(self.person_dict))
            ]
            if not np.isnan(cand_list).any():
                dist_list = [
                    np.linalg.norm(cand_list[s_i] - cand_list[s_j])
                    for s_i in range(len(cand_list))
                    for s_j in range(len(cand_list))
                    if s_i != s_j
                ]
                if len(dist_list) > 0 and min(dist_list) < 0.3:
                    print("[RandomizePerson] Minimum distance failed", flush=True)
                    continue
                if len(cand_list) >= 3 and not is_strongly_convex(cand_list):
                    print("[RandomizePerson] Convexity failed")
                    continue
                if not self.is_points_visible(cand_list):
                    print("[RandomizePerson] Visibility failed")
                    continue
                pt_list = cand_list
                break
            else:
                anchor_pt = self.sim.pathfinder.get_random_navigable_point()

        if pt_list is None:
            raise RuntimeError(
                f"Failed to randomize person after {_MAX_RANDOMIZE_RETRIES} attempts"
            )

        random.shuffle(pt_list)
        person_dict = dict()
        for idx, person_id in enumerate(self.person_dict.keys()):
            s_x, s_y = maps.to_grid(
                pt_list[idx][2], pt_list[idx][0], self.bev_shape, self.sim
            )
            candidates = [j for j in range(len(pt_list)) if j != idx]
            if len(candidates) > 0:
                target_idx = random.choice(candidates)
                d = pt_list[target_idx] - pt_list[idx]
            else:
                d = np.random.randn(3)
                d[1] = 0
            yaw_rad = np.arctan2(d[0], d[2])
            pitch_rad = np.arctan2(d[1], np.linalg.norm(d[[0, 2]]))
            person_dict[person_id] = {
                "X": s_x,
                "Y": s_y,
                "height": float(pt_list[idx][1]),
                "pitch": int(np.rad2deg(pitch_rad)),
                "yaw": int(np.rad2deg(yaw_rad) - 180) % 360,
            }
        return person_dict

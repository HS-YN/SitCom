"""Stage-1 grid pre-pass: per-scene anchor-pool generator."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional

import numpy as np

GRID_STEP_M = 0.5
CLEARANCE_M = 0.30
N_DIRS = 24
LISTENER_HEIGHT_M = 1.6

from simulate.constants import ANCHOR_ROOT


def _scene_gen(scene_id: str):
    """Bootstrap the shared SceneGenerator (RGB sim + pathfinder)."""
    from simulate.constants import SCENE_DATA_ROOT
    from simulate.pipeline.scene import SceneGenerator

    return SceneGenerator(
        scene_id=scene_id, env_name="mp3d", data_root=str(SCENE_DATA_ROOT)
    )


def _depth_sim(scene_id: str):
    """Create a light depth-only sim that matches"""
    import habitat_sim

    be_cfg = habitat_sim.SimulatorConfiguration()
    be_cfg.scene_id = f"data/mp3d/{scene_id}/{scene_id}.glb"
    be_cfg.scene_dataset_config_file = "data/mp3d/mp3d.scene_dataset_config.json"
    be_cfg.load_semantic_mesh = True
    be_cfg.enable_physics = False
    agent_cfg = habitat_sim.AgentConfiguration()
    depth = habitat_sim.CameraSensorSpec()
    depth.uuid = "depth_sensor"
    depth.sensor_type = habitat_sim.SensorType.DEPTH
    depth.resolution = [16, 16]
    depth.position = [0.0, 0.0, 0.0]
    depth.hfov = 10.0
    agent_cfg.sensor_specifications = [depth]
    cfg = habitat_sim.Configuration(be_cfg, [agent_cfg])
    sim = habitat_sim.Simulator(cfg)
    sim.get_sensor_observations()
    template = sim.get_object_template_manager()
    marker_id = template.load_configs("./data/hats/head.object_config.json")[0]
    return sim, marker_id


def _look_at_q(source, target):
    """Quaternion orienting agent from source to face target (y-up)."""
    import quaternion as quat

    d = np.asarray(target) - np.asarray(source)
    d = d / (np.linalg.norm(d) + 1e-8)
    yaw = np.arctan2(-d[0], -d[2])
    horiz = np.sqrt(d[0] ** 2 + d[2] ** 2)
    pitch = np.arctan2(d[1], horiz)
    q_yaw = quat.from_rotation_vector([0, yaw, 0])
    q_pitch = quat.from_rotation_vector([pitch, 0, 0])
    return q_yaw * q_pitch


def _check_pair_visible(depth_sim, marker_id, pos_a, pos_b):
    """Differential depth visibility: render from pos_a toward pos_b,
    with and without a marker placed at pos_b. If marker shortens
    center depth, pos_b is visible from pos_a.
    """
    import magnum as mn

    agent = depth_sim.get_agent(0)
    state = agent.get_state()
    state.position = np.asarray(pos_a, dtype=np.float64)
    state.rotation = _look_at_q(pos_a, pos_b)
    state.sensor_states = {}
    agent.set_state(state, True)

    depth_without = depth_sim.get_sensor_observations()["depth_sensor"]
    cx = depth_without.shape[1] // 2
    cy = depth_without.shape[0] // 2
    d_without = float(depth_without[cy, cx])
    if d_without < 0.15:
        return False

    rom = depth_sim.get_rigid_object_manager()
    marker = rom.add_object_by_template_id(marker_id)
    marker.translation = mn.Vector3(*[float(v) for v in pos_b])
    depth_with = depth_sim.get_sensor_observations()["depth_sensor"]
    d_with = float(depth_with[cy, cx])
    rom.remove_object_by_id(marker.object_id)
    return d_with < d_without - 0.05


def _build_visibility_matrix(
    depth_sim,
    marker_id,
    positions: np.ndarray,
    max_dist: float = 6.0,
    row_range: Optional[tuple] = None,
):
    """Return (M, N) bool where M = number of rows in row_range."""
    n = len(positions)
    if row_range is None:
        rs, re = 0, n
    else:
        rs, re = row_range
    m = re - rs
    vis = np.zeros((m, n), dtype=bool)
    diff = positions[:, None, :] - positions[None, :, :]
    dist = np.linalg.norm(diff, axis=-1)
    candidate = dist <= max_dist
    for ii, i in enumerate(range(rs, re)):
        for j in range(n):
            if i == j:
                vis[ii, j] = True
                continue
            if not candidate[i, j]:
                continue
            vis[ii, j] = _check_pair_visible(
                depth_sim, marker_id, positions[i], positions[j]
            )
    return vis


def _probe_clearance_via_sim(
    depth_sim, position: np.ndarray, n_dirs: int = N_DIRS
) -> float:
    import quaternion as quat

    agent = depth_sim.get_agent(0)
    best = float("inf")
    pos = np.asarray(position, dtype=np.float64)
    for i in range(n_dirs):
        theta = 2 * np.pi * i / n_dirs
        q = quat.from_rotation_vector([0, np.pi + theta, 0])
        state = agent.get_state()
        state.position = pos
        state.rotation = q
        state.sensor_states = {}
        agent.set_state(state, True)
        obs = depth_sim.get_sensor_observations()
        d = float(np.asarray(obs["depth_sensor"]).min())
        if 0 < d < best:
            best = d
    return best


def sweep(
    scene_id: str,
    grid_step: float = GRID_STEP_M,
    clearance_threshold: float = CLEARANCE_M,
    height: float = LISTENER_HEIGHT_M,
    output_root: Path = ANCHOR_ROOT,
) -> dict:
    """Run the sweep for one scene; write anchors.npz + metadata.json.

    Returns the metadata dict (also persisted alongside the npz).
    """
    import time

    t0 = time.time()
    gen = _scene_gen(scene_id)
    depth_sim, marker_id = _depth_sim(scene_id)
    pathfinder = gen.sim.pathfinder

    b = pathfinder.get_bounds()
    xmin, xmax = float(b[0][0]), float(b[1][0])
    zmin, zmax = float(b[0][2]), float(b[1][2])

    xs = np.arange(xmin, xmax + 1e-6, grid_step)
    zs = np.arange(zmin, zmax + 1e-6, grid_step)

    positions, clearances = [], []
    n_considered = 0
    for x in xs:
        for z in zs:
            query = np.array([x, 0.0, z], dtype=np.float32)
            snap = pathfinder.snap_point(query)
            if np.isnan(snap).any():
                continue

            xy = np.linalg.norm([snap[0] - x, snap[2] - z])
            if xy > grid_step * 0.6:
                continue
            ear_pos = np.array(
                [float(snap[0]), float(snap[1]) + height, float(snap[2])],
                dtype=np.float64,
            )
            n_considered += 1
            cl = _probe_clearance_via_sim(depth_sim, ear_pos)
            if cl >= clearance_threshold:
                positions.append(ear_pos)
                clearances.append(cl)

    t_clear = time.time() - t0
    print(
        f"[{scene_id}] clearance sweep: n_valid={len(positions)}/"
        f"{n_considered} ({t_clear:.1f}s)",
        flush=True,
    )

    positions_arr = (
        np.asarray(positions, dtype=np.float64) if positions else np.empty((0, 3))
    )
    clear_arr = (
        np.asarray(clearances, dtype=np.float64) if clearances else np.empty((0,))
    )

    t1 = time.time()
    if len(positions_arr) > 0:
        vis_matrix = _build_visibility_matrix(depth_sim, marker_id, positions_arr)
    else:
        vis_matrix = np.empty((0, 0), dtype=bool)
    t_vis = time.time() - t1
    mutual = vis_matrix & vis_matrix.T
    n_mutual_pairs = int((mutual.sum() - len(positions_arr)) // 2)
    print(
        f"[{scene_id}] visibility: {n_mutual_pairs} mutually-visible "
        f"pairs over {len(positions_arr)} anchors ({t_vis:.1f}s)",
        flush=True,
    )

    for s in (depth_sim, gen.sim):
        try:
            s.close()
        except Exception:
            pass

    out_dir = output_root / scene_id
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_dir / "anchors.npz",
        positions=positions_arr,
        clearances=clear_arr,
        visibility=vis_matrix,
    )

    meta = {
        "scene_id": scene_id,
        "grid_step_m": grid_step,
        "clearance_threshold_m": clearance_threshold,
        "n_dirs": N_DIRS,
        "height_m": height,
        "n_total_considered": int(n_considered),
        "n_valid": int(len(positions)),
        "n_mutual_visible_pairs": n_mutual_pairs,
        "bounds": {"xmin": xmin, "xmax": xmax, "zmin": zmin, "zmax": zmax},
        "t_clearance_s": round(t_clear, 1),
        "t_visibility_s": round(t_vis, 1),
    }
    with open(out_dir / "metadata.json", "w") as f:
        json.dump(meta, f, indent=2)
    return meta


def load_anchor_bundle(scene_id: str, root: Path = ANCHOR_ROOT):
    """Load positions + mutual-visibility matrix."""
    p = root / scene_id / "anchors.npz"
    if not p.exists():
        raise FileNotFoundError(
            f"anchor pool missing for {scene_id!r}: {p}. "
            f"Run simulate.pipeline.prepass.sweep({scene_id!r}) first."
        )
    d = np.load(p)
    pos = d["positions"]
    if "visibility" in d.files:
        raw = d["visibility"]
        mutual = raw & raw.T
    else:
        mutual = np.ones((len(pos), len(pos)), dtype=bool)
    return pos, mutual


def main():
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("scenes", nargs="+", help="Matterport3D scene IDs to sweep")
    p.add_argument("--grid-step", type=float, default=GRID_STEP_M)
    p.add_argument("--clearance", type=float, default=CLEARANCE_M)
    args = p.parse_args()

    for s in args.scenes:
        try:
            meta = sweep(
                s, grid_step=args.grid_step, clearance_threshold=args.clearance
            )
            print(
                f"[{s}] valid={meta['n_valid']}/{meta['n_total_considered']}",
                flush=True,
            )
        except Exception as e:
            print(f"[{s}] FAILED: {e}", flush=True)


if __name__ == "__main__":
    _sim_dir = str(Path(__file__).resolve().parents[1])
    if os.path.abspath(os.getcwd()) != os.path.abspath(_sim_dir):
        print(f"[prepass] chdir -> {_sim_dir}")
        os.chdir(_sim_dir)
    main()

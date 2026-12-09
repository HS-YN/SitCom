"""Bake-based IR extraction pipeline."""

import argparse
import json
import os
import random
import tempfile
from dataclasses import dataclass
from itertools import permutations
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import quaternion as quat

from simulate.constants import (
    IR_MAX_SAMPLES,
    IR_ROOT,
    MOUTH_OFFSET,
    NOISE_IDS,
    NOISE_ROOT,
    NUM_NOISES,
    NUM_RENDERS,
    SAMPLE_RATE,
    SCENE_DATA_ROOT,
)

MATERIAL_CONFIG = str(SCENE_DATA_ROOT / "mp3d_hats" / "mp3d_material_config.json")
INIT_METHODS = ("random", "raycast", "anchors")


TRAJECTORY_FRAMES = 5


NOISE_MIN_DIST = 0.5


@dataclass
class AddressFrame:
    """One concrete head-orientation for a speaker in a bake."""

    address_id: str
    frame_idx: int
    n_frames: int
    head_q: np.quaternion


@dataclass
class LookatFrame:
    """One concrete head-orientation for the listener."""

    lookat_id: str
    frame_idx: int
    n_frames: int
    agent_q: np.quaternion


@dataclass
class BakeSpec:
    """One mesh bake: address assignment for every non-listener speaker."""

    bake_idx: int
    assignments: Dict[str, AddressFrame]


def _head_rotation(source_pos, target_pos):
    """Quaternion to orient a head at *source_pos* toward *target_pos*."""
    d = target_pos - source_pos
    yaw = np.arctan2(d[0], d[2]) + np.pi
    pitch = np.arctan2(d[1], np.linalg.norm(d[[0, 2]]))
    q_yaw = quat.from_rotation_vector([0, yaw, 0])
    q_pitch = quat.from_rotation_vector([pitch, 0, 0])
    return q_yaw * q_pitch


def _slerp_frames(q_start, q_end, n=TRAJECTORY_FRAMES):
    """Return *n* quaternions: slerp(q_start, q_end, t) for t in linspace(0,1,n)."""
    return [quat.slerp(q_start, q_end, 0.0, 1.0, t) for t in np.linspace(0, 1, n)]


SOURCE_FORWARD_OFFSET = np.array([0.11, 0.00, 0.0])


def _source_position(translation, head_q):
    """Compute the 'optimized forward' source position."""
    mouth_rot = head_q * quat.from_rotation_vector([0, np.pi / 2, 0])
    mouth_pos = translation + quat.rotate_vectors(
        mouth_rot,
        np.array(MOUTH_OFFSET),
    )
    return mouth_pos + quat.rotate_vectors(mouth_rot, SOURCE_FORWARD_OFFSET)


def expand_address_frames(person_ids, speaker_id, positions, enable_trajectories=False):
    """Build the ordered list of :class:`AddressFrame` for *speaker_id*."""
    others = sorted(p for p in person_ids if p != speaker_id)
    frames: List[AddressFrame] = []

    for target_id in others:
        q = _head_rotation(positions[speaker_id], positions[target_id])
        frames.append(AddressFrame(target_id, 0, 1, q))

    if enable_trajectories:
        for a, b in permutations(others, 2):
            q_start = _head_rotation(positions[speaker_id], positions[a])
            q_end = _head_rotation(positions[speaker_id], positions[b])
            for fi, q in enumerate(_slerp_frames(q_start, q_end)):
                frames.append(AddressFrame(f"{a}{b}", fi, TRAJECTORY_FRAMES, q))

    return frames


def expand_lookat_frames(person_ids, listener_id, positions, enable_trajectories=False):
    """Build the ordered list of :class:`LookatFrame` for *listener_id*."""
    others = sorted(p for p in person_ids if p != listener_id)
    frames: List[LookatFrame] = []

    for target_id in others:
        q = _head_rotation(positions[listener_id], positions[target_id])
        frames.append(LookatFrame(target_id, 0, 1, q))

    if enable_trajectories:
        for a, b in permutations(others, 2):
            q_start = _head_rotation(positions[listener_id], positions[a])
            q_end = _head_rotation(positions[listener_id], positions[b])
            for fi, q in enumerate(_slerp_frames(q_start, q_end)):
                frames.append(LookatFrame(f"{a}{b}", fi, TRAJECTORY_FRAMES, q))

    return frames


def schedule_bakes(person_ids, listener_id, positions, enable_trajectories=False):
    """Round-robin address assignment."""
    non_listener = sorted(p for p in person_ids if p != listener_id)
    per_speaker: Dict[str, List[AddressFrame]] = {
        sid: expand_address_frames(person_ids, sid, positions, enable_trajectories)
        for sid in non_listener
    }
    K = max(len(v) for v in per_speaker.values())

    bakes: List[BakeSpec] = []
    for k in range(K):
        assignments = {}
        for sid in non_listener:
            addr_list = per_speaker[sid]
            assignments[sid] = addr_list[k % len(addr_list)]
        bakes.append(BakeSpec(bake_idx=k, assignments=assignments))

    return bakes, per_speaker


def save_ir_compressed(ir_array, filepath):
    """Save IR: truncate to ``IR_MAX_SAMPLES``, float16, npz compressed."""
    if ir_array.shape[-1] > IR_MAX_SAMPLES:
        ir_array = ir_array[..., :IR_MAX_SAMPLES]
    np.savez_compressed(filepath, ir=ir_array.astype(np.float16))


BLEND_F_LO = 100.0
BLEND_F_HI = 4000.0


def _blend_binaural(ir_omni, ir_dir, f_lo=BLEND_F_LO, f_hi=BLEND_F_HI, sr=SAMPLE_RATE):
    """Blend an omni and directional binaural IR in the frequency domain."""
    T = max(ir_omni.shape[-1], ir_dir.shape[-1])
    ir_o = np.zeros((ir_omni.shape[0], T), dtype=np.float32)
    ir_d = np.zeros((ir_dir.shape[0], T), dtype=np.float32)
    ir_o[..., : ir_omni.shape[-1]] = ir_omni
    ir_d[..., : ir_dir.shape[-1]] = ir_dir

    n_fft = max(sr, T)
    freqs = np.fft.rfftfreq(n_fft, 1 / sr)

    S_o = np.fft.rfft(ir_o, n=n_fft, axis=-1)
    S_d = np.fft.rfft(ir_d, n=n_fft, axis=-1)

    x = np.clip((freqs - f_lo) / (f_hi - f_lo), 0.0, 1.0)
    w_omni = np.cos(np.pi / 2.0 * x) ** 2

    f_mid = 0.5 * (f_lo + f_hi)
    band = (freqs >= f_mid * 2 ** (-1 / 6)) & (freqs <= f_mid * 2 ** (1 / 6))
    if band.any():
        e_o = np.sqrt(np.mean(np.abs(S_o[..., band]) ** 2))
        e_d = np.sqrt(np.mean(np.abs(S_d[..., band]) ** 2))
        if e_o > 1e-30:
            S_o = S_o * (e_d / e_o)

    S_b = w_omni * S_o + (1.0 - w_omni) * S_d
    ir_b = np.fft.irfft(S_b, n=n_fft, axis=-1).astype(ir_dir.dtype)
    return ir_b[..., :T]


def _create_audio_sim(
    scene_glb, scene_navmesh, scene_dataset_config, ir_mode="efficient"
):
    """Create a minimal habitat-sim with one binaural audio sensor."""
    import habitat_sim

    be_cfg = habitat_sim.SimulatorConfiguration()
    be_cfg.scene_id = os.path.relpath(scene_glb)
    be_cfg.scene_dataset_config_file = os.path.relpath(scene_dataset_config)
    be_cfg.load_semantic_mesh = True
    be_cfg.enable_physics = True

    agent_cfg = habitat_sim.AgentConfiguration()

    rgb = habitat_sim.CameraSensorSpec()
    rgb.uuid = "rgb_sensor"
    rgb.sensor_type = habitat_sim.SensorType.COLOR
    rgb.resolution = [16, 16]
    rgb.position = [0.0, 0.0, 0.0]
    agent_cfg.sensor_specifications = [rgb]

    cfg = habitat_sim.Configuration(be_cfg, [agent_cfg])
    sim = habitat_sim.Simulator(cfg)
    sim.pathfinder.load_nav_mesh(scene_navmesh)

    from simulate.core.simulator import HabitatSimulator as _HS

    ir_settings = _HS.IR_MODE_SETTINGS.get(ir_mode, _HS.IR_MODE_SETTINGS["efficient"])

    audio = habitat_sim.AudioSensorSpec()
    audio.uuid = "audio_sensor"
    audio.enableMaterials = True
    audio.channelLayout.type = (
        habitat_sim.sensor.RLRAudioPropagationChannelLayoutType.Binaural
    )
    audio.position = [0.0, 0.0, 0.0]
    audio.acousticsConfig.sampleRate = SAMPLE_RATE
    audio.acousticsConfig.direct = True
    audio.acousticsConfig.indirect = True
    audio.acousticsConfig.indirectSHOrder = 1
    audio.acousticsConfig.threadCount = 40
    audio.acousticsConfig.unitScale = 1.0
    audio.acousticsConfig.indirectRayCount = ir_settings["indirectRayCount"]
    audio.acousticsConfig.indirectRayDepth = ir_settings["indirectRayDepth"]

    sim.add_sensor(audio)
    sim.get_agent(0)._sensors["audio_sensor"].setAudioMaterialsJSON(MATERIAL_CONFIG)
    sim.get_sensor_observations()
    return sim


def _extract_one_ir(sim, receiver_pos, agent_rotation, source_pos):
    """Set state, render, return binaural IR ``(2, T)``."""
    sensor = sim.get_agent(0)._sensors["audio_sensor"]
    sensor.setAudioSourceTransform(source_pos)
    agent = sim.get_agent(0)
    state = agent.get_state()
    state.position = np.asarray(receiver_pos, dtype=np.float64)
    state.rotation = agent_rotation
    state.sensor_states = {}
    agent.set_state(state, True)
    obs = sim.get_sensor_observations()
    return np.array(obs["audio_sensor"])


JITTER_CASCADE: List[Tuple[int, int]] = [
    (0, 0),
    (+5, 0),
    (-5, 0),
    (+5, +2),
    (+5, -2),
    (-5, +2),
    (-5, -2),
    (+10, 0),
    (-10, 0),
]
JITTER_FLOOR_DB = -3.0


def _apply_jitter_to_q(base_q, yaw_deg: float, pitch_deg: float):
    q_jyaw = quat.from_rotation_vector([0, np.deg2rad(yaw_deg), 0])
    q_jpitch = quat.from_rotation_vector([np.deg2rad(pitch_deg), 0, 0])
    return base_q * q_jyaw * q_jpitch


def _extract_speech_ir_with_jitter(
    sim,
    sim_omni,
    receiver_pos,
    base_q,
    base_src,
    source_tracks_head: bool = False,
    listener_pos: Optional[np.ndarray] = None,
    floor_db: float = JITTER_FLOOR_DB,
    cascade=JITTER_CASCADE,
):
    """Wrap _extract_blend_ir with a jitter cascade."""
    attempts = []
    best_ir = None
    best_db = -np.inf
    for jy, jp in cascade:
        q_new = _apply_jitter_to_q(base_q, jy, jp)
        src = base_src
        if source_tracks_head and listener_pos is not None:
            src = _source_position(np.asarray(listener_pos), q_new)
        ir = _extract_blend_ir(sim, sim_omni, receiver_pos, q_new, src)
        g = np.sqrt(np.sum(ir**2, axis=-1))
        gain_db = float(20 * np.log10(min(g[0], g[1]) + 1e-12))
        attempts.append(
            {"yaw": int(jy), "pitch": int(jp), "gain_db": round(gain_db, 3)}
        )
        if gain_db > best_db:
            best_db = gain_db
            best_ir = ir
        if gain_db >= floor_db:
            return ir, {
                "attempts": attempts,
                "accepted": {"yaw": int(jy), "pitch": int(jp)},
                "accepted_gain_db": round(gain_db, 3),
            }

    best_attempt = max(attempts, key=lambda a: a["gain_db"])
    return best_ir, {
        "attempts": attempts,
        "accepted": best_attempt,
        "accepted_gain_db": round(best_db, 3),
        "residual": True,
    }


def _extract_blend_ir(sim_dir, sim_omni, receiver_pos, agent_rotation, source_pos):
    """Render IR on both sims, return their cos² blend."""
    ir_dir = _extract_one_ir(sim_dir, receiver_pos, agent_rotation, source_pos)
    ir_omni = _extract_one_ir(sim_omni, receiver_pos, agent_rotation, source_pos)
    return _blend_binaural(ir_omni, ir_dir)


def place_noise_loudspeakers(
    pathfinder,
    listener_pos,
    noise_dist,
    participant_positions,
    noise_cnt=NUM_NOISES,
    dist_mult=1.0,
    min_dist=None,
):
    """Place noise loudspeakers on a ring around the listener."""
    positions = []
    angle_offset = np.random.rand() * 2 * np.pi / noise_cnt
    all_participant_pos = list(participant_positions.values())
    floor_min = NOISE_MIN_DIST if min_dist is None else float(min_dist)
    ring_center_scale = 2.0 * float(dist_mult)
    ring_jitter = float(dist_mult) * noise_dist

    for nidx in range(noise_cnt):
        pos_offset = np.array(
            [
                np.cos(angle_offset + 2 * np.pi / noise_cnt * nidx),
                0,
                np.sin(angle_offset + 2 * np.pi / noise_cnt * nidx),
            ]
        )
        center = listener_pos + ring_center_scale * noise_dist * pos_offset
        n_pos = pathfinder.get_random_navigable_point_near(
            circle_center=center,
            radius=ring_jitter,
        ) + np.array([0, 0.5 + np.random.rand(), 0])

        if np.isnan(n_pos).any():
            continue

        too_close = any(
            np.linalg.norm(n_pos - pp) < floor_min for pp in all_participant_pos
        )
        if too_close:
            continue
        positions.append(n_pos)

    if len(positions) < noise_cnt:
        print(
            f"  [Noise] Placed {len(positions)}/{noise_cnt} loudspeakers "
            f"(some positions rejected)"
        )
    return positions


def _get_noise_audio_paths(noise_ids=None):
    if noise_ids is None:
        noise_ids = NOISE_IDS
    meta_path = NOISE_ROOT / "meta.json"
    if not meta_path.exists():
        return {}, "none"
    with open(meta_path) as f:
        noise_meta = json.load(f)
    categories = [k for k in noise_meta if k != "none"]
    if not categories:
        return {}, "none"
    selected = random.choice(categories)
    audio_list = [src for src in noise_meta[selected] if (NOISE_ROOT / src).exists()]
    paths = {}
    for nid in noise_ids:
        paths[nid] = random.choice(audio_list) if audio_list else None
    return paths, selected


def _extract_bake(
    sim,
    bake: BakeSpec,
    listener_id: str,
    listener_pos: np.ndarray,
    lookat_frames: List[LookatFrame],
    positions: Dict[str, np.ndarray],
    noise_positions: List[np.ndarray],
    ir_dir: Path,
    is_first_bake: bool,
    renders_out: dict,
    sim_omni,
    jitter_log: Optional[dict] = None,
    noise_ids: Optional[List[str]] = None,
):
    """Extract all IRs reachable from a single bake."""
    non_listener = sorted(bake.assignments.keys())

    for lf in lookat_frames:
        for sid in non_listener:
            af = bake.assignments[sid]
            render_key = f"{listener_id}_{lf.lookat_id}_{sid}_{af.address_id}"

            if af.n_frames > 1 and lf.n_frames > 1 and lf.frame_idx != af.frame_idx:
                continue

            if af.n_frames == 1 and lf.n_frames == 1:
                file_name = f"{render_key}.npz"
            elif af.n_frames == 1 and lf.n_frames > 1:
                file_name = f"{render_key}_{lf.frame_idx}.npz"
            elif af.n_frames > 1 and lf.n_frames == 1:
                file_name = f"{render_key}_{af.frame_idx}.npz"
            else:
                file_name = f"{render_key}_{af.frame_idx}.npz"

            src = _source_position(positions[sid], af.head_q)

            ir, jmeta = _extract_speech_ir_with_jitter(
                sim,
                sim_omni,
                listener_pos,
                lf.agent_q,
                src,
                source_tracks_head=False,
            )
            save_ir_compressed(ir, ir_dir / file_name)
            if jitter_log is not None:
                jitter_log[file_name] = jmeta

            renders_out.setdefault(
                render_key,
                {
                    "lookat_id": lf.lookat_id,
                    "speaker_id": sid,
                    "address_id": af.address_id,
                    "ir_path": [],
                },
            )
            renders_out[render_key]["ir_path"].append(file_name)

        if is_first_bake:
            self_key = f"{listener_id}_{lf.lookat_id}_{listener_id}_"

            src = _source_position(listener_pos, lf.agent_q)

            ir, jmeta = _extract_speech_ir_with_jitter(
                sim,
                sim_omni,
                listener_pos,
                lf.agent_q,
                src,
                source_tracks_head=True,
                listener_pos=listener_pos,
            )

            if lf.n_frames == 1:
                file_name = f"{self_key}.npz"
            else:
                file_name = f"{self_key}_{lf.frame_idx}.npz"

            save_ir_compressed(ir, ir_dir / file_name)
            if jitter_log is not None:
                jitter_log[file_name] = jmeta
            renders_out.setdefault(
                self_key,
                {
                    "lookat_id": lf.lookat_id,
                    "speaker_id": listener_id,
                    "address_id": "",
                    "ir_path": [],
                },
            )
            renders_out[self_key]["ir_path"].append(file_name)

        if is_first_bake:
            local_noise_ids = noise_ids if noise_ids is not None else NOISE_IDS
            for n_idx, n_pos in enumerate(noise_positions):
                noise_id = local_noise_ids[n_idx]
                noise_key = f"{listener_id}_{lf.lookat_id}_{noise_id}_"
                ir = _extract_one_ir(sim, listener_pos, lf.agent_q, n_pos)

                if lf.n_frames == 1:
                    file_name = f"{noise_key}.npz"
                else:
                    file_name = f"{noise_key}_{lf.frame_idx}.npz"

                save_ir_compressed(ir, ir_dir / file_name)
                renders_out.setdefault(
                    noise_key,
                    {
                        "lookat_id": lf.lookat_id,
                        "speaker_id": noise_id,
                        "address_id": "",
                        "ir_path": [],
                    },
                )
                renders_out[noise_key]["ir_path"].append(file_name)


def _validate_coverage(
    renders, person_ids, listener_id, noise_ids, lookat_frames, per_speaker_frames
):
    """Verify every expected IR was extracted — no holes, no duplicates."""
    expected_keys = set()
    non_listener = sorted(p for p in person_ids if p != listener_id)

    for sid in non_listener:
        for af in per_speaker_frames[sid]:
            for lf in lookat_frames:
                rk = f"{listener_id}_{lf.lookat_id}_{sid}_{af.address_id}"
                expected_keys.add(rk)

    for lf in lookat_frames:
        expected_keys.add(f"{listener_id}_{lf.lookat_id}_{listener_id}_")

    for nid in noise_ids:
        for lf in lookat_frames:
            expected_keys.add(f"{listener_id}_{lf.lookat_id}_{nid}_")

    actual_keys = set(renders.keys())
    missing = expected_keys - actual_keys
    extra = actual_keys - expected_keys
    if missing:
        print(f"  WARNING: {len(missing)} missing render keys!")
        for k in sorted(missing)[:10]:
            print(f"    MISSING: {k}")
    if extra:
        print(f"  WARNING: {len(extra)} unexpected render keys!")
        for k in sorted(extra)[:10]:
            print(f"    EXTRA: {k}")
    if not missing and not extra:
        print(f"  Validation OK: {len(actual_keys)} render keys, no holes or extras.")


def extract_scene(
    scene_id: str,
    env_name: str = "mp3d",
    n_speakers: int = 4,
    init_method: str = "raycast",
    max_dist: float = 4.0,
    ir_mode: str = "efficient",
    enable_trajectories: bool = False,
    n_renders: int = NUM_RENDERS,
    seed: Optional[int] = None,
    output_subdir: str = "",
    num_noises: int = NUM_NOISES,
    noise_dist_mult: float = 1.0,
    noise_min_dist: Optional[float] = None,
):
    """Extract a full set of bake-based IRs for a scene."""
    if init_method not in INIT_METHODS:
        raise ValueError(f"Unknown init_method {init_method!r}; choose from {INIT_METHODS}")

    from tqdm import tqdm

    from simulate.core.simulator import HabitatSimulator
    from simulate.pipeline.scene import SceneGenerator

    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    person_ids = [chr(ord("A") + i) for i in range(n_speakers)]

    noise_ids_local = [f"N{i}" for i in range(num_noises)]

    scene_dir = (
        IR_ROOT / scene_id / output_subdir if output_subdir else IR_ROOT / scene_id
    )
    scene_dir.mkdir(parents=True, exist_ok=True)

    data_root = os.path.abspath("data")
    dataset_config = os.path.abspath(
        os.path.join(data_root, env_name, f"{env_name}.scene_dataset_config.json")
    )

    print(
        f"[{scene_id}] {n_speakers} speakers ({','.join(person_ids)}), "
        f"{n_renders} render(s), init={init_method}, "
        f"ir_mode={ir_mode}, traj={enable_trajectories}"
    )
    init_sim = HabitatSimulator(env_name=env_name, scene_id=scene_id)
    for pid in person_ids:
        init_sim.person_dict[pid] = None

    global_bar = tqdm(total=0, desc=f"[{scene_id}] global", unit="bake", position=0)

    for render_idx in range(n_renders):
        render_dir = scene_dir / f"{render_idx:03d}"
        render_dir.mkdir(parents=True, exist_ok=True)
        ir_dir = render_dir / "ir"
        ir_dir.mkdir(parents=True, exist_ok=True)

        if init_method == "anchors":
            subseed = (
                random.randint(0, 2**31 - 1) if seed is None else seed + render_idx
            )
            person_dict = init_sim.randomize_person_from_anchors(
                max_dist=max_dist,
                seed=subseed,
            )
        elif init_method == "raycast":
            person_dict = init_sim.randomize_person_raycast(max_dist=max_dist)
        else:
            person_dict = init_sim.randomize_person()

        for pid, data in person_dict.items():
            init_sim.set_person(
                pid,
                data["X"],
                data["Y"],
                data["height"],
                data["pitch"],
                data["yaw"],
            )

        positions = {
            pid: np.array(init_sim.person_dict[pid].translation) for pid in person_ids
        }

        all_pos = list(positions.values())
        noise_dist = max(
            np.linalg.norm(all_pos[i] - all_pos[j])
            for i in range(len(all_pos))
            for j in range(i + 1, len(all_pos))
        )

        noise_audio_paths, noise_category = _get_noise_audio_paths(
            noise_ids=noise_ids_local,
        )

        participant_list = [
            {
                "participant_id": pid,
                "position": {
                    "X": person_dict[pid]["X"],
                    "Y": person_dict[pid]["Y"],
                    "height": person_dict[pid]["height"],
                },
                "rotation": {
                    "pitch": person_dict[pid]["pitch"],
                    "yaw": person_dict[pid]["yaw"],
                },
            }
            for pid in person_ids
        ]

        gen = SceneGenerator(
            scene_id=scene_id,
            env_name=env_name,
            data_root=data_root,
        )

        bare_glb = os.path.abspath(
            os.path.join(data_root, env_name, scene_id, f"{scene_id}.glb")
        )
        bare_navmesh = os.path.abspath(
            os.path.join(data_root, env_name, scene_id, f"{scene_id}.navmesh")
        )
        sim_omni = _create_audio_sim(
            bare_glb,
            bare_navmesh,
            dataset_config,
            ir_mode=ir_mode,
        )

        listener_bake_counts = {}
        for lid in person_ids:
            _, psf = schedule_bakes(person_ids, lid, positions, enable_trajectories)
            K = max(len(v) for v in psf.values())
            listener_bake_counts[lid] = K
        render_total_bakes = sum(listener_bake_counts.values())
        global_bar.total += render_total_bakes
        global_bar.refresh()

        for listener_id in person_ids:
            listener_pos = positions[listener_id]

            noise_positions = place_noise_loudspeakers(
                gen.sim.pathfinder,
                listener_pos,
                noise_dist,
                positions,
                noise_cnt=num_noises,
                dist_mult=noise_dist_mult,
                min_dist=noise_min_dist,
            )

            lookat_frames = expand_lookat_frames(
                person_ids,
                listener_id,
                positions,
                enable_trajectories,
            )

            bakes, per_speaker_frames = schedule_bakes(
                person_ids,
                listener_id,
                positions,
                enable_trajectories,
            )

            global_bar.set_postfix_str(
                f"r{render_idx:03d} L={listener_id} "
                f"({len(bakes)} bakes, "
                f"{len(lookat_frames)} lookats)"
            )

            noise_list = [
                {
                    "noise_id": noise_ids_local[idx],
                    "noise_path": noise_audio_paths.get(noise_ids_local[idx]),
                    "position": {
                        "x": float(pos[0]),
                        "y": float(pos[1]),
                        "z": float(pos[2]),
                    },
                }
                for idx, pos in enumerate(noise_positions)
            ]

            renders: dict = {}
            jitter_log: dict = {}

            for bake in bakes:
                speakers_dict = {}
                for pid in person_ids:
                    yaw = person_dict[pid]["yaw"]
                    info = {"position": positions[pid].tolist(), "yaw": yaw}
                    speakers_dict[pid] = info

                gen.place_speakers(speakers_dict)

                for sid, af in bake.assignments.items():
                    gen.speakers[sid].set_head_with_quaternion(af.head_q)

                with tempfile.TemporaryDirectory(
                    prefix=f"bake_{bake.bake_idx:03d}_"
                ) as tmp_dir:
                    save_dir = gen.save(
                        output_dir=tmp_dir,
                        unique_id=f"b{bake.bake_idx:03d}",
                        headless={listener_id},
                    )
                    gen._save_dir = None

                    scene_name = f"{scene_id}_b{bake.bake_idx:03d}"
                    merged_glb = os.path.join(save_dir, f"{scene_name}.glb")
                    merged_navmesh = os.path.join(save_dir, f"{scene_name}.navmesh")

                    sim = _create_audio_sim(
                        merged_glb,
                        merged_navmesh,
                        dataset_config,
                        ir_mode=ir_mode,
                    )

                    _extract_bake(
                        sim=sim,
                        bake=bake,
                        listener_id=listener_id,
                        listener_pos=listener_pos,
                        lookat_frames=lookat_frames,
                        positions=positions,
                        noise_positions=noise_positions,
                        ir_dir=ir_dir,
                        is_first_bake=(bake.bake_idx == 0),
                        renders_out=renders,
                        sim_omni=sim_omni,
                        jitter_log=jitter_log,
                        noise_ids=noise_ids_local,
                    )

                    try:
                        sim.get_sensor_observations()
                    except Exception:
                        pass
                    sim.close()

                global_bar.update(1)

            placed_noise_ids = noise_ids_local[: len(noise_positions)]
            _validate_coverage(
                renders,
                person_ids,
                listener_id,
                placed_noise_ids,
                lookat_frames,
                per_speaker_frames,
            )

            for rk, rdata in renders.items():
                rdata["ir_path"] = sorted(rdata["ir_path"])

            output_data = {
                "configuration": {
                    "scene_id": scene_id,
                    "render_id": render_idx,
                    "n_speakers": n_speakers,
                    "init_method": init_method,
                    "ir_mode": ir_mode,
                    "enable_trajectories": enable_trajectories,
                    "noise_category": noise_category,
                    "participant_list": participant_list,
                    "noise_list": noise_list,
                },
                "render": renders,
            }
            config_path = render_dir / f"{listener_id}.json"
            with open(config_path, "w") as f:
                json.dump(output_data, f, indent=2)

        if jitter_log:
            jitter_path = render_dir / "jitter_log.json"
            with open(jitter_path, "w") as f:
                json.dump(jitter_log, f, indent=2)

        try:
            sim_omni.get_sensor_observations()
        except Exception:
            pass
        sim_omni.close()

        gen._save_dir = None
        gen.close()

    global_bar.close()
    init_sim.close()
    print(f"\n[{scene_id}] Done — {n_renders} render(s), {n_speakers} speakers each.")


def main():
    parser = argparse.ArgumentParser(
        description="Bake-based IR extraction for SitCom simulation"
    )
    parser.add_argument("scene_id", help="Scene identifier (e.g. 17DRP5sb8fy)")
    parser.add_argument(
        "env_name", nargs="?", default="mp3d", help="Environment name (default: mp3d)"
    )
    parser.add_argument(
        "--n-speakers",
        type=int,
        default=4,
        help="Number of participants (default: 4 → A-D)",
    )
    parser.add_argument(
        "--init-method",
        choices=INIT_METHODS,
        default="raycast",
        help="Speaker initialization (default: raycast). "
        "'anchors' samples from a prepared anchor pool.",
    )
    parser.add_argument(
        "--max-dist",
        type=float,
        default=4.0,
        help="Max speaker distance (raycast, default: 4.0)",
    )
    parser.add_argument(
        "--ir-mode",
        choices=["full", "efficient"],
        default="efficient",
        help="IR quality (default: efficient)",
    )
    parser.add_argument(
        "--enable-trajectories",
        action="store_true",
        help="Include trajectory lookat/address targets",
    )
    parser.add_argument(
        "--n-renders",
        type=int,
        default=NUM_RENDERS,
        help=f"Render configurations (default: {NUM_RENDERS})",
    )
    parser.add_argument(
        "--seed", type=int, default=None, help="Global RNG seed for reproducibility"
    )

    args = parser.parse_args()
    extract_scene(
        scene_id=args.scene_id,
        env_name=args.env_name,
        n_speakers=args.n_speakers,
        init_method=args.init_method,
        max_dist=args.max_dist,
        ir_mode=args.ir_mode,
        enable_trajectories=args.enable_trajectories,
        n_renders=args.n_renders,
        seed=args.seed,
    )


if __name__ == "__main__":
    _simulate_dir = str(Path(__file__).resolve().parents[1])
    if os.path.abspath(os.getcwd()) != os.path.abspath(_simulate_dir):
        print(f"[extract_ir] chdir → {_simulate_dir}")
        os.chdir(_simulate_dir)
    main()

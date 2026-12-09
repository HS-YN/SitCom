"""Visibility checking methods for HabitatSimulator."""

# Load quaternion before Habitat's native libraries.
# isort: off
import quaternion

# isort: on
import habitat_sim
import numpy as np
from habitat_sim import ShortestPath


class VisibilityMixin:
    """Depth-rendering and geodesic visibility checks."""

    def is_points_visible(self, pt_list):

        for p_i in range(len(pt_list)):
            for p_j in range(p_i + 1, len(pt_list)):
                pathfinder = self.sim.pathfinder
                snapped_a = pathfinder.snap_point(pt_list[p_i])
                snapped_b = pathfinder.snap_point(pt_list[p_j])

                path = ShortestPath()
                path.requested_start = snapped_a
                path.requested_end = snapped_b
                found_path = pathfinder.find_path(path)

                if found_path:
                    geodesic = path.geodesic_distance
                    euclidean = np.linalg.norm(pt_list[p_i] - pt_list[p_j])
                    if geodesic > euclidean + 0.01:
                        return False
                else:
                    return False
        return True

    def _ensure_depth_sim(self):
        """Create a lightweight depth-only simulator for fast visibility
        checks (lazy init). Separate from the main sim to avoid audio
        sensor overhead (~0.4ms vs ~986ms per render)."""
        if hasattr(self, "_depth_sim") and self._depth_sim is not None:
            return
        be_cfg = habitat_sim.SimulatorConfiguration()
        be_cfg.scene_id = f"data/mp3d/{self.scene_id}/{self.scene_id}.glb"
        be_cfg.scene_dataset_config_file = "data/mp3d/mp3d.scene_dataset_config.json"
        mesh_path = f"data/mp3d/{self.scene_id}/{self.scene_id}.navmesh"
        be_cfg.load_semantic_mesh = True
        be_cfg.enable_physics = False
        agent_cfg = habitat_sim.AgentConfiguration()
        depth_spec = habitat_sim.CameraSensorSpec()
        depth_spec.uuid = "depth_sensor"
        depth_spec.sensor_type = habitat_sim.SensorType.DEPTH
        depth_spec.resolution = [16, 16]
        depth_spec.position = [0.0, 0.0, 0.0]
        depth_spec.hfov = 10.0
        agent_cfg.sensor_specifications = [depth_spec]
        cfg = habitat_sim.Configuration(be_cfg, [agent_cfg])
        self._depth_sim = habitat_sim.Simulator(cfg)
        self._depth_sim.pathfinder.load_nav_mesh(mesh_path)
        self._depth_sim.get_sensor_observations()

        template = self._depth_sim.get_object_template_manager()
        self._depth_marker_id = template.load_configs("./data/hats/head.object_config.json")[0]

    def _look_at_rotation(self, source, target):
        """Compute quaternion to orient camera from source looking at target.
        Habitat-sim convention: default forward is -Z, up is +Y."""
        direction = np.array(target) - np.array(source)
        direction = direction / (np.linalg.norm(direction) + 1e-8)
        yaw = np.arctan2(-direction[0], -direction[2])
        horizontal_dist = np.sqrt(direction[0] ** 2 + direction[2] ** 2)
        pitch = np.arctan2(direction[1], horizontal_dist)
        q_yaw = quaternion.from_rotation_vector([0, yaw, 0])
        q_pitch = quaternion.from_rotation_vector([pitch, 0, 0])
        return q_yaw * q_pitch

    def _check_depth_visibility(self, pos_a, pos_b):
        """Check if pos_b is visible from pos_a using differential depth
        rendering. Renders twice: without and with a marker object at
        pos_b. If the marker changes the center-pixel depth, it is visible."""
        import magnum as mn

        self._ensure_depth_sim()
        agent = self._depth_sim.get_agent(0)
        state = agent.get_state()
        state.position = np.array(pos_a, dtype=np.float64)
        state.rotation = self._look_at_rotation(pos_a, pos_b)
        state.sensor_states = {}
        agent.set_state(state, True)

        obs = self._depth_sim.get_sensor_observations()
        depth_without = obs["depth_sensor"]
        center_without = float(
            depth_without[depth_without.shape[0] // 2, depth_without.shape[1] // 2]
        )

        if center_without < 0.15:
            return False

        rom = self._depth_sim.get_rigid_object_manager()
        marker = rom.add_object_by_template_id(self._depth_marker_id)
        marker.translation = mn.Vector3(*[float(v) for v in pos_b])

        obs = self._depth_sim.get_sensor_observations()
        depth_with = obs["depth_sensor"]
        center_with = float(
            depth_with[depth_with.shape[0] // 2, depth_with.shape[1] // 2]
        )

        rom.remove_object_by_id(marker.object_id)

        return center_with < center_without - 0.05

    def _check_clearance(self, position, clearance=0.27, n_dirs=24):
        """Check that a position has free space around it at head height."""
        for i in range(n_dirs):
            theta = 2 * np.pi * i / n_dirs
            offset = np.array([clearance * np.cos(theta), 0, clearance * np.sin(theta)])
            probe = np.array(position) + offset
            if not self._check_depth_visibility(probe, position):
                return False
        return True

    def is_points_visible_raycast(self, pt_list):
        """Check mutual visibility between all point pairs using depth
        rendering (GPU-based ray tracing)."""
        self._ensure_depth_sim()
        for p_i in range(len(pt_list)):
            for p_j in range(p_i + 1, len(pt_list)):
                if not self._check_depth_visibility(pt_list[p_i], pt_list[p_j]):
                    return False
                if not self._check_depth_visibility(pt_list[p_j], pt_list[p_i]):
                    return False
        return True

    def _is_points_visible_geodesic_relaxed(self, pt_list, ratio=3.0):
        """Fast relaxed visibility using geodesic/euclidean ratio."""
        for p_i in range(len(pt_list)):
            for p_j in range(p_i + 1, len(pt_list)):
                pathfinder = self.sim.pathfinder
                snapped_a = pathfinder.snap_point(pt_list[p_i])
                snapped_b = pathfinder.snap_point(pt_list[p_j])
                path = ShortestPath()
                path.requested_start = snapped_a
                path.requested_end = snapped_b
                found = pathfinder.find_path(path)
                if not found:
                    return False
                euclidean = np.linalg.norm(
                    np.array(pt_list[p_i]) - np.array(pt_list[p_j])
                )
                if euclidean < 1e-6:
                    continue
                if path.geodesic_distance > euclidean * ratio:
                    return False
        return True

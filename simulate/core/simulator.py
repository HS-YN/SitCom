import os

# Load quaternion before Habitat's native libraries.
# isort: off
import quaternion  # noqa: F401

# isort: on
import habitat_sim.sim
import numpy as np
from habitat.utils.visualizations import maps

from simulate.core.randomizer import RandomizerMixin
from simulate.core.speaker import Speaker
from simulate.core.visibility import VisibilityMixin

os.environ["MAGNUM_LOG"] = "quiet"
os.environ["HABITAT_SIM_LOG"] = "quiet"


class HabitatSimulator(VisibilityMixin, RandomizerMixin):
    IR_MODE_SETTINGS = {
        "full": {"indirectRayCount": 5000, "indirectRayDepth": 200},
        "efficient": {"indirectRayCount": 500, "indirectRayDepth": 20},
    }

    def __init__(self, env_name="mp3d", scene_id="17DRP5sb8fy"):
        if env_name != "mp3d":
            raise ValueError(f"Unsupported environment: {env_name!r} (only 'mp3d')")
        self.person_dict = dict()
        self.ir_mode = "efficient"

        self.env_name = env_name
        self.scene_id = scene_id
        self.sim = None
        self.setup_env()

    def close(self):
        """Close both simulators safely, managing EGL/GL context ordering."""
        if hasattr(self, "_depth_sim") and self._depth_sim is not None:
            try:
                self._depth_sim.get_sensor_observations()
            except Exception:
                pass
            self._depth_sim.close()
            self._depth_sim = None
        if self.sim is not None:
            try:
                self.sim.get_sensor_observations()
            except Exception:
                pass
            self.sim.close()
            self.sim = None

    def setup_env(self):
        be_cfg = habitat_sim.SimulatorConfiguration()
        scene_path = f"data/mp3d/{self.scene_id}/{self.scene_id}.glb"
        cfg_path = "data/mp3d/mp3d.scene_dataset_config.json"
        mesh_path = f"data/mp3d/{self.scene_id}/{self.scene_id}.navmesh"
        be_cfg.scene_id, be_cfg.scene_dataset_config_file = (scene_path, cfg_path)
        be_cfg.load_semantic_mesh = True
        be_cfg.enable_physics = True
        agent_cfg = habitat_sim.AgentConfiguration()
        rgb_sensor_spec = habitat_sim.CameraSensorSpec()
        rgb_sensor_spec.uuid = "rgb_sensor"
        rgb_sensor_spec.sensor_type = habitat_sim.SensorType.COLOR
        rgb_sensor_spec.resolution = [128, 128]
        rgb_sensor_spec.position = [0.0, 0.0, 0.0]
        rgb_sensor_spec.hfov = 90.0
        agent_cfg.sensor_specifications = [rgb_sensor_spec]
        cfg = habitat_sim.Configuration(be_cfg, [agent_cfg])
        self.sim = habitat_sim.Simulator(cfg)
        self.sim.get_sensor_observations()
        self.sim.pathfinder.load_nav_mesh(mesh_path)
        self.sim.add_sensor(self.configure_audio_sensor())
        self.sim.add_sensor(self.configure_audio_sensor(use_indirect=False))
        self.sim.add_sensor(self.configure_audio_sensor(use_direct=False))
        for key in self.sim.get_agent(0)._sensors.keys():
            if key.startswith("audio_sensor"):
                self.sim.get_agent(0)._sensors[key].setAudioMaterialsJSON(
                    "data/mp3d_hats/mp3d_material_config.json"
                )

        self.bev_shape = maps.get_topdown_map_from_sim(
            self.sim, map_resolution=256
        ).shape

        template = self.sim.get_object_template_manager()
        self.torso_id = template.load_configs("./data/hats/torso.object_config.json")[0]
        self.head_id = template.load_configs("./data/hats/head.object_config.json")[0]

    def configure_audio_sensor(self, use_direct=True, use_indirect=True):
        audio_sensor_spec = habitat_sim.AudioSensorSpec()
        audio_sensor_spec.uuid = "audio_sensor"
        if use_direct and use_indirect:
            pass
        elif use_direct:
            audio_sensor_spec.uuid += "_direct"
        elif use_indirect:
            audio_sensor_spec.uuid += "_indirect"
        else:
            raise ValueError("Either direct or indirect must be True.")
        audio_sensor_spec.enableMaterials = True
        audio_sensor_spec.channelLayout.type = (
            habitat_sim.sensor.RLRAudioPropagationChannelLayoutType.Binaural
        )
        audio_sensor_spec.position = [0.0, 1.5, 0.0]
        audio_sensor_spec.acousticsConfig.sampleRate = 24000
        audio_sensor_spec.acousticsConfig.direct = use_direct
        audio_sensor_spec.acousticsConfig.indirect = use_indirect
        audio_sensor_spec.acousticsConfig.indirectSHOrder = 1
        audio_sensor_spec.acousticsConfig.threadCount = 60
        audio_sensor_spec.acousticsConfig.unitScale = 1.0
        ir_settings = self.IR_MODE_SETTINGS.get(
            self.ir_mode, self.IR_MODE_SETTINGS["full"]
        )
        audio_sensor_spec.acousticsConfig.indirectRayCount = ir_settings[
            "indirectRayCount"
        ]
        audio_sensor_spec.acousticsConfig.indirectRayDepth = ir_settings[
            "indirectRayDepth"
        ]
        return audio_sensor_spec

    def set_person(self, person_id, x, y, height, pitch, yaw):
        position = maps.from_grid(x, y, self.bev_shape, self.sim)
        position = np.array([position[1], height, position[0]])

        if person_id in self.person_dict and self.person_dict[person_id] is not None:
            if self.person_dict[person_id].torso_id is not None:
                self.remove_object(self.person_dict[person_id].torso_id)
            if self.person_dict[person_id].head_id is not None:
                self.remove_object(self.person_dict[person_id].head_id)
        self.person_dict[person_id] = Speaker(translation=position, yaw=yaw)
        self.update_person(person_id)

    def update_person(self, person_id, target=None):
        person = self.person_dict[person_id]
        if person.torso_id is not None:
            self.remove_object(person.torso_id)
        if person.head_id is not None:
            self.remove_object(person.head_id)
        if target is not None:
            person.set_head_with_direction(target)

        hats = person.get_hats()
        torso = self.insert_object(self.torso_id)
        person.torso_id = torso.object_id
        torso.translation, torso.rotation = hats.torso.T, hats.torso.R

        head = self.insert_object(self.head_id)
        person.head_id = head.object_id
        head.translation, head.rotation = hats.head.T, hats.head.R

        return hats.mouth

    def insert_object(self, template_id):
        return self.sim.get_rigid_object_manager().add_object_by_template_id(
            template_id
        )

    def remove_object(self, obj_id):
        self.sim.get_rigid_object_manager().remove_object_by_id(obj_id)

"""Scene generation for SitCom simulator."""

import json
import os
import shutil
import struct
import uuid as uuid_mod

# Load quaternion before Habitat's native libraries.
# isort: off
import quaternion

# isort: on
import habitat_sim
import numpy as np

from simulate.constants import HATS_TORSO_OFFSET, SCENE_DATA_ROOT
from simulate.core.speaker import Speaker

HEAD_GLB_PATH = SCENE_DATA_ROOT / "hats/head.glb"
TORSO_GLB_PATH = SCENE_DATA_ROOT / "hats/torso.glb"


class SceneGenerator:
    """Generate scenes with HATS placed at speaker positions."""

    def __init__(self, scene_id="17DRP5sb8fy", env_name="mp3d", data_root="data"):
        self.scene_id = scene_id
        self.env_name = env_name
        self.data_root = data_root

        scene_dir = os.path.join(data_root, env_name, scene_id)
        self.scene_glb = os.path.abspath(os.path.join(scene_dir, f"{scene_id}.glb"))
        self.scene_ply = os.path.abspath(
            os.path.join(scene_dir, f"{scene_id}_semantic.ply")
        )
        self.scene_house = os.path.abspath(os.path.join(scene_dir, f"{scene_id}.house"))
        self.scene_navmesh = os.path.abspath(
            os.path.join(scene_dir, f"{scene_id}.navmesh")
        )
        self.scene_config = os.path.abspath(
            os.path.join(data_root, env_name, f"{env_name}.scene_dataset_config.json")
        )

        self.speakers = {}
        self.sim = None
        self._save_dir = None

        self._init_sim()

    def _init_sim(self):
        """Initialize habitat-sim for rendering and coordinate conversion."""
        be_cfg = habitat_sim.SimulatorConfiguration()
        be_cfg.scene_id = os.path.relpath(self.scene_glb)
        be_cfg.scene_dataset_config_file = os.path.relpath(self.scene_config)
        be_cfg.load_semantic_mesh = True
        be_cfg.enable_physics = True

        agent_cfg = habitat_sim.AgentConfiguration()
        rgb_spec = habitat_sim.CameraSensorSpec()
        rgb_spec.uuid = "rgb_sensor"
        rgb_spec.sensor_type = habitat_sim.SensorType.COLOR
        rgb_spec.resolution = [512, 512]
        rgb_spec.position = [0.0, 0.0, 0.0]
        rgb_spec.hfov = 90.0
        agent_cfg.sensor_specifications = [rgb_spec]

        cfg = habitat_sim.Configuration(be_cfg, [agent_cfg])
        self.sim = habitat_sim.Simulator(cfg)
        self.sim.pathfinder.load_nav_mesh(self.scene_navmesh)

        template = self.sim.get_object_template_manager()
        self._head_template_id = template.load_configs("./data/hats/head.object_config.json")[0]
        self._torso_template_id = template.load_configs("./data/hats/torso.object_config.json")[0]

    def place_speakers(self, speakers):
        """Place HATS at speaker positions: {id: {"position": xyz, "yaw": deg}}."""
        self._remove_hats_objects()
        self.speakers = {}

        for speaker_id, info in speakers.items():
            position = np.asarray(info["position"], dtype=np.float64)
            yaw = info.get("yaw", 0)
            speaker = Speaker(translation=position, yaw=yaw)
            self.speakers[speaker_id] = speaker
            self._add_hats_object(speaker)

        print(f"Placed {len(self.speakers)} speaker(s): {list(self.speakers.keys())}")

    def save(self, output_dir=None, unique_id=None, headless=None):
        """Save the scene with HATS baked into mesh files."""
        if not self.speakers:
            raise RuntimeError("No speakers placed. Call place_speakers() first.")

        if unique_id is None:
            unique_id = uuid_mod.uuid4().hex[:8]

        for component in (self.scene_id, unique_id):
            if (
                not component
                or component in (".", "..")
                or any(c in component for c in ("/", "\\"))
            ):
                raise ValueError("Scene identifiers must be single path components")

        scene_name = f"{self.scene_id}_{unique_id}"
        if output_dir is None:
            output_dir = os.path.abspath(os.path.join(self.data_root, "mp3d_hats"))

        save_dir = os.path.join(output_dir, scene_name)
        os.makedirs(save_dir, exist_ok=False)
        self._save_dir = save_dir

        out_glb = os.path.join(save_dir, f"{scene_name}.glb")
        out_ply = os.path.join(save_dir, f"{scene_name}_semantic.ply")
        out_house = os.path.join(save_dir, f"{scene_name}.house")
        out_navmesh = os.path.join(save_dir, f"{scene_name}.navmesh")

        self._generate_merged_glb(out_glb, headless=headless)

        base_obj_id = self._get_base_object_id()
        self._generate_merged_ply(out_ply, base_obj_id, headless=headless)
        self._update_house_file(out_house, base_obj_id)

        shutil.copy2(self.scene_navmesh, out_navmesh)

        return save_dir

    def close(self):
        """Release simulator resources and remove the saved scene."""
        try:
            if self._save_dir and os.path.isdir(self._save_dir):
                shutil.rmtree(self._save_dir, ignore_errors=True)
                print(f"Cleaned up: {self._save_dir}")
        finally:
            self._save_dir = None
        try:
            if self.sim is not None:
                self.sim.close()
        finally:
            self.sim = None

    def __del__(self):

        try:
            self.close()
        except Exception:
            pass

    def _add_hats_object(self, speaker, skip_head=False):
        """Add HATS head + torso as runtime rigid objects for rendering."""
        hats = speaker.get_hats()
        if not skip_head:
            head_obj = self.sim.get_rigid_object_manager().add_object_by_template_id(
                self._head_template_id
            )
            head_obj.translation = hats.head.T
            head_obj.rotation = hats.head.R

        torso_obj = self.sim.get_rigid_object_manager().add_object_by_template_id(
            self._torso_template_id
        )
        torso_obj.translation = hats.torso.T
        torso_obj.rotation = hats.torso.R

    def _remove_hats_objects(self):
        """Remove all runtime rigid objects."""
        rom = self.sim.get_rigid_object_manager()
        for handle in rom.get_object_handles():
            rom.remove_object_by_handle(handle)

    def _get_base_object_id(self):
        """Read the next available object_id from the .house file."""
        with open(self.scene_house, "r") as f:
            for line in f:
                if line.startswith("H "):
                    return int(line.split()[8])
        raise RuntimeError(f"Could not parse house file: {self.scene_house}")

    @staticmethod
    def _read_glb(path):
        with open(path, "rb") as f:
            magic, version, length = struct.unpack("<III", f.read(12))
            assert magic == 0x46546C67 and version == 2
            chunk_len, chunk_type = struct.unpack("<II", f.read(8))
            assert chunk_type == 0x4E4F534A
            gltf = json.loads(f.read(chunk_len))
            remaining = length - 12 - 8 - chunk_len
            if remaining > 8:
                chunk_len2, _ = struct.unpack("<II", f.read(8))
                bin_data = f.read(chunk_len2)
            else:
                bin_data = b""
        return gltf, bin_data

    @staticmethod
    def _read_accessor(gltf, bin_data, acc_idx):
        acc = gltf["accessors"][acc_idx]
        bv = gltf["bufferViews"][acc["bufferView"]]
        offset = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
        comp_map = {
            5120: "i1",
            5121: "u1",
            5122: "<i2",
            5123: "<u2",
            5125: "<u4",
            5126: "<f4",
        }
        dtype = np.dtype(comp_map[acc["componentType"]])
        type_map = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}
        n_comp = type_map[acc["type"]]
        count = acc["count"]
        stride = bv.get("byteStride", dtype.itemsize * n_comp)
        if stride == dtype.itemsize * n_comp:
            data = np.frombuffer(
                bin_data, dtype=dtype, count=count * n_comp, offset=offset
            )
            if n_comp > 1:
                data = data.reshape(count, n_comp)
        else:
            data = np.zeros((count, n_comp), dtype=dtype)
            for i in range(count):
                data[i] = np.frombuffer(
                    bin_data, dtype=dtype, count=n_comp, offset=offset + i * stride
                )
        return data

    @staticmethod
    def _read_glb_mesh(glb_path):
        """Return list of (positions_Nx3, indices_M, material_name) per primitive."""
        gltf, bin_data = SceneGenerator._read_glb(glb_path)
        primitives = []
        for mesh in gltf["meshes"]:
            for prim in mesh["primitives"]:
                pos = (
                    SceneGenerator._read_accessor(
                        gltf, bin_data, prim["attributes"]["POSITION"]
                    )
                    .astype(np.float32)
                    .copy()
                )
                if "indices" in prim:
                    idx = (
                        SceneGenerator._read_accessor(gltf, bin_data, prim["indices"])
                        .flatten()
                        .astype(np.int32)
                    )
                else:
                    idx = np.arange(len(pos), dtype=np.int32)
                mat_name = ""
                if "material" in prim:
                    mat_name = gltf["materials"][prim["material"]].get("name", "")
                primitives.append((pos, idx, mat_name))
        return primitives

    def _generate_merged_ply(self, output_ply_path, base_object_id, headless=None):
        """Merge HATS meshes for all speakers into the scene PLY (Z-up)."""
        with open(self.scene_ply, "rb") as f:
            header_lines = []
            while True:
                line = f.readline()
                header_lines.append(line)
                if line.strip() == b"end_header":
                    break
            orig_n_verts = orig_n_faces = None
            for hl in header_lines:
                text = hl.decode("ascii").strip()
                if text.startswith("element vertex"):
                    orig_n_verts = int(text.split()[-1])
                elif text.startswith("element face"):
                    orig_n_faces = int(text.split()[-1])
            binary_data = f.read()

        orig_vert_data = binary_data[: orig_n_verts * 15]
        orig_face_data = binary_data[orig_n_verts * 15 :]

        head_prims = self._read_glb_mesh(HEAD_GLB_PATH)
        torso_prims = self._read_glb_mesh(TORSO_GLB_PATH)

        hats_vert_data = bytearray()
        hats_face_data = bytearray()
        vert_offset = orig_n_verts
        total_verts = 0
        total_faces = 0
        gray = struct.pack("<BBB", 128, 128, 128)
        pi_y = quaternion.from_rotation_vector([0, np.pi, 0])

        def add_primitive(positions, indices, world_pos_yup, rot_q, object_id):
            nonlocal vert_offset, total_verts, total_faces
            rotated = quaternion.rotate_vectors(rot_q, positions)
            world_yup = rotated + np.asarray(world_pos_yup)
            world_zup = np.column_stack(
                [
                    world_yup[:, 0],
                    -world_yup[:, 2],
                    world_yup[:, 1],
                ]
            ).astype(np.float32)

            for v in world_zup:
                hats_vert_data.extend(struct.pack("<fff", v[0], v[1], v[2]))
                hats_vert_data.extend(gray)

            n_tris = len(indices) // 3
            for t in range(n_tris):
                i0, i1, i2 = indices[t * 3], indices[t * 3 + 1], indices[t * 3 + 2]
                hats_face_data.extend(struct.pack("<B", 3))
                hats_face_data.extend(
                    struct.pack(
                        "<iii", i0 + vert_offset, i1 + vert_offset, i2 + vert_offset
                    )
                )
                hats_face_data.extend(struct.pack("<i", object_id))

            total_verts += len(positions)
            total_faces += n_tris
            vert_offset += len(positions)

        obj_id = base_object_id
        for speaker_id, speaker in self.speakers.items():
            outer_id = obj_id
            inner_id = obj_id + 1
            obj_id += 2

            head_rot = speaker.head * pi_y
            torso_rot = speaker.torso * pi_y
            head_pos = speaker.translation
            torso_pos = speaker.translation - np.array(HATS_TORSO_OFFSET)

            if speaker_id not in (headless or set()):
                for pos, idx, mat in head_prims:
                    oid = inner_id if "IN" in mat else outer_id
                    add_primitive(pos, idx, head_pos, head_rot, oid)
            for pos, idx, mat in torso_prims:
                oid = inner_id if "IN" in mat else outer_id
                add_primitive(pos, idx, torso_pos, torso_rot, oid)

        new_n_verts = orig_n_verts + total_verts
        new_n_faces = orig_n_faces + total_faces
        new_header = (
            b"ply\n"
            b"format binary_little_endian 1.0\n"
            + f"element vertex {new_n_verts}\n".encode()
            + b"property float x\nproperty float y\nproperty float z\n"
            b"property uchar red\nproperty uchar green\nproperty uchar blue\n"
            + f"element face {new_n_faces}\n".encode()
            + b"property list uchar int vertex_indices\n"
            b"property int object_id\n"
            b"end_header\n"
        )
        with open(output_ply_path, "wb") as f:
            f.write(new_header)
            f.write(orig_vert_data)
            f.write(bytes(hats_vert_data))
            f.write(orig_face_data)
            f.write(bytes(hats_face_data))

        print(
            f"  Merged PLY: {orig_n_verts}+{total_verts}={new_n_verts} verts, "
            f"{orig_n_faces}+{total_faces}={new_n_faces} faces -> {output_ply_path}"
        )

    def _update_house_file(self, output_house_path, base_object_id):
        """Add HATS categories and per-speaker objects to the .house file."""
        with open(self.scene_house, "r") as f:
            lines = f.readlines()

        h_line_idx = None
        for i, line in enumerate(lines):
            if line.startswith("H "):
                h_line_idx = i
                break

        parts = lines[h_line_idx].split()
        n_objects = int(parts[8])
        n_categories = int(parts[9])

        n_new_objs = 2 * len(self.speakers)
        n_new_cats = 2

        cat_out_idx = n_categories
        cat_in_idx = n_categories + 1

        parts[8] = str(n_objects + n_new_objs)
        parts[9] = str(n_categories + n_new_cats)
        lines[h_line_idx] = "  ".join(parts) + "\n"

        new_c_out = (
            f"C  {cat_out_idx}  {cat_out_idx + 1}  "
            f"hats_outer  41  hats_outer  0 0 0 0 0\n"
        )
        new_c_in = (
            f"C  {cat_in_idx}  {cat_in_idx + 1}  "
            f"hats_inner  42  hats_inner  0 0 0 0 0\n"
        )

        new_obj_lines = []
        obj_id = base_object_id
        for speaker_id, speaker in self.speakers.items():
            pos = speaker.translation
            zx, zy, zz = pos[0], -pos[2], pos[1]
            new_obj_lines.append(
                f"O  {obj_id}  0  {cat_out_idx}  "
                f"{zx:.3f} {zy:.3f} {zz:.3f}  "
                f"1 0 0  0 1 0  0.5 0.5 0.5  0 0 0 0 0 0 0 0\n"
            )
            new_obj_lines.append(
                f"O  {obj_id + 1}  0  {cat_in_idx}  "
                f"{zx:.3f} {zy:.3f} {zz:.3f}  "
                f"1 0 0  0 1 0  0.5 0.5 0.5  0 0 0 0 0 0 0 0\n"
            )
            obj_id += 2

        last_c = last_o = None
        for i, line in enumerate(lines):
            if line.startswith("C "):
                last_c = i
            elif line.startswith("O "):
                last_o = i

        lines.insert(last_c + 1, new_c_out)
        lines.insert(last_c + 2, new_c_in)
        last_o += 2
        for j, obj_line in enumerate(new_obj_lines):
            lines.insert(last_o + 1 + j, obj_line)

        with open(output_house_path, "w") as f:
            f.writelines(lines)

        print(
            f"  House: +{n_new_cats} categories, +{n_new_objs} objects "
            f"-> {output_house_path}"
        )

    def _generate_merged_glb(self, output_glb_path, headless=None):
        """Merge HATS geometry into the scene GLB for acoustic ray tracing."""
        gltf, bin_data = self._read_glb(self.scene_glb)
        bin_data = bytearray(bin_data)

        head_prims = self._read_glb_mesh(HEAD_GLB_PATH)
        torso_prims = self._read_glb_mesh(TORSO_GLB_PATH)
        pi_y = quaternion.from_rotation_vector([0, np.pi, 0])

        all_verts = []
        all_indices = []
        vert_offset = 0

        for sid, speaker in self.speakers.items():
            head_rot = speaker.head * pi_y
            torso_rot = speaker.torso * pi_y
            head_pos = speaker.translation
            torso_pos = speaker.translation - np.array(HATS_TORSO_OFFSET)

            for pos, idx, _ in torso_prims:
                world = (quaternion.rotate_vectors(torso_rot, pos) + torso_pos).astype(
                    np.float32
                )
                all_verts.append(world)
                all_indices.append((idx + vert_offset).astype(np.uint32))
                vert_offset += len(pos)

            if sid not in (headless or set()):
                for pos, idx, _ in head_prims:
                    world = (
                        quaternion.rotate_vectors(head_rot, pos) + head_pos
                    ).astype(np.float32)
                    all_verts.append(world)
                    all_indices.append((idx + vert_offset).astype(np.uint32))
                    vert_offset += len(pos)

        if not all_verts:
            shutil.copy2(self.scene_glb, output_glb_path)
            return

        verts = np.concatenate(all_verts, axis=0).astype(np.float32)
        indices = np.concatenate(all_indices, axis=0).astype(np.uint32)

        while len(bin_data) % 4 != 0:
            bin_data.append(0)
        verts_offset = len(bin_data)
        verts_bytes = verts.tobytes()
        bin_data.extend(verts_bytes)

        while len(bin_data) % 4 != 0:
            bin_data.append(0)
        indices_offset = len(bin_data)
        indices_bytes = indices.tobytes()
        bin_data.extend(indices_bytes)

        for key in ("bufferViews", "accessors", "meshes", "nodes"):
            gltf.setdefault(key, [])

        verts_bv_idx = len(gltf["bufferViews"])
        gltf["bufferViews"].append(
            {
                "buffer": 0,
                "byteOffset": verts_offset,
                "byteLength": len(verts_bytes),
                "target": 34962,
            }
        )
        indices_bv_idx = len(gltf["bufferViews"])
        gltf["bufferViews"].append(
            {
                "buffer": 0,
                "byteOffset": indices_offset,
                "byteLength": len(indices_bytes),
                "target": 34963,
            }
        )

        verts_acc_idx = len(gltf["accessors"])
        gltf["accessors"].append(
            {
                "bufferView": verts_bv_idx,
                "componentType": 5126,
                "count": len(verts),
                "type": "VEC3",
                "min": verts.min(axis=0).tolist(),
                "max": verts.max(axis=0).tolist(),
            }
        )
        indices_acc_idx = len(gltf["accessors"])
        gltf["accessors"].append(
            {
                "bufferView": indices_bv_idx,
                "componentType": 5125,
                "count": len(indices),
                "type": "SCALAR",
            }
        )

        mesh_idx = len(gltf["meshes"])
        gltf["meshes"].append(
            {
                "name": "HATS_merged",
                "primitives": [
                    {
                        "attributes": {"POSITION": verts_acc_idx},
                        "indices": indices_acc_idx,
                        "mode": 4,
                    }
                ],
            }
        )

        node_idx = len(gltf["nodes"])
        gltf["nodes"].append({"mesh": mesh_idx, "name": "HATS"})

        if "scenes" in gltf and gltf["scenes"]:
            gltf["scenes"][0].setdefault("nodes", []).append(node_idx)

        gltf["buffers"][0]["byteLength"] = len(bin_data)

        json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")

        while len(json_bytes) % 4 != 0:
            json_bytes += b" "

        while len(bin_data) % 4 != 0:
            bin_data.append(0)

        total_length = 12 + 8 + len(json_bytes) + 8 + len(bin_data)
        with open(output_glb_path, "wb") as f:
            f.write(struct.pack("<III", 0x46546C67, 2, total_length))
            f.write(struct.pack("<II", len(json_bytes), 0x4E4F534A))
            f.write(json_bytes)
            f.write(struct.pack("<II", len(bin_data), 0x004E4942))
            f.write(bytes(bin_data))

        print(
            f"  Merged GLB: +{len(verts)} verts, "
            f"+{len(indices) // 3} faces -> {output_glb_path}"
        )

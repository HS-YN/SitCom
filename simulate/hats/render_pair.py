"""Render one actual 24 kHz stereo speech IR from a HATS-baked scene."""

import argparse
from contextlib import ExitStack
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np
import quaternion
from scipy.io import wavfile

from simulate.constants import SAMPLE_RATE, SCENE_DATA_ROOT
from simulate.pipeline.extract_ir import _create_audio_sim, _extract_blend_ir
from simulate.pipeline.scene import SceneGenerator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.scene_id in ("", ".", "..") or Path(args.scene_id).name != args.scene_id:
        parser.error("scene ID must be a single path component")
    output = args.output.resolve()
    if output.exists():
        parser.error("choose a new output file")
    os.chdir(SCENE_DATA_ROOT.parent)
    with tempfile.TemporaryDirectory() as tmp, ExitStack() as cleanup:
        gen = SceneGenerator(scene_id=args.scene_id)
        cleanup.callback(gen.close)
        pf = gen.sim.pathfinder
        pf.seed(0)
        for _ in range(256):
            a = np.array(pf.get_random_navigable_point())
            b = np.array(pf.get_random_navigable_point_near(a, 2.5))
            if np.isfinite([a,b]).all() and 1.3 < np.linalg.norm(b-a) < 2.5 and abs(b[1]-a[1]) < 0.15:
                break
        else:
            raise RuntimeError("could not find a nearby speaker and listener")
        a[1] += 1.5
        b[1] += 1.5
        yaw = np.degrees(np.arctan2(a[0]-b[0], a[2]-b[2]))
        gen.place_speakers({"A":{"position":a, "yaw":yaw+30}, "B":{"position":b, "yaw":yaw+180}})
        src = gen.speakers["B"].get_mouth(is_hats=True)
        rotation = quaternion.from_rotation_vector([0, np.radians(yaw+30), 0])
        baked = Path(gen.save(output_dir=tmp, unique_id="pair", headless={"A"}))
        cfg = shutil.copyfile(gen.scene_config, Path(tmp)/"pair.scene_dataset_config.json")
        directional = _create_audio_sim(str(baked/(baked.name+".glb")),
                                        str(baked/(baked.name+".navmesh")), str(cfg))
        cleanup.callback(directional.close)
        omni = _create_audio_sim(gen.scene_glb, gen.scene_navmesh, gen.scene_config)
        cleanup.callback(omni.close)
        ir = _extract_blend_ir(directional, omni, a, rotation, src)
        if not (ir.ndim == 2 and ir.shape[0] == 2 and ir.shape[1] and
                np.isfinite(ir).all() and np.all(np.max(np.abs(ir), axis=1) > 0)
                and not np.array_equal(ir[0], ir[1])):
            raise RuntimeError("expected finite, non-silent, distinct ear responses")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as f:
        wavfile.write(f, SAMPLE_RATE, ir.T.astype(np.float32))
    print(f"{output}: {SAMPLE_RATE} Hz, {ir.shape[1]} frames, channels [left, right]")


if __name__ == "__main__":
    main()

# HATS · SoundSpaces 2.0 adapter

Binaural impulse responses with **Head and Torso Simulator** geometry, speaker
orientation and listener head turns.

## Setup

Use a separate environment from Sitformer. Follow the
[SoundSpaces installation guide](https://github.com/facebookresearch/sound-spaces/blob/main/INSTALLATION.md)
with Habitat-Sim `RLRAudioPropagationUpdate` and Habitat-Lab `v0.2.2`, then install:

```bash
python -m pip install numpy==1.23.1 numpy-quaternion scipy opencv-python \
  matplotlib munch librosa tqdm
```

The two HATS geometries have different roles. The acoustic baker uses the
full-resolution head and torso; Habitat rigid-object templates reference the
lighter `*_v2.glb` files.
The four meshes (about 3 MB total) and the object-config JSONs come with a
normal Git clone. To download individual meshes:

| | Acoustic geometry | Lightweight object geometry |
| --- | --- | --- |
| Head | [head.glb](data/hats/head.glb?raw=1) | [head_v2.glb](data/hats/head_v2.glb?raw=1) |
| Torso | [torso.glb](data/hats/torso.glb?raw=1) | [torso_v2.glb](data/hats/torso_v2.glb?raw=1) |

Place the remaining authorized assets under `simulate/data/`:

```text
mp3d/<scene>/<scene>.{glb,navmesh,house}
mp3d/<scene>/<scene>_semantic.ply
mp3d/mp3d.scene_dataset_config.json
```

Verify the bundled meshes with `sha256sum -c simulate/hats/meshes.sha256`
from the repository root.

Build the material table from the [SoundSpaces base table](https://github.com/facebookresearch/rlr-audio-propagation/blob/4ead9e10aa7adf6c6cf837f73a849c24d232465e/RLRAudioPropagationPkg/data/mp3d_material_config.json).
The builder retains the base materials and adds the SitCom outer and inner
surfaces; no Matterport3D scan or upstream material database is bundled.

```bash
curl -fL https://raw.githubusercontent.com/facebookresearch/rlr-audio-propagation/4ead9e10aa7adf6c6cf837f73a849c24d232465e/RLRAudioPropagationPkg/data/mp3d_material_config.json -o simulate/data/mp3d_material_base.json
python -m simulate.hats.materials simulate/data/mp3d_material_base.json
python -m simulate.hats.check --scene-id 17DRP5sb8fy
python -m simulate.hats.render_pair --scene-id 17DRP5sb8fy --output outputs/hats-pair.wav
```

Run from the repository root with an EGL-capable GPU and an **audio-enabled**
Habitat-Sim build. The last command bakes a speaker and the listener's torso,
renders directional and bare-scene IRs, then writes the blended float32 stereo
WAV (24 kHz, left/right). It rejects silent or identical channels and does
not overwrite an existing WAV. It is a render check, not an acoustic benchmark.

## Extract IRs

From the repository root:

```bash
python -m simulate.hats.check --scene-id 17DRP5sb8fy
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export SITCOM_DATA_ROOT="$PWD/outputs/simulation"
python -m simulate.pipeline.extract_ir 17DRP5sb8fy \
  --n-speakers 4 --n-renders 1 --ir-mode full --seed 0
```

The check validates file/module presence, not acoustic rendering. The CLI runs
from `simulate/` to resolve native-engine asset paths. Outputs go under
`$SITCOM_DATA_ROOT/ir`; use a fresh output directory per run.
Add `--enable-trajectories` for head-turn trajectories.

Optional path: `SITCOM_ANCHOR_ROOT` (anchor pools).

The listener's torso is baked into the scene, but their head is not: the HRTF
already models head diffraction. IRs use 24 kHz. Merged scenes are temporary
and removed on close; existing scene directories are never reused.

"""CPU-only prerequisites; this does not launch Habitat or a GPU job."""

import argparse
import importlib.util
import json
from pathlib import Path

from simulate.constants import SCENE_DATA_ROOT


def inspect(scene_id, root=SCENE_DATA_ROOT):
    if (
        not scene_id
        or scene_id in (".", "..")
        or any(c in scene_id for c in ("/", "\\"))
    ):
        raise ValueError("scene_id must be one path component")
    root = Path(root)
    required = [
        f"mp3d/{scene_id}/{scene_id}{ext}"
        for ext in (".glb", ".navmesh", "_semantic.ply", ".house")
    ]
    required += [
        "mp3d/mp3d.scene_dataset_config.json",
        "mp3d_hats/mp3d_material_config.json",
        "hats/head.glb",
        "hats/torso.glb",
    ]
    missing = [name for name in required if not (root / name).is_file()]
    problems = []
    for stem in ("hats/head", "hats/torso"):
        cfg = root / (stem + ".object_config.json")
        if not cfg.is_file():
            missing.append(str(cfg.relative_to(root)))
            continue
        try:
            obj = json.loads(cfg.read_text())
            mesh = obj["render_asset"]
            if not isinstance(mesh, str) or not mesh or Path(mesh).name != mesh:
                raise ValueError("expected a mesh filename next to the template")
            if not (cfg.parent / mesh).is_file():
                missing.append(str((cfg.parent / mesh).relative_to(root)))
        except (KeyError, TypeError, ValueError) as exc:
            problems.append(f"{cfg.name}: {exc}")
    modules = (
        "habitat",
        "habitat_sim",
        "magnum",
        "quaternion",
        "numpy",
        "cv2",
        "munch",
        "librosa",
        "scipy",
        "tqdm",
        "matplotlib",
    )
    absent = [name for name in modules if importlib.util.find_spec(name) is None]
    return {
        "passed": not missing and not absent and not problems,
        "scope": "file/module presence only; not a render test",
        "asset_root": str(root),
        "missing_assets": missing,
        "invalid_templates": problems,
        "missing_modules": absent,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scene-id", required=True)
    result = inspect(ap.parse_args().scene_id)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()

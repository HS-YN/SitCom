"""Build the SitCom acoustic material table from a local SoundSpaces table."""

import argparse
import json
from pathlib import Path

from simulate.constants import SCENE_DATA_ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream", type=Path)
    args = parser.parse_args()
    table = json.loads(args.upstream.read_text())
    rows = table["materials"]
    if any(r["name"] in ("hats", "Anechoic") for r in rows):
        parser.error("expected the unmodified SoundSpaces MP3D material file")
    default, = (r for r in rows if r["name"] == "Default")
    bands = (125, 250, 500, 1000, 2000, 4000)

    def curve(values):
        return [v for pair in zip(bands, values) for v in pair]

    rows.extend([
        dict(default, name="hats", labels=["material_out", "hats_outer"],
             absorption=curve([0.01]*6), scattering=curve([0.6]*6),
             transmission=curve([0.35, 0.17189151347155787, 0.08441912115297931,
                                 0.041459801431212605, 0.02036168004640399, 0.01])),
        dict(default, name="Anechoic", labels=["material_in", "hats_inner"],
             absorption=[20, 0.95, 20000, 0.95], scattering=[20, 0.05, 20000, 0.05]),
    ])
    output = SCENE_DATA_ROOT / "mp3d_hats/mp3d_material_config.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        if json.loads(output.read_text()) != table:
            parser.error(f"refusing to overwrite different materials: {output}")
    else:
        with output.open("x") as f:
            json.dump(table, f, indent=2)
    print(output)


if __name__ == "__main__":
    main()

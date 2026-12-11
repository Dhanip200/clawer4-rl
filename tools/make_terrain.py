"""Build model/clawer4_terrain.xml: the same robot, but on rough ground instead of a flat floor.

Run:  .venv\\Scripts\\python tools\\make_terrain.py                        (training ground, seed 0)
      .venv\\Scripts\\python tools\\make_terrain.py --test --seed 1 --name test1   (held-out ground)
Look: .venv\\Scripts\\python -m mujoco.viewer --mjcf=model\\clawer4_terrain.xml

A named map writes model/clawer4_terrain_<name>.xml, terrain_<name>.bin, terrain_starts_<name>.npy
and terrain_<name>.json (seed + test flag). Use it with Clawer4Walk(terrain=True, ground="<name>")
or rl/evaluate.py --ground <name>.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "rl"))
import terrain  # noqa: E402

FLAT_FLOOR = '<geom name="floor" type="plane" size="0 0 0.05" material="grid" contype="1" conaffinity="1"/>'


def main(seed=0, test=False, name=""):
    suffix = f"_{name}" if name else ""
    H, starts, (rx, ry) = terrain.build(seed, test)
    top = terrain.write_hfield(ROOT / "model" / f"terrain{suffix}.bin", H)
    np.save(ROOT / "model" / f"terrain_starts{suffix}.npy", starts)
    if name:
        (ROOT / "model" / f"terrain{suffix}.json").write_text(json.dumps({"seed": seed, "test": test}))

    xml = (ROOT / "model" / "clawer4.xml").read_text()
    assert FLAT_FLOOR in xml, "floor line in clawer4.xml changed: update FLAT_FLOOR"
    hfield = (f'<hfield name="terrain" file="../terrain{suffix}.bin" size="{rx} {ry} {top:.4f} 0.05"/>\n'
              '    <texture name="grid"')
    xml = xml.replace('<texture name="grid"', hfield, 1)
    xml = xml.replace(FLAT_FLOOR, '<geom name="floor" type="hfield" hfield="terrain" material="grid" '
                                  'contype="1" conaffinity="1"/>')
    xml = xml.replace('<mujoco model="clawer4">',
                      '<!-- Made by tools/make_terrain.py: clawer4.xml on rough ground. -->\n'
                      '<mujoco model="clawer4_terrain">', 1)
    (ROOT / "model" / f"clawer4_terrain{suffix}.xml").write_text(xml)
    print(f"[{name or 'training'}] seed {seed}, test={test}: terrain {H.shape[1]}x{H.shape[0]} cells, "
          f"{2 * rx:.0f} x {2 * ry:.0f} m, highest point {top:.3f} m")
    print(f"wrote model/clawer4_terrain{suffix}.xml, model/terrain{suffix}.bin, model/terrain_starts{suffix}.npy")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--test", action="store_true", help="held-out ground: slope/stairs half a level higher")
    ap.add_argument("--name", default="", help="save as a separate map instead of the training ground")
    a = ap.parse_args()
    if (a.seed != 0 or a.test) and not a.name:
        raise SystemExit("give --name for anything but the training ground, so it is not overwritten")
    main(a.seed, a.test, a.name)

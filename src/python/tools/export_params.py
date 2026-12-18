"""Exports every parameter block from platoon/params.py to src/matlab/data/params.json.

The MATLAB code reads this file, so the two implementations use the same numbers without retyping them.

    PYTHONPATH=src/python .venv/bin/python -m tools.export_params
"""

import dataclasses
import json
import os

from platoon import params

BLOCKS = ['VEHICLE', 'SPACING', 'SIM', 'CASH', 'LQR', 'COMMS', 'SENSORS']
OUT = os.path.join(os.path.dirname(__file__), '..', '..', 'matlab', 'data', 'params.json')


def to_plain(obj):
    if dataclasses.is_dataclass(obj):
        return {f.name: to_plain(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if isinstance(obj, (list, tuple)):
        return [to_plain(v) for v in obj]
    return obj


def main():
    out = {name: to_plain(getattr(params, name)) for name in BLOCKS}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, 'w') as f:
        json.dump(out, f, indent=2)
    print(f"wrote {os.path.normpath(OUT)} ({', '.join(BLOCKS)})")


if __name__ == '__main__':
    main()

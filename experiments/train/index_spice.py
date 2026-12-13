"""Build the random-access SQLite index used by both SPICE data loaders."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import closing
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import tempfile

from tucip.data.spice import (
    DEFAULT_SPICE_DATA_ROOT, SPICE_ELEMENT_SYMBOLS, SPICE_INDEX_SQLITE,
    SPICE_TRAIN_XYZ, SPICE_TEST_XYZ, SUBSET_TO_ID,
)


REFERENCE = (Path(__file__).resolve().parents[2] / "results/spice/k1_ep32"
             / "spice_full951k_seed0/split_manifest.json")
FIELDS = re.compile(rb'(?:^|\s)(config_type|smiles)=(?:"([^"]*)"|(\S+))')


def index_frames(db, path, part):
    digest = hashlib.sha256()
    ordinal = 0
    with path.open("rb") as stream:
        while True:
            start = stream.tell()
            line = stream.readline()
            if not line:
                break
            digest.update(line)
            if not line.strip():
                continue
            n = int(line)
            header = stream.readline()
            digest.update(header)
            fields = {key: (quoted or plain).decode() for key, quoted, plain in FIELDS.findall(header)}
            subset = fields.get(b"config_type")
            if n <= 0 or subset not in SUBSET_TO_ID:
                raise ValueError(f"{path} frame {ordinal}: invalid atom count or subset {subset!r}")
            counts = Counter()
            geom = hashlib.sha256()
            for _ in range(n):
                row = stream.readline()
                digest.update(row)
                columns = row.split()
                if len(columns) < 7:
                    raise ValueError(f"{path} frame {ordinal}: incomplete XYZ row")
                symbol = columns[0].decode()
                if symbol not in SPICE_ELEMENT_SYMBOLS:
                    raise ValueError(f"Unknown element {symbol!r}")
                counts[symbol] += 1
                # Compare only the ordered species and coordinates, excluding labels.
                geom.update(b" ".join(columns[:4]) + b"\n")
            composition = [counts[s] for s in SPICE_ELEMENT_SYMBOLS]
            db.execute("INSERT INTO frames VALUES (?,?,?,?,?,?,?,?,?)",
                       (part, ordinal, start, stream.tell() - start, n, subset,
                        fields.get(b"smiles", subset), json.dumps(composition), geom.hexdigest()))
            ordinal += 1
            if ordinal % 100000 == 0:
                print(f"{part}: indexed {ordinal:,} frames", flush=True)
        if not ordinal:
            raise ValueError(f"No frames in {path}")
        return {"path": path.name, "bytes": stream.tell(), "sha256": digest.hexdigest()}


def build_index(root, sources):
    target = root / SPICE_INDEX_SQLITE
    if target.exists():
        raise FileExistsError(f"Index already exists at {target}. Use a fresh data directory to rebuild.")
    with tempfile.TemporaryDirectory(dir=root) as directory:
        temp = Path(directory) / target.name
        with closing(sqlite3.connect(temp)) as db, db:
            db.execute("""CREATE TABLE frames (
                part TEXT, ordinal INTEGER, offset INTEGER, length INTEGER, n_atoms INTEGER,
                subset TEXT, molecule TEXT, counts TEXT, geometry TEXT, PRIMARY KEY(part, ordinal))""")
            db.execute("CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT)")
            for part, filename in (("train", SPICE_TRAIN_XYZ), ("test", SPICE_TEST_XYZ)):
                path = root / filename
                if path.stat().st_size != sources[part]["bytes"] or index_frames(db, path, part) != sources[part]:
                    raise ValueError(f"Source differs from the recorded SPICE-MACE-OFF archive: {path}")
            db.execute("INSERT INTO metadata VALUES ('manifest', ?)", (json.dumps({"sources": sources}),))
        # A concurrent run must never replace a completed index.
        target.hardlink_to(temp)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_SPICE_DATA_ROOT)
    args = parser.parse_args()
    print(build_index(args.data_root, json.loads(REFERENCE.read_text())["source_manifest"]))

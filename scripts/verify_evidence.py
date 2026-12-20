"""Verify the released evidence tables against their recorded SHA256 digests."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((root / "evidence/evidence_manifest.json").read_text())
    tables = manifest["released_tables"]
    for item in tables:
        path = root / item["path"]
        if root not in path.resolve().parents:
            raise ValueError("Evidence path leaves the repository")
        content = path.read_bytes()
        if (
            len(content) != item["bytes"]
            or hashlib.sha256(content).hexdigest() != item["sha256"]
        ):
            raise ValueError(f"Evidence digest mismatch: {item['path']}")
    print(f"Verified {len(tables)} evidence tables.")


if __name__ == "__main__":
    main()

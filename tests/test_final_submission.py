"""Check the map manifest and CSV boundary through the released command."""

import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "build_final_submission.py"
spec = importlib.util.spec_from_file_location("final_recipe", SCRIPT)
recipe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(recipe)


def test_final_submission_cli_and_digest_rejection(tmp_path):
    maps = np.zeros((1, 4, 128, 800), dtype=np.float32)
    maps[0, 0, 10:20, 30:50] = 0.9
    path = tmp_path / "map.npy"
    np.save(path, maps)
    entry = {
        "path": path.name,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "image_ids": ["test_image"],
    }
    manifest = {
        "image_ids": ["test_image"],
        "maps": {name: dict(entry) for name in recipe.MAP_NAMES},
    }
    manifest_path = tmp_path / "maps.json"
    manifest_path.write_text(json.dumps(manifest))
    template = tmp_path / "template.csv"
    with template.open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=["ID", "image_id", "defect_type", "mask_rle"]
        )
        writer.writeheader()
        writer.writerows(
            {
                "ID": i + 1,
                "image_id": "test_image",
                "defect_type": "defect_" + c,
                "mask_rle": " ",
            }
            for i, c in enumerate("abcd")
        )
    output = tmp_path / "submission.csv"
    command = [
        sys.executable,
        str(SCRIPT),
        "--manifest",
        str(manifest_path),
        "--template",
        str(template),
        "--output",
        str(output),
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    with output.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 4
    assert rows[0]["mask_rle"] == " ".join(
        f"{column * 128 + 11} 10" for column in range(30, 50)
    )
    assert [row["mask_rle"] for row in rows[1:]] == [" ", " ", " "]
    assert json.loads(result.stdout)["rows"] == 4
    manifest["maps"]["cnx0"]["sha256"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest))
    rejected_output = tmp_path / "rejected.csv"
    command[-1] = str(rejected_output)
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode != 0
    assert "Map digest differs for cnx0" in result.stderr
    assert not rejected_output.exists()

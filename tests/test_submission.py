import csv
import pytest
from src.predict import validate_submission


def test_complete_submission_and_reject_bad_rle(tmp_path):
    template = tmp_path / "template.csv"
    output = tmp_path / "submission.csv"
    rows = [
        dict(
            ID=str(i * 4 + c + 1),
            image_id=f"test{i:04d}",
            defect_type=f"defect_{suffix}",
            mask_rle=" ",
        )
        for i in range(3000)
        for c, suffix in enumerate("abcd")
    ]

    def write(path):
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(
                handle, fieldnames=["ID", "image_id", "defect_type", "mask_rle"]
            )
            writer.writeheader()
            writer.writerows(rows)

    write(template)
    write(output)
    assert validate_submission(output, template)["lines"] == 12001
    rows[-1]["mask_rle"] = ""
    write(output)
    with pytest.raises(ValueError, match="invalid missing RLE"):
        validate_submission(output, template)
    rows[-1]["mask_rle"] = "102400 2"
    write(output)
    with pytest.raises(ValueError):
        validate_submission(output, template)

import csv

import pytest
from PIL import Image

from dr_grading.data import FundusDataset, ManifestError, build_transform
from dr_grading.engine import ensure_disjoint_splits


def write_manifest(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=("image", "label"))
        writer.writeheader()
        writer.writerows(rows)


def test_dataset_reads_relative_image(tmp_path):
    image_path = tmp_path / "sample.png"
    Image.new("RGB", (32, 32), "red").save(image_path)
    manifest = tmp_path / "data.csv"
    write_manifest(manifest, [{"image": "sample.png", "label": 2}])

    dataset = FundusDataset(
        tmp_path, manifest, build_transform(32, training=False)
    )
    image, label, name = dataset[0]

    assert image.shape == (3, 32, 32)
    assert label == 2
    assert name == "sample.png"


def test_dataset_rejects_absolute_paths(tmp_path):
    image_path = tmp_path / "sample.png"
    Image.new("RGB", (32, 32), "red").save(image_path)
    manifest = tmp_path / "data.csv"
    write_manifest(manifest, [{"image": str(image_path), "label": 0}])

    with pytest.raises(ManifestError, match="relative"):
        FundusDataset(tmp_path, manifest)


def test_dataset_rejects_invalid_class(tmp_path):
    manifest = tmp_path / "data.csv"
    write_manifest(manifest, [{"image": "sample.png", "label": 5}])

    with pytest.raises(ManifestError, match="between 0 and 4"):
        FundusDataset(tmp_path, manifest, require_files=False)


def test_split_overlap_is_rejected(tmp_path):
    image_path = tmp_path / "sample.png"
    Image.new("RGB", (32, 32), "red").save(image_path)
    manifest = tmp_path / "data.csv"
    write_manifest(manifest, [{"image": "sample.png", "label": 0}])
    dataset = FundusDataset(tmp_path, manifest)

    with pytest.raises(ValueError, match="overlap"):
        ensure_disjoint_splits(dataset, dataset)

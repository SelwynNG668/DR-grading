"""Dataset loading and image preprocessing."""

from __future__ import annotations

import csv
from collections.abc import Callable
from pathlib import Path

from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset
from torchvision import transforms

from . import CLASS_NAMES

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class ManifestError(ValueError):
    """Raised when a dataset manifest is malformed."""


class FundusDataset(Dataset[tuple[Tensor, int, str]]):
    """Load fundus images from a CSV manifest.

    The CSV must contain ``image`` and ``label`` columns. Image paths are
    resolved relative to ``data_root``.
    """

    def __init__(
        self,
        data_root: str | Path,
        manifest: str | Path,
        transform: Callable | None = None,
        *,
        require_files: bool = True,
    ) -> None:
        self.data_root = Path(data_root).expanduser().resolve()
        self.manifest = Path(manifest).expanduser().resolve()
        self.transform = transform
        self.samples = self._read_manifest(require_files=require_files)

    def _read_manifest(self, *, require_files: bool) -> list[tuple[Path, int, str]]:
        if not self.manifest.is_file():
            raise FileNotFoundError(f"Manifest not found: {self.manifest}")

        samples: list[tuple[Path, int, str]] = []
        with self.manifest.open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames or not {"image", "label"}.issubset(reader.fieldnames):
                raise ManifestError("Manifest must contain 'image' and 'label' columns.")

            for row_number, row in enumerate(reader, start=2):
                image_value = (row.get("image") or "").strip()
                label_value = (row.get("label") or "").strip()
                if not image_value or not label_value:
                    raise ManifestError(f"Row {row_number}: image and label are required.")

                relative_path = Path(image_value)
                if relative_path.is_absolute():
                    raise ManifestError(
                        f"Row {row_number}: use a path relative to data_root, not an absolute path."
                    )

                try:
                    label = int(label_value)
                except ValueError as exc:
                    raise ManifestError(f"Row {row_number}: label must be an integer.") from exc
                if label not in range(len(CLASS_NAMES)):
                    raise ManifestError(f"Row {row_number}: label must be between 0 and 4.")

                image_path = (self.data_root / relative_path).resolve()
                try:
                    image_path.relative_to(self.data_root)
                except ValueError as exc:
                    raise ManifestError(
                        f"Row {row_number}: image path escapes data_root."
                    ) from exc
                if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                    raise ManifestError(f"Row {row_number}: unsupported image type.")
                if require_files and not image_path.is_file():
                    raise FileNotFoundError(f"Row {row_number}: image not found: {image_path}")
                samples.append((image_path, label, image_value))

        if not samples:
            raise ManifestError("Manifest contains no samples.")
        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[Tensor, int, str]:
        image_path, label, relative_path = self.samples[index]
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, label, relative_path


def build_transform(image_size: int, *, training: bool) -> transforms.Compose:
    """Create standard ImageNet-compatible fundus preprocessing."""

    if image_size < 32:
        raise ValueError("image_size must be at least 32.")

    operations: list[Callable] = [transforms.Resize((image_size, image_size))]
    if training:
        operations.extend(
            [
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(),
                transforms.RandomRotation(15),
                transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
            ]
        )
    operations.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    return transforms.Compose(operations)


def discover_images(path: str | Path) -> list[Path]:
    """Return supported images from one file or directory."""

    target = Path(path).expanduser().resolve()
    if target.is_file():
        if target.suffix.lower() not in IMAGE_EXTENSIONS:
            raise ValueError(f"Unsupported image type: {target.suffix}")
        return [target]
    if not target.is_dir():
        raise FileNotFoundError(f"Input does not exist: {target}")
    images = sorted(
        item
        for item in target.rglob("*")
        if item.is_file() and item.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not images:
        raise ValueError(f"No supported images found in: {target}")
    return images

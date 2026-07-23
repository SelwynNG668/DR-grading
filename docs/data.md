# Data preparation and privacy

## Manifest contract

Every manifest is a UTF-8 CSV with two required columns:

```csv
image,label
images/example_001.jpg,0
images/example_002.jpg,4
```

- `image` is a path relative to `--data-root`.
- `label` is an integer from 0 through 4.
- Supported image extensions are JPG, JPEG, PNG, BMP, TIFF, and TIF.
- Empty manifests, missing files, absolute paths, and paths escaping the data
  root are rejected.

Training requires at least one sample from every class so that class-balanced
loss weights can be computed.

## Recommended split practice

- Split by patient, not by image, to avoid the same patient appearing in
  training and validation.
- Keep a final test set untouched until model selection is complete.
- Record the split seed and dataset version.
- Report per-class sample counts and metrics, not accuracy alone.

## Privacy and licensing

This repository does not grant permission to use or redistribute any medical
dataset.

Before processing data:

1. confirm the dataset license or institutional authorization;
2. remove direct identifiers and identifying metadata;
3. avoid patient identifiers in filenames and CSV files;
4. keep images and manifests out of Git;
5. follow applicable ethics approval, consent, retention, and access-control
   requirements.

The included `.gitignore` excludes `data/`, but it is still the operator's
responsibility to inspect every commit before publication.

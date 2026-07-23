# DR Grading

A clean PyTorch baseline for grading diabetic retinopathy (DR) from color
fundus photographs into five classes.

> [!IMPORTANT]
> This project is for research and education only. It is not a medical device
> and must not be used for diagnosis, treatment, or autonomous clinical
> decision-making.

## What it does

The model accepts a color fundus image and predicts one of the five
International Clinical Diabetic Retinopathy (ICDR) severity levels:

| Label | Class |
| ---: | --- |
| 0 | No DR |
| 1 | Mild |
| 2 | Moderate |
| 3 | Severe |
| 4 | Proliferative DR |

The baseline uses an ImageNet-pretrained ResNet-18 or ResNet-50 with a
five-class output layer. It includes class-balanced training, validation
metrics, checkpointing, folder inference, and Grad-CAM explanations.

## Repository layout

```text
DR-grading/
├── src/dr_grading/       # Layered Python library and command-line programs
├── scripts/              # Synthetic smoke-test data generator
├── tests/                # Unit tests
├── docs/                 # Data, model, and Chinese quick-start docs
├── pyproject.toml        # Package metadata and dependencies
└── requirements.txt      # Minimal runtime dependencies
```

The repository intentionally does not contain patient data, pretrained
checkpoints, hospital integrations, or credentials.

The internal modules separate data access, models, training orchestration,
inference, explainability, and command-line adapters. See
[docs/architecture.md](docs/architecture.md) before extending the project.

## Installation

Python 3.10 or newer is required. A CUDA GPU is recommended for real training,
but CPU and Apple Silicon MPS are supported.

```bash
git clone https://github.com/YOUR_USERNAME/DR-grading.git
cd DR-grading

python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -e .
```

For development:

```bash
python -m pip install -e ".[dev]"
pytest
ruff check .
```

## Data format

Use data you are legally permitted to process. Keep images outside Git:

```text
data/my_dataset/
├── images/
│   ├── patient_0001.jpg
│   └── patient_0002.jpg
├── train.csv
└── val.csv
```

Each CSV uses paths relative to `--data-root`:

```csv
image,label
images/patient_0001.jpg,0
images/patient_0002.jpg,3
```

See [docs/data.md](docs/data.md) for validation rules and privacy guidance.

## Train

```bash
dr-train \
  --data-root data/my_dataset \
  --train-csv data/my_dataset/train.csv \
  --val-csv data/my_dataset/val.csv \
  --output-dir runs/resnet18 \
  --arch resnet18 \
  --image-size 224 \
  --epochs 30 \
  --batch-size 16 \
  --device auto
```

The first run downloads the official ImageNet weights used by torchvision.
Use `--weights none` for offline testing. Training writes:

```text
runs/resnet18/
├── best.pt       # Best validation macro recall
├── last.pt       # Latest epoch, including optimizer state
├── history.json  # Per-epoch metrics
└── run.json      # Arguments, device, duration, and best score
```

## Evaluate

```bash
dr-evaluate \
  --checkpoint runs/resnet18/best.pt \
  --data-root data/my_dataset \
  --csv data/my_dataset/val.csv
```

Reported metrics include accuracy, macro recall, macro F1, quadratic weighted
Kappa, and per-class recall. Macro recall is used for model selection because
DR datasets are commonly class-imbalanced.

## Predict

One image:

```bash
dr-predict \
  --checkpoint runs/resnet18/best.pt \
  --input path/to/fundus.jpg
```

A directory, saved as CSV:

```bash
dr-predict \
  --checkpoint runs/resnet18/best.pt \
  --input path/to/images \
  --output outputs/predictions.csv \
  --top-k 3
```

## Explain with Grad-CAM

```bash
dr-explain \
  --checkpoint runs/resnet18/best.pt \
  --image path/to/fundus.jpg \
  --output outputs/gradcam.png
```

Grad-CAM is a qualitative debugging aid. A highlighted region is not a
segmentation mask or clinical lesion annotation.

## Python API

The command-line programs are thin adapters around importable APIs. For
example, another application can start a training run without invoking a
subprocess:

```python
from pathlib import Path

from dr_grading.training import TrainingConfig, train_model

summary = train_model(
    TrainingConfig(
        data_root=Path("data/my_dataset"),
        train_manifest=Path("data/my_dataset/train.csv"),
        val_manifest=Path("data/my_dataset/val.csv"),
        output_dir=Path("runs/resnet18"),
    )
)
print(summary.best_macro_recall)
```

## Smoke test without medical data

The generated images are synthetic shapes and are useful only for verifying
that the pipeline runs:

```bash
python scripts/create_demo_data.py --output data/demo

dr-train \
  --data-root data/demo \
  --train-csv data/demo/train.csv \
  --val-csv data/demo/val.csv \
  --output-dir runs/smoke \
  --image-size 64 \
  --epochs 1 \
  --batch-size 5 \
  --workers 0 \
  --weights none \
  --device cpu
```

## Reproducibility and limitations

- The default random seed is `42`.
- Results depend on the dataset split, image quality, hardware, and PyTorch
  version.
- This repository provides code, not published benchmark weights.
- The five classes must use the label mapping shown above.
- Dataset shift across cameras, populations, and clinical sites can materially
  reduce performance.
- Predictions require independent clinical validation before any real-world
  study.

More details are in [docs/model-card.md](docs/model-card.md). Chinese setup
instructions are in [docs/quickstart-zh.md](docs/quickstart-zh.md).

## License

Code in this repository is released under the [MIT License](LICENSE).
Datasets, images, and checkpoints are not covered by this license.

# Architecture

The package uses a small layered design so model research, automation, and
future user interfaces can share the same implementation.

## Module responsibilities

```text
CLI adapters
train.py  evaluate.py  predict.py  explain.py
    │          │           │           │
    ▼          ▼           ▼           ▼
training.py  engine.py  inference.py  explainability.py
    │          │           │           │
    └──────────┴─────┬─────┴───────────┘
                     ▼
       data.py  model.py  checkpoint.py
                     │
                     ▼
          metrics.py  runtime.py
```

### Stable domain modules

- `data.py`: manifest validation, image loading, transforms, image discovery.
- `model.py`: model configuration and model construction.
- `metrics.py`: classification metrics independent of the CLI.
- `checkpoint.py`: versioned checkpoint serialization and loading.
- `runtime.py`: device selection, deterministic seeds, and JSON writing.

### Application services

- `engine.py`: one reusable training/evaluation epoch, class weights, and
  train/validation split validation.
- `training.py`: `TrainingConfig`, run orchestration, optimizer/scheduler
  setup, checkpoints, history, and `TrainingSummary`.
- `inference.py`: structured `Prediction` objects, batch prediction, and CSV
  output.
- `explainability.py`: Grad-CAM calculation and heatmap rendering.

### CLI adapters

`train.py`, `evaluate.py`, `predict.py`, and `explain.py` contain argument
parsers and presentation only. Their console entry points remain `dr-train`,
`dr-evaluate`, `dr-predict`, and `dr-explain`.

## Extension guidelines

### Add a model

1. Add its construction logic and configuration validation to `model.py`.
2. Keep the model output contract as `[batch, 5]` logits.
3. Add a shape and checkpoint round-trip test.
4. Update Grad-CAM layer selection when the architecture is convolutional.

### Add a dataset

1. Keep the manifest contract in `data.py`.
2. Add preprocessing as a separate callable rather than branching in the CLI.
3. Preserve patient-level split isolation.
4. Never add patient data or private identifiers to tests.

### Add an API or interface

Import `train_model`, `predict_images`, or `grad_cam` directly. Do not execute
CLI commands in a subprocess unless process isolation is explicitly required.

### Change scientific behavior

Separate algorithm changes from refactoring. Record the seed, dataset version,
configuration, and before/after metrics, then update the model card.

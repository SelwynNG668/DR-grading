# Model card

## Intended use

This repository provides a reproducible research baseline for five-class
diabetic retinopathy grading from color fundus photographs.

Appropriate uses include:

- education and software testing;
- baseline experiments on lawfully obtained research datasets;
- comparison of preprocessing, augmentation, and training strategies;
- qualitative investigation with Grad-CAM.

It is not intended for clinical diagnosis, screening, triage, treatment, or
autonomous decision-making.

## Architecture

- Backbone: torchvision ResNet-18 or ResNet-50.
- Initialization: optional ImageNet pretrained weights.
- Input: RGB image resized to a configurable square resolution.
- Output: logits for exactly five classes.
- Objective: class-weighted cross-entropy.
- Model selection: validation macro recall.

## Metrics

The evaluation command reports:

- accuracy;
- macro recall;
- macro F1;
- quadratic weighted Cohen's Kappa;
- recall for each class.

Metrics should be accompanied by class counts, confidence intervals, dataset
provenance, and an external validation study for any scientific claim.

## Known limitations

- Resizing to a square can distort the original field of view.
- ImageNet normalization is a general baseline, not a fundus-specific
  preprocessing standard.
- Rare grades may remain difficult despite class-weighted loss.
- Camera, site, population, image-quality, and labeling shifts can reduce
  performance.
- Grad-CAM does not identify a causal lesion and is not a segmentation method.
- No trained checkpoint or benchmark claim is included in this repository.

## Safety

Treat model outputs as experimental data. Do not expose patient data through
logs, filenames, examples, issue reports, or public checkpoints. PyTorch
checkpoints can contain executable serialized objects; load only checkpoints
from a trusted source.

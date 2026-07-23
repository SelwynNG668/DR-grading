# Public release checklist

## Included

- ResNet-18 and ResNet-50 five-class model construction;
- CSV-based dataset validation and ImageNet-compatible preprocessing;
- class-balanced training and validation;
- accuracy, macro recall, macro F1, quadratic Kappa, and per-class recall;
- versioned checkpoints, single/folder prediction, and Grad-CAM;
- synthetic pipeline test generator;
- unit tests, lint configuration, and GitHub Actions CI;
- English README, Chinese quick start, data guidance, and model card.

## Intentionally excluded

- patient images and identifiers;
- hospital system integrations or data-collection scripts;
- credentials, hostnames, private URLs, and personal filesystem paths;
- third-party datasets and annotations;
- trained checkpoints and unverified benchmark claims;
- old MMDetection, rib-fracture, and unrelated experiment code;
- logs, caches, virtual environments, build artifacts, and binary outputs.

## Before publishing

1. Replace `YOUR_USERNAME` in clone examples after creating the repository.
2. Review the staged Git file list.
3. Run `ruff check .` and `pytest`.
4. Run the synthetic smoke test in the README.
5. Scan the complete Git history for secrets and private paths.
6. Confirm the repository visibility and license.
7. Do not upload externally until the owner explicitly approves publication.

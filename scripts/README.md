# Training adapters

Provider-specific launch adapters stay here; the reusable model, dataset,
training, and evaluation logic stays in `src/canopy/`.

[`modal_training.py`](modal_training.py) is a thin Modal runner. It uses the
locked project environment, adds the existing `canopy` source to the image,
mounts a persistent Modal Volume, and calls the same `train_model` and
`evaluate_checkpoint` functions used by the local CLI. It does not duplicate
the training loop or add Modal to Canopy's default runtime dependencies.

See the [cloud training plan](../docs/CLOUD_TRAINING.md) for volume setup,
commands, resume behavior, and the Modal/EC2 trade-off.

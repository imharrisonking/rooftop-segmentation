# Training-engine structure: source review

**Reviewed:** 2026-12-09

**Scope:** Canopy's `src/canopy/training/engine.py`, the WeatherNext repository supplied in the discussion, and the TorchVision segmentation training reference.

## Summary

Canopy's engine is doing several cohesive but distinct jobs in one module: training orchestration, run/provenance creation, checkpoint/resume handling, and optional AWS S3 syncing. The S3 CLI integration is the clearest separation issue: it makes the reusable training engine aware of a provider-specific command and destination. WeatherNext is useful for studying model/predictor composition, but its public repository is primarily for running released models; its demo notebook illustrates loss and gradient computation rather than a complete training runner. TorchVision's segmentation reference is a closer example of a function-oriented training workflow.

## What the sources show

### WeatherNext

The [WeatherNext README](https://github.com/google-deepmind/weathernext#readme) describes pretrained WeatherNext models, forecast-data access, and a Colab quick start. It says full model training requires external ERA5 data. The [WN2 demo notebook](https://github.com/google-deepmind/weathernext/blob/main/docs/weathernext2/wn2_demo.ipynb) is mainly an inference and visualization walkthrough; its final “Train the model” cells compute a loss and gradients, but do not implement a multi-epoch optimizer/checkpoint workflow.

The model-facing [`fgn.py`](https://github.com/google-deepmind/weathernext/blob/main/weathernext/weathernext2/fgn.py) uses a `PredictorConfig` dataclass to assemble a predictor from constructors and wrappers, and a `Predictor` class for stateful model composition and prediction/loss behavior. This is an example of a class where the object represents a model concept, not a reason to put the training lifecycle in a `Trainer` class.

### TorchVision segmentation reference

The [TorchVision segmentation training script](https://github.com/pytorch/vision/blob/main/references/segmentation/train.py) keeps a runnable `main` that wires up datasets, model, optimizer, scheduler, and checkpoint/resume. It factors the recurring operations into named functions such as `train_one_epoch` and `evaluate`. The companion [`utils.py`](https://github.com/pytorch/vision/blob/main/references/segmentation/utils.py) contains reusable metrics, logging, and distributed helpers. It is a reference script rather than a mandate for production architecture, but it demonstrates that clear function seams can keep a training workflow readable without a large object hierarchy.

## Canopy review

`src/canopy/training/engine.py` currently combines:

- device selection, config loading, dataset setup, model/optimizer initialization, and the epoch loop;
- best-checkpoint selection, resumable optimizer/RNG state, and atomic file writes;
- run-directory creation and provenance/config records;
- optional AWS CLI discovery and `aws s3 sync` calls.

The public `train_model(...) -> Path` function is a useful high-level entry point, but its `s3_uri` argument and the private S3 helpers pull a provider concern into the reusable core. This is inconsistent with the intended Canopy/adapter split documented in [`docs/ARCHITECTURE.md`](../ARCHITECTURE.md): Canopy's training implementation should not require cloud storage. The existing generic `checkpoint_callback` already shows a narrower seam used by the Modal adapter to commit checkpoints.

## Recommendation for a future refactor

Treat this as a **maintainability task after the pilot/full-baseline evidence is recorded**, not a prerequisite for training. Preserve `train_model` as the small orchestration interface and keep the training algorithm function-oriented. Extract only modules with a cohesive responsibility and a useful interface, for example:

1. **Run artifacts/provenance:** create the run directory and write its source/resolved config and metadata.
2. **Checkpoints:** save/load best weights and resumable model/optimizer/RNG state.
3. **Storage adapters:** keep S3 CLI sync out of `src/canopy/training/`; when AWS issue #12 is implemented, put S3 behavior in its provider adapter and connect it through an explicit checkpoint/completion callback.

Avoid creating a `Trainer` class that only moves local variables into attributes, or a generic storage abstraction before a second concrete adapter needs it. Keep classes for genuinely stateful domain concepts (such as the model) and use typed dataclasses only where they simplify configuration/state handling. Any refactor should preserve the current CLI behavior, artifact layout, resume guarantees, and CPU/Modal smoke tests.

## Sources

- [WeatherNext repository README](https://github.com/google-deepmind/weathernext#readme)
- [WeatherNext 2 demo notebook](https://github.com/google-deepmind/weathernext/blob/main/docs/weathernext2/wn2_demo.ipynb)
- [WeatherNext FGN predictor](https://github.com/google-deepmind/weathernext/blob/main/weathernext/weathernext2/fgn.py)
- [TorchVision segmentation training reference](https://github.com/pytorch/vision/blob/main/references/segmentation/train.py)
- [TorchVision segmentation utilities](https://github.com/pytorch/vision/blob/main/references/segmentation/utils.py)
- Canopy [`engine.py`](../../src/canopy/training/engine.py) and [architecture manual](../ARCHITECTURE.md)

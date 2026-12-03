# Kept checkpoints

Policies for `Unitree-G1-Flat-WBC-ARM-Split` (G1 walking, height and arm tracking). Each folder holds one training run's best checkpoints, ONNX exports, training config and eval results. Its README describes the checkpoint format, inputs, outputs and the run's context.

| Folder | Role | Best checkpoint |
|---|---|---|
| `2026-11-18_00-55-10_HeightPoseStd` | Seed: best arm tracking (89.4% closed) | `model_321000` |
| `2026-11-27_20-56-36_GaitPalmIdle` | Fine-tune of the seed: higher foot clearance, upright torso, still hands | `model_334000` (arms), `model_345500` (gait) |

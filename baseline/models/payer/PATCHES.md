# Changes to the vendored code (vendor/)

`vendor/` holds unmodified copies of the authors' code, apart from the lines listed here. Each changed line carries a
`# PATCH(...)` comment that gives the original text. To list them: `grep -rn "PATCH(" vendor`.

Sources (both GPL-3.0, LICENSE files kept):

| folder | repository | commit |
|---|---|---|
| vendor/MedicalDataAugmentationTool/ | https://github.com/christianpayer/MedicalDataAugmentationTool | 34e3723397ac5b343f14ec0a8ee49f792e13aeca (2021-10-04) |
| vendor/verse2020/ | https://github.com/christianpayer/MedicalDataAugmentationTool-VerSe (folder verse2020/) | 51569f9680e34b0e6dd74bc33587204cf4b2afdf (2020-12-21) |

The repository keeps the same files in several places: training/, inference/ and verse2020/ each have a copy of
dataset.py and network.py; training/, inference/ and utils/ each have the two post-processing modules; and
training/, inference/ and pickle/ each have the two pickles. All copies are byte-identical, so each file appears
once in vendor/verse2020/:

- dataset.py and network.py, as in the repository;
- spine_localization_postprocessing.py and vertebrae_localization_postprocessing.py, from utils/;
- preprocess.py and reorient_prediction_to_reference.py, from other/ (for reference only: data.py does the same
  steps with SimpleITK, so itk is not needed);
- pickle/;
- training/ and inference/, holding the three main_*.py scripts of each.

Not copied: docker/ (with the authors' trained weights, which are not used), verse2020_dataset/ (their own
cross-validation setup), training/server_dataset_loop.py (the optional Pyro data server), other/preprocess_landmarks.py
and pickle/analyze_relative_landmarks.py.

## TensorFlow 2.2 -> 2.15 (`PATCH(tf2.15)`)

The code was written for TensorFlow 2.2. TensorFlow 2.15 is the last release whose `tf.keras` is Keras 2 (the code's
API). The patches below only follow API renames.

| file(s) | original | now |
|---|---|---|
| training/main_*.py, inference/main_*.py (6 files) | `from tensorflow.keras.mixed_precision import experimental as mixed_precision` | `from tensorflow.keras import mixed_precision` |
| same 6 files | `mixed_precision.set_policy(policy)` | `mixed_precision.set_global_policy(policy)` |
| training/main_*.py (3) | `LossScaleOptimizer(opt, loss_scale=tf.mixed_precision.experimental.DynamicLossScale(initial_loss_scale=X, increment_period=1000))` | `LossScaleOptimizer(opt, initial_scale=X, dynamic_growth_steps=1000)` (same X: 2^15, 8, 2^15) |
| training/main_*.py (3) | `loss_scale = self.optimizer.loss_scale()` | `loss_scale = self.optimizer.loss_scale` (a property now) |
| training/main_*.py (3) | `tf.keras.optimizers.Adam(...)` | `tf.keras.optimizers.legacy.Adam(...)`: TF 2.2's Adam (OptimizerV2) has this name since TF 2.11; same arguments (amsgrad as before) |

## numpy >= 1.24 (`PATCH(numpy>=1.24)`)

| file | original | now |
|---|---|---|
| MedicalDataAugmentationTool/utils/random.py | `values.astype(np.bool)` | `values.astype(bool)` (the alias was removed) |

## Not patched, changed from outside (training.py / test.py / data.py)

These are set on the authors' classes by subclassing or by setting attributes. The files themselves are not edited:

- training: fixed output folders without a timestamp, no Pyro data server (`use_pyro_dataset = False`), no test on
  val during training, no output or debug images, resume from the last checkpoint, and a stop when the job's time
  budget runs out. The gradient-norm moving average (the clipping threshold) is saved in the checkpoint.
- training and inference: the Dataset pads with -200 HU outside the scan instead of -1024 HU
  (`data.use_air_padding`): -200 HU is the air value of the prepared, clipped CT.
- inference: each network is restored once and checked against its checkpoint
  (`assert_existing_objects_matched`); no output images; image ids given per call.
- CPU only (smoke tests): float32 and channels_last, because TensorFlow's CPU Conv3D needs them.

# CelebA attribute CNN

Train a TensorFlow/Keras convolutional network to predict all 40 CelebA facial
attributes. The script reads CelebA's official train, validation, and test
partitions from the local dataset.

## Data layout

```text
Data/
├── Anno/list_attr_celeba.txt
├── img_align_celeba/
└── list_eval_partition.txt
```

TensorFlow 2.x and NumPy are required. From the repository root, run:

```bash
./venv/bin/python train_celeba.py --data-dir Data --epochs 20 --batch-size 64
```

Images are decoded and resized on demand by `tf.data`; the whole image set is
never materialized in memory. The three official splits share one dataset
source, with bounded parallel decoding and one prefetched batch to keep host
memory predictable.

Inputs are resized to 128×128 by default. Options such as `--image-size`,
`--batch-size`, `--epochs`, and `--output-dir` can be used to adjust the run.
The best checkpoint is selected by validation loss, and early stopping is
enabled. To smoke-test the pipeline on small subsets, pass limits such as
`--max-train-samples 32 --max-validation-samples 16 --max-test-samples 16`.

The default output directory is `artifacts/celeba/`. It contains the best
model (`celeba_cnn.keras`), training history (`training_history.csv`), overall
test metrics (`metrics.json`), and precision/recall/F1 for each attribute
(`per_attribute_metrics.csv`). The attribute metrics use a 0.5 probability
threshold; macro F1 and exact-match accuracy are included in `metrics.json`.

## Binary face-identity classifier

`train_face_identity.py` defines a second model that classifies one face image
as the target identity (`1`) or another face (`0`). It loads the saved CelebA
CNN, removes its 40-attribute output layer, and attaches a sigmoid output with
binary cross-entropy. The pretrained layers are frozen initially; use
`--fine-tune-last-block` to optionally fine-tune the final convolutional block
after training the new head.

The script uses one original `Face/` image for validation by default and splits
the other originals into training data before applying online augmentation.
It reads CelebA's official train/validation partitions as negative examples,
decodes images by batch, and uses bounded parallel decoding and one prefetched
batch. Validation metrics are necessarily very uncertain with only four
positive originals; augmented copies are not independent validation examples.
Collect more real positive images before relying on performance.

No identity training is run automatically. When ready, start it yourself with
conservative defaults:

```bash
./venv/bin/python train_face_identity.py \
  --base-model artifacts/celeba/celeba_cnn.keras \
  --face-dir Face --data-dir Data \
  --batch-size 16 --steps-per-epoch 100 --head-epochs 5
```

Add `--fine-tune-last-block` only if you want to run the optional second phase.
The default batch size, steps, and epochs can be reduced further to limit
resource use. Outputs are saved under `artifacts/face_identity/`; nothing is
written into `Data/` or `Face/`.

After you train a model, classify one image with:

```bash
./venv/bin/python train_face_identity.py \
  --model-path artifacts/face_identity/face_identity.keras \
  --predict-image path/to/face.jpg --threshold 0.5
```

The probability threshold is adjustable. The classifier expects one already
cropped/aligned face per image; it does not locate or crop faces in arbitrary
scenes.

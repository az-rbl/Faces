#!/usr/bin/env python3
"""Train or run a binary identity classifier initialized from the CelebA CNN."""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import tensorflow as tf


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}
PARTITION_NAMES = {"train": 0, "validation": 1}


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def probability(value: str) -> float:
    parsed = float(value)
    if not 0.0 <= parsed <= 1.0:
        raise argparse.ArgumentTypeError("must be between 0 and 1")
    return parsed


def collect_face_images(face_dir: Path) -> list[str]:
    if not face_dir.is_dir():
        raise FileNotFoundError(f"Positive image directory not found: {face_dir}")
    paths = sorted(
        str(path) for path in face_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if len(paths) < 2:
        raise ValueError(f"Need at least two positive images in {face_dir}")
    return paths


def read_negative_splits(data_dir: Path) -> tuple[list[str], list[str]]:
    image_dir = data_dir / "img_align_celeba"
    partition_path = data_dir / "list_eval_partition.txt"
    if not image_dir.is_dir():
        raise FileNotFoundError(f"CelebA image directory not found: {image_dir}")
    if not partition_path.is_file():
        raise FileNotFoundError(f"CelebA partition file not found: {partition_path}")

    negative_paths: dict[str, list[str]] = {name: [] for name in PARTITION_NAMES}
    seen = 0
    with partition_path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            fields = line.split()
            if len(fields) != 2:
                raise ValueError(f"Invalid partition entry on line {line_number}")
            filename, raw_partition = fields
            try:
                partition = int(raw_partition)
            except ValueError as error:
                raise ValueError(f"Invalid partition on line {line_number}") from error
            if partition == PARTITION_NAMES["train"]:
                negative_paths["train"].append(str(image_dir / filename))
                seen += 1
            elif partition == PARTITION_NAMES["validation"]:
                negative_paths["validation"].append(str(image_dir / filename))
                seen += 1

    if not negative_paths["train"] or not negative_paths["validation"]:
        raise ValueError(f"No CelebA train/validation images found in {partition_path}")
    for paths in negative_paths.values():
        for path in paths:
            if not Path(path).is_file():
                raise FileNotFoundError(f"CelebA partition image is missing: {path}")
    print(f"Loaded {seen:,} negative image paths (not image pixels) from CelebA splits")
    return negative_paths["train"], negative_paths["validation"]


def split_positive_images(
    positive_paths: list[str], validation_count: int, seed: int
) -> tuple[list[str], list[str]]:
    if validation_count <= 0 or validation_count >= len(positive_paths):
        raise ValueError("Validation positives must leave at least one training original")
    shuffled = positive_paths.copy()
    random.Random(seed).shuffle(shuffled)
    return shuffled[validation_count:], shuffled[:validation_count]


def build_augmentation() -> tf.keras.Sequential:
    return tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.025, fill_mode="reflect"),
            tf.keras.layers.RandomZoom(0.08, fill_mode="reflect"),
            tf.keras.layers.RandomTranslation(0.04, 0.04, fill_mode="reflect"),
            tf.keras.layers.RandomContrast(0.1),
        ],
        name="online_positive_augmentation",
    )


def decode_image(path: tf.Tensor, image_size: int) -> tf.Tensor:
    contents = tf.io.read_file(path)
    image = tf.io.decode_image(contents, channels=3, expand_animations=False)
    image.set_shape((None, None, 3))
    return tf.image.resize(image, (image_size, image_size), antialias=True)


def build_training_dataset(
    positive_paths: list[str],
    negative_paths: list[str],
    image_size: int,
    batch_size: int,
    seed: int,
    negative_buffer_size: int,
) -> tf.data.Dataset:
    if batch_size < 2:
        raise ValueError("batch_size must be at least 2")
    positive_batch_size = batch_size // 2
    negative_batch_size = batch_size - positive_batch_size
    augmentation = build_augmentation()

    positive = tf.data.Dataset.from_tensor_slices(positive_paths)
    positive = positive.shuffle(
        len(positive_paths), seed=seed, reshuffle_each_iteration=True
    ).repeat()

    def load_positive(path: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        image = decode_image(path, image_size)
        image = augmentation(image, training=True)
        return image, tf.constant(1.0, dtype=tf.float32)

    positive = positive.map(load_positive, num_parallel_calls=2).batch(
        positive_batch_size, drop_remainder=True
    )

    negative = tf.data.Dataset.from_tensor_slices(negative_paths)
    negative = negative.shuffle(
        min(len(negative_paths), negative_buffer_size),
        seed=seed,
        reshuffle_each_iteration=True,
    ).repeat()

    def load_negative(path: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        return decode_image(path, image_size), tf.constant(0.0, dtype=tf.float32)

    negative = negative.map(load_negative, num_parallel_calls=2).batch(
        negative_batch_size, drop_remainder=True
    )

    def combine_batches(
        positive_batch: tuple[tf.Tensor, tf.Tensor],
        negative_batch: tuple[tf.Tensor, tf.Tensor],
    ) -> tuple[tf.Tensor, tf.Tensor]:
        images = tf.concat((positive_batch[0], negative_batch[0]), axis=0)
        labels = tf.concat((positive_batch[1], negative_batch[1]), axis=0)
        order = tf.random.shuffle(tf.range(batch_size))
        return tf.gather(images, order), tf.gather(labels, order)

    return (
        tf.data.Dataset.zip((positive, negative))
        .map(combine_batches, num_parallel_calls=1)
        .prefetch(1)
    )


def build_validation_dataset(
    positive_paths: list[str],
    negative_paths: list[str],
    image_size: int,
    batch_size: int,
) -> tuple[tf.data.Dataset, list[str], np.ndarray]:
    if not positive_paths or not negative_paths:
        raise ValueError("Validation needs positive and negative original images")
    paths = positive_paths + negative_paths
    labels = np.concatenate(
        (
            np.ones(len(positive_paths), dtype=np.float32),
            np.zeros(len(negative_paths), dtype=np.float32),
        )
    )
    # Give each class half of the total validation loss, regardless of split size.
    weights = np.concatenate(
        (
            np.full(len(positive_paths), 0.5 / len(positive_paths), dtype=np.float32),
            np.full(len(negative_paths), 0.5 / len(negative_paths), dtype=np.float32),
        )
    )
    dataset = tf.data.Dataset.from_tensor_slices((paths, labels, weights))

    def load_validation(
        path: tf.Tensor, label: tf.Tensor, weight: tf.Tensor
    ) -> tuple[tf.Tensor, tf.Tensor, tf.Tensor]:
        return decode_image(path, image_size), label, weight

    dataset = dataset.map(load_validation, num_parallel_calls=2)
    return dataset.batch(batch_size).prefetch(1), paths, labels


def build_identity_model(
    base_model_path: Path,
) -> tuple[tf.keras.Model, tf.keras.Model, int]:
    if not base_model_path.is_file():
        raise FileNotFoundError(f"Pretrained CelebA model not found: {base_model_path}")
    pretrained = tf.keras.models.load_model(base_model_path, compile=False)
    if len(pretrained.input_shape) != 4 or pretrained.input_shape[-1] != 3:
        raise ValueError(f"Expected an RGB image model, got {pretrained.input_shape}")
    if pretrained.output_shape[-1] != 40:
        raise ValueError(f"Expected 40 CelebA outputs, got {pretrained.output_shape}")

    image_size = int(pretrained.input_shape[1])
    if pretrained.input_shape[2] != image_size:
        raise ValueError("Expected a square input from the pretrained CelebA model")
    if len(pretrained.layers) < 3 or not isinstance(
        pretrained.layers[-1], tf.keras.layers.Dense
    ):
        raise ValueError("Could not identify the pretrained model's final Dense layer")

    feature_extractor = tf.keras.Model(
        inputs=pretrained.input,
        outputs=pretrained.layers[-2].output,
        name="celeba_feature_extractor",
    )
    for layer in feature_extractor.layers:
        layer.trainable = False

    inputs = tf.keras.Input(shape=(image_size, image_size, 3), name="face")
    features = feature_extractor(inputs, training=False)
    outputs = tf.keras.layers.Dense(
        1, activation="sigmoid", name="target_identity"
    )(features)
    model = tf.keras.Model(inputs, outputs, name="face_identity_classifier")
    return model, feature_extractor, image_size


def unfreeze_last_block(feature_extractor: tf.keras.Model) -> str:
    convolution_indices = [
        index
        for index, layer in enumerate(feature_extractor.layers)
        if isinstance(layer, (tf.keras.layers.Conv2D, tf.keras.layers.SeparableConv2D))
    ]
    if not convolution_indices:
        raise ValueError("No convolutional block found in pretrained feature extractor")
    last_convolution = convolution_indices[-1]
    for index, layer in enumerate(feature_extractor.layers):
        layer.trainable = (
            index >= last_convolution
            and not isinstance(layer, tf.keras.layers.BatchNormalization)
        )
    return feature_extractor.layers[last_convolution].name


def compile_model(model: tf.keras.Model, learning_rate: float) -> None:
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=tf.keras.losses.BinaryCrossentropy(),
        metrics=[tf.keras.metrics.BinaryAccuracy(name="binary_accuracy")],
        weighted_metrics=[
            tf.keras.metrics.BinaryAccuracy(name="balanced_binary_accuracy")
        ],
        jit_compile=False,
    )


def prediction_metrics(
    model: tf.keras.Model,
    dataset: tf.data.Dataset,
    paths: list[str],
    labels: np.ndarray,
    threshold: float,
) -> dict[str, float | int]:
    probabilities = model.predict(dataset.map(lambda image, label, weight: image), verbose=0)
    predicted = probabilities.reshape(-1) >= threshold
    truth = labels.astype(bool)
    true_positive = int(np.logical_and(truth, predicted).sum())
    true_negative = int(np.logical_and(~truth, ~predicted).sum())
    false_positive = int(np.logical_and(~truth, predicted).sum())
    false_negative = int(np.logical_and(truth, ~predicted).sum())
    return {
        "threshold": threshold,
        "validation_images": len(paths),
        "true_positive": true_positive,
        "true_negative": true_negative,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "accuracy": float((true_positive + true_negative) / len(paths)),
        "positive_recall": float(
            true_positive / max(true_positive + false_negative, 1)
        ),
        "negative_recall": float(
            true_negative / max(true_negative + false_positive, 1)
        ),
    }


def train(args: argparse.Namespace) -> None:
    random.seed(args.seed)
    np.random.seed(args.seed)
    tf.keras.utils.set_random_seed(args.seed)
    for gpu in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(gpu, True)

    positive_paths = collect_face_images(args.face_dir)
    train_positive, validation_positive = split_positive_images(
        positive_paths, args.validation_positive_count, args.seed
    )
    train_negative, validation_negative = read_negative_splits(args.data_dir)
    validation_negative = validation_negative[: args.validation_negatives]
    if not validation_negative:
        raise ValueError("No negative validation images available")
    print(
        f"Positive originals: {len(train_positive)} train, "
        f"{len(validation_positive)} validation"
    )
    print(f"Negative originals: {len(train_negative):,} train, {len(validation_negative)} validation")

    model, feature_extractor, image_size = build_identity_model(args.base_model)
    print(f"Pretrained input size: {image_size}x{image_size}; batch size: {args.batch_size}")
    training_dataset = build_training_dataset(
        train_positive,
        train_negative,
        image_size,
        args.batch_size,
        args.seed,
        args.negative_buffer_size,
    )
    validation_dataset, validation_paths, validation_labels = build_validation_dataset(
        validation_positive,
        validation_negative,
        image_size,
        args.batch_size,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    final_model_path = args.output_dir / "face_identity.keras"
    stages = [
        (
            "head",
            args.head_epochs,
            args.head_learning_rate,
            args.output_dir / "head_best.keras",
        )
    ]
    if args.fine_tune_last_block:
        stages.append(
            (
                "fine_tune",
                args.fine_tune_epochs,
                args.fine_tune_learning_rate,
                args.output_dir / "fine_tune_best.keras",
            )
        )

    best_stage_path: Path | None = None
    best_validation_loss = float("inf")
    for stage_name, epochs, learning_rate, checkpoint_path in stages:
        if stage_name == "fine_tune":
            last_layer = unfreeze_last_block(feature_extractor)
            print(
                f"Fine-tuning from pretrained layer: {last_layer} "
                "(BatchNorm remains frozen)"
            )
        compile_model(model, learning_rate)
        callbacks = [
            tf.keras.callbacks.ModelCheckpoint(
                checkpoint_path,
                monitor="val_loss",
                save_best_only=True,
                mode="min",
            ),
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=args.patience,
                restore_best_weights=True,
                mode="min",
            ),
            tf.keras.callbacks.CSVLogger(
                args.output_dir / f"{stage_name}_history.csv"
            ),
        ]
        history = model.fit(
            training_dataset,
            validation_data=validation_dataset,
            epochs=epochs,
            steps_per_epoch=args.steps_per_epoch,
            callbacks=callbacks,
            verbose=1,
        )
        stage_loss = min(history.history["val_loss"])
        if stage_loss < best_validation_loss:
            best_validation_loss = stage_loss
            best_stage_path = checkpoint_path

    if best_stage_path is None:
        raise RuntimeError("Training completed without saving a best checkpoint")
    best_model = tf.keras.models.load_model(best_stage_path, compile=False)
    best_model.save(final_model_path)
    results = prediction_metrics(
        best_model,
        validation_dataset,
        validation_paths,
        validation_labels,
        args.threshold,
    )
    summary = {
        "model_path": str(final_model_path),
        "base_model": str(args.base_model),
        "input_size": [image_size, image_size],
        "positive_originals": {
            "train": len(train_positive),
            "validation": len(validation_positive),
        },
        "negative_validation_images": len(validation_negative),
        "validation_metrics": results,
        "warning": (
            "Validation uses very few independent positive photos. Augmentations are "
            "not independent identities; collect more real positive images before "
            "relying on deployment performance."
        ),
    }
    with (args.output_dir / "metrics.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)
    with (args.output_dir / "validation_predictions.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=("image", "label", "probability"))
        writer.writeheader()
        probabilities = best_model.predict(
            validation_dataset.map(lambda image, label, weight: image), verbose=0
        ).reshape(-1)
        for path, label, score in zip(
            validation_paths, validation_labels, probabilities, strict=True
        ):
            writer.writerow(
                {"image": path, "label": int(label), "probability": f"{score:.6f}"}
            )
    print(json.dumps(results, indent=2))
    print(f"Saved identity model and reports under {args.output_dir}")


def predict(args: argparse.Namespace) -> None:
    model_path = args.model_path
    if not model_path.is_file():
        raise FileNotFoundError(f"Trained identity model not found: {model_path}")
    if not args.predict_image.is_file():
        raise FileNotFoundError(f"Image to classify not found: {args.predict_image}")
    model = tf.keras.models.load_model(model_path, compile=False)
    image_size = int(model.input_shape[1])
    image = decode_image(tf.constant(str(args.predict_image)), image_size)
    score = float(model.predict(tf.expand_dims(image, 0), verbose=0)[0, 0])
    print(
        json.dumps(
            {
                "image": str(args.predict_image),
                "probability_target_identity": score,
                "threshold": args.threshold,
                "prediction": int(score >= args.threshold),
            },
            indent=2,
        )
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--face-dir", type=Path, default=Path("Face"))
    parser.add_argument("--data-dir", type=Path, default=Path("Data"))
    parser.add_argument(
        "--base-model", type=Path, default=Path("artifacts/celeba/celeba_cnn.keras")
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("artifacts/face_identity")
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path("artifacts/face_identity/face_identity.keras"),
        help="Trained binary model path used with --predict-image",
    )
    parser.add_argument("--validation-positive-count", type=positive_int, default=1)
    parser.add_argument("--validation-negatives", type=positive_int, default=256)
    parser.add_argument("--batch-size", type=positive_int, default=16)
    parser.add_argument("--steps-per-epoch", type=positive_int, default=100)
    parser.add_argument("--head-epochs", type=positive_int, default=5)
    parser.add_argument("--fine-tune-epochs", type=positive_int, default=3)
    parser.add_argument("--patience", type=positive_int, default=2)
    parser.add_argument("--negative-buffer-size", type=positive_int, default=10_000)
    parser.add_argument("--head-learning-rate", type=float, default=1e-3)
    parser.add_argument("--fine-tune-learning-rate", type=float, default=1e-5)
    parser.add_argument("--threshold", type=probability, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fine-tune-last-block", action="store_true")
    parser.add_argument(
        "--predict-image",
        type=Path,
        help="Classify one image using the saved binary model instead of training",
    )
    args = parser.parse_args()
    if args.head_learning_rate <= 0 or args.fine_tune_learning_rate <= 0:
        parser.error("learning rates must be positive")
    return args


def main() -> None:
    args = parse_args()
    if args.predict_image is not None:
        predict(args)
    else:
        train(args)


if __name__ == "__main__":
    main()

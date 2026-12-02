#!/usr/bin/env python3
"""Train a TensorFlow CNN to predict CelebA's 40 facial attributes."""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import tensorflow as tf


EXPECTED_ATTRIBUTE_COUNT = 40
EXPECTED_PARTITION_COUNTS = {0: 162_770, 1: 19_867, 2: 19_962}
PARTITION_NAMES = {0: "train", 1: "validation", 2: "test"}


def parse_positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def parse_optional_positive_int(value: str) -> int:
    parsed = parse_positive_int(value)
    return parsed


def read_attributes(path: Path) -> tuple[list[str], list[str], np.ndarray]:
    with path.open(encoding="utf-8") as file:
        try:
            declared_count = int(next(file).strip())
            attribute_names = next(file).split()
        except (StopIteration, ValueError) as error:
            raise ValueError(f"Invalid CelebA attribute file header: {path}") from error

        if len(attribute_names) != EXPECTED_ATTRIBUTE_COUNT:
            raise ValueError(
                f"Expected {EXPECTED_ATTRIBUTE_COUNT} attributes, "
                f"found {len(attribute_names)} in {path}"
            )

        filenames: list[str] = []
        targets: list[list[float]] = []
        for line_number, line in enumerate(file, start=3):
            fields = line.split()
            if len(fields) != EXPECTED_ATTRIBUTE_COUNT + 1:
                raise ValueError(
                    f"Expected a filename and {EXPECTED_ATTRIBUTE_COUNT} labels "
                    f"on line {line_number} of {path}"
                )
            try:
                values = [int(value) for value in fields[1:]]
            except ValueError as error:
                raise ValueError(f"Invalid label on line {line_number} of {path}") from error
            if any(value not in (-1, 1) for value in values):
                raise ValueError(f"Labels must be -1 or 1 on line {line_number} of {path}")
            filenames.append(fields[0])
            targets.append([float(value == 1) for value in values])

    if len(filenames) != declared_count:
        raise ValueError(
            f"Header declares {declared_count} images, found {len(filenames)} in {path}"
        )
    if len(set(filenames)) != len(filenames):
        raise ValueError(f"Duplicate image filenames found in {path}")
    return filenames, attribute_names, np.asarray(targets, dtype=np.float32)


def read_partitions(path: Path, filename_to_index: dict[str, int]) -> np.ndarray:
    partitions = np.full(len(filename_to_index), -1, dtype=np.int8)
    seen: set[str] = set()
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            fields = line.split()
            if len(fields) != 2:
                raise ValueError(f"Invalid partition entry on line {line_number} of {path}")
            filename, raw_partition = fields
            if filename in seen:
                raise ValueError(f"Duplicate partition entry for {filename}")
            seen.add(filename)
            if filename not in filename_to_index:
                raise ValueError(f"{filename} has a partition but no attribute labels")
            try:
                partition = int(raw_partition)
            except ValueError as error:
                raise ValueError(
                    f"Invalid partition value on line {line_number} of {path}"
                ) from error
            if partition not in PARTITION_NAMES:
                raise ValueError(f"Unknown partition {partition} for {filename}")
            partitions[filename_to_index[filename]] = partition

    if len(seen) != len(filename_to_index):
        missing_count = len(filename_to_index) - len(seen)
        raise ValueError(f"{missing_count} labelled images are missing from {path}")
    for partition, expected_count in EXPECTED_PARTITION_COUNTS.items():
        actual_count = int(np.count_nonzero(partitions == partition))
        if actual_count != expected_count:
            raise ValueError(
                f"Expected {expected_count} {PARTITION_NAMES[partition]} images, "
                f"found {actual_count}"
            )
    return partitions


def load_celeba(
    data_dir: Path,
) -> tuple[list[str], list[str], np.ndarray, np.ndarray]:
    image_dir = data_dir / "img_align_celeba"
    annotation_path = data_dir / "Anno" / "list_attr_celeba.txt"
    partition_path = data_dir / "list_eval_partition.txt"
    for required_path in (image_dir, annotation_path, partition_path):
        if not required_path.exists():
            raise FileNotFoundError(f"Required CelebA data path not found: {required_path}")

    filenames, attribute_names, labels = read_attributes(annotation_path)
    filename_to_index = {filename: index for index, filename in enumerate(filenames)}
    partitions = read_partitions(partition_path, filename_to_index)

    missing_images = [name for name in filenames if not (image_dir / name).is_file()]
    if missing_images:
        raise FileNotFoundError(
            f"{len(missing_images)} annotated image files are missing; "
            f"first missing file: {image_dir / missing_images[0]}"
        )
    image_paths = [str(image_dir / filename) for filename in filenames]
    return image_paths, attribute_names, labels, partitions


def make_dataset(
    source: tf.data.Dataset,
    partition: int,
    image_size: int,
    batch_size: int,
    shuffle: bool,
    seed: int,
    sample_limit: int | None,
) -> tf.data.Dataset:
    dataset = source.filter(
        lambda path, target, split: tf.equal(split, tf.cast(partition, split.dtype))
    )
    if sample_limit is not None:
        dataset = dataset.take(sample_limit)
    sample_count = min(
        sample_limit or EXPECTED_PARTITION_COUNTS[partition],
        EXPECTED_PARTITION_COUNTS[partition],
    )
    dataset = dataset.apply(tf.data.experimental.assert_cardinality(sample_count))
    if shuffle:
        dataset = dataset.shuffle(
            min(sample_limit or EXPECTED_PARTITION_COUNTS[partition], 10_000),
            seed=seed,
            reshuffle_each_iteration=True,
        )

    def decode_and_resize(
        path: tf.Tensor, target: tf.Tensor, split: tf.Tensor
    ) -> tuple[tf.Tensor, tf.Tensor]:
        image = tf.io.decode_jpeg(tf.io.read_file(path), channels=3)
        image = tf.image.resize(image, (image_size, image_size), antialias=True)
        return image, target

    return (
        dataset.map(
            decode_and_resize,
            num_parallel_calls=2,
            deterministic=not shuffle,
        )
        .batch(batch_size)
        .prefetch(1)
    )


def build_model(image_size: int, attribute_count: int) -> tf.keras.Model:
    inputs = tf.keras.Input(shape=(image_size, image_size, 3), name="image")
    x = tf.keras.layers.Rescaling(1.0 / 255)(inputs)
    for filters in (32, 64):
        x = tf.keras.layers.SeparableConv2D(
            filters, kernel_size=3, padding="same", use_bias=False
        )(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Activation("relu")(x)
        x = tf.keras.layers.MaxPooling2D()(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(256, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.4)(x)
    outputs = tf.keras.layers.Dense(attribute_count, activation="sigmoid", name="attributes")(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="celeba_attribute_cnn")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(),
        loss=tf.keras.losses.BinaryCrossentropy(),
        metrics=[tf.keras.metrics.BinaryAccuracy(name="binary_accuracy")],
        jit_compile=False,
    )
    return model


def calculate_attribute_metrics(
    model: tf.keras.Model,
    dataset: tf.data.Dataset,
    labels: np.ndarray,
    indices: list[int],
    attribute_names: list[str],
    output_dir: Path,
) -> dict[str, float]:
    probabilities = model.predict(dataset, verbose=1)
    truth = labels[indices].astype(bool)
    predicted = probabilities >= 0.5
    true_positive = np.logical_and(truth, predicted).sum(axis=0)
    false_positive = np.logical_and(~truth, predicted).sum(axis=0)
    false_negative = np.logical_and(truth, ~predicted).sum(axis=0)
    precision = np.divide(
        true_positive,
        true_positive + false_positive,
        out=np.zeros_like(true_positive, dtype=np.float64),
        where=(true_positive + false_positive) != 0,
    )
    recall = np.divide(
        true_positive,
        true_positive + false_negative,
        out=np.zeros_like(true_positive, dtype=np.float64),
        where=(true_positive + false_negative) != 0,
    )
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(precision),
        where=(precision + recall) != 0,
    )

    per_attribute_path = output_dir / "per_attribute_metrics.csv"
    with per_attribute_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file, fieldnames=("attribute", "precision", "recall", "f1", "positive_count")
        )
        writer.writeheader()
        for index, name in enumerate(attribute_names):
            writer.writerow(
                {
                    "attribute": name,
                    "precision": f"{precision[index]:.6f}",
                    "recall": f"{recall[index]:.6f}",
                    "f1": f"{f1[index]:.6f}",
                    "positive_count": int(truth[:, index].sum()),
                }
            )
    return {
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "exact_match_accuracy": float(np.all(predicted == truth, axis=1).mean()),
    }


def limit_indices(indices: np.ndarray, limit: int | None) -> np.ndarray:
    return indices if limit is None else indices[:limit]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("Data"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/celeba"))
    parser.add_argument("--image-size", type=parse_positive_int, default=128)
    parser.add_argument("--batch-size", type=parse_positive_int, default=64)
    parser.add_argument("--epochs", type=parse_positive_int, default=20)
    parser.add_argument("--patience", type=parse_positive_int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-train-samples", type=parse_optional_positive_int)
    parser.add_argument("--max-validation-samples", type=parse_optional_positive_int)
    parser.add_argument("--max-test-samples", type=parse_optional_positive_int)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    tf.keras.utils.set_random_seed(args.seed)
    for gpu in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(gpu, True)

    image_paths, attribute_names, labels, partitions = load_celeba(args.data_dir)
    partition_indices = {
        "train": np.flatnonzero(partitions == 0),
        "validation": np.flatnonzero(partitions == 1),
        "test": np.flatnonzero(partitions == 2),
    }
    selected_indices = {
        "train": limit_indices(partition_indices["train"], args.max_train_samples),
        "validation": limit_indices(
            partition_indices["validation"], args.max_validation_samples
        ),
        "test": limit_indices(partition_indices["test"], args.max_test_samples),
    }
    for name, indices in selected_indices.items():
        if len(indices) == 0:
            raise ValueError(f"The {name} split is empty")
        print(f"{name}: {len(indices)} images")

    source = tf.data.Dataset.from_tensor_slices(
        (image_paths, labels, partitions)
    )
    train_dataset = make_dataset(
        source,
        0,
        args.image_size,
        args.batch_size,
        shuffle=True,
        seed=args.seed,
        sample_limit=args.max_train_samples,
    )
    validation_dataset = make_dataset(
        source,
        1,
        args.image_size,
        args.batch_size,
        shuffle=False,
        seed=args.seed,
        sample_limit=args.max_validation_samples,
    )
    test_dataset = make_dataset(
        source,
        2,
        args.image_size,
        args.batch_size,
        shuffle=False,
        seed=args.seed,
        sample_limit=args.max_test_samples,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model_path = args.output_dir / "celeba_cnn.keras"
    model = build_model(args.image_size, len(attribute_names))
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=model_path,
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=args.patience,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.CSVLogger(args.output_dir / "training_history.csv"),
    ]
    history = model.fit(
        train_dataset,
        validation_data=validation_dataset,
        epochs=args.epochs,
        callbacks=callbacks,
        shuffle=False,
    )

    test_metrics = model.evaluate(test_dataset, return_dict=True, verbose=1)
    test_metrics.update(
        calculate_attribute_metrics(
            model,
            test_dataset,
            labels,
            selected_indices["test"],
            attribute_names,
            args.output_dir,
        )
    )
    run_summary = {
        "attributes": attribute_names,
        "image_size": args.image_size,
        "batch_size": args.batch_size,
        "epochs_completed": len(history.history["loss"]),
        "split_sizes": {name: len(indices) for name, indices in selected_indices.items()},
        "test_metrics": {name: float(value) for name, value in test_metrics.items()},
        "model_path": str(model_path),
    }
    with (args.output_dir / "metrics.json").open("w", encoding="utf-8") as file:
        json.dump(run_summary, file, indent=2)
    print(json.dumps(run_summary["test_metrics"], indent=2))
    print(f"Saved model and metrics under {args.output_dir}")


if __name__ == "__main__":
    main()

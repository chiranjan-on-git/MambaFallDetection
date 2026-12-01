
from __future__ import annotations

from pathlib import Path
import json
import shutil

import numpy as np
from sklearn.model_selection import train_test_split

from .sisfall import discover_files, read_recording
from .utils import save_json, seed_everything

CHANNELS = [
    "acc_x", "acc_y", "acc_z",
    "gyro_x", "gyro_y", "gyro_z",
]


def make_windows(signal, label, subject, recording, window_samples, stride_samples):
    """Generate windows and metadata from one recording."""
    windows = []
    metadata = []

    if len(signal) < window_samples:
        return windows, metadata

    for start in range(0, len(signal) - window_samples + 1, stride_samples):
        windows.append(signal[start:start + window_samples])
        metadata.append({
            "subject": subject,
            "recording": recording,
            "start_sample": start,
            "end_sample": start + window_samples,
            "label": int(label),
        })

    return windows, metadata


def prepare_dataset(config):
    seed = int(config.get("seed", 42))
    seed_everything(seed)

    root = Path(config["data_root"])
    out = Path(config["output_dir"])
    out.mkdir(parents=True, exist_ok=True)

    indices = config.get("channel_indices")

    if (
        not isinstance(indices, list)
        or len(indices) != 6
        or len(set(indices)) != 6
        or min(indices) < 0
    ):
        raise ValueError(
            "channel_indices must explicitly list six distinct raw column "
            "indices in acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z order."
        )

    fs = float(config["sample_rate_hz"])
    window_seconds = float(config["window_seconds"])
    overlap = float(config.get("overlap", 0.5))

    if fs <= 0 or window_seconds <= 0 or not 0 <= overlap < 1:
        raise ValueError(
            "sample_rate_hz and window_seconds must be positive, "
            "and overlap must be in [0, 1)."
        )

    win = int(round(fs * window_seconds))
    if win < 2:
        raise ValueError("The window must contain at least two samples.")

    stride = max(1, int(round(win * (1 - overlap))))

    files = discover_files(root)
    if not files:
        raise ValueError(
            f"No SisFall recordings found under {root}. "
            "Check extraction and filenames."
        )

    # Determine the participant IDs before generating windows.
    unique_subjects = np.array(
        sorted({str(item["subject"]) for item in files})
    )

    if len(unique_subjects) < 3:
        raise ValueError(
            "At least three distinct participants are required for "
            f"subject-wise train/validation/test splits; found "
            f"{len(unique_subjects)}."
        )

    train_fraction = float(config.get("train_fraction", 0.70))
    val_fraction = float(config.get("val_fraction", 0.15))
    test_fraction = float(config.get("test_fraction", 0.15))

    if (
        min(train_fraction, val_fraction, test_fraction) <= 0
        or not np.isclose(
            train_fraction + val_fraction + test_fraction, 1.0
        )
    ):
        raise ValueError(
            "train_fraction, val_fraction and test_fraction must be "
            "positive and sum to 1."
        )

    train_subjects, temporary_subjects = train_test_split(
        unique_subjects,
        test_size=1 - train_fraction,
        random_state=seed,
        shuffle=True,
    )

    relative_test_fraction = test_fraction / (
        val_fraction + test_fraction
    )

    val_subjects, test_subjects = train_test_split(
        temporary_subjects,
        test_size=relative_test_fraction,
        random_state=seed,
        shuffle=True,
    )

    subject_splits = {
        "train": sorted(map(str, train_subjects)),
        "val": sorted(map(str, val_subjects)),
        "test": sorted(map(str, test_subjects)),
    }

    split_sets = {
        name: set(subjects)
        for name, subjects in subject_splits.items()
    }

    if (
        split_sets["train"] & split_sets["val"]
        or split_sets["train"] & split_sets["test"]
        or split_sets["val"] & split_sets["test"]
    ):
        raise AssertionError("Participant overlap detected between splits.")

    subject_to_split = {
        subject: split
        for split, subjects in subject_splits.items()
        for subject in subjects
    }

    # Pass 1: count windows and calculate training-only normalization
    # statistics without retaining all recordings or windows in memory.
    split_counts = {name: 0 for name in subject_splits}
    class_counts = {name: {0: 0, 1: 0} for name in subject_splits}
    skipped = []
    recordings_used = set()

    feature_sum = np.zeros(6, dtype=np.float64)
    feature_sum_squares = np.zeros(6, dtype=np.float64)
    feature_count = 0

    for item in files:
        try:
            raw, info = read_recording(
                item["path"],
                expected_columns=max(9, max(indices) + 1),
            )

            if max(indices) >= raw.shape[1]:
                raise ValueError(
                    f"Configured channel index {max(indices)} exceeds "
                    f"{raw.shape[1]} columns."
                )

            signal = raw[:, indices].astype(np.float32, copy=True)
            signal[:, :3] *= float(config.get("acc_scale", 1.0))
            signal[:, 3:] *= float(config.get("gyro_scale", 1.0))

            n_windows = (
                0 if len(signal) < win
                else 1 + (len(signal) - win) // stride
            )

            if n_windows == 0:
                skipped.append({
                    "file": str(item["path"]),
                    "reason": (
                        f"Recording shorter than window "
                        f"({len(signal)} < {win} samples)."
                    ),
                })
                continue

            split = subject_to_split[str(item["subject"])]
            split_counts[split] += n_windows
            class_counts[split][int(item["label"])] += n_windows
            recordings_used.add(str(item["path"]))

            if split == "train":
                # Include each training recording's samples once when
                # fitting the channel scaler. This avoids overweighting
                # samples merely because windows overlap.
                values = signal.astype(np.float64)
                feature_sum += values.sum(axis=0)
                feature_sum_squares += np.square(values).sum(axis=0)
                feature_count += len(values)

        except Exception as exc:
            skipped.append({
                "file": str(item["path"]),
                "reason": str(exc),
            })

    total_windows = sum(split_counts.values())

    if total_windows == 0:
        raise ValueError(
            "No windows generated. Review channel indices and recordings."
        )

    if feature_count == 0:
        raise ValueError(
            "No training samples available to fit normalization."
        )

    mean = feature_sum / feature_count
    variance = feature_sum_squares / feature_count - np.square(mean)
    std = np.sqrt(np.maximum(variance, 0.0))
    std[std < 1e-8] = 1.0

    # Ensure output arrays correspond to this preparation run.
    # Remove only generated dataset files, not unrelated project files.
    output_names = [
        "X_train.npy", "y_train.npy",
        "X_val.npy", "y_val.npy",
        "X_test.npy", "y_test.npy",
        "split_manifest.json", "metadata.json",
        "windows_metadata.jsonl",
    ]

    for name in output_names:
        path = out / name
        if path.exists():
            path.unlink()

    # Pass 2: write each split directly to disk-backed arrays.
    X_maps = {}
    y_maps = {}
    write_positions = {name: 0 for name in subject_splits}

    for split in subject_splits:
        count = split_counts[split]

        X_maps[split] = np.lib.format.open_memmap(
            out / f"X_{split}.npy",
            mode="w+",
            dtype=np.float32,
            shape=(count, win, 6),
        )

        y_maps[split] = np.lib.format.open_memmap(
            out / f"y_{split}.npy",
            mode="w+",
            dtype=np.int64,
            shape=(count,),
        )

    metadata_path = out / "windows_metadata.jsonl"

    try:
        with metadata_path.open("w", encoding="utf-8") as metadata_file:
            for item in files:
                try:
                    raw, info = read_recording(
                        item["path"],
                        expected_columns=max(9, max(indices) + 1),
                    )

                    if max(indices) >= raw.shape[1]:
                        continue

                    signal = raw[:, indices].astype(np.float32, copy=True)
                    signal[:, :3] *= float(config.get("acc_scale", 1.0))
                    signal[:, 3:] *= float(config.get("gyro_scale", 1.0))

                    n_windows = (
                        0 if len(signal) < win
                        else 1 + (len(signal) - win) // stride
                    )

                    if n_windows == 0:
                        continue

                    split = subject_to_split[str(item["subject"])]
                    start_index = write_positions[split]

                    for local_index, start in enumerate(
                        range(0, len(signal) - win + 1, stride)
                    ):
                        end = start + win
                        X_maps[split][start_index + local_index] = (
                            signal[start:end] - mean
                        ) / std
                        y_maps[split][start_index + local_index] = int(
                            item["label"]
                        )

                        row = {
                            "subject": str(item["subject"]),
                            "recording": item["path"].name,
                            "start_sample": start,
                            "end_sample": end,
                            "label": int(item["label"]),
                            "split": split,
                        }
                        metadata_file.write(json.dumps(row) + "\n")

                    write_positions[split] += n_windows

                except Exception:
                    # A recording that fails during this pass must not
                    # silently leave holes in the saved arrays.
                    raise

    finally:
        for mapping in X_maps.values():
            mapping.flush()
        for mapping in y_maps.values():
            mapping.flush()

    if write_positions != split_counts:
        raise RuntimeError(
            "Window counts changed between preprocessing passes: "
            f"expected {split_counts}, wrote {write_positions}. "
            "Inspect skipped files and source data."
        )

    del X_maps, y_maps

    manifest = {
        "seed": seed,
        "subject_splits": subject_splits,
        "window_count_by_split": split_counts,
        "subject_overlap_check_passed": True,
        "normalization_fit_subjects": subject_splits["train"],
        "normalization_fit_method": (
            "Channel statistics calculated from training recordings only; "
            "each raw training sample counted once."
        ),
        "window_shape": [win, 6],
        "window_seconds": window_seconds,
        "sample_rate_hz": fs,
        "overlap": overlap,
        "label_policy": (
            "F* trial = fall (1); D* trial = non-fall (0). "
            "Whole-trial labels are weak labels and do not identify "
            "fall onset/offset."
        ),
        "channel_indices": indices,
        "channel_names": config.get("channel_names", CHANNELS),
        "units": {
            "accelerometer": config.get("acc_unit", "raw"),
            "gyroscope": config.get("gyro_unit", "raw"),
        },
    }

    save_json(manifest, out / "split_manifest.json")

    save_json(
        {
            "mean": mean.tolist(),
            "std": std.tolist(),
            "channels": config.get("channel_names", CHANNELS),
            "input_units": {
                "acc": config.get("acc_unit", "raw"),
                "gyro": config.get("gyro_unit", "raw"),
            },
            "standardization": "(x - training mean) / training std",
        },
        Path("models/preprocessing/scaler.json"),
    )

    save_json(
        {
            "total_windows": total_windows,
            "class_counts": {
                "non_fall": sum(
                    counts[0] for counts in class_counts.values()
                ),
                "fall": sum(
                    counts[1] for counts in class_counts.values()
                ),
            },
            "class_counts_by_split": {
                split: {
                    "non_fall": counts[0],
                    "fall": counts[1],
                }
                for split, counts in class_counts.items()
            },
            "recordings_used": len(recordings_used),
            "subjects": len(unique_subjects),
            "skipped_files": skipped,
            "shape": [win, 6],
        },
        out / "metadata.json",
    )

    return {
        "windows": total_windows,
        "shape": [win, 6],
        "split_counts": split_counts,
        "subjects": subject_splits,
        "skipped_files": len(skipped),
    }

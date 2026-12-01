from pathlib import Path
import json, time
import numpy as np
import pandas as pd
import torch
from .evaluation import load_checkpoint

CHANNELS=['acc_x','acc_y','acc_z','gyro_x','gyro_y','gyro_z']

def load_scaler(path='models/preprocessing/scaler.json'):
    p=Path(path)
    if not p.exists(): raise FileNotFoundError(f"Preprocessing scaler missing: {p}. Prepare the dataset before inference.")
    return json.loads(p.read_text())

def validate_sensor_frame(frame, sample_rate_hz, expected_sample_rate_hz=200, acc_unit='g', gyro_unit='deg/s', minimum_samples=None):
    missing=[c for c in CHANNELS if c not in frame.columns]
    if missing: raise ValueError(f"CSV missing required canonical channels: {missing}. Required: {', '.join(CHANNELS)}")
    if not np.isclose(float(sample_rate_hz),float(expected_sample_rate_hz)):
        raise ValueError(f"Sampling rate mismatch: uploaded {sample_rate_hz} Hz, model expects {expected_sample_rate_hz} Hz. Resample explicitly; don't relabel the rate.")
    if acc_unit!='g' or gyro_unit!='deg/s': raise ValueError(f"Expected canonical units acc=g and gyro=deg/s; received acc={acc_unit}, gyro={gyro_unit}. Convert units before inference.")
    values=frame[CHANNELS].to_numpy(dtype=np.float32)
    if not np.isfinite(values).all(): raise ValueError('Sensor channels contain missing or non-finite values.')
    if minimum_samples and len(frame)<minimum_samples: raise ValueError(f"Insufficient samples: got {len(frame)}, need at least {minimum_samples}.")
    return values

def predict_window(values, model_name, checkpoint_path=None, scaler_path='models/preprocessing/scaler.json', sample_rate_hz=200):
    scaler=load_scaler(scaler_path); path=checkpoint_path or f'models/corrected_sensor_baseline/checkpoints/{model_name}_best.pt'; model,ck=load_checkpoint(path)
    window_seconds=float(ck['config'].get('window_seconds',2.0)); steps=int(round(sample_rate_hz*window_seconds))
    if len(values)<steps: raise ValueError(f"Need at least {steps} samples for a {window_seconds:g}s window at {sample_rate_hz} Hz; received {len(values)}.")
    x=np.asarray(values[-steps:],dtype=np.float32)
    mean=np.asarray(scaler['mean'],dtype=np.float32); std=np.asarray(scaler['std'],dtype=np.float32)
    if x.shape[1]!=len(mean): raise ValueError(f"Expected {len(mean)} channels, received {x.shape[1]}.")
    x=(x-mean)/std; xt=torch.tensor(x[None,...],dtype=torch.float32)
    start=time.perf_counter_ns()
    with torch.no_grad(): logits=model(xt); probs=torch.softmax(logits,dim=1)[0].numpy()
    latency=(time.perf_counter_ns()-start)/1e6; idx=int(np.argmax(probs))
    return {'model':model_name,'predicted_class':['non_fall','fall'][idx],'class_probabilities':{'non_fall':float(probs[0]),'fall':float(probs[1])},'inference_latency_ms':float(latency),'window_samples':steps,'window_seconds':window_seconds,'checkpoint':str(path)}


def predict_recording(
    values,
    model_name,
    checkpoint_path=None,
    scaler_path='models/preprocessing/scaler.json',
    sample_rate_hz=200,
    overlap=0.5,
):
    """Run sliding-window inference over a complete sensor recording."""
    if not 0 <= overlap < 1:
        raise ValueError("overlap must be >= 0 and < 1.")

    scaler = load_scaler(scaler_path)
    path = checkpoint_path or (
        f'models/corrected_sensor_baseline/checkpoints/{model_name}_best.pt'
    )
    model, ck = load_checkpoint(path)
    model.eval()

    window_seconds = float(ck['config'].get('window_seconds', 2.0))
    window_samples = int(round(sample_rate_hz * window_seconds))
    step_samples = max(1, int(round(window_samples * (1 - overlap))))

    values = np.asarray(values, dtype=np.float32)

    if values.ndim != 2 or values.shape[1] != len(CHANNELS):
        raise ValueError(
            f"Expected a 2D array with {len(CHANNELS)} channels; "
            f"received shape {values.shape}."
        )

    if not np.isfinite(values).all():
        raise ValueError("Sensor values contain non-finite values.")

    if len(values) < window_samples:
        raise ValueError(
            f"Need at least {window_samples} samples; received {len(values)}."
        )

    mean = np.asarray(scaler['mean'], dtype=np.float32)
    std = np.asarray(scaler['std'], dtype=np.float32)

    if len(mean) != len(CHANNELS) or len(std) != len(CHANNELS):
        raise ValueError("Scaler channel dimensions do not match the model.")

    if np.any(std <= 0):
        raise ValueError("Scaler contains invalid standard deviations.")

    windows = []
    metadata = []

    for start in range(0, len(values) - window_samples + 1, step_samples):
        end = start + window_samples
        window = (values[start:end] - mean) / std
        windows.append(window)
        metadata.append({
            "start_sample": start,
            "end_sample": end,
            "start_time_seconds": start / sample_rate_hz,
            "end_time_seconds": end / sample_rate_hz,
        })

    x = torch.tensor(np.stack(windows), dtype=torch.float32)

    start_time = time.perf_counter_ns()

    with torch.no_grad():
        logits = model(x)
        probabilities = torch.softmax(logits, dim=1).cpu().numpy()

    total_latency_ms = (time.perf_counter_ns() - start_time) / 1e6

    results = []

    for info, probs in zip(metadata, probabilities):
        predicted_index = int(np.argmax(probs))

        results.append({
            **info,
            "predicted_class": ["non_fall", "fall"][predicted_index],
            "non_fall_probability": float(probs[0]),
            "fall_probability": float(probs[1]),
        })

    return {
        "model": model_name,
        "checkpoint": str(path),
        "window_samples": window_samples,
        "window_seconds": window_seconds,
        "overlap": overlap,
        "step_samples": step_samples,
        "total_windows": len(results),
        "total_inference_latency_ms": float(total_latency_ms),
        "average_latency_per_window_ms": float(
            total_latency_ms / len(results)
        ),
        "predictions": results,
    }

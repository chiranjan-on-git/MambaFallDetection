from pathlib import Path
import sys
import json

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from falldet.inference import (
    CHANNELS,
    validate_sensor_frame,
    predict_recording,
)

st.set_page_config(
    page_title="Fall Detection Research Prototype",
    page_icon="",
    layout="wide",
)

CHECKPOINT_DIR = ROOT / "models/corrected_sensor_baseline/checkpoints"
SCALER_PATH = ROOT / "models/preprocessing/scaler.json"
RESULTS_DIR = ROOT / "results/corrected_sensor_baseline"

st.title("Lightweight Real-Time Edge Fall Detection")

st.caption(
    "Software-only research prototype — prerecorded IMU data. "
    "Not a medical device. No live wearable or embedded hardware has been tested."
)

st.markdown(
    """
    Upload a recorded six-axis IMU CSV to analyse the complete recording.
    The application applies overlapping two-second windows and displays
    each model's fall predictions over time.
    """
)

with st.expander("CSV format and assumptions", expanded=True):
    st.markdown(
        """
        **Required columns:** `acc_x`, `acc_y`, `acc_z`,
        `gyro_x`, `gyro_y`, `gyro_z`.

        - Accelerometer unit: **g**
        - Gyroscope unit: **degrees/second**
        - Sampling rate: **200 Hz**
        - Window duration: **2 seconds (400 samples)**
        - Default overlap: **50% (1-second step)**

        Optional `timestamp` or `sample_index` columns are ignored by
        the models. Convert units and resample signals before uploading
        if their original units or sampling rates differ.
        """
    )

    st.info(
        "The models predict individual two-second windows. "
        "They do not identify the exact onset or offset of a fall."
    )

available = [
    name
    for name in ("cnn_lstm", "mamba_inspired")
    if (CHECKPOINT_DIR / f"{name}_best.pt").exists()
]

if not available:
    st.error(
        "No corrected model checkpoints found. "
        "Train the models before running inference."
    )
    st.stop()

uploaded_file = st.file_uploader(
    "Upload recorded sensor CSV",
    type=["csv"],
)

if uploaded_file is not None:
    try:
        frame = pd.read_csv(uploaded_file)

        st.subheader("Recording information")

        col1, col2, col3 = st.columns(3)

        col1.metric("Total samples", f"{len(frame):,}")

        sample_rate = st.number_input(
            "Sampling rate (Hz)",
            min_value=1,
            max_value=5000,
            value=200,
            step=1,
        )

        duration = len(frame) / sample_rate
        col2.metric("Recording duration", f"{duration:.2f} seconds")

        col3.metric("Expected channels", "6-axis IMU")

        acc_unit = st.selectbox(
            "Accelerometer unit",
            ["g", "m/s^2", "raw counts"],
        )

        gyro_unit = st.selectbox(
            "Gyroscope unit",
            ["deg/s", "rad/s", "raw counts"],
        )

        missing = [c for c in CHANNELS if c not in frame.columns]

        if missing:
            st.error(
                f"Missing required channels: {', '.join(missing)}"
            )
            st.stop()

        st.subheader("Sensor signal visualization")

        values = validate_sensor_frame(
            frame,
            sample_rate_hz=sample_rate,
            expected_sample_rate_hz=200,
            acc_unit=acc_unit,
            gyro_unit=gyro_unit,
            minimum_samples=400,
        )

        fig, axes = plt.subplots(
            2, 1, figsize=(13, 6), sharex=True
        )

        time_axis = np.arange(len(values)) / sample_rate

        for index, channel in enumerate(CHANNELS[:3]):
            axes[0].plot(
                time_axis,
                values[:, index],
                label=channel,
                linewidth=0.8,
            )

        for index, channel in enumerate(CHANNELS[3:]):
            axes[1].plot(
                time_axis,
                values[:, index + 3],
                label=channel,
                linewidth=0.8,
            )

        axes[0].set_title("Accelerometer")
        axes[0].set_ylabel("Acceleration (g)")
        axes[0].legend(ncol=3)

        axes[1].set_title("Gyroscope")
        axes[1].set_ylabel("Angular velocity (deg/s)")
        axes[1].set_xlabel("Time (seconds)")
        axes[1].legend(ncol=3)

        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        st.subheader("Analysis settings")

        selected_models = st.multiselect(
            "Models to run",
            available,
            default=["cnn_lstm"] if "cnn_lstm" in available else available,
        )

        overlap_percent = st.slider(
            "Window overlap (%)",
            min_value=0,
            max_value=90,
            value=50,
            step=10,
        )

        if st.button("Analyse complete recording", type="primary"):
            if not selected_models:
                st.warning("Select at least one model.")
                st.stop()

            if not SCALER_PATH.exists():
                st.error(f"Scaler not found: {SCALER_PATH}")
                st.stop()

            overlap = overlap_percent / 100.0
            results = {}

            # Run each selected model using identical recording settings.
            for model_name in selected_models:
                try:
                    with st.spinner(f"Running {model_name.replace('_', ' ')}..."):
                        results[model_name] = predict_recording(
                            values=values,
                            model_name=model_name,
                            scaler_path=str(SCALER_PATH),
                            sample_rate_hz=sample_rate,
                            overlap=overlap,
                        )
                except Exception as error:
                    st.error(f"Could not analyse {model_name}: {error}")

            if not results:
                st.error("No model completed inference successfully.")
                st.stop()

            # Build a summary for every successfully evaluated model.
            summary_rows = []
            prediction_frames = {}

            for model_name, result in results.items():
                prediction_df = pd.DataFrame(result["predictions"])
                prediction_frames[model_name] = prediction_df

                fall_count = int(
                    (prediction_df["predicted_class"] == "fall").sum()
                )

                total_windows = result["total_windows"]

                summary_rows.append({
                    "Model": model_name.replace("_", " ").upper(),
                    "Windows analysed": total_windows,
                    "Fall predictions": fall_count,
                    "Non-fall predictions": total_windows - fall_count,
                    "Average fall score (%)":
                        prediction_df["fall_probability"].mean() * 100,
                    "Total inference time (ms)":
                        result["total_inference_latency_ms"],
                    "Average time per window (ms)":
                        result["average_latency_per_window_ms"],
                })

            summary_df = pd.DataFrame(summary_rows)

            st.divider()
            st.header("Model comparison")

            st.dataframe(
                summary_df.style.format({
                    "Average fall score (%)": "{:.2f}",
                    "Total inference time (ms)": "{:.3f}",
                    "Average time per window (ms)": "{:.3f}",
                }),
                use_container_width=True,
                hide_index=True,
            )

            # Display an overlaid timeline when multiple models are selected.
            st.subheader("Comparative fall-score timeline")

            fig, ax = plt.subplots(figsize=(13, 5))

            for model_name, prediction_df in prediction_frames.items():
                ax.plot(
                    prediction_df["start_time_seconds"],
                    prediction_df["fall_probability"] * 100,
                    marker="o",
                    linewidth=2,
                    label=model_name.replace("_", " ").upper(),
                )

            ax.axhline(
                50,
                linestyle="--",
                label="50% classification threshold",
            )

            ax.set_xlabel("Window start time (seconds)")
            ax.set_ylabel("Fall score (%)")
            ax.set_ylim(-2, 102)
            ax.set_title("Fall-score comparison across the recording")
            ax.grid(True, alpha=0.3)
            ax.legend()

            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

            # Combine model predictions by their window boundaries.
            st.subheader("Combined window-level predictions")

            combined_df = None

            for model_name, prediction_df in prediction_frames.items():
                model_columns = prediction_df[
                    [
                        "start_time_seconds",
                        "end_time_seconds",
                        "predicted_class",
                        "non_fall_probability",
                        "fall_probability",
                    ]
                ].copy()

                model_columns = model_columns.rename(columns={
                    "predicted_class": f"{model_name}_prediction",
                    "non_fall_probability": f"{model_name}_non_fall_score",
                    "fall_probability": f"{model_name}_fall_score",
                })

                if combined_df is None:
                    combined_df = model_columns
                else:
                    combined_df = combined_df.merge(
                        model_columns,
                        on=["start_time_seconds", "end_time_seconds"],
                        how="inner",
                        validate="one_to_one",
                    )

            if combined_df is not None:
                display_df = combined_df.copy()

                display_df = display_df.rename(columns={
                    "start_time_seconds": "Start (s)",
                    "end_time_seconds": "End (s)",
                })

                st.dataframe(
                    display_df.style.format({
                        column: "{:.1f}"
                        for column in ("Start (s)", "End (s)")
                    } | {
                        column: "{:.2%}"
                        for column in display_df.columns
                        if column.endswith("_score")
                    }),
                    use_container_width=True,
                    hide_index=True,
                )

                csv_data = combined_df.to_csv(index=False).encode("utf-8")

                st.download_button(
                    label="Download combined predictions (CSV)",
                    data=csv_data,
                    file_name="fall_detection_model_comparison.csv",
                    mime="text/csv",
                    type="primary",
                )

            # Individual model results and technical information.
            for model_name, result in results.items():
                prediction_df = prediction_frames[model_name]

                with st.expander(
                    f"{model_name.replace('_', ' ').upper()} — detailed results",
                    expanded=True,
                ):
                    fall_count = int(
                        (prediction_df["predicted_class"] == "fall").sum()
                    )

                    st.write(
                        f"Fall predictions: **{fall_count} / "
                        f"{result['total_windows']} windows**"
                    )

                    st.write(
                        f"Average fall score: **"
                        f"{prediction_df['fall_probability'].mean() * 100:.2f}%**"
                    )

                    st.write(
                        f"Total inference time: **"
                        f"{result['total_inference_latency_ms']:.3f} ms**"
                    )

                    st.json({
                        "model": result["model"],
                        "checkpoint": result["checkpoint"],
                        "window_seconds": result["window_seconds"],
                        "window_samples": result["window_samples"],
                        "overlap": result["overlap"],
                        "step_samples": result["step_samples"],
                        "total_windows": result["total_windows"],
                        "total_inference_latency_ms":
                            result["total_inference_latency_ms"],
                        "average_latency_per_window_ms":
                            result["average_latency_per_window_ms"],
                    })

            st.info(
                "**Research interpretation:** Each prediction refers to "
                "a two-second sensor window. SisFall provides trial-level "
                "labels rather than precise fall-event boundaries. "
                "Therefore, a window-level fall prediction cannot "
                "automatically be treated as a verified fall event. "
                "Softmax scores are model outputs, not calibrated "
                "probabilities. Inference timings are software model "
                "timings, not complete embedded-device latency."
            )

    except Exception as error:
        st.error(f"Could not process the uploaded CSV: {error}")

else:
    st.info(
        "Upload a canonical six-axis sensor CSV to begin analysis. "
        "Synthetic data may be used for software testing, but not as "
        "research evidence."
    )


st.divider()
st.subheader("Saved corrected-model evaluation results")

metrics_dir = RESULTS_DIR / "metrics"
plots_dir = RESULTS_DIR / "plots"

for model_name in ("cnn_lstm", "mamba_inspired"):
    metrics_path = metrics_dir / f"{model_name}_metrics.json"

    if metrics_path.exists():
        with st.expander(f"{model_name} test metrics"):
            st.json(json.loads(metrics_path.read_text()))

for plot_name in (
    "confusion_matrix_cnn_lstm.png",
    "confusion_matrix_mamba_inspired.png",
    "training_curves.png",
    "model_comparison.png",
):
    plot_path = plots_dir / plot_name

    if plot_path.exists():
        st.image(str(plot_path), caption=plot_name)

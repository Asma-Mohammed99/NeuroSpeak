from __future__ import annotations

import base64
import io
import re
import tempfile
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from feature_pipeline import (
    expected_events_filename,
    inspect_epoch_file,
    load_package,
    predict_personalized_ensemble,
    preprocess_single_epoch,
    read_true_event_label,
)
from notebook_results import NotebookSummary, parse_notebook


APP_DIR = Path(__file__).resolve().parent
BACKGROUND_PATH = APP_DIR / "assets" / "eeg_background.svg"

COMMAND_META = {
    "Up": {"icon": "↑", "label": "UP"},
    "Down": {"icon": "↓", "label": "DOWN"},
    "Left": {"icon": "←", "label": "LEFT"},
    "Right": {"icon": "→", "label": "RIGHT"},
}

st.set_page_config(
    page_title="NeuroSpeak AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def background_data_uri() -> str:
    if not BACKGROUND_PATH.is_file():
        return ""
    encoded = base64.b64encode(BACKGROUND_PATH.read_bytes()).decode("ascii")
    return f"data:image/svg+xml;base64,{encoded}"


BACKGROUND_URI = background_data_uri()

st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Space+Grotesk:wght@600;700&display=swap');

    :root {{
        --cyan: #42d9f5;
        --violet: #8f83ff;
        --ink: #f5f8ff;
        --muted: #9caec7;
        --panel: rgba(10, 23, 42, .86);
        --line: rgba(138, 211, 236, .18);
        --success: #53e4b1;
        --danger: #ff7b91;
    }}

    html, body, [class*="css"] {{ font-family: 'Inter', sans-serif; }}
    h1, h2, h3 {{ font-family: 'Space Grotesk', sans-serif; }}

    .stApp {{
        background:
            linear-gradient(180deg, rgba(4, 10, 24, .25), rgba(4, 10, 24, .95) 62%),
            url('{BACKGROUND_URI}') center top / cover fixed;
    }}

    [data-testid="stHeader"] {{ background: transparent; }}
    [data-testid="stToolbar"] {{ visibility: hidden; }}
    [data-testid="stMainBlockContainer"] {{
        max-width: 1220px;
        padding-top: 1.35rem;
        padding-bottom: 4rem;
    }}

    .hero {{
        position: relative;
        overflow: hidden;
        border: 1px solid rgba(112, 225, 248, .22);
        border-radius: 30px;
        padding: 2.25rem 2.5rem;
        background:
            radial-gradient(circle at 80% 25%, rgba(83, 222, 255, .18), transparent 31%),
            radial-gradient(circle at 92% 78%, rgba(139, 123, 255, .16), transparent 35%),
            linear-gradient(135deg, rgba(8, 20, 40, .95), rgba(7, 17, 34, .78));
        box-shadow: 0 30px 90px rgba(0, 0, 0, .34);
        margin-bottom: 1rem;
    }}
    .eyebrow {{
        display: inline-flex;
        padding: .42rem .72rem;
        border: 1px solid rgba(96, 225, 247, .26);
        border-radius: 999px;
        color: #b8f4ff;
        background: rgba(54, 211, 237, .08);
        font-size: .75rem;
        font-weight: 800;
        letter-spacing: .1em;
        text-transform: uppercase;
    }}
    .hero h1 {{
        font-size: clamp(2.7rem, 6vw, 5rem);
        line-height: .95;
        margin: 1.1rem 0 .8rem;
        letter-spacing: -.055em;
        color: #fff;
    }}
    .hero h1 span {{
        background: linear-gradient(90deg, #ecfbff, #5ee6ff 52%, #a99eff);
        -webkit-background-clip: text;
        color: transparent;
    }}
    .hero p {{
        max-width: 720px;
        color: #afc0d6;
        font-size: 1.02rem;
        line-height: 1.7;
        margin: 0;
    }}
    .hero-mark {{
        position: absolute;
        right: 4.2rem;
        top: 3.1rem;
        width: 160px;
        height: 160px;
        border-radius: 50%;
        display: grid;
        place-items: center;
        border: 1px solid rgba(113, 232, 252, .23);
        background: radial-gradient(circle, rgba(66,217,245,.14), rgba(66,217,245,.02) 66%);
        font-size: 4rem;
    }}

    .note {{
        margin: 1rem 0 1.4rem;
        border-left: 3px solid var(--cyan);
        padding: .85rem 1rem;
        border-radius: 0 12px 12px 0;
        background: rgba(33, 123, 154, .12);
        color: #c0d0e2;
        font-size: .88rem;
    }}

    .section {{
        display: flex;
        align-items: center;
        gap: .75rem;
        margin: 1.7rem 0 .8rem;
    }}
    .section-no {{
        width: 34px;
        height: 34px;
        display: grid;
        place-items: center;
        border-radius: 11px;
        background: linear-gradient(135deg, rgba(66,217,245,.23), rgba(143,131,255,.2));
        border: 1px solid rgba(99,224,246,.22);
        color: #c3f7ff;
        font-weight: 800;
    }}
    .section h2 {{ margin: 0; font-size: 1.35rem; }}
    .section p {{ margin: .12rem 0 0; color: var(--muted); font-size: .88rem; }}

    .glass {{
        border: 1px solid var(--line);
        border-radius: 20px;
        padding: 1.05rem 1.15rem;
        background: var(--panel);
        backdrop-filter: blur(16px);
    }}
    .mini-label {{
        color: #8fa6c1;
        font-size: .72rem;
        text-transform: uppercase;
        letter-spacing: .1em;
        font-weight: 700;
    }}
    .model-subject {{ color: white; font-size: 1.7rem; font-weight: 800; margin-top: .3rem; }}
    .model-meta {{ color: #95a9c1; font-size: .82rem; margin-top: .25rem; }}

    .subject-card {{
        border: 1px solid rgba(112,220,244,.16);
        border-radius: 18px;
        padding: 1rem;
        background: linear-gradient(145deg, rgba(15,31,54,.92), rgba(9,20,37,.80));
        min-height: 145px;
    }}
    .subject-name {{ font-weight: 800; font-size: 1rem; color: #eafaff; }}
    .subject-score {{ font-size: 1.7rem; font-weight: 800; color: #66e5fb; margin-top: .5rem; }}
    .track {{ height: 7px; background: rgba(255,255,255,.07); border-radius: 999px; overflow: hidden; margin: .58rem 0 .52rem; }}
    .fill {{ height: 100%; border-radius: 999px; background: linear-gradient(90deg,#3bd7f4,#8e82ff); }}
    .subject-note {{ color: #95a9c1; font-size: .76rem; }}

    .result-card {{
        text-align: center;
        padding: 1.8rem 1.1rem;
        border-radius: 24px;
        border: 1px solid rgba(94, 231, 250, .27);
        background:
            radial-gradient(circle at 50% 22%, rgba(66,217,245,.18), transparent 33%),
            linear-gradient(160deg, rgba(13,34,57,.98), rgba(8,18,35,.98));
        min-height: 250px;
    }}
    .result-icon {{
        width: 88px;
        height: 88px;
        margin: .8rem auto .6rem;
        border-radius: 24px;
        display: grid;
        place-items: center;
        font-size: 4rem;
        color: white;
        background: linear-gradient(145deg, rgba(54,218,245,.22), rgba(135,121,255,.22));
        border: 1px solid rgba(115,231,250,.25);
    }}
    .result-label {{ color: white; font-size: 2rem; font-weight: 800; letter-spacing: .05em; }}
    .confidence {{ color: #8cf0cf; font-weight: 700; margin-top: .55rem; }}
    .comparison-correct {{ color: #72edc4; font-weight: 800; }}
    .comparison-wrong {{ color: #ff92a4; font-weight: 800; }}

    .prob-row {{ margin: .75rem 0; }}
    .prob-head {{ display: flex; justify-content: space-between; color: #dce8f5; font-size: .84rem; margin-bottom: .35rem; }}
    .prob-track {{ height: 10px; background: rgba(255,255,255,.065); border-radius: 999px; overflow: hidden; }}
    .prob-fill {{ height: 100%; border-radius: 999px; background: linear-gradient(90deg,#42d9f5,#8f83ff); }}

    div[data-testid="stFileUploader"] {{
        border: 1px dashed rgba(100,221,244,.32);
        border-radius: 18px;
        background: rgba(7,18,34,.58);
        padding: .25rem .75rem .5rem;
    }}
    div[data-testid="stMetric"] {{
        background: rgba(11,25,45,.84);
        border: 1px solid rgba(110,211,235,.13);
        padding: .8rem 1rem;
        border-radius: 16px;
    }}
    [data-baseweb="select"] > div,
    [data-baseweb="input"] > div {{
        background-color: rgba(8,20,38,.92) !important;
        border-color: rgba(112,215,238,.18) !important;
    }}
    div.stButton > button {{
        border-radius: 14px;
        min-height: 3rem;
        font-weight: 800;
        border: 1px solid rgba(114,231,250,.35);
        background: linear-gradient(90deg,#24c9e9,#776af0);
        color: white;
    }}
    .footer {{ text-align: center; color: #71869f; font-size: .76rem; margin-top: 2.5rem; }}

    @media(max-width:850px) {{
        .hero {{ padding: 1.7rem 1.35rem; }}
        .hero-mark {{ display: none; }}
        .hero h1 {{ font-size: 3rem; }}
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def parse_notebook_cached(data: bytes) -> NotebookSummary:
    return parse_notebook(data)


@st.cache_resource(show_spinner=False)
def load_uploaded_model(data: bytes) -> dict[str, Any]:
    return load_package(io.BytesIO(data))


def section(number: str, title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="section"><div class="section-no">{number}</div><div><h2>{title}</h2><p>{subtitle}</p></div></div>',
        unsafe_allow_html=True,
    )


def render_subject_cards(frame: pd.DataFrame, chance: float) -> None:
    for start in range(0, len(frame), 5):
        columns = st.columns(5)
        for column, (_, row) in zip(columns, frame.iloc[start : start + 5].iterrows()):
            accuracy = float(row["ensemble_accuracy"])
            difference = accuracy - chance
            with column:
                st.markdown(
                    f"""
                    <div class="subject-card">
                      <div class="subject-name">{row['subject']}</div>
                      <div class="subject-score">{accuracy:.1%}</div>
                      <div class="track"><div class="fill" style="width:{max(0,min(accuracy,1))*100:.1f}%"></div></div>
                      <div class="subject-note">{int(row['n_trials'])} trials · {difference:+.1%} vs chance</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )


def save_fif_upload(uploaded_file: Any) -> Path:
    if not uploaded_file.name.lower().endswith("-epo.fif"):
        raise ValueError("The EEG filename must end with -epo.fif.")
    temporary = tempfile.NamedTemporaryFile(mode="wb", suffix="-epo.fif", delete=False)
    try:
        temporary.write(uploaded_file.getbuffer())
        return Path(temporary.name)
    finally:
        temporary.close()


def subject_from_filename(filename: str) -> str | None:
    match = re.search(r"sub-\d+", filename, flags=re.IGNORECASE)
    return match.group(0).lower() if match else None


def render_probability_bars(commands: list[str], probabilities: np.ndarray) -> None:
    for index in np.argsort(probabilities)[::-1]:
        command = commands[int(index)]
        probability = float(probabilities[int(index)])
        st.markdown(
            f"""
            <div class="prob-row">
              <div class="prob-head"><span>{command}</span><strong>{probability:.1%}</strong></div>
              <div class="prob-track"><div class="prob-fill" style="width:{probability*100:.1f}%"></div></div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_signal_preview(
    trial: np.ndarray,
    channel_names: list[str],
    sfreq: float,
    tmin: float,
    maximum_channels: int = 8,
) -> None:
    count = min(maximum_channels, trial.shape[0])
    times = tmin + np.arange(trial.shape[-1]) / sfreq
    scale = np.nanmedian(np.std(trial[:count], axis=1))
    spacing = max(float(scale) * 6.0, 1e-6)

    figure, axis = plt.subplots(figsize=(12, 5.2))
    for channel_index in range(count):
        offset = (count - channel_index - 1) * spacing
        axis.plot(times, trial[channel_index] + offset, linewidth=0.8)
        axis.text(times[0], offset + spacing * 0.08, channel_names[channel_index], fontsize=8)

    axis.set_xlabel("Time (seconds)")
    axis.set_yticks([])
    axis.grid(alpha=0.14)
    axis.set_title("EEG brain-wave preview — preprocessed selected trial")
    figure.tight_layout()
    st.pyplot(figure, clear_figure=True)
    plt.close(figure)


st.markdown(
    """
    <div class="hero">
      <div class="eyebrow">● Multi-subject EEG prediction</div>
      <h1>Upload. Select a trial.<br><span>See the brain waves and result.</span></h1>
      <p>The interface supports any subject for which you upload a matching trained model, EEG epochs file, and events file. Nothing is preloaded and no participant is hardcoded.</p>
      <div class="hero-mark">🧠</div>
    </div>
    <div class="note"><strong>Simple workflow:</strong> notebook for all-subject evaluation, then matching <strong>.joblib + .fif + .dat</strong> files for one-trial prediction and true-label comparison.</div>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# 1. Notebook evaluation results
# -----------------------------------------------------------------------------
section("01", "All-subject evaluation", "Upload the completed notebook to display the accuracy of every evaluated subject.")

notebook_upload = st.file_uploader(
    "Completed EEG notebook (.ipynb)",
    type=["ipynb"],
    help="Run all evaluation cells and save the notebook with its outputs before uploading.",
    key="notebook_upload",
)

summary: NotebookSummary | None = None
if notebook_upload is not None:
    try:
        summary = parse_notebook_cached(notebook_upload.getvalue())
    except Exception as exc:
        st.error(f"The notebook could not be read: {exc}")
else:
    st.info("Upload the completed notebook when you want to see the evaluation results. No values are preloaded.")

if summary is not None:
    results = summary.subject_results.copy()
    best_row = results.loc[results["ensemble_accuracy"].idxmax()]

    metrics = st.columns(5)
    metrics[0].metric("Subjects", len(results))
    metrics[1].metric("Total trials", int(results["n_trials"].sum()))
    metrics[2].metric("Aggregate accuracy", f"{summary.aggregate_accuracy:.1%}")
    metrics[3].metric("Aggregate Macro F1", f"{summary.aggregate_macro_f1:.1%}")
    metrics[4].metric("Best subject", str(best_row["subject"]))

    render_subject_cards(results, summary.chance_accuracy)

    with st.expander("View the complete evaluation table"):
        table = results[
            [
                "subject",
                "n_trials",
                "ensemble_accuracy",
                "ensemble_macro_f1",
                "single_lr_accuracy",
            ]
        ].copy()
        table.columns = ["Subject", "Trials", "Ensemble accuracy", "Macro F1", "Single-LR accuracy"]
        st.dataframe(
            table.style.format(
                {
                    "Ensemble accuracy": "{:.1%}",
                    "Macro F1": "{:.1%}",
                    "Single-LR accuracy": "{:.1%}",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

# -----------------------------------------------------------------------------
# 2. One-trial prediction
# -----------------------------------------------------------------------------
section("02", "Brain waves and one-trial prediction", "Upload one subject model and its matching FIF and DAT files, then choose the trial.")

upload_columns = st.columns(3, gap="large")
with upload_columns[0]:
    model_upload = st.file_uploader(
        "1. Trained model (.joblib)",
        type=["joblib"],
        help="Upload the trained package for the subject you want to test.",
        key="model_upload",
    )
with upload_columns[1]:
    eeg_upload = st.file_uploader(
        "2. EEG epochs (-epo.fif)",
        type=["fif"],
        help="Upload the matching MNE epochs file.",
        key="eeg_upload",
    )
with upload_columns[2]:
    events_upload = st.file_uploader(
        "3. True labels (_events.dat)",
        type=["dat", "pkl"],
        help="Upload the matching events file to compare true and predicted commands.",
        key="events_upload",
    )

package: dict[str, Any] | None = None
if model_upload is not None:
    try:
        package = load_uploaded_model(model_upload.getvalue())
        detected_subject = str(package["subject"])
        st.markdown(
            f"""
            <div class="glass">
              <div class="mini-label">Detected model subject</div>
              <div class="model-subject">{detected_subject}</div>
              <div class="model-meta">{len(package['models'])} ensemble members · {len(package['selected_indices'])} selected features · {len(package['channel_names'])} EEG channels</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    except Exception as exc:
        st.error(f"The model could not be loaded: {exc}")

if package is None or eeg_upload is None or events_upload is None:
    missing = []
    if package is None:
        missing.append(".joblib model")
    if eeg_upload is None:
        missing.append(".fif EEG file")
    if events_upload is None:
        missing.append(".dat label file")
    st.info("Upload the matching " + ", ".join(missing) + " to continue.")
else:
    temporary_path: Path | None = None
    try:
        model_subject = str(package["subject"]).lower()
        fif_subject = subject_from_filename(eeg_upload.name)
        dat_subject = subject_from_filename(events_upload.name)

        if fif_subject and fif_subject != model_subject:
            st.warning(
                f"The model is for {package['subject']}, but the FIF filename appears to belong to {fif_subject}."
            )
        if dat_subject and dat_subject != model_subject:
            st.warning(
                f"The model is for {package['subject']}, but the DAT filename appears to belong to {dat_subject}."
            )

        expected_dat_name = expected_events_filename(eeg_upload.name)
        if events_upload.name.lower() != expected_dat_name.lower():
            st.warning(
                f"For a guaranteed match, the label file should be named {expected_dat_name}. You uploaded {events_upload.name}."
            )

        temporary_path = save_fif_upload(eeg_upload)
        file_info = inspect_epoch_file(temporary_path)

        file_metrics = st.columns(4)
        file_metrics[0].metric("Trials", file_info["n_epochs"])
        file_metrics[1].metric("EEG channels", file_info["n_channels"])
        file_metrics[2].metric("Sampling rate", f"{file_info['sfreq']:.0f} Hz")
        file_metrics[3].metric("Time range", f"{file_info['tmin']:.2f}–{file_info['tmax']:.2f} s")

        epoch_index = st.slider(
            "Choose the trial to predict",
            min_value=0,
            max_value=max(int(file_info["n_epochs"]) - 1, 0),
            value=0,
            step=1,
        )

        if st.button("Show brain waves and predict this trial", type="primary", use_container_width=True):
            with st.spinner("Preprocessing the EEG trial and calculating the prediction..."):
                true_label = read_true_event_label(
                    events_upload.getvalue(),
                    int(epoch_index),
                    int(file_info["n_epochs"]),
                )
                processed, channel_names, preprocessing_notes = preprocess_single_epoch(
                    temporary_path,
                    int(epoch_index),
                    package,
                )
                prediction = predict_personalized_ensemble(processed, package)

            prediction_name = str(prediction["prediction_name"])
            true_name = str(true_label["command_name"])
            probabilities = np.asarray(prediction["probabilities"], dtype=float)
            confidence = float(probabilities.max())
            is_correct = prediction_name == true_name
            command_meta = COMMAND_META.get(
                prediction_name,
                {"icon": "•", "label": prediction_name.upper()},
            )

            result_columns = st.columns([1, 1, 1.15], gap="large")
            with result_columns[0]:
                st.markdown(
                    f"""
                    <div class="result-card">
                      <div class="mini-label">True label</div>
                      <div class="result-icon">{COMMAND_META.get(true_name, {'icon':'•'})['icon']}</div>
                      <div class="result-label">{true_name.upper()}</div>
                      <div class="model-meta">Condition: {true_label['condition_name']} · Session: {true_label['session']}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with result_columns[1]:
                st.markdown(
                    f"""
                    <div class="result-card">
                      <div class="mini-label">Predicted command</div>
                      <div class="result-icon">{command_meta['icon']}</div>
                      <div class="result-label">{command_meta['label']}</div>
                      <div class="confidence">Confidence {confidence:.1%}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with result_columns[2]:
                st.markdown("### Prediction probabilities")
                render_probability_bars(list(prediction["commands"]), probabilities)
                if is_correct:
                    st.markdown('<div class="comparison-correct">✓ Correct prediction — true and predicted labels match.</div>', unsafe_allow_html=True)
                else:
                    st.markdown(
                        f'<div class="comparison-wrong">✕ Incorrect prediction — true: {true_name}, predicted: {prediction_name}.</div>',
                        unsafe_allow_html=True,
                    )

            st.markdown("### EEG brain waves")
            render_signal_preview(
                np.asarray(prediction["cleaned_trial"]),
                channel_names,
                float(package["preprocessing"]["target_sampling_rate_hz"]),
                float(package["preprocessing"]["action_tmin_seconds"]),
            )

            if preprocessing_notes:
                with st.expander("Preprocessing notes"):
                    for note in preprocessing_notes:
                        st.write("•", note)

            with st.expander("Technical details"):
                st.write(
                    {
                        "model_subject": package["subject"],
                        "trial_index": int(epoch_index),
                        "true_command": true_name,
                        "predicted_command": prediction_name,
                        "correct": is_correct,
                        "confidence": confidence,
                        "cleaned_channels": len(prediction["cleaned_channel_indices"]),
                        "all_features": prediction["all_feature_count"],
                        "selected_features": prediction["selected_feature_count"],
                    }
                )

    except Exception as exc:
        st.error(f"The prediction could not be completed: {exc}")
        with st.expander("Technical error details"):
            st.exception(exc)
    finally:
        if temporary_path is not None:
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError:
                pass

st.markdown(
    '<div class="footer">NeuroSpeak AI · Multi-subject-compatible inner-speech EEG research interface</div>',
    unsafe_allow_html=True,
)

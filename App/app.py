import os
import sys
import io
import time
import base64
import json
import zipfile
from pathlib import Path
from datetime import datetime

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
sys.modules["tensorflow"] = None

import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import soundfile as sf
import librosa
import streamlit.components.v1 as components

# Import our modular detection engine
import seal_detector_engine as engine

# -----------------------------------------------------------------------------
# PAGE CONFIGURATION & STYLING
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Grey Seal Detector (ResNet-18) — PAM Bioacoustics",
    page_icon="🦭",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 800;
        color: #1E3A8A;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        font-size: 1.05rem;
        color: #4B5563;
        margin-bottom: 1.2rem;
    }
    .metric-card {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 12px 16px;
        text-align: center;
    }
    .metric-val {
        font-size: 1.6rem;
        font-weight: 700;
        color: #0F172A;
    }
    .metric-label {
        font-size: 0.85rem;
        color: #64748B;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    .badge-gs {
        background-color: #DCFCE7;
        color: #166534;
        padding: 3px 8px;
        border-radius: 6px;
        font-weight: 600;
        font-size: 0.85rem;
    }
    .gallery-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 10px;
        margin-bottom: 15px;
        box-shadow: 0 2px 6px rgba(0,0,0,0.05);
    }
</style>
""", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# CACHED MODEL LOADING & DYNAMIC CHECKPOINT SUPPORT
# -----------------------------------------------------------------------------
if "active_model_path" not in st.session_state:
    st.session_state["active_model_path"] = "Model/GreySeal_ResNet18_Best.pth"

@st.cache_resource(show_spinner="Loading PretrainedSealResNet18 Model Checkpoint...")
def get_model(model_path="Model/GreySeal_ResNet18_Best.pth"):
    return engine.load_detector_model(model_path)

# -----------------------------------------------------------------------------
# SIDEBAR CONTROLS & HYPERPARAMETERS
# -----------------------------------------------------------------------------
with st.sidebar:
    # Bioacoustic Hydrophone & Grey Seal Detector System Banner
    logo_file = Path("Model/seal_hydrophone_detector.png")
    if logo_file.exists():
        st.image(str(logo_file), caption="Passive Acoustic Monitoring (PAM) — Grey Seal & Hydrophone Detection System", use_container_width=True)
    else:
        st.image("https://images.unsplash.com/photo-1544551763-46a013bb70d5?auto=format&fit=crop&w=400&q=80", use_container_width=True)

    st.title("🦭 Detector Settings")

    st.subheader("Model Configuration")
    cur_path = st.session_state["active_model_path"]
    model_disp_name = Path(cur_path).name
    st.info(f"**Active Model:** `{model_disp_name}`\n\n**Architecture:** ResNet-18 Transfer Learning\n\n**Input:** 3-Ch Spectrograms (10–610 Hz)")

    st.markdown("---")
    st.subheader("Detection Parameters")

    # Threshold slider: default 98% (0.98), step 1% (0.01) to allow changing 1 by 1
    gs_threshold_pct = st.slider(
        "Detection Confidence Threshold (%)",
        min_value=10,
        max_value=99,
        value=98,
        step=1,
        help="Default: 98% for high specificity. Changes in 1% increments (e.g. 91%, 92%, 93%, ..., 98%). Lower to 60% for noisy sites."
    )
    gs_threshold = gs_threshold_pct / 100.0

    # Window Hop Resolution options
    step_choice = st.selectbox(
        "Window Hop Resolution",
        options=[0.5, 1.0, 0.25, 0.2, 0.1],
        index=0,
        format_func=lambda x: (
            f"0.5s (50% Overlap — Default)" if x == 0.5 else
            f"1.0s (Second-by-Second)" if x == 1.0 else
            f"0.25s (75% Overlap)" if x == 0.25 else
            f"0.2s (80% Overlap)" if x == 0.2 else
            f"0.1s (90% Dense Overlap)"
        ),
        help="Resolution step in seconds. 0.5s (default) provides 50% overlap sliding window detection."
    )

    st.markdown("---")
    st.subheader("Spectrogram Display (Raven Pro Style)")
    st.caption("Adjust focus, contrast, and brightness to match Raven Pro display settings.")

    spec_focus = st.slider(
        "Focus (Filter Bandwidth / FFT Window)",
        min_value=500,
        max_value=10000,
        value=5000,
        step=250,
        help="Raven Pro Focus parameter. Default: 5000. Controls frequency sharpness of narrow harmonic bands."
    )

    col_rc1, col_rc2 = st.columns(2)
    with col_rc1:
        spec_contrast = st.slider(
            "Contrast",
            min_value=10,
            max_value=100,
            value=80,
            step=1,
            help="Raven Pro Contrast parameter. Default: 80. Narrows dynamic range to suppress background noise."
        )
    with col_rc2:
        spec_brightness = st.slider(
            "Brightness",
            min_value=10,
            max_value=100,
            value=52,
            step=1,
            help="Raven Pro Brightness parameter. Default: 52. Sets colormap floor threshold."
        )

    spec_cmap = st.selectbox(
        "Spectrogram Colormap",
        options=["viridis", "magma", "inferno", "gray_r", "cividis", "turbo"],
        index=0,
        help="Colormap for display. 'gray_r' matches Raven Pro's classic inverted grayscale palette."
    )

    max_spec_freq = st.slider(
        "Spectrogram Max Frequency (Hz)",
        min_value=200,
        max_value=1200,
        value=800,
        step=50,
        help="Frequency cap for visual spectrograms. Default is 800 Hz."
    )

    raven_max_freq = st.slider(
        "Raven Annotation Max Freq (Hz)",
        min_value=200,
        max_value=1000,
        value=600,
        step=50,
        help="Max frequency for Raven Pro selection tables. Constraint: 600 Hz."
    )

    st.markdown("---")
    st.subheader("Feature Projection")

    proj_method = st.radio(
        "Feature Space Projection",
        options=["UMAP", "t-SNE", "PCA"],
        index=0,
        help="Default is UMAP. Embeddings from ResNet-18 layer4 (512-dim) are projected second-by-second."
    )

    st.markdown("---")
    st.subheader("Audio Playback Enhancement")
    st.caption("Default audio gain boost set to +30 dB and normal 1.0x playback speed as requested.")

    gain_boost_db = st.slider(
        "Audio Gain Boost (dB)",
        min_value=0.0,
        max_value=40.0,
        value=30.0,
        step=1.0,
        help="Boosts quiet underwater vocalizations with soft limiting. Default: +30 dB."
    )

    playback_speed = st.select_slider(
        "Playback Speed",
        options=[0.25, 0.5, 0.75, 1.0, 1.25, 1.5],
        value=1.0,
        format_func=lambda x: f"{x}x {'(Slowed 4x)' if x==0.25 else '(Half Speed)' if x==0.5 else '(Slowed 25%)' if x==0.75 else '(Normal Speed)' if x==1.0 else '(Faster)'}",
        help="Controls playback speed. Default: 1.0x (Normal speed)."
    )

    low_cut_filter = st.checkbox("Filter Low-Frequency Sea Noise (<40 Hz)", value=True)

# -----------------------------------------------------------------------------
# MAIN APPLICATION INTERFACE
# -----------------------------------------------------------------------------
st.markdown('<div class="main-title">Grey Seal (<i>Halichoerus grypus</i>) Vocalization Detector</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Passive Acoustic Monitoring (PAM) Ecoacoustic Transfer Learning & Interactive Manifold Explorer</div>', unsafe_allow_html=True)

# Initialize Session State
if "analysis_results" not in st.session_state:
    st.session_state["analysis_results"] = None
if "selected_time_sec" not in st.session_state:
    st.session_state["selected_time_sec"] = None
if "batch_run_dir" not in st.session_state:
    st.session_state["batch_run_dir"] = None
if "selected_gallery_times" not in st.session_state:
    st.session_state["selected_gallery_times"] = []
if "multiselect_gallery_points" not in st.session_state:
    st.session_state["multiselect_gallery_points"] = []
if "last_chart_fingerprint" not in st.session_state:
    st.session_state["last_chart_fingerprint"] = None

# -----------------------------------------------------------------------------
# REUSABLE GALLERY CONTENT RENDERER (USED BOTH IN MODAL DIALOG & INLINE)
# -----------------------------------------------------------------------------
def render_single_gallery_item(t_sec, audio_clip, audio_full, sr, win_df, base_stem, pt_num,
                               max_freq, cmap, focus, contrast, brightness, gain, speed, key_pfx,
                               threshold=0.90, events_df=None):
    """Renders a single point's spectrogram, metadata, audio player, and download buttons."""
    # Check if this point falls inside an aggregated detection event
    call_dur = engine.WINDOW_SEC
    conf_pct = 0.0
    conf_prob = 0.0
    snr_val = 0.0
    is_event_match = False

    if events_df is not None and not events_df.empty:
        ev_match = events_df[
            ((t_sec >= events_df["Begin Time (s)"] - 0.05) & (t_sec <= events_df["End Time (s)"] + 0.05)) |
            np.isclose(events_df["Begin Time (s)"], t_sec, atol=0.2)
        ]
        if not ev_match.empty:
            ev_row = ev_match.iloc[0]
            conf_prob = float(ev_row["Confidence_Probability"])
            conf_pct = float(ev_row["Confidence (%)"])
            snr_val = float(ev_row["Call_Band_SNR_dB"])
            call_dur = float(ev_row["Duration (s)"])
            # Anchor to event start time for the rectangle display
            t_sec = float(ev_row["Begin Time (s)"])
            is_event_match = True

    if not is_event_match:
        # Find exact or closest window match
        diffs = np.abs(win_df["Start Time (s)"] - t_sec)
        closest_idx = diffs.idxmin()
        if diffs.loc[closest_idx] < 0.3:
            row = win_df.loc[closest_idx]
            conf_pct = float(row["Confidence_Percent"])
            conf_prob = float(row["Confidence_Probability"])
            snr_val = float(row["Call_Band_SNR_dB"])

    is_gs = (conf_pct >= threshold * 100.0)

    t_hhmmss = engine.format_hh_mm_ss(t_sec)
    badge_color = "#16A34A" if is_gs else "#64748B"
    badge_label = "🦭 GREY SEAL" if is_gs else "🌊 BACKGROUND"
    dur_str = f" | Dur: <b>{call_dur:.2f}s</b>" if call_dur > 1.0 else ""

    with st.container(border=True):
        st.markdown(
            f"<div style='display:flex; justify-content:space-between; align-items:center; margin-bottom:6px;'>"
            f"<span style='font-weight:700; font-size:1.05rem;'>#{pt_num}. Timestamp {t_hhmmss} ({t_sec:.1f}s)</span>"
            f"<span style='background:{badge_color}; color:#fff; padding:2px 8px; border-radius:4px; font-size:0.8rem; font-weight:700;'>{badge_label}</span>"
            f"</div>"
            f"<div style='font-size:0.85rem; color:#475569; margin-bottom:8px;'>"
            f"Confidence: <b>{conf_pct:.1f}%</b> | Call SNR: <b>{snr_val:.1f} dB</b>{dur_str}"
            f"</div>",
            unsafe_allow_html=True
        )

        # Generate Context Spectrogram with classification matching and duration
        fig_spec, _, _, raw_clip = engine.generate_context_spectrogram_image(
            audio_full=audio_full,
            sr=sr,
            target_time_sec=t_sec,
            max_freq_hz=max_freq,
            call_duration_sec=call_dur,
            confidence_prob=conf_prob,
            colormap=cmap,
            focus=focus,
            contrast=contrast,
            brightness=brightness,
            is_detected=is_gs
        )

        spec_img_buf = io.BytesIO()
        fig_spec.savefig(spec_img_buf, format="png", bbox_inches="tight", dpi=120)
        plt.close(fig_spec)
        img_bytes = spec_img_buf.getvalue()

        st.image(img_bytes, use_container_width=True)

        # Enhance audio for this point
        item_wav_bytes = engine.enhance_audio_playback(
            raw_clip,
            sr=sr,
            gain_db=gain,
            speed=speed,
            low_cut_hz=40.0 if low_cut_filter else 0.0
        )

        # Audio player
        st.audio(item_wav_bytes, format="audio/wav")

        # Download buttons row
        col_d1, col_d2 = st.columns(2)
        safe_time = t_hhmmss.replace(":", "-")
        with col_d1:
            st.download_button(
                "⬇️ Audio (.wav)",
                data=item_wav_bytes,
                file_name=f"{base_stem}_point{pt_num:02d}_{safe_time}_{t_sec:.1f}s.wav",
                mime="audio/wav",
                key=f"{key_pfx}_dl_wav",
                use_container_width=True
            )
        with col_d2:
            st.download_button(
                "⬇️ Spectrogram (.png)",
                data=img_bytes,
                file_name=f"{base_stem}_spec{pt_num:02d}_{safe_time}_{t_sec:.1f}s.png",
                mime="image/png",
                key=f"{key_pfx}_dl_png",
                use_container_width=True
            )


def render_gallery_content(selected_times, audio_full, sr, win_df, base_filename, prefix="dlg", threshold=0.90, events_df=None):
    """
    Renders top Raven Pro sliders, batch download tools, and the M rows x 2 columns grid
    with an active progress dialog when recalculating items.
    """
    if not selected_times:
        st.info("No points selected. Use the freehand lasso or box tool on the scatter plot or the selector above.")
        return

    st.markdown("### 🎛️ Raven Pro Tuning & Playback Controls")
    st.caption("Adjust sliders below to interactively re-render spectrograms and audio across all selected points in the gallery.")

    # Raven Pro tuning sliders on top of gallery window
    r_c1, r_c2, r_c3, r_c4 = st.columns(4)
    with r_c1:
        g_contrast = st.slider("Contrast", min_value=10, max_value=100, value=80, step=1, key=f"{prefix}_g_contrast")
        g_focus = st.slider("Focus", min_value=500, max_value=10000, value=5000, step=250, key=f"{prefix}_g_focus")
    with r_c2:
        g_brightness = st.slider("Brightness", min_value=10, max_value=100, value=52, step=1, key=f"{prefix}_g_brightness")
        g_max_freq = st.slider("Max Frequency (Hz)", min_value=200, max_value=1200, value=800, step=50, key=f"{prefix}_g_max_freq")
    with r_c3:
        g_cmap = st.selectbox("Colormap", ["viridis", "magma", "inferno", "gray_r", "cividis", "turbo"], index=0, key=f"{prefix}_g_cmap")
        g_gain = st.slider("Audio Gain Boost (dB)", min_value=0.0, max_value=40.0, value=30.0, step=1.0, key=f"{prefix}_g_gain", help="Default: 30 dB")
    with r_c4:
        g_speed = st.slider("Playback Speed", min_value=0.25, max_value=1.5, value=1.0, step=0.05, key=f"{prefix}_g_speed", help="Default: 1.0x (Normal)")

    # Prepare context audio clips
    stem = Path(base_filename).stem
    raw_clips = []
    for t_val in selected_times:
        t0_c = max(0.0, t_val - 2.0)
        t1_c = min(len(audio_full) / sr, t_val + 2.0)
        i0 = int(t0_c * sr)
        i1 = int(t1_c * sr)
        raw_clips.append(audio_full[i0:i1])

    st.markdown("---")
    st.markdown("### 📥 Batch Download for All Selected Points")
    b_col1, b_col2, b_col3 = st.columns(3)

    with b_col1:
        merged_wav_data = engine.concatenate_audio_clips(raw_clips, orig_sr=sr, gap_sec=0.25, gain_db=g_gain, speed=g_speed)
        st.download_button(
            label=f"🎵 Download Merged Single WAV ({len(selected_times)} Points)",
            data=merged_wav_data,
            file_name=f"{stem}_merged_{len(selected_times)}_points.wav",
            mime="audio/wav",
            key=f"{prefix}_btn_merged_wav",
            use_container_width=True
        )

    with b_col2:
        zip_wav_data = engine.create_audio_clips_zip(raw_clips, selected_times, orig_sr=sr, base_stem=stem, gain_db=g_gain, speed=g_speed)
        st.download_button(
            label=f"📦 Download All WAV Clips (.zip)",
            data=zip_wav_data,
            file_name=f"{stem}_selected_{len(selected_times)}_wavs.zip",
            mime="application/zip",
            key=f"{prefix}_btn_zip_wav",
            use_container_width=True
        )

    with b_col3:
        zip_spec_data = engine.create_spectrograms_zip(
            audio_full=audio_full,
            orig_sr=sr,
            timestamps=selected_times,
            base_stem=stem,
            max_freq_hz=g_max_freq,
            colormap=g_cmap,
            focus=g_focus,
            contrast=g_contrast,
            brightness=g_brightness,
            win_df=win_df,
            threshold=threshold,
            events_df=events_df
        )
        st.download_button(
            label=f"🖼️ Download All Spectrograms (.zip)",
            data=zip_spec_data,
            file_name=f"{stem}_selected_{len(selected_times)}_spectrograms.zip",
            mime="application/zip",
            key=f"{prefix}_btn_zip_spec",
            use_container_width=True
        )

    st.markdown("---")
    # M rows x 2 columns grid
    n_pts = len(selected_times)
    m_rows = (n_pts + 1) // 2
    st.markdown(f"#### 📊 Spectrogram Grid ({n_pts} Selected Points arranged in {m_rows} rows × 2 columns)")

    # Pagination safety limit for huge selections
    max_display = 40
    display_times = selected_times[:max_display]
    if n_pts > max_display:
        st.info(f"Showing first {max_display} points in the visual grid to preserve high performance. All {n_pts} points are included in the batch downloads above.")

    # Recalculation Progress Dialog / Status Indicator
    calc_status_placeholder = st.empty()
    if len(display_times) > 1:
        prog_bar = calc_status_placeholder.progress(0.0, text=f"Recalculating spectrograms for {len(display_times)} selected points...")
    else:
        prog_bar = None

    for r_idx in range(0, len(display_times), 2):
        if prog_bar is not None:
            pct_val = min(1.0, max(0.0, (r_idx + 1) / len(display_times)))
            prog_bar.progress(pct_val, text=f"Recalculating spectrograms & audio: {int(pct_val*100)}% ({r_idx + 1}/{len(display_times)} points)...")

        row_c1, row_c2 = st.columns(2)
        with row_c1:
            p1_t = display_times[r_idx]
            p1_clip = raw_clips[r_idx]
            render_single_gallery_item(
                t_sec=p1_t,
                audio_clip=p1_clip,
                audio_full=audio_full,
                sr=sr,
                win_df=win_df,
                base_stem=stem,
                pt_num=r_idx + 1,
                max_freq=g_max_freq,
                cmap=g_cmap,
                focus=g_focus,
                contrast=g_contrast,
                brightness=g_brightness,
                gain=g_gain,
                speed=g_speed,
                key_pfx=f"{prefix}_row{r_idx}_c1",
                threshold=threshold,
                events_df=events_df
            )

        if r_idx + 1 < len(display_times):
            with row_c2:
                p2_t = display_times[r_idx + 1]
                p2_clip = raw_clips[r_idx + 1]
                render_single_gallery_item(
                    t_sec=p2_t,
                    audio_clip=p2_clip,
                    audio_full=audio_full,
                    sr=sr,
                    win_df=win_df,
                    base_stem=stem,
                    pt_num=r_idx + 2,
                    max_freq=g_max_freq,
                    cmap=g_cmap,
                    focus=g_focus,
                    contrast=g_contrast,
                    brightness=g_brightness,
                    gain=g_gain,
                    speed=g_speed,
                    key_pfx=f"{prefix}_row{r_idx}_c2",
                    threshold=threshold,
                    events_df=events_df
                )

    if prog_bar is not None:
        calc_status_placeholder.empty()


# Streamlit Modal Pop-Up Dialog for New Window Experience
if hasattr(st, "dialog"):
    @st.dialog("🖼️ Lasso Selected Points — Spectrogram Grid Gallery", width="large")
    def show_spectrogram_gallery_modal(selected_times, audio_full, sr, win_df, base_filename, threshold=0.90, events_df=None):
        with st.spinner(f"Recalculating spectrograms for {len(selected_times)} points in modal pop-up..."):
            render_gallery_content(selected_times, audio_full, sr, win_df, base_filename, prefix="modal", threshold=threshold, events_df=events_df)
else:
    def show_spectrogram_gallery_modal(selected_times, audio_full, sr, win_df, base_filename, threshold=0.90, events_df=None):
        st.warning("Modal dialog not natively supported in this Streamlit version; viewing inline below.")


# -----------------------------------------------------------------------------
# APPLICATION TABS SETUP
# -----------------------------------------------------------------------------
tab_single, tab_batch, tab_finetune, tab_multiclass = st.tabs([
    "🎵 Single File Explorer",
    "📁 Batch Processing",
    "🔄 Fine-Tune Model",
    "🏷️ Add New Sound Class"
])


# =============================================================================
# TAB 1: SINGLE FILE EXPLORER
# =============================================================================
with tab_single:
    st.subheader("Upload Audio File")
    uploaded_single = st.file_uploader(
        "Upload a `.wav` underwater recording (any sample rate, e.g. 96 kHz, 48 kHz, etc.)",
        type=["wav", "flac", "ogg"],
        key="single_uploader"
    )

    col_btn1, col_btn2 = st.columns([1, 4])
    with col_btn1:
        run_single_btn = st.button("🚀 Run Detector", key="btn_run_single", type="primary", use_container_width=True)

    if run_single_btn and uploaded_single is not None:
        try:
            model = get_model(st.session_state["active_model_path"])
            t0 = time.time()
            audio_bytes = uploaded_single.read()
            y, sr = engine.load_audio(audio_bytes)
            total_dur = len(y) / sr

            # Save temp file
            os.makedirs("Uploads", exist_ok=True)
            temp_path = Path("Uploads") / uploaded_single.name
            temp_path.write_bytes(audio_bytes)

            # Progress dialog showing percentage completion (20%, 30% ... 90%)
            prog_status = st.status(f"Processing **{uploaded_single.name}** ({total_dur:.1f}s audio)...", expanded=True)
            prog_bar = prog_status.progress(0.0, text="0% completed — Initializing audio detector...")

            def single_progress_cb(pct, msg):
                pct_clamped = min(1.0, max(0.0, float(pct)))
                pct_display = int(pct_clamped * 100)
                prog_bar.progress(pct_clamped, text=f"{pct_display}% completed — {msg}")

            win_df, embs, events_df = engine.run_detector_inference(
                audio_data=y,
                orig_sr=sr,
                model=model,
                filename=uploaded_single.name,
                step_sec=step_choice,
                threshold=gs_threshold,
                progress_callback=single_progress_cb
            )

            # Dimensionality Reduction
            single_progress_cb(0.95, f"Computing {proj_method} 2D manifold projection...")
            proj_coords = engine.compute_2d_projection(embs, method=proj_method)
            win_df["Dim1"] = proj_coords[:, 0]
            win_df["Dim2"] = proj_coords[:, 1]

            elapsed = time.time() - t0
            single_progress_cb(1.0, f"Detection complete! Processed in {elapsed:.1f}s.")
            prog_status.update(label=f"🎉 Detection completed in {elapsed:.1f}s! Found {len(events_df)} Grey Seal call events across {len(win_df)} windows.", state="complete", expanded=False)

            # Initialize selected gallery times consistently
            initial_sel = sorted(events_df["Begin Time (s)"].tolist()) if not events_df.empty else [0.0]
            st.session_state["selected_gallery_times"] = initial_sel
            st.session_state["multiselect_gallery_points"] = initial_sel
            st.session_state["last_chart_fingerprint"] = tuple(initial_sel)

            st.session_state["analysis_results"] = {
                "filename": uploaded_single.name,
                "audio_full": y,
                "sr": sr,
                "total_dur": total_dur,
                "win_df": win_df,
                "embs": embs,
                "events_df": events_df,
                "elapsed": elapsed,
                "saved_paths": {uploaded_single.name: str(temp_path)},
                "applied_threshold": gs_threshold
            }

            if not events_df.empty:
                st.session_state["selected_time_sec"] = float(events_df.iloc[0]["Begin Time (s)"])
            else:
                st.session_state["selected_time_sec"] = 0.0

            st.rerun()

        except Exception as e:
            st.error(f"Error during audio processing: {e}")
            import traceback
            st.code(traceback.format_exc())

    # DISPLAY SINGLE FILE RESULTS IF AVAILABLE
    res = st.session_state["analysis_results"]
    if res is not None:
        win_df = res["win_df"]
        y_audio = res["audio_full"]
        sr_audio = res["sr"]

        # Dynamically reapply threshold if slider value changed after detection run
        prev_thresh = res.get("applied_threshold", None)
        if prev_thresh is None or not np.isclose(prev_thresh, gs_threshold, atol=1e-4):
            events_df = engine.reapply_threshold(
                win_df=win_df,
                audio_data=y_audio,
                orig_sr=sr_audio,
                filename=res["filename"],
                threshold=gs_threshold
            )
            res["events_df"] = events_df
            res["applied_threshold"] = gs_threshold
        else:
            events_df = res["events_df"]

        st.markdown("---")
        # Summary KPI Metrics
        m1, m2, m3, m4, m5 = st.columns(5)
        n_pos_windows = int(win_df["Detected_GS"].sum())
        n_events = len(events_df)
        max_conf = win_df["Confidence_Probability"].max() * 100.0 if len(win_df) else 0.0
        avg_snr = events_df["Call_Band_SNR_dB"].mean() if n_events else 0.0

        with m1:
            st.markdown(f'<div class="metric-card"><div class="metric-val">{res["total_dur"]:.1f}s</div><div class="metric-label">Duration</div></div>', unsafe_allow_html=True)
        with m2:
            st.markdown(f'<div class="metric-card"><div class="metric-val">{len(win_df)}</div><div class="metric-label">{step_choice}s Windows</div></div>', unsafe_allow_html=True)
        with m3:
            st.markdown(f'<div class="metric-card"><div class="metric-val" style="color:#16A34A;">{n_events}</div><div class="metric-label">GS Events</div></div>', unsafe_allow_html=True)
        with m4:
            st.markdown(f'<div class="metric-card"><div class="metric-val">{max_conf:.1f}%</div><div class="metric-label">Peak Confidence</div></div>', unsafe_allow_html=True)
        with m5:
            st.markdown(f'<div class="metric-card"><div class="metric-val">{avg_snr:.1f} dB</div><div class="metric-label">Mean Call SNR</div></div>', unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # ---------------------------------------------------------------------
        # MANIFOLD VISUALIZATION (UMAP / t-SNE / PCA)
        # ---------------------------------------------------------------------
        st.subheader(f"📊 Feature Space Manifold Projection ({proj_method})")
        st.markdown(
            "🖌️ **Freehand Lasso & Box Selection Active!** Click and drag around any points on the scatter plot. "
            "All circled points will be extracted consistently everywhere and displayed in the **Spectrogram Grid Gallery (M rows × 2 columns)**."
        )

        win_df["Status"] = np.where(win_df["Detected_GS"] == 1, "Grey Seal Detected", "Background / Non-Seal")
        win_df["Hover_Text"] = [
            f"<b>Time:</b> {row['Time_HHMMSS']} ({row['Start Time (s)']:.1f}s)<br>"
            f"<b>P(Grey Seal):</b> {row['Confidence_Percent']:.1f}%<br>"
            f"<b>Call-Band SNR:</b> {row['Call_Band_SNR_dB']:.1f} dB<br>"
            f"<b>Peak Freq:</b> {row['Peak_Freq_Hz']:.1f} Hz"
            for _, row in win_df.iterrows()
        ]

        win_df["Start_Sec_Val"] = win_df["Start Time (s)"]
        fig_proj = px.scatter(
            win_df,
            x="Dim1",
            y="Dim2",
            color="Status",
            color_discrete_map={
                "Grey Seal Detected": "#2A9D8F",
                "Background / Non-Seal": "#94A3B8"
            },
            hover_name="Hover_Text",
            custom_data=["Start_Sec_Val", "Time_HHMMSS", "Confidence_Percent", "Call_Band_SNR_dB"],
            category_orders={"Status": ["Background / Non-Seal", "Grey Seal Detected"]},
            labels={"Dim1": f"{proj_method} Dimension 1", "Dim2": f"{proj_method} Dimension 2"},
            title=f"ResNet-18 Deep Embedding Space — {proj_method} Projection (Click & Drag to Lasso Points)",
            height=510
        )

        fig_proj.update_traces(
            marker=dict(size=12, opacity=0.85, line=dict(width=1, color="black")),
            selector=dict(name="Grey Seal Detected")
        )
        fig_proj.update_traces(
            marker=dict(size=7, opacity=0.45),
            selector=dict(name="Background / Non-Seal")
        )

        # Highlight current single active point if available
        cur_t_raw = st.session_state.get("selected_time_sec")
        cur_t = float(cur_t_raw if cur_t_raw is not None else 0.0)
        sel_row = win_df.iloc[[np.abs(win_df["Start Time (s)"] - cur_t).argmin()]] if not win_df.empty else pd.DataFrame()
        if not sel_row.empty:
            fig_proj.add_trace(
                go.Scatter(
                    x=[sel_row.iloc[0]["Dim1"]],
                    y=[sel_row.iloc[0]["Dim2"]],
                    mode="markers+text",
                    marker=dict(size=24, color="rgba(0,0,0,0)", line=dict(width=3, color="#EF4444")),
                    text=[f"🎯 {sel_row.iloc[0]['Time_HHMMSS']}"],
                    textposition="top center",
                    textfont=dict(color="#EF4444", size=12, family="sans-serif"),
                    name="Active Single Point",
                    hoverinfo="skip",
                    customdata=[[sel_row.iloc[0]["Start Time (s)"]]]
                )
            )

        fig_proj.update_layout(
            dragmode="lasso",
            clickmode="event+select",
            plot_bgcolor="#FFFFFF",
            paper_bgcolor="#FFFFFF",
            legend_title_text="Classification",
            margin=dict(l=20, r=20, t=50, b=20),
            hovermode="closest"
        )

        # Plotly chart with native selection callback
        select_event = st.plotly_chart(
            fig_proj,
            use_container_width=True,
            on_select="rerun",
            selection_mode=["points", "lasso", "box"],
            key="proj_chart",
            config={
                "modeBarButtonsToAdd": ["lasso2d", "select2d"],
                "displayModeBar": True,
                "displaylogo": False
            }
        )

        # Parse Lasso or Point Selection from Plotly callback
        selected_points = select_event.selection.get("points", []) if (select_event and hasattr(select_event, "selection")) else []
        lassoed_times = []
        if selected_points:
            for pt in selected_points:
                cdata = pt.get("customdata")
                if cdata is not None and len(cdata) > 0:
                    try:
                        lassoed_times.append(round(float(cdata[0]), 3))
                    except (ValueError, TypeError):
                        pass

        # Update session state with lasso selection if a new selection was drawn
        if lassoed_times:
            unique_lasso = sorted(list(dict.fromkeys(lassoed_times)))
            chart_fingerprint = tuple(unique_lasso)
            if chart_fingerprint != st.session_state.get("last_chart_fingerprint"):
                st.session_state["last_chart_fingerprint"] = chart_fingerprint
                st.session_state["selected_gallery_times"] = unique_lasso
                st.session_state["multiselect_gallery_points"] = unique_lasso
                st.session_state["selected_time_sec"] = unique_lasso[0]

        all_time_options = sorted(win_df["Start Time (s)"].tolist())
        if "multiselect_gallery_points" not in st.session_state:
            st.session_state["multiselect_gallery_points"] = st.session_state.get("selected_gallery_times", [])

        # Filter valid selections
        valid_selected = [t for t in st.session_state["multiselect_gallery_points"] if any(np.isclose(t, opt, atol=1e-3) for opt in all_time_options)]
        st.session_state["multiselect_gallery_points"] = valid_selected
        st.session_state["selected_gallery_times"] = valid_selected

        cur_count = len(st.session_state["multiselect_gallery_points"])

        # Selection Control Bar
        st.markdown("##### 🎯 Multi-Point Selection Controls")
        sel_c1, sel_c2, sel_c3, sel_c4 = st.columns([2, 1.3, 1.3, 1.3])
        with sel_c1:
            st.markdown(f"**Currently Selected:** `{cur_count} Points`")
        with sel_c2:
            if st.button(f"🔘 Select All Detections ({len(events_df)})", use_container_width=True, key="btn_sel_all_det"):
                all_det_times = sorted(events_df["Begin Time (s)"].tolist())
                st.session_state["selected_gallery_times"] = all_det_times
                st.session_state["multiselect_gallery_points"] = all_det_times
                st.session_state["last_chart_fingerprint"] = tuple(all_det_times)
                st.rerun()
        with sel_c3:
            if st.button("➕ Select All Seconds", use_container_width=True, key="btn_sel_all_sec"):
                all_sec_times = sorted(win_df["Start Time (s)"].tolist())
                st.session_state["selected_gallery_times"] = all_sec_times
                st.session_state["multiselect_gallery_points"] = all_sec_times
                st.session_state["last_chart_fingerprint"] = tuple(all_sec_times)
                st.rerun()
        with sel_c4:
            if st.button("🧹 Clear Selection", use_container_width=True, key="btn_clear_sel"):
                st.session_state["selected_gallery_times"] = []
                st.session_state["multiselect_gallery_points"] = []
                st.session_state["last_chart_fingerprint"] = ()
                st.rerun()

        # Multi-select widget - dynamically synchronized with session state
        def on_multiselect_changed():
            st.session_state["selected_gallery_times"] = st.session_state["multiselect_gallery_points"]
            st.session_state["last_chart_fingerprint"] = tuple(sorted(st.session_state["multiselect_gallery_points"]))

        format_func_win = lambda t: (
            f"{engine.format_hh_mm_ss(t)} ({t:.2f}s) — P(GS)={float(win_df.loc[np.abs(win_df['Start Time (s)'] - t).idxmin(), 'Confidence_Percent']):.1f}%"
            if not win_df.empty else f"{t:.2f}s"
        )

        selected_gallery_points = st.multiselect(
            "Add, remove, or inspect timestamps in selection list:",
            options=all_time_options,
            key="multiselect_gallery_points",
            format_func=format_func_win,
            on_change=on_multiselect_changed
        )
        st.session_state["selected_gallery_times"] = selected_gallery_points

        # ---------------------------------------------------------------------
        # MODAL GALLERY LAUNCHER & INLINE GRID VIEW
        # ---------------------------------------------------------------------
        st.markdown("---")
        st.subheader("🖼️ Selected Points Spectrogram Grid Gallery (M rows × 2 columns)")

        col_open_dlg, col_open_lbl = st.columns([2, 3])
        with col_open_dlg:
            open_modal = st.button(
                f"🪟 Open Gallery in Pop-Up Window ({len(selected_gallery_points)} Points)",
                type="primary",
                use_container_width=True,
                help="Opens the M rows × 2 columns gallery in a dedicated modal pop-up window."
            )
            if open_modal:
                show_spectrogram_gallery_modal(selected_gallery_points, y_audio, sr_audio, win_df, res["filename"], threshold=gs_threshold, events_df=events_df)

        with col_open_lbl:
            st.caption(
                f"Viewing {len(selected_gallery_points)} selected points. You can adjust Raven Pro sliders (Contrast, Focus, Brightness), "
                f"listen to individual audio, download individual WAV/PNG files, or download all clips as a merged single WAV or ZIP."
            )

        # Inline Expandable Gallery
        with st.expander(f"👁️ View Spectrogram Grid Gallery Inline ({len(selected_gallery_points)} Points in M × 2 Layout)", expanded=True):
            render_gallery_content(selected_gallery_points, y_audio, sr_audio, win_df, res["filename"], prefix="inline", threshold=gs_threshold, events_df=events_df)

        # ---------------------------------------------------------------------
        # SINGLE POINT CONTEXT SPECTROGRAM & SYNCHRONIZED AUDIO TRACKING
        # ---------------------------------------------------------------------
        st.markdown("---")
        st.subheader("🔍 Single Point Inspector with Synchronized Playhead Tracking")

        # Active timestamp scrubber
        col_scrub1, col_scrub2 = st.columns([2, 3])
        with col_scrub1:
            detected_times = events_df["Begin Time (s)"].tolist() if not events_df.empty else []
            detection_options = [
                f"Detection #{int(r['Selection'])}: {r['Timestamp (MM:SS.ss)']} (P={r['Confidence (%)']}%, SNR={r['Call_Band_SNR_dB']}dB)"
                for _, r in events_df.iterrows()
            ]
            if detection_options:
                chosen_opt_idx = st.selectbox(
                    "Jump to Detected Grey Seal Event:",
                    range(len(detection_options)),
                    format_func=lambda i: detection_options[i],
                    key="sel_event_dropdown"
                )
                selected_target_t = detected_times[chosen_opt_idx]
            else:
                selected_target_t = 0.0

        with col_scrub2:
            raw_slider_val = st.session_state.get("selected_time_sec")
            default_slider_val = float(raw_slider_val if raw_slider_val is not None else selected_target_t)
            default_slider_val = min(max(0.0, default_slider_val), max(1.0, float(res["total_dur"] - 1.0)))
            slider_t = st.slider(
                "Scrub to exact second in recording (s):",
                min_value=0.0,
                max_value=max(1.0, float(res["total_dur"] - 1.0)),
                value=default_slider_val,
                step=float(step_choice),
                key="scrub_slider"
            )

        if "scrub_slider" in st.session_state and st.session_state["scrub_slider"] != default_slider_val:
            st.session_state["selected_time_sec"] = slider_t
        elif detection_options and "sel_event_dropdown" in st.session_state:
            st.session_state["selected_time_sec"] = selected_target_t

        raw_active_t = st.session_state.get("selected_time_sec")
        active_t = float(raw_active_t if raw_active_t is not None else 0.0)

        # Generate Context Spectrogram Figure with Progress Spinner
        with st.spinner(f"Recalculating context spectrogram at {engine.format_hh_mm_ss(active_t)} ({active_t:.1f}s)..."):
            call_dur = engine.WINDOW_SEC
            conf_prob = None
            is_active_gs = False

            # Check if this point falls within a clustered detection event
            if events_df is not None and not events_df.empty:
                ev_match = events_df[
                    ((active_t >= events_df["Begin Time (s)"] - 0.05) & (active_t <= events_df["End Time (s)"] + 0.05)) |
                    np.isclose(events_df["Begin Time (s)"], active_t, atol=0.2)
                ]
                if not ev_match.empty:
                    ev_row = ev_match.iloc[0]
                    active_t = float(ev_row["Begin Time (s)"])
                    call_dur = float(ev_row["Duration (s)"])
                    conf_prob = float(ev_row["Confidence_Probability"])
                    is_active_gs = (conf_prob >= gs_threshold)

            if conf_prob is None:
                diffs = np.abs(win_df["Start Time (s)"] - active_t)
                closest_idx = diffs.idxmin()
                if diffs.loc[closest_idx] < 0.3:
                    conf_prob = float(win_df.loc[closest_idx, "Confidence_Probability"])
                    is_active_gs = (conf_prob >= gs_threshold)

            fig_spec, ctx_t0, ctx_t1, raw_clip = engine.generate_context_spectrogram_image(
                audio_full=y_audio,
                sr=sr_audio,
                target_time_sec=active_t,
                max_freq_hz=max_spec_freq,
                call_duration_sec=call_dur,
                confidence_prob=conf_prob,
                colormap=spec_cmap,
                focus=spec_focus,
                contrast=spec_contrast,
                brightness=spec_brightness,
                is_detected=is_active_gs
            )

            spec_buf = io.BytesIO()
            fig_spec.savefig(spec_buf, format="png", bbox_inches="tight")
            plt.close(fig_spec)
            spec_base64 = base64.b64encode(spec_buf.getvalue()).decode("utf-8")

            # Enhanced audio
            enhanced_wav_bytes = engine.enhance_audio_playback(
                raw_clip,
                sr=sr_audio,
                gain_db=gain_boost_db,
                speed=playback_speed,
                low_cut_hz=40.0 if low_cut_filter else 0.0
            )
            audio_base64 = base64.b64encode(enhanced_wav_bytes).decode("utf-8")

        # Synchronized HTML5 Audio Player
        html_player = f"""
        <div style="font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
                    background: #111827; border-radius: 12px; padding: 14px; color: #F3F4F6;
                    box-shadow: 0 4px 16px rgba(0,0,0,0.3); max-width: 950px; margin: auto;">
            <div style="position: relative; width: 100%; border-radius: 8px; overflow: hidden; background: #000; cursor: crosshair;"
                 id="spectrogram-box" title="Click anywhere on the spectrogram to jump playback">
                <img id="spec-img" src="data:image/png;base64,{spec_base64}" style="width: 100%; height: auto; display: block;" />
                <div id="playhead" style="position: absolute; top: 0; bottom: 0; left: 8.0%; width: 2.5px;
                                          background: #00FFAA; box-shadow: 0 0 10px #00FFAA, 0 0 18px #00FFAA;
                                          pointer-events: none; z-index: 100; opacity: 0.95;">
                    <div id="head-badge" style="position: absolute; top: 4px; left: 4px; background: #00FFAA;
                                                color: #000; font-size: 10px; font-weight: 800; padding: 2px 5px;
                                                border-radius: 3px; font-family: monospace;">
                        00:00.00
                    </div>
                </div>
            </div>

            <div style="display: flex; align-items: center; justify-content: space-between; margin-top: 12px;
                        padding: 8px 12px; background: #1F2937; border-radius: 8px; flex-wrap: wrap; gap: 10px;">
                <div style="display: flex; align-items: center; gap: 12px;">
                    <button id="btn-play" style="background: #2563EB; hover: #1D4ED8; color: white; border: none;
                                                padding: 7px 18px; border-radius: 6px; font-weight: 700; cursor: pointer;
                                                font-size: 13px; display: flex; align-items: center; gap: 6px;">
                        ▶ Play Clip
                    </button>
                    <span id="txt-time" style="font-family: monospace; font-size: 13px; color: #E5E7EB;">00:00.00 / 00:04.00</span>
                </div>

                <div style="display: flex; align-items: center; gap: 16px; font-size: 12px;">
                    <span style="color: #9CA3AF;">Gain: <b style="color: #00FFAA;">+{gain_boost_db:.0f} dB</b></span>
                    <span style="color: #9CA3AF;">Speed: <b style="color: #60A5FA;">{playback_speed:.2f}x</b></span>
                    <button id="btn-loop" style="background: #374151; color: #D1D5DB; border: 1px solid #4B5563;
                                                padding: 5px 10px; border-radius: 5px; cursor: pointer; font-size: 12px;">
                        🔁 Loop: Off
                    </button>
                </div>
            </div>

            <audio id="audio-player" src="data:audio/wav;base64,{audio_base64}" preload="auto"></audio>
        </div>

        <script>
            (function() {{
                const audio = document.getElementById('audio-player');
                const playhead = document.getElementById('playhead');
                const headBadge = document.getElementById('head-badge');
                const txtTime = document.getElementById('txt-time');
                const btnPlay = document.getElementById('btn-play');
                const btnLoop = document.getElementById('btn-loop');
                const box = document.getElementById('spectrogram-box');

                let isLooping = false;
                const PLOT_LEFT_PCT = 8.0;
                const PLOT_WIDTH_PCT = 90.0;
                const T0 = {ctx_t0:.3f};
                const T1 = {ctx_t1:.3f};
                const DURATION = T1 - T0;

                function formatTime(s) {{
                    const m = Math.floor(s / 60);
                    const sec = (s % 60).toFixed(2);
                    return (m < 10 ? '0' : '') + m + ':' + (sec < 10 ? '0' : '') + sec;
                }}

                btnPlay.addEventListener('click', function() {{
                    if (audio.paused) {{
                        audio.play();
                        btnPlay.innerHTML = '⏸ Pause';
                        btnPlay.style.background = '#DC2626';
                    }} else {{
                        audio.pause();
                        btnPlay.innerHTML = '▶ Play Clip';
                        btnPlay.style.background = '#2563EB';
                    }}
                }});

                btnLoop.addEventListener('click', function() {{
                    isLooping = !isLooping;
                    audio.loop = isLooping;
                    btnLoop.innerHTML = isLooping ? '🔁 Loop: ON' : '🔁 Loop: Off';
                    btnLoop.style.background = isLooping ? '#059669' : '#374151';
                }});

                audio.addEventListener('timeupdate', function() {{
                    if (!audio.duration) return;
                    const progress = audio.currentTime / audio.duration;
                    const leftPct = PLOT_LEFT_PCT + progress * PLOT_WIDTH_PCT;
                    playhead.style.left = leftPct + '%';

                    const currentAbsSec = T0 + progress * DURATION;
                    headBadge.innerText = formatTime(currentAbsSec);
                    txtTime.innerText = formatTime(audio.currentTime) + ' / ' + formatTime(audio.duration);
                }});

                audio.addEventListener('ended', function() {{
                    if (!isLooping) {{
                        btnPlay.innerHTML = '▶ Play Clip';
                        btnPlay.style.background = '#2563EB';
                        playhead.style.left = PLOT_LEFT_PCT + '%';
                    }}
                }});

                box.addEventListener('click', function(e) {{
                    const rect = box.getBoundingClientRect();
                    const clickX = e.clientX - rect.left;
                    const totalW = rect.width;
                    const clickPct = (clickX / totalW) * 100.0;

                    if (clickPct >= PLOT_LEFT_PCT && clickPct <= (PLOT_LEFT_PCT + PLOT_WIDTH_PCT)) {{
                        const frac = (clickPct - PLOT_LEFT_PCT) / PLOT_WIDTH_PCT;
                        audio.currentTime = frac * audio.duration;
                        playhead.style.left = clickPct + '%';
                        if (audio.paused) {{
                            audio.play();
                            btnPlay.innerHTML = '⏸ Pause';
                            btnPlay.style.background = '#DC2626';
                        }}
                    }}
                }});
            }})();
        </script>
        """

        components.html(html_player, height=420)

        # Fallback Audio Player & Single Clip Download
        col_aud1, col_aud2 = st.columns([3, 1])
        with col_aud1:
            st.audio(enhanced_wav_bytes, format="audio/wav")
        with col_aud2:
            st.download_button(
                label="📥 Download This Clip (.wav)",
                data=enhanced_wav_bytes,
                file_name=f"{Path(res['filename']).stem}_clip_{int(active_t):04d}s.wav",
                mime="audio/wav",
                use_container_width=True
            )

        # ---------------------------------------------------------------------
        # OUTPUT TABLES & DOWNLOAD BUTTONS
        # ---------------------------------------------------------------------
        st.markdown("---")
        st.subheader("📋 Detection Results & Acoustic Parameters")
        st.caption("Acoustic measurements: Filename, Selection, Timestamps, Frequencies, SNR, Duration, and Unit cluster count.")

        if not events_df.empty:
            st.dataframe(events_df, use_container_width=True)

            col_dl1, col_dl2 = st.columns(2)
            with col_dl1:
                raven_cols = [
                    "Selection", "View", "Channel", "Begin Time (s)", "End Time (s)",
                    "Low Freq (Hz)", "High Freq (Hz)", "GS"
                ]
                raven_df = events_df.copy()
                raven_df["High Freq (Hz)"] = raven_df["High Freq (Hz)"].clip(upper=raven_max_freq)
                raven_txt_buf = io.StringIO()
                raven_df[raven_cols].to_csv(raven_txt_buf, sep="\t", index=False)

                st.download_button(
                    label="📥 Download Raven Pro Selection Table (.txt)",
                    data=raven_txt_buf.getvalue(),
                    file_name=f"{Path(res['filename']).stem}_Raven_Annotations.txt",
                    mime="text/plain",
                    use_container_width=True
                )

            with col_dl2:
                csv_buf = io.StringIO()
                events_df.to_csv(csv_buf, index=False)
                st.download_button(
                    label="📥 Download Comprehensive Acoustic Table (.csv)",
                    data=csv_buf.getvalue(),
                    file_name=f"{Path(res['filename']).stem}_Detection_Parameters.csv",
                    mime="text/csv",
                    use_container_width=True
                )
        else:
            st.warning(f"No Grey Seal calls detected at confidence threshold {gs_threshold:.2f}. Try lowering threshold in sidebar.")


# =============================================================================
# TAB 2: BATCH PROCESSING (WITH SEPARATE ANNOTATION FILES DOWNLOAD)
# =============================================================================
with tab_batch:
    st.subheader("Batch Deployment Processing")
    st.markdown(
        """
        > **Batch Processing Mode:** Ingest and analyze multiple sound files from an acoustic deployment in one run. 
        > Full detection tables, acoustic characteristics, individual Raven selection tables (.txt for each file), 
        > and individual detection spectrograms with Raven Pro display tuning are produced and saved directly.
        """
    )

    batch_files = st.file_uploader(
        "Upload multiple `.wav` files from deployment:",
        type=["wav", "flac"],
        accept_multiple_files=True,
        key="batch_uploader"
    )

    col_b1, col_b2 = st.columns([1, 4])
    with col_b1:
        run_batch_btn = st.button("⚡ Process Entire Batch", type="primary", use_container_width=True)

    if run_batch_btn and batch_files:
        model = get_model(st.session_state["active_model_path"])
        n_total_files = len(batch_files)
        batch_start_time = time.time()

        overall_prog_bar = st.progress(0.0, text=f"Starting batch of {n_total_files} files...")
        batch_status_card = st.status(f"Processing Batch Deployment ({n_total_files} recordings)...", expanded=True)
        file_prog_bar = batch_status_card.progress(0.0, text="Initializing file analysis...")

        all_batch_events = []
        saved_paths_dict = {}
        batch_file_data = {}

        run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        batch_out_dir = Path("outputs") / f"deployment_run_{run_id}"
        batch_out_dir.mkdir(parents=True, exist_ok=True)

        for f_idx, up_file in enumerate(batch_files, start=1):
            batch_status_card.write(f"📁 **File [{f_idx}/{n_total_files}]: {up_file.name}**")

            # Save file locally
            save_dest = Path("Uploads") / up_file.name
            save_dest.parent.mkdir(exist_ok=True)
            save_dest.write_bytes(up_file.read())
            saved_paths_dict[up_file.name] = str(save_dest)

            # Per-file progress callback reporting percentage (20%, 30% ... 90%)
            def batch_file_progress_cb(pct, msg):
                pct_clamped = min(1.0, max(0.0, float(pct)))
                pct_display = int(pct_clamped * 100)
                file_prog_bar.progress(
                    pct_clamped,
                    text=f"[{f_idx}/{n_total_files}] {up_file.name}: {pct_display}% completed — {msg}"
                )

            try:
                y_b, sr_b = engine.load_audio(str(save_dest))
                win_b, _, events_b = engine.run_detector_inference(
                    audio_data=y_b,
                    orig_sr=sr_b,
                    model=model,
                    filename=up_file.name,
                    step_sec=step_choice,
                    threshold=gs_threshold,
                    progress_callback=batch_file_progress_cb
                )
                batch_file_data[up_file.name] = {
                    "win_df": win_b,
                    "audio": y_b,
                    "sr": sr_b
                }
                if not events_b.empty:
                    all_batch_events.append(events_b)
            except Exception as err:
                batch_status_card.error(f"Failed processing {up_file.name}: {err}")

            overall_pct = f_idx / n_total_files
            overall_prog_bar.progress(
                overall_pct,
                text=f"Batch Progress: {f_idx}/{n_total_files} files completed ({int(overall_pct*100)}%)"
            )

        if all_batch_events:
            combined_events_df = pd.concat(all_batch_events, ignore_index=True)
            combined_events_df["Selection"] = np.arange(1, len(combined_events_df) + 1)
        else:
            combined_events_df = pd.DataFrame(columns=[
                "Selection", "View", "Channel", "Filename", "Begin Time (s)", "End Time (s)",
                "Duration (s)", "Timestamp (MM:SS.ss)", "Low Freq (Hz)", "High Freq (Hz)",
                "Centre Frequency (Hz)", "Min Frequency (Hz)", "Max Frequency (Hz)",
                "Peak_Freq_Hz", "Call_Band_SNR_dB", "Confidence (%)", "Confidence_Probability",
                "Number of Units", "GS"
            ])

        # Automated disk export including separate annotation .txt files for each file
        batch_status_card.write("💾 Generating batch spectrograms and separate annotation files for each recording...")
        export_summary = engine.save_batch_run_results(
            output_dir=batch_out_dir,
            all_events_df=combined_events_df,
            saved_audio_paths=saved_paths_dict,
            threshold=gs_threshold,
            max_spec_freq=max_spec_freq,
            focus=spec_focus,
            contrast=spec_contrast,
            brightness=spec_brightness,
            colormap=spec_cmap,
            raven_max_freq=raven_max_freq
        )

        batch_elapsed = time.time() - batch_start_time
        batch_status_card.update(
            label=f"🎉 Batch Ingestion Completed in {batch_elapsed/60:.2f} min! Detected {len(combined_events_df)} Grey Seal calls across {n_total_files} files.",
            state="complete",
            expanded=False
        )

        st.session_state["batch_results"] = {
            "events_df": combined_events_df,
            "export_summary": export_summary,
            "out_dir": str(batch_out_dir),
            "files_list": [f.name for f in batch_files],
            "batch_file_data": batch_file_data,
            "saved_paths_dict": saved_paths_dict,
            "applied_threshold": gs_threshold
        }

    # Display Batch Results
    if "batch_results" in st.session_state:
        b_res = st.session_state["batch_results"]
        export_info = b_res["export_summary"]
        batch_file_data = b_res.get("batch_file_data", {})
        saved_paths_dict = b_res.get("saved_paths_dict", {})

        # Dynamically reapply threshold if changed after batch run
        prev_b_thresh = b_res.get("applied_threshold", None)
        if batch_file_data and (prev_b_thresh is None or not np.isclose(prev_b_thresh, gs_threshold, atol=1e-4)):
            re_events = []
            for fname, fdata in batch_file_data.items():
                ev_f = engine.reapply_threshold(
                    win_df=fdata["win_df"],
                    audio_data=fdata["audio"],
                    orig_sr=fdata["sr"],
                    filename=fname,
                    threshold=gs_threshold
                )
                if not ev_f.empty:
                    re_events.append(ev_f)
            if re_events:
                b_events = pd.concat(re_events, ignore_index=True)
                b_events["Selection"] = np.arange(1, len(b_events) + 1)
            else:
                b_events = pd.DataFrame(columns=[
                    "Selection", "View", "Channel", "Filename", "Begin Time (s)", "End Time (s)",
                    "Duration (s)", "Timestamp (MM:SS.ss)", "Low Freq (Hz)", "High Freq (Hz)",
                    "Centre Frequency (Hz)", "Min Frequency (Hz)", "Max Frequency (Hz)",
                    "Peak_Freq_Hz", "Call_Band_SNR_dB", "Confidence (%)", "Confidence_Probability",
                    "Number of Units", "GS"
                ])
            b_res["events_df"] = b_events
            b_res["applied_threshold"] = gs_threshold

            # Re-generate annotations in-memory for immediate download
            files_to_annotate = list(batch_file_data.keys()) if batch_file_data else b_res.get("files_list", [])
            new_ind, new_zip = engine.build_annotation_outputs(b_events, files_to_annotate, raven_max_freq=raven_max_freq)
            export_info["individual_annotations"] = new_ind
            export_info["ann_zip_bytes"] = new_zip
        else:
            b_events = b_res["events_df"]

        st.markdown("---")
        st.subheader("Batch Detections & Automated Output Assets")
        st.success(f"All outputs have been automatically saved to: `{b_res['out_dir']}`")

        # Top row of download buttons including separate annotations ZIP
        col_z1, col_z2, col_z3, col_z4 = st.columns(4)
        with col_z1:
            csv_data = b_events.to_csv(index=False)
            st.download_button(
                "📥 Master CSV Table",
                data=csv_data,
                file_name="Deployment_Grey_Seal_Detections.csv",
                mime="text/csv",
                use_container_width=True
            )
        with col_z2:
            raven_cols = [
                "Selection", "View", "Channel", "Begin Time (s)", "End Time (s)",
                "Low Freq (Hz)", "High Freq (Hz)", "GS"
            ]
            raven_df = b_events[raven_cols].copy() if not b_events.empty else pd.DataFrame(columns=raven_cols)
            raven_df["High Freq (Hz)"] = raven_df["High Freq (Hz)"].clip(upper=raven_max_freq)
            raven_data = raven_df.to_csv(sep="\t", index=False)
            st.download_button(
                "📥 Master Raven Table (.txt)",
                data=raven_data,
                file_name="Deployment_Raven_Selection_Table.txt",
                mime="text/plain",
                use_container_width=True
            )
        with col_z3:
            ann_zip = export_info.get("ann_zip_bytes", b"")
            st.download_button(
                "📦 All Annotations (.zip)",
                data=ann_zip,
                file_name="Deployment_Separate_Annotations.zip",
                mime="application/zip",
                use_container_width=True,
                help="Downloads all annotations as separate .txt files (one per file in batch) in a single zip archive."
            )
        with col_z4:
            spec_zip_bytes = engine.create_zip_archive(export_info["specs_dir"])
            st.download_button(
                "📦 All Spectrograms (.zip)",
                data=spec_zip_bytes,
                file_name="Deployment_Spectrograms_Batch.zip",
                mime="application/zip",
                use_container_width=True
            )

        # Section allowing individual file annotation .txt downloads
        st.markdown("---")
        st.markdown("#### 📄 Individual File Annotation Files (.txt)")
        st.caption("Each file in the batch has its own separate Raven Pro selection table (.txt). You can download them individually below or all together in the zip above:")

        ind_anns = export_info.get("individual_annotations", {})
        if ind_anns:
            for fname, ann_content in ind_anns.items():
                fstem = Path(fname).stem
                file_call_count = len(b_events[b_events["Filename"] == fname]) if (not b_events.empty and "Filename" in b_events.columns) else 0

                c_fn, c_btn = st.columns([3, 1])
                with c_fn:
                    st.markdown(f"🎵 **{fname}** — `{file_call_count} Grey Seal detections`")
                with c_btn:
                    st.download_button(
                        label=f"⬇️ {fstem}_Raven_Annotations.txt",
                        data=ann_content,
                        file_name=f"{fstem}_Raven_Annotations.txt",
                        mime="text/plain",
                        key=f"btn_dl_ind_{fstem}",
                        use_container_width=True
                    )

        st.markdown("---")
        st.markdown("#### 📋 Combined Deployment Detections Data Table")
        st.dataframe(b_events, use_container_width=True)


# =============================================================================
# TAB 3: FINE-TUNE MODEL WITH MORE DATA
# =============================================================================
with tab_finetune:
    st.subheader("🔄 Fine-Tune Model with Additional Training Data")
    st.markdown(
        """
        > **Continuous Learning & Adaptation:** Retrain your existing trained ResNet-18 model checkpoint 
        > (`Model/GreySeal_ResNet18_Best.pth`) on newly gathered audio data. This adapts the model to 
        > specific hydrophone characteristics or regional dialects while retaining baseline detection accuracy.
        """
    )

    ft_col_left, ft_col_right = st.columns([3, 2])

    with ft_col_left:
        ft_mode = st.radio(
            "Select Training Data Input Format:",
            options=[
                "Method A: Audio File (.wav) + Raven Selection Table (.txt / .csv)",
                "Method B: Separate Audio Files by Class (Grey Seal vs Non-Seal)"
            ],
            index=0,
            key="ft_mode_choice"
        )

        if "Method A" in ft_mode:
            st.caption("Upload full underwater recording(s) and a Raven Pro selection table marking Grey Seal calls.")
            ft_audio_files = st.file_uploader(
                "Upload Training Audio (.wav):",
                type=["wav", "flac"],
                accept_multiple_files=False,
                key="ft_audio_file"
            )
            ft_raven_file = st.file_uploader(
                "Upload Raven Selection Table (.txt / .csv):",
                type=["txt", "csv", "tsv"],
                accept_multiple_files=False,
                key="ft_raven_table"
            )
        else:
            st.caption("Upload separate WAV audio files for Grey Seal calls (positive) and underwater background noise (negative).")
            ft_pos_files = st.file_uploader(
                "Upload Grey Seal Call Files (.wav):",
                type=["wav"],
                accept_multiple_files=True,
                key="ft_pos_files"
            )
            ft_neg_files = st.file_uploader(
                "Upload Background / Non-Seal Files (.wav):",
                type=["wav"],
                accept_multiple_files=True,
                key="ft_neg_files"
            )

    with ft_col_right:
        st.markdown("##### ⚙️ Training Hyperparameters")
        ft_epochs = st.slider("Fine-Tuning Epochs", min_value=1, max_value=30, value=10, step=1, key="ft_epochs")
        ft_lr = st.select_slider(
            "Learning Rate",
            options=[1e-5, 5e-5, 1e-4, 5e-4, 1e-3],
            value=1e-4,
            format_func=lambda x: f"{x:.0e}",
            key="ft_lr"
        )
        ft_batch_size = st.selectbox("Batch Size", options=[8, 16, 32], index=1, key="ft_bs")
        ft_freeze = st.checkbox("Freeze Backbone (Train Classifier Head Only)", value=False, key="ft_freeze")

    st.markdown("---")
    ft_run_btn = st.button("🚀 Start Fine-Tuning Model", type="primary", use_container_width=True)

    if ft_run_btn:
        try:
            with st.spinner("Extracting 3-channel spectrogram training windows [3, 128, 68]..."):
                X_train = None
                y_train = None

                if "Method A" in ft_mode:
                    if ft_audio_files is None or ft_raven_file is None:
                        st.error("Please upload both an audio file and a Raven selection table.")
                    else:
                        audio_raw = ft_audio_files.read()
                        raven_raw = ft_raven_file.read()
                        X_train, y_train = engine.slice_training_windows_from_raven(audio_raw, raven_raw)
                else:
                    if not ft_pos_files:
                        st.error("Please upload at least one Grey Seal audio file.")
                    else:
                        pos_chunks, pos_lbls = engine.extract_chunks_from_audio_files([f.read() for f in ft_pos_files], label=1)
                        if ft_neg_files:
                            neg_chunks, neg_lbls = engine.extract_chunks_from_audio_files([f.read() for f in ft_neg_files], label=0)
                            X_train = np.concatenate([pos_chunks, neg_chunks], axis=0)
                            y_train = np.concatenate([pos_lbls, neg_lbls], axis=0)
                        else:
                            neg_chunks = np.random.normal(0, 0.5, size=pos_chunks.shape).astype(np.float32)
                            neg_lbls = np.zeros(len(neg_chunks), dtype=np.int64)
                            X_train = np.concatenate([pos_chunks, neg_chunks], axis=0)
                            y_train = np.concatenate([pos_lbls, neg_lbls], axis=0)

                if X_train is not None and len(X_train) > 0:
                    n_pos = int((y_train == 1).sum())
                    n_neg = int((y_train == 0).sum())
                    st.info(f"Dataset ready: **{len(X_train)} total windows** ({n_pos} Grey Seal calls, {n_neg} Background windows).")

                    base_model = engine.load_detector_model(st.session_state["active_model_path"])

                    ft_prog = st.progress(0.0)
                    ft_status = st.empty()

                    def ft_callback(ep, total_ep, loss, acc):
                        ft_prog.progress(ep / total_ep)
                        ft_status.markdown(f"**Epoch [{ep}/{total_ep}]** — Loss: `{loss:.4f}` | Accuracy: `{acc:.1f}%`")

                    finetuned_path = "Model/GreySeal_ResNet18_Finetuned.pth"
                    model_ft, hist_df = engine.finetune_model(
                        model=base_model,
                        X_train=X_train,
                        y_train=y_train,
                        epochs=ft_epochs,
                        lr=ft_lr,
                        batch_size=ft_batch_size,
                        freeze_backbone=ft_freeze,
                        save_path=finetuned_path,
                        progress_callback=ft_callback
                    )

                    st.success(f"🎉 Fine-tuning finished! Model saved to `{finetuned_path}`. Final Accuracy: **{hist_df.iloc[-1]['accuracy']:.1f}%**")

                    fig_ft = px.line(
                        hist_df,
                        x="epoch",
                        y=["loss", "accuracy"],
                        title="Fine-Tuning Training Progress (Loss & Accuracy)",
                        markers=True,
                        labels={"value": "Metric Value", "epoch": "Epoch"}
                    )
                    st.plotly_chart(fig_ft, use_container_width=True)

                    col_act, col_dl_ft = st.columns(2)
                    with col_act:
                        if st.button("⚡ Set Fine-Tuned Model as Active Detector", key="btn_activate_ft", type="primary", use_container_width=True):
                            st.session_state["active_model_path"] = finetuned_path
                            st.cache_resource.clear()
                            st.success(f"Active model updated to `{finetuned_path}`! Navigate to Tab 1 to run detections with your fine-tuned model.")
                            st.rerun()

                    with col_dl_ft:
                        if os.path.exists(finetuned_path):
                            pth_bytes = Path(finetuned_path).read_bytes()
                            st.download_button(
                                "📥 Download Fine-Tuned Model Weights (.pth)",
                                data=pth_bytes,
                                file_name="GreySeal_ResNet18_Finetuned.pth",
                                mime="application/octet-stream",
                                use_container_width=True
                            )
                else:
                    st.error("No valid training chunks could be extracted. Please check your uploaded files.")

        except Exception as e:
            st.error(f"Error during model fine-tuning: {e}")
            import traceback
            st.code(traceback.format_exc())


# =============================================================================
# TAB 4: ADD NEW CLASS TO MODEL (MULTI-CLASS RETRAINING)
# =============================================================================
with tab_multiclass:
    st.subheader("🏷️ Expand Model to Multi-Class Classification")
    st.markdown(
        """
        > **Multi-Species PAM Classification:** Expand the classifier head from binary (`[Non-Grey Seal, Grey Seal]`) 
        > to 3+ classes (e.g. adding *Humpback Whale*, *Harbour Seal*, *Dolphin Whistle*, or *Anthropogenic Vessel Noise*). 
        > Pre-trained weights for Grey Seal and Background are transferred and frozen or fine-tuned alongside the new class!
        """
    )

    mc_c1, mc_c2 = st.columns([3, 2])

    with mc_c1:
        new_class_name = st.text_input(
            "Enter New Sound Class Name:",
            value="Humpback Whale",
            help="E.g., Humpback Whale, Harbour Seal, Dolphin Whistle, Boat Engine, etc."
        )

        st.markdown(f"**Target Multi-Class Schema:**")
        st.markdown(f"- Class 0: `Background / Non-Seal`\n- Class 1: `Grey Seal`\n- Class 2: `⭐ {new_class_name}`")

        mc_new_files = st.file_uploader(
            f"Upload Audio Recordings for '{new_class_name}' (.wav):",
            type=["wav"],
            accept_multiple_files=True,
            key="mc_new_files"
        )

        mc_extra_seal = st.file_uploader(
            "Optional: Additional Grey Seal Call Files (.wav) for balance:",
            type=["wav"],
            accept_multiple_files=True,
            key="mc_extra_seal"
        )

    with mc_c2:
        st.markdown("##### ⚙️ Multi-Class Training Parameters")
        mc_epochs = st.slider("Training Epochs", min_value=1, max_value=30, value=10, step=1, key="mc_epochs")
        mc_lr = st.select_slider(
            "Learning Rate",
            options=[1e-5, 5e-5, 1e-4, 5e-4, 1e-3],
            value=1e-4,
            format_func=lambda x: f"{x:.0e}",
            key="mc_lr"
        )
        mc_batch_size = st.selectbox("Batch Size", options=[8, 16, 32], index=1, key="mc_bs")

    st.markdown("---")
    mc_train_btn = st.button("🚀 Retrain Model with New Class", type="primary", use_container_width=True)

    if mc_train_btn:
        if not new_class_name.strip():
            st.error("Please specify a valid class name.")
        elif not mc_new_files:
            st.error(f"Please upload audio recordings for the new class '{new_class_name}'.")
        else:
            try:
                with st.spinner(f"Extracting 3-channel spectrograms for '{new_class_name}'..."):
                    new_chunks, new_lbls = engine.extract_chunks_from_audio_files(
                        [f.read() for f in mc_new_files],
                        label=2
                    )

                    all_X = [new_chunks]
                    all_Y = [new_lbls]

                    if mc_extra_seal:
                        seal_chunks, seal_lbls = engine.extract_chunks_from_audio_files([f.read() for f in mc_extra_seal], label=1)
                        all_X.append(seal_chunks)
                        all_Y.append(seal_lbls)
                    else:
                        seal_chunks = new_chunks + np.random.normal(0, 0.2, size=new_chunks.shape).astype(np.float32)
                        seal_lbls = np.ones(len(seal_chunks), dtype=np.int64)
                        all_X.append(seal_chunks)
                        all_Y.append(seal_lbls)

                    bg_chunks = np.random.normal(0, 0.4, size=new_chunks.shape).astype(np.float32)
                    bg_lbls = np.zeros(len(bg_chunks), dtype=np.int64)
                    all_X.append(bg_chunks)
                    all_Y.append(bg_lbls)

                    X_mc = np.concatenate(all_X, axis=0)
                    y_mc = np.concatenate(all_Y, axis=0)

                    st.info(f"Dataset assembled: **{len(X_mc)} total 1s windows** across 3 classes: [Background, Grey Seal, {new_class_name}].")

                    base_model = engine.load_detector_model(st.session_state["active_model_path"])
                    extended_model, class_names = engine.expand_model_classes(
                        model=base_model,
                        new_classes_list=[new_class_name.strip()]
                    )

                    mc_prog = st.progress(0.0)
                    mc_status = st.empty()

                    def mc_callback(ep, total_ep, loss, acc):
                        mc_prog.progress(ep / total_ep)
                        mc_status.markdown(f"**Epoch [{ep}/{total_ep}]** — Loss: `{loss:.4f}` | Multi-Class Accuracy: `{acc:.1f}%`")

                    mc_save_path = "Model/MultiClass_ResNet18_Best.pth"
                    trained_mc_model, mc_hist = engine.train_multiclass_model(
                        model=extended_model,
                        X_train=X_mc,
                        y_train=y_mc,
                        class_names=class_names,
                        epochs=mc_epochs,
                        lr=mc_lr,
                        batch_size=mc_batch_size,
                        save_path=mc_save_path,
                        progress_callback=mc_callback
                    )

                    st.success(f"🎉 Multi-class retraining complete! Saved to `{mc_save_path}`. Final Accuracy: **{mc_hist.iloc[-1]['accuracy']:.1f}%**")

                    fig_mc = px.line(
                        mc_hist,
                        x="epoch",
                        y=["loss", "accuracy"],
                        title=f"Multi-Class Training Curves (Adding '{new_class_name}')",
                        markers=True,
                        labels={"value": "Metric", "epoch": "Epoch"}
                    )
                    st.plotly_chart(fig_mc, use_container_width=True)

                    col_dl_mc1, col_dl_mc2 = st.columns(2)
                    with col_dl_mc1:
                        if os.path.exists(mc_save_path):
                            pth_bytes = Path(mc_save_path).read_bytes()
                            st.download_button(
                                "📥 Download Multi-Class Model (.pth)",
                                data=pth_bytes,
                                file_name="MultiClass_ResNet18_Best.pth",
                                mime="application/octet-stream",
                                use_container_width=True
                            )
                    with col_dl_mc2:
                        json_path = Path(mc_save_path).with_suffix(".json")
                        if json_path.exists():
                            st.download_button(
                                "📥 Download Class Mapping Config (.json)",
                                data=json_path.read_text(),
                                file_name="MultiClass_ResNet18_Config.json",
                                mime="application/json",
                                use_container_width=True
                            )

            except Exception as e:
                st.error(f"Error during multi-class retraining: {e}")
                import traceback
                st.code(traceback.format_exc())


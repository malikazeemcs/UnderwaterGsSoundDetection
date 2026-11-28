import os
import sys
import io
import time
import zipfile
from pathlib import Path
from datetime import datetime

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
sys.modules["tensorflow"] = None

import torch
import torch.nn as nn
import torchvision.models as models
import numpy as np
import pandas as pd
import scipy.signal as signal
from scipy.ndimage import uniform_filter
import soundfile as sf
import librosa
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import umap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# -----------------------------------------------------------------------------
# CONSTANTS & CONFIGURATION
# -----------------------------------------------------------------------------
TARGET_SR = 2400          # Downsampled sample rate (0 - 1200 Hz Nyquist)
WINDOW_SEC = 1.0          # 1.0-second classification window
WINDOW_SAMPLES = int(WINDOW_SEC * TARGET_SR)  # 2400 samples
FREQ_MIN_HZ = 10.0
FREQ_MAX_HZ = 610.0
DEFAULT_RAVEN_MAX_FREQ = 600.0  # User constraint: max frequency in annotations <= 600 Hz
DEFAULT_SPEC_MAX_FREQ = 800.0   # User constraint: spectrogram max frequency 800 Hz

SOS_HP = signal.butter(4, 25.0, btype="highpass", fs=TARGET_SR, output="sos")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -----------------------------------------------------------------------------
# NEURAL NETWORK ARCHITECTURE
# -----------------------------------------------------------------------------
class PretrainedSealResNet18(nn.Module):
    """
    Pretrained ResNet-18 fine-tuned for 3-channel underwater acoustic spectrograms.
    Input shape: [B, 3, 128, 68]
    Output: Logits [B, 2] and feature embeddings [B, 512]
    """
    def __init__(self, dropout=0.35):
        super().__init__()
        base = models.resnet18(weights=None)
        self.stem = nn.Sequential(base.conv1, base.bn1, base.relu, base.maxpool)
        self.layer1 = base.layer1
        self.layer2 = base.layer2
        self.layer3 = base.layer3
        self.layer4 = base.layer4
        self.avgpool = base.avgpool
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(512, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout * 0.5),
            nn.Linear(64, 2)
        )

    def extract_feature_maps(self, x):
        h = self.stem(x)
        h = self.layer1(h)
        h = self.layer2(h)
        h3 = self.layer3(h)
        h4 = self.layer4(h3)
        return h3, h4

    def forward(self, x, return_embedding=False):
        _, h4 = self.extract_feature_maps(x)
        emb = torch.flatten(self.avgpool(h4), 1)
        logits = self.classifier(emb)
        if return_embedding:
            return logits, emb
        return logits


def load_detector_model(model_path="Model/GreySeal_ResNet18_Best.pth"):
    """Loads model weights and returns the evaluated model."""
    model = PretrainedSealResNet18()
    if not os.path.exists(model_path):
        # Look in alternate paths
        alt = Path("Model") / "GreySeal_ResNet18_Best.pth"
        if alt.exists():
            model_path = str(alt)
        else:
            raise FileNotFoundError(f"Model checkpoint not found at {model_path}")

    checkpoint = torch.load(model_path, map_location=DEVICE, weights_only=False)
    if "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)
    model.to(DEVICE)
    model.eval()
    return model


# -----------------------------------------------------------------------------
# AUDIO & SPECTROGRAM PROCESSING
# -----------------------------------------------------------------------------
def load_audio(file_path_or_bytes):
    """
    Loads any audio format, converts to mono float32, and returns (audio_mono, sample_rate).
    """
    if isinstance(file_path_or_bytes, (str, Path)):
        data, sr = sf.read(str(file_path_or_bytes))
    else:
        # File-like or bytes
        data, sr = sf.read(io.BytesIO(file_path_or_bytes))

    if data.ndim > 1:
        data = data.mean(axis=1)
    return data.astype(np.float32), int(sr)


def resample_to_target_sr(y, orig_sr, target_sr=TARGET_SR):
    """Resamples audio to target rate (default 2400 Hz) using polyphase filtering."""
    if orig_sr == target_sr:
        return y
    gcd = np.gcd(orig_sr, target_sr)
    up = target_sr // gcd
    down = orig_sr // gcd
    return signal.resample_poly(y, up, down).astype(np.float32)


def compute_3ch_spectrogram(chunk_2400):
    """
    Computes 3-channel input [3, 128, 68] covering 10-610 Hz:
      - Ch 0: Standardized Log-Power Spectrogram (dB)
      - Ch 1: Frequency-wise Background-Subtracted SNR Spectrogram
      - Ch 2: Local Harmonic Pulse Contrast
    """
    chunk = chunk_2400 - chunk_2400.mean()
    sig_filt = signal.sosfiltfilt(SOS_HP, chunk)

    f, t, Zxx = signal.stft(sig_filt, fs=TARGET_SR, nperseg=256, noverlap=220, nfft=512)
    mask = (f >= FREQ_MIN_HZ) & (f <= FREQ_MAX_HZ)
    f_sub = f[mask][:128]
    mag2 = np.abs(Zxx[mask][:128, :]) ** 2
    P_db = 10.0 * np.log10(mag2 + 1e-10)

    # Channel 0: Log-Power
    ch0 = (P_db - P_db.mean()) / (P_db.std() + 1e-6)

    # Channel 1: Background-Subtracted SNR (25th percentile background floor)
    bg_f = np.percentile(P_db, 25, axis=1, keepdims=True)
    snr_db = np.maximum(0.0, P_db - bg_f)
    ch1 = (snr_db - snr_db.mean()) / (snr_db.std() + 1e-6)

    # Channel 2: Harmonic Pulse Contrast
    smooth_tf = uniform_filter(P_db, size=(3, 5))
    wide_bg = uniform_filter(P_db, size=(25, 25))
    harm = smooth_tf - wide_bg
    ch2 = (harm - harm.mean()) / (harm.std() + 1e-6)

    spec_3ch = np.stack([ch0, ch1, ch2], axis=0).astype(np.float32)
    return spec_3ch, P_db, snr_db, f_sub, t


def format_timestamp(sec):
    """Formats seconds as HH:MM:SS.ss."""
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = sec % 60
    return f"{h:02d}:{m:02d}:{s:05.2f}"


def format_hh_mm_ss(sec):
    """Formats seconds as HH:MM:SS."""
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = int(sec % 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


# -----------------------------------------------------------------------------
# FULL AUDIO INFERENCE & ACOUSTIC FEATURE EXTRACTION
# -----------------------------------------------------------------------------
def run_detector_inference(
    audio_data,
    orig_sr,
    model,
    filename="audio.wav",
    step_sec=1.0,
    threshold=0.90,
    batch_size=64,
    progress_callback=None
):
    """
    Performs second-by-second (or step_sec) inference across the recording.
    Returns:
      - window_df: DataFrame of every evaluated window with time, P(GS), embeddings
      - embeddings: (N_windows, 512) feature matrix
      - detected_events_df: DataFrame of detected vocalizations with all acoustic characteristics
    """
    if progress_callback:
        progress_callback(0.05, f"Resampling audio to {TARGET_SR} Hz...")

    # 1. Resample full audio to 2400 Hz for detector
    y_2400 = resample_to_target_sr(audio_data, orig_sr, TARGET_SR)
    total_dur_sec = len(audio_data) / orig_sr

    step_samples = int(step_sec * TARGET_SR)
    window_samples = WINDOW_SAMPLES

    # Slicing timestamps
    start_samples = np.arange(0, len(y_2400) - window_samples + 1, step_samples)
    if len(start_samples) == 0:
        # Audio too short
        pad_len = window_samples - len(y_2400)
        y_2400 = np.pad(y_2400, (0, pad_len))
        start_samples = np.array([0])

    n_samples = len(start_samples)
    if progress_callback:
        progress_callback(0.10, f"Extracting spectrogram features (10% completed across {n_samples} windows)...")

    # 2. Extract spectrograms in batches
    specs_list = []
    win_records = []
    f_sub_ref = None

    report_step = max(1, n_samples // 10)
    for idx, s_idx in enumerate(start_samples):
        t_start = float(s_idx) / TARGET_SR
        t_end = t_start + WINDOW_SEC
        chunk = y_2400[s_idx : s_idx + window_samples]

        spec_3ch, P_db, snr_db, f_sub, _ = compute_3ch_spectrogram(chunk)
        if f_sub_ref is None:
            f_sub_ref = f_sub

        # Quick acoustic measurements for the window
        seal_band = (f_sub >= 90.0) & (f_sub <= 400.0)
        if np.any(seal_band):
            snr_band = snr_db[seal_band]
            peak_f_idx = np.argmax(snr_band.mean(axis=1))
            peak_freq = float(f_sub[seal_band][peak_f_idx])
            call_snr = float(np.percentile(snr_band, 95))
        else:
            peak_freq = np.nan
            call_snr = 0.0

        specs_list.append(spec_3ch)
        win_records.append({
            "Filename": filename,
            "Start Time (s)": round(t_start, 3),
            "End Time (s)": round(t_end, 3),
            "Timestamp": format_timestamp(t_start),
            "Timestamp_End": format_timestamp(t_end),
            "Time_HHMMSS": format_hh_mm_ss(t_start),
            "Peak_Freq_Hz": round(peak_freq, 1),
            "Call_Band_SNR_dB": round(call_snr, 2)
        })

        if progress_callback and ((idx + 1) % report_step == 0 or idx == n_samples - 1):
            pct = 0.10 + 0.40 * ((idx + 1) / n_samples)
            progress_callback(pct, f"Calculating spectrograms: {int(pct * 100)}% completed ({idx + 1}/{n_samples} windows)...")

    # 3. Batched model inference
    all_probs = []
    all_embs = []

    model.eval()
    n_batches = max(1, (len(specs_list) + batch_size - 1) // batch_size)
    if progress_callback:
        progress_callback(0.50, f"Running ResNet-18 neural network inference: 50% completed...")

    with torch.no_grad():
        for b_idx, b_start in enumerate(range(0, len(specs_list), batch_size)):
            b_specs = specs_list[b_start : b_start + batch_size]
            b_tensor = torch.as_tensor(np.stack(b_specs), dtype=torch.float32, device=DEVICE)
            logits, embs = model(b_tensor, return_embedding=True)
            probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
            all_probs.extend(probs.tolist())
            all_embs.append(embs.cpu().numpy())

            if progress_callback:
                pct = 0.50 + 0.40 * ((b_idx + 1) / n_batches)
                progress_callback(pct, f"Running ResNet-18 neural network: {int(pct * 100)}% completed (Batch {b_idx + 1}/{n_batches})...")

    all_embs = np.concatenate(all_embs, axis=0) if len(all_embs) else np.empty((0, 512))

    df_win = pd.DataFrame(win_records)
    df_win["Confidence_Probability"] = all_probs
    df_win["Confidence_Percent"] = np.round(np.array(all_probs) * 100.0, 2)
    df_win["Detected_GS"] = (df_win["Confidence_Probability"] >= threshold).astype(int)

    if progress_callback:
        progress_callback(0.92, "Clustering detection events and measuring acoustic parameters: 92% completed...")

    # 4. Group contiguous positive windows into coherent detection events / units
    events = cluster_detection_events(
        df_win[df_win["Detected_GS"] == 1].reset_index(drop=True),
        audio_data,
        orig_sr,
        filename,
        f_sub_ref
    )

    if progress_callback:
        progress_callback(1.0, f"Analysis complete: 100% completed ({len(events)} Grey Seal calls identified)!")

    return df_win, all_embs, events


def reapply_threshold(win_df, audio_data, orig_sr, filename, threshold):
    """
    Re-applies a new confidence threshold to an already-computed window table
    (no model inference needed). Updates win_df["Detected_GS"] in place and
    returns a freshly clustered events DataFrame.
    """
    win_df["Detected_GS"] = (win_df["Confidence_Probability"] >= threshold).astype(int)
    pos_df = win_df[win_df["Detected_GS"] == 1].reset_index(drop=True)
    return cluster_detection_events(pos_df, audio_data, orig_sr, filename, None)


def build_annotation_outputs(all_events_df, filenames, raven_max_freq=DEFAULT_RAVEN_MAX_FREQ):
    """
    Builds per-file Raven annotation text (in memory) and a zip of them,
    from the given (threshold-filtered) events table.
    """
    raven_cols = [
        "Selection", "View", "Channel", "Begin Time (s)", "End Time (s)",
        "Low Freq (Hz)", "High Freq (Hz)", "GS"
    ]
    individual = {}
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for fname in filenames:
            if not all_events_df.empty and "Filename" in all_events_df.columns:
                f_events = all_events_df[all_events_df["Filename"] == fname].copy()
            else:
                f_events = pd.DataFrame(columns=raven_cols)
            if not f_events.empty:
                f_events["Selection"] = np.arange(1, len(f_events) + 1)
                f_raven = f_events[raven_cols].copy()
                f_raven["High Freq (Hz)"] = f_raven["High Freq (Hz)"].clip(upper=raven_max_freq)
            else:
                f_raven = pd.DataFrame(columns=raven_cols)
            txt = f_raven.to_csv(sep="\t", index=False)
            individual[fname] = txt
            zf.writestr(f"{Path(fname).stem}_Raven_Annotations.txt", txt)
    return individual, buf.getvalue()


def cluster_detection_events(pos_df, audio_data, orig_sr, filename, f_sub_ref):
    """
    Groups contiguous or overlapping detected 1-second windows into acoustic events.
    Calculates detailed acoustic metrics requested by manager:
      - Centre Frequency (Hz)
      - Min / Max Frequency (Hz)
      - Call-Band SNR (dB)
      - Duration (s)
      - Number of Units
    """
    if len(pos_df) == 0:
        return pd.DataFrame(columns=[
            "Selection", "View", "Channel", "Filename", "Begin Time (s)", "End Time (s)",
            "Duration (s)", "Timestamp (MM:SS.ss)", "Low Freq (Hz)", "High Freq (Hz)",
            "Centre Frequency (Hz)", "Min Frequency (Hz)", "Max Frequency (Hz)",
            "Peak_Freq_Hz", "Call_Band_SNR_dB", "Confidence (%)", "Confidence_Probability",
            "Number of Units", "GS"
        ])

    groups = []
    cur_group = [pos_df.iloc[0].to_dict()]

    for i in range(1, len(pos_df)):
        prev = cur_group[-1]
        nxt = pos_df.iloc[i].to_dict()

        # If next window overlaps or touches within 0.1s
        if nxt["Start Time (s)"] <= prev["End Time (s)"] + 0.15:
            cur_group.append(nxt)
        else:
            groups.append(cur_group)
            cur_group = [nxt]
    groups.append(cur_group)

    events_rows = []
    for sel_id, grp in enumerate(groups, start=1):
        begin_t = grp[0]["Start Time (s)"]
        end_t = grp[-1]["End Time (s)"]
        dur_t = round(end_t - begin_t, 3)
        n_units = len(grp)

        max_prob = max(w["Confidence_Probability"] for w in grp)
        peak_freqs = [w["Peak_Freq_Hz"] for w in grp if not np.isnan(w["Peak_Freq_Hz"])]
        peak_freq = float(np.mean(peak_freqs)) if peak_freqs else 220.0
        snrs = [w["Call_Band_SNR_dB"] for w in grp]
        call_snr = float(np.mean(snrs))

        # Detailed acoustic measurements from raw audio
        s_start_sample = int(max(0, begin_t * orig_sr))
        s_end_sample = int(min(len(audio_data), end_t * orig_sr))
        seg_raw = audio_data[s_start_sample:s_end_sample]

        acoustics = measure_acoustic_properties(seg_raw, orig_sr, fallback_peak=peak_freq)

        events_rows.append({
            "Selection": sel_id,
            "View": "Spectrogram 1",
            "Channel": 1,
            "Filename": filename,
            "Begin Time (s)": round(begin_t, 3),
            "End Time (s)": round(end_t, 3),
            "Duration (s)": dur_t,
            "Timestamp (MM:SS.ss)": f"{format_timestamp(begin_t)} - {format_timestamp(end_t)}",
            "Low Freq (Hz)": round(acoustics["min_freq_hz"], 1),
            "High Freq (Hz)": min(DEFAULT_RAVEN_MAX_FREQ, round(acoustics["max_freq_hz"], 1)),
            "Centre Frequency (Hz)": round(acoustics["center_freq_hz"], 1),
            "Min Frequency (Hz)": round(acoustics["min_freq_hz"], 1),
            "Max Frequency (Hz)": min(DEFAULT_RAVEN_MAX_FREQ, round(acoustics["max_freq_hz"], 1)),
            "Peak_Freq_Hz": round(peak_freq, 1),
            "Call_Band_SNR_dB": round(call_snr, 2),
            "Confidence (%)": round(max_prob * 100.0, 2),
            "Confidence_Probability": round(max_prob, 4),
            "Number of Units": n_units,
            "GS": 1
        })

    return pd.DataFrame(events_rows)


def measure_acoustic_properties(segment, sr, fallback_peak=220.0):
    """
    Computes spectral centroid (center frequency), -20dB energy min/max frequency,
    and robust SNR within the detection segment.
    """
    if len(segment) < 64:
        return {
            "center_freq_hz": fallback_peak,
            "min_freq_hz": 20.0,
            "max_freq_hz": DEFAULT_RAVEN_MAX_FREQ,
            "snr_db": 10.0
        }

    x = segment.astype(np.float64) - np.mean(segment)
    window = np.hanning(len(x))
    power = np.abs(np.fft.rfft(x * window)) ** 2
    freqs = np.fft.rfftfreq(len(x), 1.0 / sr)

    # Focus on marine ecoacoustics band 10 - 800 Hz
    mask = (freqs >= 15.0) & (freqs <= 800.0)
    if not np.any(mask) or np.max(power[mask]) <= 0:
        return {
            "center_freq_hz": fallback_peak,
            "min_freq_hz": 20.0,
            "max_freq_hz": DEFAULT_RAVEN_MAX_FREQ,
            "snr_db": 10.0
        }

    freqs_sub = freqs[mask]
    power_sub = power[mask]

    center = float(np.sum(freqs_sub * power_sub) / (np.sum(power_sub) + 1e-12))
    peak_p = np.max(power_sub)
    active = freqs_sub[power_sub >= 0.05 * peak_p]  # -13 dB bandwidth

    min_f = float(active.min()) if len(active) else 20.0
    max_f = float(active.max()) if len(active) else DEFAULT_RAVEN_MAX_FREQ

    # Bounded between biological bounds
    min_f = max(15.0, min_f)
    max_f = min(DEFAULT_RAVEN_MAX_FREQ, max(max_f, min_f + 50.0))

    return {
        "center_freq_hz": center,
        "min_freq_hz": min_f,
        "max_freq_hz": max_f
    }


# -----------------------------------------------------------------------------
# DIMENSIONALITY REDUCTION (UMAP, t-SNE, PCA)
# -----------------------------------------------------------------------------
def compute_2d_projection(embeddings, method="UMAP", random_state=42):
    """
    Computes 2D projection using UMAP (default), t-SNE, or PCA.
    Standardizes feature space prior to manifold reduction.
    """
    n_samples = len(embeddings)
    if n_samples < 3:
        # Trivial fallback
        return np.zeros((n_samples, 2), dtype=np.float32)

    scaler = StandardScaler()
    emb_scaled = scaler.fit_transform(embeddings)

    if method == "UMAP":
        n_neighbors = min(15, max(2, n_samples - 1))
        reducer = umap.UMAP(
            n_components=2,
            n_neighbors=n_neighbors,
            min_dist=0.15,
            random_state=random_state
        )
        coords = reducer.fit_transform(emb_scaled)
    elif method == "t-SNE":
        perp = min(30, max(2, n_samples // 4))
        reducer = TSNE(
            n_components=2,
            perplexity=perp,
            init="pca",
            learning_rate="auto",
            random_state=random_state
        )
        coords = reducer.fit_transform(emb_scaled)
    else:  # PCA
        reducer = PCA(n_components=2, random_state=random_state)
        coords = reducer.fit_transform(emb_scaled)

    return coords


# -----------------------------------------------------------------------------
# CONTEXT SPECTROGRAM GENERATION WITH BOUNDING BOX & RAVEN PRO TUNING
# -----------------------------------------------------------------------------
def generate_context_spectrogram_image(
    audio_full,
    sr,
    target_time_sec,
    max_freq_hz=DEFAULT_SPEC_MAX_FREQ,
    call_duration_sec=WINDOW_SEC,
    confidence_prob=None,
    colormap="viridis",
    focus=5000,
    contrast=80,
    brightness=52,
    is_detected=True
):
    """
    Generates a high-quality context spectrogram starting 2 seconds before
    and ending 2 seconds after the target detection (4 seconds total context).
    Supports Raven Pro parameters:
      - Focus (500 - 10000): maps to filter bandwidth / FFT window size (higher = sharper harmonics)
      - Contrast (10 - 100): steepness of colormap dynamic range (default 80)
      - Brightness (10 - 100): colormap floor / background threshold (default 52)
    Draws a face-detection style target bounding box around the detection second.
    Returns:
      - fig: matplotlib figure
      - win_start_s, win_end_s: exact timestamps of context window
      - audio_clip: raw audio array of the context window
    """
    total_dur = len(audio_full) / sr

    # Ensure context window covers at least 2 seconds before start and 2 seconds after end
    event_dur = max(0.1, float(call_duration_sec))
    win_start_s = max(0.0, target_time_sec - 2.0)
    win_end_s = min(total_dur, target_time_sec + event_dur + 2.0)

    # Ensure at least 4-second span where possible
    min_span = max(4.0, event_dur + 2.0)
    if win_end_s - win_start_s < min_span and total_dur >= min_span:
        if win_start_s == 0.0:
            win_end_s = min(total_dur, min_span)
        elif win_end_s == total_dur:
            win_start_s = max(0.0, total_dur - min_span)

    # Slice audio
    idx_start = int(win_start_s * sr)
    idx_end = int(win_end_s * sr)
    audio_clip = audio_full[idx_start:idx_end]

    # Target processing sample rate: 4800 Hz covers up to 2400 Hz Nyquist with fine frequency resolution
    target_spec_sr = 4800 if sr > 4800 else sr
    if sr != target_spec_sr:
        clip_proc = signal.resample_poly(audio_clip, target_spec_sr, sr)
    else:
        clip_proc = audio_clip

    # Raven Pro Focus mapping: Focus (500 - 10000) controls FFT window size
    nperseg = int(np.clip(focus / 5000.0 * 1024, 256, 4096))
    noverlap = int(nperseg * 0.90)  # 90% overlap for smooth temporal continuity
    nfft = int(max(nperseg, 2048))  # Zero-padded FFT for fine frequency bins

    f, t, Sxx = signal.spectrogram(
        clip_proc,
        fs=target_spec_sr,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        nfft=nfft,
        scaling="density",
        mode="magnitude"
    )

    P_db = 20.0 * np.log10(Sxx + 1e-10)

    # Frequency cap (user adjustable, default 800 Hz)
    freq_mask = (f >= 10.0) & (f <= max_freq_hz)
    f_sub = f[freq_mask]
    P_sub = P_db[freq_mask, :]

    # Raven Pro Contrast and Brightness Colormap Mapping
    p_min = np.percentile(P_sub, 3)
    p_max = np.percentile(P_sub, 99.7)
    p_range = max(1.0, p_max - p_min)

    c_factor = np.tan(np.clip(contrast, 1, 99) / 100.0 * np.pi / 2.0 * 0.96)
    b_shift = (brightness - 50.0) / 50.0
    center = p_min + (0.5 - b_shift * 0.5) * p_range
    eff_range = p_range / max(0.1, c_factor)

    vmin = center - eff_range / 2.0
    vmax = center + eff_range / 2.0

    # Matplotlib Figure
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches

    fig, ax = plt.subplots(figsize=(10, 3.8), dpi=140)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.88, bottom=0.18)

    im = ax.pcolormesh(
        t + win_start_s,
        f_sub,
        P_sub,
        shading="auto",
        cmap=colormap,
        vmin=vmin,
        vmax=vmax
    )

    # Target Detection Bounding Box (Face-Detection Style Border)
    box_start_s = target_time_sec
    box_end_s = min(win_end_s, target_time_sec + call_duration_sec)
    box_width = box_end_s - box_start_s

    # Seal vocalization frequency band
    box_low_f = 25.0
    box_high_f = min(max_freq_hz - 20.0, 480.0)
    box_height = box_high_f - box_low_f

    # Colors & Labels based on classification
    if is_detected:
        theme_color = "#00FFAA"
        class_title = "GREY SEAL CALL"
    else:
        theme_color = "#94A3B8"
        class_title = "BACKGROUND / NON-SEAL"

    # Bounding Box Rectangle
    rect = patches.Rectangle(
        (box_start_s, box_low_f),
        box_width,
        box_height,
        linewidth=2.5,
        edgecolor=theme_color,
        facecolor="none",
        linestyle="-" if is_detected else "--",
        zorder=6
    )
    ax.add_patch(rect)

    # Face-Detection Style Corner Accents
    corner_w = 0.08 * box_width
    corner_h = 0.12 * box_height
    corners = [
        (box_start_s, box_low_f, corner_w, corner_h),
        (box_end_s, box_low_f, -corner_w, corner_h),
        (box_start_s, box_high_f, corner_w, -corner_h),
        (box_end_s, box_high_f, -corner_w, -corner_h)
    ]
    for (cx, cy, cdx, cdy) in corners:
        ax.plot([cx, cx + cdx], [cy, cy], color=theme_color, lw=4.0 if is_detected else 2.5, zorder=7)
        ax.plot([cx, cx], [cy, cy + cdy], color=theme_color, lw=4.0 if is_detected else 2.5, zorder=7)

    # Header label badge
    conf_str = f" | P = {confidence_prob*100:.1f}%" if confidence_prob is not None else ""
    label_text = f"[{class_title}] [{format_hh_mm_ss(box_start_s)} - {format_hh_mm_ss(box_end_s)}]{conf_str}"
    ax.text(
        box_start_s + 0.02 * box_width,
        box_high_f + 0.03 * (f_sub[-1] - f_sub[0]),
        label_text,
        color=theme_color,
        fontweight="bold",
        fontsize=9,
        bbox=dict(boxstyle="square,pad=0.25", facecolor="#101820", edgecolor=theme_color, alpha=0.9),
        zorder=8
    )

    ax.set_xlim(win_start_s, win_end_s)
    ax.set_ylim(f_sub[0], max_freq_hz)
    ax.set_xlabel(f"Time in Audio (s) — Context [{format_timestamp(win_start_s)} to {format_timestamp(win_end_s)}]", fontsize=10)
    ax.set_ylabel("Frequency (Hz)", fontsize=10)
    ax.set_title(f"Context Spectrogram (Raven Tuning: Focus={focus}, Contrast={contrast}, Brightness={brightness})", fontsize=11, fontweight="bold")
    ax.grid(True, alpha=0.2, linestyle=":")

    return fig, win_start_s, win_end_s, audio_clip


# -----------------------------------------------------------------------------
# AUDIO PLAYBACK ENHANCEMENT (GAIN BOOST & SPEED CONTROL)
# -----------------------------------------------------------------------------
def enhance_audio_playback(audio_clip, sr, gain_db=12.0, speed=1.0, low_cut_hz=40.0):
    """
    Applies gain boost (+dB) with soft limiter, speed control (slow down without pitch shift),
    and optional low-cut filter to eliminate hydrophone sea-state rumble.
    Returns: WAV bytes for streaming.
    """
    y = np.nan_to_num(audio_clip.astype(np.float32))

    # Optional low-cut highpass to remove sub-audible flow noise
    if low_cut_hz > 0 and sr > 2 * low_cut_hz:
        sos = signal.butter(3, low_cut_hz, btype="highpass", fs=sr, output="sos")
        y = signal.sosfiltfilt(sos, y)

    # Gain boost (linear multiplier)
    gain_linear = 10.0 ** (gain_db / 20.0)
    y = y * gain_linear

    # Soft tanh limiter to preserve acoustics without harsh square-wave clipping
    peak = np.max(np.abs(y)) if len(y) else 0.0
    if peak > 0.95:
        y = 0.95 * np.tanh(y / 0.95)

    # Speed control (slow down)
    if not np.isclose(speed, 1.0) and len(y) > 64:
        try:
            y = librosa.effects.time_stretch(y, rate=float(speed))
        except Exception:
            # Fallback resampling
            n_new = int(len(y) / speed)
            y = signal.resample(y, n_new)

    # Convert to 16-bit PCM WAV
    y_int16 = (np.clip(y, -1.0, 1.0) * 32767).astype(np.int16)
    buf = io.BytesIO()
    sf.write(buf, y_int16, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


# -----------------------------------------------------------------------------
# AUTOMATED EXPORTS & ZIP GENERATION
# -----------------------------------------------------------------------------
def save_batch_run_results(
    output_dir,
    all_events_df,
    saved_audio_paths,
    threshold=0.98,
    max_spec_freq=DEFAULT_SPEC_MAX_FREQ,
    focus=5000,
    contrast=80,
    brightness=52,
    colormap="viridis",
    raven_max_freq=DEFAULT_RAVEN_MAX_FREQ
):
    """
    Automates output saving directly into the requested folder structure:
      - outputs/tables/All_Detections.csv
      - outputs/tables/Raven_Selection_Table.txt
      - outputs/individual_annotations/<wavstem>_Raven_Annotations.txt (separate for each file)
      - outputs/spectrograms/<wavfilename>_detection<ID>.png
      - outputs/audio_clips/<wavfilename>_detection<ID>.wav (with gain)
    """
    out_path = Path(output_dir)
    tables_dir = out_path / "tables"
    specs_dir = out_path / "spectrograms"
    clips_dir = out_path / "audio_clips"
    annotations_dir = out_path / "individual_annotations"

    for d in (tables_dir, specs_dir, clips_dir, annotations_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Save Full CSV Table
    csv_file = tables_dir / "All_Detections.csv"
    all_events_df.to_csv(csv_file, index=False)

    # 2. Save Standard Raven Pro Selection Table (.txt)
    raven_cols = [
        "Selection", "View", "Channel", "Begin Time (s)", "End Time (s)",
        "Low Freq (Hz)", "High Freq (Hz)", "GS"
    ]
    raven_txt_file = tables_dir / "Raven_Selection_Table.txt"
    if not all_events_df.empty and all(c in all_events_df.columns for c in raven_cols):
        master_raven = all_events_df[raven_cols].copy()
        master_raven["High Freq (Hz)"] = master_raven["High Freq (Hz)"].clip(upper=raven_max_freq)
        master_raven.to_csv(raven_txt_file, sep="\t", index=False)
    else:
        pd.DataFrame(columns=raven_cols).to_csv(raven_txt_file, sep="\t", index=False)

    # 2b. Generate and save separate annotation .txt file for EACH file in the batch
    individual_annotations = {}
    for fname in saved_audio_paths.keys():
        stem = Path(fname).stem
        if not all_events_df.empty and "Filename" in all_events_df.columns:
            f_events = all_events_df[all_events_df["Filename"] == fname].copy()
        else:
            f_events = pd.DataFrame(columns=raven_cols)

        if not f_events.empty:
            f_events["Selection"] = np.arange(1, len(f_events) + 1)
            f_raven = f_events[raven_cols].copy()
            f_raven["High Freq (Hz)"] = f_raven["High Freq (Hz)"].clip(upper=raven_max_freq)
        else:
            f_raven = pd.DataFrame(columns=raven_cols)

        ann_file = annotations_dir / f"{stem}_Raven_Annotations.txt"
        f_raven.to_csv(ann_file, sep="\t", index=False)
        individual_annotations[fname] = ann_file.read_text(encoding="utf-8")

    ann_zip_bytes = create_zip_archive(annotations_dir)

    # 3. Generate and Save All Spectrograms and Audio Clips
    import matplotlib.pyplot as plt

    for _, row in all_events_df.iterrows():
        fname = row["Filename"]
        sel_id = int(row["Selection"])
        stem = Path(fname).stem
        spec_name = f"{stem}_detection{sel_id:03d}.png"
        clip_name = f"{stem}_detection{sel_id:03d}.wav"

        audio_src = saved_audio_paths.get(fname)
        if audio_src and os.path.exists(audio_src):
            try:
                y, sr = sf.read(audio_src)
                if y.ndim > 1: y = y.mean(axis=1)

                t_center = float(row["Begin Time (s)"])
                ev_dur = float(row.get("Duration (s)", WINDOW_SEC))
                fig, _, _, clip = generate_context_spectrogram_image(
                    y, sr, t_center,
                    max_freq_hz=max_spec_freq,
                    call_duration_sec=ev_dur,
                    confidence_prob=float(row.get("Confidence_Probability", 0.98)),
                    colormap=colormap,
                    focus=focus,
                    contrast=contrast,
                    brightness=brightness,
                    is_detected=True
                )
                fig.savefig(specs_dir / spec_name, bbox_inches="tight", dpi=140)
                plt.close(fig)

                # Save enhanced audio clip
                wav_bytes = enhance_audio_playback(clip, sr, gain_db=14.0, speed=0.75)
                (clips_dir / clip_name).write_bytes(wav_bytes)
            except Exception as e:
                print(f"Warning: could not export assets for {spec_name}: {e}")

    return {
        "csv_path": str(csv_file),
        "raven_path": str(raven_txt_file),
        "specs_dir": str(specs_dir),
        "clips_dir": str(clips_dir),
        "annotations_dir": str(annotations_dir),
        "ann_zip_bytes": ann_zip_bytes,
        "individual_annotations": individual_annotations
    }


def create_zip_archive(folder_or_files, archive_name="spectrograms.zip"):
    """Creates an in-memory zip archive from a directory or list of file paths."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        if isinstance(folder_or_files, (str, Path)):
            p = Path(folder_or_files)
            for f in sorted(p.rglob("*")):
                if f.is_file():
                    zf.write(f, arcname=f.name)
        else:
            for item in folder_or_files:
                path = Path(item)
                if path.is_file():
                    zf.write(path, arcname=path.name)
    return buf.getvalue()


# -----------------------------------------------------------------------------
# MULTI-POINT SELECTION GALLERY UTILITIES
# -----------------------------------------------------------------------------
def concatenate_audio_clips(clips_list, orig_sr, gap_sec=0.25, gain_db=30.0, speed=1.0):
    """
    Concatenates a list of audio arrays into a single merged clip with a short silence gap,
    applies gain boost (+dB) and speed adjustment, and returns 16-bit PCM WAV bytes.
    """
    if not clips_list:
        return b""
    gap = np.zeros(int(gap_sec * orig_sr), dtype=np.float32)
    merged_parts = []
    for i, c in enumerate(clips_list):
        if len(c) == 0:
            continue
        merged_parts.append(c.astype(np.float32))
        if i < len(clips_list) - 1:
            merged_parts.append(gap)
    
    if not merged_parts:
        return b""
    merged_audio = np.concatenate(merged_parts)
    return enhance_audio_playback(merged_audio, orig_sr, gain_db=gain_db, speed=speed, low_cut_hz=40.0)


def create_audio_clips_zip(clips_list, timestamps, orig_sr, base_stem="clip", gain_db=30.0, speed=1.0):
    """
    Creates an in-memory zip archive containing individual .wav audio files for each selected point/timestamp.
    """
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for idx, (c, t) in enumerate(zip(clips_list, timestamps), start=1):
            t_hhmmss = format_hh_mm_ss(t).replace(":", "-")
            fname = f"{base_stem}_point{idx:02d}_{t_hhmmss}_{t:.1f}s.wav"
            wav_bytes = enhance_audio_playback(c, orig_sr, gain_db=gain_db, speed=speed, low_cut_hz=40.0)
            zf.writestr(fname, wav_bytes)
    return buf.getvalue()


def create_spectrograms_zip(audio_full, orig_sr, timestamps, base_stem="spectrogram",
                            max_freq_hz=DEFAULT_SPEC_MAX_FREQ, colormap="viridis",
                            focus=5000, contrast=80, brightness=52, win_df=None, threshold=0.90, events_df=None):
    """
    Generates context spectrogram images for all selected timestamps and packages them into a .zip archive.
    """
    import matplotlib.pyplot as plt
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for idx, t in enumerate(timestamps, start=1):
            is_detected = True
            conf_prob = None
            call_dur = WINDOW_SEC
            
            # Check if timestamp matches a clustered detection event
            if events_df is not None and not events_df.empty:
                ev_match = events_df[
                    ((t >= events_df["Begin Time (s)"] - 0.1) & (t <= events_df["End Time (s)"] + 0.1)) |
                    np.isclose(events_df["Begin Time (s)"], t, atol=0.2)
                ]
                if not ev_match.empty:
                    ev_row = ev_match.iloc[0]
                    t = float(ev_row["Begin Time (s)"])
                    call_dur = float(ev_row["Duration (s)"])
                    conf_prob = float(ev_row["Confidence_Probability"])
                    is_detected = (conf_prob >= threshold)

            if conf_prob is None and win_df is not None:
                diffs = np.abs(win_df["Start Time (s)"] - t)
                closest_idx = diffs.idxmin()
                if diffs.loc[closest_idx] < 0.3:
                    conf_prob = float(win_df.loc[closest_idx, "Confidence_Probability"])
                    is_detected = (conf_prob >= threshold)

            fig, _, _, _ = generate_context_spectrogram_image(
                audio_full=audio_full,
                sr=orig_sr,
                target_time_sec=t,
                max_freq_hz=max_freq_hz,
                call_duration_sec=call_dur,
                confidence_prob=conf_prob,
                colormap=colormap,
                focus=focus,
                contrast=contrast,
                brightness=brightness,
                is_detected=is_detected
            )
            img_buf = io.BytesIO()
            fig.savefig(img_buf, format="png", bbox_inches="tight", dpi=130)
            plt.close(fig)

            t_hhmmss = format_hh_mm_ss(t).replace(":", "-")
            fname = f"{base_stem}_spec{idx:02d}_{t_hhmmss}_{t:.1f}s.png"
            zf.writestr(fname, img_buf.getvalue())
    return buf.getvalue()


# -----------------------------------------------------------------------------
# MODEL FINE-TUNING & MULTI-CLASS EXTENSION
# -----------------------------------------------------------------------------
def slice_training_windows_from_raven(audio_src, raven_src, target_sr=TARGET_SR):
    """
    Parses a Raven Selection Table and audio recording to extract 1-second spectrogram training chunks
    for Grey Seal (class 1) and Background/Non-Seal (class 0).
    """
    y, sr = load_audio(audio_src)
    y_2400 = resample_to_target_sr(y, sr, target_sr)
    total_dur = len(y_2400) / target_sr

    if isinstance(raven_src, (str, Path)) and os.path.exists(str(raven_src)):
        df = pd.read_csv(raven_src, sep="\t")
    elif isinstance(raven_src, (str, bytes)):
        content = raven_src.decode("utf-8", errors="ignore") if isinstance(raven_src, bytes) else raven_src
        sep = "\t" if "\t" in content else ","
        df = pd.read_csv(io.StringIO(content), sep=sep)
    elif isinstance(raven_src, pd.DataFrame):
        df = raven_src
    else:
        raise ValueError("Invalid Raven table input format")

    begin_cols = [c for c in df.columns if "begin time" in c.lower()]
    end_cols = [c for c in df.columns if "end time" in c.lower()]
    if not begin_cols or not end_cols:
        raise ValueError("Raven table must contain 'Begin Time (s)' and 'End Time (s)' columns.")
    begin_col = begin_cols[0]
    end_col = end_cols[0]

    gs_col = [c for c in df.columns if c.lower() in ["gs", "call", "label", "class"]]
    gs_col_name = gs_col[0] if gs_col else None

    chunks = []
    labels = []
    annotated_intervals = []

    for _, row in df.iterrows():
        t_start = float(row[begin_col])
        t_end = float(row[end_col])
        annotated_intervals.append((t_start, t_end))
        is_gs = int(row[gs_col_name]) if gs_col_name else 1

        mid = (t_start + t_end) / 2.0
        start_s = max(0.0, mid - 0.5)
        s_idx = int(start_s * target_sr)
        chunk = y_2400[s_idx : s_idx + WINDOW_SAMPLES]
        if len(chunk) == WINDOW_SAMPLES:
            spec_3ch, _, _, _, _ = compute_3ch_spectrogram(chunk)
            chunks.append(spec_3ch)
            labels.append(is_gs)

    # Extract non-overlapping background chunks (Class 0)
    for t in np.arange(0, total_dur - 1.0, 2.0):
        overlaps = any((t < intv[1] and (t + 1.0) > intv[0]) for intv in annotated_intervals)
        if not overlaps:
            s_idx = int(t * target_sr)
            chunk = y_2400[s_idx : s_idx + WINDOW_SAMPLES]
            if len(chunk) == WINDOW_SAMPLES:
                spec_3ch, _, _, _, _ = compute_3ch_spectrogram(chunk)
                chunks.append(spec_3ch)
                labels.append(0)
            if len(labels) >= len(chunks) * 2 + 25:
                break

    if not chunks:
        return None, None
    return np.stack(chunks).astype(np.float32), np.array(labels, dtype=np.int64)


def extract_chunks_from_audio_files(files_or_bytes_list, label=1, target_sr=TARGET_SR):
    """
    Extracts 1-second 3-channel spectrogram chunks from a list of audio file bytes/paths.
    """
    chunks = []
    labels = []
    for item in files_or_bytes_list:
        try:
            y, sr = load_audio(item)
            y_2400 = resample_to_target_sr(y, sr, target_sr)
            # Slices of 1-second with 0.5s step
            step_samples = int(0.5 * target_sr)
            for s_idx in range(0, len(y_2400) - WINDOW_SAMPLES + 1, step_samples):
                chunk = y_2400[s_idx : s_idx + WINDOW_SAMPLES]
                spec_3ch, _, _, _, _ = compute_3ch_spectrogram(chunk)
                chunks.append(spec_3ch)
                labels.append(label)
        except Exception as e:
            print(f"Skipping file due to error: {e}")

    if not chunks:
        return None, None
    return np.stack(chunks).astype(np.float32), np.array(labels, dtype=np.int64)


def finetune_model(
    model,
    X_train,
    y_train,
    epochs=10,
    lr=1e-4,
    batch_size=16,
    freeze_backbone=False,
    save_path="Model/GreySeal_ResNet18_Finetuned.pth",
    progress_callback=None
):
    """
    Fine-tunes the PretrainedSealResNet18 model on 3-channel spectrogram data.
    """
    import torch.optim as optim
    model.train()
    if freeze_backbone:
        for name, param in model.named_parameters():
            if "classifier" not in name:
                param.requires_grad = False
    else:
        for param in model.parameters():
            param.requires_grad = True

    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    dataset_size = len(X_train)
    indices = np.arange(dataset_size)
    history = []

    for epoch in range(1, epochs + 1):
        np.random.shuffle(indices)
        running_loss = 0.0
        correct = 0
        total = 0

        for b_start in range(0, dataset_size, batch_size):
            b_idx = indices[b_start : b_start + batch_size]
            bx = torch.as_tensor(X_train[b_idx], dtype=torch.float32, device=DEVICE)
            by = torch.as_tensor(y_train[b_idx], dtype=torch.long, device=DEVICE)

            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * len(b_idx)
            preds = torch.argmax(logits, dim=1)
            correct += (preds == by).sum().item()
            total += len(b_idx)

        epoch_loss = running_loss / max(1, total)
        epoch_acc = (correct / max(1, total)) * 100.0
        history.append({"epoch": epoch, "loss": round(epoch_loss, 4), "accuracy": round(epoch_acc, 2)})

        if progress_callback:
            progress_callback(epoch, epochs, epoch_loss, epoch_acc)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save({
        "model_state_dict": model.state_dict(),
        "finetuned_at": datetime.now().isoformat(),
        "epochs": epochs,
        "final_acc": epoch_acc
    }, save_path)

    model.eval()
    return model, pd.DataFrame(history)


def expand_model_classes(model, new_classes_list, base_classes=["Background / Non-Seal", "Grey Seal"]):
    """
    Expands output layer of PretrainedSealResNet18 from 2 to (2 + len(new_classes_list)),
    preserving existing trained weights for classes 0 and 1.
    """
    all_classes = list(base_classes) + [c for c in new_classes_list if c not in base_classes]
    new_num_classes = len(all_classes)

    old_fc = model.classifier[4]
    old_out = old_fc.out_features

    new_fc = nn.Linear(64, new_num_classes)
    with torch.no_grad():
        copy_count = min(old_out, new_num_classes)
        new_fc.weight[:copy_count] = old_fc.weight.data[:copy_count]
        new_fc.bias[:copy_count] = old_fc.bias.data[:copy_count]
        if new_num_classes > copy_count:
            nn.init.kaiming_normal_(new_fc.weight[copy_count:])
            nn.init.constant_(new_fc.bias[copy_count:], 0.0)

    model.classifier[4] = new_fc.to(DEVICE)
    return model, all_classes


def train_multiclass_model(
    model,
    X_train,
    y_train,
    class_names,
    epochs=10,
    lr=1e-4,
    batch_size=16,
    save_path="Model/MultiClass_ResNet18_Best.pth",
    progress_callback=None
):
    """
    Trains multi-class extended model, saving weights and class mapping.
    """
    import torch.optim as optim
    import json

    model.train()
    for param in model.parameters():
        param.requires_grad = True

    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    dataset_size = len(X_train)
    indices = np.arange(dataset_size)
    history = []

    for epoch in range(1, epochs + 1):
        np.random.shuffle(indices)
        running_loss = 0.0
        correct = 0
        total = 0

        for b_start in range(0, dataset_size, batch_size):
            b_idx = indices[b_start : b_start + batch_size]
            bx = torch.as_tensor(X_train[b_idx], dtype=torch.float32, device=DEVICE)
            by = torch.as_tensor(y_train[b_idx], dtype=torch.long, device=DEVICE)

            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * len(b_idx)
            preds = torch.argmax(logits, dim=1)
            correct += (preds == by).sum().item()
            total += len(b_idx)

        epoch_loss = running_loss / max(1, total)
        epoch_acc = (correct / max(1, total)) * 100.0
        history.append({"epoch": epoch, "loss": round(epoch_loss, 4), "accuracy": round(epoch_acc, 2)})

        if progress_callback:
            progress_callback(epoch, epochs, epoch_loss, epoch_acc)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save({
        "model_state_dict": model.state_dict(),
        "class_names": class_names,
        "num_classes": len(class_names),
        "trained_at": datetime.now().isoformat()
    }, save_path)

    meta_path = Path(save_path).with_suffix(".json")
    meta_path.write_text(json.dumps({
        "classes": class_names,
        "num_classes": len(class_names),
        "final_accuracy": epoch_acc
    }, indent=2))

    model.eval()
    return model, pd.DataFrame(history)

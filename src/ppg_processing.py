"""
ppg_processing.py
─────────────────
Reusable PPG signal processing functions.
Supports both 64 Hz (raw) and 4 Hz (downsampled) input.
"""

import numpy as np
import pandas as pd
from scipy import signal as scipy_signal
from scipy.signal import find_peaks
import warnings
warnings.filterwarnings('ignore')

SAMPLING_RATE = 64


def bandpass_filter(signal_values, lowcut, highcut, fs, order=4):
    nyquist = fs / 2.0
    low     = lowcut  / nyquist
    high    = highcut / nyquist
    if not (0 < low < 1 and 0 < high < 1 and low < high):
        raise ValueError(
            f"Invalid filter: lowcut={lowcut}, highcut={highcut}, "
            f"fs={fs}, nyquist={nyquist}"
        )
    b, a = scipy_signal.butter(order, [low, high], btype='band')
    return scipy_signal.filtfilt(b, a, signal_values)


def detect_peaks(filtered_signal, fs=SAMPLING_RATE):
    min_distance   = max(2, int(0.4 * fs))
    signal_range   = (np.max(filtered_signal)
                      - np.min(filtered_signal))
    min_prominence = 0.05 * signal_range
    peaks, _       = find_peaks(
                         filtered_signal,
                         distance   = min_distance,
                         prominence = min_prominence)
    return peaks


def compute_ibi(peaks, fs=SAMPLING_RATE):
    if len(peaks) < 2:
        return np.array([])
    return np.diff(peaks) / fs * 1000.0


def is_artifact(ppg_segment, threshold_std=3.5):
    ppg  = np.array(ppg_segment, dtype=float)
    std  = np.std(ppg)
    mean = np.mean(ppg)
    if std < 1e-6:
        return True
    effective_threshold = max(threshold_std * std, 0.01)
    outlier_pct = np.mean(
        np.abs(ppg - mean) > effective_threshold)
    return bool(outlier_pct > 0.40)


def extract_hrv_features(ibi_ms_array):
    ibi = np.array(ibi_ms_array, dtype=float)
    if len(ibi) < 5:
        return None

    # Remove physiologically impossible IBIs
    ibi = ibi[(ibi >= 300) & (ibi <= 2000)]
    if len(ibi) < 5:
        return None

    features = {}

    # Time-domain
    features['mean_ibi']  = float(np.mean(ibi))
    features['sdnn']      = float(np.std(ibi))
    successive_diffs      = np.diff(ibi)
    features['rmssd']     = float(
                                np.sqrt(np.mean(
                                    successive_diffs**2)))
    features['pnn50']     = float(
                                100 * np.sum(
                                    np.abs(successive_diffs) > 50
                                ) / max(len(successive_diffs), 1))
    features['mean_hr']   = float(60000 / np.mean(ibi))
    features['ibi_range'] = float(np.max(ibi) - np.min(ibi))
    features['ibi_cv']    = float(np.std(ibi) / np.mean(ibi))

    # Frequency-domain
    beat_times = np.cumsum(ibi) / 1000.0
    fs_interp  = 4.0
    t_interp   = np.arange(beat_times[0],
                            beat_times[-1],
                            1.0 / fs_interp)
    if len(t_interp) < 16:
        # Not enough for frequency analysis
        # Return time-domain only with NaN for freq features
        features['lf_power']    = np.nan
        features['hf_power']    = np.nan
        features['lf_hf_ratio'] = np.nan
        features['total_power'] = np.nan
        return features

    ibi_interp = np.interp(t_interp, beat_times, ibi)
    freqs, psd = scipy_signal.welch(
                     ibi_interp,
                     fs=fs_interp,
                     nperseg=min(256, len(ibi_interp)))

    lf_mask    = (freqs >= 0.04) & (freqs < 0.15)
    hf_mask    = (freqs >= 0.15) & (freqs < 0.40)
    total_mask = (freqs >= 0.04) & (freqs < 0.40)

    features['lf_power']    = float(np.trapezoid(
                                  psd[lf_mask], freqs[lf_mask]))
    features['hf_power']    = float(np.trapezoid(
                                  psd[hf_mask], freqs[hf_mask]))
    features['lf_hf_ratio'] = (
        features['lf_power'] / features['hf_power']
        if features['hf_power'] > 0 else np.nan)
    features['total_power'] = float(np.trapezoid(
                                  psd[total_mask],
                                  freqs[total_mask]))
    return features


def process_ppg_segment(ppg_values, fs=SAMPLING_RATE):
    """
    Full pipeline: raw PPG → HRV features.
    Returns (features_dict, is_good_quality).
    """
    ppg_values = np.array(ppg_values, dtype=float)

    if len(ppg_values) < int(fs * 30):
        return None, False

    if is_artifact(ppg_values):
        return None, False

    lowcut, highcut = (0.5, 3.0) if fs >= 32 else (0.04, 1.5)

    try:
        filtered = bandpass_filter(ppg_values,
                                    lowcut=lowcut,
                                    highcut=highcut,
                                    fs=fs)
    except ValueError:
        return None, False

    peaks = detect_peaks(filtered, fs=fs)
    if len(peaks) < 5:
        return None, False

    ibi = compute_ibi(peaks, fs=fs)
    if len(ibi) < 5:
        return None, False

    features = extract_hrv_features(ibi)
    if features is None:
        return None, False

    return features, True
"""EEG feature extraction shared by notebooks 1A (CHB-MIT) and 1B (TUSZ)."""
import numpy as np
from scipy.signal import welch
from scipy.stats import kurtosis, skew


def compute_zero_crossing_rate(signal):
    """Zero crossing rate: number of sign changes, normalized by length."""
    signal_signs = np.sign(signal)
    n_crossings = np.sum(np.diff(signal_signs) != 0)
    return float(n_crossings / max(len(signal) - 1, 1))


def compute_line_length(signal):
    """Line length: sum of absolute differences between consecutive samples."""
    return float(np.sum(np.abs(np.diff(signal))))


def compute_hjorth_parameters(signal):
    """Hjorth (1970) parameters: activity, mobility, complexity.

    Returns (0.0, 0.0, 0.0) for a nearly constant signal.
    """
    std_signal = np.std(signal)

    if std_signal < 1e-10:
        return 0.0, 0.0, 0.0

    activity = float(np.var(signal))
    diff1 = np.diff(signal)
    std_diff1 = np.std(diff1)
    mobility = float(std_diff1 / std_signal)

    diff2 = np.diff(diff1)
    std_diff2 = np.std(diff2)

    if std_diff1 < 1e-10:
        complexity = 0.0
    else:
        mobility_diff1 = float(std_diff2 / std_diff1)
        complexity = float(mobility_diff1 / mobility) if mobility > 1e-10 else 0.0

    return activity, mobility, complexity


def compute_spectral_features(signal, sampling_rate):
    """Spectral features from a Welch PSD estimate.

    Frequency bands:
    - delta:  0.5 -  4 Hz
    - theta:  4   -  8 Hz
    - alpha:  8   - 13 Hz
    - beta:   13  - 30 Hz
    - gamma:  30  - 100 Hz

    Returns (total_power, dominant_freq, delta_power, theta_power,
             alpha_power, beta_power, gamma_power, spectral_entropy).
    Returns zeros for a signal without energy.
    """
    zeros = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    try:
        freq, psd = welch(signal, fs=sampling_rate, nperseg=min(len(signal), 256))
    except Exception:
        return zeros

    total_power = float(np.sum(psd))

    if total_power < 1e-10:
        return zeros

    dominant_freq = float(freq[np.argmax(psd)])

    def band_power(f_min, f_max):
        mask = (freq >= f_min) & (freq < f_max)
        return float(np.sum(psd[mask]))

    delta_power = band_power(0.5, 4.0)
    theta_power = band_power(4.0, 8.0)
    alpha_power = band_power(8.0, 13.0)
    beta_power = band_power(13.0, 30.0)
    gamma_power = band_power(30.0, 100.0)

    # Spectral entropy: log2 to keep consistency with the EEG literature
    psd_norm = psd / total_power
    psd_norm = np.clip(psd_norm, 1e-12, None)  # avoids log(0)
    spectral_entropy = float(-np.sum(psd_norm * np.log2(psd_norm)))

    return (total_power, dominant_freq,
            delta_power, theta_power, alpha_power, beta_power, gamma_power,
            spectral_entropy)


def extract_channel_features(signal, sampling_rate, channel_name):
    """Extract the 24 features (16 temporal + 8 spectral) of one EEG channel.

    Parameters:
    - signal        : numpy array with the channel data in the window
    - sampling_rate : sampling frequency (Hz)
    - channel_name  : channel name (e.g. "FP1-F7")

    Returns a dictionary with 24 keys (e.g. "FP1_F7_mean", "FP1_F7_rms", ...).
    The '-' in the channel name is replaced by '_' for CSV compatibility.
    """
    prefix = channel_name.replace("-", "_")
    features = {}
    std_signal = float(np.std(signal))

    # Temporal features
    features[f"{prefix}_mean"] = float(np.mean(signal))
    features[f"{prefix}_median"] = float(np.median(signal))
    features[f"{prefix}_min"] = float(np.min(signal))
    features[f"{prefix}_max"] = float(np.max(signal))
    features[f"{prefix}_amplitude"] = float(np.max(signal) - np.min(signal))
    features[f"{prefix}_variance"] = float(np.var(signal))
    features[f"{prefix}_std"] = std_signal
    features[f"{prefix}_rms"] = float(np.sqrt(np.mean(signal ** 2)))
    features[f"{prefix}_energy"] = float(np.sum(signal ** 2))

    # Skewness and kurtosis: protected against nearly constant signals
    if std_signal < 1e-10:
        features[f"{prefix}_skewness"] = 0.0
        features[f"{prefix}_kurtosis"] = 0.0
    else:
        features[f"{prefix}_skewness"] = float(skew(signal))
        features[f"{prefix}_kurtosis"] = float(kurtosis(signal))

    features[f"{prefix}_zero_crossing_rate"] = compute_zero_crossing_rate(signal)
    features[f"{prefix}_line_length"] = compute_line_length(signal)

    activity, mobility, complexity = compute_hjorth_parameters(signal)
    features[f"{prefix}_hjorth_activity"] = activity
    features[f"{prefix}_hjorth_mobility"] = mobility
    features[f"{prefix}_hjorth_complexity"] = complexity

    # Spectral features
    (total_power, dominant_freq,
     delta_power, theta_power, alpha_power, beta_power, gamma_power,
     spectral_entropy) = compute_spectral_features(signal, sampling_rate)

    features[f"{prefix}_total_power"] = total_power
    features[f"{prefix}_dominant_freq"] = dominant_freq
    features[f"{prefix}_delta_power"] = delta_power
    features[f"{prefix}_theta_power"] = theta_power
    features[f"{prefix}_alpha_power"] = alpha_power
    features[f"{prefix}_beta_power"] = beta_power
    features[f"{prefix}_gamma_power"] = gamma_power
    features[f"{prefix}_spectral_entropy"] = spectral_entropy

    return features

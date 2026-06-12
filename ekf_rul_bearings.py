"""
================================================================================
Extended Kalman Filtering for Remaining-Useful-Life Estimation of Bearings
================================================================================
Reproduction of:
  Singleton, Strangas, Aviyente
  "Extended Kalman Filtering for Remaining-Useful-Life Estimation of Bearings"
  IEEE Transactions on Industrial Electronics, Vol. 62, No. 3, March 2015

Dataset:
  IEEE PHM 2012 Data Challenge (PRONOSTIA platform)
  Three operating conditions, 6 training bearings, 11 test bearings (full test set)

Environment: Anaconda / tf_never_fail  (numpy, scipy, matplotlib, pandas)
================================================================================
"""

import os
import glob
import pickle
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')          # headless – swap to 'TkAgg' if you want a GUI
import matplotlib.pyplot as plt
from scipy.signal import hilbert, medfilt
from scipy.optimize import curve_fit

warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────────────────────────────────────
# 0.  CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

# Paths relative to this script
_SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
_BASE_DIR    = os.path.dirname(_SCRIPT_DIR)
DATASET_DIR  = os.path.join(_BASE_DIR, 'ieee-phm-2012-data-challenge-dataset-master')
LEARN_DIR    = os.path.join(DATASET_DIR, 'Learning_set')
TEST_DIR     = os.path.join(DATASET_DIR, 'Full_Test_Set')
CACHE_DIR    = os.path.join(_SCRIPT_DIR, 'cache')
OUTPUT_DIR   = os.path.join(_SCRIPT_DIR, 'output')

for d in (CACHE_DIR, OUTPUT_DIR):
    os.makedirs(d, exist_ok=True)

# Operating conditions (Table I of the paper)
OPERATING_CONDITIONS = {
    1: {'speed_rpm': 1800, 'load_N': 4000,
        'training': ['Bearing1_1', 'Bearing1_2'],
        'testing':  ['Bearing1_3', 'Bearing1_4', 'Bearing1_5',
                     'Bearing1_6', 'Bearing1_7']},
    2: {'speed_rpm': 1650, 'load_N': 4200,
        'training': ['Bearing2_1', 'Bearing2_2'],
        'testing':  ['Bearing2_3', 'Bearing2_4', 'Bearing2_5',
                     'Bearing2_6', 'Bearing2_7']},
    3: {'speed_rpm': 1500, 'load_N': 5000,
        'training': ['Bearing3_1', 'Bearing3_2'],
        'testing':  ['Bearing3_3']},
}

# Paper finding: variance works best for OC1 & OC3; entropy for OC2
OC_FEATURE = {1: 'variance', 2: 'entropy', 3: 'variance'}

# Axis selection per OC (empirically verified from PRONOSTIA data):
#   Variance (OC1, OC3): vertical axis — load is applied vertically on PRONOSTIA,
#     so the vertical accelerometer captures far stronger fault-related amplitude growth.
#     OC3 horiz variance ratio is only ~4–20x vs ~27–60x for vert.
#   Entropy  (OC2):      horizontal axis — paper §IV-B explicitly states the 0–40 Hz
#     band in the horizontal CWD TFR is the informative indicator.
OC_AXIS   = {1: 'vert',  2: 'horiz', 3: 'vert'}

# Signal / feature parameters
FS_HZ        = 25600          # accelerometer sampling rate
MED_WIN      = 15             # median filter window (paper §IV-B)
SIGMA_CWD    = 10             # Choi–Williams σ (paper §III-B, Fig. 5–6)
ALPHA_RENYI  = 3              # Rényi entropy order  (paper §II-C, Eq. 2)
DS_FACTOR    = 32             # downsample factor before CWD (keeps ≤ 400 Hz)

# EKF noise parameters (tunable; paper does not publish exact values)
Q_SCALE_VAR  = 1e-7           # process noise diagonal for variance EKF
R_VAR        = 1e-2           # measurement noise, variance EKF
Q_SCALE_ENT  = 1e-7           # process noise diagonal for entropy EKF
R_ENT        = 1e-5           # measurement noise, entropy EKF
P0_DIAG      = 0.1            # initial uncertainty (paper Eq. 12)

# Confidence-interval factor (paper states 95 % CI, writes "2.567" in Eq. above §III-E)
CONF         = 2.567

# RUL-evaluation window at end of test (seconds)
EVAL_WINDOW_S = 500

# ─────────────────────────────────────────────────────────────────────────────
# 1.  DATA LOADING
# ─────────────────────────────────────────────────────────────────────────────

def load_bearing_signals(bearing_name: str, data_root: str, axis: str = 'horiz'):
    """
    Load all acc_XXXXX.csv files for one bearing.

    CSV columns: hour, min, sec, microsec, horiz_g, vert_g  (Table 2 of challenge doc)

    Parameters
    ----------
    axis : 'horiz' or 'vert'
        Which accelerometer channel to return.
        - 'vert'  → vertical axis   (recommended for variance / OC1, OC3)
        - 'horiz' → horizontal axis (recommended for CWD entropy / OC2)

    Returns
    -------
    segs       : list of 1-D arrays  (each 2 560 samples @ 25.6 kHz)
    timestamps : 1-D array of seconds since first sample
    """
    if axis not in ('horiz', 'vert'):
        raise ValueError(f"axis must be 'horiz' or 'vert', got '{axis}'")

    bearing_dir = os.path.join(data_root, bearing_name)
    files = sorted(glob.glob(os.path.join(bearing_dir, 'acc_*.csv')))
    if not files:
        raise FileNotFoundError(f"No files found in {bearing_dir}")

    segs       = []
    timestamps = []

    for fp in files:
        df = pd.read_csv(fp, header=None,
                         names=['hour', 'min', 'sec', 'microsec', 'horiz', 'vert'],
                         dtype=float)
        segs.append(df[axis].values)
        h, m, s, us = df.iloc[0][['hour', 'min', 'sec', 'microsec']]
        timestamps.append(h * 3600 + m * 60 + s + us * 1e-6)

    timestamps = np.array(timestamps, dtype=float)
    timestamps -= timestamps[0]          # seconds from start of run
    return segs, timestamps


# ─────────────────────────────────────────────────────────────────────────────
# 2.  FEATURE EXTRACTION
# ─────────────────────────────────────────────────────────────────────────────

def compute_variance_feature(horiz_segs, smooth=True):
    """
    Time-domain variance of horizontal acceleration per window.
    Median-filtered with window=15 (paper §III-B).
    """
    var = np.array([np.var(seg) for seg in horiz_segs])
    if smooth:
        var = medfilt(var, kernel_size=MED_WIN)
    return var


def _choi_williams_entropy(signal: np.ndarray,
                            sigma: float = SIGMA_CWD,
                            alpha: int   = ALPHA_RENYI,
                            ds:    int   = DS_FACTOR) -> float:
    """
    Compute Rényi entropy (order α) of the Choi–Williams Distribution (CWD).

    Algorithm
    ---------
    1. Downsample signal by `ds` for efficiency.
    2. Compute analytic signal via Hilbert transform.
    3. Build the Wigner–Ville instantaneous autocorrelation matrix R[t, m].
    4. FFT each column (over time) → ambiguity function A[θ, m].
    5. Apply CW kernel φ(θ, m) = exp(−(2πθm)² / σ) in (θ, m) domain.
    6. IFFT back → smoothed autocorrelation R_sm[t, m].
    7. FFT over lag m → CWD[t, k]  (real-valued by conjugate symmetry).
    8. Normalise and compute Rényi entropy  Hα = log₂(Σ pᵅ) / (1−α).

    Cohen's class / CWD references: paper §II-B, Eq. (1)–(2).
    """
    x = signal[::ds].astype(float)
    N = len(x)
    if N < 4:
        return 0.0

    M = N // 2
    z = hilbert(x)                       # analytic signal

    # ── Step 1: instantaneous autocorrelation  R[n, m] ──────────────────────
    R = np.zeros((N, M + 1), dtype=complex)
    R[:, 0] = np.abs(z) ** 2            # lag 0 → real, always non-negative

    for m in range(1, M + 1):
        t_valid = np.arange(m, N - m)
        if t_valid.size == 0:
            break
        R[t_valid, m] = z[t_valid + m] * np.conj(z[t_valid - m])

    # ── Step 2: FFT over time axis → ambiguity function  A[θ, m] ───────────
    A = np.fft.fft(R, axis=0)           # shape (N, M+1)

    # ── Step 3: Choi–Williams kernel  φ(θ, m) = exp(−(2πθm)²/σ) ────────────
    theta = np.fft.fftfreq(N)           # normalised, shape (N,)
    m_arr = np.arange(M + 1, dtype=float)
    # Broadcasting: (N,1) × (1,M+1) → (N, M+1)
    phi = np.exp(-(2 * np.pi * theta[:, None] * m_arr[None, :]) ** 2 / sigma)

    # ── Step 4: IFFT back to time  R_sm[n, m] ───────────────────────────────
    R_sm = np.fft.ifft(A * phi, axis=0)  # shape (N, M+1)

    # ── Step 5: FFT over lag → CWD[n, k] via conjugate symmetry ─────────────
    # Reconstruct full 2-sided lag sequence: R_full[:, 0..M] and conjugate mirror
    R_full = np.zeros((N, N), dtype=complex)
    R_full[:, :M + 1] = R_sm
    if M >= 1:
        R_full[:, N - M:] = np.conj(R_sm[:, M:0:-1])

    CWD = np.real(np.fft.fft(R_full, axis=1))   # (N, N), real for real signals

    # ── Step 6: Rényi entropy  (paper Eq. 2, α=3) ──────────────────────────
    # Use |CWD| so the distribution is non-negative
    C = np.abs(CWD)
    total = C.sum()
    if total < 1e-12:
        return 0.0

    p = C / total                         # normalised → probability distribution
    # Mask very small values to avoid numerical issues with p**alpha
    p_nz = p[p > 1e-15]
    H = np.log2(np.sum(p_nz ** alpha)) / (1.0 - alpha)
    return float(H)


def compute_entropy_feature(horiz_segs, smooth=True):
    """
    TF-domain Rényi entropy of CWD for each window (paper §III-B).
    Median-filtered afterward.
    """
    entropy = np.array([_choi_williams_entropy(seg) for seg in horiz_segs])
    if smooth:
        entropy = medfilt(entropy, kernel_size=MED_WIN)
    return entropy


def extract_features(bearing_name: str, data_root: str,
                     axis: str = 'horiz',
                     force: bool = False) -> dict:
    """
    Extract (and cache) both features for a bearing on the specified axis.

    Parameters
    ----------
    axis  : 'horiz' or 'vert' — which accelerometer channel to use.
            Cache files are keyed by (bearing_name, axis) so switching axes
            automatically triggers a fresh computation.
    force : if True, ignore existing cache and recompute.

    Cached results are stored in CACHE_DIR as pickles.
    """
    # Include axis in cache filename so horiz/vert results are stored separately
    cache_path = os.path.join(CACHE_DIR, f'{bearing_name}_{axis}_features.pkl')

    if os.path.exists(cache_path) and not force:
        with open(cache_path, 'rb') as fh:
            return pickle.load(fh)

    print(f"    [{bearing_name}|{axis}] loading signals …", flush=True)
    segs, timestamps = load_bearing_signals(bearing_name, data_root, axis=axis)
    n = len(segs)

    print(f"    [{bearing_name}|{axis}] variance  ({n} windows) …", flush=True)
    var = compute_variance_feature(segs)

    print(f"    [{bearing_name}|{axis}] CWD entropy ({n} windows, ~{n//5}s) …", flush=True)
    ent = compute_entropy_feature(segs)

    result = dict(variance=var, entropy=ent,
                  timestamps=timestamps, n_files=n, axis=axis)

    with open(cache_path, 'wb') as fh:
        pickle.dump(result, fh)

    return result


# ─────────────────────────────────────────────────────────────────────────────
# 3.  DEGRADATION-MODEL CURVE FITTING
# ─────────────────────────────────────────────────────────────────────────────

def _exp_model(k, a, b):
    """Exponential trend: f(k) = a·exp(b·k)  (variance, OC1 & OC3)."""
    return a * np.exp(b * k)


def _dec_exp_model(k, a, b, c):
    """Decreasing exponential: f(k) = a + b·exp(−c·k)  (entropy, OC2).
    Starts at a+b, decays toward asymptote a as k→∞.
    Observed data confirms entropy DECREASES toward failure;
    failure threshold γ̄ = mean of last (minimum) training values.
    """
    return a + b * np.exp(-c * k)


def fit_variance_curve(feature: np.ndarray, k: np.ndarray):
    """Fit exponential model to variance feature → (a, b)."""
    f0 = max(feature[0], 1e-10)
    try:
        popt, _ = curve_fit(_exp_model, k, feature,
                            p0=[f0, 1e-3],
                            bounds=([0, 0], [np.inf, np.inf]),
                            maxfev=10000)
        return popt
    except Exception:
        # Fallback: linear regression in log space
        log_f = np.log(np.maximum(feature, 1e-15))
        b = max((log_f[-1] - log_f[0]) / (k[-1] - k[0] + 1e-9), 0)
        return np.array([f0, b])


def fit_entropy_curve(feature: np.ndarray, k: np.ndarray):
    """Fit DECREASING exponential a + b·exp(-c·k) to entropy feature → (a, b, c).
    a  : asymptote (below minimum observed value)
    b  : initial amplitude (feature[0] - a)
    c  : decay rate
    """
    # asymptote slightly below the observed minimum
    a0 = max(np.min(feature) - 0.05, 0.0)
    b0 = max(feature[0] - a0, 1e-6)
    try:
        popt, _ = curve_fit(_dec_exp_model, k, feature,
                            p0=[a0, b0, 0.01],
                            bounds=([0, 0, 1e-6], [np.inf, np.inf, np.inf]),
                            maxfev=10000)
        return popt
    except Exception:
        return np.array([a0, b0, 0.01])


# ─────────────────────────────────────────────────────────────────────────────
# 4.  EXTENDED KALMAN FILTER
# ─────────────────────────────────────────────────────────────────────────────
#
#  Paper §II-D, Eqs. (3)–(18)
#
#  State model — Variance (exponential):
#      xk = [vk, ak, bk]ᵀ    where  vk = ak·exp(bk·k)
#      f(x, k) = [ak·exp(bk·k),  ak,  bk]ᵀ
#
#      ∂f/∂x|x̂  =  [[0, exp(b̂k), k·â·exp(b̂k)],
#                    [0,  1,      0             ],
#                    [0,  0,      1             ]]          (paper Eq. 8)
#
#  State model — Entropy (DECREASING exponential, observed from data):
#      xk = [ek, ak, bk, ck]ᵀ  where  ek = ak + bk·exp(−ck·k)
#      Starts at a+b, decays toward asymptote a  (entropy FALLS toward failure)
#      f(x, k) = [ak + bk·exp(−ck·k),  ak,  bk,  ck]ᵀ
#
#      ∂f/∂x|x̂  = [[0, 1,  exp(−ĉk), −k·b̂·exp(−ĉk)],
#                   [0, 1,  0,          0              ],
#                   [0, 0,  1,          0              ],
#                   [0, 0,  0,          1              ]]    (adapted from paper Eq. 10)

class _EKFBase:
    """Base class with shared predict/update logic."""

    def __init__(self, x0, P0, Q, R):
        self.x = np.asarray(x0, float)
        self.P = np.asarray(P0, float)
        self.Q = np.asarray(Q,  float)
        self.R = float(R)
        self.k = 1            # absolute time-step counter

    # --- subclasses implement these -----------------------------------------
    def _f(self, x, k):     raise NotImplementedError
    def _F(self, x, k):     raise NotImplementedError
    def _H(self):            raise NotImplementedError
    def _dim(self):          raise NotImplementedError
    # ------------------------------------------------------------------------

    def step(self, z: float):
        """
        One EKF cycle: predict → update  (paper Algorithm, steps 2–4).

        Returns
        -------
        x_post : state estimate after update
        P_post : posterior covariance
        """
        k = self.k
        # ─ Prediction (paper Eqs. 14–15) ─────────────────────────────────
        F  = self._F(self.x, k)
        x_prior = self._f(self.x, k)
        M  = F @ self.P @ F.T + self.Q

        # ─ Update (paper Eqs. 16–18) ──────────────────────────────────────
        H  = self._H()
        S  = float(H @ M @ H.T) + self.R          # scalar
        K  = (M @ H.T) / S                         # Kalman gain
        innov = z - float(H @ x_prior)
        x_post = x_prior + K.ravel() * innov
        P_post = (np.eye(self._dim()) - np.outer(K, H)) @ M

        self.x = x_post
        self.P = P_post
        self.k += 1
        return x_post.copy(), P_post.copy()

    def predict_rul(self, threshold: float, max_steps: int = 100_000) -> int:
        """
        Extrapolate current state forward until feature crosses the failure threshold.
        Returns number of future time-steps (paper §III-D, Eq. 19).

        NOTE: Subclasses MUST override this method.
        The crossing direction differs between feature types:
          - Increasing features (variance): failure when feat >= threshold
          - Decreasing features (entropy):  failure when feat <= threshold
        Using the base-class implementation for a decreasing feature would never
        trigger (feat never rises to >= threshold), always returning max_steps.
        """
        raise NotImplementedError(
            "Subclasses must implement predict_rul with the correct "
            "threshold-crossing direction (>= for increasing, <= for decreasing)."
        )

    def rul_with_bounds(self, threshold: float, conf: float = CONF,
                        max_steps: int = 100_000):
        """
        Predict RUL ± confidence bounds using P[0,0] (paper §III-E).

        Returns (rul, rul_upper, rul_lower) where:
          rul_upper : optimistic estimate – bearing lasts longer  (larger value)
          rul_lower : pessimistic estimate – bearing fails sooner (smaller value)

        NOTE: Subclasses MUST override this method.
        The direction of uncertainty propagation differs between feature types:
          - Increasing feature: lower starting value → farther from threshold → upper bound
          - Decreasing feature: higher starting value → farther from threshold → upper bound
        """
        raise NotImplementedError(
            "Subclasses must implement rul_with_bounds with direction-aware "
            "confidence-bound logic."
        )


class EKF_Variance(_EKFBase):
    """EKF for variance degradation model: f(k) = a·exp(b·k).

    Variance INCREASES toward failure (OC1 and OC3).
    Failure threshold γ̄ = mean of last (maximum) training-run values.
    predict_rul fires when feature rises to ≥ threshold.
    """

    def _dim(self): return 3

    def _f(self, x, k):
        a, b = x[1], x[2]
        return np.array([a * np.exp(b * k), a, b])

    def _F(self, x, k):
        a, b = x[1], x[2]
        e = np.exp(b * k)
        return np.array([
            [0, e,   k * a * e],
            [0, 1,   0        ],
            [0, 0,   1        ]])

    def _H(self): return np.array([[1., 0., 0.]])

    # ------------------------------------------------------------------
    # Analytical overrides (O(1) per call)
    # ------------------------------------------------------------------

    def predict_rul(self, threshold: float, max_steps: int = 100_000) -> int:
        """
        Analytical RUL: solve  x0·exp(b·n) = γ
          → n = log(γ / x0) / b

        Feature INCREASES so failure occurs when feature ≥ threshold.
        """
        x0 = self.x[0]
        b  = self.x[2]

        if x0 >= threshold:          # already at or above failure level
            return 0
        if b <= 0 or x0 <= 0:
            return max_steps         # model says feature never reaches threshold

        n = np.log(threshold / x0) / b
        return max(0, int(np.ceil(n)))

    def rul_with_bounds(self, threshold: float, conf: float = CONF,
                        max_steps: int = 100_000):
        """
        Analytical RUL ± confidence bounds using P[0,0] (paper §III-E).

        For INCREASING variance (failure when feature >= threshold):
          rul_upper : lower starting x0 (x0 − σ) → farther from threshold
                      → MORE steps to failure → LARGER RUL  (optimistic)
          rul_lower : higher starting x0 (x0 + σ) → closer to threshold
                      → FEWER steps to failure → SMALLER RUL (pessimistic)

        Returns (rul, rul_upper, rul_lower)  with  rul_upper >= rul >= rul_lower.
        """
        p11 = self.P[0, 0]
        rul = self.predict_rul(threshold, max_steps)
        b   = self.x[2]

        if b <= 0:
            return rul, rul, rul

        def _n(x0_val):
            if x0_val <= 0 or x0_val >= threshold:
                return 0
            return min(max_steps, max(0, int(np.ceil(np.log(threshold / x0_val) / b))))

        # upper RUL bound: lower x0 → farther from threshold → MORE steps → LARGER RUL
        x0_l        = max(self.x[0] - conf * p11, 1e-12)
        steps_upper = _n(x0_l)

        # lower RUL bound: higher x0 → closer to threshold → FEWER steps → SMALLER RUL
        steps_lower = _n(self.x[0] + conf * p11)

        return rul, steps_upper, steps_lower


class EKF_Entropy(_EKFBase):
    """EKF for entropy degradation model: f(k) = a + b·exp(−c·k).

    ** Empirical deviation from the paper **
    Singleton et al. (2015) describe an entropy feature that increases toward
    failure (energy spreads across the spectrum).  However, when Rényi entropy
    of order α=3 is computed on the Choi–Williams Distribution of the actual
    PRONOSTIA data, the entropy DECREASES toward failure: as the bearing
    degrades, vibration energy concentrates into narrower frequency bands, making
    the TF distribution more peaked.  For α > 1, a more concentrated distribution
    yields lower Rényi entropy.

    Consequence:
      - Degradation model: decreasing exponential  f(k) = a + b·exp(−c·k)
        (starts at a+b, decays toward asymptote a).
      - Failure threshold γ̄ = mean of last (minimum) training-run values.
      - predict_rul fires when feature drops to ≤ threshold  (not ≥).
    """

    def _dim(self): return 4

    def _f(self, x, k):
        a, b, c = x[1], x[2], x[3]
        return np.array([a + b * np.exp(-c * k), a, b, c])

    def _F(self, x, k):
        a, b, c = x[1], x[2], x[3]
        e = np.exp(-c * k)
        return np.array([
            [0, 1,  e,        -k * b * e],
            [0, 1,  0,         0        ],
            [0, 0,  1,         0        ],
            [0, 0,  0,         1        ]])

    def _H(self): return np.array([[1., 0., 0., 0.]])

    # ------------------------------------------------------------------
    # Analytical overrides (O(1) per call)
    # ------------------------------------------------------------------

    def predict_rul(self, threshold: float, max_steps: int = 100_000) -> int:
        """
        Analytical RUL: solve  a + (x0−a)·exp(−c·n) = γ
          → n = log((x0−a) / (γ−a)) / c

        Feature DECREASES so failure occurs when feature ≤ threshold.
        """
        x0 = self.x[0]
        a  = self.x[1]
        c  = self.x[3]

        if x0 <= threshold:          # already at or below failure level
            return 0

        denom = threshold - a        # must be > 0 (threshold above asymptote)
        numer = x0 - a               # current distance above asymptote

        if denom <= 0 or numer <= 0 or c <= 0:
            return max_steps         # model says feature never reaches threshold

        n = np.log(numer / denom) / c
        return max(0, int(np.ceil(n)))

    def rul_with_bounds(self, threshold: float, conf: float = CONF,
                        max_steps: int = 100_000):
        """
        Analytical RUL ± confidence bounds using P[0,0] (paper §III-E).

        For DECREASING entropy (failure when feature <= threshold):
          rul_upper : higher starting x0 (x0 + σ) → farther from threshold
                      → MORE steps to failure → LARGER RUL  (optimistic)
          rul_lower : lower starting x0 (x0 − σ) → closer to threshold
                      → FEWER steps to failure → SMALLER RUL (pessimistic)

        Returns (rul, rul_upper, rul_lower)  with  rul_upper >= rul >= rul_lower.
        """
        p11   = self.P[0, 0]
        rul   = self.predict_rul(threshold, max_steps)
        a     = self.x[1]
        c     = self.x[3]
        denom = threshold - a

        if denom <= 0 or c <= 0:
            return rul, rul, rul

        def _n(x0_val):
            numer = x0_val - a
            if numer <= 0 or numer <= denom:   # x0_val <= threshold → already failed
                return 0
            return min(max_steps, max(0, int(np.ceil(np.log(numer / denom) / c))))

        # upper RUL bound: higher x0 → farther from threshold → MORE steps → LARGER RUL
        steps_upper = _n(self.x[0] + conf * p11)

        # lower RUL bound: lower x0 → closer to threshold → FEWER steps → SMALLER RUL
        # clamp so x0_l stays strictly above threshold (keeps log argument valid)
        x0_l        = max(self.x[0] - conf * p11, threshold + 1e-9)
        steps_lower = _n(x0_l)

        return rul, steps_upper, steps_lower


# ─────────────────────────────────────────────────────────────────────────────
# 5.  TRAINING  (parameter learning on the Learning set)
# ─────────────────────────────────────────────────────────────────────────────

def train_oc(oc_id: int, feature_type: str, axis: str):
    """
    Learn EKF initial parameters and failure threshold for one OC.

    Parameters
    ----------
    axis : 'horiz' or 'vert' — accelerometer channel used for this OC.

    Returns
    -------
    mean_params     : averaged curve-fit parameters across training bearings
    threshold       : γ̄o  (paper Eq. 13)
    mean_init_value : average initial feature value (used to seed x0[0])
    """
    oc = OPERATING_CONDITIONS[oc_id]
    all_params, thresholds, init_vals = [], [], []

    for bname in oc['training']:
        print(f"  Fitting {bname} [{axis}] …", flush=True)
        feats = extract_features(bname, LEARN_DIR, axis=axis)
        feat  = feats[feature_type]
        k     = np.arange(len(feat), dtype=float)

        if feature_type == 'variance':
            params = fit_variance_curve(feat, k)
        else:
            params = fit_entropy_curve(feat, k)

        all_params.append(params)
        thresholds.append(feat[-1])       # γ_i = last value of training run
        init_vals.append(feat[0])

    mean_params     = np.mean(all_params, axis=0)
    threshold       = float(np.mean(thresholds))   # γ̄o  (paper Eq. 13)
    mean_init_value = float(np.mean(init_vals))

    print(f"  → params={np.round(mean_params, 6)}, "
          f"threshold={threshold:.5f}, x0_feat={mean_init_value:.5f}")
    return mean_params, threshold, mean_init_value


# ─────────────────────────────────────────────────────────────────────────────
# 6.  RUL PREDICTION  (on Full_Test_Set)
# ─────────────────────────────────────────────────────────────────────────────

def _build_ekf(feature_type, mean_params, init_value):
    """Instantiate and initialise the correct EKF."""
    if feature_type == 'variance':
        a0, b0 = mean_params
        x0 = np.array([init_value, a0, b0])
        P0 = np.eye(3) * P0_DIAG
        Q  = np.eye(3) * Q_SCALE_VAR
        return EKF_Variance(x0, P0, Q, R_VAR)
    else:
        a0, b0, c0 = mean_params
        x0 = np.array([init_value, a0, b0, c0])
        P0 = np.eye(4) * P0_DIAG
        Q  = np.eye(4) * Q_SCALE_ENT
        return EKF_Entropy(x0, P0, Q, R_ENT)


def predict_rul_bearing(bearing_name: str, feature_type: str,
                        mean_params, threshold: float, mean_init_value: float,
                        axis: str = 'horiz',
                        start_frac: float = 0.5):
    """
    Run EKF on a test bearing and compute RUL predictions at every time step.

    Parameters
    ----------
    axis       : 'horiz' or 'vert' — must match what was used during training.
    start_frac : fraction of the test run after which EKF tracking begins
                 (paper §IV-B: "tracking starts at the half point")

    Returns
    -------
    timestamps  : array of seconds from start
    true_rul    : actual remaining life in seconds
    pred_rul    : EKF-estimated RUL (NaN before tracking begins)
    rul_upper   : upper CI bound
    rul_lower   : lower CI bound
    feature     : extracted feature time-series
    """
    feats     = extract_features(bearing_name, TEST_DIR, axis=axis)
    feature   = feats[feature_type]
    timestamps = feats['timestamps']
    N          = len(feature)

    # Time step between consecutive measurements (seconds)
    dt = (timestamps[-1] - timestamps[0]) / max(N - 1, 1)

    # True RUL at every instant
    true_rul = timestamps[-1] - timestamps

    # Initialise EKF with training-derived parameters
    ekf = _build_ekf(feature_type, mean_params, mean_init_value)

    start_idx = max(int(N * start_frac), 1)
    pred_rul  = np.full(N, np.nan)
    rul_upper = np.full(N, np.nan)
    rul_lower = np.full(N, np.nan)

    for i in range(start_idx, N):
        ekf.step(float(feature[i]))
        rul, ru, rl = ekf.rul_with_bounds(threshold)
        pred_rul[i]  = rul  * dt
        rul_upper[i] = ru   * dt
        rul_lower[i] = rl   * dt

    return timestamps, true_rul, pred_rul, rul_upper, rul_lower, feature


# ─────────────────────────────────────────────────────────────────────────────
# 7.  EVALUATION
# ─────────────────────────────────────────────────────────────────────────────

def pct_within_20(true_rul, pred_rul, timestamps,
                  window_s: float = EVAL_WINDOW_S) -> float:
    """
    Fraction (%) of estimated RUL values within ±20 % of true RUL
    in the last `window_s` seconds of the test  (paper §IV-B).
    """
    end_t  = timestamps[-1]
    mask   = (timestamps >= end_t - window_s) & ~np.isnan(pred_rul)
    if not np.any(mask):
        return 0.0
    err = np.abs(pred_rul[mask] - true_rul[mask])
    within = err <= 0.20 * np.abs(true_rul[mask])
    return 100.0 * within.sum() / mask.sum()


# ─────────────────────────────────────────────────────────────────────────────
# 8.  PLOTTING
# ─────────────────────────────────────────────────────────────────────────────

def plot_bearing_results(bearing_name, timestamps, true_rul,
                         pred_rul, rul_upper, rul_lower,
                         feature, feature_type, threshold,
                         accuracy, save=True):
    fig, axes = plt.subplots(2, 1, figsize=(13, 8))
    fig.suptitle(f'{bearing_name}  |  Feature: {feature_type}  |  '
                 f'Accuracy (last 500 s): {accuracy:.1f}%', fontsize=13)

    # ── Top panel: feature evolution ────────────────────────────────────────
    ax = axes[0]
    ax.plot(timestamps / 60, feature, color='steelblue', lw=0.8,
            label=feature_type.capitalize())
    ax.axhline(threshold, color='crimson', ls='--', lw=1.2,
               label=f'Failure threshold ({threshold:.4f})')
    ax.set_xlabel('Time (min)')
    ax.set_ylabel('Feature value')
    ax.set_title('Degradation feature evolution')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # ── Bottom panel: RUL prediction ────────────────────────────────────────
    ax = axes[1]
    valid = ~np.isnan(pred_rul)
    ax.plot(timestamps / 60, true_rul / 60, 'k-', lw=1.5, label='True RUL')
    ax.plot(timestamps[valid] / 60, pred_rul[valid] / 60,
            color='orangered', lw=1.2, label='Predicted RUL (EKF)')
    ax.fill_between(timestamps[valid] / 60,
                    rul_lower[valid] / 60, rul_upper[valid] / 60,
                    color='orangered', alpha=0.2, label='CI (±2.567·P₁₁)')
    ax.fill_between(timestamps / 60,
                    0.8 * true_rul / 60, 1.2 * true_rul / 60,
                    color='limegreen', alpha=0.15, label='±20 % true RUL')
    ax.set_xlabel('Time (min)')
    ax.set_ylabel('RUL (min)')
    ax.set_title('Remaining Useful Life prediction')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(bottom=0)

    plt.tight_layout()
    if save:
        path = os.path.join(OUTPUT_DIR, f'{bearing_name}_rul.png')
        fig.savefig(path, dpi=150, bbox_inches='tight')
        print(f"    Saved → {path}")
    plt.close(fig)


def plot_feature_trends(oc_id, feature_type, bearing_names,
                        data_root=LEARN_DIR, axis: str = 'horiz', save=True):
    """Plot feature time-series with fitted curves for training bearings."""
    fig, axes = plt.subplots(1, len(bearing_names), figsize=(7 * len(bearing_names), 4))
    if len(bearing_names) == 1:
        axes = [axes]

    fig.suptitle(f'OC{oc_id} — {feature_type.capitalize()} curve fit '
                 f'(training, axis={axis})', fontsize=12)

    for ax, bname in zip(axes, bearing_names):
        feats = extract_features(bname, data_root, axis=axis)
        feat  = feats[feature_type]
        k     = np.arange(len(feat), dtype=float)

        if feature_type == 'variance':
            params = fit_variance_curve(feat, k)
            fit    = _exp_model(k, *params)
            label  = f'a={params[0]:.2e}, b={params[1]:.2e}'
        else:
            params = fit_entropy_curve(feat, k)
            fit    = _dec_exp_model(k, *params)
            label  = f'a={params[0]:.2f}, b={params[1]:.2f}, c={params[2]:.4f}'

        ax.plot(k, feat, 'b-', lw=0.7, alpha=0.7, label='Feature')
        ax.plot(k, fit,  'r--', lw=1.5, label=f'Fit ({label})')
        ax.set_title(bname)
        ax.set_xlabel('Time step')
        ax.set_ylabel(feature_type.capitalize())
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save:
        path = os.path.join(OUTPUT_DIR, f'OC{oc_id}_{feature_type}_training.png')
        fig.savefig(path, dpi=150, bbox_inches='tight')
        print(f"    Saved → {path}")
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# 9.  MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main(start_frac: float = 0.5, force_recompute: bool = False):
    """
    Full pipeline: feature extraction → EKF training → RUL prediction.

    Parameters
    ----------
    start_frac      : fraction of test run at which EKF tracking begins (0–1)
    force_recompute : recompute features even if cache exists
    """
    print("=" * 68)
    print("EKF-based Remaining Useful Life Estimation (Singleton et al., 2015)")
    print("Dataset : IEEE PHM 2012 / PRONOSTIA")
    print("=" * 68)

    summary_rows = []

    for oc_id in [1, 2, 3]:
        oc           = OPERATING_CONDITIONS[oc_id]
        feature_type = OC_FEATURE[oc_id]
        axis         = OC_AXIS[oc_id]

        print(f"\n{'─'*60}")
        print(f"  Operating Condition {oc_id}:  {oc['speed_rpm']} rpm, "
              f"{oc['load_N']} N   |  Feature: {feature_type}  |  Axis: {axis}")
        print(f"{'─'*60}")

        # ── Training ─────────────────────────────────────────────────────────
        print("\n[Training]")
        mean_params, threshold, mean_init = train_oc(oc_id, feature_type, axis)

        # Plot training curve fits
        plot_feature_trends(oc_id, feature_type, oc['training'], axis=axis)

        # ── Testing ──────────────────────────────────────────────────────────
        print("\n[Testing]")
        for bname in oc['testing']:
            print(f"  {bname} …", flush=True)

            (timestamps, true_rul, pred_rul,
             rul_upper, rul_lower, feature) = predict_rul_bearing(
                bname, feature_type, mean_params, threshold, mean_init,
                axis=axis, start_frac=start_frac)

            acc = pct_within_20(true_rul, pred_rul, timestamps)
            print(f"    Accuracy ±20 % in last 500 s:  {acc:.1f} %")

            plot_bearing_results(bname, timestamps, true_rul,
                                 pred_rul, rul_upper, rul_lower,
                                 feature, feature_type, threshold, acc)

            summary_rows.append(dict(OC=oc_id, Bearing=bname,
                                     Feature=feature_type, Axis=axis,
                                     Accuracy_pct=round(acc, 1)))

    # ── Summary table ─────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  SUMMARY TABLE (% within ±20 % in last 500 s)")
    print("=" * 60)
    print(f"  {'Bearing':<14} {'OC':<5} {'Feature':<12} {'Axis':<8} {'Acc (%)':<10}")
    print(f"  {'─'*50}")
    for row in summary_rows:
        print(f"  {row['Bearing']:<14} {row['OC']:<5} "
              f"{row['Feature']:<12} {row['Axis']:<8} {row['Accuracy_pct']}")
    print("=" * 60)

    return summary_rows


# ─────────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    main(start_frac=0.5, force_recompute=False)

"""Core wavelet transforms: DWT/IDWT, shift-invariant SWT/ISWT, CWT, and MRA."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pywt


@dataclass(frozen=True)
class DWTResult:
    """Output of a multi-level Discrete Wavelet Transform."""

    coeffs: list[np.ndarray]  # [cA_J, cD_J, cD_{J-1}, ..., cD_1]
    wavelet: str
    level: int
    mode: str
    original_length: int

    @property
    def approx(self) -> np.ndarray:
        return self.coeffs[0]

    @property
    def details(self) -> list[np.ndarray]:
        """Detail bands ordered from finest (D1) to coarsest (DJ)."""
        return list(reversed(self.coeffs[1:]))


@dataclass(frozen=True)
class MRAResult:
    """Additive Multi-Resolution Analysis components in the original time domain.

    Exact reconstruction property: ``approx_component + sum(detail_components.values()) == x``.
    """

    approx_component: np.ndarray
    detail_components: dict[int, np.ndarray]  # level k (1..J) -> reconstructed D_k time series
    wavelet: str
    level: int
    mode: str

    def reconstruct(self) -> np.ndarray:
        total = self.approx_component.copy()
        for comp in self.detail_components.values():
            total += comp
        return total


@dataclass(frozen=True)
class SWTResult:
    """Output of a shift-invariant Stationary Wavelet Transform (MODWT-equivalent)."""

    coeffs: list[tuple[np.ndarray, np.ndarray]]  # PyWavelets swt format: [(cA_J, cD_J), ..., (cA_1, cD_1)]
    wavelet: str
    level: int
    original_length: int
    padded_length: int
    norm: bool


@dataclass(frozen=True)
class CWTResult:
    """Continuous Wavelet Transform time-frequency scalogram output."""

    coefficients: np.ndarray  # shape: (n_scales, n_samples), complex or real
    power: np.ndarray  # |W(s, t)|^2, shape: (n_scales, n_samples)
    scales: np.ndarray
    frequencies: np.ndarray
    periods: np.ndarray
    wavelet: str


def _validate_signal(signal: np.ndarray) -> np.ndarray:
    arr = np.asarray(signal, dtype=np.float64).ravel()
    if arr.size < 4:
        raise ValueError(f"Signal length must be >= 4 for wavelet decomposition, got {arr.size}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Signal contains NaN or Inf values; clean or impute before transform.")
    return arr


def resolve_safe_level(signal_length: int, wavelet: str, requested_level: int) -> int:
    """Clamp decomposition level to ``pywt.dwt_max_level`` to avoid boundary-aliasing artifacts."""
    w = pywt.Wavelet(wavelet)
    max_lvl = pywt.dwt_max_level(signal_length, w.dec_len)
    if max_lvl < 1:
        raise ValueError(
            f"Signal length {signal_length} is too short for wavelet '{wavelet}' "
            f"(filter length {w.dec_len})."
        )
    return min(requested_level, max_lvl)


def dwt_decompose(
    signal: np.ndarray,
    wavelet: str = "sym4",
    level: int = 4,
    mode: str = "symmetric",
    strict_level: bool = False,
) -> DWTResult:
    """Compute multi-level decimated Discrete Wavelet Transform (DWT)."""
    arr = _validate_signal(signal)
    effective_level = (
        level if strict_level else resolve_safe_level(arr.size, wavelet=wavelet, requested_level=level)
    )
    coeffs = pywt.wavedec(arr, wavelet=wavelet, mode=mode, level=effective_level)
    return DWTResult(
        coeffs=coeffs,
        wavelet=wavelet,
        level=effective_level,
        mode=mode,
        original_length=arr.size,
    )


def idwt_reconstruct(
    coeffs: list[np.ndarray],
    wavelet: str = "sym4",
    mode: str = "symmetric",
    original_length: int | None = None,
) -> np.ndarray:
    """Reconstruct a time-domain signal via Inverse Discrete Wavelet Transform (IDWT)."""
    rec = pywt.waverec(coeffs, wavelet=wavelet, mode=mode)
    if original_length is not None:
        # PyWavelets waverec pads by +1 sample for odd-length inputs; slice to exact length.
        return np.asarray(rec[:original_length], dtype=np.float64)
    return np.asarray(rec, dtype=np.float64)


def mra_decompose(
    signal: np.ndarray,
    wavelet: str = "sym4",
    level: int = 4,
    mode: str = "symmetric",
) -> MRAResult:
    """Decompose a signal into additive time-domain Multi-Resolution Analysis (MRA) bands.

    Each band (``A_J``, ``D_J``, ..., ``D_1``) is reconstructed independently via IDWT
    with all other subbands zeroed, isolating macro trend (``A_J``), swing cycles
    (``D_4, D_3``), and microstructure noise (``D_2, D_1``).
    """
    dwt = dwt_decompose(signal, wavelet=wavelet, level=level, mode=mode)
    zeros = [np.zeros_like(c) for c in dwt.coeffs]

    approx_coeffs = [dwt.coeffs[0]] + zeros[1:]
    approx_comp = idwt_reconstruct(
        approx_coeffs, wavelet=wavelet, mode=mode, original_length=dwt.original_length
    )

    detail_comps: dict[int, np.ndarray] = {}
    # coeffs index 1 -> D_J, ..., index J -> D_1
    for idx_in_coeffs in range(1, len(dwt.coeffs)):
        detail_level = dwt.level - idx_in_coeffs + 1
        band_coeffs = [z.copy() for z in zeros]
        band_coeffs[idx_in_coeffs] = dwt.coeffs[idx_in_coeffs]
        detail_comps[detail_level] = idwt_reconstruct(
            band_coeffs, wavelet=wavelet, mode=mode, original_length=dwt.original_length
        )

    return MRAResult(
        approx_component=approx_comp,
        detail_components=detail_comps,
        wavelet=wavelet,
        level=dwt.level,
        mode=mode,
    )


def swt_decompose(
    signal: np.ndarray,
    wavelet: str = "sym4",
    level: int = 4,
    norm: bool = True,
) -> SWTResult:
    """Compute shift-invariant Stationary Wavelet Transform (MODWT-equivalent).

    Unlike decimated DWT, SWT performs no downsampling and is invariant to single-bar
    shifts—critical when extracting bar-by-bar rolling features for live futures trading.
    If ``len(signal)`` is not divisible by ``2**level``, the tail is symmetrically
    padded and stripped automatically on ``iswt_reconstruct``.
    """
    arr = _validate_signal(signal)
    divisor = 2**level
    rem = arr.size % divisor
    if rem != 0:
        pad_len = divisor - rem
        padded = np.pad(arr, (0, pad_len), mode="symmetric")
    else:
        padded = arr

    coeffs = pywt.swt(padded, wavelet=wavelet, level=level, norm=norm)
    return SWTResult(
        coeffs=coeffs,
        wavelet=wavelet,
        level=level,
        original_length=arr.size,
        padded_length=padded.size,
        norm=norm,
    )


def iswt_reconstruct(swt_result: SWTResult) -> np.ndarray:
    """Reconstruct exact time-domain signal from Stationary Wavelet Transform coefficients."""
    rec = pywt.iswt(
        swt_result.coeffs,
        wavelet=swt_result.wavelet,
        norm=swt_result.norm,
    )
    return np.asarray(rec[: swt_result.original_length], dtype=np.float64)


def cwt_scalogram(
    signal: np.ndarray,
    scales: tuple[int, ...] | np.ndarray = (2, 4, 8, 12, 16, 24, 32),
    wavelet: str = "cmor1.5-1.0",
    sampling_period: float = 1.0,
) -> CWTResult:
    """Compute Continuous Wavelet Transform (CWT) time-frequency scalogram.

    Uses the analytic Complex Morlet wavelet by default to extract local spectral
    energy across trading-horizon periodicities without phase-cancellation nulls.
    """
    arr = _validate_signal(signal)
    centered = arr - np.mean(arr)
    scales_arr = np.asarray(scales, dtype=np.float64)
    coeffs, freqs = pywt.cwt(
        centered, scales=scales_arr, wavelet=wavelet, sampling_period=sampling_period
    )
    power = np.abs(coeffs) ** 2
    periods = 1.0 / np.maximum(freqs, 1e-12)
    return CWTResult(
        coefficients=coeffs,
        power=power,
        scales=scales_arr,
        frequencies=np.asarray(freqs, dtype=np.float64),
        periods=np.asarray(periods, dtype=np.float64),
        wavelet=wavelet,
    )


def wavelet_energy_distribution(coeffs: list[np.ndarray]) -> dict[str, float]:
    """Compute normalized subband energy shares from DWT coefficients ``[cA_J, cD_J..cD_1]``."""
    energies = np.array([float(np.sum(c**2)) for c in coeffs], dtype=np.float64)
    total = float(np.sum(energies))
    if total <= 1e-18:
        shares = np.full_like(energies, 1.0 / len(energies))
    else:
        shares = energies / total

    level = len(coeffs) - 1
    out: dict[str, float] = {f"A{level}": float(shares[0])}
    for idx in range(1, len(coeffs)):
        d_lvl = level - idx + 1
        out[f"D{d_lvl}"] = float(shares[idx])
    return out


def shannon_wavelet_entropy(coeffs: list[np.ndarray], normalize: bool = True) -> float:
    """Compute Shannon Wavelet Entropy across multi-resolution energy bands.

    Low entropy indicates energy concentrated in structured trend/cycle scales;
    high entropy (approaching 1.0 when normalized) indicates broadband white noise / chop.
    """
    shares = np.array(list(wavelet_energy_distribution(coeffs).values()), dtype=np.float64)
    nonzero = shares[shares > 1e-15]
    entropy = float(-np.sum(nonzero * np.log(nonzero)))
    if normalize and len(shares) > 1:
        entropy /= float(np.log(len(shares)))
    return entropy

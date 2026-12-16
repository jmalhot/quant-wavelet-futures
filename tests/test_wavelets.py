"""Unit & integrity tests for DWT/IDWT, SWT/ISWT, MRA, CWT, and causal denoising."""

from __future__ import annotations

import numpy as np
import pytest

from quant_wavelet.data.loader import generate_synthetic_futures
from quant_wavelet.wavelets import (
    benchmark_wavelet_families,
    causal_rolling_wavelet_denoise,
    cwt_scalogram,
    mra_decompose,
    run_full_idwt_integrity_suite,
    shannon_wavelet_entropy,
    verify_idwt_roundtrip,
    verify_iswt_roundtrip,
    wavelet_energy_distribution,
)
from quant_wavelet.wavelets.transforms import dwt_decompose


@pytest.fixture(scope="module")
def sample_price_series() -> np.ndarray:
    df = generate_synthetic_futures(n_bars=600, seed=7)
    return df["close"].to_numpy(dtype=np.float64)


@pytest.mark.parametrize("wavelet", ["haar", "db4", "sym4", "coif2", "bior3.3"])
@pytest.mark.parametrize("mode", ["symmetric", "periodization"])
@pytest.mark.parametrize("length", [64, 127, 256, 509])
def test_idwt_roundtrip_machine_precision(
    sample_price_series: np.ndarray, wavelet: str, mode: str, length: int
) -> None:
    sig = sample_price_series[-length:]
    row = verify_idwt_roundtrip(sig, wavelet=wavelet, level=4, mode=mode, tolerance_l_inf=1e-9)
    assert row.passed, f"IDWT round-trip failed: {row}"
    assert row.relative_l2_error < 1e-12


@pytest.mark.parametrize("wavelet", ["haar", "db4", "sym4", "coif2"])
@pytest.mark.parametrize("length", [64, 127, 256])
def test_iswt_roundtrip_and_parseval(
    sample_price_series: np.ndarray, wavelet: str, length: int
) -> None:
    sig = sample_price_series[-length:]
    row = verify_iswt_roundtrip(sig, wavelet=wavelet, level=4, tolerance_l_inf=1e-9)
    assert row.passed
    if length % 16 == 0:
        assert row.parseval_rel_error is not None
        assert row.parseval_rel_error < 1e-11


def test_mra_exact_additive_reconstruction(sample_price_series: np.ndarray) -> None:
    sig = sample_price_series[-256:]
    mra = mra_decompose(sig, wavelet="sym4", level=4, mode="symmetric")
    reconstructed = mra.reconstruct()
    max_abs = float(np.max(np.abs(sig - reconstructed)))
    rel_l2 = float(np.linalg.norm(sig - reconstructed) / np.linalg.norm(sig))
    assert max_abs < 1e-9
    assert rel_l2 < 1e-12
    assert set(mra.detail_components.keys()) == {1, 2, 3, 4}


def test_cwt_scalogram_recovers_dominant_period() -> None:
    t = np.arange(256, dtype=np.float64)
    pure_cycle = np.sin(2.0 * np.pi * t / 16.0)
    scales = np.arange(2, 40, 1)
    res = cwt_scalogram(pure_cycle, scales=scales, wavelet="cmor1.5-1.0")
    mean_power = np.mean(res.power[:, 40:-40], axis=1)
    dom_period = res.periods[int(np.argmax(mean_power))]
    assert abs(dom_period - 16.0) < 2.5


def test_energy_and_entropy_bounds(sample_price_series: np.ndarray) -> None:
    dwt = dwt_decompose(np.diff(np.log(sample_price_series[-128:])), wavelet="sym4", level=4)
    dist = wavelet_energy_distribution(dwt.coeffs)
    assert abs(sum(dist.values()) - 1.0) < 1e-12
    ent = shannon_wavelet_entropy(dwt.coeffs, normalize=True)
    assert 0.0 <= ent <= 1.0


def test_causal_denoising_strict_causality(sample_price_series: np.ndarray) -> None:
    sig = sample_price_series[-200:].copy()
    cut = 140
    base = causal_rolling_wavelet_denoise(sig, window_size=64, wavelet="sym4", level=4)

    perturbed = sig.copy()
    perturbed[cut + 1 :] *= 3.0
    alt = causal_rolling_wavelet_denoise(perturbed, window_size=64, wavelet="sym4", level=4)

    assert np.array_equal(np.isnan(base[: cut + 1]), np.isnan(alt[: cut + 1]))
    valid = ~np.isnan(base[: cut + 1])
    assert np.max(np.abs(base[: cut + 1][valid] - alt[: cut + 1][valid])) == 0.0


def test_full_integrity_suite_and_family_benchmark(sample_price_series: np.ndarray) -> None:
    suite = run_full_idwt_integrity_suite(sample_price_series)
    assert all(r.passed for r in suite)

    bench = benchmark_wavelet_families(np.log(sample_price_series), families=("db4", "sym4"), levels=(2, 3))
    assert len(bench) == 4
    assert all(r.idwt_max_abs_err < 1e-10 for r in bench)

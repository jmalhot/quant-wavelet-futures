"""Typed configuration dataclasses for the Quant Wavelet Futures pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class WaveletConfig:
    """Parameters governing causal multi-resolution wavelet decomposition and denoising."""

    wavelet: str = "sym4"
    level: int = 4
    window_size: int = 128  # dwt_max_level(128, sym4.dec_len=8) == 4 -> full D1..D4 + A4
    mode: str = "symmetric"
    threshold_rule: str = "bayes"  # "universal" | "bayes" | "sure"
    threshold_mode: str = "soft"  # "soft" | "hard"
    cwt_wavelet: str = "cmor1.5-1.0"
    cwt_scales: tuple[int, ...] = (2, 4, 8, 12, 16, 24, 32)


@dataclass(frozen=True)
class TripleBarrierConfig:
    """Parameters for López de Prado Triple Barrier Method labeling."""

    vol_span: int = 20
    pt_mult: float = 1.5
    sl_mult: float = 1.5
    max_holding_bars: int = 10
    min_ret: float = 0.0015


@dataclass(frozen=True)
class ValidationConfig:
    """Parameters for Purged K-Fold and Walk-Forward out-of-sample validation."""

    n_purged_splits: int = 5
    embargo_pct: float = 0.02
    wf_initial_train_bars: int = 750
    wf_test_bars: int = 180
    wf_step_bars: int = 180
    wf_purge_bars: int = 12


@dataclass(frozen=True)
class ConfluenceConfig:
    """Signal weighting and futures execution cost parameters."""

    weight_ml: float = 0.50
    weight_wavelet: float = 0.20
    weight_technical: float = 0.15
    weight_sr: float = 0.15
    meta_prob_long_gate: float = 0.50
    meta_prob_short_gate: float = 0.52
    long_entry_threshold: float = 0.12
    short_entry_threshold: float = -0.25  # Asymmetric bar: higher conviction needed to short ES
    max_entropy_gate: float = 0.96
    point_value_usd: float = 50.0  # E-mini S&P 500 (ES) = $50/point
    tick_size: float = 0.25
    slippage_ticks: float = 1.0  # 1 tick per side
    commission_per_side_usd: float = 2.25


@dataclass(frozen=True)
class PipelineConfig:
    """Master configuration for reproducible training, verification, and ONNX export."""

    symbol: str = "ES=F"
    secondary_symbol: str = "NQ=F"
    start_date: str = "2018-01-01"
    random_seed: int = 42
    wavelet: WaveletConfig = field(default_factory=WaveletConfig)
    barrier: TripleBarrierConfig = field(default_factory=TripleBarrierConfig)
    validation: ValidationConfig = field(default_factory=ValidationConfig)
    confluence: ConfluenceConfig = field(default_factory=ConfluenceConfig)
    data_dir: Path = field(default_factory=lambda: Path("data/raw"))
    artifacts_dir: Path = field(default_factory=lambda: Path("artifacts"))
    docs_dir: Path = field(default_factory=lambda: Path("docs"))

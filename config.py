"""
config.py — Single source of truth for the "Authenticated, Yet Erased" project.

Every parameter that the paper's quantitative claims depend on lives here.
No magic numbers anywhere else in the codebase.

Design principles
-----------------
1. Frozen dataclasses everywhere — configurations are immutable values, not
   dictionaries that can drift mid-experiment.
2. Single root seed — all per-experiment, per-component, per-run seeds are
   derived deterministically. Re-running with the same root seed reproduces
   identical results on the same hardware.
3. Self-validating — every config dataclass runs invariant checks in
   __post_init__; impossible configurations fail at construction, not 1000
   simulation steps later.
4. Self-documenting — every field has a docstring. A reviewer can read this
   file top-to-bottom and understand what is being measured and why.
5. Manifest-emitting — the export_run_metadata() function snapshots the entire
   environment (config, git commit, GPU info, library versions, dataset
   checksums) into a JSON manifest written to every result directory.
6. Citation-anchored — every value with a literature source carries an inline
   reference. Default parameters that diverge from cited values document the
   reason.

Coordinate conventions
----------------------
- Lengths in metres, times in seconds, speeds in m/s, accelerations in m/s².
- Probabilities and rates are in [0, 1], NOT percentages.
- Angles in radians (rotations in degrees are tagged with `_deg` suffix).
- Geographic coordinates use SUMO local Cartesian (origin at scenario centre).

Hardware target
---------------
4× NVIDIA RTX 3090 (24 GB each), Intel Xeon Silver 4314 (64 cores), 384 GB
DDR4. CUDA-deterministic mode is enforced; cuDNN benchmark mode is disabled.

Standards referenced
--------------------
- ETSI TS 103 324 V2.1.1 (2023-06) — Collective Perception Service, Release 2.
- ETSI TS 102 941 V2.2.1 (2022-11) — Trust and Privacy Management.
- ETSI TS 103 097 V2.1.1 (2021-10) — Secured-Message Profile for ITS.
- ETSI TR 103 460 V1.1.1 (2020-10) — Pre-standardization study on Misbehavior
  Detection (informative; TS 103 324 §5.2 NOTE defers validity-check details
  to this TR).
- IEEE 1609.2-2022 — Security Services for WAVE.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import platform
import random
import re
import subprocess
import sys
from dataclasses import FrozenInstanceError, asdict, dataclass, field, fields
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Mapping, Sequence

# Module version — bumped on any backwards-incompatible parameter change.
# Captured into the manifest so a reviewer can verify they are reproducing
# the same configuration schema, not just the same parameter values.
__module_version__ = "1.0.0"

# Third-party imports are guarded so config.py remains importable in
# minimal environments (e.g., for documentation generation, lint tooling).
try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]


# =============================================================================
# Section 1 — Project paths
# =============================================================================
# All paths are resolved relative to the project root, which is the parent of
# the directory containing this file. Tests and the orchestrator must never
# hard-code absolute paths. The layout assumes config.py lives in `src/`; if
# this file is moved to the project root, `PROJECT_ROOT` collapses to a
# single parent which is still consistent for downstream uses.

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
SRC_DIR: Path = PROJECT_ROOT / "src"
DATA_DIR: Path = PROJECT_ROOT / "data"
DATA_RAW_DIR: Path = DATA_DIR / "raw"
DATA_INTERIM_DIR: Path = DATA_DIR / "interim"
DATA_PROCESSED_DIR: Path = DATA_DIR / "processed"
SCENARIOS_DIR: Path = PROJECT_ROOT / "scenarios"
CHECKPOINTS_DIR: Path = PROJECT_ROOT / "checkpoints"
RESULTS_DIR: Path = PROJECT_ROOT / "results"
RESULTS_DATA_DIR: Path = RESULTS_DIR / "data"
RESULTS_FIGURES_DIR: Path = RESULTS_DIR / "figures"
RESULTS_TABLES_DIR: Path = RESULTS_DIR / "tables"
RESULTS_LOGS_DIR: Path = RESULTS_DIR / "logs"
RESULTS_STATS_DIR: Path = RESULTS_DIR / "statistics"
DOCS_DIR: Path = PROJECT_ROOT / "docs"


def ensure_directories() -> None:
    """Create all writable directories. Idempotent; safe to call repeatedly."""
    for d in (
        DATA_INTERIM_DIR,
        DATA_PROCESSED_DIR,
        CHECKPOINTS_DIR,
        RESULTS_DATA_DIR,
        RESULTS_FIGURES_DIR,
        RESULTS_TABLES_DIR,
        RESULTS_LOGS_DIR,
        RESULTS_STATS_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)


# =============================================================================
# Section 2 — Reproducibility: seed derivation
# =============================================================================
# Single 64-bit root seed. Every component derives its seed deterministically
# via SHA-256 over (root_seed, component_label, run_index). This guarantees
# (a) full reproducibility of any individual experiment, and (b) statistical
# independence across components within a run.
#
# Note: `seed_everything` operates with a 32-bit mask because legacy NumPy
# (≤ 1.16) and several PyTorch RNG paths internally cast to int32. The full
# 64-bit value returned by `derive_seed` is still useful for higher-precision
# seeds where supported (e.g., new NumPy generators). When mixing the two,
# downstream code should use `derive_seed` for the original 64-bit value and
# call `seed_everything` with the same value for the global-state path.

ROOT_SEED: int = 0xA1_EE_7A_5E_D  # arbitrary fixed 33-bit constant; spelled
                                   # "AYE-ERASED" mnemonically (A1 EE 7A 5E
                                   # D ≈ "AIEERAS5ED" in mixed digits).
SEED_MASK_64: int = (1 << 64) - 1
SEED_MASK_32: int = (1 << 32) - 1


def derive_seed(component: str, run_index: int = 0, root: int = ROOT_SEED) -> int:
    """Derive a 64-bit reproducible seed for a named component and run index.

    Parameters
    ----------
    component : str
        Stable label for the consumer (e.g., "kinematic_scorer.train").
        Use dotted snake_case; this is hashed verbatim.
    run_index : int
        Zero-based index for repeated runs of the same component (e.g., for
        bootstrap resampling or independent training seeds in an ensemble).
    root : int
        Root seed; defaults to ROOT_SEED. Override only in unit tests.

    Returns
    -------
    int
        A 64-bit integer suitable for seeding numpy.random, torch, and Python's
        random module. Downstream callers that need a 32-bit-safe value should
        mask with ``& SEED_MASK_32``.
    """
    if not isinstance(component, str) or not component:
        raise ValueError("component must be a non-empty string")
    if run_index < 0:
        raise ValueError("run_index must be non-negative")
    payload = f"{root}:{component}:{run_index}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], byteorder="big") & SEED_MASK_64


def seed_everything(seed: int, *, deterministic_cudnn: bool = True) -> None:
    """Seed all sources of randomness used in this project.

    Sets seeds for: Python's `random`, NumPy, PyTorch (CPU + CUDA), and the
    `PYTHONHASHSEED` environment variable. When `deterministic_cudnn` is True,
    cuDNN is forced into deterministic mode (slower, but bit-exact across
    runs), and benchmark autotuning is disabled.

    Parameters
    ----------
    seed : int
        Seed value. Internally masked to 32 bits for compatibility with
        libraries that cast to int32. The 32-bit mask trades 32 bits of
        entropy for portability; for our root seed of ~33 bits this is
        immaterial.
    deterministic_cudnn : bool
        If True, force cuDNN into deterministic mode. Set False only when
        benchmarking throughput (and document the deviation).

    Notes
    -----
    PyTorch deterministic mode is set via `torch.use_deterministic_algorithms`
    when available (PyTorch ≥ 1.8). This will RAISE on operations that lack
    deterministic implementations — that is the desired behaviour, because it
    surfaces non-determinism as a hard failure rather than silent drift.
    """
    seed32 = int(seed) & SEED_MASK_32
    os.environ["PYTHONHASHSEED"] = str(seed32)
    random.seed(seed32)
    if np is not None:
        np.random.seed(seed32)
    if torch is not None:
        torch.manual_seed(seed32)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed32)
        if deterministic_cudnn:
            # CUBLAS workspace config required for deterministic matmul on
            # newer CUDA versions. See PyTorch docs:
            # https://docs.pytorch.org/docs/stable/notes/randomness.html
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
            try:
                torch.use_deterministic_algorithms(True, warn_only=False)
            except (AttributeError, RuntimeError):
                # Older PyTorch or unsupported op — fall back silently; we
                # still seed everything else above.
                pass
            if hasattr(torch.backends, "cudnn"):
                torch.backends.cudnn.deterministic = True
                torch.backends.cudnn.benchmark = False


# =============================================================================
# Section 3 — Hardware configuration
# =============================================================================

_CUDA_VISIBLE_DEVICES_RE = re.compile(r"^(\d+)(,\d+)*$")


@dataclass(frozen=True)
class HardwareConfig:
    """Hardware-related runtime configuration.

    Attributes
    ----------
    num_gpus : int
        Number of GPUs to use for distributed training. Default 4 matches the
        target server (4× RTX 3090). Set to 0 for CPU-only operation; in that
        case `cuda_visible_devices` MUST be either None or the empty string.
    cuda_visible_devices : str | None
        Value to set for the CUDA_VISIBLE_DEVICES environment variable. None
        means "do not modify"; the empty string means "expose no GPUs" (CPU
        fallback for CI). Use "0,1,2,3" to pin to the four target GPUs. Must
        match `num_gpus` when both are set (validated in __post_init__).
    cpu_threads_per_worker : int
        OMP_NUM_THREADS / MKL_NUM_THREADS for each data-loader worker. Set
        below total core count to leave headroom for other processes. The
        effective thread budget is `dataloader_workers × cpu_threads_per_worker`,
        which should fit within `os.cpu_count()` minus a safety margin.
    dataloader_workers : int
        Number of parallel workers per DataLoader.
    pin_memory : bool
        Whether to pin DataLoader memory; True is faster on CUDA, no effect
        on CPU.
    distributed_backend : str
        Backend for torch.distributed. "nccl" for multi-GPU CUDA training,
        "gloo" for CPU or cross-platform.
    distributed_init_method : str
        Initialisation URL for torch.distributed. "env://" reads the standard
        torchrun environment variables.
    device_map_strategy : str
        Allocation strategy when multiple components compete for GPUs. "data"
        replicates the same model on each GPU and shards data (DDP);
        "pipeline" places consecutive layers on consecutive GPUs (relevant
        for the learned generator at scale); "round_robin" assigns whole
        components to GPUs in rotation (relevant for ablation sweeps).
    """

    num_gpus: int = 4
    cuda_visible_devices: str | None = "0,1,2,3"
    cpu_threads_per_worker: int = 8
    dataloader_workers: int = 4
    pin_memory: bool = True
    distributed_backend: str = "nccl"
    distributed_init_method: str = "env://"
    device_map_strategy: str = "data"

    def __post_init__(self) -> None:
        if self.num_gpus < 0:
            raise ValueError("num_gpus must be non-negative")
        if self.cpu_threads_per_worker < 1:
            raise ValueError("cpu_threads_per_worker must be ≥ 1")
        if self.dataloader_workers < 0:
            raise ValueError("dataloader_workers must be non-negative")
        if self.distributed_backend not in {"nccl", "gloo", "mpi"}:
            raise ValueError(
                f"distributed_backend={self.distributed_backend!r} not in "
                "{'nccl','gloo','mpi'}"
            )
        if self.device_map_strategy not in {"data", "pipeline", "round_robin"}:
            raise ValueError(
                f"device_map_strategy={self.device_map_strategy!r} not in "
                "{'data','pipeline','round_robin'}"
            )
        # Cross-validation: GPU count ↔ visible-devices coherence.
        if self.cuda_visible_devices is not None and self.cuda_visible_devices != "":
            if not _CUDA_VISIBLE_DEVICES_RE.match(self.cuda_visible_devices):
                raise ValueError(
                    f"cuda_visible_devices={self.cuda_visible_devices!r} is "
                    "not a comma-separated list of non-negative integers"
                )
            declared = len(self.cuda_visible_devices.split(","))
            if self.num_gpus > 0 and declared != self.num_gpus:
                raise ValueError(
                    f"num_gpus={self.num_gpus} but "
                    f"cuda_visible_devices={self.cuda_visible_devices!r} "
                    f"declares {declared} devices"
                )
            if self.num_gpus == 0:
                raise ValueError(
                    "num_gpus=0 requires cuda_visible_devices to be None or "
                    "the empty string"
                )
        # Soft thread-budget warning (never raises; reproducibility is
        # unaffected by oversubscription, performance is).
        cpu_total = os.cpu_count() or 0
        if cpu_total > 0:
            budget = self.dataloader_workers * self.cpu_threads_per_worker
            if budget > cpu_total:
                logging.getLogger(__name__).warning(
                    "HardwareConfig thread budget %d exceeds os.cpu_count()=%d; "
                    "expect contention.", budget, cpu_total,
                )


# =============================================================================
# Section 4 — Cryptographic layer parameters
# =============================================================================

@dataclass(frozen=True)
class CryptoConfig:
    """Parameters for the authenticated V2X channel.

    The cryptographic layer is *not* the contribution of this paper; it is the
    means. We use NIST P-256 (128-bit security) throughout, matching IEEE
    1609.2-2022 and the secured-message profile of ETSI TS 103 097 V2.1.1.

    Wire-format note: the deployed Collective Perception Service uses ASN.1
    UPER encoding of the CPM PDU per ETSI TS 103 324 V2.1.1 Annex A. Our
    `crypto_layer.py` signs length-prefixed byte envelopes; this is a faithful
    abstraction because the signature commits to the exact byte payload at
    verification time, regardless of serialization. See the docstring of
    `crypto_layer.py` for the full disclosure.

    Attributes
    ----------
    curve_name : str
        Elliptic-curve identifier accepted by the `cryptography` library.
    hash_algorithm : str
        Hash function for signature derivation; SHA-256 is the standard
        companion for P-256.
    pseudonym_lifetime_urban_s : float
        Pseudonym validity period in seconds at urban intersections.
        Reference: ETSI TS 102 941 V2.2.1 §6.2 (Pseudonym Lifetime
        Management) recommends bounded short lifetimes in dense traffic;
        the typical operating value is 5–10 min. Default 600 s = 10 min.
    pseudonym_lifetime_highway_s : float
        Pseudonym validity period on highway segments. Longer is permissible
        due to lower intersection density and reduced tracking risk; 30 min
        is the most aggressive value commonly cited in the V2X security
        literature.
    pseudonym_lifetime_high_risk_s : float
        Pseudonym validity period in high-risk zones (toll plazas, border
        crossings, school zones) where shorter lifetimes mitigate
        correlation attacks. Default 300 s = 5 min.
    pseudonym_force_refresh_messages : int
        Force a pseudonym refresh after this many transmitted messages,
        independent of time, to defeat traffic-analysis attacks correlating
        message count with pseudonym tenure.
    pseudonym_transition_delay_max_s : float
        Maximum random delay before first transmission under a new pseudonym.
        Uniform sampling over [0, this value] reduces linkability.
    aggregate_batch_size_max : int
        Maximum number of CPMs aggregated by an RSU into a single signature
        before forwarding to the edge. Above this, batching wraps to a new
        aggregate. 200 is consistent with typical urban-intersection densities
        in CARLA/SUMO traces.
    target_per_op_latency_ms : float
        Latency budget per cryptographic operation. The self-test in
        `crypto_layer.py` asserts the measured median is below this. Sized
        to leave headroom under the 100-ms CPM cadence (T_GenCpm lower bound
        from ETSI TS 103 324 §6.1.1 / Annex F).
    cpm_compliant_mode : bool
        When True, every signed broadcast is validated against the minimum
        CPM mandatory-field set (object ID, time of measurement, position
        with confidence) per ETSI TS 103 324 §7.1.8 before encoding. Adds
        a constant-time check per broadcast; recommended on for reviewer
        reproducibility, off only for ablation runs that probe robustness
        to malformed inputs.
    """

    curve_name: str = "SECP256R1"
    hash_algorithm: str = "SHA256"
    pseudonym_lifetime_urban_s: float = 600.0
    pseudonym_lifetime_highway_s: float = 1800.0
    pseudonym_lifetime_high_risk_s: float = 300.0
    pseudonym_force_refresh_messages: int = 100
    pseudonym_transition_delay_max_s: float = 5.0
    aggregate_batch_size_max: int = 200
    target_per_op_latency_ms: float = 2.0
    cpm_compliant_mode: bool = True

    def __post_init__(self) -> None:
        if self.curve_name != "SECP256R1":
            raise ValueError(
                "Only SECP256R1 (NIST P-256) is supported; the paper's claims "
                "are evaluated at 128-bit security per IEEE 1609.2-2022 and "
                "ETSI TS 103 097 V2.1.1."
            )
        if self.hash_algorithm != "SHA256":
            raise ValueError(
                "Only SHA-256 is supported (companion of P-256 per "
                "IEEE 1609.2-2022)."
            )
        for name in (
            "pseudonym_lifetime_urban_s",
            "pseudonym_lifetime_highway_s",
            "pseudonym_lifetime_high_risk_s",
            "pseudonym_transition_delay_max_s",
            "target_per_op_latency_ms",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.pseudonym_force_refresh_messages < 1:
            raise ValueError("pseudonym_force_refresh_messages must be ≥ 1")
        if self.aggregate_batch_size_max < 1:
            raise ValueError("aggregate_batch_size_max must be ≥ 1")
        # Lifetime ordering invariant: high-risk ≤ urban ≤ highway is the
        # operating convention; we enforce it because reversed values silently
        # produce nonsensical regimes (high-risk pseudonyms outliving urban).
        if not (
            self.pseudonym_lifetime_high_risk_s
            <= self.pseudonym_lifetime_urban_s
            <= self.pseudonym_lifetime_highway_s
        ):
            raise ValueError(
                "Pseudonym lifetimes must satisfy "
                "high_risk ≤ urban ≤ highway: got "
                f"high_risk={self.pseudonym_lifetime_high_risk_s}, "
                f"urban={self.pseudonym_lifetime_urban_s}, "
                f"highway={self.pseudonym_lifetime_highway_s}"
            )


# =============================================================================
# Section 5 — Threat model parameters
# =============================================================================

class AttackClass(str, Enum):
    """Named adversarial attack classes (see docs/threat_model.md).

    Inherits from ``str`` so values JSON-serialise as their literal names —
    important for downstream log analysis and figure regeneration.

    Mapping to Zhang et al. USENIX'24 taxonomy (see docs/threat_model.md §4):
      VRU_ERASURE      ↔ targeted object removal
      VRU_FABRICATION  ↔ targeted object spoofing
      VRU_DISPLACEMENT ↔ (novel; not studied in Zhang et al.)
    """

    VRU_ERASURE = "vru_erasure"
    VRU_DISPLACEMENT = "vru_displacement"
    VRU_FABRICATION = "vru_fabrication"


class AttackerKnowledge(str, Enum):
    """The K component of the B-CV capability tuple ⟨Σ, K, O, T⟩.

    Reflects how much the adversary knows about the defender's perception
    and fusion pipeline. White-box is the strongest realistic assumption;
    grey-box covers an adversary with public-knowledge access to the defence
    parameters but no internal seeds; black-box is the weakest.
    """

    WHITE_BOX = "white_box"
    GREY_BOX = "grey_box"
    BLACK_BOX = "black_box"


class LearnedGeneratorArch(str, Enum):
    """Architectures supported by the learned adversarial generator.

    Listed as an Enum so a typo in `learned_generator_arch` is caught at
    config construction rather than producing a mystery failure when
    `threat_model.py` attempts to dispatch on the string.
    """

    TRANSFORMER_SMALL = "transformer_small"
    TRANSFORMER_BASE = "transformer_base"
    MLP_BASELINE = "mlp_baseline"


@dataclass(frozen=True)
class ThreatModelConfig:
    """Parameters for the Byzantine-but-cryptographically-valid (B-CV) adversary.

    The attacker is modelled as a registered V2X participant with valid
    long-term credentials; cryptographic verification of their messages
    succeeds. The attacker subverts cooperative perception at the application
    layer by perturbing CPM contents within plausibility constraints. See
    `docs/threat_model.md` for the full formal model, including the capability
    tuple ⟨Σ, K, O, T⟩ and the formal plausibility predicate.

    Attributes
    ----------
    attacker_fraction_grid : tuple[float, ...]
        Fractions α of authenticated vehicles that are compromised, swept in
        the main result figure. Must lie in [0, 1).
    attack_classes : tuple[AttackClass, ...]
        Attack classes evaluated. Default covers the full taxonomy.
    coordinated_attacker_groups : tuple[int, ...]
        Group sizes g of colluding attackers; 1 = independent attackers,
        > 1 = coordinated attacks across g vehicles. The defence's
        coordination ceiling `coordination_ceiling_g_max` (in `FusionConfig`)
        is set with respect to the maximum of this grid.
    attack_rate_limit_per_second : float
        Maximum attack actions per attacker per second. Constrains the
        attacker to evade naive frequency-based detection.
    plausibility_pedestrian_max_accel_m_s2 : float
        Upper bound on plausible pedestrian acceleration, used by the
        adversary's plausibility-preserving perturbations. Reference:
        Bohrer & Höger 2016 (typical adult sprint start ≈ 2.0 m/s²). Children
        and wheelchair users have separate envelopes set inside `threat_model.py`.
    plausibility_cyclist_max_accel_m_s2 : float
        Upper bound on plausible cyclist longitudinal acceleration.
        Reference: Olde Kalter 2007 (cyclist start acceleration ≈ 1.0–2.5 m/s²
        steady, peak ≈ 3.0 m/s²).
    plausibility_position_noise_std_m : float
        Standard deviation of position perturbation (metres) the adversary
        may apply while remaining within sensor-noise envelopes typical of
        modern automotive LiDAR/camera fusion at 30–50 m range. Default
        0.30 m matches the Adv-OPV2V noise envelope (Zhang et al.
        USENIX'24 §6.2) for direct numerical comparability.
    zhang_noise_position_m : float
        Uniform-distribution upper bound for position noise injection,
        matching the Adv-OPV2V evaluation envelope of Zhang et al.
        USENIX'24 §6.2 ("uniform noise of at most 0.2 m"). Adopting their
        envelope lets a reviewer compare our TPR/FPR head-to-head with their
        Table 3 without rescaling.
    zhang_noise_rotation_deg : float
        Uniform-distribution upper bound for rotation noise injection in
        degrees, matching Zhang et al. USENIX'24 §6.2 ("uniform noise of at
        most 0.2°"). Same rationale as `zhang_noise_position_m`.
    max_attack_compute_ms : float
        Per-frame computation budget for the adversary. An attack that
        cannot be generated in this budget is dropped on the current frame
        (the adversary falls open to honest behaviour). Reference: Zhang et
        al. USENIX'24 §4.1 (zero-delay attack scheduling). Default 100 ms
        matches the CPM cadence (T_GenCpm lower bound, ETSI TS 103 324
        §6.1.1 / Annex F).
    learned_generator_enabled : bool
        Whether to train and use the DNN-based adversarial generator. Set
        False for ablation runs that use rule-based attacks only.
    learned_generator_arch : LearnedGeneratorArch
        Architecture identifier for the generator. Validated against the
        enum so a typo is caught at config construction.
    capability_omega : str
        The Σ component of the B-CV capability tuple: which signing keys the
        adversary holds. Documentation-only field, included in the manifest
        for traceability. Default is the single-attacker case.
    capability_kappa : AttackerKnowledge
        The K component: adversary's knowledge of the defence pipeline.
        White-box is the default (Kerckhoffs's principle).
    capability_omicron : str
        The O component: which broadcasts the adversary observes at attack
        time. Default "broadcast_only" means the adversary only sees what is
        on the V2X channel.
    capability_tau_ms : float
        The T component: timing budget per frame. Bound to
        `max_attack_compute_ms` by invariant.
    """

    attacker_fraction_grid: tuple[float, ...] = (
        0.00, 0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30,
    )
    attack_classes: tuple[AttackClass, ...] = (
        AttackClass.VRU_ERASURE,
        AttackClass.VRU_DISPLACEMENT,
        AttackClass.VRU_FABRICATION,
    )
    coordinated_attacker_groups: tuple[int, ...] = (1, 2, 4)
    attack_rate_limit_per_second: float = 10.0
    plausibility_pedestrian_max_accel_m_s2: float = 2.0
    plausibility_cyclist_max_accel_m_s2: float = 3.0
    plausibility_position_noise_std_m: float = 0.30
    zhang_noise_position_m: float = 0.20
    zhang_noise_rotation_deg: float = 0.20
    max_attack_compute_ms: float = 100.0
    learned_generator_enabled: bool = True
    learned_generator_arch: LearnedGeneratorArch = LearnedGeneratorArch.TRANSFORMER_SMALL
    capability_omega: str = "single_attacker_credentials"
    capability_kappa: AttackerKnowledge = AttackerKnowledge.WHITE_BOX
    capability_omicron: str = "broadcast_only"
    capability_tau_ms: float = 100.0

    def __post_init__(self) -> None:
        if not self.attacker_fraction_grid:
            raise ValueError("attacker_fraction_grid must be non-empty")
        for f in self.attacker_fraction_grid:
            if not 0.0 <= f < 1.0:
                raise ValueError(f"attacker fraction {f} not in [0, 1)")
        if not self.attack_classes:
            raise ValueError("attack_classes must be non-empty")
        for g in self.coordinated_attacker_groups:
            if g < 1:
                raise ValueError("coordinated_attacker group size must be ≥ 1")
        if self.attack_rate_limit_per_second <= 0:
            raise ValueError("attack_rate_limit_per_second must be positive")
        for name in (
            "plausibility_pedestrian_max_accel_m_s2",
            "plausibility_cyclist_max_accel_m_s2",
            "plausibility_position_noise_std_m",
            "zhang_noise_position_m",
            "zhang_noise_rotation_deg",
            "max_attack_compute_ms",
            "capability_tau_ms",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if abs(self.capability_tau_ms - self.max_attack_compute_ms) > 1e-9:
            raise ValueError(
                "capability_tau_ms must equal max_attack_compute_ms; the "
                "former is the formal-model name, the latter is the runtime "
                "knob, but they refer to the same constraint."
            )
        if not isinstance(self.capability_kappa, AttackerKnowledge):
            raise ValueError(
                "capability_kappa must be an AttackerKnowledge enum value"
            )
        if not isinstance(self.learned_generator_arch, LearnedGeneratorArch):
            raise ValueError(
                "learned_generator_arch must be a LearnedGeneratorArch enum "
                "value"
            )


# =============================================================================
# Section 6 — Perception fusion (defence) parameters
# =============================================================================

@dataclass(frozen=True)
class FusionConfig:
    """Parameters for the cross-validated cooperative perception module.

    The defence consists of three submodules whose decisions are combined:
    (a) kinematic plausibility scoring, (b) k-of-n multi-observer
    corroboration, (c) Bayesian reputation tracking. See `docs/threat_model.md`
    §5 (Defence Guarantees) for the formal proposition relating k, n, α, and
    `coordination_ceiling_g_max`.

    Attributes
    ----------
    k_of_n_threshold : int
        Minimum number of independent authenticated observers that must
        report a consistent VRU detection (geometric IoU ≥ iou_threshold)
        for the detection to enter accepted state. Set with respect to
        `coordination_ceiling_g_max`: the formal proposition rejects
        fabrication with probability 1 when k > g_max.
    n_observers_window : int
        Sliding window size (number of latest observers) over which k-of-n
        is evaluated.
    iou_threshold : float
        Intersection-over-union threshold for considering two VRU detections
        from different observers as referring to the same physical object.
    kinematic_max_accel_pedestrian_m_s2 : float
        Acceleration envelope used by the plausibility scorer for pedestrians.
        Slightly above the attacker's plausibility bound so that the defence
        does not over-reject borderline-legitimate detections. The margin is
        validated against `ThreatModelConfig.plausibility_pedestrian_max_accel_m_s2`
        in `ProjectConfig.__post_init__`.
    kinematic_max_accel_cyclist_m_s2 : float
        Same, for cyclists.
    kinematic_max_lateral_g : float
        Maximum lateral acceleration (units of g) considered plausible for
        any VRU. Above this, the trajectory is implausible.
    reputation_prior_alpha : float
        Beta-distribution prior α (positive evidence) for new pseudonyms.
    reputation_prior_beta : float
        Beta-distribution prior β (negative evidence) for new pseudonyms.
    reputation_decay_half_life_s : float
        Reputation evidence decays exponentially with this half-life so that
        old behaviour does not dominate current decisions. Must be ≥ the
        urban-pseudonym lifetime so reputation persists across at least one
        pseudonym tenure (validated in `ProjectConfig.__post_init__`).
    decision_weight_kinematic : float
        Weight of the kinematic plausibility score in the final decision
        (must be in [0, 1]; weights need not sum to 1, since they are
        combined log-multiplicatively, but at least one must be positive).
    decision_weight_corroboration : float
        Weight of the multi-observer corroboration signal.
    decision_weight_reputation : float
        Weight of the reputation signal.
    accept_threshold : float
        Final score above which a detection is accepted.
    reject_threshold : float
        Final score below which a detection is rejected. Scores in
        [reject_threshold, accept_threshold] are flagged "pending" — the AV
        planner treats them as low-confidence and requests further
        observation. The gap accept − reject must be ≥
        `decision_gap_min` to ensure the pending band is meaningful.
    decision_gap_min : float
        Minimum required gap between accept_threshold and reject_threshold.
        A gap below this means the pending band is essentially absent and
        the defence behaves as a hard binary classifier.
    train_kinematic_scorer : bool
        Whether to train the learned kinematic-plausibility residual head.
        False = use the rule-based scorer only.
    kinematic_scorer_epochs : int
        Training epochs for the kinematic-plausibility residual head.
    kinematic_scorer_lr : float
        Initial learning rate (cosine schedule by default).
    kinematic_scorer_batch_size : int
        Per-GPU mini-batch size; effective batch is num_gpus × this value.
    coordination_ceiling_g_max : int
        Maximum number of colluding attackers the defence is designed to
        reject with probability 1 on fabrication. Set so that k_of_n_threshold
        > coordination_ceiling_g_max, which is the structural condition for
        the Proposition-1 fabrication guarantee in
        `docs/threat_model.md` §5.
    """

    k_of_n_threshold: int = 2
    n_observers_window: int = 5
    iou_threshold: float = 0.30
    kinematic_max_accel_pedestrian_m_s2: float = 2.5
    kinematic_max_accel_cyclist_m_s2: float = 3.5
    kinematic_max_lateral_g: float = 0.50
    reputation_prior_alpha: float = 1.0
    reputation_prior_beta: float = 1.0
    reputation_decay_half_life_s: float = 600.0
    decision_weight_kinematic: float = 0.40
    decision_weight_corroboration: float = 0.40
    decision_weight_reputation: float = 0.20
    accept_threshold: float = 0.60
    reject_threshold: float = 0.30
    decision_gap_min: float = 0.10
    train_kinematic_scorer: bool = True
    kinematic_scorer_epochs: int = 30
    kinematic_scorer_lr: float = 1.0e-3
    kinematic_scorer_batch_size: int = 64
    coordination_ceiling_g_max: int = 1

    def __post_init__(self) -> None:
        if self.k_of_n_threshold < 1:
            raise ValueError("k_of_n_threshold must be ≥ 1")
        if self.n_observers_window < self.k_of_n_threshold:
            raise ValueError(
                f"n_observers_window ({self.n_observers_window}) must be ≥ "
                f"k_of_n_threshold ({self.k_of_n_threshold})"
            )
        if not 0.0 < self.iou_threshold <= 1.0:
            raise ValueError("iou_threshold must be in (0, 1]")
        if not 0.0 <= self.reject_threshold < self.accept_threshold <= 1.0:
            raise ValueError(
                "Require 0 ≤ reject_threshold < accept_threshold ≤ 1"
            )
        if self.accept_threshold - self.reject_threshold < self.decision_gap_min:
            raise ValueError(
                f"accept_threshold − reject_threshold = "
                f"{self.accept_threshold - self.reject_threshold:.3f} < "
                f"decision_gap_min ({self.decision_gap_min}); the pending "
                "band would collapse."
            )
        weights = (
            self.decision_weight_kinematic,
            self.decision_weight_corroboration,
            self.decision_weight_reputation,
        )
        for w in weights:
            if not 0.0 <= w <= 1.0:
                raise ValueError("decision weights must lie in [0, 1]")
        if sum(weights) <= 0:
            raise ValueError(
                "At least one decision weight must be positive; otherwise "
                "the fused score is identically zero."
            )
        if self.reputation_prior_alpha <= 0 or self.reputation_prior_beta <= 0:
            raise ValueError("Beta prior parameters must be positive")
        if self.kinematic_scorer_epochs < 1:
            raise ValueError("kinematic_scorer_epochs must be ≥ 1")
        if self.kinematic_scorer_lr <= 0:
            raise ValueError("kinematic_scorer_lr must be positive")
        if self.kinematic_scorer_batch_size < 1:
            raise ValueError("kinematic_scorer_batch_size must be ≥ 1")
        if self.coordination_ceiling_g_max < 0:
            raise ValueError("coordination_ceiling_g_max must be non-negative")
        if self.k_of_n_threshold <= self.coordination_ceiling_g_max:
            raise ValueError(
                f"k_of_n_threshold ({self.k_of_n_threshold}) must exceed "
                f"coordination_ceiling_g_max ({self.coordination_ceiling_g_max}) "
                "for the Proposition-1 fabrication guarantee (P=1 rejection) "
                "to hold; see docs/threat_model.md §5."
            )


# =============================================================================
# Section 7 — Simulation parameters
# =============================================================================

class ScenarioName(str, Enum):
    """Scenario identifiers; correspond to subdirectories of `scenarios/`."""

    URBAN_SIGNALIZED = "urban_signalized"
    SUBURBAN_ARTERIAL = "suburban_arterial"
    SCHOOL_ZONE = "school_zone"
    UNSIGNALIZED_CROSSWALK = "unsignalized_crosswalk"


class VRUType(str, Enum):
    """Vulnerable road-user categories tracked separately for equity analysis.

    Our taxonomy is intentionally finer-grained than the ETSI TS 103 324
    §7.1.8.7 / TS 102 894-2 vocabulary on the wire (which distinguishes
    pedestrian, cyclist, motorcyclist, animal, and "other"). The finer
    granularity is enforced locally in simulation only; a deployed CPM
    today encodes child- and adult-pedestrian identically. Per-kind equity
    analysis requires the distinctions; the gap between our taxonomy and the
    standard's is itself a motivation for a future standards extension.
    See docs/threat_model.md §6 for the rationale.
    """

    ADULT_PEDESTRIAN = "adult_pedestrian"
    CHILD_PEDESTRIAN = "child_pedestrian"
    CYCLIST = "cyclist"
    WHEELCHAIR_USER = "wheelchair_user"
    E_SCOOTER_RIDER = "e_scooter_rider"


@dataclass(frozen=True)
class SimulationConfig:
    """Parameters for the SUMO-based co-simulation.

    Attributes
    ----------
    scenarios : tuple[ScenarioName, ...]
        Scenarios to evaluate. Each must have a corresponding subdirectory
        under SCENARIOS_DIR with a SUMO `.sumocfg` file.
    duration_s : float
        Simulated duration per scenario (real-world seconds).
    timestep_s : float
        Simulation timestep. Must divide cpm_broadcast_period_s evenly.
    warmup_s : float
        Initial simulation seconds discarded from analysis to allow traffic
        to reach a stationary regime.
    vehicle_density_grid : tuple[int, ...]
        Vehicle counts per scenario, swept for sensitivity analysis.
    vru_density_grid : tuple[int, ...]
        VRU counts per scenario, swept for equity analysis.
    vru_type_mix : tuple[tuple[VRUType, float], ...]
        VRU population mix as (type, proportion) pairs. Proportions must sum
        to 1.0. Defaults derive from FHWA Pedestrian and Bicycle Safety
        statistics (adult vs child split ≈ 5.5 : 1) and EU SafetyNet
        vulnerable-road-user breakdowns (cyclist share ≈ 20%); wheelchair and
        e-scooter shares are deliberately set to represent emerging
        micromobility, not historical accident shares.
    cpm_broadcast_period_s : float
        Period at which authenticated vehicles broadcast cooperative
        perception messages. Default 100 ms = lower bound of T_GenCpm range
        [0.1, 1.0] s permitted by ETSI TS 103 324 §6.1.1 / Annex F. This is
        the most defence-favourable end of the range; we ablate cadence in
        evaluation.
    cam_broadcast_period_s : float
        Period for cooperative awareness messages.
    communication_range_m : float
        Effective V2X communication range; messages outside this range are
        dropped.
    seed_runs_per_config : int
        Number of independent simulation runs per (scenario,
        attacker_fraction) cell, for confidence intervals.
    use_carla_rendering : bool
        Whether to render selected scenarios in CARLA for qualitative video
        figures. Independent of quantitative results.
    voi_modeling_enabled : bool
        Whether to model ETSI TS 103 324 §6.1.3.2 / Annex E Value-of-
        Information-based object inclusion. Default False because VoI is not
        the contribution of this paper; the simplification is acknowledged
        in `docs/threat_model.md` §7 and in the paper's Limitations section
        as biasing reported B-CV detectability optimistically.
    """

    scenarios: tuple[ScenarioName, ...] = (
        ScenarioName.URBAN_SIGNALIZED,
        ScenarioName.SUBURBAN_ARTERIAL,
        ScenarioName.SCHOOL_ZONE,
        ScenarioName.UNSIGNALIZED_CROSSWALK,
    )
    duration_s: float = 600.0
    timestep_s: float = 0.05
    warmup_s: float = 30.0
    vehicle_density_grid: tuple[int, ...] = (50, 100, 150, 200)
    vru_density_grid: tuple[int, ...] = (10, 25, 50, 100)
    vru_type_mix: tuple[tuple[VRUType, float], ...] = (
        (VRUType.ADULT_PEDESTRIAN, 0.55),
        (VRUType.CHILD_PEDESTRIAN, 0.10),
        (VRUType.CYCLIST, 0.20),
        (VRUType.WHEELCHAIR_USER, 0.05),
        (VRUType.E_SCOOTER_RIDER, 0.10),
    )
    cpm_broadcast_period_s: float = 0.10
    cam_broadcast_period_s: float = 0.10
    communication_range_m: float = 250.0
    seed_runs_per_config: int = 5
    use_carla_rendering: bool = False
    voi_modeling_enabled: bool = False

    def __post_init__(self) -> None:
        if self.duration_s <= self.warmup_s:
            raise ValueError("duration_s must exceed warmup_s")
        if self.timestep_s <= 0:
            raise ValueError("timestep_s must be positive")
        # Both broadcast cadences must be integer multiples of the timestep,
        # otherwise the simulator cannot place broadcasts on simulation ticks.
        for cadence_name, cadence in (
            ("cpm_broadcast_period_s", self.cpm_broadcast_period_s),
            ("cam_broadcast_period_s", self.cam_broadcast_period_s),
        ):
            ratio = cadence / self.timestep_s
            if abs(ratio - round(ratio)) > 1e-6:
                raise ValueError(
                    f"{cadence_name} ({cadence}) must be an integer multiple "
                    f"of timestep_s ({self.timestep_s})"
                )
        if not self.scenarios:
            raise ValueError("scenarios must be non-empty")
        if not self.vehicle_density_grid:
            raise ValueError("vehicle_density_grid must be non-empty")
        if not self.vru_density_grid:
            raise ValueError("vru_density_grid must be non-empty")
        mix_sum = sum(p for _, p in self.vru_type_mix)
        if abs(mix_sum - 1.0) > 1e-6:
            raise ValueError(f"vru_type_mix proportions sum to {mix_sum}, expected 1.0")
        for _, p in self.vru_type_mix:
            if not 0.0 <= p <= 1.0:
                raise ValueError("vru_type_mix proportions must lie in [0, 1]")
        if self.communication_range_m <= 0:
            raise ValueError("communication_range_m must be positive")
        if self.seed_runs_per_config < 1:
            raise ValueError("seed_runs_per_config must be ≥ 1")
        # T_GenCpm range check per ETSI TS 103 324 §6.1.1 / Annex F.
        if not 0.1 <= self.cpm_broadcast_period_s <= 1.0:
            raise ValueError(
                f"cpm_broadcast_period_s={self.cpm_broadcast_period_s} outside "
                "ETSI TS 103 324 T_GenCpm range [0.1, 1.0] s"
            )


# =============================================================================
# Section 8 — Baseline (comparator) configuration
# =============================================================================
# Three published baselines are required for the main results table:
#   (1) BaselineTrustAfterAuth — naive defence that accepts any
#       cryptographically valid CPM.
#   (2) CADBaseline — Zhang et al. USENIX'24 cross-vehicle occupancy-map
#       consistency check, adapted to the CPM object-list layer.
#   (3) RobosacBaseline — Li et al. ICCV'23 RANSAC-style sampling consensus.

@dataclass(frozen=True)
class ZhangAttackerConfig:
    """Configuration for the ZhangFabricationAttacker baseline adversary.

    Wraps Zhang et al. USENIX'24's published attack as a comparator adversary,
    so the paper's claim is "evaluated against a published peer-reviewed
    attack" rather than only against our own B-CV adversary. See
    `threat_model.py::ZhangFabricationAttacker` for the implementation.

    Attributes
    ----------
    enabled : bool
        Whether to instantiate the ZhangFabricationAttacker baseline in
        evaluation runs.
    success_rate_target : float
        Per-frame attack success rate to calibrate the wrapper towards,
        matching Zhang et al. USENIX'24 §6.3.1 / Table 3 (RC-Early-Spoof =
        86.0%, Adv-Int-Remove = 99.3%; we adopt 0.86 as a conservative
        default applicable across both fusion stages).
    attack_goals : tuple[str, ...]
        Which Zhang attack goals to instantiate. "spoof" corresponds to our
        VRU_FABRICATION; "remove" corresponds to our VRU_ERASURE.
    target_distance_max_m : float
        Maximum victim-to-target distance (m) at which the attack is
        attempted, matching Zhang et al. §6.1 (≤ 30 m for real-world
        impact).
    """

    enabled: bool = True
    success_rate_target: float = 0.86
    attack_goals: tuple[str, ...] = ("spoof", "remove")
    target_distance_max_m: float = 30.0

    def __post_init__(self) -> None:
        if not 0.0 < self.success_rate_target <= 1.0:
            raise ValueError("success_rate_target must be in (0, 1]")
        if not self.attack_goals:
            raise ValueError("attack_goals must be non-empty")
        for g in self.attack_goals:
            if g not in {"spoof", "remove"}:
                raise ValueError(f"attack_goal {g!r} not in {{'spoof','remove'}}")
        if self.target_distance_max_m <= 0:
            raise ValueError("target_distance_max_m must be positive")


@dataclass(frozen=True)
class CADBaselineConfig:
    """Configuration for the CADBaseline defence (Zhang et al. USENIX'24).

    Object-list-level approximation of the cross-vehicle occupancy-map
    consistency check described in Zhang et al. §5. The full CAD operates on
    raw-LiDAR-derived polygon occupancy maps; we approximate via pairwise
    consistency among CPM perceived-object reports. See
    `perception_fusion.py::CADBaseline` for the implementation.

    Attributes
    ----------
    enabled : bool
        Whether to include CADBaseline in the main results table.
    sigma_occ_m2 : float
        Conflict-area threshold for the occupancy consistency check (m²),
        loosely calibrated to Zhang et al. §6.4.1 ROC tuning.
    sigma_spoof_m2 : float
        Conflict-area threshold for spoof detection.
    sigma_remove_m2 : float
        Conflict-area threshold for removal detection.
    trust_local : bool
        Whether to treat the ego vehicle's local occupancy map as trusted
        unless ego-sensor compromise is independently detected (Zhang et al.
        §5.4).
    """

    enabled: bool = True
    sigma_occ_m2: float = 0.5
    sigma_spoof_m2: float = 0.5
    sigma_remove_m2: float = 0.5
    trust_local: bool = True

    def __post_init__(self) -> None:
        for name in ("sigma_occ_m2", "sigma_spoof_m2", "sigma_remove_m2"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")


@dataclass(frozen=True)
class RobosacBaselineConfig:
    """Configuration for the RobosacBaseline defence (Li et al. ICCV'23).

    Application-layer analog of the ROBOSAC RANSAC-style sampling consensus.
    The original operates on intermediate feature maps in shared-network
    cooperative perception; we adapt to CPM object lists by sampling subsets
    of authenticated observers and requiring consensus on each VRU detection.
    See `perception_fusion.py::RobosacBaseline` for the implementation.

    Attributes
    ----------
    enabled : bool
        Whether to include RobosacBaseline in the main results table.
    target_consensus_p : float
        Desired success probability p that at least one sampled trial is
        attacker-free, per Li et al. Eq. (1).
    iou_threshold_epsilon : float
        IoU agreement threshold for the consensus check, matching Li et al.
        §3 default ε = 0.30.
    use_a2cp : bool
        Whether to enable the Aggressive-to-Conservative Probing (A2CP)
        adaptive α-estimation procedure (Li et al. §3.3). Default False: we
        treat α as a swept parameter, not an estimated one, in the main
        sweep. Cited in our paper's future-work paragraph.
    """

    enabled: bool = True
    target_consensus_p: float = 0.99
    iou_threshold_epsilon: float = 0.30
    use_a2cp: bool = False

    def __post_init__(self) -> None:
        if not 0.0 < self.target_consensus_p < 1.0:
            raise ValueError("target_consensus_p must be in (0, 1)")
        if not 0.0 < self.iou_threshold_epsilon <= 1.0:
            raise ValueError("iou_threshold_epsilon must be in (0, 1]")


@dataclass(frozen=True)
class BaselineConfig:
    """Aggregate configuration for all comparison baselines."""

    trust_after_auth_enabled: bool = True
    zhang_attacker: ZhangAttackerConfig = field(default_factory=ZhangAttackerConfig)
    cad: CADBaselineConfig = field(default_factory=CADBaselineConfig)
    robosac: RobosacBaselineConfig = field(default_factory=RobosacBaselineConfig)


# =============================================================================
# Section 9 — Evaluation parameters
# =============================================================================

@dataclass(frozen=True)
class EvaluationConfig:
    """Parameters governing metrics, statistics, and figure generation.

    Attributes
    ----------
    ttc_near_miss_threshold_s : float
        Time-to-collision below which an interaction is logged as a near-miss.
        1.5 s is the standard threshold in transportation-safety literature
        (Hayward 1972, "Near-miss determination through use of a scale of
        danger"; widely used in ITS evaluations).
    ttc_safe_lower_bound_s : float
        Initial-TTC threshold above which an encounter is considered safe
        in the displacement success criterion. The displacement attack
        counts as successful when TTC moves from > ttc_safe_lower_bound_s
        (pre-attack) to < ttc_near_miss_threshold_s (post-attack). Default
        3.0 s.
    ttc_collision_threshold_s : float
        TTC below which an interaction is logged as an actual collision in
        the simulation (since the simulator may not allow physical
        intersection).
    pet_threshold_s : float
        Post-encroachment-time threshold for crossing-conflict detection
        (Allen, Shin, Cooper 1978).
    bootstrap_iterations : int
        Number of bootstrap resamples for confidence-interval estimation.
        10 000 gives stable 95% CIs; reduce to 1 000 for fast iteration only.
    confidence_level : float
        Confidence level for reported intervals (0.95 = 95% CI).
    significance_level : float
        Family-wise alpha for hypothesis tests (Holm–Bonferroni adjusted).
    bootstrap_method : str
        Bootstrap variant. "percentile" is the default; "bca"
        (bias-corrected and accelerated) is more accurate but slower.
    figure_dpi : int
        DPI for raster figure exports; T-ITS production accepts ≥ 300.
        Vector exports (PDF) are independent of this value.
    figure_format : str
        Vector format for figures; "pdf" is preferred for IEEE journals.
    table_float_format : str
        printf-style format string for numerical entries in LaTeX tables.
    stealth_metric_enabled : bool
        Report ∆AP on non-target regions as a stealth proxy, matching
        Zhang et al. USENIX'24 §6.3.1 / Figure 7. Defined as
        stealth = 1 − |∆AP_non_target|; targets < 5% ∆AP on non-target
        consistent with their notion of targeted-attack precision.
    per_vru_kind_metrics_enabled : bool
        Report TPR, FPR, and near-miss rate disaggregated by VRU kind, in
        addition to the aggregate. This is the equity story.
    gini_equity_threshold : float
        Maximum acceptable Gini coefficient across VRU-kind TPRs; values
        above this trigger an equity-warning flag in the LaTeX results
        table. Default 0.10 corresponds to "near-uniform protection".
    """

    ttc_near_miss_threshold_s: float = 1.5
    ttc_safe_lower_bound_s: float = 3.0
    ttc_collision_threshold_s: float = 0.0
    pet_threshold_s: float = 1.0
    bootstrap_iterations: int = 10_000
    confidence_level: float = 0.95
    significance_level: float = 0.05
    bootstrap_method: str = "percentile"
    figure_dpi: int = 300
    figure_format: str = "pdf"
    table_float_format: str = "%.3f"
    stealth_metric_enabled: bool = True
    per_vru_kind_metrics_enabled: bool = True
    gini_equity_threshold: float = 0.10

    def __post_init__(self) -> None:
        if self.ttc_near_miss_threshold_s <= self.ttc_collision_threshold_s:
            raise ValueError(
                "ttc_near_miss_threshold_s must exceed "
                "ttc_collision_threshold_s"
            )
        if self.ttc_safe_lower_bound_s <= self.ttc_near_miss_threshold_s:
            raise ValueError(
                f"ttc_safe_lower_bound_s ({self.ttc_safe_lower_bound_s}) "
                f"must exceed ttc_near_miss_threshold_s "
                f"({self.ttc_near_miss_threshold_s})"
            )
        if self.pet_threshold_s <= 0:
            raise ValueError("pet_threshold_s must be positive")
        if self.bootstrap_iterations < 100:
            raise ValueError("bootstrap_iterations must be ≥ 100")
        if not 0.0 < self.confidence_level < 1.0:
            raise ValueError("confidence_level must be in (0, 1)")
        if not 0.0 < self.significance_level < 1.0:
            raise ValueError("significance_level must be in (0, 1)")
        if self.bootstrap_method not in {"percentile", "bca"}:
            raise ValueError("bootstrap_method must be 'percentile' or 'bca'")
        if self.figure_dpi < 100:
            raise ValueError("figure_dpi must be ≥ 100")
        if self.figure_format not in {"pdf", "png", "svg", "eps"}:
            raise ValueError("figure_format not in {'pdf','png','svg','eps'}")
        if not 0.0 <= self.gini_equity_threshold <= 1.0:
            raise ValueError("gini_equity_threshold must be in [0, 1]")


# =============================================================================
# Section 10 — Logging configuration
# =============================================================================

@dataclass(frozen=True)
class LoggingConfig:
    """Logging configuration for all components.

    Attributes
    ----------
    level : str
        Standard logging level name. "INFO" by default.
    format : str
        Format string. Includes ISO-8601 timestamp, level, logger name,
        message — sufficient for downstream log analysis.
    log_to_file : bool
        Whether to additionally log to RESULTS_LOGS_DIR/run_<timestamp>.log.
    log_to_tensorboard : bool
        Whether to write training curves to TensorBoard.
    """

    level: str = "INFO"
    format: str = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    log_to_file: bool = True
    log_to_tensorboard: bool = True

    def __post_init__(self) -> None:
        valid_levels = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        if self.level not in valid_levels:
            raise ValueError(f"level must be in {valid_levels}")


def configure_logging(cfg: LoggingConfig, run_dir: Path | None = None) -> None:
    """Apply the LoggingConfig to the root logger.

    Idempotent: clears any pre-existing handlers before installing new ones,
    so calling twice does not produce duplicate output.

    Parameters
    ----------
    cfg : LoggingConfig
        The logging configuration.
    run_dir : Path | None
        Directory to write the log file into when ``cfg.log_to_file`` is True.
        Required if file logging is enabled; ignored otherwise.
    """
    root = logging.getLogger()
    for h in list(root.handlers):
        root.removeHandler(h)
    root.setLevel(getattr(logging, cfg.level))
    formatter = logging.Formatter(cfg.format, datefmt="%Y-%m-%dT%H:%M:%S%z")
    sh = logging.StreamHandler(sys.stderr)
    sh.setFormatter(formatter)
    root.addHandler(sh)
    if cfg.log_to_file:
        if run_dir is None:
            raise ValueError("log_to_file=True requires run_dir to be set")
        run_dir.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(run_dir / "run.log", encoding="utf-8")
        fh.setFormatter(formatter)
        root.addHandler(fh)


# =============================================================================
# Section 11 — Top-level project configuration
# =============================================================================

@dataclass(frozen=True)
class ProjectConfig:
    """Top-level configuration aggregating all subsections.

    The orchestrator constructs exactly one ProjectConfig per run and passes
    it (or its sub-configs) into every component. Mutating a config mid-run
    is impossible (frozen dataclasses); this prevents an entire class of
    reproducibility bugs.

    Cross-section invariants are enforced in `__post_init__`: parameters in
    one sub-config that constrain another sub-config are checked at
    aggregation time, so that the failure surfaces at construction rather
    than 1000 simulation steps later.
    """

    project_name: str = "authenticated-yet-erased"
    project_version: str = "0.1.0"
    config_schema_version: str = __module_version__
    root_seed: int = ROOT_SEED
    hardware: HardwareConfig = field(default_factory=HardwareConfig)
    crypto: CryptoConfig = field(default_factory=CryptoConfig)
    threat: ThreatModelConfig = field(default_factory=ThreatModelConfig)
    fusion: FusionConfig = field(default_factory=FusionConfig)
    simulation: SimulationConfig = field(default_factory=SimulationConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    baselines: BaselineConfig = field(default_factory=BaselineConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)

    def __post_init__(self) -> None:
        # Cross-section invariant 1: defence kinematic envelopes must
        # bracket the attacker's plausibility envelopes, otherwise the
        # defence cannot in principle accept legitimate detections.
        if (
            self.fusion.kinematic_max_accel_pedestrian_m_s2
            < self.threat.plausibility_pedestrian_max_accel_m_s2
        ):
            raise ValueError(
                "FusionConfig.kinematic_max_accel_pedestrian_m_s2 "
                f"({self.fusion.kinematic_max_accel_pedestrian_m_s2}) must "
                "≥ ThreatModelConfig.plausibility_pedestrian_max_accel_m_s2 "
                f"({self.threat.plausibility_pedestrian_max_accel_m_s2}); "
                "otherwise the defence rejects legitimate pedestrians."
            )
        if (
            self.fusion.kinematic_max_accel_cyclist_m_s2
            < self.threat.plausibility_cyclist_max_accel_m_s2
        ):
            raise ValueError(
                "FusionConfig.kinematic_max_accel_cyclist_m_s2 must ≥ "
                "ThreatModelConfig.plausibility_cyclist_max_accel_m_s2; "
                "otherwise the defence rejects legitimate cyclists."
            )
        # Cross-section invariant 2: defence reputation half-life must be at
        # least the urban pseudonym lifetime, so reputation persists across
        # at least one pseudonym tenure (otherwise reputation tracking is
        # moot).
        if (
            self.fusion.reputation_decay_half_life_s
            < self.crypto.pseudonym_lifetime_urban_s
        ):
            raise ValueError(
                f"FusionConfig.reputation_decay_half_life_s "
                f"({self.fusion.reputation_decay_half_life_s}) must "
                f"≥ CryptoConfig.pseudonym_lifetime_urban_s "
                f"({self.crypto.pseudonym_lifetime_urban_s}); otherwise "
                "reputation evidence decays faster than pseudonyms refresh."
            )
        # Cross-section soft check: coordinated-attacker groups in the
        # threat sweep that exceed the defence's coordination ceiling are
        # permitted (it is legitimate to sweep beyond the design point to
        # show where the defence breaks), but warn so the manifest records
        # the partial coverage.
        max_group = max(self.threat.coordinated_attacker_groups)
        if max_group > self.fusion.coordination_ceiling_g_max:
            logging.getLogger(__name__).warning(
                "Threat sweep includes coordinated group g=%d, exceeding "
                "FusionConfig.coordination_ceiling_g_max=%d. Proposition-1 "
                "P=1 fabrication guarantee covers only g ≤ %d; results for "
                "larger g characterise empirical degradation.",
                max_group,
                self.fusion.coordination_ceiling_g_max,
                self.fusion.coordination_ceiling_g_max,
            )
        # Cross-section invariant 4: per-frame attack budget must not exceed
        # the CPM cadence, since an attack that takes longer than the
        # cadence cannot be inserted into the broadcast stream.
        if (
            self.threat.max_attack_compute_ms / 1000.0
            > self.simulation.cpm_broadcast_period_s + 1e-9
        ):
            raise ValueError(
                f"ThreatModelConfig.max_attack_compute_ms "
                f"({self.threat.max_attack_compute_ms}) exceeds the CPM "
                f"broadcast period "
                f"({self.simulation.cpm_broadcast_period_s * 1000} ms); a "
                "longer attack cannot be inserted into the broadcast stream."
            )


# =============================================================================
# Section 12 — Run-metadata manifest
# =============================================================================
# Every experiment writes a manifest.json with: full configuration snapshot,
# git commit hash and dirty status, dataset checksums, hardware identifiers,
# library versions, timestamps. This is the artifact that lets a reviewer (or
# a future self) reproduce a result bit-for-bit.

_GIT_TIMEOUT_S = 5.0


def _git_revision() -> dict[str, str | bool]:
    """Best-effort git provenance; returns sentinel values if git unavailable.

    All subprocess calls have a finite timeout so this never hangs in CI or
    on filesystems without git history.
    """
    def _git(args: list[str]) -> str:
        return subprocess.check_output(
            ["git", *args],
            cwd=PROJECT_ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=_GIT_TIMEOUT_S,
        ).strip()

    try:
        commit = _git(["rev-parse", "HEAD"])
        dirty = bool(_git(["status", "--porcelain"]))
        try:
            branch = _git(["rev-parse", "--abbrev-ref", "HEAD"])
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            branch = "unknown"
        return {"commit": commit, "branch": branch, "dirty": dirty}
    except (
        subprocess.CalledProcessError,
        subprocess.TimeoutExpired,
        FileNotFoundError,
        OSError,
    ):
        return {"commit": "unavailable", "branch": "unavailable", "dirty": False}


def _gpu_info() -> list[dict[str, Any]]:
    """Return per-GPU info via PyTorch, or an empty list if CUDA unavailable."""
    if torch is None or not torch.cuda.is_available():
        return []
    info: list[dict[str, Any]] = []
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        info.append({
            "index": i,
            "name": props.name,
            "total_memory_bytes": props.total_memory,
            "capability": f"{props.major}.{props.minor}",
        })
    return info


def _library_versions() -> dict[str, str]:
    """Capture versions of key libraries in the active environment.

    SUMO's Python bindings are exposed via `sumolib` and `traci` (the
    `sumo` import does not exist as a Python module); we check both so the
    manifest accurately reflects which SUMO API surfaces are usable.
    """
    versions: dict[str, str] = {"python": sys.version.replace("\n", " ")}
    for mod_name in (
        "numpy",
        "torch",
        "scipy",
        "matplotlib",
        "pandas",
        "cryptography",
        "sumolib",
        "traci",
    ):
        try:
            mod = __import__(mod_name)
            versions[mod_name] = getattr(mod, "__version__", "unknown")
        except ImportError:
            versions[mod_name] = "not_installed"
    return versions


def _hash_file(path: Path, *, chunk_size: int = 1 << 20) -> str:
    """SHA-256 of a file, computed in streaming fashion for large datasets."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _dataset_checksums(roots: Sequence[Path]) -> dict[str, str]:
    """Compute SHA-256 of every regular file under each root.

    Returns a mapping from POSIX-style relative path → hex digest. Symlinks
    are not followed; non-existent roots are skipped (with a warning).
    """
    checksums: dict[str, str] = {}
    for root in roots:
        if not root.exists():
            logging.getLogger(__name__).warning(
                "dataset root %s does not exist; skipping checksum", root
            )
            continue
        for path in sorted(p for p in root.rglob("*") if p.is_file()):
            rel = path.relative_to(root)
            checksums[f"{root.name}/{rel.as_posix()}"] = _hash_file(path)
    return checksums


def _config_to_dict(cfg: Any) -> Any:
    """Recursively convert dataclasses (and Enums) to JSON-serialisable dicts."""
    if hasattr(cfg, "__dataclass_fields__"):
        return {f.name: _config_to_dict(getattr(cfg, f.name))
                for f in fields(cfg)}
    if isinstance(cfg, Enum):
        return cfg.value
    if isinstance(cfg, Path):
        return str(cfg)
    if isinstance(cfg, (list, tuple)):
        return [_config_to_dict(x) for x in cfg]
    if isinstance(cfg, dict):
        return {k: _config_to_dict(v) for k, v in cfg.items()}
    return cfg


def export_run_metadata(
    cfg: ProjectConfig,
    run_dir: Path,
    *,
    dataset_roots: Sequence[Path] | None = None,
    extra: Mapping[str, Any] | None = None,
) -> Path:
    """Snapshot the run environment to ``run_dir/manifest.json``.

    Parameters
    ----------
    cfg : ProjectConfig
        The fully constructed project configuration.
    run_dir : Path
        Directory where the manifest will be written. Created if missing.
    dataset_roots : Sequence[Path] | None
        Roots over which dataset SHA-256 checksums are computed. Skipped if
        None or empty.
    extra : Mapping[str, Any] | None
        Additional fields merged into the manifest under the "extra" key
        (namespaced to avoid collisions with the standard manifest schema).

    Returns
    -------
    Path
        Absolute path to the written manifest file.
    """
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "project_name": cfg.project_name,
        "project_version": cfg.project_version,
        "config_schema_version": cfg.config_schema_version,
        "timestamp_utc": datetime.now(tz=timezone.utc).isoformat(),
        "host": {
            "platform": platform.platform(),
            "python": sys.version.replace("\n", " "),
            "cpu_count": os.cpu_count(),
        },
        "git": _git_revision(),
        "gpus": _gpu_info(),
        "libraries": _library_versions(),
        "config": _config_to_dict(cfg),
        "root_seed": cfg.root_seed,
    }
    if dataset_roots:
        manifest["dataset_checksums"] = _dataset_checksums(dataset_roots)
    if extra:
        manifest["extra"] = _config_to_dict(dict(extra))
    out_path = run_dir / "manifest.json"
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, sort_keys=True, default=str)
    return out_path


# =============================================================================
# Section 13 — Self-test
# =============================================================================
# Running `python -m src.config` (or `python config.py`) executes a battery of
# invariant checks. CI runs this on every commit. A green run here means every
# config is constructible, every validator passes, every cross-section
# invariant is enforced, the manifest writer produces a parseable JSON file,
# and seed derivation is deterministic.

def _self_test() -> int:  # noqa: PLR0915 — long but linear and explicit
    """Return 0 on success, non-zero on failure."""
    log = logging.getLogger("config.self_test")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    failures = 0

    def _check(label: str, ok: bool) -> None:
        nonlocal failures
        if ok:
            log.info("[OK]   %s", label)
        else:
            log.error("[FAIL] %s", label)
            failures += 1

    # 1. Default ProjectConfig is constructible.
    try:
        cfg = ProjectConfig()
        _check("ProjectConfig constructed with defaults", True)
    except Exception as e:  # noqa: BLE001
        log.error("[FAIL] ProjectConfig construction: %s", e)
        return 1  # cannot continue

    # 2. Every sub-config is frozen (FrozenInstanceError on assignment).
    for name in (
        "hardware", "crypto", "threat", "fusion", "simulation",
        "evaluation", "baselines", "logging",
    ):
        sub = getattr(cfg, name)
        try:
            sub.__setattr__("__sentinel", 1)  # type: ignore[attr-defined]
            _check(f"{name} is frozen", False)
        except FrozenInstanceError:
            _check(f"{name} is frozen", True)
        except AttributeError:
            # Some Python versions raise AttributeError directly from the
            # frozen-dataclass __setattr__; either error means the field
            # could not be mutated, which is the property we wanted.
            _check(f"{name} is frozen", True)

    # 3. Invariants reject obviously bad values.
    bad_specs: list[tuple[str, Any]] = [
        ("HardwareConfig.negative_gpus",
            lambda: HardwareConfig(num_gpus=-1)),
        ("HardwareConfig.cpu_devices_mismatch",
            lambda: HardwareConfig(num_gpus=2, cuda_visible_devices="0,1,2,3")),
        ("HardwareConfig.zero_gpus_with_devices",
            lambda: HardwareConfig(num_gpus=0, cuda_visible_devices="0,1,2,3")),
        ("HardwareConfig.malformed_devices",
            lambda: HardwareConfig(num_gpus=1, cuda_visible_devices="abc")),
        ("CryptoConfig.zero_refresh",
            lambda: CryptoConfig(pseudonym_force_refresh_messages=0)),
        ("CryptoConfig.lifetime_order",
            lambda: CryptoConfig(
                pseudonym_lifetime_high_risk_s=1000.0,
                pseudonym_lifetime_urban_s=500.0,
                pseudonym_lifetime_highway_s=2000.0,
            )),
        ("ThreatModelConfig.fraction_oob",
            lambda: ThreatModelConfig(attacker_fraction_grid=(1.0,))),
        ("ThreatModelConfig.tau_mismatch",
            lambda: ThreatModelConfig(
                max_attack_compute_ms=50.0, capability_tau_ms=100.0
            )),
        ("FusionConfig.thresholds_inverted",
            lambda: FusionConfig(reject_threshold=0.9, accept_threshold=0.5)),
        ("FusionConfig.k_gt_n",
            lambda: FusionConfig(k_of_n_threshold=10, n_observers_window=5)),
        ("FusionConfig.weights_all_zero",
            lambda: FusionConfig(
                decision_weight_kinematic=0.0,
                decision_weight_corroboration=0.0,
                decision_weight_reputation=0.0,
            )),
        ("FusionConfig.k_le_gmax",
            lambda: FusionConfig(
                k_of_n_threshold=2, coordination_ceiling_g_max=2
            )),
        ("FusionConfig.gap_too_small",
            lambda: FusionConfig(
                accept_threshold=0.55, reject_threshold=0.50,
                decision_gap_min=0.10,
            )),
        ("SimulationConfig.short_run",
            lambda: SimulationConfig(duration_s=10.0, warmup_s=20.0)),
        ("SimulationConfig.bad_cadence",
            lambda: SimulationConfig(
                timestep_s=0.07, cpm_broadcast_period_s=0.10
            )),
        ("SimulationConfig.tgencpm_oob",
            lambda: SimulationConfig(
                timestep_s=0.05, cpm_broadcast_period_s=2.0,
                cam_broadcast_period_s=0.10,
            )),
        ("EvalConfig.ttc_order",
            lambda: EvaluationConfig(
                ttc_near_miss_threshold_s=0.5, ttc_collision_threshold_s=1.0
            )),
        ("EvalConfig.ttc_safe_order",
            lambda: EvaluationConfig(ttc_safe_lower_bound_s=1.0)),
        ("ZhangAttackerConfig.bad_success",
            lambda: ZhangAttackerConfig(success_rate_target=0.0)),
        ("CADBaselineConfig.bad_sigma",
            lambda: CADBaselineConfig(sigma_occ_m2=0.0)),
        ("RobosacBaselineConfig.bad_p",
            lambda: RobosacBaselineConfig(target_consensus_p=1.5)),
    ]
    for label, factory in bad_specs:
        try:
            factory()
            _check(f"{label} rejected", False)
        except (ValueError, TypeError):
            _check(f"{label} rejected", True)

    # 4. Cross-section invariants in ProjectConfig.
    bad_cross: list[tuple[str, Any]] = [
        ("cross.fusion_below_threat_pedestrian",
            lambda: ProjectConfig(
                fusion=FusionConfig(kinematic_max_accel_pedestrian_m_s2=1.0),
            )),
        ("cross.reputation_below_pseudonym",
            lambda: ProjectConfig(
                fusion=FusionConfig(reputation_decay_half_life_s=60.0),
                crypto=CryptoConfig(pseudonym_lifetime_urban_s=600.0),
            )),
        ("cross.attack_compute_exceeds_cpm",
            lambda: ProjectConfig(
                threat=ThreatModelConfig(
                    max_attack_compute_ms=500.0, capability_tau_ms=500.0
                ),
                simulation=SimulationConfig(
                    timestep_s=0.05, cpm_broadcast_period_s=0.10
                ),
            )),
    ]
    for label, factory in bad_cross:
        try:
            factory()
            _check(f"{label} rejected", False)
        except ValueError:
            _check(f"{label} rejected", True)

    # 5. Seed derivation is deterministic, component-independent, in range.
    s1 = derive_seed("module.alpha", 0)
    s2 = derive_seed("module.alpha", 0)
    s3 = derive_seed("module.alpha", 1)
    s4 = derive_seed("module.beta", 0)
    _check("derive_seed deterministic", s1 == s2)
    _check("derive_seed produces independent seeds", len({s1, s3, s4}) == 3)
    _check(
        "derive_seed in 64-bit range",
        all(0 <= s <= SEED_MASK_64 for s in (s1, s3, s4)),
    )
    try:
        derive_seed("", 0)
        _check("derive_seed empty component rejected", False)
    except ValueError:
        _check("derive_seed empty component rejected", True)
    try:
        derive_seed("module.x", -1)
        _check("derive_seed negative run_index rejected", False)
    except ValueError:
        _check("derive_seed negative run_index rejected", True)

    # 6. seed_everything runs without error in the current environment.
    try:
        seed_everything(s1, deterministic_cudnn=False)
        _check("seed_everything ran without error", True)
    except Exception as e:  # noqa: BLE001
        log.error("[FAIL] seed_everything: %s", e)
        failures += 1

    # 7. Manifest export produces parseable JSON with expected keys.
    import tempfile  # local import: only used here
    with tempfile.TemporaryDirectory() as td:
        path = export_run_metadata(cfg, Path(td), extra={"unit_test": True})
        with path.open(encoding="utf-8") as fh:
            data = json.load(fh)
        required = {
            "project_name",
            "project_version",
            "config_schema_version",
            "timestamp_utc",
            "host",
            "git",
            "config",
            "root_seed",
        }
        missing = required - data.keys()
        _check(f"manifest contains all required keys (missing={missing})",
               not missing)
        _check(
            "manifest extra field preserved",
            data.get("extra", {}).get("unit_test") is True,
        )
        _check(
            "manifest config_schema_version pinned",
            data.get("config_schema_version") == __module_version__,
        )

    # 8. ensure_directories is idempotent.
    try:
        ensure_directories()
        ensure_directories()
        _check("ensure_directories idempotent", True)
    except Exception as e:  # noqa: BLE001
        log.error("[FAIL] ensure_directories: %s", e)
        failures += 1

    # 9. The Zhang-noise envelope matches the Adv-OPV2V values explicitly.
    threat = ThreatModelConfig()
    _check(
        "Zhang noise position matches Adv-OPV2V (0.2 m)",
        abs(threat.zhang_noise_position_m - 0.20) < 1e-9,
    )
    _check(
        "Zhang noise rotation matches Adv-OPV2V (0.2°)",
        abs(threat.zhang_noise_rotation_deg - 0.20) < 1e-9,
    )

    log.info("self-test summary: %d failure(s)", failures)
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(_self_test())

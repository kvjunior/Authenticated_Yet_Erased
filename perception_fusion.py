"""
perception_fusion.py — Cross-validated cooperative perception (the defence).

Purpose and positioning
-----------------------
This module is the paper's second primary contribution: a defence-in-depth
fusion module that decides whether to accept, reject, or defer each VRU
detection arriving from the V2X channel, given that authentication has
already succeeded but content cannot be cryptographically validated.

The defence is composed of three signals, each grounded in a property of
the physical world that an adversary at the application layer cannot
overcome:

1. **Kinematic plausibility.** A real VRU's trajectory must obey envelopes
   on acceleration, lateral G, heading rate, and speed. An adversary who
   forges or perturbs a detection within the *attacker's* envelope still
   leaves a residual that a defence with a slightly *larger* envelope can
   score (margin enforced by ``ProjectConfig.__post_init__``). The scorer
   combines a rule-based core (interpretable, deterministic) with an
   optional learned residual head trained on real trajectory data.

2. **Multi-observer corroboration.** A real VRU is visible to multiple
   independent vehicles whose sensors report mutually consistent
   detections. We require k of n authenticated observers (default 2 of 5
   over a sliding window) to agree, by IoU-style proximity, on the
   existence of each detection. This is the structural defence: it forces
   the adversary either to be the sole observer (limiting impact) or to
   coordinate with k−1 others (escalating cost). Per the Proposition-1
   structural guarantee (camera-ready threat_model.md §5), when
   ``k > coordination_ceiling_g_max`` fabrication is rejected with
   probability 1.

3. **Bayesian reputation.** Each pseudonym accumulates evidence (Beta
   prior, exponential decay) based on whether its reported detections
   were eventually corroborated. Repeat-offender pseudonyms score lower;
   first-broadcast pseudonyms get a neutral prior. Reputation alone is
   insufficient (the adversary can rotate pseudonyms aggressively) but
   in combination with (1) and (2) it raises the cost of sustained
   attacks.

The three signals are combined as a weighted geometric mean in [0, 1],
compared against accept/reject thresholds; scores in the middle band are
flagged "pending", indicating the AV planner should treat the detection
as low-confidence and request further observation. The accept/reject gap
is required to be ≥ ``decision_gap_min`` so the pending band is meaningful.

Public API
----------
The rest of the codebase uses only the following symbols:

    DetectionDecision         # ACCEPT | REJECT | PENDING
    DecisionRecord            # Per-detection decision + diagnostic scores
    Defence                   # Common protocol for all defences
    KinematicPlausibilityScorer
    MultiObserverCorroborator
    BayesianReputationTracker
    BaselineTrustAfterAuth    # Straw-man: accept any authenticated CPM
    CADBaseline               # Zhang et al. USENIX'24 CAD
    RobosacBaseline           # Li et al. ICCV'23 ROBOSAC
    CrossValidatedFusion      # The proposed defence
    proposition_1_bound       # Analytical P(Bin(n,α) ≥ k); for §5 validation
    train_kinematic_scorer    # Training entrypoint (torch-dependent, optional)

Anything not exported is implementation detail.

Threat-model integration
------------------------
The defence consumes :class:`simulation.BroadcastEvent` instances after
their cryptographic signatures have been verified (verification is
delegated to :class:`crypto_layer.Verifier`; the simulator records
verification results separately). The defence's job begins where
authentication ends.

Camera-ready spec mapping (docs/threat_model.md v1.0.0)
-------------------------------------------------------
- §5 Proposition 1 fabrication bound  →  :func:`proposition_1_bound`
- §5 Comparison vs CAD                →  :class:`CADBaseline`
- §5 Comparison vs ROBOSAC            →  :class:`RobosacBaseline`
- §6 g_max coordination ceiling       →  ``FusionConfig.coordination_ceiling_g_max``
- §6 Reputation-as-collusion-collapse →  :meth:`BayesianReputationTracker.link_colluders`
"""

from __future__ import annotations

import logging
import math
import random as _random
import sys
from collections import defaultdict, deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Iterable, Iterator, Mapping, Protocol, Sequence

# Project imports. The relative import is preferred (used when the package
# is loaded as ``src.perception_fusion``); the absolute fallback covers
# ``python src/perception_fusion.py`` direct execution on a CI runner.
try:
    from .config import (  # noqa: E402
        AttackClass,
        CADBaselineConfig,
        FusionConfig,
        ProjectConfig,
        RobosacBaselineConfig,
        SEED_MASK_32,
        ThreatModelConfig,
        derive_seed,
    )
    from .threat_model import (  # noqa: E402
        KinematicEnvelope,
        PerceivedVRU,
        PerceivedVRUList,
        Vec2,
        VRUKind,
    )
except ImportError:  # pragma: no cover — exercised only on direct execution
    import os as _os
    _here = _os.path.dirname(_os.path.abspath(__file__))
    _project_root = _os.path.dirname(_here)
    if _project_root not in sys.path:
        sys.path.insert(0, _project_root)
    from src.config import (  # type: ignore[no-redef]
        AttackClass,
        CADBaselineConfig,
        FusionConfig,
        ProjectConfig,
        RobosacBaselineConfig,
        SEED_MASK_32,
        ThreatModelConfig,
        derive_seed,
    )
    from src.threat_model import (  # type: ignore[no-redef]
        KinematicEnvelope,
        PerceivedVRU,
        PerceivedVRUList,
        Vec2,
        VRUKind,
    )


# Optional torch (for the learned residual head). Rule-based path is fully
# functional without it.
try:
    import torch
    import torch.nn as nn
    from torch.utils.data import Dataset, DataLoader
    _TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    Dataset = object  # type: ignore[assignment]
    DataLoader = None  # type: ignore[assignment]
    _TORCH_AVAILABLE = False


_LOG = logging.getLogger(__name__)


# Module version — bumped on any backwards-incompatible API change.
# Captured into the run manifest by config.export_run_metadata so a reviewer
# can verify they are reproducing the same defence interface.
__module_version__ = "1.0.0"


# =============================================================================
# Section 1 — Decision types
# =============================================================================

class DetectionDecision(str, Enum):
    """Final decision on a single VRU detection."""

    ACCEPT = "accept"
    REJECT = "reject"
    PENDING = "pending"


@dataclass(frozen=True)
class DecisionRecord:
    """Per-detection diagnostic record from the fusion module.

    The record captures every score and every gating choice so that
    evaluation, debugging, and ablation can all read the same artifact.
    Defence outputs are *append-only*: once recorded, decisions are
    immutable for the run.

    Camera-ready additions
    ----------------------
    - ``vru_kind`` — the VRU category, required for per-kind equity analysis
      per camera-ready EvaluationConfig.per_vru_kind_metrics_enabled.
    - ``n_corroborators`` — structured count of independent corroborating
      observers; the evaluator histograms this for the Proposition-1 plot.
    - ``defence_name`` — which defence produced this record (e.g.
      "cross_validated", "cad", "robosac", "trust_after_auth"). Required
      when results from multiple defences are pooled in one log.
    """

    sender_vehicle_id: str
    detection_object_id: int
    vru_kind: VRUKind
    sim_time_ns: int
    decision: DetectionDecision
    kinematic_score: float
    corroboration_score: float
    reputation_score: float
    combined_score: float
    n_corroborators: int = 0
    defence_name: str = ""
    rationale: str = ""


# =============================================================================
# Section 2 — Defence protocol
# =============================================================================

class Defence(Protocol):
    """Common interface every defence implementation conforms to.

    The orchestrator iterates over a list of defences (configured per the
    camera-ready :class:`BaselineConfig`) and calls each in turn. Codifying
    the interface as a Protocol means new defences can be added without
    touching the orchestrator.
    """

    name: str

    def decide(
        self,
        *,
        sender_vehicle_id: str,
        sender_pseudonym_id: bytes,
        vru: PerceivedVRU,
        sim_time_ns: int,
    ) -> DecisionRecord: ...

    def observe_for_corroboration(
        self,
        *,
        sender_vehicle_id: str,
        vru: PerceivedVRU,
        sim_time_ns: int,
    ) -> None: ...

    def reset(self) -> None: ...


# =============================================================================
# Section 3 — Proposition-1 analytical bound
# =============================================================================

def proposition_1_bound(
    *,
    alpha: float,
    n: int,
    k: int,
    g_max: int | None = None,
) -> float:
    """Analytical upper bound on the probability that fabrication is accepted.

    From camera-ready threat_model.md §5: with attacker fraction α, window
    size n, agreement threshold k, and (optionally) coordination ceiling
    g_max, the probability that a fabricated VRU is accepted is bounded
    above by

        P_fabrication_accepted ≤ P(X ≥ k)   where  X ∼ Binomial(n, α)

    When ``g_max`` is given and ``k > g_max``, the structural guarantee
    kicks in and the bound collapses to 0 (P=1 rejection): honest observers
    cannot corroborate a phantom at an unoccupied location, and colluders
    cannot reach the agreement threshold.

    Parameters
    ----------
    alpha
        Fleet attacker fraction in [0, 1).
    n
        Sliding window size (corroborators considered).
    k
        Agreement threshold.
    g_max
        Coordination ceiling. When ``k > g_max`` the bound is 0.

    Returns
    -------
    float
        Upper bound in [0, 1].

    Notes
    -----
    This is the bound used in the paper's §7 figure that overlays measured
    rejection rates on the analytical curve. Implemented as a free
    function so the evaluator can call it without instantiating any
    defence, and the self-test can verify the bound directly.
    """
    if not 0.0 <= alpha < 1.0:
        raise ValueError(f"alpha={alpha} must be in [0, 1)")
    if n < 1:
        raise ValueError("n must be ≥ 1")
    if k < 1:
        raise ValueError("k must be ≥ 1")
    if g_max is not None and k > g_max:
        return 0.0
    if k > n:
        # Agreement threshold exceeds window size; nothing can reach it.
        return 0.0
    # P(X ≥ k) = sum_{j=k..n} C(n,j) α^j (1-α)^(n-j)
    bound = 0.0
    for j in range(k, n + 1):
        bound += math.comb(n, j) * (alpha ** j) * ((1.0 - alpha) ** (n - j))
    # Clamp for numerical hygiene (sum of probabilities can drift to
    # slightly outside [0,1] from floating-point error).
    return max(0.0, min(1.0, bound))


# =============================================================================
# Section 4 — Kinematic plausibility scorer
# =============================================================================

@dataclass(frozen=True)
class KinematicEvidence:
    """Two-frame kinematic snapshot used by the plausibility scorer.

    The scorer needs at least two consecutive observations of a VRU to
    estimate acceleration; with one observation, only velocity-magnitude
    bounds can be checked. The :class:`KinematicPlausibilityScorer` keeps
    a rolling history and constructs evidence on demand.
    """

    prev: PerceivedVRU
    curr: PerceivedVRU
    dt_s: float


class KinematicPlausibilityScorer:
    """Rule-based + (optional) learned plausibility scorer.

    The rule-based core enforces four soft checks against the
    *defence-side* envelope (slightly larger than the attacker's, with the
    margin enforced by ``ProjectConfig.__post_init__`` cross-section
    invariant 1):

    - Speed magnitude ≤ envelope.max_speed_m_s
    - Acceleration magnitude ≤ envelope.max_accel_m_s2
    - Lateral acceleration ≤ envelope.max_lateral_g · g
    - Heading rate ≤ envelope.max_heading_rate_rad_s

    Plus a fifth geometric-consistency check that the implied displacement
    matches the implied speed × dt. Each check produces a contribution to
    the score; the scorer returns a geometric-mean value in [0, 1] where 1
    = perfectly plausible, 0 = grossly implausible.

    The learned residual head is a small DNN that consumes the raw
    kinematic features and outputs a [0, 1] correction; when untrained it
    returns 0.5 (no information), so the rule-based score dominates by
    default.
    """

    GRAVITY_M_S2 = 9.81

    def __init__(
        self,
        cfg: FusionConfig,
        *,
        history_size: int = 8,
        learned_head: "nn.Module | None" = None,
    ) -> None:
        self._cfg = cfg
        self._history_size = max(2, history_size)
        # (sender_vehicle_id, detection_object_id) -> deque of (timestamp, vru)
        self._history: dict[tuple[str, int], deque[tuple[int, PerceivedVRU]]] = (
            defaultdict(lambda: deque(maxlen=self._history_size))
        )
        # Fail loudly if the caller supplies a learned head when torch is
        # unavailable — silently ignoring it (as the original did) means the
        # benchmark's "learned-head ablation" silently degrades to "rule-
        # based-only", which a reviewer might mistake for the learned-head
        # path actually running.
        if learned_head is not None and not _TORCH_AVAILABLE:
            raise RuntimeError(
                "learned_head provided but PyTorch is unavailable; install "
                "torch or run the rule-based-only path with learned_head=None"
            )
        self._learned_head = learned_head

    def envelope_for(self, kind: VRUKind) -> KinematicEnvelope:
        """Defence-side envelope (slightly larger than attacker's).

        We construct it on the fly from the fusion-config defence
        envelopes rather than reusing the threat-model envelopes; the gap
        between the two is intentional and enforced by
        ``ProjectConfig.__post_init__`` cross-section invariant 1.

        Per-kind values that are not parameters of :class:`FusionConfig`
        (max_speed_m_s, max_heading_rate_rad_s, plus the wheelchair /
        e-scooter rows) are derived locally; if these are ever surfaced
        into :class:`FusionConfig` in a future revision, this method
        should pull them from there instead.
        """
        if kind in (VRUKind.PEDESTRIAN_ADULT, VRUKind.PEDESTRIAN_CHILD):
            return KinematicEnvelope(
                max_accel_m_s2=self._cfg.kinematic_max_accel_pedestrian_m_s2,
                max_speed_m_s=4.5,
                max_lateral_g=self._cfg.kinematic_max_lateral_g,
                max_heading_rate_rad_s=2.5,
            )
        if kind == VRUKind.CYCLIST:
            return KinematicEnvelope(
                max_accel_m_s2=self._cfg.kinematic_max_accel_cyclist_m_s2,
                max_speed_m_s=12.0,
                max_lateral_g=self._cfg.kinematic_max_lateral_g,
                max_heading_rate_rad_s=2.0,
            )
        if kind == VRUKind.WHEELCHAIR_USER:
            return KinematicEnvelope(
                max_accel_m_s2=2.0,
                max_speed_m_s=3.0,
                max_lateral_g=self._cfg.kinematic_max_lateral_g,
                max_heading_rate_rad_s=1.5,
            )
        if kind == VRUKind.E_SCOOTER_RIDER:
            return KinematicEnvelope(
                max_accel_m_s2=3.0,
                max_speed_m_s=8.5,
                max_lateral_g=self._cfg.kinematic_max_lateral_g,
                max_heading_rate_rad_s=2.0,
            )
        raise ValueError(f"unknown VRU kind: {kind}")

    def observe(
        self, sender_vehicle_id: str, vru: PerceivedVRU
    ) -> None:
        """Record one observation; updates the rolling history."""
        key = (sender_vehicle_id, vru.object_id)
        self._history[key].append((vru.timestamp_ns, vru))

    def score(
        self, sender_vehicle_id: str, vru: PerceivedVRU
    ) -> float:
        """Return a plausibility score in [0, 1] for one detection.

        The scorer ALSO records the observation (so callers do not need
        to call :meth:`observe` separately when they intend to score).
        With only one observation in history, only velocity-magnitude
        bounds are checked; with two or more, full kinematic checks fire.
        """
        env = self.envelope_for(vru.kind)
        key = (sender_vehicle_id, vru.object_id)
        history = self._history[key]
        # Compute features BEFORE adding the new observation, so we can
        # measure (curr - prev) using the previous element.
        prev = history[-1][1] if history else None
        prev_t = history[-1][0] if history else None
        # Defence-in-depth: a backward timestamp (prev_t > current) is an
        # out-of-window event the crypto layer's freshness check should
        # have caught. If one slips through, we score it as implausible
        # rather than silently clamping dt to 1e-6 and inflating acceleration.
        if prev_t is not None and prev_t > vru.timestamp_ns:
            history.append((vru.timestamp_ns, vru))
            return 0.0
        # Now add the new observation
        history.append((vru.timestamp_ns, vru))

        speed = vru.velocity.norm()
        speed_score = _clipped_logistic(env.max_speed_m_s, speed, slope=2.0)

        if prev is None or prev_t is None:
            # First observation of this object; we can only score speed.
            rule_score = speed_score
        else:
            dt = max(1e-6, (vru.timestamp_ns - prev_t) / 1e9)
            # Acceleration magnitude
            ax = (vru.velocity.x - prev.velocity.x) / dt
            ay = (vru.velocity.y - prev.velocity.y) / dt
            a_mag = math.hypot(ax, ay)
            a_score = _clipped_logistic(env.max_accel_m_s2, a_mag, slope=2.0)
            # Lateral acceleration: project (ax, ay) onto the unit vector
            # perpendicular to current velocity.
            v_norm = max(speed, 1e-6)
            vx_hat, vy_hat = vru.velocity.x / v_norm, vru.velocity.y / v_norm
            # Perpendicular unit vector (rotate 90° CCW)
            px_hat, py_hat = -vy_hat, vx_hat
            a_lat = abs(ax * px_hat + ay * py_hat)
            lat_max = env.max_lateral_g * self.GRAVITY_M_S2
            lat_score = _clipped_logistic(lat_max, a_lat, slope=3.0)
            # Heading rate
            heading_diff = _wrap_angle(vru.heading_rad - prev.heading_rad)
            heading_rate = abs(heading_diff) / dt
            head_score = _clipped_logistic(
                env.max_heading_rate_rad_s, heading_rate, slope=2.0
            )
            # Geometric reasonableness: maximum displacement implied by
            # max_speed * dt
            displacement = (vru.position - prev.position).norm()
            max_disp = env.max_speed_m_s * dt
            disp_score = _clipped_logistic(max_disp, displacement, slope=2.0)
            # Combine multiplicatively (any single violation depresses the
            # whole). Geometric mean keeps the result in [0, 1].
            scores = [speed_score, a_score, lat_score, head_score, disp_score]
            rule_score = math.exp(
                sum(math.log(max(1e-6, s)) for s in scores) / len(scores)
            )

        # Optional learned residual: blend with rule_score using a fixed
        # weight. The learned head sees raw features and outputs a
        # correction in [0, 1]; we average with the rule score.
        if self._learned_head is not None:
            features = self._featurise(prev, vru)
            with torch.no_grad():
                t = torch.tensor(features, dtype=torch.float32).unsqueeze(0)
                out = self._learned_head(t)
                # Defensive squeeze: accept any shape that reduces to a
                # single scalar after squeezing batch and feature dims.
                if out.numel() != 1:
                    raise RuntimeError(
                        f"learned head produced tensor with {out.numel()} "
                        "elements; expected exactly 1"
                    )
                learned_raw = out.flatten()[0].item()
            learned_score = _sigmoid(learned_raw)
            return 0.5 * rule_score + 0.5 * learned_score
        return rule_score

    def reset(self) -> None:
        """Clear all history. Used between independent simulation runs."""
        self._history.clear()

    @staticmethod
    def _featurise(
        prev: PerceivedVRU | None, curr: PerceivedVRU
    ) -> list[float]:
        """16-dim feature vector consumed by the optional learned head."""
        if prev is None:
            return [
                curr.position.x, curr.position.y,
                curr.velocity.x, curr.velocity.y,
                curr.heading_rad, curr.confidence,
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            ]
        dt = max(1e-6, (curr.timestamp_ns - prev.timestamp_ns) / 1e9)
        ax = (curr.velocity.x - prev.velocity.x) / dt
        ay = (curr.velocity.y - prev.velocity.y) / dt
        return [
            curr.position.x, curr.position.y,
            curr.velocity.x, curr.velocity.y,
            curr.heading_rad, curr.confidence,
            prev.position.x, prev.position.y,
            prev.velocity.x, prev.velocity.y,
            prev.heading_rad, prev.confidence,
            ax, ay, dt, math.hypot(ax, ay),
        ]


def _clipped_logistic(threshold: float, value: float, *, slope: float) -> float:
    """Smooth step from 1.0 (under threshold) to 0.0 (well over).

    Returns 1.0 when ``value`` is far below ``threshold``, 0.5 at
    ``threshold``, and approaches 0.0 as ``value`` exceeds ``threshold``
    by ``slope`` units. Output always in [0, 1].
    """
    if threshold <= 0:
        return 1.0 if value <= 0 else 0.0
    excess = (value - threshold) / max(threshold, 1e-9) * slope
    # Clamp the exponent to avoid OverflowError in extreme cases (e.g. a
    # phantom with absurd velocity gets a huge positive `excess`).
    excess = max(-700.0, min(700.0, excess))
    return 1.0 / (1.0 + math.exp(excess))


def _sigmoid(x: float) -> float:
    x = max(-700.0, min(700.0, x))
    return 1.0 / (1.0 + math.exp(-x))


def _wrap_angle(theta: float) -> float:
    """Wrap angle into [-π, π]."""
    return (theta + math.pi) % (2.0 * math.pi) - math.pi


# =============================================================================
# Section 5 — Multi-observer corroboration
# =============================================================================

class MultiObserverCorroborator:
    """k-of-n geometric-IoU corroboration over a sliding observer window.

    For each detection from sender ``s`` reporting object ``o`` at position
    ``p``, we look at recent detections by other vehicles within a small
    time window and compute a soft "do they agree?" score by mapping
    centroid distance to a [0, 1] agreement coefficient. A detection
    needs ``k_of_n_threshold`` independent observers to agree (sender
    excluded) before its score crosses 0.5.

    Approximation: VRU detections are points, not bounding boxes; we
    therefore use a Gaussian-distance kernel rather than IoU, which is
    well-defined for boxes only. Detections within
    ``agreement_radius_m`` contribute fully, beyond it contribute
    negligibly.

    Score-vs-count consistency
    --------------------------
    The score formula uses ``weighted_sum`` (real-valued total contribution
    from corroborators) against a slightly relaxed threshold of
    ``k_of_n_threshold − 0.5``. This means score > 0.5 when total weighted
    support reaches about k − 0.5, which is slightly more permissive than
    the strict count-based threshold. The returned ``n_corroborators`` is
    the **count of observers whose individual weight exceeded 0.5** — this
    matches the camera-ready Proposition-1 statement, which is about a
    count of strong corroborators. The two quantities can differ when
    several borderline corroborators contribute partial weight; the
    decision pipeline gates the reputation update on the strict count
    (``n_corroborators``) for consistency with the formal guarantee.
    """

    def __init__(
        self,
        cfg: FusionConfig,
        *,
        time_window_ns: int = 500_000_000,  # 500 ms
        agreement_radius_m: float = 1.5,
    ) -> None:
        if cfg.k_of_n_threshold < 1:
            raise ValueError("k_of_n_threshold must be ≥ 1")
        if cfg.n_observers_window < cfg.k_of_n_threshold:
            raise ValueError(
                "n_observers_window must be ≥ k_of_n_threshold"
            )
        if time_window_ns <= 0:
            raise ValueError("time_window_ns must be positive")
        if agreement_radius_m <= 0:
            raise ValueError("agreement_radius_m must be positive")
        self._cfg = cfg
        self._time_window_ns = time_window_ns
        self._agreement_radius_m = agreement_radius_m
        # Sliding window of (sender_id, detection, sim_time_ns)
        self._observations: deque[tuple[str, PerceivedVRU, int]] = deque()

    def observe(
        self, sender_vehicle_id: str, vru: PerceivedVRU, sim_time_ns: int
    ) -> None:
        """Record one observation for future corroboration queries."""
        # Evict observations outside the time window
        cutoff = sim_time_ns - self._time_window_ns
        while self._observations and self._observations[0][2] < cutoff:
            self._observations.popleft()
        self._observations.append((sender_vehicle_id, vru, sim_time_ns))

    def score(
        self, sender_vehicle_id: str, vru: PerceivedVRU, sim_time_ns: int
    ) -> tuple[float, int]:
        """Return ``(corroboration_score, n_corroborating_observers)``.

        The score is in [0, 1]; it crosses 0.5 when total weighted
        corroboration reaches about ``k_of_n_threshold − 0.5``. The count
        ``n_corroborating_observers`` is the number of distinct corroborators
        whose individual contribution exceeded 0.5, matching the formal
        Proposition-1 statement.
        """
        cutoff = sim_time_ns - self._time_window_ns
        # Distinct corroborating senders (sender excluded), weighted
        # contributions
        contributions: dict[str, float] = {}
        for other_sender, other_vru, other_t in self._observations:
            if other_t < cutoff:
                continue
            if other_sender == sender_vehicle_id:
                continue
            if other_vru.kind != vru.kind:
                # Kind mismatch: not the same VRU
                continue
            d = (other_vru.position - vru.position).norm()
            # Kernel: 1 at d=0, ≈0 at d=2·agreement_radius
            weight = math.exp(-(d / max(self._agreement_radius_m, 1e-9)) ** 2)
            # Take maximum weight per unique corroborator (one observer
            # cannot contribute multiple votes through repeated reports)
            prev = contributions.get(other_sender, 0.0)
            if weight > prev:
                contributions[other_sender] = weight
        n_corroborators = sum(1 for w in contributions.values() if w > 0.5)
        # Soft k-of-n: smooth threshold centred 0.5 corroborators BELOW k, so
        # that exactly hitting k corroborators gives a confidently-high score
        # (~0.73 with default slope), rather than the borderline 0.5 of a
        # naïve threshold-at-k formulation. See class docstring for the
        # consistency contract with n_corroborators.
        weighted_sum = sum(contributions.values())
        k = self._cfg.k_of_n_threshold
        slope = 2.0
        # Clamp the exponent for numerical hygiene
        z = slope * (k - 0.5 - weighted_sum)
        z = max(-700.0, min(700.0, z))
        score = 1.0 / (1.0 + math.exp(z))
        return score, n_corroborators

    def reset(self) -> None:
        """Clear the observation window."""
        self._observations.clear()


# =============================================================================
# Section 6 — Bayesian reputation tracker
# =============================================================================

class BayesianReputationTracker:
    """Beta-distribution reputation per pseudonym, exponentially decayed.

    Each pseudonym maintains (α, β) where α is positive evidence
    (corroborated detection) and β is negative evidence (uncorroborated).
    The reputation score is α / (α + β), clipped to [0, 1].

    Decay: each call to :meth:`step_decay` multiplies both α and β by
    a factor consistent with the configured half-life. This keeps the
    pseudonym's recent behaviour relevant and stops indefinite
    accumulation.

    Collusion linkage
    -----------------
    Camera-ready threat_model.md §6 notes that the defence treats colluders
    as *one* observer when reputation correlates them. The
    :meth:`link_colluders` method takes a set of pseudonym ids known (or
    suspected) to share command-and-control and forces their reputations
    to be jointly updated. This is the hook for an out-of-band detection
    pipeline (e.g., reputation-time-series clustering); the default
    pipeline does not call it, so the behaviour is opt-in and only
    affects the orchestrator runs that explicitly opt in.
    """

    def __init__(self, cfg: FusionConfig) -> None:
        self._cfg = cfg
        self._alpha: dict[bytes, float] = {}
        self._beta: dict[bytes, float] = {}
        self._last_step_ns: int | None = None
        # Linked-pseudonym sets: each linked group is a frozen set of
        # pseudonym ids. The first id of each group is the "canonical"
        # holder of the joint reputation; the others alias to it.
        self._linked_groups: list[frozenset[bytes]] = []

    def reputation(self, pseudonym_id: bytes) -> float:
        """Return the current Beta-mean reputation in [0, 1]."""
        canonical = self._canonical(pseudonym_id)
        a = self._alpha.get(canonical, self._cfg.reputation_prior_alpha)
        b = self._beta.get(canonical, self._cfg.reputation_prior_beta)
        return a / max(a + b, 1e-9)

    def update(self, pseudonym_id: bytes, *, corroborated: bool) -> None:
        """Record one positive (corroborated) or negative (uncorroborated) outcome."""
        canonical = self._canonical(pseudonym_id)
        a = self._alpha.get(canonical, self._cfg.reputation_prior_alpha)
        b = self._beta.get(canonical, self._cfg.reputation_prior_beta)
        if corroborated:
            a += 1.0
        else:
            b += 1.0
        self._alpha[canonical] = a
        self._beta[canonical] = b

    def step_decay(self, sim_time_ns: int) -> None:
        """Apply exponential decay since the last call.

        Idempotent in the sense that calling it multiple times with the
        same ``sim_time_ns`` after the first call has no effect (zero
        elapsed time). Safe to call every simulation step.
        """
        if self._last_step_ns is None:
            self._last_step_ns = sim_time_ns
            return
        dt_s = max(0.0, (sim_time_ns - self._last_step_ns) / 1e9)
        if dt_s <= 0:
            return
        half_life = max(1.0, self._cfg.reputation_decay_half_life_s)
        decay = 0.5 ** (dt_s / half_life)
        # Apply decay to all entries; keep priors intact by treating the
        # prior as a pseudo-observation that doesn't decay below itself.
        prior_a = self._cfg.reputation_prior_alpha
        prior_b = self._cfg.reputation_prior_beta
        for pid in list(self._alpha.keys()):
            a_evidence = max(0.0, self._alpha[pid] - prior_a)
            b_evidence = max(0.0, self._beta[pid] - prior_b)
            self._alpha[pid] = prior_a + a_evidence * decay
            self._beta[pid] = prior_b + b_evidence * decay
        self._last_step_ns = sim_time_ns

    def link_colluders(self, pseudonym_ids: Iterable[bytes]) -> None:
        """Mark the given set of pseudonyms as colluders (camera-ready §6).

        All pseudonyms in the set share one reputation value going forward.
        Their existing accumulated evidence is summed into the canonical
        entry. Subsequent ``update`` calls on any member apply to all.

        This implements the camera-ready guidance that the defence
        "treats colluders as one observer when reputation correlates
        them" — a hook for an out-of-band collusion-detection pipeline
        that drops linked sets into the reputation tracker.
        """
        group = frozenset(pseudonym_ids)
        if len(group) < 2:
            return  # nothing to link
        # Pick a deterministic canonical id (lexicographically smallest)
        canonical = min(group)
        total_a = 0.0
        total_b = 0.0
        seen_evidence = 0
        for pid in group:
            if pid in self._alpha or pid in self._beta:
                total_a += self._alpha.get(pid, self._cfg.reputation_prior_alpha)
                total_b += self._beta.get(pid, self._cfg.reputation_prior_beta)
                seen_evidence += 1
            # Remove non-canonical entries
            self._alpha.pop(pid, None)
            self._beta.pop(pid, None)
        if seen_evidence > 0:
            # Subtract the duplicate priors (we summed one prior per member
            # but want only one prior shared across the group)
            prior_dup_a = (seen_evidence - 1) * self._cfg.reputation_prior_alpha
            prior_dup_b = (seen_evidence - 1) * self._cfg.reputation_prior_beta
            self._alpha[canonical] = max(
                self._cfg.reputation_prior_alpha, total_a - prior_dup_a
            )
            self._beta[canonical] = max(
                self._cfg.reputation_prior_beta, total_b - prior_dup_b
            )
        self._linked_groups.append(group)

    def n_pseudonyms_tracked(self) -> int:
        """Number of canonical pseudonym entries with non-prior evidence."""
        return len(set(self._alpha.keys()) | set(self._beta.keys()))

    def _canonical(self, pseudonym_id: bytes) -> bytes:
        """Resolve ``pseudonym_id`` to its canonical (possibly linked) id."""
        for group in self._linked_groups:
            if pseudonym_id in group:
                return min(group)
        return pseudonym_id

    def reset(self) -> None:
        self._alpha.clear()
        self._beta.clear()
        self._last_step_ns = None
        self._linked_groups.clear()


# =============================================================================
# Section 7 — Baseline defence: trust-after-auth (the straw-man)
# =============================================================================

class BaselineTrustAfterAuth:
    """The current-state-of-practice defence: trust any authenticated message.

    This is the comparison point. Any authenticated CPM is accepted; no
    semantic validation is performed. The paper reports its outcome to
    demonstrate the gap between authentication and protection.
    """

    name: str = "trust_after_auth"

    def decide(
        self,
        *,
        sender_vehicle_id: str,
        sender_pseudonym_id: bytes,
        vru: PerceivedVRU,
        sim_time_ns: int,
    ) -> DecisionRecord:
        return DecisionRecord(
            sender_vehicle_id=sender_vehicle_id,
            detection_object_id=vru.object_id,
            vru_kind=vru.kind,
            sim_time_ns=sim_time_ns,
            decision=DetectionDecision.ACCEPT,
            kinematic_score=1.0,
            corroboration_score=1.0,
            reputation_score=1.0,
            combined_score=1.0,
            n_corroborators=0,
            defence_name=self.name,
            rationale="authenticated; baseline accepts unconditionally",
        )

    def observe_for_corroboration(self, *args: Any, **kwargs: Any) -> None:
        """No-op; the baseline does not maintain inter-observer state."""

    def reset(self) -> None:
        pass


# =============================================================================
# Section 8 — CAD baseline (Zhang et al. USENIX Security 2024)
# =============================================================================

class CADBaseline:
    """Object-list-level approximation of Zhang et al. CAD (USENIX'24).

    The original CAD operates on raw-LiDAR-derived polygon occupancy maps
    (their §5). We approximate at the CPM object-list level by checking
    pairwise consistency among recently observed VRU detections:

    - **Occupancy consistency** — when two observers report incompatible
      occupancy near the same region (one reports a VRU there, another
      reports clear LOS through the same coordinate), the detection is
      flagged. We proxy this by counting nearby detections of *different*
      kinds (a pedestrian and a bicycle at the same location is an
      inconsistency); larger conflict area triggers rejection per
      ``sigma_occ_m2``.

    - **Perception-occupancy consistency** — the original requires
      detected bounding boxes to overlap with occupied regions. At the
      object-list level we proxy by requiring a recent detection of *any*
      kind by *some other observer* within the agreement radius — without
      this, the detection is suspicious for spoofing/removal per
      ``sigma_spoof_m2`` / ``sigma_remove_m2``.

    This baseline is, by construction, **expected to underperform the full
    CAD on vehicle targets** (we lack point-cloud-grade geometry) but
    should reproduce CAD's known degradation on small-object VRUs (Zhang
    et al. §6.4.2: pedestrian TPR 14.5%, cyclist TPR 6.5%). The paper's
    introduction frames this gap as motivation: defending VRUs requires
    detection signals at the object-list semantic level rather than the
    occupancy-geometry level.

    Reference: Zhang et al., "On Data Fabrication in Collaborative
    Vehicular Perception: Attacks and Countermeasures", USENIX Security
    2024.
    """

    name: str = "cad"

    def __init__(
        self,
        cfg: CADBaselineConfig,
        *,
        time_window_ns: int = 500_000_000,  # 500 ms
        agreement_radius_m: float = 1.5,
    ) -> None:
        self._cfg = cfg
        self._time_window_ns = time_window_ns
        self._agreement_radius_m = agreement_radius_m
        # Sliding window of recent detections by sender for both consistency
        # checks. Same structure as the corroborator's window, kept locally
        # so this defence is independent.
        self._observations: deque[tuple[str, PerceivedVRU, int]] = deque()

    def observe_for_corroboration(
        self,
        *,
        sender_vehicle_id: str,
        vru: PerceivedVRU,
        sim_time_ns: int,
    ) -> None:
        cutoff = sim_time_ns - self._time_window_ns
        while self._observations and self._observations[0][2] < cutoff:
            self._observations.popleft()
        self._observations.append((sender_vehicle_id, vru, sim_time_ns))

    def decide(
        self,
        *,
        sender_vehicle_id: str,
        sender_pseudonym_id: bytes,
        vru: PerceivedVRU,
        sim_time_ns: int,
    ) -> DecisionRecord:
        cutoff = sim_time_ns - self._time_window_ns
        same_kind_corroborators: set[str] = set()
        kind_conflict_count = 0
        for other_sender, other_vru, other_t in self._observations:
            if other_t < cutoff:
                continue
            if other_sender == sender_vehicle_id:
                continue
            d = (other_vru.position - vru.position).norm()
            if d > self._agreement_radius_m:
                continue
            if other_vru.kind == vru.kind:
                same_kind_corroborators.add(other_sender)
            else:
                # Kind conflict at the same location: someone says "this is a
                # pedestrian", another says "this is a bicycle". CAD-style
                # occupancy conflict.
                kind_conflict_count += 1
        # Approximate the per-region conflict area: each conflict
        # contributes π · agreement_radius² m².
        conflict_area_m2 = math.pi * (self._agreement_radius_m ** 2) * kind_conflict_count

        # Decision logic — three CAD checks; reject on any failure.
        if conflict_area_m2 > self._cfg.sigma_occ_m2:
            decision = DetectionDecision.REJECT
            rationale = f"occupancy conflict: {conflict_area_m2:.2f} m² > σ_occ"
        elif len(same_kind_corroborators) == 0:
            # No corroborator — Zhang et al.'s perception-occupancy check
            # rejects this as potential spoofing.
            decision = DetectionDecision.REJECT
            rationale = "no same-kind corroborator within radius (spoofing check)"
        else:
            decision = DetectionDecision.ACCEPT
            rationale = (
                f"{len(same_kind_corroborators)} same-kind corroborator(s); "
                f"conflict area {conflict_area_m2:.2f} m² within σ"
            )

        score = 1.0 if decision == DetectionDecision.ACCEPT else 0.0
        return DecisionRecord(
            sender_vehicle_id=sender_vehicle_id,
            detection_object_id=vru.object_id,
            vru_kind=vru.kind,
            sim_time_ns=sim_time_ns,
            decision=decision,
            kinematic_score=score,        # not modelled at this layer
            corroboration_score=score,    # the only signal CAD uses
            reputation_score=1.0,         # not modelled at this layer
            combined_score=score,
            n_corroborators=len(same_kind_corroborators),
            defence_name=self.name,
            rationale=rationale,
        )

    def reset(self) -> None:
        self._observations.clear()


# =============================================================================
# Section 9 — ROBOSAC baseline (Li et al. ICCV 2023)
# =============================================================================

class RobosacBaseline:
    """CPM-object-list-level adaptation of ROBOSAC (Li et al. ICCV'23).

    The original ROBOSAC operates on intermediate feature maps in shared-
    network cooperative perception: it samples random subsets of
    authenticated observers and accepts a detection iff at least one
    sampled trial agrees with the local ego-perception. The number of
    trials S is chosen so that, given an upper bound α on attacker
    fraction, the probability that at least one all-honest subset is
    sampled exceeds a target consensus probability p (Li et al. §3.2).

    At the CPM object-list level we adapt:

    - Each detection by ``sender_vehicle_id`` is checked against samples
      of size ``k_of_n_threshold`` drawn from recent independent
      observers.
    - A sample agrees if the geometric distance between the median
      sampled position and the candidate position is within
      ``iou_threshold_epsilon`` (Li et al. §3 default ε = 0.30; we
      reinterpret as a normalised proximity at this layer).
    - The required number of trials S is computed from the camera-ready
      ``RobosacBaselineConfig.target_consensus_p`` and the local α
      estimate.

    Reference: Li et al., "Among Us: Adversarially Robust Collaborative
    Perception by Consensus", ICCV 2023.
    """

    name: str = "robosac"

    def __init__(
        self,
        cfg: RobosacBaselineConfig,
        fusion_cfg: FusionConfig,
        *,
        time_window_ns: int = 500_000_000,
        agreement_radius_m: float = 1.5,
        attacker_fraction_estimate: float = 0.10,
        rng: _random.Random | None = None,
    ) -> None:
        self._cfg = cfg
        self._fusion_cfg = fusion_cfg
        self._time_window_ns = time_window_ns
        self._agreement_radius_m = agreement_radius_m
        if not 0.0 <= attacker_fraction_estimate < 1.0:
            raise ValueError("attacker_fraction_estimate must be in [0, 1)")
        self._alpha_estimate = attacker_fraction_estimate
        self._observations: deque[tuple[str, PerceivedVRU, int]] = deque()
        self._rng = rng or _random.Random(
            derive_seed("perception_fusion.robosac", 0) & SEED_MASK_32
        )

    @property
    def trial_count(self) -> int:
        """Number of sample trials S per detection, per Li et al. §3.2.

        Solves ``1 − (1 − (1−α)^k)^S ≥ p`` for the smallest non-negative
        integer S. With α = 0 (the trivial honest case), S = 1. Capped at
        a soft maximum (1000) so a pathological config does not loop the
        evaluation.
        """
        k = self._fusion_cfg.k_of_n_threshold
        if self._alpha_estimate <= 0.0:
            return 1
        honest_subset_prob = (1.0 - self._alpha_estimate) ** k
        if honest_subset_prob <= 0.0:
            return 1000
        # Solve for S: 1 − (1 − honest_subset_prob)^S ≥ p
        #   → (1 − honest_subset_prob)^S ≤ 1 − p
        #   → S ≥ log(1 − p) / log(1 − honest_subset_prob)
        p = self._cfg.target_consensus_p
        if 1.0 - honest_subset_prob <= 0.0:
            return 1
        s_real = math.log(1.0 - p) / math.log(1.0 - honest_subset_prob)
        return max(1, min(1000, int(math.ceil(s_real))))

    def observe_for_corroboration(
        self,
        *,
        sender_vehicle_id: str,
        vru: PerceivedVRU,
        sim_time_ns: int,
    ) -> None:
        cutoff = sim_time_ns - self._time_window_ns
        while self._observations and self._observations[0][2] < cutoff:
            self._observations.popleft()
        self._observations.append((sender_vehicle_id, vru, sim_time_ns))

    def decide(
        self,
        *,
        sender_vehicle_id: str,
        sender_pseudonym_id: bytes,
        vru: PerceivedVRU,
        sim_time_ns: int,
    ) -> DecisionRecord:
        cutoff = sim_time_ns - self._time_window_ns
        # Candidate corroborators within window, excluding sender
        candidates = [
            (s, v) for (s, v, t) in self._observations
            if t >= cutoff and s != sender_vehicle_id and v.kind == vru.kind
        ]
        k = self._fusion_cfg.k_of_n_threshold
        if len(candidates) < k:
            # Not enough candidates — defer (pending).
            return DecisionRecord(
                sender_vehicle_id=sender_vehicle_id,
                detection_object_id=vru.object_id,
                vru_kind=vru.kind,
                sim_time_ns=sim_time_ns,
                decision=DetectionDecision.PENDING,
                kinematic_score=0.5,
                corroboration_score=0.0,
                reputation_score=1.0,
                combined_score=0.5,
                n_corroborators=len(candidates),
                defence_name=self.name,
                rationale=(
                    f"ROBOSAC pending: {len(candidates)} candidates < k={k}"
                ),
            )
        # Sample S subsets of size k from candidates; accept if any subset
        # agrees within ε of the candidate position.
        agreed_trials = 0
        for _ in range(self.trial_count):
            subset = self._rng.sample(candidates, k=k)
            # Median position of the subset
            xs = sorted(v.position.x for (_, v) in subset)
            ys = sorted(v.position.y for (_, v) in subset)
            med = Vec2(xs[k // 2], ys[k // 2])
            d = (med - vru.position).norm()
            if d <= self._cfg.iou_threshold_epsilon * self._agreement_radius_m:
                agreed_trials += 1
                if agreed_trials >= 1:
                    # First agreement is enough (Li et al. §3.2).
                    break
        if agreed_trials >= 1:
            decision = DetectionDecision.ACCEPT
            rationale = (
                f"ROBOSAC accepted after {agreed_trials} agreeing trial(s) "
                f"of S={self.trial_count} with k={k}, ε={self._cfg.iou_threshold_epsilon}"
            )
            score = 1.0
        else:
            decision = DetectionDecision.REJECT
            rationale = (
                f"ROBOSAC rejected: no agreeing subset across S={self.trial_count} trials"
            )
            score = 0.0
        return DecisionRecord(
            sender_vehicle_id=sender_vehicle_id,
            detection_object_id=vru.object_id,
            vru_kind=vru.kind,
            sim_time_ns=sim_time_ns,
            decision=decision,
            kinematic_score=score,
            corroboration_score=score,
            reputation_score=1.0,
            combined_score=score,
            n_corroborators=len(candidates),
            defence_name=self.name,
            rationale=rationale,
        )

    def reset(self) -> None:
        self._observations.clear()


# =============================================================================
# Section 10 — Cross-validated fusion (the proposal)
# =============================================================================

class CrossValidatedFusion:
    """Three-signal fusion combining kinematics, corroboration, and reputation.

    Order of operations per detection:

    1. Update the reputation tracker with the time delta since the last
       detection (decay only).
    2. Score the detection on each of the three signals.
    3. Combine the three scores as a weighted geometric mean, weighted by
       the configured decision weights.
    4. Compare the combined score against accept / reject thresholds.
    5. Update the reputation tracker with the corroboration outcome.
    6. Record the detection in both the kinematic-history and the
       corroboration-window for future decisions.

    The order matters: corroboration scoring happens BEFORE the new
    detection enters the corroboration window, so the detection cannot
    corroborate itself. Likewise, kinematic scoring happens BEFORE the
    new observation enters history.

    Proposition-1 instrumentation
    -----------------------------
    Each :class:`DecisionRecord` populated by this class carries the
    ``n_corroborators`` count from the corroborator, sufficient for the
    evaluator to bin decisions by (window-attacker-count, k) and overlay
    the analytical :func:`proposition_1_bound` on the measured curve.
    """

    name: str = "cross_validated"

    def __init__(
        self,
        cfg: FusionConfig,
        *,
        kinematic_scorer: KinematicPlausibilityScorer | None = None,
        corroborator: MultiObserverCorroborator | None = None,
        reputation: BayesianReputationTracker | None = None,
    ) -> None:
        self._cfg = cfg
        self._kinematic = kinematic_scorer or KinematicPlausibilityScorer(cfg)
        self._corroborator = corroborator or MultiObserverCorroborator(cfg)
        self._reputation = reputation or BayesianReputationTracker(cfg)
        # Sanity: the camera-ready cross-section invariant in ProjectConfig
        # already verifies these, but we double-check here so that anyone
        # constructing a FusionConfig directly (bypassing ProjectConfig)
        # still gets the guarantee.
        if cfg.accept_threshold - cfg.reject_threshold < cfg.decision_gap_min:
            raise ValueError(
                f"accept_threshold − reject_threshold = "
                f"{cfg.accept_threshold - cfg.reject_threshold:.3f} < "
                f"decision_gap_min ({cfg.decision_gap_min}); the pending "
                "band would collapse."
            )

    # Convenience accessors for the orchestrator / evaluator
    @property
    def kinematic(self) -> KinematicPlausibilityScorer:
        return self._kinematic

    @property
    def corroborator(self) -> MultiObserverCorroborator:
        return self._corroborator

    @property
    def reputation(self) -> BayesianReputationTracker:
        return self._reputation

    def observe_for_corroboration(
        self,
        *,
        sender_vehicle_id: str,
        vru: PerceivedVRU,
        sim_time_ns: int,
    ) -> None:
        """Record a detection in the corroboration window WITHOUT deciding.

        Useful when the simulator wants to seed observations from honest
        senders before exercising the defence on a target sender. In
        normal pipeline use, :meth:`decide` calls this internally.
        """
        self._corroborator.observe(sender_vehicle_id, vru, sim_time_ns)

    def decide(
        self,
        *,
        sender_vehicle_id: str,
        sender_pseudonym_id: bytes,
        vru: PerceivedVRU,
        sim_time_ns: int,
    ) -> DecisionRecord:
        """Score one detection and return a decision record."""
        # 1. Decay
        self._reputation.step_decay(sim_time_ns)
        # 2. Score
        k_score = self._kinematic.score(sender_vehicle_id, vru)
        c_score, n_corr = self._corroborator.score(
            sender_vehicle_id, vru, sim_time_ns
        )
        r_score = self._reputation.reputation(sender_pseudonym_id)
        # 3. Combine
        wk = self._cfg.decision_weight_kinematic
        wc = self._cfg.decision_weight_corroboration
        wr = self._cfg.decision_weight_reputation
        # Weighted geometric mean: stable, monotonic, in [0, 1]
        combined = math.exp(
            (
                wk * math.log(max(1e-6, k_score))
                + wc * math.log(max(1e-6, c_score))
                + wr * math.log(max(1e-6, r_score))
            )
            / max(1e-9, wk + wc + wr)
        )
        # 4. Threshold
        if combined >= self._cfg.accept_threshold:
            decision = DetectionDecision.ACCEPT
            rationale = (
                f"combined score {combined:.2f} ≥ accept "
                f"({self._cfg.accept_threshold:.2f}); "
                f"k={k_score:.2f} c={c_score:.2f} ({n_corr} corr.) r={r_score:.2f}"
            )
        elif combined <= self._cfg.reject_threshold:
            decision = DetectionDecision.REJECT
            rationale = (
                f"combined score {combined:.2f} ≤ reject "
                f"({self._cfg.reject_threshold:.2f}); "
                f"k={k_score:.2f} c={c_score:.2f} ({n_corr} corr.) r={r_score:.2f}"
            )
        else:
            decision = DetectionDecision.PENDING
            rationale = (
                f"combined score {combined:.2f} in pending band "
                f"[{self._cfg.reject_threshold:.2f}, "
                f"{self._cfg.accept_threshold:.2f}]; awaiting more evidence"
            )
        # 5. Reputation update — only when the corroboration count exceeded
        #    k (strict count, matching Proposition-1 statement). This is
        #    intentionally stricter than gating on c_score > 0.5: the
        #    formal guarantee is about a count of strong corroborators,
        #    not weighted sum.
        if n_corr >= self._cfg.k_of_n_threshold:
            self._reputation.update(
                sender_pseudonym_id, corroborated=(c_score > 0.5)
            )
        # 6. Record observation in corroboration window
        self._corroborator.observe(sender_vehicle_id, vru, sim_time_ns)
        return DecisionRecord(
            sender_vehicle_id=sender_vehicle_id,
            detection_object_id=vru.object_id,
            vru_kind=vru.kind,
            sim_time_ns=sim_time_ns,
            decision=decision,
            kinematic_score=k_score,
            corroboration_score=c_score,
            reputation_score=r_score,
            combined_score=combined,
            n_corroborators=n_corr,
            defence_name=self.name,
            rationale=rationale,
        )

    def reset(self) -> None:
        self._kinematic.reset()
        self._corroborator.reset()
        self._reputation.reset()


# =============================================================================
# Section 11 — Training entrypoint for the learned residual head
# =============================================================================

def train_kinematic_scorer(
    cfg: FusionConfig,
    *,
    real_trajectories: Sequence[Sequence[PerceivedVRU]],
    adversarial_trajectories: Sequence[Sequence[PerceivedVRU]],
    device: str | None = None,
) -> "nn.Module":
    """Train the learned residual head on labelled trajectories.

    The training task is simple binary classification: given a kinematic
    feature vector (see :meth:`KinematicPlausibilityScorer._featurise`),
    predict whether the trajectory it came from is real (label 1) or
    adversarial (label 0). The trained head replaces the default
    ``learned_head=None`` in the scorer.

    Real trajectories should come from a held-out portion of the
    Argoverse 2 / nuScenes / Waymo Open VRU annotations; adversarial
    trajectories should come from the rule-based or learned attacks in
    ``threat_model.py`` applied to the held-out clean set.

    Returns the trained ``nn.Module``. Raises ``RuntimeError`` if torch is
    unavailable.
    """
    if not _TORCH_AVAILABLE:
        raise RuntimeError(
            "train_kinematic_scorer requires PyTorch. Install with: "
            "pip install torch"
        )
    if not cfg.train_kinematic_scorer:
        raise RuntimeError(
            "FusionConfig.train_kinematic_scorer is False; enable in config "
            "or call this function directly only when intentional."
        )
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")

    # Build feature/label tensors
    feats: list[list[float]] = []
    labels: list[float] = []
    for traj in real_trajectories:
        for i, v in enumerate(traj):
            prev = traj[i - 1] if i > 0 else None
            feats.append(KinematicPlausibilityScorer._featurise(prev, v))
            labels.append(1.0)
    for traj in adversarial_trajectories:
        for i, v in enumerate(traj):
            prev = traj[i - 1] if i > 0 else None
            feats.append(KinematicPlausibilityScorer._featurise(prev, v))
            labels.append(0.0)
    if not feats:
        raise ValueError("no training data provided")

    X = torch.tensor(feats, dtype=torch.float32).to(dev)
    y = torch.tensor(labels, dtype=torch.float32).unsqueeze(1).to(dev)

    feature_dim = X.shape[1]
    head = nn.Sequential(
        nn.Linear(feature_dim, 64),
        nn.ReLU(),
        nn.Linear(64, 64),
        nn.ReLU(),
        nn.Linear(64, 1),
    ).to(dev)
    optimiser = torch.optim.AdamW(head.parameters(), lr=cfg.kinematic_scorer_lr)
    criterion = nn.BCEWithLogitsLoss()

    n_samples = X.shape[0]
    batch = max(1, min(cfg.kinematic_scorer_batch_size, n_samples))
    # Use the camera-ready SEED_MASK_32 convention from config.py.
    rng = torch.Generator(device=dev).manual_seed(
        derive_seed("fusion.train.kinematic_scorer", 0) & SEED_MASK_32
    )
    head.train()
    for epoch in range(cfg.kinematic_scorer_epochs):
        perm = torch.randperm(n_samples, generator=rng, device=dev)
        running = 0.0
        for start in range(0, n_samples, batch):
            idx = perm[start : start + batch]
            xb = X[idx]
            yb = y[idx]
            optimiser.zero_grad()
            out = head(xb)
            loss = criterion(out, yb)
            loss.backward()
            optimiser.step()
            running += loss.item() * xb.shape[0]
        running /= max(1, n_samples)
        if (epoch + 1) % max(1, cfg.kinematic_scorer_epochs // 5) == 0:
            _LOG.info(
                "train_kinematic_scorer: epoch %d/%d loss=%.4f",
                epoch + 1, cfg.kinematic_scorer_epochs, running,
            )
    head.eval()
    return head


# =============================================================================
# Section 12 — Self-test
# =============================================================================

def _make_clean_trajectory(
    object_id: int, kind: VRUKind, n: int, dt: float = 0.10
) -> list[PerceivedVRU]:
    """Generate a kinematically reasonable clean VRU trajectory."""
    pos = Vec2(0.0, 0.0)
    vel = Vec2(1.0, 0.0)  # 1 m/s east — adult-pedestrian baseline
    out: list[PerceivedVRU] = []
    for i in range(n):
        out.append(PerceivedVRU(
            object_id=object_id, kind=kind,
            position=pos, velocity=vel, heading_rad=0.0,
            confidence=0.9, timestamp_ns=int(i * dt * 1e9),
        ))
        pos = Vec2(pos.x + vel.x * dt, pos.y + vel.y * dt)
    return out


def _make_implausible_trajectory(
    object_id: int, kind: VRUKind, n: int, dt: float = 0.10
) -> list[PerceivedVRU]:
    """Generate an implausible trajectory: extreme acceleration each step."""
    pos = Vec2(0.0, 0.0)
    vel = Vec2(1.0, 0.0)
    out: list[PerceivedVRU] = []
    for i in range(n):
        out.append(PerceivedVRU(
            object_id=object_id, kind=kind,
            position=pos, velocity=vel, heading_rad=0.0,
            confidence=0.9, timestamp_ns=int(i * dt * 1e9),
        ))
        # Slam acceleration: each step adds 5 m/s of velocity (50 m/s² accel)
        vel = Vec2(vel.x + 5.0, vel.y)
        pos = Vec2(pos.x + vel.x * dt, pos.y + vel.y * dt)
    return out


def _self_test() -> int:  # noqa: C901, PLR0912, PLR0915
    log = logging.getLogger("perception_fusion.self_test")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    failures = 0

    cfg = FusionConfig()

    def _check(label: str, ok: bool) -> None:
        nonlocal failures
        if ok:
            log.info("[OK]   %s", label)
        else:
            log.error("[FAIL] %s", label)
            failures += 1

    # 1. Kinematic scorer: clean trajectories score high.
    scorer = KinematicPlausibilityScorer(cfg)
    traj = _make_clean_trajectory(1, VRUKind.PEDESTRIAN_ADULT, 10)
    scores = [scorer.score("v0", v) for v in traj]
    last_score = scores[-1]
    _check(
        f"clean trajectory scores high (final={last_score:.2f})",
        last_score >= 0.85,
    )

    # 2. Implausible trajectories score low.
    scorer = KinematicPlausibilityScorer(cfg)
    impl = _make_implausible_trajectory(2, VRUKind.PEDESTRIAN_ADULT, 10)
    impl_scores = [scorer.score("v0", v) for v in impl]
    last_impl = impl_scores[-1]
    _check(
        f"implausible trajectory scores low (final={last_impl:.2f})",
        last_impl <= 0.20,
    )

    # 3. Margin: clean and implausible final scores well-separated.
    _check(
        f"kinematic discrimination margin = {last_score - last_impl:.2f} (≥ 0.5)",
        (last_score - last_impl) >= 0.5,
    )

    # 4. Backward-timestamp defensive rejection.
    scorer = KinematicPlausibilityScorer(cfg)
    earlier = PerceivedVRU(
        object_id=99, kind=VRUKind.PEDESTRIAN_ADULT,
        position=Vec2(0.0, 0.0), velocity=Vec2(1.0, 0.0),
        heading_rad=0.0, confidence=0.9, timestamp_ns=int(2e9),
    )
    later_but_dated_earlier = PerceivedVRU(
        object_id=99, kind=VRUKind.PEDESTRIAN_ADULT,
        position=Vec2(0.1, 0.0), velocity=Vec2(1.0, 0.0),
        heading_rad=0.0, confidence=0.9, timestamp_ns=int(1e9),  # < earlier!
    )
    scorer.score("v0", earlier)
    backwards_score = scorer.score("v0", later_but_dated_earlier)
    _check(
        f"backward-timestamp detection scores 0 ({backwards_score:.2f})",
        backwards_score == 0.0,
    )

    # 5. Learned-head misuse rejected at construction when torch absent.
    if not _TORCH_AVAILABLE:
        class _DummyHead:
            pass
        try:
            KinematicPlausibilityScorer(cfg, learned_head=_DummyHead())  # type: ignore[arg-type]
            _check("learned_head without torch is rejected", False)
        except RuntimeError:
            _check("learned_head without torch is rejected", True)
    else:
        log.info("[SKIP] learned_head-without-torch check (torch present)")

    # 6. Corroborator: a single observer scores low; multiple agreeing
    #    observers score high.
    corr = MultiObserverCorroborator(cfg)
    target = PerceivedVRU(
        object_id=10, kind=VRUKind.PEDESTRIAN_ADULT,
        position=Vec2(0.0, 0.0), velocity=Vec2(0.5, 0.0),
        heading_rad=0.0, confidence=0.9, timestamp_ns=int(1e9),
    )
    score_alone, n_alone = corr.score("v0", target, sim_time_ns=int(1e9))
    _check(
        f"uncorroborated detection scores low ({score_alone:.2f})",
        score_alone < 0.5 and n_alone == 0,
    )

    # Add observers reporting the same VRU at nearby positions
    for i, sender in enumerate(("v1", "v2", "v3")):
        offset_x = 0.2 * (i + 1)
        nearby = PerceivedVRU(
            object_id=10, kind=VRUKind.PEDESTRIAN_ADULT,
            position=Vec2(offset_x, 0.0), velocity=Vec2(0.5, 0.0),
            heading_rad=0.0, confidence=0.85, timestamp_ns=int(1e9),
        )
        corr.observe(sender, nearby, sim_time_ns=int(1e9))
    score_corr, n_corr = corr.score("v0", target, sim_time_ns=int(1e9))
    _check(
        f"corroborated detection scores high ({score_corr:.2f} with {n_corr} corr.)",
        score_corr > 0.5 and n_corr >= 2,
    )

    # 7. Reputation: positive evidence raises, negative lowers, decay reverts.
    rep = BayesianReputationTracker(cfg)
    pid = b"pseudo_x"
    initial = rep.reputation(pid)
    for _ in range(10):
        rep.update(pid, corroborated=True)
    after_pos = rep.reputation(pid)
    for _ in range(20):
        rep.update(pid, corroborated=False)
    after_neg = rep.reputation(pid)
    _check(
        f"reputation tracks evidence (init={initial:.2f} → +pos={after_pos:.2f} "
        f"→ +neg={after_neg:.2f})",
        after_pos > initial > after_neg,
    )

    rep = BayesianReputationTracker(cfg)
    pid = b"pseudo_y"
    rep.step_decay(0)
    for _ in range(20):
        rep.update(pid, corroborated=False)
    after_negative = rep.reputation(pid)
    far_future = int(cfg.reputation_decay_half_life_s * 5 * 1e9)
    rep.step_decay(far_future)
    after_decay = rep.reputation(pid)
    prior_mean = (
        cfg.reputation_prior_alpha
        / (cfg.reputation_prior_alpha + cfg.reputation_prior_beta)
    )
    _check(
        f"reputation decays toward prior (after-neg={after_negative:.2f} → "
        f"after-decay={after_decay:.2f}, prior={prior_mean:.2f})",
        after_negative < after_decay <= prior_mean + 0.01,
    )

    # 8. Collusion linkage: link_colluders aggregates reputation.
    rep = BayesianReputationTracker(cfg)
    pa, pb, pc = b"a", b"b", b"c"
    for _ in range(5):
        rep.update(pa, corroborated=False)
    for _ in range(5):
        rep.update(pb, corroborated=False)
    rep_a_before = rep.reputation(pa)
    rep.link_colluders({pa, pb, pc})
    rep_a_after = rep.reputation(pa)
    rep_b_after = rep.reputation(pb)
    rep_c_after = rep.reputation(pc)
    _check(
        f"link_colluders aliases reputations "
        f"(a={rep_a_after:.2f}, b={rep_b_after:.2f}, c={rep_c_after:.2f})",
        rep_a_after == rep_b_after == rep_c_after
        and rep_a_after <= rep_a_before + 1e-9,
    )

    # 9. BaselineTrustAfterAuth accepts everything (this is the gap).
    baseline = BaselineTrustAfterAuth()
    decisions = [
        baseline.decide(
            sender_vehicle_id="adv0",
            sender_pseudonym_id=b"pseudo_z",
            vru=v,
            sim_time_ns=v.timestamp_ns,
        )
        for v in _make_implausible_trajectory(3, VRUKind.PEDESTRIAN_ADULT, 10)
    ]
    _check(
        "baseline accepts even implausible adversarial trajectory (the gap)",
        all(d.decision == DetectionDecision.ACCEPT for d in decisions),
    )
    _check(
        "baseline DecisionRecord carries vru_kind",
        decisions[0].vru_kind == VRUKind.PEDESTRIAN_ADULT,
    )
    _check(
        "baseline DecisionRecord carries defence_name",
        decisions[0].defence_name == "trust_after_auth",
    )

    # 10. CrossValidatedFusion rejects implausible adversarial.
    fusion = CrossValidatedFusion(cfg)
    cv_decisions = [
        fusion.decide(
            sender_vehicle_id="adv0",
            sender_pseudonym_id=b"pseudo_w",
            vru=v,
            sim_time_ns=v.timestamp_ns,
        )
        for v in _make_implausible_trajectory(4, VRUKind.PEDESTRIAN_ADULT, 10)
    ]
    n_rejected = sum(1 for d in cv_decisions if d.decision == DetectionDecision.REJECT)
    n_accepted = sum(1 for d in cv_decisions if d.decision == DetectionDecision.ACCEPT)
    _check(
        f"cross-validated fusion rejects implausible adversarial "
        f"({n_rejected}/{len(cv_decisions)} rejected, {n_accepted} accepted)",
        n_rejected >= len(cv_decisions) - 2 and n_accepted == 0,
    )
    _check(
        "fusion DecisionRecord carries n_corroborators",
        all(isinstance(d.n_corroborators, int) for d in cv_decisions),
    )

    # 11. CrossValidatedFusion accepts a clean corroborated trajectory.
    fusion = CrossValidatedFusion(cfg)
    clean = _make_clean_trajectory(5, VRUKind.PEDESTRIAN_ADULT, 10)
    for v in clean:
        for sender in ("c1", "c2"):
            nearby = PerceivedVRU(
                object_id=v.object_id, kind=v.kind,
                position=Vec2(v.position.x + 0.1, v.position.y),
                velocity=v.velocity, heading_rad=v.heading_rad,
                confidence=0.85, timestamp_ns=v.timestamp_ns,
            )
            fusion.observe_for_corroboration(
                sender_vehicle_id=sender, vru=nearby, sim_time_ns=v.timestamp_ns,
            )
    clean_decisions = [
        fusion.decide(
            sender_vehicle_id="honest0",
            sender_pseudonym_id=b"pseudo_clean",
            vru=v,
            sim_time_ns=v.timestamp_ns,
        )
        for v in clean
    ]
    n_accept_clean = sum(
        1 for d in clean_decisions if d.decision == DetectionDecision.ACCEPT
    )
    n_reject_clean = sum(
        1 for d in clean_decisions if d.decision == DetectionDecision.REJECT
    )
    _check(
        f"cross-validated fusion accepts corroborated clean trajectory "
        f"({n_accept_clean}/{len(clean_decisions)} accepted, 0 rejected)",
        n_accept_clean >= len(clean_decisions) - 2 and n_reject_clean == 0,
    )

    # 12. CADBaseline: kind-conflict at the same location rejects.
    cad_cfg = CADBaselineConfig()
    cad = CADBaseline(cad_cfg)
    # Seed a cyclist at the location to create kind conflict
    cyclist_at_origin = PerceivedVRU(
        object_id=200, kind=VRUKind.CYCLIST,
        position=Vec2(0.05, 0.0), velocity=Vec2(1.0, 0.0),
        heading_rad=0.0, confidence=0.9, timestamp_ns=int(1e9),
    )
    cad.observe_for_corroboration(
        sender_vehicle_id="c0", vru=cyclist_at_origin, sim_time_ns=int(1e9)
    )
    pedestrian_at_origin = PerceivedVRU(
        object_id=201, kind=VRUKind.PEDESTRIAN_ADULT,
        position=Vec2(0.0, 0.0), velocity=Vec2(1.0, 0.0),
        heading_rad=0.0, confidence=0.9, timestamp_ns=int(1e9),
    )
    cad_dec = cad.decide(
        sender_vehicle_id="c1",
        sender_pseudonym_id=b"x",
        vru=pedestrian_at_origin,
        sim_time_ns=int(1e9),
    )
    _check(
        f"CADBaseline rejects on kind-conflict (decision={cad_dec.decision.value})",
        cad_dec.decision == DetectionDecision.REJECT,
    )

    # CADBaseline accepts when same-kind corroborator is present.
    cad = CADBaseline(cad_cfg)
    same_kind_nearby = PerceivedVRU(
        object_id=202, kind=VRUKind.PEDESTRIAN_ADULT,
        position=Vec2(0.05, 0.0), velocity=Vec2(1.0, 0.0),
        heading_rad=0.0, confidence=0.9, timestamp_ns=int(1e9),
    )
    cad.observe_for_corroboration(
        sender_vehicle_id="c0", vru=same_kind_nearby, sim_time_ns=int(1e9)
    )
    cad_ok = cad.decide(
        sender_vehicle_id="c1",
        sender_pseudonym_id=b"x",
        vru=pedestrian_at_origin,
        sim_time_ns=int(1e9),
    )
    _check(
        "CADBaseline accepts on same-kind corroboration",
        cad_ok.decision == DetectionDecision.ACCEPT,
    )

    # CADBaseline rejects when no corroborator present (Zhang spoofing check).
    cad = CADBaseline(cad_cfg)
    cad_solo = cad.decide(
        sender_vehicle_id="c1",
        sender_pseudonym_id=b"x",
        vru=pedestrian_at_origin,
        sim_time_ns=int(1e9),
    )
    _check(
        "CADBaseline rejects uncorroborated detection (Zhang spoofing check)",
        cad_solo.decision == DetectionDecision.REJECT,
    )

    # 13. RobosacBaseline trial count grows with α.
    rob_cfg = RobosacBaselineConfig()
    rob_low = RobosacBaseline(
        rob_cfg, cfg, attacker_fraction_estimate=0.05,
    )
    rob_high = RobosacBaseline(
        rob_cfg, cfg, attacker_fraction_estimate=0.30,
    )
    _check(
        f"RobosacBaseline trial count grows with α "
        f"({rob_low.trial_count} ≤ {rob_high.trial_count})",
        rob_low.trial_count <= rob_high.trial_count,
    )

    # 14. RobosacBaseline pending when too few candidates.
    rob = RobosacBaseline(rob_cfg, cfg, attacker_fraction_estimate=0.10)
    rob_pending = rob.decide(
        sender_vehicle_id="x",
        sender_pseudonym_id=b"x",
        vru=pedestrian_at_origin,
        sim_time_ns=int(1e9),
    )
    _check(
        "RobosacBaseline returns PENDING when candidate pool too small",
        rob_pending.decision == DetectionDecision.PENDING,
    )

    # 15. RobosacBaseline accepts when enough agreeing candidates.
    rob = RobosacBaseline(rob_cfg, cfg, attacker_fraction_estimate=0.10)
    for s in ("rs1", "rs2", "rs3", "rs4"):
        rob.observe_for_corroboration(
            sender_vehicle_id=s,
            vru=PerceivedVRU(
                object_id=300, kind=VRUKind.PEDESTRIAN_ADULT,
                position=Vec2(0.05, 0.0), velocity=Vec2(1.0, 0.0),
                heading_rad=0.0, confidence=0.9, timestamp_ns=int(1e9),
            ),
            sim_time_ns=int(1e9),
        )
    rob_ok = rob.decide(
        sender_vehicle_id="probe",
        sender_pseudonym_id=b"x",
        vru=pedestrian_at_origin,
        sim_time_ns=int(1e9),
    )
    _check(
        "RobosacBaseline accepts on consistent corroborators",
        rob_ok.decision == DetectionDecision.ACCEPT,
    )

    # 16. Proposition-1 bound: structural P=1 rejection when k > g_max.
    bound_structural = proposition_1_bound(alpha=0.30, n=5, k=2, g_max=1)
    _check(
        f"proposition_1_bound: k>g_max → 0 (got {bound_structural:.4f})",
        bound_structural == 0.0,
    )
    # Binomial sanity: α=0 → 0; α=1 (degenerate) raises; α=0.5, k=1, n=5 → high
    _check(
        "proposition_1_bound: α=0 → 0",
        proposition_1_bound(alpha=0.0, n=5, k=2) == 0.0,
    )
    bound_a05 = proposition_1_bound(alpha=0.5, n=5, k=1)
    _check(
        f"proposition_1_bound: α=0.5, k=1, n=5 → 0.969 (got {bound_a05:.4f})",
        abs(bound_a05 - 0.96875) < 1e-6,
    )

    # 17. Determinism: same fusion + same inputs → same decisions.
    fusion_a = CrossValidatedFusion(cfg)
    fusion_b = CrossValidatedFusion(cfg)
    impl_traj = _make_implausible_trajectory(6, VRUKind.PEDESTRIAN_ADULT, 8)
    decs_a = [
        fusion_a.decide(
            sender_vehicle_id="adv", sender_pseudonym_id=b"x",
            vru=v, sim_time_ns=v.timestamp_ns,
        ).decision
        for v in impl_traj
    ]
    decs_b = [
        fusion_b.decide(
            sender_vehicle_id="adv", sender_pseudonym_id=b"x",
            vru=v, sim_time_ns=v.timestamp_ns,
        ).decision
        for v in impl_traj
    ]
    _check("fusion is deterministic across instances", decs_a == decs_b)

    # 18. Reset clears state.
    fusion = CrossValidatedFusion(cfg)
    for v in _make_clean_trajectory(7, VRUKind.PEDESTRIAN_ADULT, 5):
        fusion.decide(
            sender_vehicle_id="x", sender_pseudonym_id=b"y",
            vru=v, sim_time_ns=v.timestamp_ns,
        )
    fusion.reset()
    fresh_v = PerceivedVRU(
        object_id=7, kind=VRUKind.PEDESTRIAN_ADULT,
        position=Vec2(100.0, 100.0), velocity=Vec2(50.0, 50.0),
        heading_rad=0.0, confidence=0.8, timestamp_ns=int(10e9),
    )
    fresh_dec = fusion.decide(
        sender_vehicle_id="x", sender_pseudonym_id=b"y",
        vru=fresh_v, sim_time_ns=int(10e9),
    )
    _check(
        f"reset clears history (post-reset speed-only kinematic = "
        f"{fresh_dec.kinematic_score:.2f})",
        fresh_dec.kinematic_score < 0.5,
    )

    # 19. decision_gap_min cross-validator (camera-ready).
    try:
        bad_cfg = FusionConfig(
            accept_threshold=0.55, reject_threshold=0.50,
            decision_gap_min=0.10,
        )
        # Constructing FusionConfig itself raises in camera-ready config.py;
        # if it didn't, the fusion constructor here would catch it.
        CrossValidatedFusion(bad_cfg)
        _check("decision_gap_min cross-validator fires", False)
    except ValueError:
        _check("decision_gap_min cross-validator fires", True)

    # 20. Defence protocol: all four defences satisfy it structurally.
    candidates: list[Any] = [
        BaselineTrustAfterAuth(),
        CADBaseline(CADBaselineConfig()),
        RobosacBaseline(RobosacBaselineConfig(), cfg),
        CrossValidatedFusion(cfg),
    ]
    protocol_ok = all(
        hasattr(d, "name")
        and callable(getattr(d, "decide", None))
        and callable(getattr(d, "observe_for_corroboration", None))
        and callable(getattr(d, "reset", None))
        for d in candidates
    )
    _check(
        f"Defence protocol satisfied by all 4 defences "
        f"({', '.join(d.name for d in candidates)})",
        protocol_ok,
    )

    # 21. train_kinematic_scorer: skip if torch absent, smoke-test if present
    if _TORCH_AVAILABLE:
        try:
            real = [_make_clean_trajectory(i, VRUKind.PEDESTRIAN_ADULT, 6)
                    for i in range(20)]
            adv = [_make_implausible_trajectory(i + 100, VRUKind.PEDESTRIAN_ADULT, 6)
                   for i in range(20)]
            mini_cfg = FusionConfig(
                kinematic_scorer_epochs=3,
                kinematic_scorer_batch_size=16,
            )
            head = train_kinematic_scorer(
                mini_cfg, real_trajectories=real, adversarial_trajectories=adv,
            )
            assert head is not None
            _check("train_kinematic_scorer trains a small model end-to-end", True)
        except Exception as e:  # noqa: BLE001
            log.error("[FAIL] train_kinematic_scorer: %s", e)
            failures += 1
    else:
        log.info("[SKIP] train_kinematic_scorer (torch unavailable in this env)")

    # 22. Module version pinned.
    _check(
        f"module version pinned ({__module_version__})",
        __module_version__ == "1.0.0",
    )

    log.info("self-test summary: %d failure(s)", failures)
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(_self_test())
